# src/gradient/ai/upsample.py
"""Prompt upsampling: a short request rewritten as a detailed prompt, the way FLUX.3 Image
[klein]'s prompt upsampler (PUP, black-forest-labs/flux-3-image-klein-pup) does it: medium,
style, scene, lighting, camera, each subject's colours, materials and position, text to render
kept verbatim in quotes.

The PUP is a 9B vision-language model (a Qwen3.5 fine-tune, Apache-2.0, 18.8 GB in bf16). Its
`system_prompts.json` selects the mode (t2i here; i2i and the bounding-box modes need reference
images and are not wired yet). Any other model can be given the same system prompt, which is
what the upsampler experiment compares.

Backends, as Describe's:
- **local**: a model in models/vision run with transformers. On a GPU it loads in bf16 (fp16
  where bf16 is missing, as on T4s), spread over the visible GPUs and the CPU if it doesn't fit
  (device_map="auto"), or 8-bit / 4-bit with bitsandbytes (`upsample.quantization`; "auto"
  picks 8-bit when the weights don't fit the GPUs' free memory).
- **ollama** / **openai**: a server running the PUP (e.g. a GGUF of it) or any LLM.
Decoding follows the model card: greedy, thinking off, presence penalty 1.5 for t2i (top_p
0.95, top_k 20) where the server takes them.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from gradient.core.config import get_setting

logger = logging.getLogger(__name__)

PUP_REPO = "black-forest-labs/flux-3-image-klein-pup"
Backend = Literal["ollama", "openai", "local"]
Mode = Literal["t2i"]
TIMEOUT = 600.0


class UpsampleRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000, description="The short request")
    mode: Mode = "t2i"
    backend: Backend | None = Field(default=None, description="Default: upsample.backend")
    model: str | None = Field(
        default=None,
        description="Default: upsample.<backend>_model; local: an installed PUP (models/vision)",
    )
    system_prompt: str | None = Field(
        default=None, description="Instead of the PUP's for the mode (another instruction)"
    )
    max_tokens: int = Field(default=1024, ge=16, le=4096)


class UpsampleResponse(BaseModel):
    prompt: str
    original: str
    backend: Backend
    model: str
    mode: Mode
    system_prompt_from: str = Field(description="the PUP folder, the Hub, or 'given'")
    seconds: float


# --------------------------------------------------------------------------- system prompts
def _pup_folders() -> list[Path]:
    """Installed models (models/vision) that ship the PUP's system_prompts.json."""
    from gradient.model_manager.inventory import find_model_path, list_local_models

    found = []
    for m in list_local_models("vision", with_sizes=False):
        path = find_model_path(m.name, "vision")
        if path and (path / "system_prompts.json").is_file():
            found.append(path)
    return found


def local_pups() -> list[str]:
    return [p.name for p in _pup_folders()]


def system_prompts(model_path: Path | None = None) -> tuple[dict[str, str], str]:
    """(the PUP's system prompts by mode, where they came from): the model's own folder, an
    installed PUP, or the file alone from the Hub (cached)."""
    candidates = ([model_path] if model_path else []) + _pup_folders()
    for folder in candidates:
        file = folder / "system_prompts.json"
        if file.is_file():
            return _read_prompts(file), str(folder.name)
    try:
        from huggingface_hub import hf_hub_download

        repo = str(get_setting("upsample.system_prompts_repo", PUP_REPO))
        file = Path(hf_hub_download(repo, "system_prompts.json"))
    except Exception as e:
        raise ValueError(
            "The upsampler's system prompts weren't found: download the FLUX.3 prompt "
            f"upsampler (Models → Vision), or allow fetching them from {PUP_REPO} ({e})"
        ) from e
    return _read_prompts(file), f"{repo} (Hub)"


def _read_prompts(file: Path) -> dict[str, str]:
    data = json.loads(file.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("prompts"), dict):
        data = data["prompts"]
    if not isinstance(data, dict):
        raise ValueError(f"{file}: not a dict of system prompts")
    out = {}
    for key, value in data.items():
        if isinstance(value, dict):  # {"system": "..."} or {"content": "..."}
            value = value.get("system") or value.get("content") or value.get("prompt")
        if isinstance(value, list):
            value = "\n".join(str(v) for v in value)
        if isinstance(value, str):
            out[key] = value
    return out


def clean(text: str) -> str:
    """The answer as a prompt: no thinking block, no leading label; quotes kept (text to
    render is quoted)."""
    text = text or ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    for label in ("Caption:", "Prompt:", "caption:", "prompt:"):
        if text.startswith(label):
            text = text[len(label) :].strip()
    return text


# --------------------------------------------------------------------------- local model
_models: dict[str, tuple[Any, Any]] = {}


def unload() -> list[str]:
    from gradient.core.resource_manager import resource_manager

    names = list(_models)
    for name in names:
        _models.pop(name, None)
        resource_manager.release(f"vision:upsampler:{name}")
    return [f"upsampler:{name}" for name in names]


def _weights_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.glob("*.safetensors"))


def _quantization(path: Path, wanted: str) -> str:
    """'none', '8bit' or '4bit' for loading this model here."""
    if wanted != "auto":
        return wanted
    import torch

    if not torch.cuda.is_available():
        return "none"
    free = sum(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count()))
    if _weights_bytes(path) < 0.85 * free:
        return "none"
    try:
        import bitsandbytes  # noqa: F401

        return "8bit"
    except ImportError:
        return "none"  # device_map="auto" puts what doesn't fit on the CPU


def load(name: str, quantization: str | None = None):
    """(tokenizer, chat template, model) of an installed (vision-)language model."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from gradient.ai.diffusion.flux3 import TextProcessor
    from gradient.core.device import get_device
    from gradient.model_manager.inventory import find_model_path

    path = find_model_path(name, "vision")
    if not (path and path.is_dir()):
        raise ValueError(f"No model '{name}' in models/vision")
    q = _quantization(path, quantization or str(get_setting("upsample.quantization", "auto")))
    key = f"{name}:{q}"
    if key in _models:
        return _models[key]
    device = get_device()
    kw: dict[str, Any] = {}
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kw["device_map"] = "auto"  # over the visible GPUs, the rest on the CPU
        if q in ("8bit", "4bit"):
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = (
                BitsAndBytesConfig(load_in_8bit=True)
                if q == "8bit"
                else BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
                )
            )
    else:
        dtype = torch.bfloat16 if _weights_bytes(path) > 4 * 1024**3 else torch.float32
    logger.info("Loading the prompt upsampler %s (%s, %s)", name, dtype, q)
    tokenizer = AutoTokenizer.from_pretrained(path)
    template = TextProcessor._template(path) or getattr(tokenizer, "chat_template", None)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, **kw).eval()
    if "device_map" not in kw:
        model.to(device)
    _models[key] = (tokenizer, template, model)

    from gradient.ai.lab.features import track_vision_model

    def drop(k: str = key) -> None:
        from gradient.core.resource_manager import resource_manager

        _models.pop(k, None)
        resource_manager.release(f"vision:upsampler:{k}")

    track_vision_model(f"upsampler:{key}", model, drop)
    return _models[key]


def _local(name: str, system: str, prompt: str, max_tokens: int) -> str:
    import torch

    tokenizer, template, model = load(name)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    new = out[:, inputs["input_ids"].shape[-1] :]
    return tokenizer.batch_decode(new, skip_special_tokens=True)[0]


# --------------------------------------------------------------------------- servers
def _urls() -> tuple[str, str]:
    from gradient.ai.describe import _urls as describe_urls

    return describe_urls()


def _ollama(url: str, model: str, system: str, prompt: str, max_tokens: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.5,
            "num_predict": max_tokens,
        },
    }
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(f"{url}/api/chat", json=body)
        if r.status_code >= 400:
            raise ValueError(f"Ollama: {r.text[:300]}")
        return r.json().get("message", {}).get("content", "")


def _openai(url: str, model: str, system: str, prompt: str, max_tokens: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},  # vLLM / SGLang; others ignore it
    }
    key = get_setting("describe.openai_api_key", None)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(f"{url}/chat/completions", json=body, headers=headers)
        if r.status_code >= 400:
            raise ValueError(f"OpenAI-compatible server: {r.text[:300]}")
        choices = r.json().get("choices") or [{}]
        return (choices[0].get("message") or {}).get("content") or ""


# --------------------------------------------------------------------------- upsampling
def upsample(request: UpsampleRequest) -> UpsampleResponse:
    started = time.time()
    backend: Backend = request.backend or get_setting("upsample.backend", "local")
    model = request.model or get_setting(f"upsample.{backend}_model", None)
    if backend == "local" and not model:
        pups = local_pups()
        if not pups:
            raise ValueError(
                "No prompt upsampler installed: download *FLUX.3 prompt upsampler* in the Models "
                "tab (Vision), or set upsample.backend to ollama / openai with a model"
            )
        model = pups[0]
    if not model:
        raise ValueError(f"Set upsample.{backend}_model (the model to ask on that server)")
    if request.system_prompt:
        system, source = request.system_prompt, "given"
    else:
        path = None
        if backend == "local":
            from gradient.model_manager.inventory import find_model_path

            path = find_model_path(model, "vision")
        prompts, source = system_prompts(path)
        if request.mode not in prompts:
            raise ValueError(f"The system prompts have no '{request.mode}' mode")
        system = prompts[request.mode]
    ollama_url, openai_url = _urls()
    try:
        if backend == "ollama":
            raw = _ollama(ollama_url, model, system, request.prompt, request.max_tokens)
        elif backend == "openai":
            raw = _openai(openai_url, model, system, request.prompt, request.max_tokens)
        else:
            raw = _local(model, system, request.prompt, request.max_tokens)
    except httpx.HTTPError as e:
        url = ollama_url if backend == "ollama" else openai_url
        raise ValueError(f"{backend} at {url} didn't answer ({e.__class__.__name__})") from e
    text = clean(raw)
    if not text:
        raise ValueError(f"{model} gave no prompt")
    return UpsampleResponse(
        prompt=text,
        original=request.prompt,
        backend=backend,
        model=model,
        mode=request.mode,
        system_prompt_from=source,
        seconds=round(time.time() - started, 2),
    )
