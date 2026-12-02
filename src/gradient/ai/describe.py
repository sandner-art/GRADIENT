# src/gradient/ai/describe.py
"""Describe a picture with a vision-language model, to start working on an image that
wasn't made in GRADIENT: the description becomes its prompt (Explorer, image-to-image).

Three backends, the same as ArtAgents uses plus a local one:

- **ollama**: a running Ollama server (`/api/chat` with the image in `images`); its models
  with the "vision" capability (gemma4, qwen2.5vl, llava, ...).
- **openai**: any OpenAI-compatible server (LM Studio, llama.cpp server, vLLM, ...) via
  `/v1/chat/completions` with the image as a data URL.
- **local**: a vision-language model in models/vision run with transformers
  (AutoModelForImageTextToText + its processor's chat template), e.g. SmolVLM2 from the
  Models tab. Never downloaded on its own.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from typing import Any, Literal

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from gradient.core.config import get_setting

logger = logging.getLogger(__name__)

Backend = Literal["ollama", "openai", "local"]
Style = Literal["prompt", "tags", "detailed", "scene"]

#: what to ask for; the answer is used as the prompt as it is
INSTRUCTIONS: dict[str, str] = {
    "prompt": (
        "Describe this image as a prompt for an image generator: one paragraph, under 60 "
        "words, subject first, then setting, lighting, colours, composition and medium or "
        "style. Plain descriptive phrases, no preamble, no quotes."
    ),
    "tags": (
        "List tags for this image as for a booru-tagged image model: comma-separated, "
        "lowercase, most important first (subject, count, clothing, pose, setting, lighting, "
        "style), at most 30 tags. Only the tags."
    ),
    # for outpainting (pan, zoom out): what lies around the subject, not the subject again
    "scene": (
        "Describe what surrounds the main subject of this image, as it would continue beyond "
        "the frame: the setting, background, surfaces and objects around it, how clothing or "
        "the body continues, the lighting, colours and style. Do not describe the face or "
        "who it is. A prompt for an image generator: under 40 words, plain phrases, no preamble."
    ),
    "detailed": (
        "Describe this image in detail for someone who will repaint it: subject, every "
        "visible object and where it is, materials, lighting direction and colour, palette, "
        "camera angle and lens, style. Two short paragraphs, no preamble."
    ),
}
_PREAMBLES = (
    "this image shows",
    "the image shows",
    "this image depicts",
    "the image depicts",
    "in this image,",
    "here is",
    "sure,",
)
MAX_SIDE = 1024  # the image is sent at most this big (vision encoders work smaller anyway)
TIMEOUT = 180.0


class DescribeRequest(BaseModel):
    image_base64: str = Field(..., description="PNG/JPEG, base64 or a data URL")
    backend: Backend | None = Field(default=None, description="Default: describe.backend")
    model: str | None = Field(default=None, description="Default: describe.<backend>_model")
    style: Style = "prompt"
    instruction: str | None = Field(default=None, description="Ask this instead of the style's")
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=200, ge=16, le=2048)


class DescribeResponse(BaseModel):
    text: str
    backend: Backend
    model: str
    performance_ms: float


class VisionModels(BaseModel):
    local: list[str]
    ollama: list[str] | None = Field(None, description="None: no Ollama server answered")
    openai: list[str] | None = Field(None, description="None: no OpenAI-compatible server")
    backend: Backend
    errors: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def _png_b64(image_base64: str) -> str:
    """The picture as PNG base64, its longer side at most MAX_SIDE."""
    data = (
        image_base64.split(",", 1)[1] if image_base64.lstrip().startswith("data:") else image_base64
    )
    try:
        img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not read the image: {e}") from e
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def clean(text: str) -> str:
    """The answer as a prompt: no thinking blocks, preamble, quotes or line breaks."""
    text = text or ""
    if "</think>" in text:  # reasoning models
        text = text.split("</think>", 1)[1]
    text = " ".join(text.replace("\r", "\n").split())
    lower = text.lower()
    for p in _PREAMBLES:
        if lower.startswith(p):
            text = text[len(p) :].lstrip(" :,")
            break
    text = text.strip().strip("\"'“”").strip()
    return text[:1].upper() + text[1:] if text else text


def _urls() -> tuple[str, str]:
    ollama = str(get_setting("describe.ollama_url", "http://127.0.0.1:11434")).rstrip("/")
    openai = str(get_setting("describe.openai_url", "http://127.0.0.1:1234/v1")).rstrip("/")
    return ollama, openai


# --------------------------------------------------------------------------- listing
def ollama_vision_models(url: str, timeout: float = 3.0) -> list[str]:
    with httpx.Client(timeout=timeout) as client:
        tags = client.get(f"{url}/api/tags").raise_for_status().json()
        names = [m.get("name") or m.get("model") for m in tags.get("models", [])]
        vision = []
        for name in filter(None, names):
            try:
                info = client.post(f"{url}/api/show", json={"model": name}).json()
            except Exception:
                continue
            if "vision" in (info.get("capabilities") or []):
                vision.append(name)
        return vision


def openai_models(url: str, timeout: float = 3.0) -> list[str]:
    with httpx.Client(timeout=timeout) as client:
        data = client.get(f"{url}/models").raise_for_status().json()
        return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]


def local_vision_models() -> list[str]:
    """Installed vision-language models (models/vision folders whose config names a
    text config: image-text-to-text models, not plain vision encoders)."""
    import json

    from gradient.model_manager.inventory import find_model_path, list_local_models

    names = []
    for m in list_local_models("vision", with_sizes=False):
        path = find_model_path(m.name, "vision")
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(config, dict) and "text_config" in config and "vision_config" in config:
            names.append(m.name)
    return names


def list_vision_models() -> VisionModels:
    ollama_url, openai_url = _urls()
    out = VisionModels(local=[], backend=get_setting("describe.backend", "ollama"))
    try:
        out.local = local_vision_models()
    except Exception as e:  # pragma: no cover - inventory problems are reported elsewhere
        out.errors["local"] = str(e)
    try:
        out.ollama = ollama_vision_models(ollama_url)
    except Exception as e:
        out.errors["ollama"] = f"{ollama_url}: {e.__class__.__name__}"
    try:
        out.openai = openai_models(openai_url)
    except Exception as e:
        out.errors["openai"] = f"{openai_url}: {e.__class__.__name__}"
    return out


# --------------------------------------------------------------------------- describing
def _ollama(url, model, prompt, image, temperature, max_tokens) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [image]}],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(f"{url}/api/chat", json=body)
        if r.status_code >= 400:
            raise ValueError(f"Ollama: {r.text[:300]}")
        return r.json().get("message", {}).get("content", "")


def _openai(url, model, prompt, image, temperature, max_tokens) -> str:
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
                ],
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    key = get_setting("describe.openai_api_key", None)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(f"{url}/chat/completions", json=body, headers=headers)
        if r.status_code >= 400:
            raise ValueError(f"OpenAI-compatible server: {r.text[:300]}")
        choices = r.json().get("choices") or [{}]
        return (choices[0].get("message") or {}).get("content") or ""


_local: dict[str, tuple[Any, Any]] = {}


def unload_local() -> list[str]:
    from gradient.core.resource_manager import resource_manager

    names = list(_local)
    for name in names:
        _local.pop(name, None)
        resource_manager.release(f"vision:{name}")
    return names


def load_local(name: str):
    """(processor, model) of an installed vision-language model."""
    if name in _local:
        return _local[name]
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from gradient.core.device import get_device
    from gradient.model_manager.inventory import find_model_path

    path = find_model_path(name, "vision")
    if not (path and path.is_dir()):
        raise ValueError(f"No vision-language model '{name}' in models/vision")
    device = get_device()
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype).to(device).eval()
    _local[name] = (processor, model)

    from gradient.ai.lab.features import track_vision_model

    def drop(n: str = name) -> None:
        from gradient.core.resource_manager import resource_manager

        _local.pop(n, None)
        resource_manager.release(f"vision:{n}")

    track_vision_model(name, model, drop)
    return processor, model


def _local_run(model_name, prompt, image, temperature, max_tokens) -> str:
    import torch

    processor, model = load_local(model_name)
    picture = Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[picture], return_tensors="pt").to(model.device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    sampling = {"do_sample": temperature > 0, "temperature": temperature} if temperature > 0 else {}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, **sampling)
    new = out[:, inputs["input_ids"].shape[-1] :]
    return processor.batch_decode(new, skip_special_tokens=True)[0]


def describe(request: DescribeRequest) -> DescribeResponse:
    started = time.time()
    backend: Backend = request.backend or get_setting("describe.backend", "ollama")
    model = request.model or get_setting(f"describe.{backend}_model", None)
    ollama_url, openai_url = _urls()
    if not model:  # the first one there is
        found = {
            "ollama": lambda: ollama_vision_models(ollama_url),
            "openai": lambda: openai_models(openai_url),
            "local": local_vision_models,
        }[backend]
        try:
            names = found()
        except Exception as e:
            raise ValueError(f"No {backend} vision model reachable ({e.__class__.__name__})") from e
        if not names:
            raise ValueError(
                f"No {backend} vision model found: pull one in Ollama (e.g. gemma4, qwen2.5vl), "
                "load one in LM Studio, or download SmolVLM2 in the Models tab → Vision"
            )
        model = names[0]
    prompt = request.instruction or INSTRUCTIONS[request.style]
    image = _png_b64(request.image_base64)
    args = (prompt, image, request.temperature, request.max_tokens)
    try:
        if backend == "ollama":
            raw = _ollama(ollama_url, model, *args)
        elif backend == "openai":
            raw = _openai(openai_url, model, *args)
        else:
            raw = _local_run(model, *args)
    except httpx.HTTPError as e:
        url = ollama_url if backend == "ollama" else openai_url
        raise ValueError(f"{backend} at {url} didn't answer ({e.__class__.__name__})") from e
    text = clean(raw)
    if not text:
        raise ValueError(f"{model} gave no description")
    return DescribeResponse(
        text=text, backend=backend, model=model, performance_ms=(time.time() - started) * 1000
    )
