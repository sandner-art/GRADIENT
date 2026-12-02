# src/gradient/gallery/image_settings.py
"""Read generation settings from an image file dropped on GRADIENT.

Recognised, in this order:

* GRADIENT: `grad_parameters` (exact JSON; Lab images also say which tool and map they are);
* A1111, Forge, SD.Next, Fooocus in A1111 mode, Civitai downloads: the `parameters` text
  (PNG) or the EXIF UserComment (JPEG, WEBP);
* ComfyUI: the API graph in `prompt` (sampler, prompts, size, checkpoint);
* InvokeAI: `invokeai_metadata`.

The result maps onto GRADIENT's request fields. Models and LoRAs are matched against the
installed ones by name; what can't be carried over is listed in `warnings`.
"""

from __future__ import annotations

import io
import json
import logging
import re
from typing import Any

from PIL import Image

from gradient.gallery.metadata import png_texts

logger = logging.getLogger(__name__)

LAB_KEYS = ("lab_tool", "lab_map", "lab_item", "lab_info", "lab_note")

# A1111 / Forge sampler names -> diffusers scheduler classes (GRADIENT's scheduler ids)
A1111_SAMPLERS = {
    "euler a": "EulerAncestralDiscreteScheduler",
    "euler": "EulerDiscreteScheduler",
    "lms": "LMSDiscreteScheduler",
    "heun": "HeunDiscreteScheduler",
    "dpm2": "KDPM2DiscreteScheduler",
    "dpm2 a": "KDPM2AncestralDiscreteScheduler",
    "dpm++ 2m": "DPMSolverMultistepScheduler",
    "dpm++ 2m sde": "DPMSolverMultistepScheduler",
    "dpm++ sde": "DPMSolverSDEScheduler",
    "dpm++ 2s a": "DPMSolverSinglestepScheduler",
    "ddim": "DDIMScheduler",
    "plms": "PNDMScheduler",
    "unipc": "UniPCMultistepScheduler",
    "deis": "DEISMultistepScheduler",
    "lcm": "LCMScheduler",
}
COMFY_SAMPLERS = {
    "euler": "EulerDiscreteScheduler",
    "euler_ancestral": "EulerAncestralDiscreteScheduler",
    "heun": "HeunDiscreteScheduler",
    "lms": "LMSDiscreteScheduler",
    "dpm_2": "KDPM2DiscreteScheduler",
    "dpm_2_ancestral": "KDPM2AncestralDiscreteScheduler",
    "dpmpp_2m": "DPMSolverMultistepScheduler",
    "dpmpp_2m_sde": "DPMSolverMultistepScheduler",
    "dpmpp_sde": "DPMSolverSDEScheduler",
    "dpmpp_2s_ancestral": "DPMSolverSinglestepScheduler",
    "ddim": "DDIMScheduler",
    "uni_pc": "UniPCMultistepScheduler",
    "deis": "DEISMultistepScheduler",
    "lcm": "LCMScheduler",
}
#: DPM++ 2M with Karras sigmas (A1111 "DPM++ 2M Karras", ComfyUI dpmpp_2m + karras)
KARRAS_DPM = "DPMSolverMultistepScheduler(use_karras_sigmas=true)"
# families whose samplers mean the same thing in A1111 and diffusers; flow-matching models
# (FLUX, SD3, Qwen-Image, ...) keep their own default sampler
DDPM_FAMILIES = {"sd15", "sd2", "sdxl", "pixart", "kandinsky"}

_A1111_FIELD = re.compile(r'\s*(\w[\w \-/+().]*?):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)')
_LORA_TAG = re.compile(r"<lora:([^:>]+)(?::([-\d.]+))?(?::[^>]*)?>", re.IGNORECASE)


# --------------------------------------------------------------------------- raw metadata
def _exif_comment(im: Image.Image) -> str | None:
    """EXIF UserComment (A1111 and most tools write their text there in JPEG and WEBP)."""
    try:
        raw = im.getexif().get_ifd(0x8769).get(0x9286)
    except Exception:
        return None
    if isinstance(raw, str):
        return raw.strip("\0 ") or None
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 8:
        return None
    prefix, body = bytes(raw[:8]), bytes(raw[8:])
    if prefix.startswith(b"UNICODE"):
        candidates = [body.decode("utf-16-be", "replace"), body.decode("utf-16-le", "replace")]
        # the right byte order reads as mostly printable text
        text = max(candidates, key=lambda t: sum(c.isprintable() or c in "\n\r\t" for c in t))
    else:
        text = body.decode("utf-8", "replace")
    return text.strip("\0 ") or None


def raw_metadata(data: bytes) -> tuple[dict[str, str], dict[str, Any]]:
    """(text fields, file facts). PNG text chunks are read without decoding pixels."""
    texts = dict(png_texts(data))
    facts: dict[str, Any] = {}
    try:
        with Image.open(io.BytesIO(data)) as im:
            facts = {"format": im.format, "width": im.width, "height": im.height}
            if im.format != "PNG":
                for key in ("parameters", "prompt", "workflow", "invokeai_metadata", "comment"):
                    v = im.info.get(key)
                    if isinstance(v, bytes):
                        v = v.decode("utf-8", "replace")
                    if isinstance(v, str) and v.strip():
                        texts.setdefault(key, v)
                if comment := _exif_comment(im):
                    texts.setdefault("parameters", comment)
    except Exception as e:
        facts = {"error": f"Not an image this app can read: {e}"}
    return texts, facts


# --------------------------------------------------------------------------- formats
def parse_a1111(text: str) -> tuple[dict[str, Any], dict[str, str]]:
    """(GRADIENT-shaped params, all fields of the settings line) from A1111 `parameters`."""
    lines = text.strip().splitlines()
    fields: dict[str, str] = {}
    if lines and len(_A1111_FIELD.findall(lines[-1])) >= 3:
        for key, value in _A1111_FIELD.findall(lines.pop()):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                try:
                    value = json.loads(value)
                except ValueError:
                    value = value[1:-1]
            fields[key.strip()] = value
    prompt_lines, negative_lines, into_negative = [], [], False
    for line in lines:
        if line.startswith("Negative prompt:"):
            into_negative = True
            line = line[len("Negative prompt:") :].strip()
        (negative_lines if into_negative else prompt_lines).append(line)
    params: dict[str, Any] = {
        "prompt": "\n".join(prompt_lines).strip(),
        "negative_prompt": "\n".join(negative_lines).strip(),
    }

    def number(key: str, cast):
        try:
            return cast(fields[key]) if key in fields else None
        except ValueError:
            return None

    if (steps := number("Steps", int)) is not None:
        params["num_inference_steps"] = steps
    if (cfg := number("CFG scale", float)) is not None:
        params["guidance_scale"] = cfg
    if (seed := number("Seed", int)) is not None:
        params["seed"] = seed
    if (strength := number("Denoising strength", float)) is not None:
        params["strength"] = strength
    if m := re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", fields.get("Size", "")):
        params["width"], params["height"] = int(m.group(1)), int(m.group(2))
    return params, fields


def _comfy(graph: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Settings from a ComfyUI API graph: the first sampler and what feeds it."""
    nodes = {k: v for k, v in graph.items() if isinstance(v, dict) and "class_type" in v}
    warnings: list[str] = []

    def node(ref: Any) -> dict[str, Any] | None:
        return nodes.get(str(ref[0])) if isinstance(ref, list) and ref else None

    def text_of(ref: Any, depth: int = 0) -> str | None:
        n = node(ref)
        if n is None or depth > 6:
            return None
        inputs = n.get("inputs", {})
        for key in ("text", "text_g", "prompt", "string", "value"):
            v = inputs.get(key)
            if isinstance(v, str):
                return v
            if isinstance(v, list):
                return text_of(v, depth + 1)
        for v in inputs.values():  # conditioning nodes in between (ControlNet apply, ...)
            if isinstance(v, list) and (t := text_of(v, depth + 1)):
                return t
        return None

    samplers = [n for n in nodes.values() if "sampler" in n["class_type"].lower()]
    sampler = next((n for n in samplers if "seed" in n.get("inputs", {})), None) or next(
        (n for n in samplers if "noise_seed" in n.get("inputs", {})), None
    )
    params: dict[str, Any] = {}
    if sampler is None:
        return params, ["ComfyUI graph without a recognisable sampler node"]
    inp = sampler["inputs"]
    seed = inp.get("seed", inp.get("noise_seed"))
    if isinstance(seed, int):
        params["seed"] = seed
    if isinstance(inp.get("steps"), int):
        params["num_inference_steps"] = inp["steps"]
    if isinstance(inp.get("cfg"), (int, float)):
        params["guidance_scale"] = float(inp["cfg"])
    if isinstance(inp.get("denoise"), (int, float)) and inp["denoise"] < 1:
        params["strength"] = float(inp["denoise"])
    karras = False
    if name := inp.get("sampler_name"):
        params["_sampler"] = COMFY_SAMPLERS.get(str(name))
        params["_sampler_name"] = str(name)
        if inp.get("scheduler") == "karras" and params["_sampler"] == "DPMSolverMultistepScheduler":
            params["_sampler"], karras = KARRAS_DPM, True
    if inp.get("scheduler") not in (None, "normal", "simple") and not karras:
        warnings.append(f"ComfyUI scheduler '{inp['scheduler']}' isn't applied")
    if (t := text_of(inp.get("positive"))) is not None:
        params["prompt"] = t
    if (t := text_of(inp.get("negative"))) is not None:
        params["negative_prompt"] = t
    for n in nodes.values():
        i = n.get("inputs", {})
        if "width" in i and "height" in i and "latent" in n["class_type"].lower():
            if isinstance(i["width"], int) and isinstance(i["height"], int):
                params["width"], params["height"] = i["width"], i["height"]
        if "ckpt_name" in i or "unet_name" in i:
            params.setdefault("_model", str(i.get("ckpt_name") or i.get("unet_name")))
        if "lora_name" in i:
            weight = i.get("strength_model", i.get("strength", 1.0))
            params.setdefault("_loras", []).append(
                (str(i["lora_name"]), float(weight) if isinstance(weight, (int, float)) else 1.0)
            )
    if len(samplers) > 1:
        warnings.append("The graph has several samplers; the first one was used")
    return params, warnings


def _invoke(meta: dict[str, Any]) -> dict[str, Any]:
    p: dict[str, Any] = {
        "prompt": meta.get("positive_prompt") or "",
        "negative_prompt": meta.get("negative_prompt") or "",
    }
    for src, dst in (
        ("seed", "seed"),
        ("steps", "num_inference_steps"),
        ("cfg_scale", "guidance_scale"),
        ("width", "width"),
        ("height", "height"),
    ):
        if isinstance(meta.get(src), (int, float)):
            p[dst] = meta[src]
    model = meta.get("model")
    if isinstance(model, dict) and model.get("name"):
        p["_model"] = model["name"]
    for lo in meta.get("loras") or []:
        if isinstance(lo, dict):
            name = (lo.get("model") or lo.get("lora") or {}).get("name") or lo.get("name")
            if name:
                p.setdefault("_loras", []).append((str(name), float(lo.get("weight", 1.0))))
    return p


# --------------------------------------------------------------------------- installed models
def _norm(name: str) -> str:
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"\.(safetensors|ckpt|pt|pth|bin|gguf)$", "", name, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _installed(model_type: str) -> list[tuple[str, str | None]]:
    from gradient.model_manager.inventory import list_local_models

    try:
        return [(m.name, m.family) for m in list_local_models(model_type, with_sizes=False)]
    except Exception as e:
        logger.debug("Could not list %s: %s", model_type, e)
        return []


def match_installed(name: str, candidates: list[tuple[str, str | None]]):
    """(installed name, family) matching `name` by normalised name, or None."""
    want = _norm(name)
    if not want:
        return None
    exact = [c for c in candidates if _norm(c[0]) == want]
    if exact:
        return exact[0]
    near = [
        c for c in candidates if len(want) >= 6 and (want in _norm(c[0]) or _norm(c[0]) in want)
    ]
    return min(near, key=lambda c: abs(len(_norm(c[0])) - len(want))) if near else None


# --------------------------------------------------------------------------- the reader
def read_settings(data: bytes) -> dict[str, Any]:
    """What an image file says about how it was made, as GRADIENT settings."""
    texts, facts = raw_metadata(data)
    out: dict[str, Any] = {
        "source": None,
        "parameters": {},
        "lab": None,
        "warnings": [],
        "fields": {},
        "keys": sorted(texts),
        **{k: facts.get(k) for k in ("format", "width", "height")},
    }
    if "error" in facts:
        out["warnings"].append(facts["error"])
        return out
    warnings: list[str] = out["warnings"]

    if raw := texts.get("grad_parameters"):
        try:
            params = json.loads(raw)
        except ValueError:
            params = None
        if isinstance(params, dict):
            lab = {k.removeprefix("lab_"): params.pop(k) for k in LAB_KEYS if k in params}
            out.update(source="gradient", parameters=params, lab=lab or None)
            model = params.get("model_id")
            if model and not any(
                n == model for n, _ in _installed("diffusers") + _installed("checkpoints")
            ):
                warnings.append(f"The model '{model}' isn't installed here")
            return out

    params: dict[str, Any] = {}
    sampler_name: str | None = None
    if text := texts.get("parameters"):
        if text.lstrip().startswith("{"):  # Fooocus and others: JSON in "parameters"
            try:
                j = json.loads(text)
                params = _invoke(
                    {
                        "positive_prompt": j.get("prompt"),
                        "negative_prompt": j.get("negative_prompt"),
                        "seed": j.get("seed"),
                        "steps": j.get("steps"),
                        "cfg_scale": j.get("guidance_scale"),
                    }
                )
                out["source"] = "json"
            except ValueError:
                pass
        if out["source"] is None:
            params, fields = parse_a1111(text)
            out["fields"] = fields
            out["source"] = "a1111"
            params["prompt_syntax"] = "a1111"  # (word:1.2) weights mean what they meant there
            sampler_name = fields.get("Sampler")
            schedule = fields.get("Schedule type", "").lower()
            karras = False
            if sampler_name:
                lower = sampler_name.lower()
                karras = lower.endswith(" karras") or schedule == "karras"
                params["_sampler"] = A1111_SAMPLERS.get(lower.removesuffix(" karras"))
                if params["_sampler"] is None and "Scheduler" in sampler_name:
                    params["_sampler"] = sampler_name  # GRADIENT's own A1111 text
                if karras and params["_sampler"] == "DPMSolverMultistepScheduler":
                    params["_sampler"] = KARRAS_DPM
                else:
                    karras = False
                params["_sampler_name"] = sampler_name
            if schedule not in ("", "automatic", "normal") and not karras:
                warnings.append(f"Schedule type '{fields['Schedule type']}' isn't applied")
            if "SDE" in (sampler_name or ""):
                warnings.append(f"'{sampler_name}' becomes the plain multistep DPM-Solver")
            if fields.get("Model"):
                params["_model"] = fields["Model"]
            for key in ("Hires upscale", "Hires steps", "Hires upscaler"):
                if key in fields:
                    warnings.append("Hires fix isn't applied: this loads the first-pass settings")
                    break
            if "Clip skip" in fields and fields["Clip skip"] not in ("1",):
                warnings.append(f"Clip skip {fields['Clip skip']} isn't applied")
            for tag in _LORA_TAG.finditer(params.get("prompt", "")):
                weight = float(tag.group(2)) if tag.group(2) else 1.0
                params.setdefault("_loras", []).append((tag.group(1), weight))
            params["prompt"] = _LORA_TAG.sub("", params.get("prompt", "")).strip()
            # GRADIENT's own text lists LoRAs as "Lora: name:0.8; other:1"
            for part in (fields.get("Lora") or "").split(";"):
                name, _, w = part.strip().rpartition(":")
                if name:
                    try:
                        params.setdefault("_loras", []).append((name, float(w)))
                    except ValueError:
                        pass
    elif raw := texts.get("prompt"):
        try:
            graph = json.loads(raw)
        except ValueError:
            graph = None
        if isinstance(graph, dict):
            params, more = _comfy(graph)
            warnings.extend(more)
            out["source"] = "comfyui"
            sampler_name = params.get("_sampler_name")
    elif raw := texts.get("invokeai_metadata"):
        try:
            meta = json.loads(raw)
        except ValueError:
            meta = None
        if isinstance(meta, dict):
            params = _invoke(meta)
            out["source"] = "invokeai"
    if out["source"] is None:
        if texts:
            warnings.append(f"No settings this app understands (found: {', '.join(sorted(texts))})")
        return out

    # model, sampler and LoRAs against what is installed here
    family = None
    if model := params.pop("_model", None):
        found = match_installed(model, _installed("diffusers") + _installed("checkpoints"))
        if found:
            params["model_id"], family = found
            if _norm(found[0]) != _norm(model):
                warnings.append(f"Model '{model}' matched to '{found[0]}' by name")
        else:
            warnings.append(f"The model '{model}' isn't installed here: the current one stays")
    sampler = params.pop("_sampler", None)
    params.pop("_sampler_name", None)
    if sampler_name and not sampler:
        warnings.append(f"Sampler '{sampler_name}' has no equivalent here: the model's default")
    elif sampler:
        if family is None or family in DDPM_FAMILIES:
            params["scheduler_id"] = sampler
        else:
            warnings.append(f"Sampler '{sampler_name}' not used: this model keeps its own sampler")
    loras = params.pop("_loras", [])
    if loras:
        installed = _installed("lora")
        kept = []
        for name, weight in loras:
            found = match_installed(name, [(n, None) for n, _ in installed])
            if found:
                kept.append({"name": found[0], "weight": weight})
            else:
                warnings.append(f"LoRA '{name}' isn't installed here")
        if kept:
            params["loras"] = kept
    out["parameters"] = params
    return out
