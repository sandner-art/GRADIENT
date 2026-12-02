# src/gradient/gallery/metadata.py
"""Metadata written into GRADIENT's PNGs.

Every image carries two text chunks:

* `grad_parameters`: the full JSON of the generation (exact reproduction in GRADIENT);
* `parameters`: the A1111-style summary that most image tools read (Kurator, ArtAgents,
  image viewers, Civitai...), e.g.

      a red lighthouse on a rocky coast
      Negative prompt: blurry
      Steps: 25, Sampler: DPMSolverMultistep, CFG scale: 7.0, Seed: 42, Size: 512x512,
      Model: sd15-base, Lora: detail-tweaker:0.8, Version: GRADIENT 0.5.0
"""

from __future__ import annotations

import json
import zlib
from typing import Any

from PIL.PngImagePlugin import PngInfo


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("gradient-workbench")
    except Exception:
        return "dev"


def _clean(value: Any) -> str:
    # A1111 separates fields with ", " and keys with ": "; keep values on one line
    return str(value).replace("\n", " ").strip()


def a1111_parameters(params: dict[str, Any]) -> str:
    """A1111-compatible `parameters` text for a generation's parameter dict."""
    # the prompts as rendered (styles applied), as A1111 writes them
    lines = [_clean(params.get("styled_prompt") or params.get("prompt") or "")]
    negative = params.get("styled_negative_prompt") or params.get("negative_prompt")
    if negative:
        lines.append(f"Negative prompt: {_clean(negative)}")
    fields: list[tuple[str, Any]] = [
        ("Steps", params.get("num_inference_steps")),
        ("Sampler", params.get("scheduler_id") or "default"),
        ("CFG scale", params.get("guidance_scale")),
        ("Seed", params.get("seed")),
    ]
    if params.get("width") and params.get("height"):
        fields.append(("Size", f"{params['width']}x{params['height']}"))
    fields.append(("Model", params.get("model_id")))
    if params.get("vae_id"):
        fields.append(("VAE", params["vae_id"]))
    loras = params.get("loras_used") or params.get("loras") or []
    if loras:
        fields.append(
            (
                "Lora",
                "; ".join(
                    f"{lo.get('name')}:{float(lo.get('weight', 1.0)):g}"
                    for lo in loras
                    if isinstance(lo, dict)
                ),
            )
        )
    if params.get("strength") is not None:
        fields.append(("Denoising strength", params["strength"]))
    if params.get("family"):
        fields.append(("Model family", params["family"]))
    if params.get("quantization") not in (None, "", "none"):
        fields.append(("Quantization", params["quantization"]))
    fields.append(("Version", f"GRADIENT {_version()}"))
    lines.append(", ".join(f"{k}: {_clean(v)}" for k, v in fields if v is not None and v != ""))
    return "\n".join(lines)


def settings_texts(params: dict[str, Any]) -> dict[str, str]:
    """The text chunks every GRADIENT PNG carries (see the module docstring)."""
    return {
        "grad_parameters": json.dumps(params, default=str),
        "parameters": a1111_parameters(params),
    }


def png_info(params: dict[str, Any]) -> PngInfo:
    info = PngInfo()
    for key, value in settings_texts(params).items():
        info.add_text(key, value)
    return info


# --------------------------------------------------------------------------- PNG text chunks
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_TEXT_CHUNKS = (b"tEXt", b"zTXt", b"iTXt")
_MAX_TEXT = 8 * 1024 * 1024  # per chunk, decompressed


def _chunks(data: bytes):
    """(type, body, start, end) of each chunk of a PNG; stops at IEND or damage."""
    pos = len(PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        end = pos + 12 + length
        if end > len(data):
            return
        yield kind, data[pos + 8 : pos + 8 + length], pos, end
        if kind == b"IEND":
            return
        pos = end


def _inflate(raw: bytes) -> bytes:
    d = zlib.decompressobj()
    out = d.decompress(raw, _MAX_TEXT)
    if d.unconsumed_tail:
        raise ValueError("text chunk too large")
    return out


def _text_of(kind: bytes, body: bytes) -> tuple[str, str] | None:
    key, sep, rest = body.partition(b"\0")
    if not sep:
        return None
    name = key.decode("latin-1")
    try:
        if kind == b"tEXt":
            return name, rest.decode("latin-1")
        if kind == b"zTXt":
            return name, _inflate(rest[1:]).decode("latin-1")
        # iTXt: compression flag, method, language\0, translated keyword\0, text (UTF-8)
        compressed = rest[:1] == b"\x01"
        _lang, _, rest = rest[2:].partition(b"\0")
        _translated, _, text = rest.partition(b"\0")
        return name, (_inflate(text) if compressed else text).decode("utf-8", "replace")
    except (ValueError, zlib.error):
        return None


def png_texts(data: bytes) -> dict[str, str]:
    """The text chunks of a PNG ({} if it isn't one). Reads no pixels."""
    if not data.startswith(PNG_SIGNATURE):
        return {}
    texts: dict[str, str] = {}
    for kind, body, _start, _end in _chunks(data):
        if kind in _TEXT_CHUNKS and (item := _text_of(kind, body)):
            texts.setdefault(item[0], item[1])
    return texts


def _chunk(kind: bytes, body: bytes) -> bytes:
    return (
        len(body).to_bytes(4, "big")
        + kind
        + body
        + (zlib.crc32(kind + body) & 0xFFFFFFFF).to_bytes(4, "big")
    )


def add_png_texts(data: bytes, texts: dict[str, str]) -> bytes:
    """The PNG with these text chunks (replacing chunks of the same name), pixels untouched.
    Returns the data unchanged if it isn't a PNG."""
    if not data.startswith(PNG_SIGNATURE):
        return data
    kept, iend = [], None
    for kind, body, start, end in _chunks(data):
        if kind == b"IEND":
            iend = start
            break
        if kind in _TEXT_CHUNKS and (item := _text_of(kind, body)) and item[0] in texts:
            continue
        kept.append(data[start:end])
    if iend is None:
        return data
    new = []
    for key, value in texts.items():
        try:
            new.append(_chunk(b"tEXt", key.encode("latin-1") + b"\0" + value.encode("latin-1")))
        except UnicodeEncodeError:  # iTXt, uncompressed, UTF-8
            new.append(_chunk(b"iTXt", key.encode("latin-1") + b"\0\0\0\0\0" + value.encode()))
    return PNG_SIGNATURE + b"".join(kept) + b"".join(new) + data[iend:]


def output_fields(params: dict[str, Any]) -> dict[str, Any]:
    """Columns of GeneratedOutput that are copied out of the parameters for filtering."""

    def as_int(v):
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "model_id": params.get("model_id"),
        "prompt": params.get("prompt"),
        "seed": as_int(params.get("seed")),
        "width": as_int(params.get("width")),
        "height": as_int(params.get("height")),
    }
