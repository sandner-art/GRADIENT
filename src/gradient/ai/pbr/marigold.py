# src/gradient/ai/pbr/marigold.py
"""Marigold (prs-eth, ETH Zürich): diffusion-based normals and intrinsic image decomposition
(albedo, roughness, metallicity) as a map method next to the Texture Map Generator's networks.

The checkpoints are diffusers pipelines (MarigoldNormalsPipeline, MarigoldIntrinsicsPipeline)
kept in models/vision, so they don't appear among the render models. Normals come in camera
space with X right, Y up and Z towards the viewer: the OpenGL convention of the normal maps.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from gradient.core.device import get_device

logger = logging.getLogger(__name__)

KINDS = {"MarigoldNormalsPipeline": "normals", "MarigoldIntrinsicsPipeline": "intrinsics"}
_pipes: dict[str, Any] = {}


def _class_of(path: Path) -> str | None:
    try:
        return json.loads((path / "model_index.json").read_text(encoding="utf-8")).get(
            "_class_name"
        )
    except (OSError, ValueError):
        return None


def installed() -> dict[str, list[str]]:
    """Marigold checkpoints in models/vision by kind."""
    from gradient.model_manager.inventory import find_model_path, list_model_names

    out: dict[str, list[str]] = {"normals": [], "intrinsics": []}
    for name in list_model_names("vision"):
        path = find_model_path(name, "vision")
        kind = KINDS.get(_class_of(path) or "") if path and path.is_dir() else None
        if kind:
            out[kind].append(name)
    return out


def _load(name: str):
    if name in _pipes:
        return _pipes[name]
    import diffusers

    from gradient.ai.lab.features import track_vision_model
    from gradient.model_manager.inventory import find_model_path

    path = find_model_path(name, "vision")
    cls = getattr(diffusers, _class_of(path) or "", None) if path else None
    if cls is None:
        raise ValueError(f"{name} is not a Marigold checkpoint in models/vision")
    device = get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    variant = "fp16" if dtype == torch.float16 and any(path.rglob("*.fp16.safetensors")) else None
    pipe = cls.from_pretrained(path, torch_dtype=dtype, variant=variant).to(device)
    pipe.set_progress_bar_config(disable=True)
    _pipes[name] = pipe

    def drop(n: str = name) -> None:
        from gradient.core.resource_manager import resource_manager

        _pipes.pop(n, None)
        resource_manager.release(f"vision:{n}")

    track_vision_model(name, pipe.unet, drop)
    return pipe


def unload() -> list[str]:
    from gradient.core.resource_manager import resource_manager

    names = list(_pipes)
    for name in names:
        _pipes.pop(name, None)
        resource_manager.release(f"vision:{name}")
    return names


def _to_srgb(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(np.clip(a, 0, 1), 1 / 2.4) - 0.055)


def predict(
    img: np.ndarray,
    normals_model: str | None = None,
    intrinsics_model: str | None = None,
    steps: int | None = None,
    ensemble: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """img (H, W, 3) float 0..1 -> {normal (unit, OpenGL), albedo (sRGB), rough, metal, models}
    with whatever the installed checkpoints give."""
    have = installed()
    n_name = normals_model or (have["normals"][0] if have["normals"] else None)
    i_name = intrinsics_model or (have["intrinsics"][0] if have["intrinsics"] else None)
    if not n_name and not i_name:
        raise ValueError(
            "No Marigold checkpoint installed: download Marigold Normals (and Marigold IID "
            "Appearance) in the Models tab → Vision"
        )
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8), "RGB")
    out: dict[str, Any] = {"models": []}

    def run(name: str):
        pipe = _load(name)
        generator = torch.Generator("cpu").manual_seed(seed)
        r = pipe(
            pil,
            num_inference_steps=steps,
            ensemble_size=ensemble,
            generator=generator,
            output_type="np",
        )
        out["models"].append(name)
        return pipe, np.asarray(r.prediction, np.float32)

    if n_name:
        _, pred = run(n_name)
        n = pred[0]
        out["normal"] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    if i_name:
        pipe, pred = run(i_name)
        props = dict(pipe.config.get("target_properties") or {})
        names = props.get("target_names") or ["albedo"]
        for i, target in enumerate(names[: len(pred)]):
            arr = pred[i]
            spec = props.get(target) or {}
            subs = spec.get("sub_target_names") or []
            if any(subs):
                for c, sub in enumerate(subs[:3]):
                    if sub:
                        out[sub] = arr[..., c]
            else:
                out[target] = _to_srgb(arr) if spec.get("prediction_space") == "linear" else arr
        if "roughness" in out:
            out["rough"] = out.pop("roughness")
        if "metallicity" in out:
            out["metal"] = out.pop("metallicity")
    return out
