# src/gradient/ai/lab/depth.py
"""Monocular depth for the Lab (Refocus): relative nearness per pixel, 1 = nearest.

Two kinds of installed models (Models tab → Vision), never downloaded on their own:

- **Depth Anything V2** (transformers, e.g. depth-anything/Depth-Anything-V2-Small-hf): predicts
  relative inverse depth (larger = nearer).
- **Depth Anything 3** (e.g. depth-anything/DA3-SMALL, DA3-BASE, DA3MONO-LARGE): a folder with
  config.json and model.safetensors, run with the network code vendored in
  gradient/vendor/depth_anything_3 (Apache-2.0, the same subset as the TextureMapGen package).
  It predicts up-to-scale depth (larger = farther), and the mono and metric models a sky score.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gradient.core.config import get_setting
from gradient.core.device import get_device

from .features import track_vision_model

logger = logging.getLogger(__name__)

VENDOR = Path(__file__).resolve().parents[2] / "vendor"
DA3_CONFIGS = VENDOR / "depth_anything_3" / "configs"
DA3_RES = 504  # long side the official DA3 pipeline works at
DA3_PATCH = 14
SKY_THRESHOLD = 0.3  # as the official mono post-process
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: name -> ("da2", processor, model) or ("da3", None, net)
_models: dict[str, tuple[str, Any, Any]] = {}


# --------------------------------------------------------------------------- finding models
def da3_arch(folder: Path) -> str | None:
    """The DA3 config a folder's weights belong to (da3-small, da3mono-large, ...), from its
    config.json ("model_name", as the official checkpoints save it) or its name; None if it
    isn't a DA3 model."""
    known = {p.stem for p in DA3_CONFIGS.glob("*.yaml")}
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        config = {}
    if isinstance(config, dict):
        if isinstance(config.get("model_type"), str):
            return None  # a transformers model (Depth Anything V2 and others)
        for key in ("model_name", "preset", "name"):
            value = config.get(key)
            if isinstance(value, str) and value.lower().replace("-1.1", "") in known:
                return value.lower().replace("-1.1", "")
    stem = folder.name.lower().replace("_", "-").replace("-1.1", "")
    for arch in sorted(known, key=len, reverse=True):  # da3mono-large before da3-large
        if stem.endswith(arch) or stem.startswith(arch):
            return arch
    return None


def installed_depth_models() -> list[str]:
    """Names of installed depth models (vision folder): Depth Anything V2 and 3."""
    try:
        from gradient.model_manager.inventory import find_model_path, list_local_models

        names = []
        for m in list_local_models("vision", with_sizes=False):
            family = (m.family or "").lower()
            path = find_model_path(m.name, "vision")
            if family.startswith("depth") or (path and path.is_dir() and da3_arch(path)):
                names.append(m.name)
        return names
    except Exception:
        return []


def unload_depth_models() -> list[str]:
    from gradient.core.resource_manager import resource_manager

    names = list(_models)
    for name in names:
        _models.pop(name, None)
        resource_manager.release(f"vision:{name}")
    return names


# --------------------------------------------------------------------------- loading
def _vendored():
    """Import the vendored Depth Anything 3 package (its code imports depth_anything_3.*)."""
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import depth_anything_3  # noqa: F401
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf

    return create_object, OmegaConf


def strip_wrapper(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Hugging Face DA3 checkpoints hold the API wrapper's state dict ("model.*")."""
    return {k.removeprefix("model."): v for k, v in state.items()}


def load_da3(folder: Path, arch: str):
    """The DA3 network for `arch` with the folder's model.safetensors."""
    from safetensors.torch import load_file

    weights = folder / "model.safetensors"
    if not weights.is_file():
        raise ValueError(
            f"{folder.name} has no model.safetensors (a Depth Anything 3 folder needs it)"
        )
    create_object, omegaconf = _vendored()
    net = create_object(omegaconf.load(DA3_CONFIGS / f"{arch}.yaml")).eval()
    state = strip_wrapper(load_file(str(weights)))
    missing, unexpected = net.load_state_dict(state, strict=False)
    # the any-view models' DualDPT head ties some convolutions: stored once, loaded once
    own = net.state_dict()
    loaded = {own[k].data_ptr() for k in state if k in own}
    missing = [k for k in missing if own[k].data_ptr() not in loaded]
    if missing:
        raise ValueError(
            f"{len(missing)} weights missing for {arch} (first: {missing[:3]}): "
            "is this folder's checkpoint another DA3 model?"
        )
    if unexpected:
        logger.info("%s: %d unused checkpoint entries", folder.name, len(unexpected))
    return net


def load_depth_model(name: str | None = None) -> tuple[str | None, str | None, Any, Any]:
    """(name, kind, processor, model) of an installed depth model, or Nones."""
    from gradient.model_manager.inventory import find_model_path

    candidates = [name] if name else [get_setting("lab.depth_model"), *installed_depth_models()]
    for candidate in dict.fromkeys(c for c in candidates if c):
        if candidate in _models:
            return candidate, *_models[candidate]
        local = find_model_path(candidate, "vision")
        if not (local and local.is_dir()):
            continue
        arch = da3_arch(local)
        if arch:
            kind, processor, model = "da3", None, load_da3(local, arch)
        else:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            kind = "da2"
            processor = AutoImageProcessor.from_pretrained(local)
            model = AutoModelForDepthEstimation.from_pretrained(local, dtype=torch.float32)
        model = model.to(get_device()).eval()
        _models[candidate] = (kind, processor, model)

        def drop(n: str = candidate) -> None:
            from gradient.core.resource_manager import resource_manager

            _models.pop(n, None)
            resource_manager.release(f"vision:{n}")

        track_vision_model(candidate, model, drop)
        return candidate, kind, processor, model
    return None, None, None, None


# --------------------------------------------------------------------------- running
def da3_size(width: int, height: int, res: int = DA3_RES) -> tuple[int, int]:
    """The DA3 input size: the longer side `res`, both sides multiples of 14."""
    scale = res / max(width, height)
    w = max(DA3_PATCH, round(width * scale / DA3_PATCH) * DA3_PATCH)
    h = max(DA3_PATCH, round(height * scale / DA3_PATCH) * DA3_PATCH)
    return w, h


def run_da3(net, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """One image through the network, as the TextureMapGen exporter does: backbone, then head
    (x: (1, 3, H, W), normalised). Returns depth and, where the model has them, sky and depth_conf."""
    h, w = x.shape[-2:]
    with torch.no_grad():
        feats, _ = net.backbone(
            x[:, None], cam_token=None, export_feat_layers=[], ref_view_strategy="first"
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = net.head(feats, h, w, patch_start_idx=0)
    return {k: v.reshape(1, 1, h, w) for k, v in out.items() if k in ("depth", "sky", "depth_conf")}


def _normalise(near: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(near, 1), np.percentile(near, 99)
    return np.clip((near - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def da3_nearness(net, img: Image.Image) -> np.ndarray:
    """Relative nearness from a DA3 network: inverse depth, sky farthest, normalised."""
    w, h = da3_size(img.width, img.height)
    arr = np.asarray(img.convert("RGB").resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255
    arr = (arr - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(get_device())
    out = run_da3(net, x)
    depth = out["depth"].float().clamp_min(1e-6)
    near = 1 / depth
    if "sky" in out:  # the sky is the farthest thing in the picture
        near = torch.where(out["sky"].float() > SKY_THRESHOLD, near.amin(), near)
    near = F.interpolate(near, size=(img.height, img.width), mode="bicubic", align_corners=False)
    return _normalise(near[0, 0].cpu().numpy())


def da2_nearness(processor, model, img: Image.Image) -> np.ndarray:
    inputs = processor(images=img, return_tensors="pt").to(get_device())
    with torch.no_grad():
        pred = model(**inputs).predicted_depth  # relative inverse depth: larger = nearer
    pred = F.interpolate(pred[:, None].float(), size=(img.height, img.width), mode="bicubic")
    return _normalise(pred[0, 0].cpu().numpy())


def given_nearness(b64: str, width: int, height: int) -> np.ndarray:
    """A depth image (white = near; 8 or 16 bit grey, or RGB) as nearness in [0, 1] at the
    picture's size, its range stretched."""
    import base64
    import io

    data = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    try:
        img = Image.open(io.BytesIO(base64.b64decode(data)))
        img.load()
    except Exception as e:
        raise ValueError(f"Could not read the depth image: {e}") from e
    if img.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(img, np.float32)
    else:
        a = np.asarray(img.convert("L"), np.float32)
    a = np.asarray(Image.fromarray(a).resize((width, height), Image.BILINEAR), np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.full_like(a, 0.5)


def nearness(img: Image.Image, name: str | None = None) -> tuple[np.ndarray | None, str | None]:
    """(H, W) relative nearness in [0, 1] (1 = nearest) and the model's name, or (None, None)
    when no depth model is installed."""
    model_name, kind, processor, model = load_depth_model(name)
    if model is None:
        return None, None
    if kind == "da3":
        return da3_nearness(model, img), model_name
    return da2_nearness(processor, model, img), model_name
