# src/gradient/ai/lab/refocus.py
"""Refocus: move the focus of a picture, photographically, then let the model fill in.

A monocular depth model (Depth Anything V2 Small) gives each pixel's relative nearness, or,
without one, the marked region stands in for "near". The focal plane is the region's
nearness; every depth layer is blurred by its distance from that plane (premultiplied, far
to near, so blurred edges don't halo) and composited. Two places need the model afterwards,
returned as masks for the Explorer: **newly in focus** (in the focal plane but soft in the
picture: deblur there) and **revealed** (behind a blurred foreground edge, where the
picture has no background: redraw it).

Spatial guidance is the other kind of refocus, emphasis: stronger CFG inside a region and
weaker outside (`SpatialGuidance`, used by Explorer branches).
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gradient.core.config import get_setting
from gradient.core.device import get_device

from .explorer import _box_blur, _within, detail_ratio, laplacian_energy, mask_array
from .features import track_vision_model
from .fixer import _image, _mask_png
from .imaging import to_b64
from .models import RefocusRequest, RefocusResponse
from .probes import Probe, denoiser_of

logger = logging.getLogger(__name__)

DEPTH_DEFAULT = "depth-anything/Depth-Anything-V2-Small-hf"
LAYERS = 12  # depth layers for the defocus
_depth: dict[str, tuple] = {}


# --------------------------------------------------------------------------- depth
def _installed_depth() -> list[str]:
    try:
        from gradient.model_manager.inventory import list_local_models

        return [
            m.name
            for m in list_local_models("vision", with_sizes=False)
            if (m.family or "").startswith("depth")
        ]
    except Exception:
        return []


def unload_depth_models() -> list[str]:
    from gradient.core.resource_manager import resource_manager

    names = list(_depth)
    for name in names:
        _depth.pop(name, None)
        resource_manager.release(f"vision:{name}")
    return names


def load_depth_model(name: str | None = None):
    """(processor, model) of an installed depth model; never downloads on its own."""
    from gradient.model_manager.inventory import find_model_path

    candidates = [name] if name else [get_setting("lab.depth_model"), *_installed_depth()]
    for candidate in dict.fromkeys(c for c in candidates if c):
        if candidate in _depth:
            return candidate, *_depth[candidate]
        local = find_model_path(candidate, "vision")
        if not (local and local.is_dir()):
            continue
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(local)
        model = AutoModelForDepthEstimation.from_pretrained(local, dtype=torch.float32)
        model = model.to(get_device()).eval()
        _depth[candidate] = (processor, model)

        def drop(n: str = candidate) -> None:
            from gradient.core.resource_manager import resource_manager

            _depth.pop(n, None)
            resource_manager.release(f"vision:{n}")

        track_vision_model(candidate, model, drop)
        return candidate, processor, model
    return None, None, None


def nearness(img: Image.Image, name: str | None = None) -> tuple[np.ndarray | None, str | None]:
    """(H, W) relative nearness in [0, 1] (1 = nearest) and the model's name, or (None, None)
    when no depth model is installed."""
    model_name, processor, model = load_depth_model(name)
    if model is None:
        return None, None
    inputs = processor(images=img, return_tensors="pt").to(get_device())
    with torch.no_grad():
        pred = model(**inputs).predicted_depth  # relative inverse depth: larger = nearer
    pred = F.interpolate(pred[:, None].float(), size=(img.height, img.width), mode="bicubic")
    d = pred[0, 0].cpu().numpy()
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32), model_name


# --------------------------------------------------------------------------- defocus
def defocus(
    img: np.ndarray, near: np.ndarray, focus: float, aperture: float, depth_of_field: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layered lens blur: (image, blur radius per pixel, revealed-background weight).

    Layers far→near, each blurred by its distance from the focal plane, premultiplied and
    composited "over" the farther ones; dividing by the total coverage fills the gaps
    behind blurred foreground edges with the nearby background's colours."""
    h, w = near.shape
    radius = aperture * np.clip(np.abs(near - focus) - depth_of_field, 0, None)
    radius /= max(1e-6, 1 - depth_of_field)
    edges = np.linspace(0, 1, LAYERS + 1)
    index = np.clip(np.digitize(near, edges) - 1, 0, LAYERS - 1)
    color = np.zeros_like(img)
    alpha = np.zeros((h, w), np.float32)
    revealed = np.zeros((h, w), np.float32)
    for i in range(LAYERS):  # far (small nearness) first
        m = (index == i).astype(np.float32)
        if not m.any():
            continue
        r = int(
            round(
                aperture
                * max(0.0, abs((edges[i] + edges[i + 1]) / 2 - focus) - depth_of_field)
                / max(1e-6, 1 - depth_of_field)
                / 2
            )
        )
        a = _box_blur(m, r) if r > 0 else m
        c = np.stack(
            [_box_blur(img[..., k] * m, r) if r > 0 else img[..., k] * m for k in range(3)], -1
        )
        # a blurred edge over little behind it: background the picture doesn't have
        revealed = np.maximum(revealed, (a * (1 - a) * 4) * (1 - alpha))
        color = c + color * (1 - a[..., None])
        alpha = a + alpha * (1 - a)
    out = color / np.maximum(alpha, 1e-4)[..., None]
    return out.clip(0, 255), radius, revealed


def _detail_map(img: Image.Image, radius: int) -> np.ndarray:
    g = np.asarray(img.convert("L"), np.float32)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(
        4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    )
    return _box_blur(lap, radius)


def refocus(request: RefocusRequest) -> RefocusResponse:
    started = time.time()
    img = _image(request.image_base64)
    w, h = img.size
    region = mask_array(request.mask_base64, w, h) if request.mask_base64 else None
    near, model_name = (None, None)
    note = None
    if request.use_depth:
        near, model_name = nearness(img, request.depth_model)
        if near is None:
            note = (
                "No depth model installed (Models tab → Vision → Depth Anything V2 Small): "
                "focused on the marked region instead"
            )
    if near is None:  # the region is the near plane, softly
        if region is None:
            raise ValueError("Mark what should be in focus, or install a depth model")
        near = np.clip(_box_blur(region, max(2, min(w, h) // 24)), 0, 1)
        focus = 1.0
    elif region is not None and (region > 0.5).any():
        focus = float(np.median(near[region > 0.5]))
    else:
        focus = float(near[h // 2, w // 2])
    if request.focus is not None:
        focus = request.focus
    aperture = request.aperture * max(w, h) / 512  # the radius scales with the picture
    src = np.asarray(img, np.float32)
    out, radius, revealed = defocus(src, near, focus, aperture, request.depth_of_field)
    result = Image.fromarray(out.round().astype(np.uint8), "RGB")

    # newly in focus: in the focal plane, but soft in the picture
    sharp = radius < 1
    detail = _detail_map(img, max(2, min(w, h) // 64))
    soft = detail < 0.5 * float(np.median(detail[sharp])) if sharp.any() else np.zeros_like(sharp)
    focus_mask = (sharp & soft).astype(np.float32)
    if region is not None:
        focus_mask *= _within(region > 0.5, max(4, min(w, h) // 32))
    reveal_mask = _within(revealed > 0.15, 4).astype(np.float32)
    depth_img = Image.fromarray((near * 255).round().astype(np.uint8), "L")  # near = white
    return RefocusResponse(
        image_base64=to_b64(result),
        width=w,
        height=h,
        focus=round(focus, 3),
        depth_base64=to_b64(depth_img),
        depth_model=model_name,
        in_focus_mask_base64=_mask_png(focus_mask) if focus_mask.sum() > 16 else None,
        revealed_mask_base64=_mask_png(reveal_mask) if reveal_mask.sum() > 16 else None,
        sharpness=round(detail_ratio(laplacian_energy(result), laplacian_energy(img)), 3),
        note=note,
        parameters={
            "explore_picture": True,
            "refocus": {
                "focus": round(focus, 3),
                "aperture": request.aperture,
                "depth_of_field": request.depth_of_field,
                "depth_model": model_name,
            },
        },
        performance_ms=(time.time() - started) * 1000,
    )


# --------------------------------------------------------------------------- spatial guidance
class SpatialGuidance(Probe):
    """CFG that varies over the image: `inside` in the region and `outside` elsewhere
    (absolute guidance scales; None keeps the pipeline's own). Works where the pipeline
    batches the unconditional and conditional predictions (SD 1.x, SDXL, SD 3.x): the
    conditional half is rescaled so the pipeline's own formula gives the spatial result."""

    def __init__(self, mask: torch.Tensor, inside: float | None, outside: float | None) -> None:
        self.mask = mask  # (1, 1, h, w) soft, latent resolution
        self.inside = inside
        self.outside = outside
        self.handle = None
        self.pipe = None
        self.applied = 0

    def attach(self, pipe, entry, total_steps, kwargs):
        self.pipe = pipe

        def hook(_module, _inputs, output):
            out = (
                output[0]
                if isinstance(output, (tuple, list))
                else getattr(output, "sample", output)
            )
            if not torch.is_tensor(out) or out.ndim != 4 or out.shape[0] % 2:
                return None
            w = float(getattr(self.pipe, "_guidance_scale", 1.0) or 1.0)
            if w <= 1 or not getattr(self.pipe, "do_classifier_free_guidance", True):
                return None
            m = F.interpolate(
                self.mask.to(out.device, torch.float32), size=out.shape[-2:], mode="bilinear"
            )
            target = (self.inside if self.inside is not None else w) * m + (
                self.outside if self.outside is not None else w
            ) * (1 - m)
            u, c = out.float().chunk(2)
            c = u + (target / w) * (c - u)
            new = torch.cat([u, c]).to(out.dtype)
            self.applied += 1
            if isinstance(output, tuple):
                return (new, *output[1:])
            if isinstance(output, list):
                return [new, *output[1:]]
            if hasattr(output, "sample"):
                output.sample = new
                return output
            return new

        self.handle = denoiser_of(pipe).register_forward_hook(hook)

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
