# src/gradient/ai/lab/refocus.py
"""Refocus: move the focus of a picture, photographically, then let the model fill in.

A monocular depth model (Depth Anything V2 or 3, see `depth`) gives each pixel's relative
nearness, or,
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

from .depth import given_nearness, nearness
from .explorer import _box_blur, _within, detail_ratio, laplacian_energy, mask_array
from .fixer import _image, _mask_png
from .imaging import to_b64
from .models import RefocusRequest, RefocusResponse
from .probes import GuidancePairs, Probe, denoiser_call, denoiser_of, output_tensor, with_output

logger = logging.getLogger(__name__)

LAYERS = 12  # depth layers for the defocus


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
    if request.depth_base64:
        near, model_name = given_nearness(request.depth_base64, w, h), request.depth_label
    elif request.use_depth:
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
    (absolute guidance scales; None keeps the pipeline's own). The mask is at image (or latent)
    resolution, (1, 1, h, w), soft.

    Wherever the pipeline makes an unconditional prediction (`GuidancePairs`), one prediction is
    rescaled so that the pipeline's own formula, u + w·(c − u), gives u + target·(c − u):
    batched (SD 1.x, SDXL, SD 3.x), the conditional half; two calls (a guider, as FLUX.3 base, or
    true CFG), the unconditional call, u' = (u·(1 − target) + c·(target − w)) / (1 − w).
    Packed latent tokens (FLUX-style) take the mask pooled over each token's patch. `applied`
    counts the predictions changed; `unfit` those whose layout the mask couldn't be laid on."""

    def __init__(self, mask: torch.Tensor, inside: float | None, outside: float | None) -> None:
        self.mask = mask
        self.inside = inside
        self.outside = outside
        self.handle = None
        self.pipe = None
        self.pairs: GuidancePairs | None = None
        self.size: tuple[int, int] | None = None
        self.true_cfg: float | None = None
        self.applied = 0
        self.unfit = 0

    def _weights(self, out: torch.Tensor) -> tuple[torch.Tensor, int] | None:
        """The region's weight laid over the prediction's layout, and how many of its leading
        positions it covers (packed tokens may be followed by reference-image tokens)."""
        mask = self.mask.to(out.device, torch.float32)
        if out.ndim == 4:
            return F.interpolate(mask, size=out.shape[-2:], mode="bilinear"), out.shape[-1]
        if out.ndim != 3:
            return None
        from gradient.ai.diffusion.flux2_tokens import token_ops

        height, width = self.size or tuple(mask.shape[-2:])
        factor = int(getattr(token_ops(self.pipe), "vae_scale_factor", 8)) * 2
        h, w = height // factor, width // factor
        if h < 1 or w < 1 or out.shape[1] < h * w:
            return None
        pooled = F.interpolate(mask, size=(h, w), mode="area")  # 2x2 latent patches, row-major
        return pooled.reshape(1, h * w, 1), h * w

    def _target(self, m: torch.Tensor, w: float) -> torch.Tensor:
        inside = self.inside if self.inside is not None else w
        outside = self.outside if self.outside is not None else w
        return inside * m + outside * (1 - m)

    def attach(self, pipe, entry, total_steps, kwargs):
        self.pipe = pipe
        self.pairs = pairs = GuidancePairs(pipe, kwargs)
        height, width = kwargs.get("height"), kwargs.get("width")
        self.size = (int(height), int(width)) if height and width else None
        true_cfg = kwargs.get("true_cfg_scale")
        self.true_cfg = float(true_cfg) if isinstance(true_cfg, (int, float)) else None

        def hook(_module, args, call_kwargs, output):
            out = output_tensor(output)
            if out is None:
                return None
            x, t = denoiser_call(args, call_kwargs)
            w = self.true_cfg if self.true_cfg is not None else pairs.scale()
            if pairs.batched(x, t):
                cond = None
            else:
                cond = pairs.conditional_before(x, t, out)
                if cond is None:
                    return None
            if w <= 1:
                return None
            laid = self._weights(out)
            if laid is None:
                self.unfit += 1
                return None
            m, n = laid
            target = self._target(m, w)
            new = out.float().clone()
            # packed tokens: only the image's own tokens (the first n), not reference tokens
            part = (slice(None), slice(0, n)) if out.ndim == 3 else (slice(None),)
            if cond is None:  # batched: rescale the conditional half (a view of `new`)
                u, c = new.chunk(2)
                c[part] = u[part] + (target / w) * (c[part] - u[part])
            else:  # two calls: rescale the unconditional call
                u, c = new[part], cond.float()[part]
                new[part] = (u * (1 - target) + c * (target - w)) / (1 - w)
            self.applied += 1
            return with_output(output, new.to(out.dtype))

        self.handle = denoiser_of(pipe).register_forward_hook(hook, with_kwargs=True)

    def on_step_end(self, pipe, step, timestep, cb_kwargs):
        if self.pairs is not None:
            self.pairs.reset()
        return cb_kwargs

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
