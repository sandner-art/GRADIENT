# src/gradient/ai/lab/fixer.py
"""Zoom in: fix details at the model's own resolution, deblur, and upscale by tiles.

All three stand on the Explorer's lock to any image. A picture gets its own trajectory
(its latent noised to each step's level), branches start from a chosen step with the
region's coarse structure kept (lock_low), and every pixel outside the region stays
exactly. Only the detail is the model's.

- **Zoom** crops the region with some context and upscales it to the model's size; the
  Explorer then works on the crop (measure, branch, compare), and **paste** fits the chosen
  branch back: downscaled, its broad colour shift removed, feathered inside the region.
- **Deblur** is the same branch at scale 1: the blurry picture's coarse structure is right,
  only its fine detail is missing.
- **Upscale** enlarges the whole picture and redraws it tile by tile at the model's size;
  each tile keeps the pixels its finished neighbours already drew in the overlap.
"""

from __future__ import annotations

import base64
import io
import math
import time

import numpy as np
from PIL import Image

from gradient.core.jobs import check_cancelled, report_progress

from .explorer import (
    _b64_data,
    _box_blur,
    _branch,
    _effective_request,
    _within,
    detail_ratio,
    laplacian_energy,
    mask_array,
    pixel_mask,
    trajectory_from_image,
)
from .imaging import to_b64
from .models import (
    ExploreBase,
    ExploreOp,
    FixCanvasRequest,
    FixCanvasResponse,
    FixPasteRequest,
    FixPasteResponse,
    FixUpscaleRequest,
    FixUpscaleResponse,
    FixZoomRequest,
    FixZoomResponse,
)

MIN_CROP = 32  # px: smaller regions get this much room anyway


def _image(b64: str) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(base64.b64decode(_b64_data(b64))))
        img.load()
    except Exception as e:
        raise ValueError(f"Could not read the image: {e}") from e
    return img.convert("RGB")


def _mask_png(mask: np.ndarray) -> str:
    img = Image.fromarray((np.clip(mask, 0, 1) * 255).round().astype(np.uint8), "L")
    return "data:image/png;base64," + to_b64(img)


def _round(v: float, multiple: int = 16) -> int:
    return max(multiple * 4, int(round(v / multiple)) * multiple)


def region_box(
    mask: np.ndarray, context: float, min_size: int = MIN_CROP
) -> tuple[int, int, int, int]:
    """The region's bounding box grown by `context` × its longer side on every side, at least
    `min_size` across, moved (not cut) to stay inside the image where it fits."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask > 0.5)
    if not len(xs):
        raise ValueError("The region is empty: draw it on the image first")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    pad = context * max(x1 - x0, y1 - y0)
    box = []
    for lo, hi, limit in ((x0, x1, w), (y0, y1, h)):
        size = min(limit, max(min_size, round(hi - lo + 2 * pad)))
        start = round((lo + hi) / 2 - size / 2)
        start = min(max(0, start), limit - size)
        box += [start, start + size]
    return box[0], box[2], box[1], box[3]


def zoom(request: FixZoomRequest) -> FixZoomResponse:
    """The region with context, upscaled so its longer side is the model's size."""
    img = _image(request.image_base64)
    mask = mask_array(request.mask_base64, img.width, img.height)
    x0, y0, x1, y1 = region_box(mask, request.context)
    w, h = x1 - x0, y1 - y0
    factor = min(request.max_factor, max(1.0, request.size / max(w, h)))
    width, height = _round(w * factor), _round(h * factor)
    crop = img.crop((x0, y0, x1, y1)).resize((width, height), Image.Resampling.LANCZOS)
    region = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8), "L")
    region = np.asarray(region.resize((width, height), Image.Resampling.BILINEAR), np.float32)
    return FixZoomResponse(
        image_base64=to_b64(crop),
        mask_base64=_mask_png(region / 255),
        box=[x0, y0, x1, y1],
        factor=round(width / w, 3),
        width=width,
        height=height,
    )


def sharpness_ratio(new: Image.Image, old: Image.Image, mask: np.ndarray) -> float | None:
    """Fine detail of `new` in the region compared with `old` (1 = as sharp)."""
    return round(detail_ratio(laplacian_energy(new, mask), laplacian_energy(old, mask)), 3)


def paste(request: FixPasteRequest) -> FixPasteResponse:
    """Fit a fixed crop back into the image: only the region changes, feathered inside it."""
    img = _image(request.image_base64)
    x0, y0, x1, y1 = request.box
    if not (0 <= x0 < x1 <= img.width and 0 <= y0 < y1 <= img.height):
        raise ValueError(f"The box {request.box} is outside the {img.width}×{img.height} image")
    patch = _image(request.patch_base64).resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    base = np.asarray(img, np.float32)
    new = base.copy()
    new[y0:y1, x0:x1] = np.asarray(patch, np.float32)
    in_box = np.zeros(base.shape[:2], np.float32)
    in_box[y0:y1, x0:x1] = 1
    region = mask_array(request.mask_base64, img.width, img.height) * in_box
    if request.match_colour > 0:  # the broad colour/brightness shift, blurred: detail stays
        radius = max(4, max(x1 - x0, y1 - y0) // 12)
        diff = new - base
        shift = np.stack([_box_blur(diff[..., c], radius) for c in range(3)], -1)
        new -= request.match_colour * shift * (region[..., None] > 0)
    keep = pixel_mask(_mask_png(region), img.width, img.height, request.feather)[..., None]
    out = base * (1 - keep) + np.clip(new, 0, 255) * keep
    result = Image.fromarray(out.round().astype(np.uint8), "RGB")
    inside = region > 0.5
    change = float(np.abs(out - base)[inside].mean()) if inside.any() else 0.0
    params = {
        **(request.base_request or {}),
        "explore_picture": True,  # its steps can't be replayed from these settings
        "fix": {"box": list(request.box), "label": request.label},
    }
    return FixPasteResponse(
        image_base64=to_b64(result),
        width=result.width,
        height=result.height,
        change=round(change, 3),
        sharpness=sharpness_ratio(result, img, region),
        parameters=params,
    )


def fill_smooth(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill the unknown pixels with a smooth continuation of the nearby known ones
    (normalised convolution: the known pixels blurred, divided by their blurred coverage,
    with the radius doubled where nothing reaches yet). Near the kept part it continues its
    local colours; farther out it averages more of them. (H, W, 3) float."""
    h, w = known.shape
    weight = known.astype(np.float64)
    out = np.zeros(img.shape, np.float64)
    todo = ~known
    radius = max(4, max(w, h) // 12)
    while todo.any():
        a = _box_blur(weight, radius).astype(np.float64)
        reach = todo & (a > 1e-3)
        if reach.any():
            for k in range(3):
                c = _box_blur(img[..., k] * weight, radius).astype(np.float64)
                out[..., k][reach] = c[reach] / a[reach]
            todo &= ~reach
        if radius > 2 * max(w, h):  # nothing known at all
            out[todo] = img[known].mean(0) if known.any() else 0
            break
        radius *= 2
    out[known] = img[known]
    return out.astype(np.float32)


def canvas(request: FixCanvasRequest) -> FixCanvasResponse:
    """A camera move: the new view with the kept part in place (exact pixels), the new part
    pre-filled with a smooth continuation of it, and the region to generate (the new part plus a ring of the
    kept part along the seam, so the border is redrawn)."""
    img = _image(request.image_base64)
    w, h = img.size
    src = np.asarray(img, np.float32)
    view = np.zeros_like(src)
    if request.move == "pan":
        sx = int(round(request.dx * w / 8)) * 8  # whole latent pixels
        sy = int(round(request.dy * h / 8)) * 8
        if sx == 0 and sy == 0:
            raise ValueError("Pan by at least 8 pixels")
        x0, y0 = max(0, -sx), max(0, -sy)  # where the kept part lands in the view
        x1, y1 = min(w, w - sx), min(h, h - sy)
        view[y0:y1, x0:x1] = src[y0 + sy : y1 + sy, x0 + sx : x1 + sx]
    else:
        kw, kh = round(w / request.factor / 8) * 8, round(h / request.factor / 8) * 8
        x0, y0 = (w - kw) // 2, (h - kh) // 2
        x1, y1 = x0 + kw, y0 + kh
        view[y0:y1, x0:x1] = np.asarray(img.resize((kw, kh), Image.Resampling.LANCZOS), np.float32)
    known = np.zeros((h, w), bool)
    known[y0:y1, x0:x1] = True
    # pre-fill: a smooth continuation of the kept part (its broad colours and light), so a
    # branch from a later step inherits a composition that already fits the kept part
    view = np.where(known[..., None], view, fill_smooth(view, known))
    region = ~known
    if request.ring:
        region |= _within(region, request.ring)
    result = Image.fromarray(view.round().clip(0, 255).astype(np.uint8), "RGB")
    return FixCanvasResponse(
        image_base64=to_b64(result),
        mask_base64=_mask_png(region.astype(np.float32)),
        known=[x0, y0, x1, y1],
        width=w,
        height=h,
    )


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Tile origins covering [0, length), evenly spread, neighbours sharing at least
    `overlap` pixels; the first and last flush with the edges."""
    if tile >= length:
        return [0]
    count = math.ceil((length - overlap) / max(1, tile - overlap))
    count = max(2, count)
    return [round(i * (length - tile) / (count - 1)) for i in range(count)]


def upscale(request: FixUpscaleRequest) -> FixUpscaleResponse:
    """Enlarge, then redraw tile by tile at the model's size with the coarse structure kept."""
    started = time.time()
    req, note = _effective_request(ExploreBase(base_request=request.base_request))
    src = _image(request.image_base64)
    width = _round(src.width * request.factor, 8)
    height = _round(src.height * request.factor, 8)
    big = np.asarray(src.resize((width, height), Image.Resampling.LANCZOS), np.float32)
    tw = min(_round(req.width), width - width % 16)
    th = min(_round(req.height), height - height % 16)
    overlap = min(request.overlap, tw // 2, th // 2)
    n = req.num_inference_steps
    k = request.step if request.step is not None else round(n * 0.55)
    k = min(max(0, k), n - 1)
    out, done = big.copy(), np.zeros((height, width), np.float32)
    positions = [
        (x, y) for y in tile_starts(height, th, overlap) for x in tile_starts(width, tw, overlap)
    ]
    for i, (x, y) in enumerate(positions):
        check_cancelled()
        report_progress(item=i + 1, items=len(positions), phase=f"tile {i + 1} of {len(positions)}")
        todo = 1 - done[y : y + th, x : x + tw]
        if todo.max() < 0.5:
            continue
        crop = Image.fromarray(out[y : y + th, x : x + tw].round().astype(np.uint8), "RGB")
        tile_req = req.model_copy(
            update={"width": tw, "height": th, "seed": (req.seed + i) % 2**32}
        )
        t = trajectory_from_image(tile_req, to_b64(crop))
        mask = None if todo.min() > 0.5 else _mask_png(todo)
        op = ExploreOp(
            step=k,
            mask_base64=mask,
            kind="seed",
            seed=(req.seed + i) % 2**32,
            lock_low=request.lock_low,
        )
        tile = _branch(t, [op])[0].image
        out[y : y + th, x : x + tw] = np.asarray(tile, np.float32)
        done[y : y + th, x : x + tw] = 1
    result = Image.fromarray(out.round().astype(np.uint8), "RGB")
    params = {
        **req.model_dump(mode="json"),
        "width": width,
        "height": height,
        "explore_picture": True,
        "upscale": {
            "factor": request.factor,
            "tile": [tw, th],
            "overlap": overlap,
            "step": k,
            "lock_low": request.lock_low,
            "tiles": len(positions),
            "note": note,
        },
    }
    return FixUpscaleResponse(
        image_base64=to_b64(result),
        width=width,
        height=height,
        tiles=len(positions),
        step=k,
        seed=req.seed,
        parameters=params,
        performance_ms=(time.time() - started) * 1000,
    )
