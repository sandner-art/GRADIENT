# src/gradient/ai/lab/redraw.py
"""Redraw a region with another model: an inpainting model (SD/SDXL inpainting, FLUX.1 Fill),
any model's inpaint pipeline (derived, sharing its weights), or an instruction edit model
(FLUX.1 Kontext, Qwen-Image-Edit, FLUX.2). The candidates come back as Explorer branches,
scored like Auto fix (detail, the look kept, the seam), with every pixel outside the region
kept exactly.

Blocking: run through the GPU queue.
"""

import inspect
import logging
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from gradient.ai.diffusion.loading import get_pipeline, model_profile, resolve_model_source
from gradient.core.jobs import check_cancelled, report_progress
from gradient.core.resolutions import recommended_side

from .explorer import mask_array, pixel_mask
from .fixer import _image, score_candidate
from .imaging import to_b64
from .models import (
    ExploreBranch,
    ExploreBranchesResponse,
    ExploreOp,
    RedrawModel,
    RedrawRequest,
)

logger = logging.getLogger(__name__)

#: base class -> its inpaint pipeline, where diffusers' AutoPipelineForInpainting has none
INPAINT_FROM = {
    "FluxKontextPipeline": "FluxKontextInpaintPipeline",
    "ChromaPipeline": "ChromaInpaintPipeline",
    "Flux2KleinPipeline": "Flux2KleinInpaintPipeline",
}

#: what an edit model is asked when no instruction is given
DEFAULT_INSTRUCTION = (
    "Redraw the marked area with natural, sharp detail that fits the rest of the picture; "
    "keep everything else exactly the same"
)


def _params(cls) -> set[str]:
    try:
        return set(inspect.signature(cls.__call__).parameters)
    except (TypeError, ValueError):
        return set()


def _class(name: str | None):
    import diffusers

    return getattr(diffusers, name, None) if name else None


def _derivable(name: str | None) -> bool:
    """Whether diffusers can make an inpaint pipeline from this class."""
    if not name:
        return False
    if name in INPAINT_FROM:
        return True
    try:
        from diffusers.pipelines.auto_pipeline import (
            AUTO_INPAINT_PIPELINES_MAPPING,
            _get_task_class,
        )

        _get_task_class(AUTO_INPAINT_PIPELINES_MAPPING, name)
        return True
    except Exception:
        return False


def describe_model(model_id: str) -> RedrawModel:
    """How a model can redraw a region, without loading it."""
    try:
        name = resolve_model_source(model_id).pipeline_class
    except ValueError:
        name = None
    cls = _class(name)
    params = _params(cls) if cls else set()
    dedicated = "mask_image" in params
    inpaint = dedicated or _derivable(name)
    edit = not dedicated and ("image" in params or "Flux3" in (name or ""))
    if dedicated:
        engine, note = "inpaint", "an inpainting model"
    elif inpaint and edit:
        engine, note = "inpaint", "an edit model, limited to the region"
    elif inpaint:
        engine, note = "inpaint", "inpaints with the model's own weights"
    elif edit:
        engine, note = "edit", "an edit model: redraws the image, the region is kept"
    else:
        engine, note = None, "can't redraw a region"
    return RedrawModel(
        model_id=model_id,
        pipeline=name,
        engine=engine,
        inpaint=inpaint,
        edit=edit,
        dedicated=dedicated,
        note=note,
    )


def _inpaint_pipeline(pipe, entry):
    """The model's inpaint pipeline: itself (an inpainting model) or derived from it."""
    if "mask_image" in _params(type(pipe)):
        return pipe
    derived = entry.derived.get("inpaint")
    if derived is not None:
        return derived
    from diffusers import AutoPipelineForInpainting

    name = INPAINT_FROM.get(type(pipe).__name__)
    try:
        derived = (
            _class(name).from_pipe(pipe) if name else AutoPipelineForInpainting.from_pipe(pipe)
        )
    except Exception as e:
        raise ValueError(f"{entry.pipeline_class} can't inpaint: {e}") from e
    if hasattr(derived, "set_progress_bar_config"):
        derived.set_progress_bar_config(disable=True)
    entry.derived["inpaint"] = derived
    return derived


def _work_size(request: RedrawRequest, size: tuple[int, int], defaults: dict) -> tuple[int, int]:
    """The size the model redraws at: the request's, the model's default, its family's main
    size, else the image's; aspect kept, multiples of 16."""
    side = request.size
    if not side and defaults.get("width"):
        side = max(int(defaults.get("width") or 0), int(defaults.get("height") or 0))
    if not side:
        family, _ = model_profile(request.model_id)
        side = recommended_side(request.model_id, family)
    w, h = size
    side = side or max(w, h)
    scale = side / max(w, h)
    return max(64, round(w * scale / 16) * 16), max(64, round(h * scale / 16) * 16)


def _kwargs(pipe, request: RedrawRequest, defaults: dict, work: tuple[int, int]) -> dict:
    params = _params(type(pipe))
    out: dict[str, Any] = {}
    if "width" in params:
        out.update(width=work[0], height=work[1])
    steps = request.steps or defaults.get("steps")
    if steps:
        out["num_inference_steps"] = int(steps)
    guidance = request.guidance if request.guidance is not None else defaults.get("guidance_scale")
    if guidance is not None:
        if "true_cfg_scale" in params and type(pipe).__name__.startswith("QwenImage"):
            out["true_cfg_scale"] = float(guidance)  # Qwen: real CFG, needs a negative prompt
            out["negative_prompt"] = request.negative_prompt or " "
        elif "guidance_scale" in params:
            out["guidance_scale"] = float(guidance)
    if request.negative_prompt and "negative_prompt" in params:
        out.setdefault("negative_prompt", request.negative_prompt)
    if "_auto_resize" in params:
        out["_auto_resize"] = False  # Kontext: keep our size, the mask lines up
    if "max_area" in params:
        out["max_area"] = work[0] * work[1]  # Kontext scales to this area (default 1024²)
    if "callback_on_step_end" in params:  # Stop works within a candidate; progress per step

        def on_step(_pipe, i, _t, kw):
            check_cancelled()
            report_progress(step=i + 1, total=out.get("num_inference_steps"))
            return kw

        out["callback_on_step_end"] = on_step
    return out


def redraw(request: RedrawRequest) -> ExploreBranchesResponse:
    """Candidates for the region from another model, as Explorer branches."""
    started = time.time()
    image = _image(request.image_base64)
    w, h = image.size
    region = mask_array(request.mask_base64, w, h)
    if region.max() <= 0:
        raise ValueError("Mark the region to redraw first")
    info = describe_model(request.model_id)
    mode = request.mode if request.mode != "auto" else info.engine
    if mode is None:
        raise ValueError(f"{request.model_id} ({info.pipeline or 'unknown'}) {info.note}")
    if mode == "edit" and not info.edit:
        raise ValueError(f"{request.model_id} is not an edit model: use inpaint")

    base, entry = get_pipeline(request.model_id, quantization=request.quantization)
    defaults = dict(resolve_model_source(request.model_id).manifest.get("defaults") or {})
    work = _work_size(request, (w, h), defaults)
    pipe = _inpaint_pipeline(base, entry) if mode == "inpaint" else base
    kwargs = _kwargs(pipe, request, defaults, work)
    src = image.resize(work, Image.LANCZOS)
    prompt = request.prompt.strip()
    if mode == "inpaint":
        hard = Image.fromarray((region > 0.5).astype(np.uint8) * 255, "L")
        kwargs.update(image=src, mask_image=hard.resize(work, Image.NEAREST))
        if "strength" in _params(type(pipe)):
            kwargs["strength"] = request.strength
    else:
        prompt = prompt or DEFAULT_INSTRUCTION
        kwargs["image"] = src

    keep = pixel_mask(request.mask_base64, w, h, feather=request.feather)[..., None]
    old = np.asarray(image, np.float32)
    seed0 = (
        request.seed if request.seed is not None else int(torch.randint(0, 2**31 - 1, ()).item())
    )
    results = []
    for i in range(request.candidates):
        check_cancelled()
        report_progress(item=i + 1, items=request.candidates, phase=f"candidate {i + 1}")
        seed = seed0 + i
        generator = torch.Generator("cpu").manual_seed(seed)
        out = pipe(prompt=prompt, generator=generator, num_images_per_prompt=1, **kwargs)
        new = np.asarray(out.images[0].convert("RGB").resize((w, h), Image.LANCZOS), np.float32)
        img = Image.fromarray((old * (1 - keep) + new * keep).round().astype(np.uint8), "RGB")
        scored = score_candidate(img, image, region)
        diff = np.abs(np.asarray(img, np.float32) - old).mean(-1)
        change = float((diff * region).sum() / max(region.sum(), 1.0)) / 255
        label = f"{info.model_id} · seed {seed}"
        op = ExploreOp(
            step=0,
            kind="redraw",
            seed=seed,
            mask_base64=request.mask_base64,
            prompt=prompt,
            label=label,
        )
        results.append(
            ExploreBranch(
                label=label,
                op=op,
                image_base64=to_b64(img),
                parameters={
                    "model_id": request.model_id,
                    "prompt": prompt,
                    "negative_prompt": request.negative_prompt,
                    "seed": seed,
                    "width": w,
                    "height": h,
                    "redraw": {
                        "engine": mode,
                        "pipeline": type(pipe).__name__,
                        "work_size": list(work),
                        "strength": request.strength if mode == "inpaint" else None,
                        "score": scored.score,
                        **{k: v for k, v in kwargs.items() if isinstance(v, int | float | str)},
                    },
                    "explore_picture": True,
                    "explore_label": label,
                },
                change=round(change, 4),
                sharpness=scored.detail,
                seam=scored.seam,
            )
        )
    return ExploreBranchesResponse(
        reference_image_base64=to_b64(image),
        seed=seed0,
        step=0,
        sigma=0.0,
        branches=results,
        metric="pixels",
        feature_note=f"Redrawn by {request.model_id} ({type(pipe).__name__}, {mode} at "
        f"{work[0]}×{work[1]})",
        performance_ms=(time.time() - started) * 1000,
    )
