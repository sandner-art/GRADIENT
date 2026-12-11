# src/gradient/ai/lab/maps.py
"""Analysis maps: where and how much the image depends on a setting, on the noise, on the prompt.

* **Sensitivity sweep**: render a parameter at several values (CFG, steps, a LoRA's weight, a
  word's weight). Between neighbours: how much changed per unit (pixels, and DINO structure),
  where (maps on one shared scale), and where the sweep jumps. The Taylor preview's finite
  difference, over a whole range: calm stretches are settings that don't matter much there,
  jumps are where the composition flips.
* **Variance map**: branch the render with new noise from a step (Explorer branches) and measure
  the per-pixel spread. From step 0 that is the seed variance (what the prompt fixes and what
  it leaves to chance); from a later step it is the remaining uncertainty.
* **Guidance map**: during one render, the difference between the conditional and the
  unconditional prediction at every step, weighted by its effect on the predicted image
  (σ · w): where the prompt pushes, and when.

The settle-time (formation) map lives in the Explorer's start (explorer.settle_times).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from gradient.ai.diffusion.models import Text2ImageRequest
from gradient.ai.diffusion.pipelines import generate_images, resolve_seed
from gradient.core.jobs import check_cancelled, report_progress

from .explorer import (
    SEED_OFFSET,
    _features,
    _unpacked,
    branch_all,
    get_trajectory,
    inherit,
)
from .features import distances
from .imaging import colorize, overlay, pil_to_array, thumbnail_b64, to_b64
from .models import (
    GuidanceMapRequest,
    GuidanceMapResponse,
    GuidancePhase,
    SensitivityRequest,
    SensitivityResponse,
    SweepPair,
    SweepRender,
    VariancePoint,
    VarianceRequest,
    VarianceResponse,
)
from .probes import GuidancePairs, Probe, denoiser_call, denoiser_of, output_tensor

logger = logging.getLogger(__name__)

DEFAULT_VALUES = {
    "guidance_scale": [1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0],
    "num_inference_steps": [4, 8, 12, 16, 24, 32, 48],
    "lora_weight": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
    "word_weight": [0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    "style_start": [0.0, 0.1, 0.2, 0.3, 0.5, 0.7],
}
LABELS = {
    "guidance_scale": "CFG",
    "num_inference_steps": "steps",
    "lora_weight": "LoRA weight",
    "word_weight": "word weight",
    "style_start": "style start",
}
JUMP = 2.0  # a pair changing this many times the sweep's median is a jump


def _heat(values: np.ndarray, scale: float, size: tuple[int, int]) -> Image.Image:
    return colorize(np.clip(values / (scale or 1e-9), 0, 1), already_normalized=True).resize(
        size, Image.Resampling.BILINEAR
    )


def _fmt(v: float) -> str:
    return f"{v:g}"


# --------------------------------------------------------------------------- sensitivity sweep
def _weighted(prompt: str, word: str, weight: float) -> str:
    """The prompt with `word` (first whole-word match) as (word:weight)."""
    m = re.search(rf"(?<![\w]){re.escape(word)}(?![\w])", prompt, flags=re.IGNORECASE)
    if m is None:
        raise ValueError(f"'{word}' isn't in the prompt")
    return f"{prompt[: m.start()]}({m.group(0)}:{weight:g}){prompt[m.end() :]}"


def sweep_request(
    base: Text2ImageRequest, parameter: str, value: float, lora_index: int = 0, word: str = ""
) -> Text2ImageRequest:
    """base_request with the swept parameter set to `value` (everything else the same)."""
    if parameter == "guidance_scale":
        return base.model_copy(update={"guidance_scale": float(value)})
    if parameter == "num_inference_steps":
        return base.model_copy(update={"num_inference_steps": max(1, round(value))})
    if parameter == "lora_weight":
        loras = list(base.loras or [])
        if lora_index >= len(loras):
            raise ValueError("Pick a LoRA in the base settings to sweep its weight")
        loras[lora_index] = loras[lora_index].model_copy(update={"weight": float(value)})
        return base.model_copy(update={"loras": loras})
    if parameter == "word_weight":
        syntax = base.prompt_syntax if base.prompt_syntax != "plain" else "a1111"
        return base.model_copy(
            update={"prompt": _weighted(base.prompt, word, value), "prompt_syntax": syntax}
        )
    if parameter == "style_start":
        if not base.styles:
            raise ValueError("Pick a style to sweep where it starts")
        if not 0 <= value < 1:
            raise ValueError("style_start is a share of the run: 0 to below 1")
        return base.model_copy(update={"style_start": float(value)})
    raise ValueError(f"Unknown parameter {parameter}")


def _reference_value(base: Text2ImageRequest, parameter: str, values: list[float], index: int):
    """The swept value closest to the base settings (what the other renders are compared to)."""
    current: float | None = None
    if parameter == "guidance_scale" and isinstance(base.guidance_scale, (int, float)):
        current = float(base.guidance_scale)
    elif parameter == "num_inference_steps":
        current = float(base.num_inference_steps)
    elif parameter == "lora_weight" and base.loras and index < len(base.loras):
        current = float(base.loras[index].weight)
    elif parameter == "word_weight":
        current = 1.0
    elif parameter == "style_start":
        current = float(base.style_start)
    if current is None:
        return values[len(values) // 2]
    return min(values, key=lambda v: abs(v - current))


def sensitivity_sweep(request: SensitivityRequest) -> SensitivityResponse:
    """Render the parameter at each value; measure the change between neighbours. Blocking."""
    started = time.time()
    p = request.parameter
    base = request.base_request.model_copy(deep=True)
    base.num_outputs = 1
    base.seed = resolve_seed(base.seed)
    if p == "word_weight" and not (request.word or "").strip():
        raise ValueError("Name the word whose weight to sweep")
    values = sorted({float(v) for v in (request.values or DEFAULT_VALUES[p])})
    if p == "num_inference_steps":
        values = sorted({float(max(1, round(v))) for v in values})
    if p == "guidance_scale" and not isinstance(base.guidance_scale, (int, float)):
        base.guidance_scale = 7.0  # a scheduled CFG is replaced by each swept value
    if len(values) < 2:
        raise ValueError("Give at least two different values")
    notes: list[str] = []
    if p == "word_weight" and base.prompt_syntax == "plain":
        notes.append("The prompt is read with A1111 syntax for the sweep (word weights)")

    renders: list[tuple[float, Image.Image, dict]] = []
    for i, v in enumerate(values):
        check_cancelled()
        report_progress(item=i + 1, items=len(values), phase=f"{LABELS[p]} {_fmt(v)}")
        req = sweep_request(base, p, v, request.lora_index, (request.word or "").strip())
        result = generate_images(req)
        params = {**result.params, "seed": result.seeds[0], "sweep": {"parameter": p, "value": v}}
        renders.append((v, result.images[0], params))
        if p == "lora_weight" and result.params.get("loras_skipped"):
            notes.append("The LoRA doesn't fit this model: it isn't applied")
            break
    size = renders[0][1].size
    arrays = [pil_to_array(img.resize(size)) * 255 for _, img, _ in renders]

    fm, fm_note = _features(request.feature_model)
    if fm_note:
        notes.append(fm_note)
    ref_value = _reference_value(base, p, values, request.lora_index)
    ref = next(i for i, (v, _, _) in enumerate(renders) if v == ref_value)

    pair_maps, rates, feature_rates = [], [], []
    for i in range(len(renders) - 1):
        dv = renders[i + 1][0] - renders[i][0]
        diff = np.abs(arrays[i + 1] - arrays[i]).mean(-1) / dv
        pair_maps.append(diff)
        rates.append(float(diff.mean()))
        if fm is not None:
            g, _ = distances(fm, renders[i][1], renders[i + 1][1])
            feature_rates.append(g / dv)
    scale = float(np.percentile(np.stack(pair_maps), 99.5)) or 1e-9
    basis = feature_rates or rates
    median = float(np.median(basis)) or 1e-9

    out_renders = []
    for i, (v, img, params) in enumerate(renders):
        fd = None
        if fm is not None and i != ref:
            fd, _ = distances(fm, renders[ref][1], img)
        out_renders.append(
            SweepRender(
                value=v,
                image_base64=to_b64(img),
                parameters=params,
                drift=float(np.abs(arrays[i] - arrays[ref]).mean()),
                feature_drift=0.0 if fm is not None and i == ref else fd,
            )
        )
    pairs = [
        SweepPair(
            low=renders[i][0],
            high=renders[i + 1][0],
            rate=rates[i],
            feature_rate=feature_rates[i] if feature_rates else None,
            jump=basis[i] >= JUMP * median,
            map_base64=to_b64(_heat(pair_maps[i], scale, size)),
        )
        for i in range(len(pair_maps))
    ]
    calm = min(range(len(pairs)), key=lambda i: basis[i])
    peak = max(range(len(pairs)), key=lambda i: basis[i])
    unit = "DINO distance" if feature_rates else "pixel change"
    summary = (
        f"Calmest between {LABELS[p]} {_fmt(pairs[calm].low)} and {_fmt(pairs[calm].high)}; "
        f"the biggest change between {_fmt(pairs[peak].low)} and {_fmt(pairs[peak].high)} "
        f"({basis[peak] / median:.1f}× the median {unit} per unit)."
    )
    jumps = [f"{_fmt(x.low)}–{_fmt(x.high)}" for x in pairs if x.jump]
    if jumps:
        summary += f" Jumps (≥ {JUMP:g}× the median): {', '.join(jumps)}."
    return SensitivityResponse(
        parameter=p,
        label=LABELS[p],
        seed=base.seed,
        reference_value=ref_value,
        renders=out_renders,
        pairs=pairs,
        summary=summary,
        feature_model=getattr(fm, "name", None) if fm is not None else None,
        notes=notes,
        performance_ms=(time.time() - started) * 1000,
    )


# --------------------------------------------------------------------------- variance map
def variance_map(request: VarianceRequest) -> VarianceResponse:
    """Branch with new noise from each point; per-pixel spread of the results. Blocking."""
    started = time.time()
    t, req, note = get_trajectory(request)
    n = t.steps
    steps = sorted({min(n - 1, max(0, round(a * n))) for a in request.at})
    seed0 = (request.seed if request.seed is not None else req.seed + SEED_OFFSET) % (2**32)
    fm, fm_note = _features(request.feature_model)
    base = pil_to_array(t.image) * 255

    measured = []
    for i, k in enumerate(steps):
        report_progress(item=i + 1, items=len(steps), phase=f"branching at step {k}")
        ops = [inherit(t, k, None, "seed", seed0 + j) for j in range(request.branches)]
        images = [b.image for b in branch_all(t, ops)]
        stack = np.stack([base, *[pil_to_array(img.resize(t.image.size)) * 255 for img in images]])
        std = stack.std(axis=0).mean(-1)
        cells = None
        if fm is not None:
            cells = np.mean([distances(fm, t.image, img)[1] for img in images], axis=0)
        measured.append((k, images, stack.mean(axis=0), std, cells))

    scale = float(np.percentile(np.stack([m[3] for m in measured]), 99.5)) or 1e-9
    cell_scale = None
    if fm is not None:
        cell_scale = float(np.percentile(np.stack([m[4] for m in measured]), 99)) or 1e-9
    points = []
    for k, images, mean, std, cells in measured:
        share = np.clip(std / scale, 0, 1)
        points.append(
            VariancePoint(
                step=k,
                fraction=k / n,
                spread=float(std.mean()),
                feature_spread=float(cells.mean()) if cells is not None else None,
                map_base64=to_b64(_heat(std, scale, t.image.size)),
                overlay_base64=to_b64(overlay(t.image, share, absolute=True)),
                feature_map_base64=to_b64(
                    overlay(t.image, np.clip(cells / cell_scale, 0, 1), absolute=True)
                )
                if cells is not None
                else None,
                mean_image_base64=to_b64(Image.fromarray(mean.round().astype(np.uint8), "RGB")),
                images_base64=[thumbnail_b64(img, 256) for img in images],
            )
        )
    first = points[0]
    if first.step == 0:
        summary = (
            f"New seeds change the image by {first.spread:.1f} levels per pixel on average"
            + (f" (DINO {first.feature_spread:.3f})" if first.feature_spread is not None else "")
            + "; bright places are left to chance, dark ones are fixed by the prompt and settings."
        )
    else:
        summary = (
            f"From step {first.step}, new noise still moves {first.spread:.1f} levels per pixel."
        )
    if len(points) > 1:
        summary += (
            " Spread by step: " + ", ".join(f"{p.step}: {p.spread:.1f}" for p in points) + "."
        )
    return VarianceResponse(
        image_base64=to_b64(t.image),
        seed=req.seed,
        steps=n,
        points=points,
        summary=summary,
        feature_model=getattr(fm, "name", None) if fm is not None else None,
        note="; ".join(filter(None, [note, fm_note])) or None,
        performance_ms=(time.time() - started) * 1000,
    )


# --------------------------------------------------------------------------- guidance map
class GuidanceRecorder(Probe):
    """Per step: |conditional − unconditional| of the denoiser's output, and σ · w. The pairs are
    found by their inputs (`GuidancePairs`): one batched call (SD 1.x, SDXL, SD 3.x) or two calls
    in a row (a guider, as FLUX.3 base, or true CFG)."""

    def __init__(self, req: Text2ImageRequest) -> None:
        self.req = req
        self.diffs: list[torch.Tensor] = []
        self.steps: list[dict[str, Any]] = []
        self.mode = "batched"
        self.handle = None
        self.scale = None
        self.pipe = None
        self.pairs: GuidancePairs | None = None

    def attach(self, pipe, entry, total_steps, kwargs):
        self.pipe = pipe
        self.pairs = pairs = GuidancePairs(pipe, kwargs)
        self.mode = "two calls" if pairs.two_calls else "batched"
        true_cfg = kwargs.get("true_cfg_scale")
        if isinstance(true_cfg, (int, float)) and true_cfg > 1:
            self.scale = float(true_cfg)

        def hook(_module, args, call_kwargs, output):
            out = output_tensor(output)
            if out is None:
                return
            x, t = denoiser_call(args, call_kwargs)
            out = out.detach()
            if pairs.batched(x, t):
                u, k = out.float().chunk(2)
                self.diffs.append(k - u)
                return
            cond = pairs.conditional_before(x, t, out)
            if cond is not None:
                self.diffs.append(cond.float() - out.float())

        self.handle = denoiser_of(pipe).register_forward_hook(hook, with_kwargs=True)

    def _spatial(self, x: torch.Tensor) -> torch.Tensor | None:
        if x.ndim == 3:  # packed (FLUX-style): back to (B, C, H, W)
            try:
                x = _unpacked(self.pipe, x, self.req)
            except Exception:
                return None
        if x.ndim == 5:
            x = x[:, :, 0]
        return x if x.ndim == 4 else None

    def on_step_end(self, pipe, step, timestep, cb_kwargs):
        found, self.diffs = self.diffs, []
        if self.pairs is not None:
            self.pairs.reset()
        diffs = []
        for d in found:
            d = self._spatial(d)
            if d is not None:
                diffs.append(d.abs().mean(1)[0])
        diff = torch.stack(diffs).mean(0) if diffs else None
        sched = pipe.scheduler
        index = getattr(sched, "step_index", None)
        sigmas = getattr(sched, "sigmas", None)
        sigma = None
        if torch.is_tensor(sigmas) and index is not None and 0 < index <= len(sigmas):
            sigma = float(sigmas[index - 1])
        w = self.scale if self.scale is not None else self.pairs.scale()
        if diff is not None:
            self.steps.append({"step": step, "diff": diff.cpu(), "sigma": sigma, "w": w})
        return cb_kwargs

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def guidance_map(request: GuidanceMapRequest) -> GuidanceMapResponse:
    """One render, recording the guidance difference at every step. Blocking."""
    started = time.time()
    req = request.base_request.model_copy(deep=True)
    req.num_outputs = 1
    req.seed = resolve_seed(req.seed)
    if isinstance(req.guidance_scale, (int, float)) and req.guidance_scale <= 1:
        raise ValueError("The guidance map needs CFG above 1 (there is no guidance to map)")
    recorder = GuidanceRecorder(req)
    result = generate_images(req, probes=[recorder])
    image = result.images[0]
    if not recorder.steps:
        raise ValueError(
            "This model made no unconditional prediction (guidance-distilled, or CFG ≤ 1): "
            "there is no guidance to map"
        )
    rows = recorder.steps
    diffs = [r["diff"].numpy() for r in rows]
    weights = [(r["sigma"] if r["sigma"] is not None else 1.0) * r["w"] for r in rows]
    push = [w * float(d.mean()) for w, d in zip(weights, diffs, strict=True)]
    total = np.sum([w * d for w, d in zip(weights, diffs, strict=True)], axis=0)
    scale = float(np.percentile(total, 99.5)) or 1e-9
    share = np.clip(total / scale, 0, 1)
    up = np.asarray(
        Image.fromarray(share.astype(np.float32), "F").resize(image.size, Image.Resampling.BILINEAR)
    )
    thirds = np.array_split(np.arange(len(rows)), 3)
    phase_maps = [np.mean([diffs[i] for i in idx], axis=0) for idx in thirds if len(idx)]
    phase_scale = float(np.percentile(np.stack(phase_maps), 99.5)) or 1e-9
    phases = [
        GuidancePhase(
            name=name,
            steps=[rows[i]["step"] for i in idx],
            map_base64=to_b64(_heat(m, phase_scale, image.size)),
        )
        for name, idx, m in zip(("early", "middle", "late"), thirds, phase_maps, strict=False)
    ]
    total_push = sum(push) or 1e-9
    shares = [x / total_push for x in push]
    first_half = sum(shares[: max(1, len(shares) // 2)])
    summary = (
        f"{first_half:.0%} of the guidance's push on the predicted image comes in the first half "
        "of the run; bright places are where the prompt pulls the image away from the "
        "unconditional one."
    )
    return GuidanceMapResponse(
        image_base64=to_b64(image),
        seed=result.seeds[0],
        method=recorder.mode,
        map_base64=to_b64(colorize(up, already_normalized=True)),
        overlay_base64=to_b64(overlay(image, up, absolute=True)),
        phases=phases,
        push=shares,
        disagreement=[float(d.mean()) for d in diffs],
        summary=summary,
        performance_ms=(time.time() - started) * 1000,
    )
