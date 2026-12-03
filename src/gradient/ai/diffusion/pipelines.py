# src/gradient/ai/diffusion/pipelines.py
"""Text-to-image and image-to-image generation for any diffusers model family.

Generation calls the pipeline's own `__call__` (so SDXL / SD3.5 / FLUX / Qwen-Image
/ Z-Image ... behave exactly as their authors intended) and attaches research
hooks through `callback_on_step_end`:
  * scheduled CFG (per-step guidance values, see guidance.py)
  * step progress reporting (/api/v1/system/status)
The hook point is also where future modulation (prompt switching, latent
grafting, layer skipping) plugs in.

Every image is generated with its own seeded generator, so the logged seed of
image i reproduces that image alone.
"""

import base64
import datetime
import inspect
import logging
import re
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import torch
from PIL import Image

from gradient.core.config import get_outputs_dir, get_setting
from gradient.core.device import get_device
from gradient.core.jobs import JobCancelled, check_cancelled
from gradient.core.scheduling import progress_tracker, run_gpu_task
from gradient.database.models import ExperimentRun, GeneratedOutput
from gradient.database.session import get_db_session, update_run_status
from gradient.gallery.experiments import current_experiment
from gradient.gallery.metadata import output_fields, png_info

from . import prompt_syntax, styles
from .guidance import is_constant, parse_guidance_schedule
from .loading import DYNAMIC_CFG_FAMILIES, LoadedPipeline, get_pipeline, model_profile
from .loading_embeddings import (
    clip_encoders,
    embeddings_in_prompts,
    installed_embeddings,
    normalize_prompt,
)
from .models import (
    DiffusionTaskBase,
    ImageResult,
    ImageToImageRequest,
    ImageToImageResponse,
    LoRAParameter,
    ModulationLane,
    Text2ImageRequest,
    Text2ImageResponse,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- helpers
def get_output_base_path():
    return get_outputs_dir()


def prepare_init_image(image_base64: str, width: int, height: int) -> Image.Image:
    """Decode and resize the initial image (raises ValueError on bad input)."""
    try:
        if "," in image_base64[:100] and image_base64.lstrip().startswith("data:"):
            image_base64 = image_base64.split(",", 1)[1]
        image = Image.open(BytesIO(base64.b64decode(image_base64))).convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not decode the input image: {e}") from e
    return image.resize((width, height), Image.Resampling.LANCZOS)


def resolve_seed(seed: int | None) -> int:
    if seed is None:
        return int(torch.randint(0, 2**32 - 1, (1,)).item())
    return int(seed) % (2**32)


#: few-step samplers for any ε/v-prediction UNet model (SD 1.x/2.x, SDXL): LCM and TCD for
#: LCM, TCD, Hyper-SD and DMD2 models and LoRAs. diffusers doesn't list them as compatible,
#: but its own docs load them exactly this way (LCMScheduler.from_config(pipe.scheduler.config)).
FEW_STEP_SAMPLERS = ("LCMScheduler", "TCDScheduler")
#: sampler variants with options, as the model cards ask for them: trailing timesteps for
#: SDXL-Turbo, SDXL-Lightning and Hyper-SD; Karras sigmas for A1111's "DPM++ 2M Karras"
SAMPLER_VARIANTS = (
    "EulerDiscreteScheduler(timestep_spacing=trailing)",
    "EulerAncestralDiscreteScheduler(timestep_spacing=trailing)",
    "DDIMScheduler(timestep_spacing=trailing)",
    "DPMSolverMultistepScheduler(use_karras_sigmas=true)",
)
_SAMPLER_OPTIONS = {
    "timestep_spacing": {"leading", "trailing", "linspace"},
    "use_karras_sigmas": {"true", "false"},
}
_SAMPLER_ID = re.compile(r"^\s*([A-Za-z]\w*)\s*(?:\((.*)\))?\s*$")


def parse_sampler(sampler_id: str) -> tuple[str, dict[str, Any]]:
    """'EulerDiscreteScheduler(timestep_spacing=trailing)' -> (class name, config overrides)."""
    m = _SAMPLER_ID.match(sampler_id or "")
    if not m:
        raise ValueError(f"Not a sampler: {sampler_id!r}")
    name, args = m.group(1), (m.group(2) or "").strip()
    options: dict[str, Any] = {}
    for part in filter(None, (a.strip() for a in args.split(","))):
        key, _, value = (x.strip().strip("'\"") for x in part.partition("="))
        if key not in _SAMPLER_OPTIONS or value.lower() not in _SAMPLER_OPTIONS[key]:
            allowed = ", ".join(f"{k}={'/'.join(sorted(v))}" for k, v in _SAMPLER_OPTIONS.items())
            raise ValueError(f"Sampler option {part!r} isn't supported ({allowed})")
        value = value.lower()
        options[key] = value == "true" if value in ("true", "false") else value
    return name, options


def _set_scheduler(pipe, entry: LoadedPipeline, scheduler_id: str | None) -> str:
    """Switch scheduler (validated against the model's compatible list, options allowed) or
    restore the default. Always built from the model's default config."""
    import diffusers

    if entry.default_scheduler_config is None or getattr(pipe, "scheduler", None) is None:
        return "n/a"
    default_name = entry.default_scheduler_config.get("_class_name", type(pipe.scheduler).__name__)
    target = scheduler_id if scheduler_id and scheduler_id != "Default" else default_name
    name, options = parse_sampler(target)
    if getattr(pipe, "_gradient_sampler", default_name) == target and (
        type(pipe.scheduler).__name__ == name
    ):
        return target
    allowed = compatible_schedulers(entry)
    if name not in {parse_sampler(a)[0] for a in allowed}:
        raise ValueError(
            f"Sampler '{name}' is not compatible with {entry.pipeline_class}. "
            f"Compatible: {', '.join(allowed)}"
        )
    cls = getattr(diffusers, name)
    pipe.scheduler = cls.from_config(entry.default_scheduler_config, **options)
    pipe._gradient_sampler = target
    return target


def compatible_schedulers(entry: LoadedPipeline) -> list[str]:
    """The model's own sampler, those diffusers lists as compatible, and for ε/v-prediction
    UNet models the few-step samplers (LCM, TCD) and the option variants model cards ask for."""
    import diffusers

    name = (entry.default_scheduler_config or {}).get("_class_name")
    if not name:
        return []
    cls = getattr(diffusers, name, None)
    names = {name} | set(getattr(cls, "_compatibles", []) or [])
    names = {n for n in names if isinstance(n, str) and hasattr(diffusers, n)}
    if "DDIMScheduler" in names:  # the DDPM family: ε/v-prediction, not flow matching
        names |= {n for n in FEW_STEP_SAMPLERS if hasattr(diffusers, n)}
        names |= {v for v in SAMPLER_VARIANTS if parse_sampler(v)[0] in names}
    return sorted(names)


@contextmanager
def linked_noise(pipe, factor: int, report: dict[str, Any]):
    """While the pipeline runs: its first noise draw (the starting latents) is made at
    `factor`× the size with the same generator, then averaged down by `factor` and multiplied
    by it (unit variance again). So it is the low-frequency part of exactly the noise the
    `factor`× bigger render of the same seed starts from. Pipelines that don't draw through
    diffusers' randn_tensor are left alone (report: linked_noise_applied False)."""
    module = sys.modules.get(type(pipe).__module__)
    original = getattr(module, "randn_tensor", None)
    if original is None:
        report["linked_noise_applied"] = False
        yield
        return
    state = {"done": False}

    def patched(shape, generator=None, device=None, dtype=None, layout=None):
        shape = tuple(shape)
        if state["done"] or len(shape) not in (4, 5):
            return original(shape, generator=generator, device=device, dtype=dtype, layout=layout)
        state["done"] = True
        h, w = shape[-2], shape[-1]
        big = original(
            (*shape[:-2], h * factor, w * factor),
            generator=generator,
            device=device,
            dtype=dtype,
            layout=layout,
        )
        pooled = big.float().reshape(*shape[:-2], h, factor, w, factor).mean(dim=(-3, -1))
        return (pooled * factor).to(big.dtype)

    module.randn_tensor = patched
    try:
        yield
    finally:
        module.randn_tensor = original
        report["linked_noise_applied"] = state["done"]


def _encode_png(img: Image.Image, params: dict | None = None) -> str:
    """Base64 PNG; with `params`, carrying the same settings as the saved file."""
    buf = BytesIO()
    img.save(buf, format="PNG", pnginfo=png_info(params) if params else None)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _steps_run(request: DiffusionTaskBase, task: str, strength: float | None) -> int:
    """Denoising steps asked for (image-to-image runs `strength` of them): one call per step."""
    steps = max(
        1,
        (len(request.custom_sigmas) - 1) if request.custom_sigmas else request.num_inference_steps,
    )
    if task == "image2image" and strength is not None:
        return max(1, int(steps * strength))
    return steps


def callback_steps(pipe, request: DiffusionTaskBase, task: str, strength: float | None) -> int:
    """How many times the pipeline will call `callback_on_step_end`: one call per timestep of its
    scheduler, which is not always one per step. PNDM runs steps + 1 with SD 1.5's config (more
    with its Runge-Kutta warm-up on); Heun and KDPM2 evaluate twice per step (2 x steps - 1).
    The scheduler is copied and set as the pipeline sets it, then image-to-image keeps the tail
    its `strength` asks for, as diffusers' `get_timesteps` does. Falls back to the steps asked
    for."""
    fallback = _steps_run(request, task, strength)
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None or not callable(getattr(scheduler, "set_timesteps", None)):
        return fallback
    try:
        import copy

        sched = copy.deepcopy(scheduler)
        accepts = inspect.signature(sched.set_timesteps).parameters
        args: dict[str, Any] = {"device": "cpu"} if "device" in accepts else {}
        if "mu" in accepts:
            args["mu"] = 1.0  # dynamic shifting moves the timesteps, not their number
        if request.custom_sigmas:
            sched.set_timesteps(sigmas=list(request.custom_sigmas), **args)
        else:
            sched.set_timesteps(request.num_inference_steps, **args)
        count = len(sched.timesteps)
        if task == "image2image" and strength is not None:
            asked = count if request.custom_sigmas else request.num_inference_steps
            t_start = max(asked - min(int(asked * strength), asked), 0)
            count -= t_start * int(getattr(sched, "order", 1) or 1)
    except Exception as e:  # a scheduler that can't be set this way: count the steps asked for
        logger.debug("Counting %s's timesteps failed: %s", type(scheduler).__name__, e)
        return fallback
    return max(1, count)


@dataclass
class GenerationResult:
    images: list[Image.Image]
    seeds: list[int]
    params: dict[str, Any]


# --------------------------------------------------------------------------- core (blocking)
def generate_images(
    request: DiffusionTaskBase,
    task: str = "text2image",
    init_image_b64: str | None = None,
    strength: float | None = None,
    num_outputs: int = 1,
    output_type: str = "pil",
    probes: list | None = None,
    call_overrides: dict | None = None,
) -> GenerationResult:
    """Blocking generation. Run via `run_gpu_task`.

    `probes` (see gradient.ai.lab.probes) are attached for the duration of the call and see
    every step boundary; `call_overrides` replaces pipeline kwargs (e.g. precomputed
    prompt embeddings for token ablation).
    """
    params: dict[str, Any] = request.model_dump(mode="json", exclude={"image_base64"})
    base_seed = resolve_seed(request.seed)
    # styles, {a|b} wildcards and <lora:name:w> tags make the prompts that are rendered
    original = request
    family = model_profile(request.model_id)[0]
    clip_syntax = request.prompt_syntax != "plain" and family in ("sd15", "sdxl")
    prepared = styles.prepare(request, base_seed, clip_syntax, style_blocks=family == "sdxl")
    params.update(prepared.params)
    if (
        prepared.injection
    ):  # style_position "blocks": a prompt_injection lane on SDXL's style blocks
        lane = ModulationLane(
            type="prompt_injection",
            prompt=prepared.injection,
            targets="sdxl-style",
            start=prepared.injection_start,
            end=1.0,
        )
        request = request.model_copy(update={"modulation": [*(request.modulation or []), lane]})
    if prepared.params or prepared.loras:
        explicit = list(request.loras or [])
        extra = [
            LoRAParameter(**lo)
            for lo in prepared.loras
            if all(lora.name != lo["name"] for lora in explicit)
        ]
        request = request.model_copy(
            update={
                "prompt": prepared.prompt,
                "negative_prompt": prepared.negative_prompt,
                "loras": (explicit + extra) or None,
            }
        )
        if extra:
            params["loras_used"] = [lora.model_dump(mode="json") for lora in explicit + extra]
    prompt = normalize_prompt(request.prompt) or ""
    negative_prompt = normalize_prompt(request.negative_prompt)
    # embeddings named in either prompt load by themselves, as in A1111
    embeddings = list(
        dict.fromkeys(
            [
                *(request.embeddings or []),
                *embeddings_in_prompts([prompt, negative_prompt], installed_embeddings()),
            ]
        )
    )
    pipe, entry = get_pipeline(
        request.model_id,
        task=task,
        vae_id=request.vae_id,
        loras=request.loras,
        embeddings=embeddings,
        quantization=request.quantization,
    )
    reads_syntax = original.prompt_syntax != "plain" and bool(clip_encoders(pipe))
    if reads_syntax != clip_syntax and (original.styles or "{" in original.prompt):
        # the model family guessed before loading was wrong: style it again for this model
        again = styles.prepare(original, base_seed, reads_syntax, style_blocks=family == "sdxl")
        for key in ("styled_prompt", "styled_negative_prompt", "style_start_applied"):
            params.pop(key, None)
        params.update(again.params)
        request = request.model_copy(
            update={"prompt": again.prompt, "negative_prompt": again.negative_prompt}
        )
        prompt = normalize_prompt(request.prompt) or ""
        negative_prompt = normalize_prompt(request.negative_prompt)
    call_signature = inspect.signature(pipe.__call__).parameters
    call_params = set(call_signature)
    if "mask_image" in call_params and not (call_overrides or {}).get("mask_image"):
        raise ValueError(
            f"{request.model_id} is an inpainting model: it fills a marked region. Use it in the "
            "Lab's Explorer (Redraw with), for pans and zoom outs, or in Auto fix."
        )
    params.update(
        pipeline=type(pipe).__name__,
        family=entry.family,
        memory_mode=entry.memory_mode,
        dtype=str(entry.dtype).removeprefix("torch."),
        quantization=entry.quantization,  # the resolved one (the model's default if unset)
    )
    if task == "image2image" and getattr(pipe, "image_is_reference", False):
        params["image_as_reference"] = True  # FLUX.3 edits the input as a reference: no strength
    if getattr(pipe, "distilled", False) and entry.family == "flux3":
        params["guidance_applied"] = False  # step-distilled: no CFG

    params["scheduler_id"] = _set_scheduler(pipe, entry, request.scheduler_id)
    # LoRAs that matched no layer of this model (another model family) are not applied
    skipped = [
        lora.name for lora in request.loras or [] if lora.name and lora.name not in entry.adapters
    ]
    if skipped:
        params["loras_skipped"] = skipped
    if embeddings:
        params["embeddings"] = [e for e in embeddings if e in entry.embeddings]
        missed = {
            e: entry.embeddings_skipped.get(e, "not found in the embeddings folders")
            for e in embeddings
            if e not in entry.embeddings
        }
        if missed:
            params["embeddings_skipped"] = list(missed)
            params["embeddings_skipped_reasons"] = missed

    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": request.height,
        "width": request.width,
        "num_inference_steps": request.num_inference_steps,
        "num_images_per_prompt": num_outputs,
        "output_type": output_type,
    }
    if negative_prompt and "negative_prompt" in call_params:
        kwargs["negative_prompt"] = negative_prompt
    elif negative_prompt:
        params["negative_prompt_applied"] = False

    # Noise schedule
    if request.custom_sigmas:
        if "sigmas" not in call_params:
            raise ValueError(f"{entry.pipeline_class} does not accept custom sigmas")
        if "sigmas" not in inspect.signature(pipe.scheduler.set_timesteps).parameters:
            raise ValueError(
                f"Scheduler {type(pipe.scheduler).__name__} does not support custom sigmas; "
                "choose EulerDiscreteScheduler (UNet models) or the default flow-matching scheduler."
            )
        kwargs["sigmas"] = list(request.custom_sigmas)
        params["custom_sigmas_applied"] = True

    # Guidance (constant or scheduled), over the timesteps the scheduler will run
    applies_strength = task == "image2image" and "strength" in call_params
    est_steps = callback_steps(pipe, request, task, strength if applies_strength else None)
    schedule = parse_guidance_schedule(request.guidance_scale, est_steps)
    # Qwen-Image style pipelines run real CFG through `true_cfg_scale` (needs a negative prompt);
    # their `guidance_scale` only exists for guidance-distilled variants.
    gs_param = call_signature.get("guidance_scale")
    uses_true_cfg = "true_cfg_scale" in call_params and (
        gs_param is None or gs_param.default is None
    )
    if uses_true_cfg:
        kwargs["true_cfg_scale"] = schedule[0]
        if schedule[0] > 1 and "negative_prompt" not in kwargs:
            kwargs["negative_prompt"] = " "
        params["guidance_parameter"] = "true_cfg_scale"
    else:
        kwargs["guidance_scale"] = schedule[0]
    callbacks_enabled = "callback_on_step_end" in call_params
    scheduled = not is_constant(schedule)
    if scheduled and (entry.family not in DYNAMIC_CFG_FAMILIES or not callbacks_enabled):
        logger.warning(
            "Scheduled guidance is not supported for %s; using %.2f",
            entry.pipeline_class,
            schedule[0],
        )
        params["guidance_schedule_applied"] = False
        scheduled = False
    elif scheduled:
        params["guidance_schedule_applied"] = True
        params["guidance_values"] = [round(v, 4) for v in schedule]

    cfg_active = schedule[0] > 1.0

    from gradient.ai.lab.probes import ModulationController

    all_probes = list(probes or [])
    if request.modulation:
        if not callbacks_enabled:
            raise ValueError(
                f"{entry.pipeline_class} does not support step callbacks, so modulation is unavailable"
            )
        all_probes.insert(0, ModulationController(request.modulation, request))

    # A1111 prompt syntax (weights, long prompts, editing) for CLIP models
    syntax_probe = None
    plain_needed = any(getattr(p, "needs_plain_prompt", False) for p in all_probes)
    if (
        request.prompt_syntax != "plain"
        and not plain_needed
        and "prompt_embeds" in call_params
        and not (call_overrides and "prompt_embeds" in call_overrides)
        and (callbacks_enabled or "[" not in prompt + (negative_prompt or ""))
    ):
        syntax_probe = prompt_syntax.plan(
            pipe,
            prompt,
            negative_prompt,
            request.prompt_syntax,
            est_steps,
        )
    if syntax_probe is not None:
        all_probes.append(syntax_probe)
    if request.regions:
        from . import regions as regional

        if regional.supported(pipe):
            all_probes.append(regional.RegionalPrompts(request.regions))
            params["regions_applied"] = True
        else:
            params["regions_applied"] = False  # regional prompts need a UNet (SD 1.x/2.x, SDXL)
    if request.tiling != "none":
        from .tiling import TilingProbe

        # probes that keep latents by position (the Explorer) need them where they are
        fixed = any(getattr(p, "needs_fixed_latents", False) for p in all_probes)
        all_probes.append(TilingProbe(request.tiling, base_seed, roll=False if fixed else None))
    elif (count := prompt_syntax.token_count(pipe, prompt)) and count > 75:
        params["prompt_truncated"] = True  # the pipeline reads only the first 75 tokens
        if plain_needed and request.prompt_syntax != "plain":
            params["prompt_syntax_applied"] = False

    from gradient.ai.diffusion import preview as live_preview

    if callbacks_enabled and live_preview.enabled():
        all_probes.append(live_preview.LivePreview(request.height, request.width))

    def on_step_end(pipeline, step: int, timestep, callback_kwargs: dict) -> dict:
        check_cancelled()
        progress_tracker.update(step + 1)
        if scheduled and step + 1 < len(schedule):
            value = schedule[step + 1]
            # The CFG batch layout is fixed at the first step: keep CFG on (>1) or off (<=1).
            pipeline._guidance_scale = max(value, 1.0001) if cfg_active else min(value, 1.0)
        for probe in all_probes:
            callback_kwargs = probe.on_step_end(pipeline, step, timestep, callback_kwargs)
        return callback_kwargs

    if callbacks_enabled:
        kwargs["callback_on_step_end"] = on_step_end

    # Per-image seeds => each image is reproducible from its own logged seed.
    seeds = [(base_seed + i) % (2**32) for i in range(num_outputs)]
    exec_device = getattr(pipe, "_execution_device", get_device())
    gen_device = "cpu" if torch.device(exec_device).type == "mps" else exec_device
    kwargs["generator"] = [torch.Generator(device=gen_device).manual_seed(s) for s in seeds]

    if task == "image2image":
        if init_image_b64 is not None:
            kwargs["image"] = prepare_init_image(init_image_b64, request.width, request.height)
        elif not (call_overrides and "image" in call_overrides):  # latents given directly
            raise ValueError("image_base64 is required for image-to-image")
        if strength is not None and "strength" in call_params:
            kwargs["strength"] = strength
            steps = request.num_inference_steps
            if init_image_b64 is not None and not request.custom_sigmas and steps * strength < 1:
                raise ValueError(
                    f"Strength {strength:g} of {steps} steps runs no step: raise the steps or "
                    f"the strength (at least {1 / steps:.2f})"
                )

    if call_overrides:
        kwargs.update(call_overrides)
        if "prompt_embeds" in call_overrides:
            kwargs.pop("prompt", None)
            kwargs.pop("negative_prompt", None)

    kwargs = {k: v for k, v in kwargs.items() if k in call_params or k == "callback_on_step_end"}
    probe_steps = est_steps

    vae = getattr(pipe, "vae", None)
    if vae is not None and hasattr(vae, "enable_tiling"):
        if request.width * request.height >= int(
            get_setting("performance.vae_tiling_min_pixels", 1572864)
        ):
            vae.enable_tiling()
        elif hasattr(vae, "disable_tiling"):
            vae.disable_tiling()

    progress_tracker.start(task, request.model_id, est_steps)
    attached: list = []
    try:
        with torch.inference_mode():
            for probe in all_probes:
                probe.attach(pipe, entry, probe_steps, kwargs)
                attached.append(probe)
            if all_probes:
                allowed = set(getattr(pipe, "_callback_tensor_inputs", ["latents"]))
                wanted = {"latents"} | {k for probe in all_probes for k in probe.tensor_inputs}
                kwargs["callback_on_step_end_tensor_inputs"] = sorted(wanted & allowed)
            check_cancelled()
            factor = request.linked_noise or 1
            if factor > 1 and task == "text2image":
                params["linked_noise_full_size"] = [request.width * factor, request.height * factor]
                with linked_noise(pipe, factor, params):
                    output = pipe(**kwargs)
            else:
                output = pipe(**kwargs)
    except BaseException:
        # an interrupted call skips the pipeline's own offload hooks; free VRAM now
        free = getattr(pipe, "maybe_free_model_hooks", None)
        if callable(free):
            try:
                free()
            except Exception:
                pass
        raise
    finally:
        for probe in reversed(attached):
            probe.detach()
        progress_tracker.finish()
    for probe in all_probes:
        params.update(probe.report())
    images = list(output.images)
    if not images:
        raise RuntimeError("Pipeline returned no images")
    return GenerationResult(images=images, seeds=seeds, params=params)


# --------------------------------------------------------------------------- async wrappers
async def _create_run(run_uuid: str, run_type: str, params: dict, start_time: float) -> int | None:
    try:
        async with get_db_session() as db:
            run = ExperimentRun(
                run_uuid=run_uuid,
                run_type=run_type,
                experiment_uuid=current_experiment(),
                start_time=datetime.datetime.fromtimestamp(start_time, tz=datetime.UTC),
                status="running",
                base_parameters=params,
            )
            db.add(run)
            await db.flush()
            return run.id
    except Exception as e:
        logger.error("Run %s: could not create DB record: %s", run_uuid, e)
        return None


def _save_outputs(
    result: GenerationResult, run_uuid: str, prefix: str
) -> list[tuple[str, dict, Image.Image]]:
    out_dir = get_output_base_path() / run_uuid
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for img, seed in zip(result.images, result.seeds, strict=False):
        params = {**result.params, "seed": seed}
        path = out_dir / f"{prefix}_{uuid.uuid4().hex[:8]}_seed{seed}.png"
        img.save(path, "PNG", pnginfo=png_info(params))
        saved.append((str(path.resolve()), params, img))
    return saved


async def _log_outputs(
    db_run_id: int, saved: list[tuple[str, dict, Image.Image]], output_type: str = "image"
) -> list[int | None]:
    """Add saved files to the gallery; returns their ids (None where logging failed)."""
    try:
        async with get_db_session() as db:
            rows = [
                GeneratedOutput(
                    run_id=db_run_id,
                    output_type=output_type,
                    file_path=path,
                    parameters=params,
                    creation_time=datetime.datetime.now(tz=datetime.UTC),
                    **{**output_fields(params), "width": img.width, "height": img.height},
                )
                for path, params, img in saved
            ]
            db.add_all(rows)
            await db.flush()
            return [r.id for r in rows]
    except Exception as e:
        logger.error("Run %s: could not log outputs: %s", db_run_id, e)
        return [None] * len(saved)


async def _run(
    run_type: str,
    request: Text2ImageRequest | ImageToImageRequest,
    parent_run_uuid: str | None,
    parent_run_id: int | None,
) -> tuple[list[ImageResult], float, str]:
    start = time.time()
    run_uuid = parent_run_uuid or str(uuid.uuid4())
    db_run_id = parent_run_id
    if parent_run_uuid is None:
        logged = request.model_dump(mode="json", exclude={"image_base64"})
        if isinstance(request, ImageToImageRequest):
            logged["image_provided"] = True
        db_run_id = await _create_run(run_uuid, run_type, logged, start)

    task = "image2image" if isinstance(request, ImageToImageRequest) else "text2image"
    try:
        result = await run_gpu_task(
            generate_images,
            request,
            task,
            getattr(request, "image_base64", None),
            getattr(request, "strength", None),
            request.num_outputs,
        )
    except JobCancelled:
        if db_run_id and parent_run_uuid is None:
            await update_run_status(db_run_id, "cancelled", end_time=time.time())
        raise
    except Exception as e:
        if db_run_id and parent_run_uuid is None:
            await update_run_status(
                db_run_id, "failed", error=f"{type(e).__name__}: {e}", end_time=time.time()
            )
        raise

    prefix = "t2i" if task == "text2image" else "i2i"
    saved = _save_outputs(result, run_uuid, prefix)
    ids: list[int | None] = [None] * len(saved)
    if db_run_id:
        ids = await _log_outputs(db_run_id, saved)
        if parent_run_uuid is None:
            await update_run_status(db_run_id, "completed", end_time=time.time())
    images = [
        ImageResult(
            image_base64=_encode_png(img, p),
            seed=p["seed"],
            parameters=p,
            output_id=out_id,
            run_uuid=run_uuid,
        )
        for (_, p, img), out_id in zip(saved, ids, strict=True)
    ]

    elapsed_ms = (time.time() - start) * 1000
    logger.info("Run %s (%s): %d image(s) in %.0f ms", run_uuid, run_type, len(images), elapsed_ms)
    return images, elapsed_ms, run_uuid


async def run_text_to_image(
    request: Text2ImageRequest, parent_run_uuid: str | None = None, parent_run_id: int | None = None
) -> Text2ImageResponse:
    images, ms, run_uuid = await _run("text_to_image", request, parent_run_uuid, parent_run_id)
    return Text2ImageResponse(
        images=images, request_params=request, performance_ms=ms, run_uuid=run_uuid
    )


async def run_image_to_image(
    request: ImageToImageRequest,
    parent_run_uuid: str | None = None,
    parent_run_id: int | None = None,
) -> ImageToImageResponse:
    images, ms, run_uuid = await _run("image_to_image", request, parent_run_uuid, parent_run_id)
    return ImageToImageResponse(
        images=images, request_params=request, performance_ms=ms, run_uuid=run_uuid
    )
