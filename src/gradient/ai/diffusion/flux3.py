# src/gradient/ai/diffusion/flux3.py
"""FLUX.3 Image Klein (Black Forest Labs, October 2026) through diffusers' modular pipeline.

FLUX.3 ships as a *modular* checkpoint (`modular_model_index.json`, loaded with
`ModularPipeline` and `load_components`), not as a `DiffusionPipeline`. `Flux3Pipeline` puts it
behind the call GRADIENT's generation uses (`pipe(prompt=..., callback_on_step_end=...)`), so
the queue, seeds, gallery, live preview, Stop, custom sigmas and LoRAs work as for other models:

* the prompt upsampler (a separate Qwen3.5 model that rewrites the prompt) is left out, so a
  prompt renders as written and the same seed gives the same image;
* GRADIENT's step callback runs as an extra block inside the denoising loop (modular pipelines
  have no `callback_on_step_end`), with the packed latent tokens as `latents`;
* the text encoder's processor is loaded as its tokenizer and chat template only: the full
  Qwen3-VL processor needs torchvision for video, and FLUX.3's text step uses only the text part;
* the VAE runs in float32, as Black Forest Labs run it.

Two checkpoints: the step-distilled one (16 steps, no CFG; `Flux3DistilledAutoBlocks`) and the
base model (CFG through a guider, negative prompt; `Flux3AutoBlocks`). An input image is a
*reference*: FLUX.3 edits or recomposes it as the prompt says (there is no strength).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

logger = logging.getLogger(__name__)

MODULAR_INDEX = "modular_model_index.json"
SKIPPED_COMPONENTS = ("tokenizer", "prompt_upsampler", "prompt_upsampler_processor")


# --------------------------------------------------------------------------- the index
def read_index(load_path: str | Path) -> dict[str, Any] | None:
    """modular_model_index.json of a local folder or a Hub repo (None if there is none)."""
    path = Path(load_path)
    if path.is_dir():
        f = path / MODULAR_INDEX
        if not f.is_file():
            return None
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    if "/" not in str(load_path) or path.exists():
        return None
    try:
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(str(load_path), MODULAR_INDEX)).read_text("utf-8"))
    except Exception:
        return None


def _flow_map(load_path: str | Path | None) -> bool | None:
    """Whether the transformer is a flow-map (step-distilled) model, from its config."""
    if load_path is None:
        return None
    path = Path(load_path) / "transformer" / "config.json"
    try:
        if not path.is_file():
            if Path(load_path).exists() or "/" not in str(load_path):
                return None
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(str(load_path), "transformer/config.json"))
        return bool(json.loads(path.read_text(encoding="utf-8")).get("flow_map", False))
    except Exception:
        return None


def blocks_class(index: dict[str, Any] | None, load_path: str | Path | None = None) -> str | None:
    """The FLUX.3 blocks class of a modular index, or None for anything else: from the index's
    blocks or pipeline class, else from its transformer class (distilled if the transformer is
    a flow-map model)."""
    if not index:
        return None
    name = index.get("_blocks_class_name") or ""
    cls = index.get("_class_name") or ""
    if name.startswith("Flux3"):
        return name
    if cls.startswith("Flux3"):  # an index that names only the pipeline class
        return "Flux3DistilledAutoBlocks" if "Distilled" in cls else "Flux3AutoBlocks"
    entry = index.get("transformer")
    if isinstance(entry, list) and len(entry) >= 2 and str(entry[1]).startswith("Flux3"):
        flow = _flow_map(load_path)
        if flow is None:
            flow = "base" not in str(load_path or "").lower()
        return "Flux3DistilledAutoBlocks" if flow else "Flux3AutoBlocks"
    return None


def pipeline_class_name(
    index: dict[str, Any] | None, load_path: str | Path | None = None
) -> str | None:
    """A class name for GRADIENT's family rules ("Flux3...Pipeline")."""
    name = blocks_class(index, load_path)
    if name is None:
        return None
    return "Flux3DistilledModularPipeline" if "Distilled" in name else "Flux3ModularPipeline"


def is_distilled(index: dict[str, Any] | None, load_path: str | Path | None = None) -> bool:
    return "Distilled" in (blocks_class(index, load_path) or "")


def _spec(index: dict[str, Any], name: str) -> dict[str, Any]:
    entry = index.get(name)
    if isinstance(entry, list) and entry and isinstance(entry[-1], dict):
        return entry[-1]
    return {}


# --------------------------------------------------------------------------- tokenizer
class TextProcessor:
    """The text half of the Qwen3-VL processor: a tokenizer plus the processor's chat template.

    FLUX.3's text step calls only `apply_chat_template` and `.tokenizer`; the full processor
    would also build Qwen3-VL's video processor, which needs torchvision."""

    def __init__(self, tokenizer, chat_template: str | None = None):
        self.tokenizer = tokenizer
        self.chat_template = chat_template or getattr(tokenizer, "chat_template", None)

    def apply_chat_template(self, conversation, **kwargs):
        kwargs.setdefault("chat_template", self.chat_template)
        return self.tokenizer.apply_chat_template(conversation, **kwargs)

    @staticmethod
    def _template(folder: Path) -> str | None:
        jinja = folder / "chat_template.jinja"
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8")
        js = folder / "chat_template.json"
        if js.is_file():
            try:
                return json.loads(js.read_text(encoding="utf-8")).get("chat_template")
            except ValueError:
                return None
        return None

    @classmethod
    def from_spec(cls, load_path: str, spec: dict[str, Any]) -> TextProcessor:
        """From where the index says: BFL's repos keep the processor files in `text_encoder/`
        (tokenizer.json, chat_template.json), a local folder first, else the Hub."""
        from transformers import AutoTokenizer

        repo = spec.get("pretrained_model_name_or_path") or load_path
        sub = spec.get("subfolder")
        sub = "tokenizer" if sub is None else sub
        if Path(load_path).is_dir():
            local = Path(load_path) / sub if sub else Path(load_path)
            if (local / "tokenizer.json").is_file() or (local / "tokenizer_config.json").is_file():
                return cls(AutoTokenizer.from_pretrained(str(local)), cls._template(local))
        extra = {"subfolder": sub} if sub else {}
        revision = spec.get("revision")
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, **extra)
        template = None
        from huggingface_hub import hf_hub_download

        for name in ("chat_template.jinja", "chat_template.json"):
            try:
                path = Path(hf_hub_download(repo, name, revision=revision, **extra))
            except Exception:
                continue
            template = cls._template(path.parent)
            if template:
                break
        return cls(tokenizer, template)

    def save_pretrained(self, folder, **kwargs) -> None:
        folder = Path(folder)
        self.tokenizer.save_pretrained(str(folder), **kwargs)
        if self.chat_template:
            (folder / "chat_template.jinja").write_text(self.chat_template, encoding="utf-8")


# --------------------------------------------------------------------------- step hook
def _step_block_class():
    from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks
    from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, OutputParam

    class GradientStepBlock(ModularPipelineBlocks):
        """Runs GRADIENT's step callback at the end of every denoising step."""

        model_name = "flux3"

        def __init__(self):
            super().__init__()
            self.callback = None  # set for one call by Flux3Pipeline.__call__

        @property
        def description(self) -> str:
            return "GRADIENT's step callback (live preview, Stop, probes)"

        @property
        def inputs(self) -> list[InputParam]:
            return [InputParam("latents", required=True, type_hint=torch.Tensor)]

        @property
        def intermediate_outputs(self) -> list[OutputParam]:
            return [OutputParam("latents", type_hint=torch.Tensor)]

        def __call__(self, components, block_state, i: int, t: torch.Tensor):
            callback = self.callback
            if callback is not None:
                out = callback(i, t, {"latents": block_state.latents})
                if out and torch.is_tensor(out.get("latents")):
                    block_state.latents = out["latents"]
            return components, block_state

    return GradientStepBlock


def _loops(block) -> list:
    from diffusers.modular_pipelines.modular_pipeline import LoopSequentialPipelineBlocks

    found = []
    if isinstance(block, LoopSequentialPipelineBlocks):
        found.append(block)
    for sub in (getattr(block, "sub_blocks", None) or {}).values():
        found.extend(_loops(sub))
    return found


def _is_step(block) -> bool:
    return type(block).__name__ == "GradientStepBlock"


def make_blocks(name: str, upsampler: bool = False):
    """FLUX.3 blocks without the prompt upsampler and with GRADIENT's step block in every
    denoising loop."""
    import diffusers

    cls = getattr(diffusers, name, None)
    if cls is None:
        raise ValueError(f"This diffusers version has no {name}; update diffusers (0.42 or newer).")
    blocks = cls()
    if not upsampler:
        blocks.sub_blocks.pop("prompt_upsampler", None)
    step = _step_block_class()()
    loops = _loops(blocks)
    if not loops:
        raise ValueError(f"{name} has no denoising loop to attach to")
    for loop in loops:
        loop.sub_blocks.insert("gradient_step", step, len(loop.sub_blocks))
    return blocks


# --------------------------------------------------------------------------- the pipeline
class Flux3Pipeline:
    """A FLUX.3 modular pipeline with the DiffusionPipeline call GRADIENT uses."""

    _callback_tensor_inputs = ["latents"]
    image_is_reference = True

    def __init__(self, modular, distilled: bool, manager=None):
        self._modular = modular
        # init_pipeline copies the blocks: hook the step blocks of the pipeline's own copy
        loops = _loops(modular._blocks)
        self._steps = [b for loop in loops for b in loop.sub_blocks.values() if _is_step(b)]
        if not self._steps:
            raise ValueError("FLUX.3 pipeline without GRADIENT's step block")
        for loop in loops:
            loop._progress_bar_config = {"disable": True}
        self._manager = manager
        self.distilled = distilled
        self._device = torch.device("cpu")
        self._num_timesteps = 0
        self._guidance_scale = 1.0
        self._offload = False

    # ---- components
    def __getattr__(self, name: str):
        if name.startswith("__") or name in ("_modular", "_steps"):
            raise AttributeError(name)
        return getattr(self._modular, name)

    @property
    def scheduler(self):
        return self._modular.scheduler

    @scheduler.setter
    def scheduler(self, value) -> None:
        self._modular.update_components(scheduler=value)

    @property
    def components(self) -> dict[str, Any]:
        return dict(self._modular.components)

    def _modules(self) -> dict[str, torch.nn.Module]:
        return {k: v for k, v in self._modular.components.items() if isinstance(v, torch.nn.Module)}

    @property
    def vae_scale_factor(self) -> int:
        return int(self._modular.vae_scale_factor)

    @property
    def _execution_device(self) -> torch.device:
        return self._device

    @property
    def do_classifier_free_guidance(self) -> bool:
        return (not self.distilled) and self._guidance_scale > 1

    # ---- placement
    def to(self, device=None, *args, **kwargs):
        if isinstance(device, (str, torch.device)):
            self._device = torch.device(device)
        for name, module in self._modules().items():
            if name == "vae":
                module.to(device=self._device)  # keeps its float32
            else:
                module.to(self._device)
        return self

    def enable_model_cpu_offload(self, device=None, **_):
        """Move each model to the GPU only while it runs (components manager auto-offload)."""
        self._device = torch.device(device or "cuda")
        if self._manager is None:
            raise RuntimeError("no components manager")
        self._manager.enable_auto_cpu_offload(device=self._device)
        self._offload = True

    def enable_group_offload(self, onload_device=None, **kwargs):
        from diffusers.hooks import apply_group_offloading

        self._device = torch.device(onload_device or "cuda")
        for module in self._modules().values():
            if hasattr(module, "enable_group_offload"):
                module.enable_group_offload(onload_device=self._device, **kwargs)
            else:
                apply_group_offloading(module, onload_device=self._device, **kwargs)
        self._offload = True

    def enable_sequential_cpu_offload(self, device=None, **_):
        from accelerate import cpu_offload

        self._device = torch.device(device or "cuda")
        for module in self._modules().values():
            cpu_offload(module, execution_device=self._device)
        self._offload = True

    def maybe_free_model_hooks(self) -> None:
        pass

    def set_progress_bar_config(self, **kwargs) -> None:
        self._modular.set_progress_bar_config(**kwargs)

    # ---- packed tokens <-> the VAE's own latent grid (live preview, latent rolling for tiling)
    def _bn(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vae = self._modular.vae
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(x.device, torch.float32)
        var = vae.bn.running_var.view(1, -1, 1, 1).to(x.device, torch.float32)
        return mean, torch.sqrt(var + vae.config.batch_norm_eps)

    def _unpack_latents(self, latents, height: int, width: int, vae_scale_factor: int):
        """(B, h*w, C*4) tokens -> (B, C, 2h, 2w) latents as the VAE encodes them."""
        from .preview import _normalize

        h = height // (vae_scale_factor * 2)
        w = width // (vae_scale_factor * 2)
        b, n, c = latents.shape
        if h * w != n:
            raise ValueError(f"{n} latent tokens don't make a {h} x {w} grid")
        x = latents.reshape(b, h, w, c).permute(0, 3, 1, 2).float()
        mean, std = self._bn(x)
        x = x * std + mean
        x = x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)  # unpatchify 2 x 2
        return _normalize(x.reshape(b, c // 4, h * 2, w * 2), self._modular.vae)

    def _pack_latents(self, grid, b: int, c: int, h: int, w: int):
        """The inverse of _unpack_latents (exact for even shifts of the grid)."""
        cfg = self._modular.vae.config
        x = grid.float()
        scaling = float(getattr(cfg, "scaling_factor", None) or 1.0)
        shift = float(getattr(cfg, "shift_factor", None) or 0.0)
        x = x / scaling + shift
        x = x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)  # patchify 2 x 2
        x = x.reshape(b, c * 4, h // 2, w // 2)
        mean, std = self._bn(x)
        x = (x - mean) / std
        return x.permute(0, 2, 3, 1).reshape(b, (h // 2) * (w // 2), c * 4).to(grid.dtype)

    def _pack_mask(self, m, b: int, c: int, h: int, w: int):
        """A region mask (b, c, h, w) in the token layout: the 2 x 2 patchify only (no VAE
        normalization: a mask isn't a latent)."""
        x = m.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        return x.reshape(b, c * 4, (h // 2) * (w // 2)).transpose(1, 2).contiguous()

    def tokens_to_grid(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """(B, seq, C) tokens -> (B, C, h, w): the form the pipeline takes `latents` in."""
        h = height // (self.vae_scale_factor * 2)
        w = width // (self.vae_scale_factor * 2)
        b, n, c = tokens.shape
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    @torch.no_grad()
    def encode_tokens(self, image, height: int, width: int) -> torch.Tensor:
        """A picture as the pipeline's clean latent tokens (1, seq, C): VAE mode, 2 x 2
        patchify, batch-norm normalized, as FLUX.3 encodes its reference images."""
        import numpy as np

        vae = self._modular.vae
        img = image.convert("RGB").resize((width, height))
        x = torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        device = next(vae.parameters()).device
        raw = vae.encode(x.to(device, vae.dtype)).latent_dist.mode().float()
        b, c, h, w = raw.shape
        z = raw.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        z = z.reshape(b, c * 4, h // 2, w // 2)
        mean, std = self._bn(z)
        z = (z - mean) / std
        return z.flatten(2).transpose(1, 2).float().cpu()

    def noise_tokens(self, seed: int, height: int, width: int, device=None) -> torch.Tensor:
        """The starting noise of a render with this seed, as tokens (1, seq, C) on the CPU
        (drawn as the pipeline draws it: float32, on the generator's device)."""
        from diffusers.utils.torch_utils import randn_tensor

        device = torch.device(device or self._device)
        gen_device = "cpu" if device.type == "mps" else device
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))
        shape = (
            1,
            int(self._modular.num_channels_latents),
            height // (self.vae_scale_factor * 2),
            width // (self.vae_scale_factor * 2),
        )
        z = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32)
        return z.flatten(2).transpose(1, 2).float().cpu()

    def schedule(
        self, steps: int, height: int | None = None, width: int | None = None
    ) -> list[float]:
        """The σ levels a render of `steps` steps runs through (with the final 0), as the
        pipeline's timesteps step sets them."""
        import copy

        import numpy as np

        sched = copy.deepcopy(self._modular.scheduler)
        sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device="cpu")
        return [float(v) for v in sched.sigmas]

    # ---- the call
    def __call__(
        self,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        num_images_per_prompt: int = 1,
        generator=None,
        latents: torch.Tensor | None = None,
        sigmas: list[float] | None = None,
        image=None,
        output_type: str = "pil",
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs: list[str] | None = None,
    ):
        inputs: dict[str, Any] = {
            "prompt": prompt,
            "num_images_per_prompt": num_images_per_prompt,
            "output_type": output_type,
        }
        for key, value in (
            ("height", height),
            ("width", width),
            ("num_inference_steps", num_inference_steps),
            ("generator", generator),
            ("latents", latents),
            ("sigmas", sigmas),
        ):
            if value is not None:
                inputs[key] = value
        if image is not None:
            inputs["image"] = image
        self._num_timesteps = len(sigmas) if sigmas else int(num_inference_steps or 0)
        if not self.distilled:
            self._guidance_scale = 1.0 if guidance_scale is None else float(guidance_scale)
            guider = getattr(self._modular, "guider", None)
            if guider is not None:
                guider.guidance_scale = self._guidance_scale  # 1 or less turns CFG off
            if negative_prompt:
                inputs["negative_prompt"] = negative_prompt

        def step(i, t, kw):
            if callback_on_step_end is None:
                return kw
            return callback_on_step_end(self, i, t, kw)

        for block in self._steps:
            block.callback = step
        try:
            images = self._modular(**inputs, output="images")
        finally:
            for block in self._steps:
                block.callback = None
        if torch.is_tensor(images):
            images = list(images)
        return SimpleNamespace(images=list(images))


# --------------------------------------------------------------------------- loading
def _quantized(spec, load_path: str, dtype: torch.dtype) -> tuple[dict[str, Any], dict[str, Any]]:
    """({component: quantization config}, {component: model loaded here}) for a precision spec:
    the transformer always, the Qwen3-VL text encoder with `+text`. A GGUF file replaces the
    transformer; its text encoder then uses torchao int8."""
    from . import quantization as quant

    configs: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    if spec is None or spec.name == "none":
        return configs, loaded
    reason = quant.unavailable_reason(spec)
    if reason:
        raise ValueError(f"Can't use {spec.key}: {reason}")
    if spec.name == "gguf":
        arch = quant.gguf_architecture(spec.gguf_file or "")
        flow = _flow_map(load_path)
        if arch in ("flux3-base", "flux3-distilled") and flow is not None:
            gguf_distilled = arch == "flux3-distilled"
            if gguf_distilled != flow:
                kind = {True: "step-distilled", False: "base"}
                raise ValueError(
                    f"{spec.gguf_file} is a {kind[gguf_distilled]} FLUX.3 GGUF and this model "
                    f"is the {kind[flow]} one; pick the matching file (step-distilled GGUFs "
                    "usually have _sd in their name)"
                )
        parts = {"transformer": ("diffusers", "Flux3Transformer2DModel")}
        loaded["transformer"] = quant.load_gguf_denoiser(spec, load_path, parts, dtype)
    else:
        configs["transformer"] = quant._component_config(spec, dtype, "diffusers")
    if spec.text:
        text = spec if spec.name != "gguf" else quant.QuantSpec("torchao-int8")
        if quant.unavailable_reason(text):
            raise ValueError(f"Can't quantize the text encoder: {quant.unavailable_reason(text)}")
        configs["text_encoder"] = quant._component_config(text, dtype, "transformers")
    return configs, loaded


def _has_transformer_weights(load_path: str) -> bool:
    folder = Path(load_path) / "transformer"
    if not Path(load_path).is_dir():
        return True  # a Hub repo: assume complete
    return any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))


def load(
    load_path: str, dtype: torch.dtype, index: dict[str, Any] | None = None, spec=None
) -> Flux3Pipeline:
    """Load a FLUX.3 modular checkpoint (folder or Hub repo) as a Flux3Pipeline, optionally
    quantized (`spec`, a quantization.QuantSpec: bitsandbytes, torchao or a GGUF transformer)."""
    from diffusers.modular_pipelines import ComponentsManager

    index = index or read_index(load_path)
    name = blocks_class(index, load_path)
    if name is None:
        raise ValueError(f"{load_path} is not a FLUX.3 modular checkpoint")
    configs, loaded = _quantized(spec, load_path, dtype)
    blocks = make_blocks(name)
    manager = ComponentsManager()
    modular = blocks.init_pipeline(load_path, components_manager=manager)
    names = [n for n in modular.pretrained_component_names if n not in SKIPPED_COMPONENTS]
    if loaded:
        modular.update_components(**loaded)
    for n in names:
        if n in configs:
            modular.load_components(names=[n], dtype=dtype, quantization_config=configs[n])
    rest = [n for n in names if n != "vae" and n not in configs and n not in loaded]
    if rest:
        modular.load_components(names=rest, dtype=dtype)
    if "vae" in names:
        modular.load_components(names=["vae"], dtype=torch.float32)
    modular.update_components(
        tokenizer=TextProcessor.from_spec(load_path, _spec(index, "tokenizer"))
    )
    if getattr(modular, "transformer", None) is None and not _has_transformer_weights(load_path):
        raise ValueError(
            "This FLUX.3 download has no transformer weights (it is meant for GGUF files): "
            "choose a FLUX.3 GGUF under Precision"
        )
    missing = [
        n for n in ("transformer", "vae", "text_encoder") if getattr(modular, n, None) is None
    ]
    if missing:
        raise ValueError(f"FLUX.3 checkpoint {load_path} lacks {', '.join(missing)}")
    return Flux3Pipeline(modular, is_distilled(index, load_path), manager)
