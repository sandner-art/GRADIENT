# src/gradient/ai/diffusion/regions.py
"""Regional prompts: a prompt of its own for parts of the image (SD 1.x/2.x and SDXL).

At every step the UNet also predicts each region's prompt for the conditional half of the
batch, and those predictions replace the prompt's inside the region's (feathered) box; where
regions overlap they are averaged. The unconditional prediction stays the negative prompt's,
so CFG pushes each part towards its own prompt. Global coherence comes from the shared
latents: the regions are one picture, not a collage.
"""

from __future__ import annotations

import numpy as np
import torch

from gradient.ai.lab.probes import Probe, denoiser_of


def box_mask(box: list[float], h: int, w: int, feather: float) -> torch.Tensor:
    """(1, 1, h, w) mask of a box given as fractions [x0, y0, x1, y1], with a linear edge of
    `feather` × the shorter side outside it."""
    x0, y0, x1, y1 = box
    ys = (np.arange(h) + 0.5) / h
    xs = (np.arange(w) + 0.5) / w
    f = max(1e-6, feather * min(h, w) / max(h, w))
    dx = np.maximum(np.maximum(x0 - xs, xs - x1), 0)
    dy = np.maximum(np.maximum(y0 - ys, ys - y1), 0)
    m = (
        np.clip(1 - np.hypot(dy[:, None], dx[None, :]) / f, 0, 1)
        if feather > 0
        else ((dy[:, None] == 0) & (dx[None, :] == 0)).astype(np.float64)
    )
    return torch.from_numpy(m.astype(np.float32))[None, None]


def supported(pipe) -> bool:
    from diffusers import UNet2DConditionModel

    return isinstance(getattr(pipe, "unet", None), UNet2DConditionModel) and hasattr(
        pipe, "encode_prompt"
    )


SKIP = ("sample", "timestep", "encoder_hidden_states", "added_cond_kwargs", "return_dict")


def _half(v, b: int, sl: slice):
    """The conditional half of a batched argument (ControlNet residuals and the like)."""
    if torch.is_tensor(v) and v.ndim and v.shape[0] == b:
        return v[sl]
    if isinstance(v, (tuple, list)) and v and all(torch.is_tensor(x) for x in v):
        return type(v)(_half(x, b, sl) for x in v)
    return v


class RegionalPrompts(Probe):
    needs_fixed_latents = True  # the boxes are at fixed places (no latent rolling for tiling)

    def __init__(self, regions: list) -> None:
        self.regions = regions
        self.embeds: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        self.handle = None
        self.applied = 0
        self._inside = False
        self._masks: dict[tuple[int, int], list[torch.Tensor]] = {}

    def _encode(self, pipe, prompt: str):
        device = pipe._execution_device
        out = pipe.encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        if len(out) == 4:  # SDXL: embeds, negative, pooled, negative pooled
            return out[0], out[2]
        return out[0], None

    def attach(self, pipe, entry, total_steps, kwargs):
        if not supported(pipe):
            raise ValueError("Regional prompts need an SD 1.x/2.x or SDXL model")
        with torch.no_grad():
            self.embeds = [self._encode(pipe, r.prompt) for r in self.regions]
        unet = denoiser_of(pipe)

        def hook(module, args, kw, output):
            if self._inside:
                return None
            out = (
                output[0]
                if isinstance(output, (tuple, list))
                else getattr(output, "sample", output)
            )
            if not torch.is_tensor(out) or out.ndim != 4:
                return None
            sample = args[0] if args else kw["sample"]
            t = args[1] if len(args) > 1 else kw["timestep"]
            b = out.shape[0]
            cfg = b % 2 == 0 and bool(getattr(pipe, "do_classifier_free_guidance", False))
            sl = slice(b // 2, b) if cfg else slice(0, b)
            n = sl.stop - sl.start
            x = sample[sl]
            tt = t[sl] if torch.is_tensor(t) and t.ndim and t.shape[0] == b else t
            added = kw.get("added_cond_kwargs")
            masks = self._masks.get(out.shape[-2:])
            if masks is None:
                h, w = out.shape[-2:]
                masks = [box_mask(r.box, h, w, r.feather) * r.weight for r in self.regions]
                self._masks[out.shape[-2:]] = masks
            acc = torch.zeros_like(out[sl], dtype=torch.float32)
            total = torch.zeros((1, 1, *out.shape[-2:]), dtype=torch.float32, device=out.device)
            self._inside = True
            try:
                for (emb, pooled), m in zip(self.embeds, masks, strict=True):
                    extra = {k: _half(v, b, sl) for k, v in kw.items() if k not in SKIP}
                    if added is not None:
                        extra["added_cond_kwargs"] = {
                            **added,
                            "text_embeds": pooled.to(out.device, out.dtype).expand(n, -1)
                            if pooled is not None
                            else added["text_embeds"][sl],
                            "time_ids": added["time_ids"][sl],
                        }
                    r = module(
                        x,
                        tt,
                        encoder_hidden_states=emb.to(out.device, out.dtype).expand(n, -1, -1),
                        return_dict=False,
                        **extra,
                    )[0]
                    m = m.to(out.device)
                    acc += m * r.float()
                    total += m
            finally:
                self._inside = False
            cover = total.clamp(max=1)
            mixed = out[sl].float() * (1 - cover) + acc / total.clamp(min=1e-6) * cover
            new = out.clone()
            new[sl] = mixed.to(out.dtype)
            self.applied += 1
            if isinstance(output, tuple):
                return (new, *output[1:])
            if isinstance(output, list):
                return [new, *output[1:]]
            if hasattr(output, "sample"):
                output.sample = new
                return output
            return new

        self.handle = unet.register_forward_hook(hook, with_kwargs=True)

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def report(self):
        return {"regions_steps": self.applied}
