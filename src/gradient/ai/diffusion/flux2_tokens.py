# src/gradient/ai/diffusion/flux2_tokens.py
"""FLUX.2 ([dev] and [klein]) latents as GRADIENT's tools need them.

FLUX.2 keeps its latents as tokens (B, h*w, C*4): the VAE's latents patchified 2 x 2, batch-norm
normalized and flattened row by row. Its own pipeline only unpacks them with position ids, and
its image input is a reference (not image-to-image). `token_ops(pipe)` gives the same helpers
the FLUX.3 wrapper has (pack/unpack to the VAE grid, region masks, encoding a picture, a seed's
starting noise, the schedule), so the Explorer, the settle map and previews treat both alike.
"""

from __future__ import annotations

import importlib

import torch

FLUX2_PIPELINES = {"Flux2Pipeline", "Flux2KleinPipeline"}


def token_ops(pipe):
    """The packed-latent helpers of a pipeline: an adapter for FLUX.2, else the pipeline."""
    return Flux2Tokens(pipe) if type(pipe).__name__ in FLUX2_PIPELINES else pipe


class Flux2Tokens:
    image_is_reference = True  # the image input conditions; branches noise the estimate themselves

    def __init__(self, pipe):
        self.pipe = pipe
        self.vae = pipe.vae
        self.vae_scale_factor = pipe.vae_scale_factor

    # ---- packed tokens <-> the VAE's own latent grid
    def _bn(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(x.device, torch.float32)
        var = self.vae.bn.running_var.view(1, -1, 1, 1).to(x.device, torch.float32)
        return mean, torch.sqrt(var + self.vae.config.batch_norm_eps)

    def _grid(self, height: int, width: int) -> tuple[int, int]:
        return height // (self.vae_scale_factor * 2), width // (self.vae_scale_factor * 2)

    def _unpack_latents(self, latents, height: int, width: int, vae_scale_factor: int = 8):
        """(B, h*w, C*4) tokens -> (B, C, 2h, 2w) latents as the VAE encodes them."""
        from .preview import _normalize

        h, w = self._grid(height, width)
        b, n, c = latents.shape
        if h * w != n:
            raise ValueError(f"{n} latent tokens don't make a {h} x {w} grid")
        x = latents.reshape(b, h, w, c).permute(0, 3, 1, 2).float()
        mean, std = self._bn(x)
        x = x * std + mean
        x = x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)  # unpatchify 2 x 2
        return _normalize(x.reshape(b, c // 4, h * 2, w * 2), self.vae)

    def _pack_latents(self, grid, b: int, c: int, h: int, w: int):
        """The inverse of _unpack_latents."""
        cfg = self.vae.config
        x = grid.float()
        mean_cfg, std_cfg = getattr(cfg, "latents_mean", None), getattr(cfg, "latents_std", None)
        scaling = float(getattr(cfg, "scaling_factor", None) or 1.0)
        if mean_cfg is not None and std_cfg is not None and len(mean_cfg) == c:
            m = torch.tensor(mean_cfg, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
            s = torch.tensor(std_cfg, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
            x = x * s / scaling + m
        else:
            x = x / scaling + float(getattr(cfg, "shift_factor", None) or 0.0)
        x = x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)  # patchify 2 x 2
        x = x.reshape(b, c * 4, h // 2, w // 2)
        mean, std = self._bn(x)
        x = (x - mean) / std
        return x.permute(0, 2, 3, 1).reshape(b, (h // 2) * (w // 2), c * 4).to(grid.dtype)

    def _pack_mask(self, m, b: int, c: int, h: int, w: int):
        """A region mask (b, c, h, w) in the token layout: the 2 x 2 patchify only."""
        x = m.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        return x.reshape(b, c * 4, (h // 2) * (w // 2)).transpose(1, 2).contiguous()

    def tokens_to_grid(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """(B, seq, C) tokens -> (B, C, h, w): the form the pipeline takes `latents` in."""
        h, w = self._grid(height, width)
        b, _, c = tokens.shape
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    @torch.no_grad()
    def encode_tokens(self, image, height: int, width: int) -> torch.Tensor:
        """A picture as clean latent tokens (1, seq, C), as FLUX.2 encodes its reference images
        (VAE mode, 2 x 2 patchify, batch-norm normalized)."""
        import numpy as np

        img = image.convert("RGB").resize((width, height))
        x = torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        device = next(self.vae.parameters()).device
        raw = self.vae.encode(x.to(device, self.vae.dtype)).latent_dist.mode().float()
        b, c, h, w = raw.shape
        z = raw.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        z = z.reshape(b, c * 4, h // 2, w // 2)
        mean, std = self._bn(z)
        return ((z - mean) / std).flatten(2).transpose(1, 2).float().cpu()

    def noise_tokens(self, seed: int, height: int, width: int, device=None) -> torch.Tensor:
        """The starting noise of a render with this seed, as tokens (1, seq, C) on the CPU,
        drawn as the pipeline draws it (on the generator's device, in the prompt's dtype)."""
        from diffusers.utils.torch_utils import randn_tensor

        from gradient.ai.lab.probes import denoiser_of
        from gradient.ai.lab.unet_sampler import weight_dtype

        device = torch.device(device or self.pipe._execution_device)
        gen_device = "cpu" if device.type == "mps" else device
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))
        h, w = self._grid(height, width)
        shape = (1, self.pipe.transformer.config.in_channels, h, w)
        dtype = weight_dtype(denoiser_of(self.pipe))
        z = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        return z.flatten(2).transpose(1, 2).float().cpu()

    def schedule(self, steps: int, height: int, width: int) -> list[float]:
        """The σ levels a render runs through (with the final 0), as the pipeline sets them
        (its sigmas shifted by the empirical mu of the image's size)."""
        import copy

        import numpy as np

        sched = copy.deepcopy(self.pipe.scheduler)
        h, w = self._grid(height, width)
        module = importlib.import_module(type(self.pipe).__module__)
        kw: dict = {"device": "cpu"}
        if hasattr(module, "compute_empirical_mu"):
            kw["mu"] = module.compute_empirical_mu(image_seq_len=h * w, num_steps=steps)
        if not getattr(sched.config, "use_flow_sigmas", False):
            kw["sigmas"] = np.linspace(1.0, 1 / steps, steps)
        else:
            kw["num_inference_steps"] = steps
        sched.set_timesteps(**kw)
        return [float(v) for v in sched.sigmas]
