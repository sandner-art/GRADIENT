# tests/test_linked_noise.py
"""Linked noise: a small render starts from the averaged-down noise of the big render."""

import torch

BASE = {"prompt": "a red fox", "num_inference_steps": 2, "guidance_scale": 5.0, "seed": 31}


class FirstInput:
    """The denoiser's input at its first call (the scaled starting latents)."""

    def __init__(self, module):
        self.value = None
        self.handle = module.register_forward_pre_hook(self.hook)

    def hook(self, _module, args):
        if self.value is None:
            self.value = args[0].detach().float().clone()

    def close(self):
        self.handle.remove()


def _first_input(model_id, size, linked=None):
    from gradient.ai.diffusion.loading import get_pipeline
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.diffusion.pipelines import generate_images

    pipe, _ = get_pipeline(model_id)
    probe = FirstInput(pipe.unet)
    try:
        req = Text2ImageRequest(
            model_id=model_id, width=size, height=size, linked_noise=linked, **BASE
        )
        result = generate_images(req)
    finally:
        probe.close()
    return probe.value[0], result.params


def test_linked_noise_is_the_big_renders_noise_averaged_down(tiny_sd):
    full, _ = _first_input(tiny_sd, 64)
    small, params = _first_input(tiny_sd, 32, linked=2)
    plain, _ = _first_input(tiny_sd, 32)
    assert params["linked_noise_applied"] is True
    assert params["linked_noise_full_size"] == [64, 64] and params["linked_noise"] == 2
    c, h, w = small.shape
    pooled = full.reshape(c, h, 2, w, 2).mean(dim=(-3, -1)) * 2
    assert torch.allclose(small, pooled, atol=1e-5)
    assert not torch.allclose(small, plain, atol=1e-2)  # an ordinary small render differs
    # unit variance again (statistically): the pooled noise is valid starting noise
    assert 0.5 < float(small.std() / full.std()) < 1.5


def test_linked_noise_one_is_a_normal_render(tiny_sd):
    a, params = _first_input(tiny_sd, 32, linked=1)
    b, _ = _first_input(tiny_sd, 32)
    assert torch.equal(a, b) and "linked_noise_applied" not in params


def test_linked_noise_without_randn_tensor_is_reported():
    from gradient.ai.diffusion.pipelines import linked_noise

    class Pipe:  # a module without randn_tensor (e.g. modular pipelines)
        pass

    Pipe.__module__ = "builtins"
    report = {}
    with linked_noise(Pipe(), 4, report):
        pass
    assert report == {"linked_noise_applied": False}
