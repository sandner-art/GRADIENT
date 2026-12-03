"""Probes, progress and guidance schedules count the pipeline's real calls, not the steps asked for.

PNDM (SD 1.5's default sampler) runs steps + 1 timesteps, Heun and KDPM2 2 x steps - 1, and
image-to-image runs the tail its strength asks for. Each timestep is one callback.
"""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from gradient.ai.diffusion.models import ImageToImageRequest, Text2ImageRequest
from gradient.ai.diffusion.pipelines import generate_images
from gradient.ai.lab.probes import Probe

BASE = {"width": 64, "height": 64, "num_inference_steps": 4, "seed": 5}


class Count(Probe):
    def __init__(self):
        self.total = None
        self.steps: list[int] = []

    def attach(self, pipe, entry, total_steps, kwargs):
        self.total = total_steps

    def on_step_end(self, pipe, step, timestep, cb_kwargs):
        self.steps.append(step)
        return cb_kwargs


def _image() -> str:
    buf = BytesIO()
    Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _run(model_id, task="text2image", strength=None, **request):
    probe = Count()
    if task == "image2image":
        image = _image()
        req = ImageToImageRequest(
            model_id=model_id, prompt="a cat", image_base64=image, **{**BASE, **request}
        )
        result = generate_images(req, task, init_image_b64=image, strength=strength, probes=[probe])
    else:
        req = Text2ImageRequest(model_id=model_id, prompt="a cat", **{**BASE, **request})
        result = generate_images(req, probes=[probe])
    return probe, result.params


@pytest.mark.parametrize(
    "sampler, calls",
    [
        ("Default", 4),  # the tiny model's Euler
        # SD 1.5's own sampler: steps + 1 with SD 1.5's skip_prk_steps, more with the
        # Runge-Kutta warm-up this config keeps (3 x 4 + 1)
        ("PNDMScheduler", 13),
        ("HeunDiscreteScheduler", 7),  # 2 x steps - 1
        ("KDPM2DiscreteScheduler", 7),
        ("DPMSolverMultistepScheduler", 4),
    ],
)
def test_text_to_image_counts_every_call(tiny_sd, sampler, calls):
    probe, params = _run(tiny_sd, scheduler_id=sampler, guidance_scale="linear(7, 2)")
    assert len(probe.steps) == calls and probe.total == calls
    # the schedule spans the calls: the last call runs at the schedule's end
    values = params["guidance_values"]
    assert len(values) == calls and values[0] == 7 and values[-1] == 2


@pytest.mark.parametrize(
    "sampler, strength, calls",
    [
        ("Default", 0.5, 2),
        ("PNDMScheduler", 0.5, 11),  # 13 timesteps, the first 2 skipped
        ("HeunDiscreteScheduler", 0.5, 3),  # 7 timesteps, 2 x 2 skipped
        ("Default", 0.8, 3),
    ],
)
def test_image_to_image_counts_the_tail_it_runs(tiny_sd, sampler, strength, calls):
    probe, _ = _run(tiny_sd, "image2image", strength, scheduler_id=sampler)
    assert len(probe.steps) == calls and probe.total == calls


def test_custom_sigmas_count_as_the_scheduler_sets_them(tiny_sd):
    sigmas = [14.6, 6.0, 2.5, 0.9, 0.0]
    probe, _ = _run(tiny_sd, scheduler_id="EulerDiscreteScheduler", custom_sigmas=sigmas)
    assert probe.steps and probe.total == len(probe.steps)


@pytest.mark.parametrize("family", ["tiny_flux", "tiny_sdxl", "tiny_flux3"])
def test_other_families_count_their_calls(request, family):
    model_id = request.getfixturevalue(family)
    probe, _ = _run(model_id)
    assert probe.total == len(probe.steps) == BASE["num_inference_steps"]


def test_flow_image_to_image_counts_the_tail_it_runs(tiny_flux):
    probe, _ = _run(tiny_flux, "image2image", 0.5)
    assert probe.total == len(probe.steps) == 2
