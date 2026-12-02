# tests/test_samplers.py
"""Few-step samplers (LCM, TCD) and sampler options (trailing timesteps, Karras sigmas)."""

import pytest

from gradient.ai.diffusion.pipelines import parse_sampler

BASE = {
    "prompt": "a red lighthouse",
    "width": 64,
    "height": 64,
    "num_inference_steps": 4,
    "guidance_scale": 1.0,
    "seed": 3,
}


def test_parse_sampler():
    assert parse_sampler("LCMScheduler") == ("LCMScheduler", {})
    assert parse_sampler("EulerDiscreteScheduler(timestep_spacing=trailing)") == (
        "EulerDiscreteScheduler",
        {"timestep_spacing": "trailing"},
    )
    assert parse_sampler(" DPMSolverMultistepScheduler( use_karras_sigmas = True ) ") == (
        "DPMSolverMultistepScheduler",
        {"use_karras_sigmas": True},
    )
    with pytest.raises(ValueError, match="isn't supported"):
        parse_sampler("EulerDiscreteScheduler(prediction_type=epsilon)")
    with pytest.raises(ValueError, match="Not a sampler"):
        parse_sampler("Euler; rm -rf")


def test_few_step_samplers_render(client, tiny_sd):
    from gradient.ai.diffusion import loading

    listed = client.get("/api/v1/system/schedulers").json()
    assert "EulerDiscreteScheduler(timestep_spacing=trailing)" in listed

    def render(sampler):
        r = client.post(
            "/api/v1/generate/text-to-image",
            json={**BASE, "model_id": tiny_sd, "scheduler_id": sampler},
        )
        assert r.status_code == 200, r.text
        entry = next(e for e in loading.loaded_pipelines.values() if e.model_id == tiny_sd)
        return entry.pipeline.scheduler

    for sampler in ("LCMScheduler", "TCDScheduler"):
        assert type(render(sampler)).__name__ == sampler
    trailing = render("EulerDiscreteScheduler(timestep_spacing=trailing)")
    assert trailing.config.timestep_spacing == "trailing"
    plain = render("EulerDiscreteScheduler")  # the option doesn't stick to the next render
    assert plain.config.timestep_spacing != "trailing"
    karras = render("DPMSolverMultistepScheduler(use_karras_sigmas=true)")
    assert karras.config.use_karras_sigmas
    compatible = client.get(f"/api/v1/system/schedulers?model_id={tiny_sd}").json()
    assert {"LCMScheduler", "TCDScheduler"} <= set(compatible)
