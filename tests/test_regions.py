# tests/test_regions.py
"""Regional prompts: a prompt for a box of the image (SD 1.x/2.x and SDXL)."""

import base64
import io

import numpy as np
import pytest
import torch

from gradient.ai.diffusion.regions import box_mask

BASE = {"prompt": "a red fox", "width": 64, "height": 64, "num_inference_steps": 4, "seed": 9}


def _pixels(r) -> np.ndarray:
    from PIL import Image

    data = base64.b64decode(r.json()["images"][0]["image_base64"])
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), np.float32)


def test_box_mask():
    m = box_mask([0.25, 0.25, 0.75, 0.75], 16, 16, feather=0.0)[0, 0]
    assert m[8, 8] == 1 and m[0, 0] == 0 and float(m.sum()) == 64
    soft = box_mask([0.25, 0.25, 0.75, 0.75], 16, 16, feather=0.25)[0, 0]
    assert soft[8, 8] == 1 and 0 < soft[8, 2] < 1 and soft[0, 0] == 0


def test_the_same_prompt_everywhere_is_a_plain_render(client, tiny_sd):
    plain = client.post("/api/v1/generate/text-to-image", json={**BASE, "model_id": tiny_sd})
    same = client.post(
        "/api/v1/generate/text-to-image",
        json={
            **BASE,
            "model_id": tiny_sd,
            "regions": [{"prompt": "a red fox", "box": [0, 0, 1, 1]}],
        },
    )
    assert same.status_code == 200, same.text
    params = same.json()["images"][0]["parameters"]
    assert params["regions_applied"] is True and params["regions_steps"] == 4
    assert np.abs(_pixels(plain) - _pixels(same)).max() <= 2


def test_a_region_changes_its_box_most(client, tiny_sd):
    plain = _pixels(
        client.post("/api/v1/generate/text-to-image", json={**BASE, "model_id": tiny_sd})
    )
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={
            **BASE,
            "model_id": tiny_sd,
            "regions": [
                {"prompt": "a blue house with windows", "box": [0.5, 0, 1, 1], "feather": 0}
            ],
        },
    )
    assert r.status_code == 200, r.text
    diff = np.abs(_pixels(r) - plain).mean(-1)
    assert diff[:, 40:].mean() > 2 * diff[:, :24].mean()


def test_sdxl_regions_use_their_pooled_prompt(client, tiny_sdxl):
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={
            **BASE,
            "model_id": tiny_sdxl,
            "regions": [{"prompt": "a castle", "box": [0, 0, 0.5, 1]}],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["images"][0]["parameters"]["regions_applied"] is True


def test_other_models_say_so(client, tiny_flux):
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={
            **BASE,
            "model_id": tiny_flux,
            "regions": [{"prompt": "a castle", "box": [0, 0, 0.5, 1]}],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["images"][0]["parameters"]["regions_applied"] is False


def test_a_box_must_have_an_area(client, tiny_sd):
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={**BASE, "model_id": tiny_sd, "regions": [{"prompt": "x", "box": [0.5, 0, 0.5, 1]}]},
    )
    assert r.status_code == 422


@pytest.mark.parametrize("cfg", [1.0])
def test_without_cfg_the_whole_batch_is_conditional(client, tiny_sd, cfg):
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={
            **BASE,
            "model_id": tiny_sd,
            "guidance_scale": cfg,
            "regions": [{"prompt": "a castle", "box": [0, 0, 0.5, 1]}],
        },
    )
    assert r.status_code == 200, r.text
    assert torch is not None and r.json()["images"][0]["parameters"]["regions_steps"] == 4
