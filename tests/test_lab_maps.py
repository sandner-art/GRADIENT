# tests/test_lab_maps.py
"""Analysis maps: settle time, sensitivity sweeps, seed variance / uncertainty, guidance."""

import base64
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from gradient.gallery.metadata import png_texts

BASE = {
    "prompt": "a red lighthouse on a rocky coast",
    "negative_prompt": "blurry",
    "width": 64,
    "height": 64,
    "num_inference_steps": 6,
    "guidance_scale": 5.0,
    "seed": 21,
}


def _img(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), np.float32)


def _meta(b64: str) -> dict:
    return json.loads(png_texts(base64.b64decode(b64))["grad_parameters"])


def _post(client, path, body):
    r = client.post(f"/api/v1/lab/{path}", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_settle_time_map(client, tiny_sd):
    from gradient.ai.lab.explorer import Trajectory, settle_times

    start = _post(client, "explore/start", {"base_request": {**BASE, "model_id": tiny_sd}})
    assert start["settle_map_base64"] and start["settle_overlay_base64"]
    settled = start["settled"]
    assert len(settled) == start["steps"] + 1 and settled[-1] == 1.0
    assert all(a <= b for a, b in zip(settled, settled[1:], strict=False))
    assert 1 <= start["settle_median"] <= start["steps"]
    assert _img(start["settle_map_base64"]).shape == (64, 64, 3)
    assert _meta(start["settle_map_base64"])["lab_map"] == "settle_map"

    # the rule itself: a place settles after the last estimate that is still off
    class Pipe:
        pass

    final = np.zeros((2, 2, 3), np.float32)
    steps = [np.full((2, 2, 3), v, np.float32) for v in (1.0, 1.0, 0.5, 0.0)]
    steps[1][0, 0] = 0.0  # this place is right from step 2 on... until step 3 says otherwise
    steps[2][0, 0] = 0.9
    steps[1][1, 1] = steps[2][1, 1] = 0.0  # this one settles at step 2

    import gradient.ai.lab.explorer as ex

    t = Trajectory([None] * 5, [1.0] * 5, "flow", 5, None, None, "")
    estimates = {k: steps[k - 1] for k in range(1, 5)}
    original_rgb, original_x0 = ex._rgb, ex.x0_estimate
    try:
        ex._rgb = lambda pipe, projection, x, req: final if x is None else x
        ex.x0_estimate = lambda t, k: estimates[k]
        times, share = settle_times(t, Pipe(), None, None)
    finally:
        ex._rgb, ex.x0_estimate = original_rgb, original_x0
    assert times[0, 0] == 4 and times[1, 1] == 2 and times[0, 1] == 4
    assert share[2] == pytest.approx(0.25) and share[4] == 1.0


def test_sensitivity_sweep_cfg(client, tiny_sd):
    out = _post(
        client,
        "sensitivity",
        {"base_request": {**BASE, "model_id": tiny_sd}, "values": [1, 3, 5, 9]},
    )
    assert out["parameter"] == "guidance_scale" and out["reference_value"] == 5
    assert [r["value"] for r in out["renders"]] == [1, 3, 5, 9]
    assert out["renders"][2]["drift"] == 0
    assert [(p["low"], p["high"]) for p in out["pairs"]] == [(1, 3), (3, 5), (5, 9)]
    assert all(p["rate"] > 0 for p in out["pairs"]) and "Calmest between CFG" in out["summary"]
    meta = _meta(out["pairs"][1]["map_base64"])
    assert meta["lab_map"] == "pairs.map" and meta["lab_item"]["low"] == 3
    render = _meta(out["renders"][3]["image_base64"])
    assert render["guidance_scale"] == 9 and render["sweep"]["value"] == 9
    # each render is in the gallery, with its own settings
    items = client.get("/api/v1/history/outputs", params={"run_type": "lab_sensitivity"}).json()
    cfgs = {
        client.get(f"/api/v1/history/outputs/{i['id']}").json()["parameters"]["guidance_scale"]
        for i in items["items"][:4]
    }
    assert cfgs == {1, 3, 5, 9}


def test_sensitivity_sweep_steps_and_word(client, tiny_sd):
    out = _post(
        client,
        "sensitivity",
        {
            "base_request": {**BASE, "model_id": tiny_sd},
            "parameter": "num_inference_steps",
            "values": [2, 3.4, 6],
        },
    )
    assert [r["value"] for r in out["renders"]] == [2, 3, 6] and out["reference_value"] == 6
    out = _post(
        client,
        "sensitivity",
        {
            "base_request": {**BASE, "model_id": tiny_sd, "prompt_syntax": "plain"},
            "parameter": "word_weight",
            "word": "Lighthouse",
            "values": [0.5, 1.5],
        },
    )
    params = out["renders"][1]["parameters"]
    assert "(lighthouse:1.5)" in params["prompt"] and params["prompt_syntax"] == "a1111"
    assert any(n.startswith("The prompt is read with A1111 syntax") for n in out["notes"])
    r = client.post(
        "/api/v1/lab/sensitivity",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "parameter": "word_weight",
            "word": "castle",
        },
    )
    assert r.status_code >= 400 and "isn't in the prompt" in r.text
    r = client.post(
        "/api/v1/lab/sensitivity",
        json={"base_request": {**BASE, "model_id": tiny_sd}, "parameter": "lora_weight"},
    )
    assert r.status_code >= 400 and "Pick a LoRA" in r.text


def test_sensitivity_sweep_lora(client, tiny_sd, tiny_sd_source, workspace):
    from helpers import build_tiny_lora

    lora = build_tiny_lora(
        tiny_sd_source, workspace / "models" / "lora" / "maps-lora.safetensors", seed=5
    ).name
    out = _post(
        client,
        "sensitivity",
        {
            "base_request": {**BASE, "model_id": tiny_sd, "loras": [{"name": lora, "weight": 1}]},
            "parameter": "lora_weight",
            "values": [0, 1, 2],
        },
    )
    assert out["reference_value"] == 1 and out["label"] == "LoRA weight"
    assert [r["parameters"]["loras"][0]["weight"] for r in out["renders"]] == [0, 1, 2]
    assert out["renders"][0]["drift"] > 0  # the LoRA changes the image


def test_variance_map_seed_and_uncertainty(client, tiny_sd):
    out = _post(
        client,
        "variance-map",
        {"base_request": {**BASE, "model_id": tiny_sd}, "at": [0, 0.5], "branches": 2},
    )
    assert out["steps"] == 6 and [p["step"] for p in out["points"]] == [0, 3]
    seed_spread, later = out["points"][0]["spread"], out["points"][1]["spread"]
    assert seed_spread > 0 and later >= 0
    assert len(out["points"][0]["images_base64"]) == 2
    assert _img(out["points"][0]["mean_image_base64"]).shape == (64, 64, 3)
    assert "New seeds change the image" in out["summary"]
    assert _meta(out["points"][1]["map_base64"])["lab_item"]["step"] == 3


def test_guidance_map(client, tiny_sd):
    out = _post(client, "guidance-map", {"base_request": {**BASE, "model_id": tiny_sd}})
    assert out["method"] == "batched" and len(out["push"]) == 6
    assert sum(out["push"]) == pytest.approx(1) and all(d > 0 for d in out["disagreement"])
    assert [p["name"] for p in out["phases"]] == ["early", "middle", "late"]
    assert _img(out["map_base64"]).shape == (64, 64, 3)
    assert "lab_note" in _meta(out["map_base64"])
    r = client.post(
        "/api/v1/lab/guidance-map",
        json={"base_request": {**BASE, "model_id": tiny_sd, "guidance_scale": 1.0}},
    )
    assert r.status_code >= 400 and "CFG above 1" in r.text


def test_guidance_map_pairs_a_guiders_two_calls(client, tiny_flux3_base, tiny_flux3):
    # FLUX.3 base's guider makes the conditional and the unconditional prediction as two calls
    # on the same latents and timestep; they are paired by their inputs
    out = _post(client, "guidance-map", {"base_request": {**BASE, "model_id": tiny_flux3_base}})
    assert out["method"] == "two calls" and len(out["push"]) == 6
    assert all(d > 0 for d in out["disagreement"])
    assert _img(out["map_base64"]).shape == (64, 64, 3)
    # the distilled model makes one prediction per step: nothing to map
    r = client.post(
        "/api/v1/lab/guidance-map",
        json={"base_request": {**BASE, "model_id": tiny_flux3}},
    )
    assert r.status_code >= 400 and "no unconditional prediction" in r.text


def test_guidance_pairs_never_take_a_batch_of_images_for_a_pair(tiny_sd):
    from gradient.ai.lab.probes import GuidancePairs

    class Pipe:
        do_classifier_free_guidance = False

    pairs = GuidancePairs(Pipe(), {})
    same = torch.ones(2, 4, 8, 8)
    assert not pairs.two_calls and not pairs.batched(same, 10)  # two images, no CFG
    Pipe.do_classifier_free_guidance = True
    assert pairs.batched(same, 10) and not pairs.batched(torch.randn(2, 4, 8, 8), 10)
    assert not pairs.batched(same, torch.tensor([10, 20]))  # different timesteps

    class Guided:
        class _modular:
            class guider:
                guidance_scale = 4.0

    two = GuidancePairs(Guided(), {})
    x, out = torch.randn(1, 16, 8), torch.randn(1, 16, 8)
    assert two.two_calls and two.scale() == 4.0
    assert two.conditional_before(x, 5, out) is None  # the first of a pair
    assert two.conditional_before(x.clone(), 5, torch.zeros(1)) is out  # its second
    assert two.conditional_before(x, 4, out) is None  # a new step: a possible first again
    assert two.conditional_before(torch.randn(1, 16, 8), 4, out) is None
