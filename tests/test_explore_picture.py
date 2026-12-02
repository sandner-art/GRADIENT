# tests/test_explore_picture.py
"""Lock to any image: Explorer trajectories from a picture, exact pixels outside the region,
and the frequency lock (keep the coarse structure, new detail)."""

import base64
import io

import numpy as np
import torch
from PIL import Image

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


def _picture() -> str:
    """A picture GRADIENT didn't render: a gradient with a bright disc."""
    y, x = np.mgrid[0:64, 0:64]
    rgb = np.stack([x * 4, y * 4, 255 - x * 2], -1).astype(np.float32)
    rgb[(x - 40) ** 2 + (y - 24) ** 2 < 120] = (250, 240, 200)
    buf = io.BytesIO()
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8), "RGB").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _left_half() -> str:
    m = Image.new("L", (64, 64), 0)
    m.paste(255, (0, 0, 32, 64))
    buf = io.BytesIO()
    m.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _post(client, path, body):
    r = client.post(f"/api/v1/lab/explore/{path}", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_trajectory_from_a_picture_is_consistent(tiny_sd):
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.lab import explorer

    req = Text2ImageRequest(model_id=tiny_sd, **BASE, scheduler_id="EulerDiscreteScheduler")
    t = explorer.trajectory_from_image(req, _picture())
    assert t.steps == 6 and t.total == 6 and t.pixel_lock and t.sigmas[-1] == 0
    x0 = t.latents[-1]  # σ = 0: the picture's latent itself
    for k in range(1, 6):  # every step's estimate gives the picture back
        assert torch.allclose(explorer.x0_estimate(t, k), x0, atol=1e-3), k
    assert np.abs(np.asarray(t.image, np.float32) - _img(_picture())).max() == 0


def test_explore_a_picture_branches_keep_its_pixels(client, tiny_sd):
    base = {"base_request": {**BASE, "model_id": tiny_sd}, "source_image_base64": _picture()}
    start = _post(client, "start", {**base, "frames": 4})
    assert start["steps"] == 6
    assert np.abs(_img(start["image_base64"]) - _img(_picture())).max() == 0

    out = _post(
        client,
        "branches",
        {
            **base,
            "mask_base64": _left_half(),
            "step": 1,
            "branches": [{"kind": "seed"}, {"kind": "seed"}],
        },
    )
    src = _img(_picture())
    for b in out["branches"]:
        img = _img(b["image_base64"])
        assert np.abs(img[:, 32:] - src[:, 32:]).max() == 0  # outside the region: exact
        assert np.abs(img[:, :24] - src[:, :24]).mean() > 1  # inside: new
    # continuing from a branch keeps working (the path replays on the picture)
    cont = {**base, "path": [out["branches"][0]["op"]]}
    again = _post(client, "start", {**cont, "frames": 2})
    assert np.abs(_img(again["image_base64"]) - _img(out["branches"][0]["image_base64"])).max() <= 1


def test_lock_low_keeps_the_coarse_structure(tiny_sd):
    """In latent space (the test model's VAE has random weights, so pixels can't show it):
    the branch's coarse latent is the parent's, its finer detail is new."""
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.lab import explorer
    from gradient.ai.lab.models import ExploreOp

    req = Text2ImageRequest(model_id=tiny_sd, **BASE, scheduler_id="EulerDiscreteScheduler")
    t = explorer.trajectory_from_image(req, _picture())
    ref = t.latents[-1]

    def final(lock):
        op = ExploreOp(step=1, kind="seed", seed=99, lock_low=lock)
        return explorer._branch(t, [op])[0].latents[-1]

    free, locked = final(None), final(4)
    lp = explorer.lowpass
    coarse_free = float((lp(free, 4) - lp(ref, 4)).abs().mean())
    coarse_locked = float((lp(locked, 4) - lp(ref, 4)).abs().mean())
    assert coarse_locked < 0.05 * coarse_free, (coarse_locked, coarse_free)
    detail = lambda x: x - lp(x, 4)  # noqa: E731
    assert float((detail(locked) - detail(ref)).abs().mean()) > 0.1 * coarse_free  # new detail


def test_picture_and_init_image_dont_mix(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/explore/start",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "source_image_base64": _picture(),
            "init_image_base64": _picture(),
            "strength": 0.5,
        },
    )
    assert r.status_code >= 400 and "not both" in r.text
