# tests/test_refocus.py
"""Refocus: the layered lens blur, its masks, depth models, and spatial guidance."""

import base64
import io

import numpy as np
import torch
from PIL import Image

from gradient.ai.lab.explorer import laplacian_energy
from gradient.ai.lab.refocus import defocus

BASE = {
    "prompt": "a red lighthouse on a rocky coast",
    "negative_prompt": "blurry",
    "width": 64,
    "height": 64,
    "num_inference_steps": 6,
    "guidance_scale": 5.0,
    "seed": 21,
}


def _png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _img(b64: str) -> np.ndarray:
    data = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"), np.float32)


def _checks(size: int = 96) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    return np.where((x // 4 + y // 4) % 2, 230.0, 30.0)[..., None].repeat(3, -1)


def _left(size: int = 96) -> str:
    m = np.zeros((size, size, 3))
    m[:, : size // 2] = 255
    return "data:image/png;base64," + _png(m)


def test_defocus_blurs_by_distance_from_the_focal_plane():
    img = _checks()
    near = np.zeros((96, 96), np.float32)
    near[:, 48:] = 1  # right half near, left half far
    out, radius, revealed = defocus(img, near, focus=0.0, aperture=12, depth_of_field=0.05)
    assert np.abs(out[:, :24] - img[:, :24]).max() < 1  # in focus, away from the blurred edge
    assert radius[:, 60:].min() > 10 and radius[:, :40].max() == 0
    detail = lambda a: np.abs(np.diff(a[..., 0], axis=1)).mean()  # noqa: E731
    assert detail(out[:, 60:]) < 0.3 * detail(img[:, 60:])  # out of focus: soft
    assert revealed[:, 48:56].mean() > revealed[:, 80:].mean()  # behind the blurred edge


def test_refocus_by_region(client):
    body = {"image_base64": _png(_checks()), "mask_base64": _left(), "use_depth": False}
    r = client.post("/api/v1/lab/fix/refocus", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    img = _img(out["image_base64"])
    src = _img(_png(_checks()))
    left = laplacian_energy(Image.fromarray(img[:, :30].astype(np.uint8)))
    right = laplacian_energy(Image.fromarray(img[:, 66:].astype(np.uint8)))
    assert right < 0.2 * left  # the unmarked half is out of focus
    assert np.abs(img[:, :24] - src[:, :24]).mean() < 2
    assert out["parameters"]["explore_picture"] and out["focus"] == 1.0
    assert out["sharpness"] < 1


def test_refocus_with_a_depth_model(client, tiny_depth):
    from gradient.ai.lab.refocus import load_depth_model

    assert load_depth_model()[0] == tiny_depth  # found in the vision folder
    r = client.post(
        "/api/v1/lab/fix/refocus",
        json={"image_base64": _png(_checks()), "mask_base64": _left(), "aperture": 16},
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["depth_model"] == tiny_depth and out["note"] is None
    assert _img(out["depth_base64"]).shape == (96, 96, 3)


def test_spatial_guidance_equals_the_scale_it_asks_for(tiny_sd):
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.diffusion.pipelines import generate_images
    from gradient.ai.lab.refocus import SpatialGuidance

    def render(cfg: float, probe=None) -> np.ndarray:
        req = Text2ImageRequest(model_id=tiny_sd, **{**BASE, "guidance_scale": cfg})
        res = generate_images(req, probes=[probe] if probe else [])
        return np.asarray(res.images[0].convert("RGB"), np.float32)

    ones = torch.ones(1, 1, 8, 8)
    probe = SpatialGuidance(ones, inside=9.0, outside=None)
    spatial = render(5.0, probe)
    assert probe.applied == 6
    assert np.abs(spatial - render(9.0)).max() <= 2  # cfg 5 with 9 inside everywhere = cfg 9
    assert np.abs(spatial - render(5.0)).mean() > 1
    none = render(5.0, SpatialGuidance(torch.zeros(1, 1, 8, 8), inside=9.0, outside=None))
    assert np.abs(none - render(5.0)).max() <= 2  # outside keeps the render's own


def test_branches_with_spatial_guidance(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/explore/branches",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "mask_base64": _left(64),
            "step": 2,
            "guidance_inside": 9,
            "guidance_outside": 2,
            "branches": [{"kind": "seed"}],
        },
    )
    assert r.status_code == 200, r.text
    op = r.json()["branches"][0]["op"]
    assert op["guidance_inside"] == 9 and op["guidance_outside"] == 2
