# tests/test_orbit.py
"""Turning the view by depth (a PBR height map or a depth model) and refocus with a given depth."""

import base64
import io

import numpy as np
from PIL import Image

W, H = 96, 64


def _b64(arr: np.ndarray, mode: str) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _scene():
    """A far striped wall and a near square in the middle (and its depth, white = near)."""
    y, x = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = 60 + 40 * ((x // 6) % 2)
    img[..., 2] = 120
    near = np.zeros((H, W), np.uint8)
    box = (slice(20, 44), slice(36, 60))
    img[box] = (230, 200, 40)
    near[box] = 255
    return _b64(img, "RGB"), _b64(near, "L")


def _arr(b64: str) -> np.ndarray:
    data = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))))


def test_orbit_moves_near_against_far(client):
    img, depth = _scene()
    r = client.post(
        "/api/v1/lab/fix/orbit",
        json={
            "image_base64": img,
            "depth_base64": depth,
            "depth_label": "height map",
            "yaw": 6,
            "focus": 0,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["depth_model"] == "height map" and out["max_shift"] > 2
    view, mask = _arr(out["image_base64"]), _arr(out["mask_base64"])
    yellow = (view[..., 0] > 200) & (view[..., 1] > 170)
    cols = np.where(yellow.any(0))[0]
    assert cols.min() < 36 and cols.max() < 59  # the near square moved left (turned right)
    assert out["holes"] > 0 and mask[32, 59] == 255  # uncovered behind its right edge
    assert mask[5, 5] == 0  # the far wall stays (focus on it)
    moved = _arr(out["view_depth_base64"])
    assert (moved[yellow] > 200).all() and (moved[5:15, 2:30] < 30).all()  # depth moved along
    src = _arr(img)
    assert np.array_equal(view[5:15, 2:30], src[5:15, 2:30])


def test_orbit_needs_depth(client):
    img, _ = _scene()
    r = client.post("/api/v1/lab/fix/orbit", json={"image_base64": img, "yaw": 3})
    assert r.status_code == 400 and "needs depth" in r.text


def test_refocus_with_a_given_depth(client):
    img, depth = _scene()
    r = client.post(
        "/api/v1/lab/fix/refocus",
        json={
            "image_base64": img,
            "depth_base64": depth,
            "depth_label": "height map",
            "focus": 1,
            "aperture": 16,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["depth_model"] == "height map"
    view, src = _arr(out["image_base64"]).astype(float), _arr(img).astype(float)
    assert np.abs(view[25:40, 40:56] - src[25:40, 40:56]).mean() < 2  # the near square sharp
    stripes = lambda a: a[5:15, 5:30, 0].std()  # noqa: E731
    assert stripes(view) < 0.7 * stripes(src)  # the far stripes blurred
