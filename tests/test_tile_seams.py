# tests/test_tile_seams.py
"""Seamless textures: the seam scores, and shifting by half to see and redraw the seams."""

import base64
import io

import numpy as np
from PIL import Image

from gradient.ai.lab.fixer import tile_seams


def _b64(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _texture(seamless_x: bool, w=64, h=48) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    v = 128 + 60 * np.sin(2 * np.pi * x / w) + 30 * np.sin(2 * np.pi * y / h)  # tiles both ways
    if not seamless_x:
        v = v + x * 1.5  # a ramp: the left and right edges don't meet
    return np.repeat(v[..., None], 3, -1).clip(0, 255)


def test_seam_scores():
    tiled = tile_seams(Image.fromarray(_texture(True).astype(np.uint8)))
    assert tiled["x"] < 1.3 and tiled["y"] < 1.3
    broken = tile_seams(Image.fromarray(_texture(False).astype(np.uint8)))
    assert broken["x"] > 2 and broken["y"] < 1.3


def test_roll_marks_the_seams_and_rolls_back(client):
    src = _texture(False)
    r = client.post("/api/v1/lab/fix/roll", json={"image_base64": _b64(src), "band": 8})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["seams"]["x"] > 2
    shifted = np.asarray(Image.open(io.BytesIO(base64.b64decode(out["image_base64"]))))
    assert np.array_equal(shifted, np.roll(src.astype(np.uint8), (24, 32), axis=(0, 1)))
    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(out["mask_base64"].split(",")[1]))))
    assert mask[5, 32] == 255 and mask[24, 5] == 255 and mask[5, 5] == 0  # the cross
    back = client.post(
        "/api/v1/lab/fix/roll", json={"image_base64": out["image_base64"], "mark": False}
    ).json()
    restored = np.asarray(Image.open(io.BytesIO(base64.b64decode(back["image_base64"]))))
    assert np.array_equal(restored, src.astype(np.uint8)) and back["mask_base64"] is None
    only_x = client.post(
        "/api/v1/lab/fix/roll", json={"image_base64": _b64(src), "y": False}
    ).json()
    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(only_x["mask_base64"].split(",")[1]))))
    assert mask[0, 32] == 255 and mask[24, 5] == 0
