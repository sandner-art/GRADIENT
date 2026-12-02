# tests/test_fixer.py
"""Zoom in: the region's box, zooming and pasting back, and the tiled upscaler."""

import base64
import io

import numpy as np
from PIL import Image

from gradient.ai.lab.fixer import region_box, tile_starts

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


def _picture(size: int = 128) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    rgb = np.stack([x * 255 / size, y * 255 / size, 255 - x * 128 / size], -1)
    rgb[(x // 8 + y // 8) % 2 == 0] *= 0.7  # some detail
    return rgb.astype(np.float32)


def _square(size: int, x0: int, y0: int, side: int) -> str:
    m = np.zeros((size, size, 3), np.float32)
    m[y0 : y0 + side, x0 : x0 + side] = 255
    return "data:image/png;base64," + _png(m)


def test_region_box_grows_and_stays_inside():
    m = np.zeros((64, 64), np.float32)
    m[10:20, 10:20] = 1
    assert region_box(m, 0.5, min_size=1) == (5, 5, 25, 25)
    m[:] = 0
    m[0:8, 56:64] = 1  # a corner: the box moves inside, keeping its size
    x0, y0, x1, y1 = region_box(m, 1.0, min_size=1)
    assert (x1 - x0, y1 - y0) == (24, 24) and x1 == 64 and y0 == 0


def test_tiles_cover_with_overlap():
    for length, tile, overlap in [(128, 64, 16), (1000, 512, 64), (600, 512, 64), (512, 512, 64)]:
        starts = tile_starts(length, tile, overlap)
        assert starts[0] == 0 and starts[-1] + tile == length
        assert all(b - a <= tile - overlap for a, b in zip(starts, starts[1:], strict=False))
    assert tile_starts(128, 64, 16) == [0, 32, 64]


def test_zoom_then_paste_back(client):
    pic = _img(_png(_picture()))  # as the PNG holds it
    body = {"image_base64": _png(pic), "mask_base64": _square(128, 40, 40, 16), "size": 128}
    r = client.post("/api/v1/lab/fix/zoom", json=body)
    assert r.status_code == 200, r.text
    z = r.json()
    assert z["box"] == [32, 32, 64, 64] and z["factor"] == 4 and z["width"] == 128
    region = _img(z["mask_base64"])[..., 0]
    assert region[64, 64] > 200 and region[5, 5] == 0  # the region, in the crop

    def pasted(patch: np.ndarray, match: float) -> np.ndarray:
        r = client.post(
            "/api/v1/lab/fix/paste",
            json={
                "image_base64": _png(pic),
                "patch_base64": _png(patch),
                "box": z["box"],
                "mask_base64": body["mask_base64"],
                "match_colour": match,
                "base_request": {**BASE, "width": 128, "height": 128},
                "label": "test",
            },
        )
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["parameters"]["explore_picture"] and out["parameters"]["fix"]["box"] == z["box"]
        return _img(out["image_base64"])

    crop = _img(z["image_base64"])
    same = pasted(crop, 1.0)
    outside = np.ones((128, 128), bool)
    outside[40:56, 40:56] = False
    assert np.abs(same - pic)[outside].max() == 0  # outside the region: exact
    assert np.abs(same - pic)[44:52, 44:52].mean() < 6  # its own crop comes back

    brighter = pasted(crop + 60, 0.0)
    matched = pasted(crop + 60, 1.0)
    inner = (slice(44, 52), slice(44, 52))
    assert np.abs(brighter - pic)[inner].mean() > 40  # the shift arrives without matching
    assert np.abs(matched - pic)[inner].mean() < 10  # matching removes the broad shift


def test_branches_report_sharpness(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/explore/branches",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "source_image_base64": _png(_picture(64)),
            "step": 2,
            "branches": [{"kind": "seed"}],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["branches"][0]["sharpness"] > 0


def test_tiled_upscale(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/fix/upscale",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "image_base64": _png(_picture(64)),
            "factor": 2,
            "overlap": 16,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert (out["width"], out["height"], out["tiles"]) == (128, 128, 9)
    assert out["step"] == 3 and out["parameters"]["upscale"]["tile"] == [64, 64]
    assert out["parameters"]["explore_picture"]
    assert _img(out["image_base64"]).shape == (128, 128, 3)
