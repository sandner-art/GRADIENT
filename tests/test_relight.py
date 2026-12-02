# tests/test_relight.py
"""Server-side relighting (the Maps view's lighting): the default is the lit preview's shade(),
lamps wrap across seamless edges, presets and the endpoint on a real map set."""

import base64
import io

import numpy as np
from PIL import Image

from gradient.ai.pbr import relight as R


def _flat(h=32, w=48):
    color = np.full((h, w, 3), 0.6, np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = 1.0
    return color, normal * 0.5 + 0.5


def test_default_is_the_lit_preview():
    rng = np.random.default_rng(0)
    h, w = 20, 30
    color = rng.random((h, w, 3), np.float32)
    n = rng.normal(size=(h, w, 3)).astype(np.float32)
    n[..., 2] = np.abs(n[..., 2]) + 0.5
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ao = rng.random((h, w), np.float32)
    out = R.relight(color, n * 0.5 + 0.5, R.options_for("albedo"), ao=ao)
    # shade(): (ambient + (1 - ambient) · max(0, N·L)) · AO · gain
    L = R.light_from_pointer(0.3 * w, 0.3 * h, w, h, 0.5)
    lambert = np.maximum(0, (n * L).sum(-1))
    expected = np.clip(color * ((0.25 + 0.75 * lambert) * ao * 1.2)[..., None], 0, 1)
    assert np.abs(out - expected).max() < 2e-3


def test_lamps_wrap_across_seamless_edges():
    color, normal = _flat()
    lamp = [R.Light(kind="lamp", x=0.02, y=0.5, height=0.3, intensity=1.5)]
    plain = R.relight(color, normal, R.options_for("albedo", lights=lamp))
    tiled = R.relight(color, normal, R.options_for("albedo", lights=lamp, tile_x=True))
    edge = lambda a: np.abs(a[:, 0] - a[:, -1]).mean()  # noqa: E731
    assert edge(tiled) < edge(plain) / 4


def test_presets():
    color, normal = _flat()
    gels = R.relight(color, normal, R.options_for("picture", "Red and blue gels"))
    left, right = gels[:, :4].mean((0, 1)), gels[:, -4:].mean((0, 1))
    assert left[0] > left[2] and right[2] > right[0]  # red on the left, blue on the right
    assert set(R.PRESETS) >= {"One sun (default)", "Three-point", "Top light"}


def test_relight_endpoint(client):
    y, x = np.mgrid[0:96, 0:96]
    img = np.stack([128 + 60 * np.sin(x / 5), 128 + 60 * np.cos(y / 7), np.full_like(x, 120.0)], -1)
    buf = io.BytesIO()
    Image.fromarray(img.astype(np.uint8)).save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    made = client.post("/api/v1/pbr/maps", json={"image_base64": b64, "method": "classical"})
    assert made.status_code == 200, made.text
    set_id = made.json()["set_id"]
    assert "Three-point" in client.get("/api/v1/pbr/relight/presets").json()
    r = client.post("/api/v1/pbr/relight", json={"set_id": set_id, "preset": "Three-point"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert (out["width"], out["height"]) == (96, 96) and len(out["options"]["lights"]) == 3
    r = client.post("/api/v1/pbr/relight", json={"set_id": set_id, "base": "picture"})
    assert r.status_code == 400 and "picture_base64" in r.text
    r = client.post(
        "/api/v1/pbr/relight",
        json={
            "set_id": set_id,
            "base": "picture",
            "picture_base64": b64,
            "options": {"exposure": 0.5},
        },
    )
    assert r.status_code == 200 and r.json()["options"]["ao_strength"] == 0
    assert client.post("/api/v1/pbr/relight", json={"set_id": "0" * 32}).status_code == 404
