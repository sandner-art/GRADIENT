# tests/test_marigold.py
"""Marigold as a map method: normals, albedo, roughness and metallic from tiny random pipelines."""

import base64
import io

import numpy as np
from PIL import Image


def _png(size=96) -> str:
    y, x = np.mgrid[0:size, 0:size]
    rgb = np.stack([128 + 80 * np.sin(x / 6), 128 + 80 * np.cos(y / 5), np.full_like(x, 110.0)], -1)
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_predict(tiny_marigold):
    from gradient.ai.pbr import marigold

    have = marigold.installed()
    assert have["normals"] == [tiny_marigold["normals"]]
    assert have["intrinsics"] == [tiny_marigold["intrinsics"]]
    img = np.random.default_rng(0).random((80, 96, 3)).astype(np.float32)
    out = marigold.predict(img)
    assert out["normal"].shape == (80, 96, 3)
    assert np.allclose(np.linalg.norm(out["normal"], axis=-1), 1, atol=1e-3)
    assert out["albedo"].shape == (80, 96, 3) and out["rough"].shape == (80, 96)
    assert out["metal"].shape == (80, 96) and len(out["models"]) == 2
    assert set(marigold.unload()) == set(tiny_marigold.values())


def test_maps_with_marigold(client, tiny_marigold):
    models = client.get("/api/v1/pbr/models").json()
    assert models["marigold"]["normals"] == [tiny_marigold["normals"]]
    r = client.post("/api/v1/pbr/maps", json={"image_base64": _png(), "method": "marigold"})
    assert r.status_code == 200, r.text
    out = r.json()
    kinds = {m["kind"] for m in out["maps"]}
    assert {"albedo", "normal", "height", "ao", "roughness", "metallic", "orm"} <= kinds
    assert out["method"] == "marigold" and "marigold-normals-tiny" in out["model"]
    from gradient.ai.pbr import marigold

    marigold.unload()  # later tests count the loaded vision models
