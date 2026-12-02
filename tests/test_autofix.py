# tests/test_autofix.py
"""Region suggestions (a tiny random OWLv2), the fix score, and Auto fix with tiny-sd."""

import base64
import io

import numpy as np
from PIL import Image

from gradient.ai.lab.detect import iou, keep_best
from gradient.ai.lab.fixer import fix_score
from gradient.ai.lab.models import DetectedRegion

BASE = {
    "prompt": "portrait of an old man",
    "negative_prompt": "blurry",
    "width": 64,
    "height": 64,
    "num_inference_steps": 6,
    "guidance_scale": 5.0,
    "seed": 21,
}


def _png(size=(128, 96)) -> str:
    y, x = np.mgrid[0 : size[1], 0 : size[0]]
    rgb = np.stack([x * 2.0, y * 2.0, 255 - x], -1)
    rgb[(x // 6 + y // 6) % 2 == 0] *= 0.6
    buf = io.BytesIO()
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _box(size, box) -> str:
    m = np.zeros((size[1], size[0]), np.uint8)
    m[box[1] : box[3], box[0] : box[2]] = 255
    buf = io.BytesIO()
    Image.fromarray(m, "L").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_fix_score_prefers_detail_kept_look_and_no_seam():
    assert fix_score(2.0, 2, 1.0) > fix_score(1.0, 2, 1.0)  # more detail
    assert fix_score(2.0, 2, 1.0) > fix_score(2.0, 30, 1.0)  # the look kept
    assert fix_score(2.0, 2, 1.0) > fix_score(2.0, 2, 2.5)  # no visible seam
    assert fix_score(50, 0, None) == fix_score(3, 0, None)  # capped


def test_keep_best_drops_overlaps():
    r = lambda s, b: DetectedRegion(label="faces", score=s, box=b)  # noqa: E731
    kept = keep_best([r(0.5, [0, 0, 10, 10]), r(0.9, [1, 1, 11, 11]), r(0.4, [50, 50, 60, 60])])
    assert [k.score for k in kept] == [0.9, 0.4]
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == 50 / 150


def test_the_detector_runs(tiny_detector):
    """The real transformers path (a tiny random OWLv2): boxes, scores and the phrases."""
    from gradient.ai.lab import detect as d

    name, kind, processor, model = d.load_detector(tiny_detector)
    img = Image.open(io.BytesIO(base64.b64decode(_png())))
    raw = d._raw_boxes(kind, processor, model, img, ["a human face", "a face"], 0.0)
    assert name == tiny_detector and kind == "owlv2" and raw
    assert all(
        len(box) == 4 and 0 <= score <= 1 and phrase in ("a human face", "a face")
        for box, score, phrase in raw
    )


def _fake_boxes(monkeypatch):
    """Random weights give degenerate boxes: detections the tests can reason about."""
    from gradient.ai.lab import detect as d

    boxes = [
        ([40, 20, 80, 60], 0.9, "a human face"),
        ([42, 22, 82, 62], 0.6, "a face"),  # the same face again: dropped
        ([100, 70, 140, 120], 0.5, "a hand"),  # past the edge: clipped to the image
        ([5, 5, 8, 8], 0.8, "a face"),  # too small
    ]
    monkeypatch.setattr(d, "_raw_boxes", lambda *a, **k: boxes)


def test_detect(client, tiny_detector, monkeypatch):
    _fake_boxes(monkeypatch)
    assert tiny_detector in client.get("/api/v1/lab/detectors").json()
    r = client.post(
        "/api/v1/lab/fix/detect",
        json={"image_base64": _png(), "targets": ["faces", "hands"], "threshold": 0},
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["detector"] == tiny_detector and (out["width"], out["height"]) == (128, 96)
    assert [(g["label"], g["box"]) for g in out["regions"]] == [
        ("faces", [40, 20, 80, 60]),
        ("hands", [100, 70, 128, 96]),
    ]
    mask = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(out["regions"][0]["mask_base64"].split(",")[1])))
    )
    assert mask[40, 60] == 255 and mask[0, 0] == 0 and mask[16, 60] == 255  # grown by 15 %


def test_auto_fix_a_marked_region(client, tiny_sd):
    size = (128, 96)
    r = client.post(
        "/api/v1/lab/fix/auto",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "image_base64": _png(size),
            "regions": [{"mask_base64": _box(size, (40, 30, 72, 62)), "label": "eyes"}],
            "candidates": 2,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    region = out["regions"][0]
    assert len(region["candidates"]) == 2 and region["chosen"] in (0, 1)
    best = region["candidates"][region["chosen"]]
    assert best["score"] == max(c["score"] for c in region["candidates"])
    assert best["image_base64"]
    src = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(_png(size)))).convert("RGB"), np.float32
    )
    img = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(out["image_base64"]))).convert("RGB"), np.float32
    )
    outside = np.ones(size[::-1], bool)
    outside[30:62, 40:72] = False
    assert np.abs(img - src)[outside].max() == 0  # only the region changed
    assert out["parameters"]["fix_auto"]["regions"][0]["label"] == "eyes"


def test_auto_fix_finds_regions(client, tiny_sd, tiny_detector, monkeypatch):
    _fake_boxes(monkeypatch)
    r = client.post(
        "/api/v1/lab/fix/auto",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "image_base64": _png(),
            "find": ["faces"],
            "detector": tiny_detector,
            "threshold": 0,
            "candidates": 1,
            "max_regions": 1,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["detector"] == tiny_detector and len(out["regions"]) == 1
    assert out["regions"][0]["label"] == "faces"


def test_unload_frees_the_detector(client, tiny_detector):
    from gradient.ai.lab import detect as d

    d.load_detector(tiny_detector)
    assert tiny_detector in d._models
    r = client.post("/api/v1/system/unload", json={"targets": ["vision"]}).json()
    assert tiny_detector in r["freed"]["vision"] and not d._models
