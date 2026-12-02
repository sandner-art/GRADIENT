# tests/test_redraw.py
"""Redraw a region with another model: a derived inpaint pipeline (SD, FLUX.1), an edit
model (Kontext) inpainting the region or editing the whole image; as Explorer branches."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

SIZE = (96, 64)
BOX = (24, 16, 56, 48)


def _png() -> str:
    y, x = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    rgb = np.stack([x * 2.5, y * 3.0, 200 - x], -1)
    buf = io.BytesIO()
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _mask() -> str:
    m = np.zeros(SIZE[::-1], np.uint8)
    m[BOX[1] : BOX[3], BOX[0] : BOX[2]] = 255
    buf = io.BytesIO()
    Image.fromarray(m, "L").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _pixels(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), np.float32)


def _redraw(client, model, **extra):
    body = {
        "image_base64": _png(),
        "mask_base64": _mask(),
        "model_id": model,
        "prompt": "a red apple",
        "candidates": 2,
        "seed": 5,
        "steps": 3,
        "size": 64,
        **extra,
    }
    return client.post("/api/v1/lab/fix/redraw", json=body)


def _outside_kept(out):
    src = _pixels(_png())
    outside = np.ones(SIZE[::-1], bool)
    outside[BOX[1] : BOX[3], BOX[0] : BOX[2]] = False
    for b in out["branches"]:
        img = _pixels(b["image_base64"])
        assert img.shape == src.shape
        assert np.abs(img - src)[outside].max() == 0  # only the region changed
        assert np.abs(img - src)[~outside].mean() > 0


def test_redraw_models(client, tiny_sd, tiny_flux, tiny_kontext):
    models = {m["model_id"]: m for m in client.get("/api/v1/lab/redraw-models").json()}
    assert models[tiny_sd]["engine"] == "inpaint" and not models[tiny_sd]["edit"]
    assert models[tiny_flux]["inpaint"] and not models[tiny_flux]["dedicated"]
    kontext = models[tiny_kontext]
    assert (
        kontext["engine"] == "inpaint"
        and kontext["edit"]
        and kontext["pipeline"] == "FluxKontextPipeline"
    )


@pytest.mark.parametrize("model", ["tiny_sd", "tiny_flux"])
def test_inpaint_with_a_derived_pipeline(client, model, request):
    name = request.getfixturevalue(model)
    r = _redraw(client, name)
    assert r.status_code == 200, r.text
    out = r.json()
    assert [b["op"]["kind"] for b in out["branches"]] == ["redraw", "redraw"]
    assert [b["op"]["seed"] for b in out["branches"]] == [5, 6]
    assert out["branches"][0]["parameters"]["redraw"]["engine"] == "inpaint"
    assert "Inpaint" in out["branches"][0]["parameters"]["redraw"]["pipeline"]
    assert all(b["sharpness"] is not None and b["seam"] is not None for b in out["branches"])
    _outside_kept(out)


def test_kontext_inpaints_the_region_or_edits(client, tiny_kontext):
    r = _redraw(client, tiny_kontext)
    assert r.status_code == 200, r.text
    assert (
        r.json()["branches"][0]["parameters"]["redraw"]["pipeline"] == "FluxKontextInpaintPipeline"
    )
    _outside_kept(r.json())

    r = _redraw(client, tiny_kontext, mode="edit", prompt="")
    assert r.status_code == 200, r.text
    out = r.json()
    branch = out["branches"][0]
    assert branch["parameters"]["redraw"]["pipeline"] == "FluxKontextPipeline"
    assert branch["op"]["prompt"].startswith("Redraw the marked area")
    _outside_kept(out)


def test_a_redrawn_branch_does_not_extend_a_path(client, tiny_sd):
    op = {"step": 0, "kind": "redraw", "seed": 1, "mask_base64": _mask()}
    r = client.post(
        "/api/v1/lab/explore/start",
        json={
            "base_request": {
                "model_id": tiny_sd,
                "prompt": "x",
                "width": 64,
                "height": 64,
                "num_inference_steps": 4,
                "seed": 1,
            },
            "path": [op],
        },
    )
    assert r.status_code == 400 and "open it as the picture" in r.text


def test_edit_needs_an_edit_model(client, tiny_sd):
    r = _redraw(client, tiny_sd, mode="edit")
    assert r.status_code == 400 and "not an edit model" in r.text


def test_auto_fix_with_a_redraw_model(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/fix/auto",
        json={
            "base_request": {
                "model_id": tiny_sd,
                "prompt": "a face",
                "width": 64,
                "height": 64,
                "num_inference_steps": 3,
                "seed": 3,
            },
            "image_base64": _png(),
            "regions": [{"mask_base64": _mask(), "label": "faces"}],
            "candidates": 2,
            "redraw_model": tiny_sd,
            "redraw_strength": 0.7,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["parameters"]["fix_auto"]["redraw_model"] == tiny_sd
    assert len(out["regions"][0]["candidates"]) == 2
    _outside_kept({"branches": [{"image_base64": out["image_base64"]}]})


@pytest.fixture(scope="session")
def tiny_inpaint(workspace, tiny_sd):
    """tiny-sd's weights as an inpainting model (StableDiffusionInpaintPipeline)."""
    import json
    import shutil

    target = workspace / "models" / "diffusers" / "tiny-inpaint"
    if not target.exists():
        shutil.copytree(workspace / "models" / "diffusers" / tiny_sd, target)
        index = json.loads((target / "model_index.json").read_text())
        index["_class_name"] = "StableDiffusionInpaintPipeline"
        (target / "model_index.json").write_text(json.dumps(index))
    return "tiny-inpaint"


def test_an_inpainting_model(client, tiny_inpaint):
    models = {m["model_id"]: m for m in client.get("/api/v1/lab/redraw-models").json()}
    assert (
        models[tiny_inpaint]["dedicated"] and models[tiny_inpaint]["note"] == "an inpainting model"
    )
    r = _redraw(client, tiny_inpaint, candidates=1, strength=0.9)
    assert r.status_code == 200, r.text
    redraw = r.json()["branches"][0]["parameters"]["redraw"]
    assert redraw["pipeline"] == "StableDiffusionInpaintPipeline" and redraw["strength"] == 0.9
    _outside_kept(r.json())
    # a plain render with it says where it works instead of a diffusers error
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={
            "model_id": tiny_inpaint,
            "prompt": "x",
            "width": 64,
            "height": 64,
            "num_inference_steps": 2,
        },
    )
    assert r.status_code == 400 and "is an inpainting model" in r.text
