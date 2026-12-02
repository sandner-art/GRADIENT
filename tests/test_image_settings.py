# tests/test_image_settings.py
"""Settings inside image files: Lab images labelled, files from other apps read back."""

import base64
import io
import json
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gradient.gallery.image_settings import parse_a1111, read_settings
from gradient.gallery.metadata import add_png_texts, png_texts

BASE = {"prompt": "a red fox in snow", "width": 64, "height": 64, "num_inference_steps": 2}

A1111 = """masterpiece, a (red fox:1.2) in snow <lora:detail-tweaker:0.6>, film grain
Negative prompt: blurry, lowres
Steps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 1234567, \
Size: 832x1216, Model hash: 31e35c80fc, Model: tiny_sd, Denoising strength: 0.35, \
Hires upscale: 1.5, Lora hashes: "detail-tweaker: 0123abcd", Version: v1.10.1"""


def _png(texts: dict[str, str] | None = None, size=(16, 16)) -> bytes:
    info = PngInfo()
    for k, v in (texts or {}).items():
        info.add_text(k, v)
    buf = io.BytesIO()
    Image.new("RGB", size, "gray").save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def test_parse_a1111_fields():
    params, fields = parse_a1111(A1111)
    assert params["prompt"].startswith("masterpiece, a (red fox:1.2)")
    assert params["negative_prompt"] == "blurry, lowres"
    assert params["num_inference_steps"] == 28 and params["guidance_scale"] == 6.5
    assert params["seed"] == 1234567 and (params["width"], params["height"]) == (832, 1216)
    assert params["strength"] == 0.35
    assert fields["Lora hashes"] == "detail-tweaker: 0123abcd" and fields["Sampler"] == "DPM++ 2M"
    # no settings line: all of it is the prompt
    params, fields = parse_a1111("just a prompt, with commas")
    assert params["prompt"] == "just a prompt, with commas" and not fields


def test_a1111_png_maps_onto_installed_models(tiny_sd):
    out = read_settings(_png({"parameters": A1111.replace("tiny_sd", tiny_sd.replace("-", "_"))}))
    assert out["source"] == "a1111"
    p = out["parameters"]
    assert p["model_id"] == tiny_sd and p["prompt_syntax"] == "a1111"
    assert "<lora" not in p["prompt"] and p["prompt"].endswith("film grain")
    assert p["scheduler_id"] == "DPMSolverMultistepScheduler(use_karras_sigmas=true)"
    text = " | ".join(out["warnings"])
    assert "Schedule type" not in text and "Hires fix" in text  # Karras is applied now
    assert "LoRA 'detail-tweaker' isn't installed here" in text
    # an unknown model keeps the current one
    out = read_settings(_png({"parameters": A1111.replace("tiny_sd", "juggernautXL_v9")}))
    assert "model_id" not in out["parameters"]
    assert any("juggernautXL_v9" in w for w in out["warnings"])


def test_jpeg_exif_user_comment():
    text = "a lighthouse, ž\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 5, Size: 512x512"
    for encode in ("utf-16-be", "utf-16-le"):
        exif = Image.Exif()
        exif.get_ifd(0x8769)[0x9286] = b"UNICODE\0" + text.encode(encode)
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, "JPEG", exif=exif)
        out = read_settings(buf.getvalue())
        assert out["source"] == "a1111" and out["format"] == "JPEG"
        assert out["parameters"]["prompt"] == "a lighthouse, ž"
        assert out["parameters"]["scheduler_id"] == "EulerAncestralDiscreteScheduler"


def test_comfyui_graph():
    graph = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 42,
                "steps": 20,
                "cfg": 4.5,
                "sampler_name": "euler_ancestral",
                "scheduler": "karras",
                "denoise": 1,
                "positive": ["6", 0],
                "negative": ["7", 0],
                "model": ["10", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "unknown.safetensors"},
        },
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 768, "height": 512}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a castle", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "fog", "clip": ["4", 1]}},
        "10": {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": "ink.safetensors", "strength_model": 0.7},
        },
    }
    out = read_settings(_png({"prompt": json.dumps(graph), "workflow": "{}"}))
    p = out["parameters"]
    assert out["source"] == "comfyui"
    assert p["prompt"] == "a castle" and p["negative_prompt"] == "fog"
    assert (p["seed"], p["num_inference_steps"], p["guidance_scale"]) == (42, 20, 4.5)
    assert (p["width"], p["height"]) == (768, 512)
    assert p["scheduler_id"] == "EulerAncestralDiscreteScheduler"
    text = " | ".join(out["warnings"])
    assert "karras" in text and "'unknown.safetensors' isn't installed" in text and "ink" in text


def test_no_settings_and_not_an_image(client):
    out = read_settings(_png({"Software": "GIMP"}))
    assert out["source"] is None and "found: Software" in out["warnings"][0]
    assert read_settings(_png())["warnings"] == []
    r = client.post("/api/v1/images/read-settings", content=b"hello")
    assert r.status_code == 200 and r.json()["source"] is None
    assert "Not an image" in r.json()["warnings"][0]
    assert client.post("/api/v1/images/read-settings", content=b"").status_code == 400


def test_png_texts_replace_and_keep_pixels():
    data = _png({"parameters": "old", "Software": "x"}, size=(5, 3))
    new = add_png_texts(data, {"parameters": "new – ž", "grad_parameters": "{}"})
    assert png_texts(new) == {"Software": "x", "parameters": "new – ž", "grad_parameters": "{}"}
    im = Image.open(io.BytesIO(new))
    assert im.size == (5, 3) and im.getpixel((2, 1)) == (128, 128, 128)
    assert add_png_texts(b"not a png", {"a": "b"}) == b"not a png"


def test_gallery_image_round_trip(client, tiny_sd):
    r = client.post(
        "/api/v1/generate/text-to-image", json={**BASE, "model_id": tiny_sd, "seed": 77}
    )
    assert r.status_code == 200, r.text
    file = client.get(f"/api/v1/history/outputs/{r.json()['images'][0]['output_id']}/image")
    assert file.status_code == 200
    out = client.post("/api/v1/images/read-settings", content=file.content).json()
    assert out["source"] == "gradient" and out["lab"] is None and out["warnings"] == []
    assert out["parameters"]["seed"] == 77 and out["parameters"]["model_id"] == tiny_sd


def test_lab_maps_say_what_they_are(client, tiny_sd, workspace: Path):
    r = client.post(
        "/api/v1/lab/taylor-preview",
        json={
            "base_request": {**BASE, "model_id": tiny_sd, "seed": 9, "guidance_scale": 5.0},
            "method": "finite_difference",
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    heat = base64.b64decode(data["magnitude_heatmap_base64"])
    meta = json.loads(png_texts(heat)["grad_parameters"])
    assert meta["lab_tool"] == "taylor" and meta["lab_map"] == "magnitude_heatmap"
    assert "∂image/∂CFG" in meta["lab_note"] and meta["seed"] == 9
    assert meta["lab_info"]["method"] == "finite_difference" and meta["guidance_scale"] == 5.0
    assert "Steps: 2" in png_texts(heat)["parameters"]
    # still the same picture
    assert Image.open(io.BytesIO(heat)).size == (64, 64)

    out = client.post("/api/v1/images/read-settings", content=heat).json()
    assert out["source"] == "gradient" and out["lab"]["tool"] == "taylor"
    assert out["lab"]["map"] == "magnitude_heatmap" and "lab_tool" not in out["parameters"]
    assert out["parameters"]["guidance_scale"] == 5.0

    # the copy kept with the gallery run carries the same
    maps = sorted(
        (workspace / "experiments").glob("*/maps/*magnitude_heatmap*.png"),
        key=lambda f: f.stat().st_mtime,
    )
    kept = json.loads(png_texts(maps[-1].read_bytes())["grad_parameters"])
    assert kept["lab_map"] == "magnitude_heatmap" and kept["seed"] == 9


def test_list_items_are_labelled(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/attention-maps",
        json={"base_request": {**BASE, "model_id": tiny_sd}, "layers": "*attn2"},
    )
    assert r.status_code == 200, r.text
    m = r.json()["maps"][0]
    meta = json.loads(png_texts(base64.b64decode(m["heatmap_base64"]))["grad_parameters"])
    assert meta["lab_tool"] == "attention" and meta["lab_map"] == "maps.heatmap"
    assert meta["lab_item"]["word"] == m["word"]
