# tests/test_quantization.py
"""Quantized loading (torchao, GGUF; bitsandbytes needs CUDA) and the fidelity report."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from gradient.ai.diffusion import quantization as quant

BASE = {
    "prompt": "a red lighthouse on a rocky coast",
    "width": 64,
    "height": 64,
    "num_inference_steps": 4,
    "guidance_scale": 5.0,
    "seed": 21,
}


def _img(b64: str) -> np.ndarray:
    import base64

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), np.float32)


def render(client, model_id, **extra):
    r = client.post("/api/v1/generate/text-to-image", json={**BASE, "model_id": model_id, **extra})
    return r


def write_gguf_unet(sd_path: Path, target: Path) -> Path:
    """The tiny UNet as a GGUF file (Q8_0 where the shapes allow, diffusers key names)."""
    gguf = pytest.importorskip("gguf")
    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet")
    target.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(target), arch="sd1")
    for k, v in unet.state_dict().items():
        a = v.float().numpy()
        if a.ndim >= 2 and a.shape[-1] % 32 == 0:
            q = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(k, gguf.quants.quantize(a, q), raw_dtype=q)
        else:
            w.add_tensor(k, a.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return target


def test_parse_specs():
    assert quant.parse(None).key == "none"
    assert quant.parse("torchao-int8+text") == quant.QuantSpec("torchao-int8", True)
    g = quant.parse("gguf:flux1-dev-Q4_K_S.gguf")
    assert g.name == "gguf" and g.gguf_file == "flux1-dev-Q4_K_S.gguf" and g.backend == "gguf"
    for bad in ("int3", "gguf:", "none+text"):
        with pytest.raises(ValueError):
            quant.parse(bad)


def test_options_and_errors(client, tiny_sd):
    opts = {o["value"]: o for o in client.get("/api/v1/system/quantization").json()["options"]}
    assert opts["none"]["available"]
    if not torch.cuda.is_available():
        assert not opts["bnb-4bit"]["available"] and "GPU" in opts["bnb-4bit"]["reason"]
        r = render(client, tiny_sd, quantization="bnb-4bit")
        assert r.status_code in (400, 422, 500) and "GPU" in r.text
    r = render(client, tiny_sd, quantization="int3")
    assert r.status_code in (400, 422) and "Unknown quantization" in r.text


def test_reasons_without_the_quant_extras(monkeypatch):
    """As in CI without `.[quant]`: no GPU is the reason before a missing package."""
    monkeypatch.setattr(quant, "_installed", lambda package: False)
    monkeypatch.setattr(quant.torch.cuda, "is_available", lambda: False)
    assert quant.unavailable_reason(quant.parse("bnb-4bit")) == "bitsandbytes needs an NVIDIA GPU"
    assert "quant extras" in quant.unavailable_reason(quant.parse("torchao-int8"))
    assert "quant extras" in quant.unavailable_reason(quant.parse("gguf:x.gguf"))
    assert quant.unavailable_reason(quant.parse("none")) is None
    monkeypatch.setattr(quant.torch.cuda, "is_available", lambda: True)
    assert "quant extras" in quant.unavailable_reason(quant.parse("bnb-4bit"))


def test_torchao_render_lora_and_jvp(client, tiny_sd, tiny_sd_source, workspace):
    pytest.importorskip("torchao")
    from helpers import build_tiny_lora

    lora = build_tiny_lora(
        tiny_sd_source, workspace / "models" / "lora" / "quant-lora.safetensors", seed=3
    )
    full = render(client, tiny_sd)
    assert full.status_code == 200, full.text
    q = render(client, tiny_sd, quantization="torchao-int8")
    assert q.status_code == 200, q.text
    a = _img(full.json()["images"][0]["image_base64"])
    b = _img(q.json()["images"][0]["image_base64"])
    assert 0 < np.abs(a - b).mean() < 4  # 8-bit levels: close, but not the same weights
    params = q.json()["images"][0]["parameters"]
    assert params["quantization"] == "torchao-int8"
    loaded = client.get("/api/v1/system/info").json()["loaded_pipelines"]
    assert any(p["quantization"] == "torchao-int8" for p in loaded)

    # A1111 text records it
    out = client.get(f"/api/v1/history/outputs/{q.json()['images'][0]['output_id']}").json()
    png = Image.open(out["file_path"])
    assert "Quantization: torchao-int8" in png.info["parameters"]

    # LoRAs load on top of quantized weights
    r = render(
        client,
        tiny_sd,
        quantization="torchao-int8",
        loras=[{"name": lora.name, "weight": 0.8}],
    )
    assert r.status_code == 200, r.text

    # the exact JVP runs through quantized weights
    t = client.post(
        "/api/v1/lab/taylor-preview",
        json={"base_request": {**BASE, "model_id": tiny_sd, "quantization": "torchao-int8"}},
    )
    assert t.status_code == 200, t.text
    assert t.json()["method"] == "jvp" and t.json()["note"] is None


def test_gguf_denoiser(client, tiny_sd, tiny_sd_source, workspace):
    pytest.importorskip("gguf")
    target = workspace / "models" / "checkpoints" / "tiny-unet-Q8_0.gguf"
    write_gguf_unet(tiny_sd_source, target)
    models = client.get("/api/v1/system/models/diffusion").json()
    assert "tiny-unet-Q8_0.gguf" not in models  # a denoiser file, not a model
    opts = {o["value"] for o in client.get("/api/v1/system/quantization").json()["options"]}
    assert "gguf:tiny-unet-Q8_0.gguf" in opts

    full = render(client, tiny_sd)
    q = render(client, tiny_sd, quantization="gguf:tiny-unet-Q8_0.gguf")
    assert q.status_code == 200, q.text
    a = _img(full.json()["images"][0]["image_base64"])
    b = _img(q.json()["images"][0]["image_base64"])
    assert np.abs(a - b).mean() < 2  # Q8_0 is nearly lossless

    missing = render(client, tiny_sd, quantization="gguf:nope.gguf")
    assert missing.status_code in (400, 500) and "not found" in missing.text


def test_weight_bytes_counts_quantized_storage(tiny_sd_source):
    pytest.importorskip("torchao")
    from diffusers import PipelineQuantizationConfig, StableDiffusionPipeline, TorchAoConfig
    from torchao.quantization import Int8WeightOnlyConfig

    full = StableDiffusionPipeline.from_pretrained(str(tiny_sd_source), safety_checker=None)
    q = StableDiffusionPipeline.from_pretrained(
        str(tiny_sd_source),
        safety_checker=None,
        dtype=torch.float32,
        quantization_config=PipelineQuantizationConfig(
            quant_mapping={"unet": TorchAoConfig(Int8WeightOnlyConfig())}
        ),
    )
    assert quant.weight_bytes(q.unet) < quant.weight_bytes(full.unet)
    assert set(quant.describe(q)) >= {"unet", "text_encoder", "vae"}


def test_quantization_report(client, tiny_sd, tiny_sd_source, workspace, tiny_vision):
    pytest.importorskip("torchao")
    pytest.importorskip("gguf")
    target = workspace / "models" / "checkpoints" / "tiny-unet-Q8_0.gguf"
    if not target.exists():
        write_gguf_unet(tiny_sd_source, target)
    r = client.post(
        "/api/v1/lab/quantization-report",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "variants": ["torchao-int8", "gguf:tiny-unet-Q8_0.gguf", "bnb-4bit"],
            "num_seeds": 2,
            "feature_model": tiny_vision[0],
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["seeds"] == [21, 22] and data["reference"] == "none"
    assert data["feature_model"] == tiny_vision[0] and data["seed_spread"] > 0
    rows = {v["quantization"]: v for v in data["variants"]}
    assert list(rows)[0] == "none" and rows["none"]["verdict"] == "Reference."
    for key in ("torchao-int8", "gguf:tiny-unet-Q8_0.gguf"):
        v = rows[key]
        assert v["error"] is None, v
        assert v["psnr"] > 20 and 0 < v["ssim"] <= 1
        assert v["relative_change"] is not None and v["relative_change"] < 0.5
        assert v["taylor_cosine"] > 0.9 and v["taylor_method"] == "jvp"
        assert v["denoiser_mb"] < rows["none"]["denoiser_mb"]
        assert v["strip_base64"] and v["verdict"].endswith(".")
    if not torch.cuda.is_available():
        assert "GPU" in rows["bnb-4bit"]["error"]
    assert "torchao-int8" in data["summary"]
    overview = _img(data["image_base64"])
    assert overview.shape[0] > 192 * 2  # a row per successful quantization

    # saved as a Lab run with its strips and report
    runs = client.get("/api/v1/history/runs", params={"run_type": "lab_quantization"}).json()
    assert runs["items"] and runs["items"][0]["count"] == 1

    bad = client.post(
        "/api/v1/lab/quantization-report",
        json={"base_request": {**BASE, "model_id": tiny_sd}, "variants": ["none"]},
    )
    assert bad.status_code in (400, 422) and "differs from the reference" in bad.text


def test_precision_must_fit_the_model(client, tiny_sd, tiny_flux, tiny_sd_source, workspace):
    """A GGUF for another family is offered as unavailable for that model and refused with a
    clear message; a default precision that can't be used falls back to full precision."""
    pytest.importorskip("gguf")
    from gradient.core import config

    target = workspace / "models" / "checkpoints" / "tiny-unet-Q8_0.gguf"
    if not target.exists():
        write_gguf_unet(tiny_sd_source, target)
    assert quant.gguf_architecture("tiny-unet-Q8_0.gguf") == "sd1"

    def option(model_id, value):
        data = client.get("/api/v1/system/quantization", params={"model_id": model_id}).json()
        return data, next(o for o in data["options"] if o["value"] == value)

    data, sd = option(tiny_sd, "gguf:tiny-unet-Q8_0.gguf")
    assert data["model_family"] == "sd15" and sd["available"] and "SD 1.5" in sd["about"]
    data, flux = option(tiny_flux, "gguf:tiny-unet-Q8_0.gguf")
    assert data["model_family"] == "flux1" and not flux["available"]
    assert flux["short"] == "other model"
    assert flux["reason"] == "tiny-unet-Q8_0.gguf is a SD 1.5 GGUF; this model is FLUX.1"
    no_model = client.get("/api/v1/system/quantization").json()["options"]
    assert next(o for o in no_model if o["value"] == "gguf:tiny-unet-Q8_0.gguf")["available"]

    # asked for explicitly: refused before loading, with the reason
    r = render(client, tiny_flux, quantization="gguf:tiny-unet-Q8_0.gguf")
    assert r.status_code == 400 and "is a SD 1.5 GGUF; this model is FLUX.1" in r.text

    # a default that can't be used here (bitsandbytes needs an NVIDIA GPU) → full precision
    if torch.cuda.is_available():
        pytest.skip("bitsandbytes is usable here")
    perf = config.settings.setdefault("performance", {})
    old = perf.get("default_quantization")
    perf["default_quantization"] = "bnb-4bit"
    try:
        r = render(client, tiny_sd)
        assert r.status_code == 200, r.text
        assert r.json()["images"][0]["parameters"]["quantization"] == "none"
        r = render(client, tiny_sd, quantization="bnb-4bit")  # explicit: says why not
        assert r.status_code == 400 and "NVIDIA GPU" in r.text
    finally:
        perf["default_quantization"] = old if old is not None else "none"


def test_single_file_needs_torchao():
    spec = quant.QuantSpec("gguf", gguf_file="x.gguf")
    reason = quant.fit_problem(spec, "sd15", single_file=True)
    if quant.unavailable_reason(spec) is None:
        assert "model folder" in reason and quant.short_reason(reason) == "needs a model folder"
    if quant.unavailable_reason(quant.QuantSpec("torchao-int8")) is None:
        assert quant.fit_problem(quant.QuantSpec("torchao-int8"), "sd15", single_file=True) is None


def test_a_download_without_denoiser_needs_a_gguf(client, tiny_sd, workspace):
    import shutil

    from gradient.model_manager import manifest
    from gradient.model_manager.inventory import manifest_key

    pytest.importorskip("gguf")
    src = workspace / "models" / "diffusers" / tiny_sd
    write_gguf_unet(src, workspace / "models" / "checkpoints" / "tiny-unet-Q8_0.gguf")
    lean = workspace / "models" / "diffusers" / "tiny-sd-for-gguf"
    shutil.copytree(src, lean)
    for f in (lean / "unet").glob("diffusion_pytorch_model*"):
        f.unlink()
    manifest.set_entry(manifest_key("diffusers", lean.name), {"denoiser_weights": False})
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={
            "model_id": lean.name,
            "prompt": "a cat",
            "width": 64,
            "height": 64,
            "num_inference_steps": 2,
            "seed": 1,
        },
    )
    assert r.status_code == 400 and "choose a GGUF under Precision" in r.text
    r = render(client, lean.name, quantization="gguf:tiny-unet-Q8_0.gguf")
    assert r.status_code == 200, r.text
    assert r.json()["images"][0]["parameters"]["quantization"] == "gguf:tiny-unet-Q8_0.gguf"
    shutil.rmtree(lean)


def test_precision_says_a_for_gguf_model_needs_one(client, tiny_flux3, workspace):
    """A model downloaded For GGUF: Precision says so and where its GGUF files are published,
    and a GGUF put in a sub-folder of checkpoints by hand is listed, loads and can be deleted."""
    import shutil

    from test_flux3 import _write_gguf

    from gradient.model_manager import manifest
    from gradient.model_manager.inventory import manifest_key

    src = workspace / "models" / "diffusers" / tiny_flux3
    lean = workspace / "models" / "diffusers" / "tiny-flux3-for-gguf"
    shutil.copytree(src, lean)
    for f in (lean / "transformer").glob("diffusion_pytorch_model*"):
        f.unlink()
    key = manifest_key("diffusers", lean.name)
    try:
        manifest.set_entry(key, {"denoiser_weights": False, "catalog_id": "flux3-klein"})
        info = client.get("/api/v1/system/quantization", params={"model_id": lean.name}).json()
        assert info["needs_gguf"] is True
        assert info["gguf_repos"] == ["unsloth/flux-3-image-klein-GGUF"]
        # the catalog card keeps Download: the For GGUF copy isn't the full model
        card = next(
            e for e in client.get("/api/v1/models/catalog").json() if e["id"] == "flux3-klein"
        )
        assert card["installed_for_gguf"] is True and card["installed"] is False
        manifest.set_entry(key, {"denoiser_weights": False})  # added by hand: by its family
        info = client.get("/api/v1/system/quantization", params={"model_id": lean.name}).json()
        assert "unsloth/flux-3-image-klein-base-GGUF" in info["gguf_repos"]
        full = client.get("/api/v1/system/quantization", params={"model_id": tiny_flux3}).json()
        assert full["needs_gguf"] is False

        nested = workspace / "models" / "checkpoints" / "flux3" / "tiny-flux3-Q8_0.gguf"
        nested.parent.mkdir(parents=True, exist_ok=True)
        _write_gguf(src, nested)
        info = client.get("/api/v1/system/quantization", params={"model_id": lean.name}).json()
        gguf = [o for o in info["options"] if o["value"] == "gguf:flux3/tiny-flux3-Q8_0.gguf"]
        assert gguf and gguf[0]["available"], info["options"]
        r = render(client, lean.name, quantization="gguf:flux3/tiny-flux3-Q8_0.gguf")
        assert r.status_code == 200, r.text
        r = client.delete("/api/v1/models/local/checkpoints/flux3/tiny-flux3-Q8_0.gguf")
        assert r.status_code == 200, r.text
        assert not nested.exists()
    finally:
        manifest.remove_entry(key)
        shutil.rmtree(lean, ignore_errors=True)
        shutil.rmtree(workspace / "models" / "checkpoints" / "flux3", ignore_errors=True)
