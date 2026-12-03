# tests/test_flux3.py
"""FLUX.3 [klein] through its modular pipeline: loading, renders, previews, tiling, references."""

import base64
import io

import numpy as np
import torch
from PIL import Image

BASE = {"width": 64, "height": 64, "num_inference_steps": 3, "seed": 5, "prompt": "a red fox"}


def _decode(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), np.int16)


def _render(client, model, **extra):
    r = client.post("/api/v1/generate/text-to-image", json={**BASE, "model_id": model, **extra})
    assert r.status_code == 200, r.text
    image = r.json()["images"][0]
    return _decode(image["image_base64"]), image["parameters"]


def test_render_through_the_api(client, tiny_flux3):
    a, params = _render(client, tiny_flux3)
    assert params["family"] == "flux3" and params["pipeline"] == "Flux3Pipeline"
    assert params["guidance_applied"] is False  # step-distilled
    assert "prompt_truncated" not in params  # not a CLIP model
    assert a.shape == (64, 64, 3)
    b, _ = _render(client, tiny_flux3)
    assert np.array_equal(a, b)  # same seed, same image
    c, _ = _render(client, tiny_flux3, seed=6)
    assert not np.array_equal(a, c)


def test_steps_reach_probes_and_the_preview(tiny_flux3):
    from gradient.ai.diffusion import preview
    from gradient.ai.diffusion.loading import get_pipeline
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.diffusion.pipelines import generate_images

    class Recorder:
        tensor_inputs = ("latents",)

        def __init__(self):
            self.steps = []

        def attach(self, pipe, entry, steps, kwargs):
            pass

        def detach(self):
            pass

        def report(self):
            return {}

        def on_step_end(self, pipe, step, timestep, kw):
            self.steps.append((step, tuple(kw["latents"].shape)))
            return kw

    rec = Recorder()
    req = Text2ImageRequest(model_id=tiny_flux3, **{**BASE, "num_inference_steps": 4})
    generate_images(req, probes=[rec])
    assert [s for s, _ in rec.steps] == [0, 1, 2, 3]
    pipe, _ = get_pipeline(tiny_flux3)
    packed, side, tokens = _layout(pipe, 64)
    assert rec.steps[0][1] == (1, tokens, packed)  # packed 2x2 patches of the latents

    projection = preview.fit_projection(pipe)
    assert projection is not None and projection[0].shape == (packed // 4, 3)
    live = preview.LivePreview(64, 64)
    grid = live._latents(pipe, torch.randn(1, tokens, packed))
    assert grid.shape == (1, packed // 4, side, side)
    assert preview.to_rgb(grid[0], projection).shape == (side, side, 3)


def _layout(pipe, size: int) -> tuple[int, int, int]:
    """Read from the loaded model: channels per packed token (latent channels x 2 x 2), the latent
    grid's side for a `size` px square, and the token count."""
    packed = pipe.transformer.config.in_channels
    side = size // pipe.vae_scale_factor
    return packed, side, (side // 2) ** 2


def test_pack_inverts_unpack(tiny_flux3):
    from gradient.ai.diffusion.loading import get_pipeline

    pipe, _ = get_pipeline(tiny_flux3)
    packed, side, count = _layout(pipe, 64)
    tokens = torch.randn(2, count, packed)
    grid = pipe._unpack_latents(tokens, 64, 64, pipe.vae_scale_factor)
    assert grid.shape == (2, packed // 4, side, side)
    back = pipe._pack_latents(grid, *grid.shape)
    assert torch.allclose(back, tokens, atol=1e-5)
    # an even shift of the grid is a shift of whole tokens
    rolled = pipe._pack_latents(torch.roll(grid, (2, 4), (2, 3)), *grid.shape)
    as_grid = tokens.reshape(2, side // 2, side // 2, packed)
    expect = torch.roll(as_grid, (1, 2), (1, 2)).reshape(2, count, packed)
    assert torch.allclose(rolled, expect, atol=1e-5)


def test_tiling_rolls_the_latents(client, tiny_flux3):
    _, params = _render(client, tiny_flux3, tiling="xy")
    assert params["tiling_applied"] == "xy" and params["tiling_method"] == "latent rolling"
    assert "tiling_notes" not in params  # the rolling found the packed latents


def test_base_model_uses_guidance_and_the_negative_prompt(client, tiny_flux3_base):
    off, params = _render(client, tiny_flux3_base, guidance_scale=1.0)
    assert params["family"] == "flux3" and "guidance_applied" not in params
    on, _ = _render(client, tiny_flux3_base, guidance_scale=4.0)
    neg, _ = _render(client, tiny_flux3_base, guidance_scale=4.0, negative_prompt="blurry dog")
    assert not np.array_equal(off, on)
    assert not np.array_equal(on, neg)


def test_image_to_image_uses_the_input_as_reference(client, tiny_flux3):
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 200, np.uint8)).save(buf, "PNG")
    r = client.post(
        "/api/v1/generate/image-to-image",
        json={
            **BASE,
            "model_id": tiny_flux3,
            "prompt": "make it night",
            "image_base64": base64.b64encode(buf.getvalue()).decode(),
            "strength": 0.5,
        },
    )
    assert r.status_code == 200, r.text
    image = r.json()["images"][0]
    assert image["parameters"]["image_as_reference"] is True
    assert _decode(image["image_base64"]).shape == (64, 64, 3)


def test_listed_and_downloaded_as_a_diffusers_model(tiny_flux3):
    from gradient.model_manager.downloader import infer_type_from_repo_files
    from gradient.model_manager.inventory import list_local_models

    found = {m.name: m for m in list_local_models("diffusers", with_sizes=False)}
    assert tiny_flux3 in found
    entry = found[tiny_flux3]
    assert getattr(entry, "family", None) == "flux3", entry
    files = ["modular_model_index.json", "transformer/config.json", "vae/config.json"]
    assert infer_type_from_repo_files("black-forest-labs/flux-3-image-klein", files) == "diffusers"


def _write_gguf(model_dir, target):
    """The tiny FLUX.3 transformer as a GGUF file laid out like the published ones: every
    weight matrix quantized (Q8_0 where the shapes allow, BF16 otherwise), only 1-D tensors F32.
    No floating weight is left outside the norms FLUX.3 keeps in fp32."""
    import pytest

    gguf = pytest.importorskip("gguf")
    from diffusers import Flux3Transformer2DModel

    transformer = Flux3Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
    target.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(target), arch="flux3")
    for k, v in transformer.state_dict().items():
        a = v.float().numpy()
        if a.ndim >= 2:
            q = gguf.GGMLQuantizationType.Q8_0
            if a.shape[-1] % 32:
                q = gguf.GGMLQuantizationType.BF16
            w.add_tensor(k, gguf.quants.quantize(a, q), raw_dtype=q)
        else:
            w.add_tensor(k, a.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return target


def test_quantized_flux3(client, tiny_flux3, workspace):
    import pytest

    pytest.importorskip("torchao")
    from gradient.ai.diffusion import quantization as quant
    from gradient.ai.diffusion.loading import get_pipeline

    full, _ = _render(client, tiny_flux3)
    pipe, _ = get_pipeline(tiny_flux3)
    sizes = {"none": (quant.weight_bytes(pipe.transformer), quant.weight_bytes(pipe.text_encoder))}
    target = workspace / "models" / "checkpoints" / "tiny-flux3-Q8_0.gguf"
    _write_gguf(workspace / "models" / "diffusers" / tiny_flux3, target)
    for key in ("torchao-int8", "torchao-int8+text", "gguf:tiny-flux3-Q8_0.gguf"):
        image, params = _render(client, tiny_flux3, quantization=key)
        assert params["quantization"] == key and params["family"] == "flux3"
        assert image.shape == full.shape and np.abs(image - full).mean() < 20
        pipe, _ = get_pipeline(tiny_flux3, quantization=key)
        sizes[key] = (quant.weight_bytes(pipe.transformer), quant.weight_bytes(pipe.text_encoder))
    t_full, te_full = sizes["none"]
    assert sizes["torchao-int8"][0] < t_full and sizes["torchao-int8"][1] == te_full
    assert sizes["torchao-int8+text"][1] < te_full  # +text quantizes the Qwen3-VL encoder
    assert sizes["gguf:tiny-flux3-Q8_0.gguf"][0] < t_full
    # every matrix is packed in uint8, yet the model reports (and the blocks cast to) its compute dtype
    from diffusers import Flux3Transformer2DModel

    pipe, _ = get_pipeline(tiny_flux3, quantization="gguf:tiny-flux3-Q8_0.gguf")
    t = pipe.transformer
    assert not any(
        p.is_floating_point()
        for n, p in t.named_parameters()
        if not any(m in n for m in Flux3Transformer2DModel._keep_in_fp32_modules)
    )
    assert t.dtype.is_floating_point
    assert isinstance(t, Flux3Transformer2DModel) and type(t).__name__ == "Flux3Transformer2DModel"
    assert (
        quant.report_compute_dtype(t, t.dtype) is t
        and type(t).__mro__[1] is Flux3Transformer2DModel
    )
    # a GGUF made for another family is refused before loading
    other = quant.fit_problem(quant.parse("gguf:tiny-flux3-Q8_0.gguf"), "flux2")
    assert other and "FLUX.3" in other
    target.unlink()


def test_found_by_its_transformer_when_the_index_names_no_blocks(tiny_flux3, workspace, tmp_path):
    import json
    import shutil

    from gradient.ai.diffusion import flux3

    src = workspace / "models" / "diffusers" / tiny_flux3
    assert not (src / "tokenizer").exists() and not (src / "scheduler").exists()
    copy = tmp_path / "flux-3-image-klein"
    shutil.copytree(src, copy)
    index_file = copy / flux3.MODULAR_INDEX
    index = json.loads(index_file.read_text())
    index.pop("_blocks_class_name")
    index["_class_name"] = "ModularPipeline"
    index_file.write_text(json.dumps(index))
    index = flux3.read_index(copy)
    assert flux3.blocks_class(index, copy) == "Flux3DistilledAutoBlocks"  # flow-map transformer
    assert flux3.pipeline_class_name(index, copy) == "Flux3DistilledModularPipeline"
    pipe = flux3.load(str(copy), torch.float32)
    assert pipe.distilled and pipe.tokenizer.chat_template  # from text_encoder/chat_template.json
    image = pipe(prompt="a red fox", height=64, width=64, num_inference_steps=2).images[0]
    assert image.size == (64, 64)


def _named_gguf(target, names):
    """A small GGUF whose tensors carry these names (for architecture detection)."""
    import pytest

    gguf = pytest.importorskip("gguf")
    target.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(target), arch="flux")  # as community FLUX.3 conversions are tagged
    for name in names:
        w.add_tensor(name, np.zeros((2, 32), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return target


def test_flux3_ggufs_tagged_flux_are_recognized(workspace):
    from gradient.ai.diffusion import quantization as quant

    folder = workspace / "models" / "checkpoints"
    mod = "model.diffusion_model.early_stream_modulations.image.lin.weight"
    ref = "model.diffusion_model.ref_time_in.in_layer.weight"
    _named_gguf(folder / "f3-base-Q8_0.gguf", [mod])
    _named_gguf(folder / "f3_sd-Q8_0.gguf", [mod, ref])
    _named_gguf(folder / "f2-Q8_0.gguf", ["single_stream_modulation.lin.weight"])
    _named_gguf(folder / "f1-Q8_0.gguf", ["double_blocks.0.img_attn.qkv.weight"])
    assert quant.gguf_architecture("f3-base-Q8_0.gguf") == "flux3-base"
    assert quant.gguf_architecture("f3_sd-Q8_0.gguf") == "flux3-distilled"
    assert quant.gguf_architecture("f2-Q8_0.gguf") == "flux2"
    assert quant.gguf_architecture("f1-Q8_0.gguf") == "flux"
    assert quant.fit_problem(quant.parse("gguf:f3_sd-Q8_0.gguf"), "flux3") is None
    assert "FLUX.3 step-distilled" in quant.fit_problem(
        quant.parse("gguf:f3_sd-Q8_0.gguf"), "flux1"
    )
    assert "FLUX.1" in quant.fit_problem(quant.parse("gguf:f1-Q8_0.gguf"), "flux3")
    for name in ("f3-base-Q8_0.gguf", "f3_sd-Q8_0.gguf", "f2-Q8_0.gguf", "f1-Q8_0.gguf"):
        (folder / name).unlink()


def test_a_gguf_of_the_other_variant_is_refused(tiny_flux3, workspace):
    from gradient.ai.diffusion import flux3
    from gradient.ai.diffusion import quantization as quant

    target = workspace / "models" / "checkpoints" / "f3-base-only-Q8_0.gguf"
    _named_gguf(target, ["model.diffusion_model.early_stream_modulations.image.lin.weight"])
    import pytest

    with pytest.raises(ValueError, match="base FLUX.3 GGUF and this model is the step-distilled"):
        flux3._quantized(
            quant.parse("gguf:f3-base-only-Q8_0.gguf"),
            str(workspace / "models" / "diffusers" / tiny_flux3),
            torch.float32,
        )
    target.unlink()


def test_gguf_only_download_renders_with_a_gguf(client, tiny_flux3, workspace):
    import shutil

    pytest = __import__("pytest")
    pytest.importorskip("gguf")
    src = workspace / "models" / "diffusers" / tiny_flux3
    target = workspace / "models" / "checkpoints" / "tiny-flux3-only-Q8_0.gguf"
    _write_gguf(src, target)
    lean = workspace / "models" / "diffusers" / "tiny-flux3-gguf"
    shutil.copytree(src, lean)
    for f in (lean / "transformer").glob("diffusion_pytorch_model*"):
        f.unlink()  # as the catalog's GGUF entry downloads: only transformer/config.json
    assert not list((lean / "transformer").glob("*.safetensors"))
    r = client.post(
        "/api/v1/generate/text-to-image",
        json={**BASE, "model_id": "tiny-flux3-gguf"},
    )
    assert r.status_code >= 400 and "no transformer weights" in r.text
    image, params = _render(
        client, "tiny-flux3-gguf", quantization="gguf:tiny-flux3-only-Q8_0.gguf"
    )
    assert params["family"] == "flux3" and image.shape == (64, 64, 3)
    shutil.rmtree(lean)
    target.unlink()


def test_image_model_ggufs_download_as_checkpoints():
    from gradient.model_manager.downloader import infer_type_from_repo_files

    files = ["flux3_image_klein_sd-Q8_0.gguf", "flux3_image_klein-Q4_K_M.gguf"]
    assert (
        infer_type_from_repo_files("realrebelai/FLUX-3-Image-Klein_GGUFs", files) == "checkpoints"
    )
    assert infer_type_from_repo_files("someone/Qwen3-8B-GGUF", ["qwen3-8b-Q4_K_M.gguf"]) == "llm"
