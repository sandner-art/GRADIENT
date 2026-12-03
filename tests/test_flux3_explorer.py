# tests/test_flux3_explorer.py
"""FLUX.3 and FLUX.2 [klein] in the Explorer: branches noise the estimate themselves (their
image input is a reference) and run the parent's remaining schedule; pictures are encoded and
noised by hand."""

import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

BASE = {
    "prompt": "a red lighthouse on a rocky coast",
    "width": 64,
    "height": 64,
    "num_inference_steps": 4,
    "seed": 21,
}


def _img(b64: str) -> np.ndarray:
    data = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"), np.float32)


def _mask(left=True) -> str:
    m = Image.new("L", (64, 64), 0)
    m.paste(255, (0, 0, 32, 64) if left else (32, 0, 64, 64))
    buf = io.BytesIO()
    m.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _post(client, path, body):
    r = client.post(f"/api/v1/lab/explore/{path}", json=body)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("fixture", ["tiny_flux3", "tiny_flux3_base", "tiny_flux2"])
def test_branches(client, request, fixture):
    from gradient.ai.diffusion.loading import get_pipeline
    from gradient.ai.lab import explorer
    from gradient.ai.lab.models import ExploreBase

    model = request.getfixturevalue(fixture)
    extra = {"guidance_scale": 3.0, "negative_prompt": "blurry"} if fixture.endswith("base") else {}
    base = {"base_request": {**BASE, **extra, "model_id": model}}
    start = _post(client, "start", {**base, "frames": 3})
    assert start["steps"] == 4 and start["frames"]
    mask = _mask()
    out = _post(
        client,
        "branches",
        {**base, "mask_base64": mask, "step": 1, "branches": [{"kind": "seed"}, {"kind": "seed"}]},
    )
    first = out["branches"][0]
    assert len(out["branches"]) == 2 and first["change"] > 0
    spec = ExploreBase.model_validate({**base, "path": [first["op"]]})
    branch = explorer.get_trajectory(spec)[0]
    plain = explorer.get_trajectory(ExploreBase.model_validate(base))[0]
    assert len(branch.latents) == 4 and torch.equal(branch.latents[0], plain.latents[0])
    pipe, _ = get_pipeline(model)
    m = explorer.latent_mask(pipe, plain.latents[0], mask, 64, 64)
    outside = m < 1e-6
    assert outside.any() and torch.equal(branch.latents[-1][outside], plain.latents[-1][outside])
    assert not torch.allclose(branch.latents[-1][~outside], plain.latents[-1][~outside])
    assert branch.sigmas == plain.sigmas  # the same schedule, continued

    # replaying the path (cold cache) gives the batched branch's image: up to bf16 rounding,
    # which differs between a batch of two and one (by a few levels on some CPUs); another
    # branch is tens of levels away on average
    explorer.clear_cache()
    replay = _post(client, "start", {**base, "path": [first["op"]], "frames": 2})
    d = np.abs(_img(replay["image_base64"]) - _img(first["image_base64"]))
    assert d.max() <= 8 and d.mean() < 1, (d.max(), d.mean())
    other = np.abs(_img(replay["image_base64"]) - _img(out["branches"][1]["image_base64"]))
    assert other.mean() > 10 * max(d.mean(), 0.1)


@pytest.mark.parametrize("fixture", ["tiny_flux3", "tiny_flux2"])
def test_step_zero_with_the_renders_seed_is_the_render(client, request, fixture):
    """Branching at step 0 with the seed, the whole image: the same noise, the same schedule."""
    base = {"base_request": {**BASE, "model_id": request.getfixturevalue(fixture)}}
    start = _post(client, "start", {**base, "frames": 2})
    out = _post(client, "branches", {**base, "step": 0, "branches": [{"kind": "seed", "seed": 21}]})
    diff = np.abs(_img(out["branches"][0]["image_base64"]) - _img(start["image_base64"]))
    assert diff.max() <= 2, diff.max()


@pytest.mark.parametrize("fixture", ["tiny_flux3", "tiny_flux2"])
def test_a_picture(client, request, fixture):
    from gradient.ai.lab import explorer
    from gradient.ai.lab.models import ExploreBase

    y, x = np.mgrid[0:64, 0:64]
    pic = np.stack([x * 4.0, y * 4.0, 255 - x * 2.0], -1).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pic).save(buf, "PNG")
    source = base64.b64encode(buf.getvalue()).decode()
    model = request.getfixturevalue(fixture)
    base = {"base_request": {**BASE, "model_id": model}, "source_image_base64": source}
    t = explorer.get_trajectory(ExploreBase.model_validate(base))[0]
    assert t.pixel_lock and t.space == "flow" and len(t.latents) == 4 and t.start_sigma == 1.0
    mask = _mask(left=False)
    out = _post(
        client,
        "branches",
        {**base, "mask_base64": mask, "step": 2, "branches": [{"kind": "seed", "lock_low": 2}]},
    )
    img = _img(out["branches"][0]["image_base64"])
    assert np.array_equal(
        img[:, :28], pic[:, :28].astype(np.float32)
    )  # outside: the picture's pixels
    assert np.abs(img[:, 36:] - pic[:, 36:]).mean() > 0


def test_a_gguf(client, tiny_flux3, workspace):
    pytest.importorskip("gguf")
    from test_flux3 import _write_gguf

    target = workspace / "models" / "checkpoints" / "tiny-flux3-explore-Q8_0.gguf"
    _write_gguf(workspace / "models" / "diffusers" / tiny_flux3, target)
    try:
        base = {
            "base_request": {**BASE, "model_id": tiny_flux3, "quantization": f"gguf:{target.name}"}
        }
        _post(client, "start", {**base, "frames": 2})
        out = _post(
            client, "branches", {**base, "mask_base64": _mask(), "step": 1, "branches": [{}]}
        )
        assert out["branches"][0]["image_base64"]
    finally:
        target.unlink(missing_ok=True)


@pytest.mark.parametrize("fixture", ["tiny_flux3", "tiny_flux2"])
def test_map_words_zoom_and_refocus(client, request, fixture, tiny_vision):
    base = {"base_request": {**BASE, "model_id": request.getfixturevalue(fixture)}}
    mask = _mask()
    data = _post(client, "map", {**base, "mask_base64": mask, "num_steps": 3, "branches": 2})
    assert data["points"][0]["change"] == pytest.approx(1) and set(data["suggested"]) == {
        "big",
        "variations",
        "details",
    }
    words = _post(
        client, "tokens", {**base, "mask_base64": mask, "alternatives": 0, "max_words": 2}
    )
    assert words["words"] and words["method"] in ("attention", "ablation")
    # a mixed-in prompt isn't supported: said plainly
    r = client.post(
        "/api/v1/lab/explore/branches",
        json={
            **base,
            "mask_base64": mask,
            "step": 1,
            "branches": [{"kind": "mix", "mix_prompt": "a castle"}],
        },
    )
    assert r.status_code == 400 and "isn't supported" in r.text
    # Zoom in, then Paste back works through a picture trajectory
    start = _post(client, "start", {**base, "frames": 2})
    zoom = client.post(
        "/api/v1/lab/fix/zoom",
        json={
            "image_base64": start["image_base64"],
            "mask_base64": mask,
            "context": 0.5,
            "size": 64,
        },
    )
    assert zoom.status_code == 200, zoom.text
    z = zoom.json()
    crop = {"base_request": {**base["base_request"], "width": z["width"], "height": z["height"]}}
    out = _post(
        client,
        "branches",
        {
            **crop,
            "source_image_base64": z["image_base64"],
            "mask_base64": z["mask_base64"],
            "step": 2,
            "branches": [{"lock_low": 2}],
        },
    )
    assert out["branches"][0]["sharpness"] is not None
    # Refocus by a given depth
    depth = Image.new("L", (64, 64), 0)
    depth.paste(255, (0, 0, 32, 64))
    buf = io.BytesIO()
    depth.save(buf, "PNG")
    r = client.post(
        "/api/v1/lab/fix/refocus",
        json={
            "image_base64": start["image_base64"],
            "depth_base64": base64.b64encode(buf.getvalue()).decode(),
            "focus": 1,
            "aperture": 8,
        },
    )
    assert r.status_code == 200, r.text


def test_flux2_tokens_preview_and_tiling(client, tiny_flux2):
    """FLUX.2's own pipeline unpacks only with position ids: the adapter unpacks to the VAE grid
    (and back exactly), so live previews and seamless latent rolling work for it too."""
    from gradient.ai.diffusion import preview
    from gradient.ai.diffusion.flux2_tokens import token_ops
    from gradient.ai.diffusion.loading import get_pipeline

    pipe, _ = get_pipeline(tiny_flux2)
    tok = token_ops(pipe)
    h = 64 // (tok.vae_scale_factor * 2)
    c = pipe.transformer.config.in_channels
    tokens = torch.randn(2, h * h, c)
    grid = tok._unpack_latents(tokens, 64, 64, tok.vae_scale_factor)
    assert grid.shape == (2, c // 4, 2 * h, 2 * h)
    assert torch.allclose(tok._pack_latents(grid, *grid.shape), tokens, atol=1e-5)
    live = preview.LivePreview(64, 64)
    assert live._latents(pipe, tokens).shape == (1, c // 4, 2 * h, 2 * h)

    r = client.post(
        "/api/v1/generate/text-to-image", json={**BASE, "model_id": tiny_flux2, "tiling": "xy"}
    )
    assert r.status_code == 200, r.text
    params = r.json()["images"][0]["parameters"]
    assert params["tiling_method"] == "latent rolling" and "tiling_notes" not in params, params
