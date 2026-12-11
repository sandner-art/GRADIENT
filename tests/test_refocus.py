# tests/test_refocus.py
"""Refocus: the layered lens blur, its masks, depth models, and spatial guidance."""

import base64
import io

import numpy as np
import torch
from PIL import Image

from gradient.ai.lab.explorer import laplacian_energy
from gradient.ai.lab.refocus import defocus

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


def _checks(size: int = 96) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    return np.where((x // 4 + y // 4) % 2, 230.0, 30.0)[..., None].repeat(3, -1)


def _left(size: int = 96) -> str:
    m = np.zeros((size, size, 3))
    m[:, : size // 2] = 255
    return "data:image/png;base64," + _png(m)


def test_defocus_blurs_by_distance_from_the_focal_plane():
    img = _checks()
    near = np.zeros((96, 96), np.float32)
    near[:, 48:] = 1  # right half near, left half far
    out, radius, revealed = defocus(img, near, focus=0.0, aperture=12, depth_of_field=0.05)
    assert np.abs(out[:, :24] - img[:, :24]).max() < 1  # in focus, away from the blurred edge
    assert radius[:, 60:].min() > 10 and radius[:, :40].max() == 0
    detail = lambda a: np.abs(np.diff(a[..., 0], axis=1)).mean()  # noqa: E731
    assert detail(out[:, 60:]) < 0.3 * detail(img[:, 60:])  # out of focus: soft
    assert revealed[:, 48:56].mean() > revealed[:, 80:].mean()  # behind the blurred edge


def test_refocus_by_region(client):
    body = {"image_base64": _png(_checks()), "mask_base64": _left(), "use_depth": False}
    r = client.post("/api/v1/lab/fix/refocus", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    img = _img(out["image_base64"])
    src = _img(_png(_checks()))
    left = laplacian_energy(Image.fromarray(img[:, :30].astype(np.uint8)))
    right = laplacian_energy(Image.fromarray(img[:, 66:].astype(np.uint8)))
    assert right < 0.2 * left  # the unmarked half is out of focus
    assert np.abs(img[:, :24] - src[:, :24]).mean() < 2
    assert out["parameters"]["explore_picture"] and out["focus"] == 1.0
    assert out["sharpness"] < 1


def test_refocus_with_a_depth_model(client, tiny_depth):
    from gradient.ai.lab.depth import load_depth_model

    assert load_depth_model()[0] == tiny_depth  # found in the vision folder
    assert tiny_depth in client.get("/api/v1/lab/depth-models").json()
    r = client.post(
        "/api/v1/lab/fix/refocus",
        json={"image_base64": _png(_checks()), "mask_base64": _left(), "aperture": 16},
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["depth_model"] == tiny_depth and out["note"] is None
    assert _img(out["depth_base64"]).shape == (96, 96, 3)


def test_spatial_guidance_equals_the_scale_it_asks_for(tiny_sd):
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.diffusion.pipelines import generate_images
    from gradient.ai.lab.refocus import SpatialGuidance

    def render(cfg: float, probe=None) -> np.ndarray:
        req = Text2ImageRequest(model_id=tiny_sd, **{**BASE, "guidance_scale": cfg})
        res = generate_images(req, probes=[probe] if probe else [])
        return np.asarray(res.images[0].convert("RGB"), np.float32)

    ones = torch.ones(1, 1, 8, 8)
    probe = SpatialGuidance(ones, inside=9.0, outside=None)
    spatial = render(5.0, probe)
    assert probe.applied == 6
    assert np.abs(spatial - render(9.0)).max() <= 2  # cfg 5 with 9 inside everywhere = cfg 9
    assert np.abs(spatial - render(5.0)).mean() > 1
    none = render(5.0, SpatialGuidance(torch.zeros(1, 1, 8, 8), inside=9.0, outside=None))
    assert np.abs(none - render(5.0)).max() <= 2  # outside keeps the render's own


def test_spatial_guidance_on_a_guider_pipeline(tiny_flux3_base, tiny_flux3):
    """FLUX.3 base's guider makes two calls; the unconditional one is rescaled, over packed
    tokens. The distilled model makes no unconditional prediction: nothing changes."""
    from gradient.ai.diffusion.loading import get_pipeline
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.diffusion.pipelines import generate_images
    from gradient.ai.lab.probes import Probe
    from gradient.ai.lab.refocus import SpatialGuidance

    class Final(Probe):
        tensor_inputs = ("latents",)

        def on_step_end(self, pipe, step, timestep, cb_kwargs):
            self.latents = cb_kwargs["latents"].detach().float().clone()
            return cb_kwargs

    def render(model, cfg: float, probe=None) -> torch.Tensor:
        final = Final()
        req = Text2ImageRequest(model_id=model, **{**BASE, "guidance_scale": cfg})
        generate_images(req, probes=[probe, final] if probe else [final])
        return final.latents  # (1, tokens, channels), row-major over the token grid

    probe = SpatialGuidance(torch.ones(1, 1, 64, 64), inside=20.0, outside=None)
    spatial = render(tiny_flux3_base, 2.0, probe)
    assert probe.applied == BASE["num_inference_steps"] and probe.unfit == 0
    high, low = render(tiny_flux3_base, 20.0), render(tiny_flux3_base, 2.0)
    assert (high - low).abs().mean() > 0.01
    # cfg 2 with 20 everywhere is cfg 20 (exactly in float32, see the next test; this tiny model
    # runs in bf16 on the CPU, where the rescaled call is rounded)
    assert (spatial - high).abs().mean() < 0.3 * (spatial - low).abs().mean()

    # the left half only: each half follows its own scale (the token order is the image's)
    pipe, _ = get_pipeline(tiny_flux3_base)
    side = 64 // (pipe.vae_scale_factor * 2)
    left = torch.zeros(1, 1, 64, 64)
    left[..., :32] = 1
    half = render(tiny_flux3_base, 2.0, SpatialGuidance(left, inside=20.0, outside=None))

    def halves(x):
        grid = x.reshape(side, side, -1)
        return grid[:, : side // 2 - 1], grid[:, side // 2 + 1 :]

    (hl, hr), (nl, nr), (fl, fr) = halves(half), halves(high), halves(low)
    assert (hl - nl).abs().mean() < 0.5 * (hl - fl).abs().mean()  # the left: as cfg 20
    assert (hr - fr).abs().mean() < 0.5 * (hr - nr).abs().mean()  # the right: as cfg 2

    distilled = SpatialGuidance(torch.ones(1, 1, 64, 64), inside=9.0, outside=None)
    render(tiny_flux3, 1.0, distilled)
    assert distilled.applied == 0 and distilled.unfit == 0


def test_spatial_guidance_gives_the_scale_asked_for_exactly():
    """With a stand-in denoiser in float32: the pipeline's own CFG formula, applied to what the
    probe hands it, gives u + target·(c − u) per position, for one batched call and for two."""
    from types import SimpleNamespace

    from gradient.ai.lab.refocus import SpatialGuidance

    class Denoiser(torch.nn.Module):
        def forward(self, hidden_states, timestep, cond=True):
            return (torch.sin(hidden_states * (3.0 if cond else 1.0)) + timestep,)

    def pipe(two_calls: bool):
        p = SimpleNamespace(
            transformer=Denoiser(),
            _guidance_scale=3.0,
            do_classifier_free_guidance=True,
            vae_scale_factor=8,
        )
        if two_calls:
            p._modular = SimpleNamespace(guider=SimpleNamespace(guidance_scale=3.0))
        return p

    mask = torch.zeros(1, 1, 64, 64)
    mask[..., :32] = 1  # the left half of a 4 x 4 token grid
    target = torch.tensor([9.0, 9.0, 1.5, 1.5]).repeat(4).view(1, 16, 1)
    x, t = torch.randn(1, 16, 8), 0.25
    den = Denoiser()
    c0, u0 = den(x, t)[0], den(x, t, cond=False)[0]
    want = u0 + target * (c0 - u0)

    # a guider: two calls on the same latents, the conditional one first
    p = pipe(two_calls=True)
    probe = SpatialGuidance(mask, inside=9.0, outside=1.5)
    probe.attach(p, None, 1, {"height": 64, "width": 64})
    c = p.transformer(hidden_states=x, timestep=t)[0]
    u = p.transformer(hidden_states=x.clone(), timestep=t, cond=False)[0]
    probe.detach()
    assert probe.applied == 1 and torch.allclose(u + 3.0 * (c - u), want, atol=1e-5)

    # batched: one call, the unconditional half first (a stand-in that conditions per half)
    class Batched(torch.nn.Module):
        def forward(self, hidden_states, timestep):
            uh, ch = hidden_states.chunk(2)
            return (torch.cat([den(uh, t, cond=False)[0], den(ch, t)[0]]),)

    p = pipe(two_calls=False)
    p.transformer = Batched()
    probe = SpatialGuidance(mask, inside=9.0, outside=1.5)
    probe.attach(p, None, 1, {"height": 64, "width": 64})
    u, c = p.transformer(hidden_states=torch.cat([x, x]), timestep=t)[0].chunk(2)
    probe.detach()
    assert probe.applied == 1 and torch.allclose(u + 3.0 * (c - u), want, atol=1e-5)


def test_branches_say_when_spatial_guidance_does_nothing(client, tiny_flux3):
    r = client.post(
        "/api/v1/lab/explore/branches",
        json={
            "base_request": {**BASE, "model_id": tiny_flux3, "guidance_scale": 1.0},
            "mask_base64": _left(64),
            "step": 2,
            "guidance_inside": 9,
            "branches": [{"kind": "seed"}],
        },
    )
    assert r.status_code == 200, r.text
    assert "Spatial guidance did nothing" in (r.json()["feature_note"] or "")


def test_branches_with_spatial_guidance(client, tiny_sd):
    r = client.post(
        "/api/v1/lab/explore/branches",
        json={
            "base_request": {**BASE, "model_id": tiny_sd},
            "mask_base64": _left(64),
            "step": 2,
            "guidance_inside": 9,
            "guidance_outside": 2,
            "branches": [{"kind": "seed"}],
        },
    )
    assert r.status_code == 200, r.text
    op = r.json()["branches"][0]["op"]
    assert op["guidance_inside"] == 9 and op["guidance_outside"] == 2
    assert "Spatial guidance" not in (r.json()["feature_note"] or "")


# --------------------------------------------------------------------------- depth models
def test_da3_folders_are_recognised(tmp_path):
    import json

    from gradient.ai.lab.depth import da3_arch

    def folder(name, config=None):
        d = tmp_path / name
        d.mkdir()
        if config is not None:
            (d / "config.json").write_text(json.dumps(config))
        return d

    assert da3_arch(folder("small", {"model_name": "da3-small"})) == "da3-small"
    assert da3_arch(folder("DA3MONO-LARGE", {})) == "da3mono-large"
    assert da3_arch(folder("DA3-BASE-1.1")) == "da3-base"
    assert da3_arch(folder("v2", {"model_type": "depth_anything"})) is None  # transformers
    assert da3_arch(folder("dinov2-small", {"hidden_size": 384})) is None


def test_da3_input_size_and_nearness():
    from gradient.ai.lab.depth import da3_nearness, da3_size, strip_wrapper

    assert da3_size(1000, 500) == (504, 252)
    assert all(v % 14 == 0 for v in da3_size(640, 427))
    assert strip_wrapper({"model.head.w": 1, "x": 2}) == {"head.w": 1, "x": 2}

    class FakeDA3:  # the backbone/head interface of the vendored network
        def backbone(self, x, cam_token, export_feat_layers, ref_view_strategy):
            assert x.ndim == 5 and x.shape[1] == 1  # (batch, views, 3, H, W)
            return [x], None

        def head(self, feats, h, w, patch_start_idx):
            depth = torch.linspace(1, 10, w).repeat(h, 1)[None, None]  # far to the right
            sky = torch.zeros(1, 1, h, w)
            sky[..., : h // 5, :] = 1  # the top fifth is sky
            return {"depth": depth, "sky": sky}

    img = Image.new("RGB", (200, 100), (120, 140, 160))
    near = da3_nearness(FakeDA3(), img)
    assert near.shape == (100, 200)
    assert near[60, 10] > near[60, 100] > near[60, 190]  # inverse depth: left is near
    assert near[5, 10] < 1e-3 and near[5, 10] <= near[60, 190]  # sky: the farthest


def test_refocus_with_depth_anything_3(client, tiny_da3):
    """The vendored DA3 network through GRADIENT's loader and the Refocus endpoint."""
    assert tiny_da3 in client.get("/api/v1/lab/depth-models").json()
    r = client.post(
        "/api/v1/lab/fix/refocus",
        json={
            "image_base64": _png(_checks()),
            "mask_base64": _left(),
            "depth_model": tiny_da3,
            "aperture": 16,
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["depth_model"] == tiny_da3 and out["note"] is None
    depth_map = _img(out["depth_base64"])[..., 0]
    assert depth_map.shape == (96, 96) and depth_map.max() > depth_map.min()
