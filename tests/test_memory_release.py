# tests/test_memory_release.py
"""Switching models frees the previous one: nothing GRADIENT keeps (the Explorer's paths, its
word vocabularies, previews) holds on to its weights, so its VRAM and its RAM (offloaded
weights) are given back."""

import gc
import weakref


def test_switching_models_frees_the_previous_one(client, tiny_sd, tiny_flux3):
    from gradient.ai.diffusion import loading

    assert loading.get_setting("performance.max_cached_pipelines", 1) == 1  # the default
    base = {"prompt": "a lighthouse", "width": 64, "height": 64, "num_inference_steps": 3}
    r = client.post(
        "/api/v1/lab/explore/start", json={"base_request": {**base, "model_id": tiny_sd}}
    )
    assert r.status_code == 200, r.text
    entry = next(e for e in loading.loaded_pipelines.values() if e.model_id == tiny_sd)
    unet = weakref.ref(entry.pipeline.unet)
    text = weakref.ref(entry.pipeline.text_encoder)
    del entry
    r = client.post(
        "/api/v1/generate/text-to-image", json={**base, "model_id": tiny_flux3, "seed": 1}
    )
    assert r.status_code == 200, r.text
    gc.collect()
    assert [e.model_id for e in loading.loaded_pipelines.values()] == [tiny_flux3]
    assert unet() is None and text() is None, gc.get_referrers(unet() or text())[:3]
