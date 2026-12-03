# src/gradient/ai/release.py
"""Free models and caches (the Memory panel's Unload, and before an experiment run).

Unloading drops GRADIENT's references, collects them and empties the GPU allocator's cache;
on Linux it also hands the freed host memory back to the system (glibc keeps it otherwise),
which matters for offloaded weights: they live in RAM."""

from __future__ import annotations

import gc
from collections.abc import Iterable
from typing import Any

TARGETS = ("diffusion", "vision", "llm", "caches")


def trim_host_memory() -> None:
    """Give freed RAM back to the system (glibc malloc_trim; elsewhere the allocator does)."""
    import sys

    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _collect() -> None:
    from gradient.core.device import empty_cache

    gc.collect()
    empty_cache()
    trim_host_memory()


async def release(
    targets: Iterable[str] = ("diffusion", "vision", "llm"), keep_models: Iterable[str] = ()
) -> dict[str, Any]:
    """Unload what `targets` name (diffusion: image models but those in `keep_models`;
    vision: DINO/CLIP/SigLIP, depth, detectors, Describe, Marigold, PBR networks; llm;
    caches: Explorer paths, word vocabularies, tokenizers). Waits for the running GPU job."""
    from gradient.ai.diffusion import loading
    from gradient.ai.lab import embed, explorer, features
    from gradient.ai.pbr import maps as pbr_maps
    from gradient.core.scheduling import run_gpu_task

    targets = set(targets)
    keep = set(keep_models)
    freed: dict[str, Any] = {}
    if "diffusion" in targets:
        drop = sorted({e.model_id for e in loading.loaded_pipelines.values()} - keep)

        def drop_pipelines() -> None:
            for model_id in drop:
                loading.unload_model(model_id)

        freed["diffusion"] = drop
        if drop:
            await run_gpu_task(drop_pipelines)
            explorer.clear_vocabularies()  # built from the unloaded text encoders
    if "vision" in targets:

        def drop_vision() -> list[str]:
            from gradient.ai import describe, upsample
            from gradient.ai.lab import depth, detect
            from gradient.ai.pbr import marigold

            return (
                features.unload_feature_models()
                + embed.unload_clip_models()
                + pbr_maps.unload_nets()
                + depth.unload_depth_models()
                + detect.unload_detectors()
                + describe.unload_local()
                + upsample.unload()
                + marigold.unload()
            )

        freed["vision"] = await run_gpu_task(drop_vision)
    if "llm" in targets:
        from gradient.ai.llm.loading import loaded_llms, unload_llm

        freed["llm"] = list(loaded_llms)
        for key in list(loaded_llms):
            await unload_llm(key)
    if "caches" in targets:
        from gradient.ai.diffusion import prompt_syntax

        freed["caches"] = {
            "explorer_paths": len(explorer._cache),
            "word_vocabularies": explorer.clear_vocabularies(),
            "prompt_tokenizers": len(prompt_syntax._tokenizers),
        }
        explorer.clear_cache()
        prompt_syntax._tokenizers.clear()
    await run_gpu_task(_collect)
    return freed
