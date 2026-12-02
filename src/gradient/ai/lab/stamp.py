# src/gradient/ai/lab/stamp.py
"""Settings inside every Lab image.

Each PNG a Lab tool returns gets the same text chunks as a gallery image (`grad_parameters`
JSON and the A1111 `parameters` summary) for the render it belongs to, plus what it is:

* `lab_tool`: the tool (taylor, attention, token_ablation, ...);
* `lab_map`: which image of the result (`magnitude_heatmap`, `maps.heatmap`, ...);
* `lab_item`: the list item it belongs to (the word, concept, step, quantization...);
* `lab_info`: the result's numbers (method, scales, timings);
* `lab_note`: how to read it, for the maps that need it.

So a map saved from the browser, downloaded, or kept in the gallery run's `maps/` folder
says where it came from, and dropping it on GRADIENT opens that tool with those settings.
"""

from __future__ import annotations

import base64
import binascii
import logging
from typing import Any

from pydantic import BaseModel

from gradient.gallery.metadata import PNG_SIGNATURE, add_png_texts, settings_texts

logger = logging.getLogger(__name__)

_RELATIVE = (
    "Colours are stretched between this map's own low and high values, so they are relative."
)

# (tool, map) -> how to read the image; map = key without _base64, nested keys dotted
NOTES: dict[tuple[str, str], str] = {
    ("taylor", "base_image"): "The render the tangent was measured on.",
    ("taylor", "tangent_png"): (
        "Signed ∂image/∂CFG per pixel and channel, stored as 128 + 127 · tangent / tangent_scale "
        "(tangent_scale in lab_info)."
    ),
    ("taylor", "magnitude_heatmap"): (
        "|∂image/∂CFG| per pixel (mean over RGB): bright = changes most when the guidance scale "
        "changes. Colours are stretched between this map's 1st and 99.5th percentiles, so they "
        "are relative; mean_abs_tangent in lab_info is the absolute amount. A first-order "
        "measure at this CFG: it holds for small changes."
    ),
    ("attention", "maps.heatmap"): f"Cross-attention between the image and this word. {_RELATIVE}",
    ("attention", "maps.overlay"): "The attention map of this word blended over the image.",
    ("concept_attention", "concepts.heatmap"): (
        f"ConceptAttention: how strongly each patch matches this concept. {_RELATIVE}"
    ),
    ("concept_attention", "concepts.overlay"): "The concept map blended over the image.",
    ("concept_attention", "segmentation"): "Each patch tinted by its strongest concept.",
    ("token_ablation", "base_image"): "The render with the full prompt.",
    ("token_ablation", "results.heatmap"): (
        "Where removing this word changed the image: DINO patch distance between the renders "
        f"with and without it (same seed). {_RELATIVE}"
    ),
    ("token_ablation", "results.overlay"): "The word's effect map blended over the image.",
    ("token_ablation", "results.ablated_image"): "The render without this word (same seed).",
    ("quantization", "image"): "One row per precision, one column per seed.",
    ("quantization", "variants.strip"): "Per seed: reference | quantized | difference (×8).",
    (
        "explore_start",
        "frames.image",
    ): "What the model predicted the final image to be at this step.",
    ("explore_start", "frames.still_changing"): (
        "Where that prediction still changes before the end: bright = not settled yet at this step."
    ),
    ("explore_map", "image"): "One row per step: the branches started there.",
    ("explore_map", "points.heatmap"): "Where the branches started at this step differed.",
    ("explore_tokens", "words.overlay"): "Where this word acts in the region, over the image.",
    ("style_check", "image"): "Contact sheet: the unstyled row, then each style.",
    ("explore_start", "settle_map"): (
        "Settle-time map: the step after which each place stops changing, as a share of the run "
        "(dark = settled early, bright = late). Absolute scale: comparable between runs."
    ),
    ("explore_start", "settle_overlay"): "The settle-time map over the image.",
    ("sensitivity", "renders.image"): "One render of the sweep (its value in lab_item).",
    ("sensitivity", "pairs.map"): (
        "Where the image changed between two values of the sweep, per unit of the parameter "
        "(low and high in lab_item). One colour scale for the whole sweep, so maps compare."
    ),
    ("variance_map", "points.map"): (
        "Per-pixel standard deviation across renders branched with new noise from this step "
        "(step 0: new seeds). Bright = left to chance, dark = fixed. One scale for all steps."
    ),
    ("variance_map", "points.overlay"): "The spread map over the image.",
    ("variance_map", "points.feature_map"): "Where the content differs (DINO patches).",
    ("variance_map", "points.mean_image"): "The average of the image and its branches.",
    ("guidance_map", "map"): (
        "Total push of classifier-free guidance on the predicted image over the run: "
        "Σ σ·w·|conditional − unconditional|. Bright = where the prompt pulls the image away "
        f"from the unconditional one. {_RELATIVE}"
    ),
    ("guidance_map", "overlay"): "The guidance map over the image.",
    ("guidance_map", "phases.map"): (
        "Mean |conditional − unconditional| in this phase of the run (early, middle, late); "
        "one scale for the three phases."
    ),
}

_ITEM_KEYS_SKIP = {"parameters"}


def _scalars(d: dict[str, Any], limit: int = 300) -> dict[str, Any]:
    return {
        k: v
        for k, v in d.items()
        if not k.endswith("_base64")
        and isinstance(v, (int, float, bool, str))
        and (not isinstance(v, str) or len(v) <= limit)
    }


def _stamp(b64: str, params: dict[str, Any]) -> str:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        return b64
    if not raw.startswith(PNG_SIGNATURE):
        return b64  # WEBP thumbnails, JPEGs: left as they are
    return base64.b64encode(add_png_texts(raw, settings_texts(params))).decode("ascii")


def stamp_result(tool: str, request: Any, response: Any) -> Any:
    """The response with settings and map info inside each of its PNGs (same type)."""
    try:
        data = response.model_dump() if isinstance(response, BaseModel) else dict(response)
        req = request.model_dump() if isinstance(request, BaseModel) else dict(request)
    except Exception:
        return response
    base = dict(req.get("base_request") or {})
    if isinstance(data.get("seed"), int):
        base["seed"] = data["seed"]
    info = _scalars(data)

    def walk(node: Any, path: str, own: dict[str, Any], item: dict[str, Any], is_item: bool):
        if isinstance(node, list):
            return [walk(v, path, own, item, True) for v in node]
        if not isinstance(node, dict):
            return node
        if is_item:  # a list item: its own settings (if it has them) and labels
            params = node.get("parameters")
            own = {**own, **params} if isinstance(params, dict) else own
            labels = {k: v for k, v in _scalars(node, 200).items() if k not in _ITEM_KEYS_SKIP}
            item = {**item, **labels}
        out = {}
        for k, v in node.items():
            if k.endswith("_base64") and isinstance(v, (str, list)):
                stem = k.removesuffix("_base64")
                name = f"{path}.{stem}" if path else stem
                meta = {**own, "lab_tool": tool, "lab_map": name}
                if item:
                    meta["lab_item"] = item
                if info:
                    meta["lab_info"] = info
                if note := NOTES.get((tool, name)):
                    meta["lab_note"] = note
                if isinstance(v, str):
                    out[k] = _stamp(v, meta)
                else:
                    out[k] = [_stamp(x, meta) if isinstance(x, str) else x for x in v]
            elif isinstance(v, (dict, list)) and k not in _ITEM_KEYS_SKIP:
                out[k] = walk(v, f"{path}.{k}" if path else k, own, item, False)
            else:
                out[k] = v
        return out

    try:
        stamped = walk(data, "", base, {}, False)
        if isinstance(response, BaseModel):
            return type(response).model_validate(stamped)
        return stamped
    except Exception as e:  # the result matters more than its labels
        logger.warning("Could not label the %s images: %s", tool, e)
        return response
