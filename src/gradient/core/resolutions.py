# src/gradient/core/resolutions.py
"""Recommended render sizes per model family: config/resolutions.yaml (GET /system/resolutions,
the size chips, and the size a redraw model works at)."""

import logging
import re

import yaml

from gradient.core.config import resolve_project_path

logger = logging.getLogger(__name__)


def read_resolutions() -> dict:
    """Recommended render sizes per model family (config/resolutions.yaml, read each time so
    edits show after a reload): {families: {id: {label, sizes, note}}, match: [...]}."""
    path = resolve_project_path("config/resolutions.yaml")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        logger.warning("Recommended sizes unreadable (%s): %s", path, e)
        return {"families": {}, "match": []}
    families: dict = {}
    raw = data.get("families") or {}
    for name, spec in raw.items():
        spec = spec or {}
        sizes, seen, like = spec.get("sizes"), {name}, spec.get("like")
        while sizes is None and like and like not in seen:  # follow `like` chains
            seen.add(like)
            sizes = (raw.get(like) or {}).get("sizes")
            like = (raw.get(like) or {}).get("like")
        clean = [
            [int(w), int(h)]
            for w, h in (sizes or [])
            if 64 <= int(w) <= 4096 and 64 <= int(h) <= 4096
        ]
        families[name] = {
            "label": spec.get("label", name),
            "sizes": clean,
            "note": spec.get("note"),
        }
    match = [
        {"pattern": str(m["pattern"]), "family": str(m["family"])}
        for m in data.get("match") or []
        if isinstance(m, dict) and m.get("pattern") and m.get("family") in families
    ]
    return {"families": families, "match": match}


def recommended_side(model_id: str, family: str | None) -> int | None:
    """The longer side of the family's first (main) size; the family from the name patterns
    when the model has none. None when nothing is known."""
    data = read_resolutions()
    families = data["families"]
    if family not in families:
        family = next(
            (m["family"] for m in data["match"] if re.search(m["pattern"], model_id, re.I)),
            None,
        )
    sizes = families.get(family, {}).get("sizes") if family else None
    return max(sizes[0]) if sizes else None
