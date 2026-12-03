# src/gradient/model_manager/manifest.py
"""A small JSON manifest that records where downloaded models came from.

Stored at <first models search dir>/manifest.json and keyed by
"<type subdir>/<name>" (e.g. "diffusers/stable-diffusion-xl-base-1.0").
It lets the UI show source/licence/family info and recommended defaults.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_lock = threading.Lock()


def manifest_path() -> Path:
    """The manifest new entries go to: in the download folder."""
    from gradient.core.model_locations import download_base

    base = download_base()
    base.mkdir(parents=True, exist_ok=True)
    return base / "manifest.json"


def _paths() -> list[Path]:
    """Every GRADIENT-layout location's manifest, the download folder's first."""
    from gradient.core.model_locations import locations

    first = manifest_path()
    rest = [
        loc.path / "manifest.json"
        for loc in locations()
        if loc.layout == "gradient" and loc.path / "manifest.json" != first
    ]
    return [first, *rest]


def _read(path: Path | None = None) -> dict[str, Any]:
    path = path or manifest_path()
    if not path.is_file():
        return {"version": 1, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("entries", {})
        return data
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Could not read model manifest %s: %s", path, e)
        return {"version": 1, "entries": {}}


def _write(data: dict[str, Any], path: Path | None = None) -> None:
    path = path or manifest_path()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def all_entries() -> dict[str, dict[str, Any]]:
    """All locations' entries; on a clash the download folder's (then the earlier) wins."""
    with _lock:
        merged: dict[str, dict[str, Any]] = {}
        for path in reversed(_paths()):
            if path.is_file():
                merged.update(_read(path)["entries"])
        return merged


def get_entry(key: str) -> dict[str, Any] | None:
    return all_entries().get(key)


def set_entry(key: str, meta: dict[str, Any], base: Path | None = None) -> None:
    """Record an entry in the download folder's manifest (or in that of the folder `base`)."""
    path = base / "manifest.json" if base is not None else None
    with _lock:
        data = _read(path)
        data["entries"][key] = meta
        _write(data, path)


def remove_entry(key: str) -> None:
    with _lock:
        for path in _paths():
            if not path.is_file():
                continue
            data = _read(path)
            if data["entries"].pop(key, None) is not None:
                _write(data, path)


def find_by_catalog_id(catalog_id: str) -> tuple[str, dict[str, Any]] | None:
    for key, meta in all_entries().items():
        if meta.get("catalog_id") == catalog_id:
            return key, meta
    return None
