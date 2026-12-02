# src/gradient/core/model_locations.py
"""Where models are: several folders, on any drive, each in a layout.

A location is a folder with model sub-folders in one of these layouts:
- gradient: GRADIENT's own (diffusers/, checkpoints/, lora/, vae/, ... as in settings),
- comfyui:  a ComfyUI `models` folder (checkpoints/, diffusion_models/, unet/, loras/, vae/, ...),
- a1111:    an A1111 / Forge / SD.Next `models` folder (Stable-diffusion/, Lora/, VAE/, ...;
            embeddings/ next to it).
Files in sub-folders of a ComfyUI or A1111 location are found too (names like `flux/x.safetensors`).

The list comes from, in order: GRADIENT_MODEL_DIR, the settings (paths.models.search_dirs: a
path or {path, layout}), and the folders added in the Models tab (<data>/model_locations.json).
New downloads go to `download_dir` (Models tab, else paths.models.download_dir), else to the first
GRADIENT-layout location. Name clashes: the first location wins.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

LAYOUTS = ("gradient", "comfyui", "a1111")

#: sub-folders per model type in other apps' layouts (GRADIENT's come from the settings)
FOREIGN: dict[str, dict[str, list[str]]] = {
    "comfyui": {
        "diffusers": ["diffusers"],
        "checkpoints": ["checkpoints", "diffusion_models", "unet"],
        "vae": ["vae"],
        "lora": ["loras"],
        "controlnet": ["controlnet"],
        "embeddings": ["embeddings"],
        "llm": ["LLM", "llm"],
        "vision": [],
        "pbr": [],
    },
    "a1111": {
        "diffusers": [],
        "checkpoints": ["Stable-diffusion", "diffusion_models", "unet"],
        "vae": ["VAE"],
        "lora": ["Lora", "LyCORIS"],
        "controlnet": ["ControlNet"],
        "embeddings": ["../embeddings", "embeddings"],
        "llm": [],
        "vision": [],
        "pbr": [],
    },
}


@dataclass(frozen=True)
class Location:
    path: Path
    layout: str = "gradient"
    source: str = "settings"  # env, settings, models tab

    @property
    def nested(self) -> bool:
        """Other apps keep models in sub-folders: list those files too."""
        return self.layout != "gradient"


def ui_file() -> Path:
    from gradient.core.config import get_data_dir

    return get_data_dir() / "model_locations.json"


def read_ui() -> dict:
    path = ui_file()
    if not path.is_file():
        return {"locations": [], "download_dir": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("Could not read %s: %s", path, e)
        return {"locations": [], "download_dir": None}
    data.setdefault("locations", [])
    data.setdefault("download_dir", None)
    return data


def write_ui(locations: list[dict], download_dir: str | None) -> None:
    path = ui_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"locations": locations, "download_dir": download_dir}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def detect_layout(path: Path) -> str:
    """Guess a folder's layout from the sub-folders it has."""
    try:
        names = {p.name.lower() for p in path.iterdir() if p.is_dir()}
    except OSError:
        return "gradient"
    if "stable-diffusion" in names:
        return "a1111"
    if {"diffusion_models", "unet", "loras", "text_encoders", "clip"} & names:
        return "comfyui"
    if "checkpoints" in names and "loras" in names:
        return "comfyui"
    return "gradient"


def _entry(raw, source: str) -> Location | None:
    from gradient.core.config import resolve_project_path

    if isinstance(raw, str | os.PathLike):
        path, layout = raw, "gradient"
    elif isinstance(raw, dict) and raw.get("path"):
        path, layout = raw["path"], str(raw.get("layout") or "gradient")
    else:
        return None
    p = resolve_project_path(path)
    if layout == "auto":
        layout = detect_layout(p)
    if layout not in LAYOUTS:
        logger.warning("Unknown model folder layout %r for %s; using gradient", layout, p)
        layout = "gradient"
    return Location(p, layout, source)


def locations() -> list[Location]:
    """All model locations, in search order, without duplicates."""
    from gradient.core.config import get_setting

    raw: list[tuple[object, str]] = []
    env = os.getenv("GRADIENT_MODEL_DIR")
    if env:
        raw.append((env, "env"))
    for d in get_setting("paths.models.search_dirs", ["./data/models"]) or []:
        if env and d == env:
            continue  # the settings loader may have prepended it already
        raw.append((d, "settings"))
    for d in read_ui()["locations"]:
        raw.append((d, "models tab"))
    out: list[Location] = []
    seen: set[Path] = set()
    for item, source in raw:
        loc = _entry(item, source)
        if loc and loc.path not in seen:
            seen.add(loc.path)
            out.append(loc)
    if not out:
        out.append(_entry("./data/models", "settings"))  # type: ignore[arg-type]
    return out


def download_base() -> Path:
    """Where new downloads go: the chosen folder, else the first GRADIENT-layout location."""
    from gradient.core.config import get_setting, resolve_project_path

    chosen = read_ui().get("download_dir") or get_setting("paths.models.download_dir")
    if chosen:
        return resolve_project_path(chosen)
    for loc in locations():
        if loc.layout == "gradient":
            return loc.path
    return locations()[0].path


def subdirs(loc: Location, model_type: str) -> list[Path]:
    from gradient.core.config import get_model_subdir_name

    if loc.layout == "gradient":
        return [loc.path / get_model_subdir_name(model_type)]
    return [(loc.path / s) for s in FOREIGN[loc.layout].get(model_type, [])]


def type_dirs(model_type: str) -> list[tuple[Location, Path]]:
    """(location, folder) pairs holding models of a type, in search order."""
    out = []
    for loc in locations():
        for d in subdirs(loc, model_type):
            out.append((loc, d))
    return out
