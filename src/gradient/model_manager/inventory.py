# src/gradient/model_manager/inventory.py
"""Discover, describe and delete locally installed models."""

import json
import logging
import shutil
from pathlib import Path

from gradient.core.config import get_model_subdir_name
from gradient.core.families import family_from_class
from gradient.core.model_locations import Location, type_dirs

from . import manifest
from .schemas import GenerationDefaults, LocalModel, ModelType

logger = logging.getLogger(__name__)

WEIGHT_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft"}


def _is_hidden(path: Path) -> bool:
    return path.name.startswith(".")


def dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        # skip huggingface_hub's local metadata cache
        if ".cache" in p.parts:
            continue
        if p.is_file():
            total += p.stat().st_size
    return total


def _classify(item: Path, model_type: str) -> str | None:
    """Return the format of a candidate entry, or None if it is not a model."""
    if _is_hidden(item):
        return None
    if item.is_file():
        if item.suffix.lower() not in WEIGHT_SUFFIXES:
            return None
        if model_type == "diffusers":
            return None  # diffusers folder only holds directories
        if item.suffix.lower() == ".gguf":
            return "gguf"
        return "single_file"
    if item.is_dir():
        if model_type == "diffusers" and (
            (item / "model_index.json").is_file() or (item / "modular_model_index.json").is_file()
        ):
            return "diffusers"
        if model_type == "lora" and (item / "adapter_config.json").is_file():
            return "peft"
        if model_type == "lora" and any(item.glob("*.safetensors")):
            return "directory"
        if model_type in ("vae", "controlnet") and (item / "config.json").is_file():
            return "diffusers"
        if model_type == "vision" and (item / "config.json").is_file():
            return "directory"
        if model_type == "vision" and (item / "model_index.json").is_file():
            return "diffusers"  # a vision pipeline (Marigold)
    return None


def iter_type_dirs(model_type: str) -> list[Path]:
    """Folders holding models of a type, in every location and layout, in search order."""
    return [d for _, d in type_dirs(model_type)]


NESTED_DEPTH = 4  # sub-folder levels searched in ComfyUI / A1111 folders
_NESTED = Location(Path("."), layout="comfyui")  # walks a folder like another app's


def _model_dir(item: Path, model_type: str) -> bool:
    """In another app's layout, a folder is a model only with its own config (a diffusers or
    PEFT folder); otherwise it is a folder of models."""
    fmt = _classify(item, model_type)
    return fmt is not None and not (fmt == "directory" and model_type == "lora")


def _candidates(loc: Location, type_dir: Path, model_type: str) -> list[tuple[str, Path]]:
    """(name, path) of the entries to classify: the folder's children, and the weight files in
    its sub-folders too (named by their relative path): in other apps' layouts every folder
    that isn't a model, in GRADIENT's those that aren't (a GGUF put in checkpoints/flux3/)."""
    try:
        children = sorted(type_dir.iterdir())
    except OSError as e:
        logger.error("Cannot scan %s: %s", type_dir, e)
        return []
    if not loc.nested:
        out = [(c.name, c) for c in children]
        for c in children:
            if c.is_dir() and not _is_hidden(c) and _classify(c, model_type) is None:
                out += [(f"{c.name}/{n}", i) for n, i in _candidates(_NESTED, c, model_type)]
        return sorted(out)
    out: list[tuple[str, Path]] = []
    stack = [(type_dir, children, 0)]
    while stack:
        folder, items, depth = stack.pop()
        for item in items:
            if _is_hidden(item):
                continue
            if item.is_file():
                if item.suffix.lower() in WEIGHT_SUFFIXES:
                    out.append((item.relative_to(type_dir).as_posix(), item))
            elif item.is_dir():
                if _model_dir(item, model_type):
                    out.append((item.relative_to(type_dir).as_posix(), item))
                elif depth < NESTED_DEPTH and model_type != "diffusers":
                    try:
                        stack.append((item, sorted(item.iterdir()), depth + 1))
                    except OSError:
                        continue
    return sorted(out)


def path_for_key(key: str) -> Path | None:
    """A manifest key (<sub-folder>/<name>) in the first GRADIENT-layout location that has it."""
    from gradient.core.model_locations import locations

    for loc in locations():
        if loc.layout == "gradient" and (loc.path / key).exists():
            return loc.path / key
    return None


def manifest_key(model_type: str, name: str) -> str:
    return f"{get_model_subdir_name(model_type)}/{name}"


def _pipeline_info(folder: Path) -> dict[str, str]:
    """Pipeline class and family from a diffusers folder's model_index.json (models added by hand)."""
    try:
        cls = json.loads((folder / "model_index.json").read_text(encoding="utf-8")).get(
            "_class_name"
        )
    except (OSError, ValueError):
        cls = None
    if cls is None and (folder / "modular_model_index.json").is_file():
        from gradient.ai.diffusion.flux3 import pipeline_class_name, read_index

        cls = pipeline_class_name(read_index(folder), folder)  # FLUX.3's modular checkpoints
    if cls is None:
        return {}
    if not isinstance(cls, str):
        return {}
    info = {"pipeline": cls}
    family = family_from_class(cls)
    if family:
        info["family"] = family
    return info


def _vision_info(folder: Path) -> dict[str, str]:
    """Family (dinov2, clip, siglip...) of a vision model added by hand, from its config.json."""
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    info = {}
    if isinstance(config.get("model_type"), str):
        info["family"] = config["model_type"].removesuffix("_vit")  # dinov3_vit -> dinov3
    archs = config.get("architectures")
    if isinstance(archs, list) and archs and isinstance(archs[0], str):
        info["pipeline"] = archs[0]
    return info


def list_local_models(model_type: ModelType, with_sizes: bool = True) -> list[LocalModel]:
    entries = manifest.all_entries()
    found: dict[str, LocalModel] = {}
    for loc, type_dir in type_dirs(model_type):
        if not type_dir.is_dir():
            continue
        for name, item in _candidates(loc, type_dir, model_type):
            fmt = _classify(item, model_type)
            if fmt is None or name in found:
                continue  # the first location wins on name clashes
            meta = entries.get(manifest_key(model_type, name)) or {}
            if fmt == "diffusers" and not meta.get("pipeline"):
                meta = {**meta, **_pipeline_info(item)}
            elif model_type == "vision" and item.is_dir() and not meta.get("family"):
                meta = {**_vision_info(item), **meta}
            defaults = meta.get("defaults")
            found[name] = LocalModel(
                name=name,
                type=model_type,
                format=fmt,  # type: ignore[arg-type]
                path=str(item),
                size_bytes=dir_size(item) if with_sizes else 0,
                family=meta.get("family"),
                pipeline=meta.get("pipeline"),
                source={
                    k: meta[k]
                    for k in ("repo_id", "revision", "url", "catalog_id", "license")
                    if meta.get(k)
                }
                or None,
                defaults=GenerationDefaults.model_validate(defaults) if defaults else None,
            )
    return list(found.values())


def list_model_names(model_type: ModelType) -> list[str]:
    return [m.name for m in list_local_models(model_type, with_sizes=False)]


def find_model_path(model_id_or_partial_path: str, model_type: str) -> Path | None:
    """Resolve a model name to a path: absolute path, or name inside a configured type folder."""
    candidate = Path(model_id_or_partial_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve() if candidate.exists() else None
    if ".." in candidate.parts:
        return None
    for type_dir in iter_type_dirs(model_type):
        path = (type_dir / candidate).resolve()
        if path.exists() and path.is_relative_to(type_dir.resolve()):
            return path
    return None


def get_manifest_meta(model_type: str, name: str) -> dict:
    return manifest.get_entry(manifest_key(model_type, name)) or {}


def delete_local_model(model_type: ModelType, name: str) -> Path:
    """Delete a model folder/file inside a configured models dir (a name may hold sub-folders,
    as listed: flux3/x.gguf). Returns the deleted path."""
    parts = name.split("/") if name and "\\" not in name else []
    if not parts or any(not p or p in (".", "..") or p.startswith(".") for p in parts):
        raise ValueError(f"Invalid model name: {name!r}")
    for loc, type_dir in type_dirs(model_type):
        path = type_dir / name
        if not path.exists():
            continue
        if loc.layout != "gradient":
            raise ValueError(
                f"{name} is in a {loc.layout} folder ({loc.path}): delete it in that app"
            )
        resolved = path.resolve()
        if not resolved.is_relative_to(type_dir.resolve()):
            raise ValueError("Refusing to delete outside the models directory")
        if resolved.is_dir():
            shutil.rmtree(resolved)
        else:
            resolved.unlink()
        manifest.remove_entry(manifest_key(model_type, name))
        logger.info("Deleted local model %s", resolved)
        return resolved
    raise FileNotFoundError(f"{model_type} model {name!r} not found")
