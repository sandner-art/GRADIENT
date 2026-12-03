# src/gradient/api/endpoints/models.py
"""Model manager API: catalog, local inventory, downloads."""

import asyncio
import logging
import os
import shutil
from typing import Literal

from fastapi import APIRouter, Body, HTTPException, Path, Query
from pydantic import BaseModel, Field

from gradient.ai.diffusion import loading
from gradient.core.config import get_setting
from gradient.core.scheduling import run_gpu_task
from gradient.model_manager import inventory, manifest
from gradient.model_manager.catalog import load_catalog
from gradient.model_manager.downloader import download_manager
from gradient.model_manager.schemas import CatalogEntryView, DownloadRequest, LocalModel, ModelType

logger = logging.getLogger(__name__)
router = APIRouter()

_TYPES: tuple[ModelType, ...] = (
    "diffusers",
    "checkpoints",
    "vae",
    "lora",
    "controlnet",
    "embeddings",
    "llm",
    "vision",
)


@router.get(
    "/models/catalog", response_model=list[CatalogEntryView], summary="Curated downloadable models"
)
async def get_catalog(
    type: ModelType | None = Query(None, description="Filter by model type"),
    include_tests: bool = Query(False, description="Include tiny test models"),
):
    installed: dict[str, str] = {}  # catalog id -> manifest key of the full download
    for_gguf: dict[str, str] = {}  # ... of its For GGUF copy (no denoiser weights)
    for key, meta in manifest.all_entries().items():
        if meta.get("catalog_id"):
            target = for_gguf if meta.get("denoiser_weights") is False else installed
            target[meta["catalog_id"]] = key
    views = []
    for entry in load_catalog():
        if type and entry.type != type:
            continue
        if "test" in entry.tags and not include_tests:
            continue
        key = installed.get(entry.id)
        path = inventory.path_for_key(key) if key else None
        exists = bool(path and path.exists())
        lean = inventory.path_for_key(for_gguf[entry.id]) if entry.id in for_gguf else None
        views.append(
            CatalogEntryView(
                **entry.model_dump(),
                installed=exists,
                installed_path=str(path) if exists else None,
                installed_for_gguf=bool(lean and lean.exists()),
            )
        )
    return views


@router.get(
    "/models/local",
    response_model=list[LocalModel],
    summary="Installed models with size and source",
)
async def get_local_models(type: ModelType | None = Query(None)):
    types = [type] if type else list(_TYPES)
    result: list[LocalModel] = []
    for t in types:
        result.extend(inventory.list_local_models(t))
    return result


@router.delete("/models/local/{model_type}/{name:path}", summary="Delete an installed model")
async def delete_local_model(model_type: ModelType = Path(...), name: str = Path(...)):
    if model_type in ("diffusers", "checkpoints"):
        await run_gpu_task(loading.unload_model, name)
    try:
        path = inventory.delete_local_model(model_type, name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"deleted": str(path)}


class MoveIn(BaseModel):
    model_type: ModelType
    name: str = Field(..., description="the model's name as listed (sub-folders included)")
    to: str = Field(..., description="a GRADIENT-layout model folder (GET /models/locations)")


@router.post("/models/move", summary="Move an installed model to another model folder")
async def move_local_model(body: MoveIn):
    """Starts a job in the downloads list (progress, cancel): a rename on the same drive, else
    a copy, then the original is deleted. Loaded image models are unloaded first."""
    from gradient.model_manager.mover import start_move

    try:
        job = await start_move(body.model_type, body.name, body.to)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (ValueError, OSError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return job.model_dump_api()


@router.get("/models/storage", summary="Model folders, disk usage and token status")
async def get_storage():
    from gradient.core.model_locations import download_base, locations

    dirs = []
    for loc in locations():
        d = loc.path
        info = {"path": str(d), "exists": d.exists(), "layout": loc.layout, "source": loc.source}
        if d.exists():
            usage = shutil.disk_usage(d)
            info.update(
                free_gb=round(usage.free / 1024**3, 1), total_gb=round(usage.total / 1024**3, 1)
            )
        dirs.append(info)
    hf_token = bool(_configured_token()[0])
    return {
        "search_dirs": dirs,
        "download_dir": str(download_base()),
        "hf_token_configured": hf_token,
        "civitai_token_configured": bool(
            os.environ.get("CIVITAI_TOKEN") or get_setting("downloads.civitai_token")
        ),
    }


@router.post("/models/downloads", status_code=202, summary="Start a model download")
async def start_download(request: DownloadRequest = Body(...)):
    try:
        job = await download_manager.submit(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return job.model_dump_api()


@router.get("/models/downloads", summary="Download jobs (newest first)")
async def list_downloads():
    return [j.model_dump_api() for j in download_manager.list_jobs()]


@router.get("/models/downloads/{job_id}")
async def get_download(job_id: str):
    job = download_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown download job")
    return job.model_dump_api()


@router.delete(
    "/models/downloads/{job_id}",
    summary="Cancel a running download (partial files are kept for resume)",
)
async def cancel_download(job_id: str):
    try:
        job = await download_manager.cancel(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown download job") from None
    return job.model_dump_api()


@router.post("/models/downloads/clear", summary="Forget finished/failed/cancelled jobs")
async def clear_downloads():
    return {"cleared": download_manager.clear_finished()}


# ------------------------------------------------------------------ model locations
class LocationIn(BaseModel):
    path: str = Field(..., min_length=1, max_length=1000)
    layout: Literal["gradient", "comfyui", "a1111", "auto"] = "auto"


class LocationsIn(BaseModel):
    locations: list[LocationIn] = Field(
        default_factory=list, description="The folders added here (the settings' stay)"
    )
    download_dir: str | None = Field(
        default=None, description="Where downloads go: one of the GRADIENT-layout folders"
    )


def _locations_view() -> dict:
    from gradient.core.model_locations import download_base, locations

    base = download_base()
    out = []
    for loc in locations():
        info = {
            "path": str(loc.path),
            "layout": loc.layout,
            "source": loc.source,
            "exists": loc.path.is_dir(),
            "downloads": loc.path == base,
        }
        if info["exists"]:
            usage = shutil.disk_usage(loc.path)
            info["free_gb"] = round(usage.free / 1024**3, 1)
        out.append(info)
    return {"locations": out, "download_dir": str(base)}


@router.get("/models/locations", summary="Model folders: where models are and where downloads go")
async def get_locations():
    return await asyncio.to_thread(_locations_view)


@router.put("/models/locations", summary="Set the model folders added in the Models tab")
async def put_locations(body: LocationsIn):
    """Folders on any drive, each in a layout: gradient (GRADIENT's own), comfyui (a ComfyUI
    `models` folder) or a1111 (A1111 / Forge `models`); auto detects it. Folders from the
    settings file and GRADIENT_MODEL_DIR stay. `download_dir` must be a GRADIENT-layout folder;
    it is created if missing."""
    from gradient.core.config import resolve_project_path
    from gradient.core.model_locations import detect_layout, locations, write_ui

    saved = []
    for item in body.locations:
        path = resolve_project_path(item.path)
        if not path.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a folder: {path}")
        layout = detect_layout(path) if item.layout == "auto" else item.layout
        saved.append({"path": str(path), "layout": layout})
    download = None
    if body.download_dir:
        download = resolve_project_path(body.download_dir)
        known = {x["path"]: x["layout"] for x in saved}
        known.update(
            {str(loc.path): loc.layout for loc in locations() if loc.source != "models tab"}
        )
        if known.get(str(download)) != "gradient":
            raise HTTPException(
                status_code=400,
                detail="Downloads go to one of the listed folders in GRADIENT's layout",
            )
        download.mkdir(parents=True, exist_ok=True)
    write_ui(saved, str(download) if download else None)
    return await asyncio.to_thread(_locations_view)


# ------------------------------------------------------------------ Hugging Face token
class TokenIn(BaseModel):
    token: str | None = Field(default=None, max_length=400, description="None: the configured one")


class AccessIn(TokenIn):
    repo_id: str = Field(..., min_length=3, max_length=200)


def _configured_token() -> tuple[str | None, str | None]:
    """The token downloads use and where it comes from, in the order they are tried."""
    if token := get_setting("downloads.hf_token"):
        return token, "config/config.yaml (downloads.hf_token)"
    if token := os.environ.get("HF_TOKEN"):
        return token, "the HF_TOKEN environment variable"
    try:
        from huggingface_hub import get_token

        if token := get_token():
            return token, "hf auth login"
    except Exception:
        pass
    return None, None


def _whoami(token: str) -> dict:
    from huggingface_hub import whoami

    try:
        info = whoami(token=token)
    except Exception as e:
        return {"user": None, "error": f"Hugging Face doesn't accept this token: {e}"}
    auth = (info.get("auth") or {}).get("accessToken") or {}
    return {
        "user": info.get("name"),
        "token_name": auth.get("displayName"),
        "role": auth.get("role"),  # read, write or fineGrained
        "error": None,
    }


@router.get("/models/hf-token", summary="The Hugging Face token: where it comes from, whose it is")
async def get_hf_token():
    token, source = _configured_token()
    if not token:
        return {"configured": False, "source": None, "user": None}
    who = await asyncio.to_thread(_whoami, token)
    return {"configured": True, "source": source, **who}


@router.post("/models/hf-token/check", summary="Can a token read a (gated) repository?")
async def check_hf_access(body: AccessIn):
    """Before a download: whose token it is and whether it can read the repo. A gated repo
    fails when its licence isn't accepted with that account, or a fine-grained token lacks
    'Read access to contents of all public gated repos you can access'."""
    token = (body.token or "").strip() or _configured_token()[0]
    if not token:
        return {
            "ok": False,
            "user": None,
            "reason": "no_token",
            "message": "No token: paste one above.",
        }

    def check() -> dict:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        who = _whoami(token)
        if who["error"]:
            return {"ok": False, "user": None, "reason": "invalid", "message": who["error"]}
        user = who["user"]
        try:
            auth_check(body.repo_id, token=token)
        except GatedRepoError:
            hint = (
                " This is a fine-grained token: it also needs 'Read access to contents of all "
                "public gated repos you can access' (edit it at huggingface.co/settings/tokens)."
                if who["role"] == "fineGrained"
                else ""
            )
            return {
                "ok": False,
                "user": user,
                "role": who["role"],
                "reason": "gated",
                "message": f"{user} has no access to {body.repo_id}: accept the licence on "
                f"huggingface.co/{body.repo_id} signed in as {user} (or wait while it is pending)."
                + hint,
            }
        except RepositoryNotFoundError:
            return {
                "ok": False,
                "user": user,
                "role": who["role"],
                "reason": "not_found",
                "message": f"{body.repo_id} doesn't exist or is private to another account.",
            }
        return {
            "ok": True,
            "user": user,
            "role": who["role"],
            "reason": None,
            "message": f"{user} can download {body.repo_id}.",
        }

    return await asyncio.to_thread(check)


@router.post("/models/hf-token", summary="Save a token (as `hf auth login` does)")
async def save_hf_token(body: TokenIn):
    """Stores the token in Hugging Face's own token file (replacing the saved one), so it is used
    from now on and by other Hugging Face tools. HF_TOKEN and downloads.hf_token still come first."""
    token = (body.token or "").strip()
    if not token:
        raise HTTPException(status_code=400, detail="No token given")
    who = await asyncio.to_thread(_whoami, token)
    if who["error"]:
        raise HTTPException(status_code=400, detail=who["error"])

    def save() -> None:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

    await asyncio.to_thread(save)
    current, source = _configured_token()
    return {
        "saved": True,
        "user": who["user"],
        "used": current == token,
        "source": source,
        "note": None
        if current == token
        else f"Saved, but {source} comes first: remove it there for the saved token to be used.",
    }


@router.get("/models/hf-files", summary="Files of a Hugging Face repo with a suffix, with sizes")
async def list_hf_files(repo_id: str = Query(..., min_length=3), suffix: str = Query(".gguf")):
    """E.g. the GGUF files of a repo, to pick one: `path` (as `files` of a download), `size_gb`."""
    token = _configured_token()[0]

    def listing() -> list[dict]:
        from huggingface_hub import HfApi
        from huggingface_hub.hf_api import RepoFile

        items = HfApi().list_repo_tree(repo_id, recursive=True, token=token)
        return [
            {"path": f.path, "size_gb": round((f.size or 0) / 1024**3, 2)}
            for f in items
            if isinstance(f, RepoFile) and f.path.lower().endswith(suffix.lower())
        ]

    try:
        return await asyncio.to_thread(listing)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not list {repo_id}: {e}") from e
