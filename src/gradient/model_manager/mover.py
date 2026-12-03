# src/gradient/model_manager/mover.py
"""Move an installed model to another GRADIENT model folder (another drive, say).

On the same drive it is a rename. Across drives the files are copied into a hidden staging
folder next to the target (with progress, in the Models tab's job list, cancellable: the model
then stays where it was), renamed into place, and only then the original is deleted. The
model's manifest entry moves to the target folder's manifest. Models in another app's folder
(ComfyUI, A1111) are that app's: GRADIENT neither moves nor deletes them.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path

from gradient.core.config import get_model_subdir_name, get_setting

from . import manifest
from .downloader import download_manager
from .inventory import _is_hidden, manifest_key
from .schemas import DownloadJob, ModelType

logger = logging.getLogger(__name__)

CHUNK = 16 * 1024**2
_stops: dict[str, threading.Event] = {}


class MoveCancelled(Exception):
    pass


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _source(model_type: str, name: str):
    """(location, path) of an installed model, by its listed name."""
    from gradient.core.model_locations import type_dirs

    parts = name.split("/")
    if (
        not name
        or "\\" in name
        or any(not p or p in (".", "..") or p.startswith(".") for p in parts)
    ):
        raise ValueError(f"Invalid model name: {name!r}")
    for loc, type_dir in type_dirs(model_type):
        path = type_dir / name
        if path.exists() and path.resolve().is_relative_to(type_dir.resolve()):
            return loc, path
    raise FileNotFoundError(f"No installed {model_type} model named {name!r}")


def _target(to: str):
    from gradient.core.model_locations import locations

    want = Path(to).expanduser()
    for loc in locations():
        if loc.layout == "gradient" and loc.path.resolve() == want.resolve():
            return loc
    raise ValueError(
        f"{to} is not one of GRADIENT's model folders: add it under Model folders first"
    )


def _same_drive(a: Path, b: Path) -> bool:
    return os.stat(a).st_dev == os.stat(b).st_dev


async def start_move(model_type: ModelType, name: str, to: str) -> DownloadJob:
    """Check the move and start it as a job of the Models tab's list."""
    loc, src = _source(model_type, name)
    if loc.layout != "gradient":
        raise ValueError(f"{name} is in a {loc.layout} folder ({loc.path}): move it in that app")
    target = _target(to)
    if target.path.resolve() == loc.path.resolve():
        raise ValueError(f"{name} is already in {target.path}")
    dest = target.path / get_model_subdir_name(model_type) / name
    if dest.exists():
        raise ValueError(f"{dest} already exists")
    for job in download_manager.jobs.values():
        if not job.done and job.target_path in (str(src), str(dest)):
            raise ValueError(f"{name} is being downloaded or moved (job {job.id})")
    size = _size(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    same_drive = _same_drive(src, dest.parent)
    if not same_drive:
        free = shutil.disk_usage(dest.parent).free
        reserve = float(get_setting("downloads.min_free_disk_gb", 2)) * 1024**3
        if free - size < reserve:
            raise ValueError(
                f"Not enough space in {target.path}: {size / 1024**3:.1f} GB to move, "
                f"{free / 1024**3:.1f} GB free (keeping {reserve / 1024**3:.0f} GB in reserve)"
            )
    job = DownloadJob(
        id=uuid.uuid4().hex[:12],
        kind="move",
        name=f"Move {name}",
        model_type=model_type,
        source=str(src),
        target_path=str(dest),
        total_bytes=size,
    )
    _stops[job.id] = threading.Event()
    download_manager.jobs[job.id] = job
    download_manager._tasks[job.id] = asyncio.create_task(
        _run(job, model_type, name, src, dest, target.path, same_drive), name=f"move-{job.id}"
    )
    logger.info("Moving %s: %s -> %s", name, src, dest)
    return job


def stop(job_id: str) -> bool:
    """Ask a running copy to stop (the copying thread checks between chunks)."""
    event = _stops.get(job_id)
    if event is None:
        return False
    event.set()
    return True


async def _run(
    job: DownloadJob,
    model_type: str,
    name: str,
    src: Path,
    dest: Path,
    target_base: Path,
    same_drive: bool,
) -> None:
    from gradient.ai.diffusion import loading
    from gradient.core.scheduling import run_gpu_task

    job.status = "downloading"
    job.started_at = dt.datetime.now(dt.UTC)
    stop_event = _stops[job.id]
    staging = dest.parent / f".moving-{dest.name}-{job.id}"
    try:
        # loaded weights may keep the files open (memory-mapped; Windows won't move those)
        await run_gpu_task(loading.unload_all_pipelines)
        if same_drive:
            await asyncio.to_thread(os.replace, src, dest)
            job.downloaded_bytes = job.total_bytes or 0
        else:
            await asyncio.to_thread(_copy, src, staging, job, stop_event)
            await asyncio.to_thread(os.replace, staging, dest)
        key = manifest_key(model_type, name)
        meta = manifest.get_entry(key)
        if meta is not None:
            manifest.remove_entry(key)
            manifest.set_entry(key, meta, base=target_base)
        if not same_drive:
            try:
                await asyncio.to_thread(_delete, src)
            except OSError as e:
                job.error = f"Moved, but the original couldn't be deleted ({e}): delete {src}"
        job.status = "completed"
        logger.info("Moved %s to %s", name, dest)
    except (MoveCancelled, asyncio.CancelledError):
        job.status = "cancelled"
        logger.info("Move of %s cancelled", name)
    except Exception as e:
        job.status, job.error_code, job.error = "failed", "internal", f"{type(e).__name__}: {e}"
        logger.exception("Move of %s failed", name)
    finally:
        if staging.exists():
            await asyncio.to_thread(_delete, staging)
        job.finished_at = dt.datetime.now(dt.UTC)
        job.speed_bps = 0.0
        _stops.pop(job.id, None)


def _copy(src: Path, staging: Path, job: DownloadJob, stop_event: threading.Event) -> None:
    import time

    files = [src] if src.is_file() else sorted(f for f in src.rglob("*") if f.is_file())
    started = time.time()
    for f in files:
        out = staging if src.is_file() else staging / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        with f.open("rb") as r, out.open("wb") as w:
            while chunk := r.read(CHUNK):
                if stop_event.is_set():
                    raise MoveCancelled()
                w.write(chunk)
                job.downloaded_bytes += len(chunk)
                job.speed_bps = job.downloaded_bytes / max(time.time() - started, 1e-3)
        shutil.copystat(f, out)
    if src.is_dir():  # empty folders too
        for d in src.rglob("*"):
            if d.is_dir() and not _is_hidden(d):
                (staging / d.relative_to(src)).mkdir(parents=True, exist_ok=True)


def _delete(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
