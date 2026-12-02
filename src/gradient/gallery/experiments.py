# src/gradient/gallery/experiments.py
"""Experiments: a research question and the runs made to answer it.

* An experiment has a name, a question, notes and a status (open, done). At most one is
  *active*: every job queued while it is active belongs to it (the job's meta carries its uuid),
  and so does the run the job creates (renders, XYZ grids, Lab results, Explorer branches).
  Runs made before can be added later.
* Its folder `<data>/experiments/<slug>/` holds `log.jsonl`: one line per event (created,
  activated, each finished job with its timings and the request to queue it again, notes saved,
  exported, imported). The database keeps the experiment and which runs belong to it.
* Export writes a zip: `experiment.json` (the experiment, its runs, their images' parameters),
  `log.jsonl`, `results.csv` (one row per image) and, optionally, the images and the runs'
  reports. Import makes a new experiment from such a zip: the images (if included) become
  gallery images in runs of their own, and its jobs can be queued again here.
"""

from __future__ import annotations

import asyncio
import csv
import datetime
import io
import json
import logging
import re
import shutil
import threading
import uuid
import zipfile
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, update

from gradient.core.config import get_data_dir, get_outputs_dir
from gradient.core.jobs import Job, current_job
from gradient.core.version import app_version
from gradient.database.models import Experiment, ExperimentRun, GeneratedOutput
from gradient.database.session import get_db_session

logger = logging.getLogger(__name__)

FORMAT = "gradient-experiment"
FORMAT_VERSION = 1
MAX_IMPORT_BYTES = 2 * 1024**3
# request fields that carry images inline (`*_base64`, at any depth): not logged, so those jobs
# can't be queued again
INLINE_SUFFIX = "_base64"
RESULT_COLUMNS = [
    "run_uuid",
    "run_type",
    "output_id",
    "file",
    "model_id",
    "quantization",
    "seed",
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "steps",
    "guidance_scale",
    "scheduler",
    "loras",
    "rating",
    "favorite",
    "tags",
    "created",
]

_active: str | None = None  # uuid of the active experiment (cached; the DB has the flag)
_log_lock = threading.Lock()
# set per request from the X-Gradient-Experiment header (scripts, other apps): wins over _active
request_experiment: ContextVar[str | None] = ContextVar("request_experiment", default=None)


class ExperimentError(ValueError):
    pass


# --------------------------------------------------------------------------- active experiment
def current_experiment() -> str | None:
    """The experiment a run made now belongs to: its job's (set when it was queued), else
    the active one for work outside the queue."""
    job = current_job()
    if job is not None:
        return job.meta.get("experiment")
    return _active


def queue_meta() -> dict[str, Any]:
    """Meta for every newly queued job (JobQueue.meta_defaults): the request's experiment
    (X-Gradient-Experiment header) or the active one."""
    exp = request_experiment.get() or _active
    return {"experiment": exp} if exp else {}


async def load_active() -> str | None:
    global _active
    async with get_db_session() as db:
        _active = await db.scalar(select(Experiment.uuid).where(Experiment.active.is_(True)))
    return _active


def active_uuid() -> str | None:
    return _active


# --------------------------------------------------------------------------- folders and log
def experiments_dir() -> Path:
    path = get_data_dir() / "experiments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def folder_of(slug: str) -> Path:
    path = experiments_dir() / slug
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-._").lower()
    return s[:60] or "experiment"


def _now() -> datetime.datetime:
    return datetime.datetime.now(tz=datetime.UTC)


def _iso(t: datetime.datetime | float | None) -> str | None:
    if t is None:
        return None
    if isinstance(t, (int, float)):
        t = datetime.datetime.fromtimestamp(t, tz=datetime.UTC)
    if t.tzinfo is None:
        t = t.replace(tzinfo=datetime.UTC)
    return t.isoformat(timespec="seconds")


def append_log(slug: str, event: str, **data: Any) -> dict[str, Any]:
    entry = {"time": _iso(_now()), "event": event, **data}
    line = json.dumps(entry, ensure_ascii=False, default=str)
    with _log_lock, (folder_of(slug) / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return entry


def read_log(slug: str, limit: int | None = None) -> list[dict[str, Any]]:
    path = experiments_dir() / slug / "log.jsonl"
    if not path.is_file():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
    return entries[-limit:] if limit else entries


# --------------------------------------------------------------------------- views
def _view(e: Experiment, runs: int = 0, images: int = 0) -> dict[str, Any]:
    return {
        "uuid": e.uuid,
        "name": e.name,
        "slug": e.slug,
        "question": e.question or "",
        "notes": e.notes or "",
        "status": e.status,
        "active": bool(e.active),
        "created": _iso(e.created),
        "updated": _iso(e.updated),
        "source": e.source,
        "runs": runs,
        "images": images,
        "folder": str(experiments_dir() / e.slug),
    }


async def _get(db, exp_uuid: str) -> Experiment:
    e = await db.scalar(select(Experiment).where(Experiment.uuid == exp_uuid))
    if e is None:
        raise KeyError(f"No experiment {exp_uuid}")
    return e


async def _counts(db) -> dict[str, tuple[int, int]]:
    rows = (
        await db.execute(
            select(
                ExperimentRun.experiment_uuid,
                func.count(func.distinct(ExperimentRun.id)),
                func.count(GeneratedOutput.id),
            )
            .outerjoin(GeneratedOutput, GeneratedOutput.run_id == ExperimentRun.id)
            .where(ExperimentRun.experiment_uuid.is_not(None))
            .group_by(ExperimentRun.experiment_uuid)
        )
    ).all()
    return {u: (r, i) for u, r, i in rows}


async def list_experiments() -> dict[str, Any]:
    async with get_db_session() as db:
        items = (await db.scalars(select(Experiment).order_by(Experiment.updated.desc()))).all()
        counts = await _counts(db)
    return {
        "items": [_view(e, *counts.get(e.uuid, (0, 0))) for e in items],
        "active": _active,
        "root": str(experiments_dir()),
    }


async def profiles() -> list[dict[str, Any]]:
    """Every experiment with a profile card (files/profile.json, written by the model and
    LoRA/embedding/style profiles), newest first: its name and card, to compare side by side."""
    async with get_db_session() as db:
        items = (await db.scalars(select(Experiment).order_by(Experiment.updated.desc()))).all()
        found = [(e.uuid, e.name, e.slug, _iso(e.updated)) for e in items]

    def read() -> list[dict[str, Any]]:
        out = []
        for exp_uuid, name, slug, updated in found:
            path = experiments_dir() / slug / "files" / "profile.json"
            if not path.is_file():
                continue
            try:
                card = json.loads(path.read_text(encoding="utf-8")).get("card")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(card, dict):
                kind = "adapter" if "kind" in card or "adapter" in card else "model"
                out.append(
                    {"uuid": exp_uuid, "name": name, "updated": updated, "kind": kind, "card": card}
                )
        return out

    return await asyncio.to_thread(read)


async def get_experiment(exp_uuid: str, log_limit: int = 300) -> dict[str, Any]:
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        counts = await _counts(db)
        rows = (
            await db.execute(
                select(ExperimentRun, func.count(GeneratedOutput.id))
                .outerjoin(GeneratedOutput, GeneratedOutput.run_id == ExperimentRun.id)
                .where(ExperimentRun.experiment_uuid == exp_uuid)
                .group_by(ExperimentRun.id)
                .order_by(ExperimentRun.start_time)
            )
        ).all()
        view = _view(e, *counts.get(e.uuid, (0, 0)))
    runs = []
    for run, n in rows:
        p = run.base_parameters or {}
        runs.append(
            {
                "run_uuid": run.run_uuid,
                "run_type": run.run_type,
                "status": run.status,
                "start": _iso(run.start_time),
                "end": _iso(run.end_time),
                "images": n,
                "model_id": p.get("model_id"),
                "quantization": p.get("quantization"),
                "prompt": p.get("prompt"),
            }
        )
    view["run_list"] = runs
    view["log"] = await asyncio.to_thread(read_log, view["slug"], log_limit)
    view["files"] = await asyncio.to_thread(list_files, view["slug"])
    return view


# --------------------------------------------------------------------------- changes
async def create(name: str, question: str = "", activate: bool = True, source=None) -> dict:
    name = name.strip()
    if not name:
        raise ExperimentError("An experiment needs a name")
    async with get_db_session() as db:
        base = _slugify(name)
        slug, n = base, 2
        taken = set(
            await db.scalars(select(Experiment.slug).where(Experiment.slug.like(f"{base}%")))
        )
        while slug in taken or (experiments_dir() / slug).exists():
            slug, n = f"{base}-{n}", n + 1
        e = Experiment(
            uuid=str(uuid.uuid4()),
            name=name,
            slug=slug,
            question=question or None,
            status="open",
            created=_now(),
            updated=_now(),
            source=source,
        )
        db.add(e)
    append_log(slug, "created", name=name, question=question or None)
    if activate:
        await set_active(e.uuid)
    return await get_experiment(e.uuid)


async def set_active(exp_uuid: str | None) -> str | None:
    """Make one experiment active (None: none). Jobs queued from now on belong to it."""
    global _active
    async with get_db_session() as db:
        previous = await db.scalar(select(Experiment).where(Experiment.active.is_(True)))
        target = await _get(db, exp_uuid) if exp_uuid else None
        await db.execute(update(Experiment).values(active=False))
        if target is not None:
            target.active = True
            target.updated = _now()
            if target.status == "done":
                target.status = "open"
    if previous is not None and (target is None or previous.uuid != target.uuid):
        append_log(previous.slug, "deactivated")
    if target is not None and (previous is None or previous.uuid != target.uuid):
        append_log(target.slug, "activated")
    _active = exp_uuid
    return _active


async def update_experiment(exp_uuid: str, **fields: Any) -> dict[str, Any]:
    allowed = {"name", "question", "notes", "status"}
    changes = {k: v for k, v in fields.items() if k in allowed and v is not None}
    if "status" in changes and changes["status"] not in ("open", "done"):
        raise ExperimentError("status is open or done")
    if "name" in changes and not str(changes["name"]).strip():
        raise ExperimentError("An experiment needs a name")
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        for k, v in changes.items():
            setattr(e, k, v.strip() if k == "name" else v)
        e.updated = _now()
        slug = e.slug
    if changes:
        logged = {k: v for k, v in changes.items() if k != "notes"}
        if "notes" in changes:
            logged["notes_chars"] = len(changes["notes"] or "")
        append_log(slug, "edited", **logged)
    if changes.get("status") == "done" and _active == exp_uuid:
        await set_active(None)
    return await get_experiment(exp_uuid)


async def attach(exp_uuid: str, run_uuids: list[str] = (), output_ids: list[int] = ()) -> dict:
    """Add runs (or the runs of these images) made earlier to an experiment."""
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        ids = set(run_uuids)
        if output_ids:
            ids |= set(
                await db.scalars(
                    select(ExperimentRun.run_uuid)
                    .join(GeneratedOutput, GeneratedOutput.run_id == ExperimentRun.id)
                    .where(GeneratedOutput.id.in_(list(output_ids)))
                )
            )
        if ids:
            await db.execute(
                update(ExperimentRun)
                .where(ExperimentRun.run_uuid.in_(sorted(ids)))
                .values(experiment_uuid=exp_uuid)
            )
            e.updated = _now()
        slug = e.slug
    if ids:
        append_log(slug, "runs_added", runs=sorted(ids))
    return {"added": sorted(ids)}


async def detach(exp_uuid: str, run_uuid: str) -> None:
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        await db.execute(
            update(ExperimentRun)
            .where(ExperimentRun.run_uuid == run_uuid, ExperimentRun.experiment_uuid == exp_uuid)
            .values(experiment_uuid=None)
        )
        slug = e.slug
    append_log(slug, "run_removed", run=run_uuid)


async def forget(exp_uuid: str) -> None:
    """Delete the experiment; its runs and images stay in the gallery, its folder on disk."""
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        await db.execute(
            update(ExperimentRun)
            .where(ExperimentRun.experiment_uuid == exp_uuid)
            .values(experiment_uuid=None)
        )
        slug = e.slug
        await db.delete(e)
    append_log(slug, "forgotten")
    global _active
    if _active == exp_uuid:
        _active = None


# --------------------------------------------------------------------------- files, messages
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,120}$")
MAX_FILE_BYTES = 256 * 1024 * 1024


def files_dir(slug: str) -> Path:
    return folder_of(slug) / "files"


def list_files(slug: str) -> list[dict[str, Any]]:
    folder = experiments_dir() / slug / "files"
    if not folder.is_dir():
        return []
    return [
        {"name": f.name, "size": f.stat().st_size, "modified": _iso(f.stat().st_mtime)}
        for f in sorted(folder.iterdir(), key=lambda f: f.name.lower())
        if f.is_file()
    ]


def _check_name(name: str) -> str:
    name = name.strip()
    if not _FILE_NAME.match(name) or ".." in name:
        raise ExperimentError(
            "File names: letters, digits, spaces, dot, dash and underscore (no folders)"
        )
    return name


async def add_file(exp_uuid: str, name: str, data: bytes) -> dict[str, Any]:
    """Keep a file (a script's report, a table, a picture) with the experiment."""
    name = _check_name(name)
    if len(data) > MAX_FILE_BYTES:
        raise ExperimentError("The file is too large")
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        e.updated = _now()
        slug = e.slug
    folder = files_dir(slug)
    folder.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread((folder / name).write_bytes, data)
    append_log(slug, "file_added", file=name, size=len(data))
    return {"name": name, "size": len(data)}


async def file_path(exp_uuid: str, name: str) -> Path:
    name = _check_name(name)
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        slug = e.slug
    path = experiments_dir() / slug / "files" / name
    if not path.is_file():
        raise KeyError(f"No file {name}")
    return path


async def add_message(exp_uuid: str, message: str, data: dict[str, Any] | None = None) -> dict:
    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        slug = e.slug
    return append_log(slug, "message", message=message[:2000], **{"data": data} if data else {})


# --------------------------------------------------------------------------- the queue
def scrub(value: Any) -> tuple[Any, bool]:
    """The request without inline images (any `*_base64` field, at any depth), and whether
    it had one (then it can't be queued again from the log)."""
    if isinstance(value, dict):
        out, inline = {}, False
        for k, v in value.items():
            if isinstance(k, str) and k.endswith(INLINE_SUFFIX):
                inline = inline or bool(v)
                continue
            out[k], had = scrub(v)
            inline = inline or had
        return out, inline
    if isinstance(value, list):
        items = [scrub(v) for v in value]
        return [v for v, _ in items], any(h for _, h in items)
    return value, False


async def _slug(exp_uuid: str) -> str | None:
    async with get_db_session() as db:
        e = await db.scalar(select(Experiment).where(Experiment.uuid == exp_uuid))
        if e is None:
            return None
        e.updated = _now()
        return e.slug


async def on_job_finished(job: Job) -> None:
    """Queue hook: log every finished job of an experiment, with the request to queue it again."""
    exp = job.meta.get("experiment")
    if not exp:
        return
    try:
        slug = await _slug(exp)
        if slug is None:
            return
        result = job.result or {}
        request, inline = scrub(job.payload)
        await asyncio.to_thread(
            append_log,
            slug,
            "job",
            job=job.id,
            kind=job.kind,
            label=job.label,
            status=job.status,
            run_uuid=job.run_uuid,
            images=len(result.get("output_ids") or result.get("outputs") or []),
            queued=_iso(job.created),
            waited_s=round(job.started - job.created, 2) if job.started else None,
            ran_s=round(job.finished - job.started, 2) if job.finished and job.started else None,
            model_id=request.get("model_id") or (request.get("base_request") or {}).get("model_id"),
            quantization=request.get("quantization"),
            error=job.error,
            request=request,
            requeue=not inline,
        )
    except Exception as e:  # never let bookkeeping break the queue
        logger.warning("Experiment log for job %s failed: %s", job.id, e)


async def requeue(exp_uuid: str) -> dict[str, Any]:
    """Queue every logged job of the experiment again (as it was sent), into this experiment."""
    from gradient.core.jobs import job_queue

    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        slug = e.slug
    entries = [x for x in await asyncio.to_thread(read_log, slug) if x.get("event") == "job"]
    queued, skipped, seen = [], [], set()
    for x in entries:
        key = json.dumps([x.get("kind"), x.get("request")], sort_keys=True, default=str)
        if key in seen:  # a job retried or queued twice is queued once
            continue
        seen.add(key)
        if not x.get("requeue") or x.get("kind") not in job_queue.kinds:
            skipped.append({"label": x.get("label"), "why": "needs an input image or unknown kind"})
            continue
        job = await job_queue.submit(
            x["kind"],
            dict(x.get("request") or {}),
            label=f"{x.get('label') or x['kind']} (again)",
            meta={"experiment": exp_uuid},
        )
        queued.append(job.id)
    append_log(slug, "queued_again", jobs=queued, skipped=len(skipped))
    return {"queued": queued, "skipped": skipped}


# --------------------------------------------------------------------------- export
def _csv_row(run: ExperimentRun, o: GeneratedOutput, file: str) -> dict[str, Any]:
    p = o.parameters or {}
    loras = p.get("loras") or []
    return {
        "run_uuid": run.run_uuid,
        "run_type": run.run_type,
        "output_id": o.id,
        "file": file,
        "model_id": o.model_id or p.get("model_id"),
        "quantization": p.get("quantization"),
        "seed": o.seed if o.seed is not None else p.get("seed"),
        "prompt": o.prompt or p.get("prompt"),
        "negative_prompt": p.get("negative_prompt"),
        "width": o.width,
        "height": o.height,
        "steps": p.get("num_inference_steps") or p.get("steps"),
        "guidance_scale": p.get("guidance_scale"),
        "scheduler": p.get("scheduler_id") or p.get("scheduler"),
        "loras": "; ".join(
            f"{x.get('name')}:{x.get('weight')}" if isinstance(x, dict) else str(x) for x in loras
        ),
        "rating": o.user_rating,
        "favorite": bool(o.favorite),
        "tags": "; ".join(sorted(t.tag for t in o.tags)) if o.tags else "",
        "created": _iso(o.creation_time),
    }


async def export_zip(exp_uuid: str, images: bool = True) -> tuple[Path, str]:
    """Write the experiment as a zip into its folder (exports/); returns (path, file name)."""
    from sqlalchemy.orm import selectinload

    async with get_db_session() as db:
        e = await _get(db, exp_uuid)
        runs = (
            await db.scalars(
                select(ExperimentRun)
                .where(ExperimentRun.experiment_uuid == exp_uuid)
                .options(selectinload(ExperimentRun.outputs).selectinload(GeneratedOutput.tags))
                .order_by(ExperimentRun.start_time)
            )
        ).all()
        exp_view = _view(e, len(runs), sum(len(r.outputs) for r in runs))
    stamp = _now().strftime("%Y%m%d-%H%M%S")
    name = f"{exp_view['slug']}-{stamp}.gradient-experiment.zip"
    target = folder_of(exp_view["slug"]) / "exports" / name
    target.parent.mkdir(parents=True, exist_ok=True)

    def write() -> None:
        rows, run_views = [], []
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for run in runs:
                outputs = []
                for o in run.outputs:
                    src = Path(o.file_path)
                    file = f"images/{run.run_uuid[:8]}/{src.name}"
                    present = src.is_file()
                    if images and present and o.output_type == "image":
                        z.write(src, file, compress_type=zipfile.ZIP_STORED)
                    elif images and present:  # a report or map: keep it with the run
                        file = f"runs/{run.run_uuid[:8]}/{src.name}"
                        z.write(src, file)
                    outputs.append(
                        {
                            "id": o.id,
                            "type": o.output_type,
                            "file": file if images and present else None,
                            "parameters": o.parameters,
                            "rating": o.user_rating,
                            "favorite": bool(o.favorite),
                            "notes": o.notes,
                            "tags": sorted(t.tag for t in o.tags) if o.tags else [],
                            "created": _iso(o.creation_time),
                        }
                    )
                    if o.output_type == "image":
                        rows.append(_csv_row(run, o, file if images and present else ""))
                run_views.append(
                    {
                        "run_uuid": run.run_uuid,
                        "run_type": run.run_type,
                        "status": run.status,
                        "start": _iso(run.start_time),
                        "end": _iso(run.end_time),
                        "base_parameters": run.base_parameters,
                        "notes": run.user_notes,
                        "outputs": outputs,
                    }
                )
            doc = {
                "format": FORMAT,
                "version": FORMAT_VERSION,
                "gradient": app_version(),
                "exported": _iso(_now()),
                "images_included": images,
                "experiment": {
                    k: exp_view[k]
                    for k in ("uuid", "name", "question", "notes", "status", "created")
                },
                "runs": run_views,
            }
            z.writestr("experiment.json", json.dumps(doc, indent=2, default=str))
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=RESULT_COLUMNS)
            w.writeheader()
            w.writerows(rows)
            z.writestr("results.csv", buf.getvalue())
            log = experiments_dir() / exp_view["slug"] / "log.jsonl"
            if log.is_file():
                z.write(log, "log.jsonl")
            for f in list_files(exp_view["slug"]):
                z.write(
                    experiments_dir() / exp_view["slug"] / "files" / f["name"], f"files/{f['name']}"
                )

    await asyncio.to_thread(write)
    append_log(exp_view["slug"], "exported", file=name, images=images)
    return target, name


# --------------------------------------------------------------------------- import
def _safe_member(name: str) -> bool:
    p = Path(name)
    return not p.is_absolute() and ".." not in p.parts and name == p.as_posix()


async def import_zip(data: bytes, activate: bool = False) -> dict[str, Any]:
    """A new experiment from an exported zip: its notes and log, its images as gallery images
    (in runs of their own, marked imported), and its jobs ready to queue again."""
    if len(data) > MAX_IMPORT_BYTES:
        raise ExperimentError("The file is too large")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        doc = json.loads(z.read("experiment.json"))
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        raise ExperimentError(f"Not a GRADIENT experiment file: {e}") from e
    if doc.get("format") != FORMAT:
        raise ExperimentError("Not a GRADIENT experiment file")
    if int(doc.get("version") or 0) > FORMAT_VERSION:
        raise ExperimentError("This experiment was exported by a newer GRADIENT")
    meta = doc.get("experiment") or {}
    names = set(z.namelist())
    source = {
        "uuid": meta.get("uuid"),
        "exported": doc.get("exported"),
        "gradient": doc.get("gradient"),
    }
    name = str(meta.get("name") or "Imported experiment")
    async with get_db_session() as db:
        if await db.scalar(select(Experiment.id).where(Experiment.name == name)):
            name = f"{name} (imported)"  # the original is here too: keep them apart
    exp = await create(
        name,
        str(meta.get("question") or ""),
        activate=False,
        source=source,
    )
    slug = exp["slug"]
    if meta.get("notes"):
        await update_experiment(exp["uuid"], notes=meta["notes"])
    # the original log first, then this import
    if "log.jsonl" in names:
        lines = z.read("log.jsonl").decode("utf-8", "replace").splitlines()
        with _log_lock, (folder_of(slug) / "log.jsonl").open("a", encoding="utf-8") as f:
            for line in lines:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                entry["imported"] = True
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    for member in names:
        if member.startswith("files/") and _safe_member(member):
            name = member.removeprefix("files/")
            if name and "/" not in name and _FILE_NAME.match(name):
                folder = files_dir(slug)
                folder.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, (folder / name).open("wb") as out:
                    shutil.copyfileobj(src, out)
    image_root = get_outputs_dir() / "imported" / slug
    runs_added = images_added = 0
    for r in doc.get("runs") or []:
        outputs = [
            o
            for o in r.get("outputs") or []
            if o.get("file") and o["file"] in names and _safe_member(o["file"])
        ]
        if not outputs:
            continue
        run_uuid = str(uuid.uuid4())
        folder = image_root / run_uuid[:8]
        folder.mkdir(parents=True, exist_ok=True)
        saved = []
        for o in outputs:
            dest = folder / Path(o["file"]).name
            with z.open(o["file"]) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            saved.append((o, dest))
        async with get_db_session() as db:
            base = dict(r.get("base_parameters") or {})
            base["imported_from"] = {"run_uuid": r.get("run_uuid"), "experiment": meta.get("uuid")}
            run = ExperimentRun(
                run_uuid=run_uuid,
                run_type=str(r.get("run_type") or "imported"),
                start_time=_parse_time(r.get("start")) or _now(),
                end_time=_parse_time(r.get("end")),
                status="completed",
                base_parameters=base,
                user_notes=r.get("notes"),
                experiment_uuid=exp["uuid"],
            )
            db.add(run)
            await db.flush()
            from gradient.gallery.metadata import output_fields

            for o, dest in saved:
                params = dict(o.get("parameters") or {})
                fields = output_fields(params) if o.get("type", "image") == "image" else {}
                db.add(
                    GeneratedOutput(
                        run_id=run.id,
                        output_type=o.get("type") or "image",
                        file_path=str(dest.resolve()),
                        parameters=params,
                        creation_time=_parse_time(o.get("created")) or _now(),
                        user_rating=o.get("rating"),
                        favorite=bool(o.get("favorite")),
                        notes=o.get("notes"),
                        **fields,
                    )
                )
                images_added += 1
        runs_added += 1
    jobs = sum(1 for x in read_log(slug) if x.get("event") == "job" and x.get("requeue"))
    append_log(
        slug,
        "imported",
        source=source,
        runs=runs_added,
        images=images_added,
        jobs_to_queue_again=jobs,
    )
    if activate:
        await set_active(exp["uuid"])
    return await get_experiment(exp["uuid"])


def _parse_time(value: Any) -> datetime.datetime | None:
    if not value:
        return None
    try:
        t = datetime.datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=datetime.UTC)
