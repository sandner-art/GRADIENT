# src/gradient/experiments/scripts.py
"""The app side of experiment scripts: list them (without running their code), start them
as separate processes in an experiment, follow and stop them.

A run's output goes to <experiment folder>/scripts/<time>-<script>.log; the experiment's log
gets script_started and script_finished (exit code, seconds) from here, and whatever the
script logs itself. See gradient.experiments.runner for what a script is."""

from __future__ import annotations

import ast
import asyncio
import datetime
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gradient.core.config import get_data_dir, get_setting
from gradient.gallery import experiments as ex

from . import runinfo
from .runner import TYPES, coerce

logger = logging.getLogger(__name__)

BUILTIN = Path(__file__).parent / "builtin"


def user_dir() -> Path:
    path = get_data_dir() / "scripts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def describe(path: Path, source: str) -> dict[str, Any]:
    """Title, description and parameters of a script, read from its source (not run)."""
    item: dict[str, Any] = {
        "id": f"{source}.{path.stem}",
        "name": path.stem,
        "source": source,
        "path": str(path),
        "title": path.stem.replace("_", " "),
        "description": "",
        "parameters": {},
        "version": None,  # VERSION = "..." in the script, if it says
        "sha": None,  # the script file's content (first 12 hex of its sha256)
        "error": None,
    }
    try:
        text = path.read_text(encoding="utf-8")
        item["sha"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        tree = ast.parse(text)
        doc = ast.get_docstring(tree) or ""
        first, _, rest = doc.strip().partition("\n")
        item["title"] = first.strip() or item["title"]
        item["description"] = rest.strip()
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "PARAMETERS" for t in node.targets
            ):
                params = ast.literal_eval(node.value)
                if not isinstance(params, dict):
                    raise ValueError("PARAMETERS must be a dict")
                for name, p in params.items():
                    if p.get("type", "text") not in TYPES:
                        raise ValueError(f"{name}: unknown type {p.get('type')}")
                item["parameters"] = params
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "VERSION" for t in node.targets
            ):
                item["version"] = str(ast.literal_eval(node.value))
        if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
            item["error"] = "No run(ctx, **params) function"
    except (SyntaxError, ValueError, OSError) as e:
        item["error"] = f"{type(e).__name__}: {e}"
    return item


def list_scripts() -> list[dict[str, Any]]:
    found = []
    for source, folder in (("builtin", BUILTIN), ("user", user_dir())):
        for path in sorted(folder.glob("*.py")):
            if not path.name.startswith("_"):
                found.append(describe(path, source))
    return found


def find(script_id: str) -> dict[str, Any]:
    for item in list_scripts():
        if item["id"] == script_id:
            return item
    raise KeyError(f"No script {script_id}")


# --------------------------------------------------------------------------- runs
@dataclass
class Run:
    id: str
    script: str
    title: str
    experiment: str
    slug: str
    params: dict[str, Any]
    log_path: Path
    process: subprocess.Popen | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    returncode: int | None = None
    stopped: bool = False
    info: dict[str, Any] = field(default_factory=dict)  # machine, models, script, stats
    info_file: str | None = None  # run-info file in the experiment's files
    sampler: Any = None
    images_before: int = 0

    def view(self, tail: int = 40) -> dict[str, Any]:
        lines: list[str] = []
        if self.log_path.is_file():
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()[-tail:]
        status = (
            "running" if self.finished is None else ("done" if self.returncode == 0 else "failed")
        )
        if self.stopped:
            status = "stopped"
        return {
            "id": self.id,
            "script": self.script,
            "title": self.title,
            "experiment": self.experiment,
            "params": self.params,
            "status": status,
            "returncode": self.returncode,
            "started": datetime.datetime.fromtimestamp(self.started, tz=datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "seconds": round((self.finished or time.time()) - self.started, 1),
            "log_file": self.log_path.name,
            "tail": lines,
            "machine": runinfo.summary(self.info["machine"]) if self.info.get("machine") else None,
            "stats": self.info.get("stats"),
            "info_file": self.info_file,
        }


_runs: dict[str, Run] = {}


async def start(
    script_id: str, params: dict[str, Any], experiment: str | None, url: str
) -> dict[str, Any]:
    """Start a script in an experiment (a new one, named after the script, if none)."""
    script = find(script_id)
    if script["error"]:
        raise ValueError(f"{script['title']}: {script['error']}")
    values = coerce(script["parameters"], params)  # refuse bad parameters before starting
    if experiment is None:  # "Short name: the question?" titles split into name and question
        name, _, question = script["title"].partition(":")
        question = question.strip() or script["description"].split("\n")[0]
        exp = await ex.create(name.strip() or script["name"], question, activate=False)
    else:
        exp = await ex.get_experiment(experiment)
    freed = await _free_memory(script, values)
    run_id = uuid.uuid4().hex[:10]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = ex.folder_of(exp["slug"]) / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    run = Run(
        id=run_id,
        script=script_id,
        title=script["title"],
        experiment=exp["uuid"],
        slug=exp["slug"],
        params=values,
        log_path=folder / f"{stamp}-{script['name']}.log",
    )
    run.info = {
        "script": {
            "id": script_id,
            "title": script["title"],
            "version": script.get("version"),
            "sha": script.get("sha"),
        },
        "params": values,
        "machine": await asyncio.to_thread(runinfo.machine),
        "models": await asyncio.to_thread(runinfo.identify_params, script["parameters"], values),
        "freed_before": freed or None,
    }
    run.images_before = int(exp.get("images") or 0)
    run.info_file = f"run-{stamp}-{script['name']}.json"
    _write_info(run)
    command = [
        sys.executable,
        "-m",
        "gradient.experiments.runner",
        script["path"],
        "--url",
        url,
        "--experiment",
        exp["uuid"],
        "--params",
        json.dumps(values),
    ]
    run.process = await asyncio.to_thread(_spawn, command, run.log_path, run_id)
    run.sampler = runinfo.Sampler(run.process.pid).start()
    _runs[run_id] = run
    if freed:
        ex.append_log(run.slug, "memory_freed", run=run_id, freed=freed)
    ex.append_log(
        run.slug,
        "script_started",
        script=script_id,
        run=run_id,
        params=values,
        log=run.log_path.name,
        info=run.info_file,
        script_version=run.info["script"],
        machine=run.info["machine"],
        models=run.info["models"],
    )
    asyncio.get_running_loop().create_task(_watch(run))
    return run.view()


async def _free_memory(script: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Before a run: unload what earlier work left loaded and this script doesn't name (its
    `model` parameters are kept), unless another script is still running."""
    if not get_setting("performance.free_memory_before_experiments", True):
        return {}
    if any(r.finished is None for r in _runs.values()):
        return {}
    keep: set[str] = set()
    for name, spec in (script.get("parameters") or {}).items():
        if spec.get("type") == "model" and values.get(name):
            value = values[name]
            keep.update(value if isinstance(value, list) else [value])
    from gradient.ai.release import release

    try:
        freed = await release(("diffusion", "vision", "llm", "caches"), keep_models=keep)
    except Exception as e:  # never stop a run for this
        logger.warning("Could not free memory before the script: %s", e)
        return {}
    return {k: v for k, v in freed.items() if v and k != "caches"}


def _write_info(run: Run) -> None:
    """The run's info as a file of the experiment (shown under Files, exported with it)."""
    try:
        folder = ex.folder_of(run.slug) / "files"
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"run": run.id, **run.info}, indent=2, default=str)
        (folder / run.info_file).write_text(text, encoding="utf-8")
    except Exception as e:  # never stop a run for this
        logger.warning("Could not write the run info of %s: %s", run.id, e)


def _spawn(command: list[str], log_path: Path, run_id: str = "") -> subprocess.Popen:
    """The script as a child process writing to its log (subprocess.Popen, not asyncio's:
    that one needs a particular event loop on Windows)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    env["GRADIENT_RUN_ID"] = run_id  # ctx.run_info() reads the run's info with it
    with log_path.open("wb") as out:  # the child keeps its own handle
        return subprocess.Popen(
            command,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=str(get_data_dir()),
        )


async def _watch(run: Run) -> None:
    code = await asyncio.to_thread(run.process.wait)
    run.finished = time.time()
    run.returncode = code
    stats: dict[str, Any] = {"seconds": round(run.finished - run.started, 1)}
    if run.sampler is not None:
        stats.update(await asyncio.to_thread(run.sampler.stop))
    try:
        images = int((await ex.get_experiment(run.experiment, log_limit=1)).get("images") or 0)
        stats["renders"] = max(0, images - run.images_before)
        if stats["renders"]:
            stats["seconds_per_render"] = round(stats["seconds"] / stats["renders"], 2)
    except Exception as e:
        logger.debug("No render count for run %s: %s", run.id, e)
    stats["finished"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    run.info["stats"] = stats
    run.info["returncode"] = code
    run.info["stopped"] = run.stopped
    _write_info(run)
    try:
        ex.append_log(
            run.slug,
            "script_finished",
            script=run.script,
            run=run.id,
            returncode=code,
            stopped=run.stopped,
            seconds=stats["seconds"],
            stats=stats,
        )
    except Exception as e:
        logger.warning("Could not log the end of script run %s: %s", run.id, e)


def runs(experiment: str | None = None) -> list[dict[str, Any]]:
    items = [r for r in _runs.values() if experiment is None or r.experiment == experiment]
    return [r.view() for r in sorted(items, key=lambda r: r.started, reverse=True)]


def get_run(run_id: str) -> dict[str, Any]:
    if run_id not in _runs:
        raise KeyError(f"No script run {run_id}")
    return _runs[run_id].view(tail=400)


def get_info(run_id: str) -> dict[str, Any]:
    if run_id not in _runs:
        raise KeyError(f"No script run {run_id}")
    run = _runs[run_id]
    return {"run": run.id, "file": run.info_file, **run.info}


def stop(run_id: str) -> dict[str, Any]:
    run = _runs.get(run_id)
    if run is None:
        raise KeyError(f"No script run {run_id}")
    if run.finished is None and run.process is not None:
        run.stopped = True
        run.process.terminate()
    return run.view()


def stop_all() -> None:
    for run in _runs.values():
        if run.finished is None and run.process is not None:
            run.stopped = True
            run.process.terminate()
