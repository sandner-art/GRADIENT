# src/gradient/api/endpoints/scripts.py
"""Experiment scripts: list, run in an experiment, follow, stop."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import BaseModel, Field

from gradient.experiments import scripts

router = APIRouter()


class ScriptRun(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict, description="The script's parameters")
    experiment: str | None = Field(
        default=None, description="Experiment uuid (default: a new one named after the script)"
    )


def _http(e: Exception) -> HTTPException:
    if isinstance(e, KeyError):
        return HTTPException(status_code=404, detail=str(e).strip("'\""))
    return HTTPException(status_code=400, detail=str(e))


@router.get("/scripts", summary="Experiment scripts: built-in and in <data>/scripts")
async def list_scripts():
    return {"scripts": scripts.list_scripts(), "folder": str(scripts.user_dir())}


@router.get("/scripts/runs", summary="Script runs since the app started (newest first)")
async def list_runs(experiment: str | None = Query(default=None)):
    return {"runs": scripts.runs(experiment)}


@router.get("/scripts/runs/{run_id}", summary="One run with its output")
async def get_run(run_id: str):
    try:
        return scripts.get_run(run_id)
    except KeyError as e:
        raise _http(e) from e


@router.get("/scripts/runs/{run_id}/info", summary="What a run runs on: machine, models, stats")
async def run_info(run_id: str):
    try:
        return scripts.get_info(run_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post("/scripts/runs/{run_id}/stop", summary="Stop a running script")
async def stop_run(run_id: str):
    try:
        return scripts.stop(run_id)
    except KeyError as e:
        raise _http(e) from e


@router.post("/scripts/{script_id}/run", summary="Start a script (a separate process)")
async def run_script(script_id: str, request: Request, body: ScriptRun = Body(...)):
    url = str(request.base_url).rstrip("/")
    try:
        return await scripts.start(script_id, body.params, body.experiment, url)
    except (KeyError, ValueError) as e:
        raise _http(e) from e
