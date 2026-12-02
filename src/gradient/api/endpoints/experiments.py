# src/gradient/api/endpoints/experiments.py
"""Experiments: a question, its runs, notes and log; the active one collects new jobs."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from gradient.gallery import experiments as ex

router = APIRouter()


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    question: str = Field(default="", max_length=4000, description="What it should find out")
    activate: bool = Field(default=True, description="Jobs queued from now on belong to it")


class ExperimentUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    question: str | None = Field(default=None, max_length=4000)
    notes: str | None = Field(default=None, max_length=200_000)
    status: Literal["open", "done"] | None = None


class AttachRuns(BaseModel):
    run_uuids: list[str] = Field(default_factory=list)
    output_ids: list[int] = Field(default_factory=list, description="Adds these images' runs")


def _http(e: Exception) -> HTTPException:
    if isinstance(e, KeyError):
        return HTTPException(status_code=404, detail=str(e).strip("'\""))
    return HTTPException(status_code=400, detail=str(e))


@router.get("/experiments", summary="Experiments, the active one and the folder")
async def list_experiments():
    return await ex.list_experiments()


@router.get("/experiments/profiles", summary="Profile cards of all experiments, to compare")
async def list_profiles():
    """Experiments whose files hold a profile card (model, LoRA, embedding or style profile):
    `uuid`, `name`, `updated`, `kind` and the `card`."""
    return await ex.profiles()


@router.post("/experiments", summary="Start an experiment (active by default)")
async def create_experiment(body: ExperimentCreate = Body(...)):
    try:
        return await ex.create(body.name, body.question, activate=body.activate)
    except ex.ExperimentError as e:
        raise _http(e) from e


@router.post("/experiments/deactivate", summary="No active experiment")
async def deactivate():
    await ex.set_active(None)
    return {"active": None}


@router.post("/experiments/import", summary="A new experiment from an exported zip (request body)")
async def import_experiment(
    request: Request, activate: bool = Query(default=False, description="Make it active")
):
    data = await request.body()
    try:
        return await ex.import_zip(data, activate=activate)
    except ex.ExperimentError as e:
        raise _http(e) from e


@router.get("/experiments/{exp_uuid}", summary="One experiment with its runs and log")
async def get_experiment(exp_uuid: str):
    try:
        return await ex.get_experiment(exp_uuid)
    except KeyError as e:
        raise _http(e) from e


@router.patch("/experiments/{exp_uuid}", summary="Rename, notes, question, open/done")
async def update_experiment(exp_uuid: str, body: ExperimentUpdate = Body(...)):
    try:
        return await ex.update_experiment(exp_uuid, **body.model_dump())
    except (KeyError, ex.ExperimentError) as e:
        raise _http(e) from e


@router.post("/experiments/{exp_uuid}/activate", summary="Make it the active experiment")
async def activate(exp_uuid: str):
    try:
        return {"active": await ex.set_active(exp_uuid)}
    except KeyError as e:
        raise _http(e) from e


@router.post("/experiments/{exp_uuid}/runs", summary="Add earlier runs (or images' runs)")
async def attach(exp_uuid: str, body: AttachRuns = Body(...)):
    try:
        return await ex.attach(exp_uuid, body.run_uuids, body.output_ids)
    except KeyError as e:
        raise _http(e) from e


@router.delete("/experiments/{exp_uuid}/runs/{run_uuid}", summary="Take a run out of it")
async def detach(exp_uuid: str, run_uuid: str):
    try:
        await ex.detach(exp_uuid, run_uuid)
    except KeyError as e:
        raise _http(e) from e
    return {"removed": run_uuid}


@router.post("/experiments/{exp_uuid}/requeue", summary="Queue its logged jobs again")
async def requeue(exp_uuid: str):
    try:
        return await ex.requeue(exp_uuid)
    except KeyError as e:
        raise _http(e) from e


@router.get("/experiments/{exp_uuid}/export", summary="The experiment as a zip")
async def export(exp_uuid: str, images: bool = Query(default=True)):
    try:
        path, name = await ex.export_zip(exp_uuid, images=images)
    except KeyError as e:
        raise _http(e) from e
    return FileResponse(path, media_type="application/zip", filename=name)


class LogMessage(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    data: dict | None = None


@router.post("/experiments/{exp_uuid}/files", summary="Keep a file with it (request body)")
async def add_file(
    exp_uuid: str, request: Request, name: str = Query(..., description="File name, no folders")
):
    try:
        return await ex.add_file(exp_uuid, name, await request.body())
    except (KeyError, ex.ExperimentError) as e:
        raise _http(e) from e


@router.get("/experiments/{exp_uuid}/files/{name}", summary="One of its files")
async def get_file(exp_uuid: str, name: str):
    try:
        path = await ex.file_path(exp_uuid, name)
    except (KeyError, ex.ExperimentError) as e:
        raise _http(e) from e
    return FileResponse(path, filename=path.name)


@router.post("/experiments/{exp_uuid}/log", summary="A line in its log")
async def add_message(exp_uuid: str, body: LogMessage = Body(...)):
    try:
        return await ex.add_message(exp_uuid, body.message, body.data)
    except KeyError as e:
        raise _http(e) from e


@router.delete("/experiments/{exp_uuid}", summary="Delete it (runs, images and folder stay)")
async def forget(exp_uuid: str):
    try:
        await ex.forget(exp_uuid)
    except KeyError as e:
        raise _http(e) from e
    return {"forgotten": exp_uuid}
