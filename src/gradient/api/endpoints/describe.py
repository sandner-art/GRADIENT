# src/gradient/api/endpoints/describe.py
"""Describe a picture with a vision-language model (its prompt, to start working on it)."""

import asyncio

from fastapi import APIRouter, Body, HTTPException

from gradient.ai.describe import (
    DescribeRequest,
    DescribeResponse,
    VisionModels,
    describe,
    list_vision_models,
)
from gradient.core.scheduling import run_gpu_task

router = APIRouter()


@router.get(
    "/describe/models",
    response_model=VisionModels,
    summary="Vision models: local (models/vision), Ollama's and an OpenAI-compatible server's",
)
async def handle_vision_models():
    return await asyncio.to_thread(list_vision_models)


@router.post(
    "/describe",
    response_model=DescribeResponse,
    summary="Describe a picture as a prompt (Ollama, OpenAI-compatible server, or local model)",
)
async def handle_describe(request: DescribeRequest = Body(...)):
    try:
        if (request.backend or "") == "local":
            return await run_gpu_task(describe, request)  # one GPU user at a time
        return await asyncio.to_thread(describe, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
