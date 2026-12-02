# src/gradient/api/endpoints/image_settings.py
"""Read the settings inside an image file (dropped on the app)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request

from gradient.gallery.image_settings import read_settings

router = APIRouter()

MAX_BYTES = 64 * 1024 * 1024


@router.post(
    "/images/read-settings",
    summary="Settings inside an image file (request body): GRADIENT, A1111, ComfyUI, InvokeAI",
)
async def read_image_settings(request: Request):
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Send the image file as the request body")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is too large")
    return await asyncio.to_thread(read_settings, data)
