# src/gradient/api/endpoints/ui_state.py
"""The web UI's session state (open tabs and sub-tabs, form values, the Explorer's place,
the Maps pane's lights), kept in the data folder so work resumes after a reload, a restart,
or in another browser. One JSON document of named parts; the UI owns its shape.
Plain (not async) handlers: FastAPI runs them in its thread pool, so file I/O never blocks."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException

from gradient.core.config import get_data_dir

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_BYTES = 64 * 1024 * 1024  # pictures being explored make it large; a cap keeps it sane


def state_file() -> Path:
    return get_data_dir() / "ui_state.json"


@router.get("/ui/state", summary="The saved UI session state ({} when there is none)")
def get_ui_state() -> dict[str, Any]:
    path = state_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        logger.warning("UI state %s unreadable (%s): starting fresh", path, e)
        return {}
    return data if isinstance(data, dict) else {}


@router.put("/ui/state", summary="Save the UI session state (replaces it)")
def put_ui_state(state: dict[str, Any] = Body(...)) -> dict[str, int]:
    text = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    size = len(text.encode("utf-8"))
    if size > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"UI state too large ({size} bytes)")
    path = state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    # write then rename: a crash mid-write never leaves half a file
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".ui_state.", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return {"bytes": size}


@router.delete("/ui/state", summary="Forget the saved UI session state")
def delete_ui_state() -> dict[str, bool]:
    path = state_file()
    existed = path.exists()
    path.unlink(missing_ok=True)
    return {"deleted": existed}
