# src/gradient/experiments/runner.py
"""Run an experiment script: `python -m gradient.experiments.runner SCRIPT --url URL
--experiment UUID --params JSON` (the app starts it this way; you can too).

A script is a Python file with

* a docstring: its first line is the title, the rest the description;
* `PARAMETERS`: a dict literal, name -> {"type", "label", "default", "help", "min", "max",
  "options", "required", "when"} ("when": {"other_parameter": value or [values]} shows the
  field only then); types: text, lines (list of str), int, float, bool, ints, floats,
  choice, model, lora, embedding, style (the last four: names of installed ones);
* `def run(ctx, **params)`: does the work through `ctx` (a Context below), talking to the
  running GRADIENT over its API. Everything it renders belongs to the experiment.

Scripts live in GRADIENT (built-in, gradient/experiments/scripts/) and in <data>/scripts/.
They run with your user's rights, like any Python program: only put scripts you trust there.
"""

from __future__ import annotations

import argparse
import base64
import copy
import importlib.util
import io
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from gradient.client import Gradient, GradientError

TYPES = (
    "text", "lines", "int", "float", "bool", "ints", "floats", "choice", "model", "lora",
    "embedding", "style",
)  # fmt: skip


# --------------------------------------------------------------------------- parameters
def _number_list(value: Any, cast) -> list:
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [x for x in str(value).replace(",", " ").split() if x]
    out = []
    for x in items:
        f = float(x)
        if cast is int and not f.is_integer():
            raise ValueError("whole numbers")
        out.append(int(f) if cast is int else f)
    return out


def _convert(kind: str, value: Any) -> Any:
    if kind == "int":
        f = float(value)
        if not f.is_integer():
            raise ValueError("a whole number")
        return int(f)
    if kind == "float":
        return float(value)
    if kind == "bool":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if kind == "lines":
        items = value if isinstance(value, (list, tuple)) else str(value).splitlines()
        return [str(x).strip() for x in items if str(x).strip()]
    if kind == "ints":
        return _number_list(value, int)
    if kind == "floats":
        return _number_list(value, float)
    return str(value)


def coerce(spec: dict[str, dict[str, Any]], given: dict[str, Any]) -> dict[str, Any]:
    """The script's parameters from what was given: converted, defaults filled, checked."""
    out: dict[str, Any] = {}
    errors: list[str] = []
    for name in given:
        if name not in spec:
            errors.append(f"Unknown parameter '{name}'")
    for name, p in spec.items():
        kind = p.get("type", "text")
        label = p.get("label", name)
        raw = given.get(name)
        if raw is None or raw == "" or raw == []:
            if "default" in p:
                out[name] = copy.deepcopy(p["default"])
            elif p.get("required"):
                errors.append(f"{label} is required")
            else:
                out[name] = None
            continue
        try:
            value = _convert(kind, raw)
        except (TypeError, ValueError):
            errors.append(f"{label}: expected {kind}")
            continue
        items = value if isinstance(value, list) else [value]
        if kind in ("int", "float", "ints", "floats"):
            lo, hi = p.get("min"), p.get("max")
            if any((lo is not None and v < lo) or (hi is not None and v > hi) for v in items):
                errors.append(f"{label}: between {lo} and {hi}")
        if kind == "choice" and value not in (p.get("options") or []):
            errors.append(f"{label}: one of {', '.join(map(str, p.get('options') or []))}")
        out[name] = value
    if errors:
        raise ValueError("; ".join(errors))
    return out


# --------------------------------------------------------------------------- the context
class Context:
    """What a script gets: the API client and helpers for its experiment."""

    def __init__(self, client: Gradient, out=None) -> None:
        self.client = client
        self.experiment = client.experiment
        self._out = out or (lambda line: print(line, flush=True))
        self.started = time.time()

    def print(self, *parts: Any) -> None:
        self._out(" ".join(str(p) for p in parts))

    def log(self, message: str, **data: Any) -> None:
        """A line in the script's output and in the experiment's log."""
        self.print(message)
        try:
            self.client.log(message, **data)
        except (GradientError, OSError) as e:
            self.print(f"(could not write to the experiment log: {e})")

    def progress(self, done: int, total: int, what: str = "") -> None:
        elapsed = time.time() - self.started
        eta = elapsed / done * (total - done) if done else 0
        self.print(
            f"[{done}/{total}] {what}" + (f" · about {eta / 60:.0f} min left" if done else "")
        )

    def render(self, **params) -> dict[str, Any]:
        """One text-to-image render; returns its first image: output_id, seed, parameters,
        image (PIL)."""
        from PIL import Image

        response = self.client.render(**params)
        first = response["images"][0]
        data = base64.b64decode(first["image_base64"])
        return {
            "output_id": first.get("output_id"),
            "seed": first.get("seed"),
            "parameters": first.get("parameters") or {},
            "image": Image.open(io.BytesIO(data)).convert("RGB"),
            "png": data,
        }

    def run_info(self) -> dict[str, Any]:
        """What this run runs on: machine (GPU, RAM, versions, time), the models and LoRAs
        it names with their identifiers, the script's version. Empty when run by hand."""
        import os

        run_id = os.environ.get("GRADIENT_RUN_ID")
        if not run_id:
            return {}
        try:
            return self.client.get(f"/scripts/runs/{run_id}/info")
        except (GradientError, OSError):
            return {}

    def save(self, name: str, content: Any) -> None:
        """Keep a file with the experiment: text, bytes, a PIL image (PNG) or JSON data."""
        if hasattr(content, "save") and hasattr(content, "size"):
            buf = io.BytesIO()
            content.save(buf, "PNG")
            data: bytes | str = buf.getvalue()
        elif isinstance(content, (dict, list)):
            data = json.dumps(content, indent=2, default=str)
        else:
            data = content
        self.client.save(name, data)
        self.print(f"saved {name}")


# --------------------------------------------------------------------------- running
def load(path: Path | str):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"gradient_script_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise ImportError(f"{path.name} has no run(ctx, **params)")
    return module


def run_script(path: Path | str, client: Gradient, params: dict[str, Any], out=None) -> Any:
    """Load the script, check its parameters and run it (in this process)."""
    module = load(path)
    values = coerce(getattr(module, "PARAMETERS", {}) or {}, params)
    ctx = Context(client, out)
    return module.run(ctx, **values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a GRADIENT experiment script")
    parser.add_argument("script", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--params", default="{}", help="JSON object")
    args = parser.parse_args(argv)
    client = Gradient(args.url, experiment=args.experiment)
    try:
        run_script(args.script, client, json.loads(args.params))
    except KeyboardInterrupt:
        print("Stopped", flush=True)
        return 130
    except Exception as e:
        traceback.print_exc()
        try:
            client.log(f"Script failed: {type(e).__name__}: {e}")
        except Exception:
            pass
        return 1
    print("Done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
