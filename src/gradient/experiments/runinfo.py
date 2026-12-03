# src/gradient/experiments/runinfo.py
"""What an experiment run ran on, and what it took: recorded with every script run (the
experiment's log and a run-info file in its files, so exports carry it).

* `machine()`: date and time, GRADIENT and package versions, OS, CPU, RAM, GPU(s) and VRAM,
  the performance settings, a cloud notebook when detected (Kaggle, Colab), and an anonymous
  machine id (runs on one computer share it; the computer's name isn't stored).
* `identify(kind, name)`: a model, LoRA or embedding by more than its name: the Hugging Face
  repo and revision it was downloaded from, the sha256 (and the AutoV2 short hash Civitai and
  A1111 show) of a single file, a fingerprint of a folder (its files' names and sizes and its
  configs). File hashes are cached by path, size and modification time.
* `Sampler`: peak VRAM and RAM while a run lasts.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GB = 1024**3
PACKAGES = (
    "torch", "diffusers", "transformers", "accelerate", "peft", "safetensors", "gguf",
    "bitsandbytes", "torchao", "huggingface-hub", "numpy",
)  # fmt: skip
_hash_lock = threading.Lock()


def _gb(n: float | None) -> float | None:
    return None if n is None else round(n / GB, 2)


def _version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        elif system == "Darwin":
            import subprocess

            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            )
            if out.stdout.strip():
                return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _cloud() -> str | None:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    return None


def _gpus() -> list[dict[str, Any]]:
    import torch

    out: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            out.append(
                {
                    "name": props.name,
                    "vram_gb": _gb(total),
                    "vram_free_gb": _gb(free),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append({"name": "Apple GPU (MPS, unified memory)"})
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        out.append({"name": torch.xpu.get_device_name(0)})
    return out


def machine() -> dict[str, Any]:
    """The machine and software a run uses, now."""
    import torch

    from gradient.core.config import get_setting
    from gradient.core.device import get_device
    from gradient.core.version import app_version

    now = dt.datetime.now().astimezone()
    info: dict[str, Any] = {
        "time": now.isoformat(timespec="seconds"),
        "time_utc": now.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "timezone": now.tzname(),
        "gradient": app_version(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_cores": os.cpu_count(),
        "machine_id": hashlib.sha256(platform.node().encode()).hexdigest()[:10],
        "cloud": _cloud(),
        "device": get_device().type,
        "gpus": _gpus(),
        "cuda": torch.version.cuda,
        "packages": {p: v for p in PACKAGES if (v := _version(p))},
        "settings": {
            k: get_setting(f"performance.{k}", None)
            for k in (
                "memory_mode",
                "attention_backend",
                "default_quantization",
                "max_cached_pipelines",
            )  # fmt: skip
        },
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_gb"], info["ram_free_gb"] = _gb(vm.total), _gb(vm.available)
    except Exception:
        pass
    return info


def summary(info: dict[str, Any]) -> str:
    """One line: GPU, RAM, versions (for reports and lists)."""
    gpus = info.get("gpus") or []
    gpu = ", ".join(
        f"{g['name']}" + (f" {g['vram_gb']:.0f} GB" if g.get("vram_gb") else "") for g in gpus
    )
    parts = [
        gpu or f"{info.get('cpu') or 'CPU'} (no GPU)",
        f"{info['ram_gb']:.0f} GB RAM" if info.get("ram_gb") else None,
        info.get("cloud"),
        f"torch {info.get('packages', {}).get('torch', '?')}",
        f"diffusers {info.get('packages', {}).get('diffusers', '?')}",
        f"GRADIENT {info.get('gradient')}",
    ]
    return " · ".join(p for p in parts if p)


# --------------------------------------------------------------------------- identifiers
def _cache_path() -> Path:
    from gradient.core.config import get_data_dir

    return get_data_dir() / "cache" / "file_hashes.json"


def file_sha256(path: Path) -> str:
    """sha256 of a file, cached (path, size, mtime) across runs: a model is hashed once."""
    stat = path.stat()
    key, stamp = str(path.resolve()), [stat.st_size, stat.st_mtime_ns]
    cache_file = _cache_path()
    with _hash_lock:
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
        hit = cache.get(key)
        if hit and hit[:2] == stamp:
            return hit[2]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024**2):
            digest.update(chunk)
    sha = digest.hexdigest()
    with _hash_lock:
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
        cache[key] = [*stamp, sha]
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(cache_file)
    return sha


def folder_fingerprint(path: Path) -> str:
    """A folder model's fingerprint: its files' relative names and sizes and its JSON configs
    (cheap; two folders with the same files and configs get the same one)."""
    digest = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts):
        rel = f.relative_to(path).as_posix()
        digest.update(f"{rel}:{f.stat().st_size}\n".encode())
        if f.suffix == ".json" and f.stat().st_size < 4 * 1024**2:
            digest.update(f.read_bytes())
    return digest.hexdigest()


TYPES = {"model": ("diffusers", "checkpoints"), "lora": ("lora",), "embedding": ("embeddings",)}


def identify(kind: str, name: str) -> dict[str, Any]:
    """A model, LoRA or embedding by its source and content (see the module docstring)."""
    from gradient.model_manager import manifest
    from gradient.model_manager.inventory import find_model_path, manifest_key

    out: dict[str, Any] = {"kind": kind, "name": name}
    for model_type in TYPES.get(kind, ()):
        path = find_model_path(name, model_type)
        if path is None:
            continue
        out["type"] = model_type
        meta = manifest.get_entry(manifest_key(model_type, name)) or {}
        for k in ("repo_id", "revision", "catalog_id", "url", "family", "quantization"):
            if meta.get(k):
                out[k] = meta[k]
        if meta.get("denoiser_weights") is False:
            out["for_gguf"] = True
        try:
            if path.is_file():
                out["size_gb"] = _gb(path.stat().st_size)
                sha = file_sha256(path)
                out["sha256"], out["autov2"] = sha, sha[:10].upper()
            else:
                out["size_gb"] = _gb(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()))
                out["fingerprint"] = folder_fingerprint(path)[:16]
        except OSError as e:
            out["error"] = str(e)
        return out
    out["missing"] = True
    return out


def identify_params(spec: dict[str, dict[str, Any]], values: dict[str, Any]) -> list[dict]:
    """The models, LoRAs and embeddings a script's parameters name, identified."""
    found: list[dict] = []
    for name, field in (spec or {}).items():
        kind = field.get("type")
        if kind not in TYPES or not values.get(name):
            continue
        value = values[name]
        for item in value if isinstance(value, list) else [value]:
            try:
                found.append({"parameter": name, **identify(kind, str(item))})
            except Exception as e:  # never stop a run for this
                found.append({"parameter": name, "kind": kind, "name": item, "error": str(e)})
    return found


# --------------------------------------------------------------------------- peaks
class Sampler:
    """Peak memory while a run lasts, sampled every couple of seconds: VRAM in use on the
    GPU (all processes) and what PyTorch allocated here; RAM of this server and of the
    script's process, and the least RAM left free on the machine."""

    def __init__(self, pid: int | None = None, every: float = 2.0) -> None:
        self.pid, self.every = pid, every
        self.peak: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.started = time.time()

    def _max(self, key: str, value: float | None) -> None:
        if value is not None:
            self.peak[key] = max(self.peak.get(key, 0.0), value)

    def _sample(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                self._max("gpu_used_gb", _gb(total - free))
        except Exception:
            pass
        try:
            import psutil

            self._max("server_ram_gb", _gb(psutil.Process().memory_info().rss))
            if self.pid:
                child = psutil.Process(self.pid)
                rss = child.memory_info().rss + sum(
                    c.memory_info().rss for c in child.children(recursive=True)
                )
                self._max("script_ram_gb", _gb(rss))
            free = _gb(psutil.virtual_memory().available)
            if free is not None:
                low = self.peak.get("ram_free_min_gb")
                self.peak["ram_free_min_gb"] = free if low is None else min(low, free)
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            self._sample()

    def start(self) -> Sampler:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="run-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._sample()
        try:
            import torch

            if torch.cuda.is_available():
                self.peak["torch_allocated_gb"] = _gb(torch.cuda.max_memory_allocated())
                self.peak["torch_reserved_gb"] = _gb(torch.cuda.max_memory_reserved())
        except Exception:
            pass
        return {k: round(v, 2) for k, v in self.peak.items()}
