# src/gradient/cloud.py
"""Run GRADIENT experiments on Kaggle, Colab or any headless machine, from a notebook.

Standard library only: the notebook's own Python imports it (from the cloned repo's src/)
while GRADIENT itself runs in its own environment (install.sh's .venv), headless, driven
through its API from the notebook. No web UI is opened: that keeps within Colab's free tier
rules, and a Kaggle notebook can run it unattended ("Save Version → Save & Run All").

    from gradient import cloud
    servers = cloud.start("/kaggle/temp/GRADIENT")          # one GRADIENT per GPU
    g = servers[0].client
    cloud.download(g, catalog_id="sdxl-base")
    run = cloud.run(g, "builtin.linked_noise", {"model": "...", "size": 1024})
    cloud.export(g, run["experiment"])                        # a zip to import at home

Each run records the machine (GPU, VRAM, RAM, versions, Kaggle/Colab), so imported runs are
told apart from local ones.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gradient.client import Gradient, GradientError


def where() -> str:
    """'kaggle', 'colab' or 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "colab"
    return "local"


def folders(base: str | Path | None = None, models: str | Path | None = None) -> dict[str, Path]:
    """Where models, data, outputs and exports go. Kaggle: the large scratch disk for
    everything but the exports, which go to /kaggle/working (kept, ~20 GB, few files).
    Colab: /content (exports too; copy them to Drive to keep them)."""
    place = where()
    if base is not None:
        work, exports = Path(base), Path(base) / "exports"
    elif place == "kaggle":
        scratch = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("/tmp")
        work, exports = scratch / "gradient-work", Path("/kaggle/working")
    elif place == "colab":
        work, exports = Path("/content/gradient-work"), Path("/content/gradient-exports")
    else:
        work, exports = Path.cwd() / "gradient-work", Path.cwd() / "gradient-exports"
    out = {
        "models": Path(models) if models else work / "models",
        "data": work / "data",
        "outputs": work / "outputs",
        "exports": exports,
    }
    for path in out.values():
        path.mkdir(parents=True, exist_ok=True)
    return out


def hf_token() -> str | None:
    """A Hugging Face token: HF_TOKEN, else the notebook's secrets (Kaggle: Add-ons → Secrets;
    Colab: the key icon), named HF_TOKEN."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        return UserSecretsClient().get_secret("HF_TOKEN") or None
    except Exception:
        pass
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        return userdata.get("HF_TOKEN") or None
    except Exception:
        return None


def gpus() -> list[str]:
    """The NVIDIA GPUs (names), from nvidia-smi; empty without one."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port")


@dataclass
class Server:
    """A headless GRADIENT on one GPU (or none)."""

    port: int
    gpu: int | None
    process: subprocess.Popen
    log: Path
    client: Gradient = field(init=False)

    def __post_init__(self) -> None:
        self.client = Gradient(f"http://127.0.0.1:{self.port}")
        self.client.timeout = 6 * 3600  # a render or a script may take long

    def wait(self, timeout: float = 600) -> Server:
        end = time.time() + timeout
        while time.time() < end:
            if self.process.poll() is not None:
                raise RuntimeError(f"GRADIENT stopped; see {self.log}:\n{_tail(self.log)}")
            try:
                self.client.get("/system/info")
                return self
            except (GradientError, OSError):
                time.sleep(2)
        raise TimeoutError(f"GRADIENT didn't answer on port {self.port}; see {self.log}")

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()


def _tail(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def start(
    repo: str | Path,
    gpu_ids: list[int] | None = None,
    port: int = 8000,
    base: str | Path | None = None,
    env: dict[str, str] | None = None,
    wait: bool = True,
    models: str | Path | None = None,
) -> list[Server]:
    """Start GRADIENT from an installed checkout (`install.sh --no-frontend`), one server per
    GPU (default: all; e.g. Kaggle's two T4s run two experiments at once), on ports from
    `port`. Each GPU's server keeps its own data folder; models are shared (`models`: another
    folder for them, e.g. on Google Drive so a Colab session doesn't download them again)."""
    repo = Path(repo)
    python = repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        raise FileNotFoundError(f"{python} not found: run install.sh in {repo} first")
    dirs = folders(base, models)
    if gpu_ids is None:
        gpu_ids = list(range(len(gpus()))) or [None]  # type: ignore[list-item]
    token = hf_token()
    servers = []
    for i, gpu in enumerate(gpu_ids):
        p = _free_port(port + i)
        data = dirs["data"] if i == 0 else dirs["data"].with_name(f"data-gpu{gpu}")
        outputs = dirs["outputs"] if i == 0 else dirs["outputs"].with_name(f"outputs-gpu{gpu}")
        data.mkdir(parents=True, exist_ok=True)
        outputs.mkdir(parents=True, exist_ok=True)
        e = {
            **os.environ,
            "GRADIENT_MODEL_DIR": str(dirs["models"]),
            "GRADIENT_DATA_DIR": str(data),
            "GRADIENT_OUTPUTS_DIR": str(outputs),
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONUNBUFFERED": "1",
            **(env or {}),
        }
        if token:
            e["HF_TOKEN"] = token
        if gpu is not None:
            e["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = data / "server.log"
        with log.open("wb") as out:
            process = subprocess.Popen(
                [str(python), "-m", "gradient.cli", "serve", "--host", "127.0.0.1"]
                + ["--port", str(p)],
                cwd=str(repo),
                env=e,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        servers.append(Server(p, gpu, process, log))
    if wait:
        for s in servers:
            s.wait()
            info = s.client.get("/system/info")
            print(f"GRADIENT {info.get('version', '')} on port {s.port}: {_device(info)}")
    return servers


def _device(info: dict) -> str:
    dev = info.get("device") or {}
    if not isinstance(dev, dict):
        return str(dev)
    if not dev.get("name"):
        return f"{dev.get('device', '?')} (no GPU)"
    text = f"{dev['name']} {dev.get('total_vram_gb', '?')} GB"
    if dev.get("bf16") is False:  # T4, V100...: DiT models (FLUX, SD 3.5) run in fp16 there
        text += ", no bf16: FLUX-type models run in fp16"
    return text


def download(
    client: Gradient,
    catalog_id: str | None = None,
    repo_id: str | None = None,
    files: list[str] | None = None,
    model_type: str | None = None,
    without_denoiser: bool = False,
    every: float = 10,
    **extra: Any,
) -> dict[str, Any]:
    """Download a model (a catalog id, or a Hub repo / files of it) and wait for it; the
    job's "model" is the installed name (a catalog download keeps the repo's name)."""
    body: dict[str, Any] = {"without_denoiser": without_denoiser, **extra}  # e.g. allow_patterns
    for key, value in (
        ("catalog_id", catalog_id),
        ("repo_id", repo_id),
        ("files", files),
        ("model_type", model_type),
    ):
        if value:
            body[key] = value
    job = client.post("/models/downloads", body)
    last = -1.0
    while job["status"] not in ("completed", "failed", "cancelled"):
        time.sleep(every)
        job = client.get(f"/models/downloads/{job['id']}")
        done = job.get("downloaded_bytes") or 0
        total = job.get("total_bytes") or 0
        if total and done / total - last >= 0.1:
            last = done / total
            print(f"  {job['name']}: {done / 1024**3:.1f} / {total / 1024**3:.1f} GB")
    if job["status"] != "completed":
        raise RuntimeError(f"{job['name']}: {job['status']} {job.get('error') or ''}")
    job["model"] = Path(job.get("target_path") or "").name
    print(f"Downloaded {job['name']} as {job['model']}")
    return job


def smoke(client: Gradient, model: str, size: int = 512, steps: int = 4, **params: Any) -> dict:
    """One quick render to see that a model works on this GPU: a black or flat image is what
    fp16 overflow looks like (FLUX-type models on GPUs without bf16, e.g. T4s)."""
    import base64
    import io

    t = time.time()
    r = client.render(model_id=model, prompt="a red apple on a wooden table", width=size,
                      height=size, num_inference_steps=steps, seed=1, **params)  # fmt: skip
    image = r["images"][0]
    out: dict[str, Any] = {"model": model, "seconds": round(time.time() - t, 1), "ok": True}
    try:
        from PIL import Image, ImageStat

        img = Image.open(io.BytesIO(base64.b64decode(image["image_base64"]))).convert("L")
        stat = ImageStat.Stat(img)
        out["mean"], out["std"] = round(stat.mean[0], 1), round(stat.stddev[0], 1)
        out["ok"] = stat.stddev[0] > 3 and stat.mean[0] > 3
    except ImportError:
        pass
    p = image.get("parameters") or {}
    out["dtype"], out["memory_mode"] = p.get("dtype"), p.get("memory_mode")
    note = "" if out["ok"] else "  ← black or flat: try another precision (e.g. gguf or 8-bit)"
    print(f"{model}: {out['seconds']} s, {out.get('dtype')}, {out.get('memory_mode')}{note}")
    return out


def run(
    client: Gradient,
    script: str,
    params: dict[str, Any],
    experiment: str | None = None,
    every: float = 15,
    show: bool = True,
) -> dict[str, Any]:
    """Run an experiment script (e.g. "builtin.linked_noise") and wait, printing its output;
    returns the finished run (its experiment, stats and machine)."""
    view = client.post(f"/scripts/{script}/run", {"params": params, "experiment": experiment})
    if show and view.get("machine"):
        print(f"{view['title']} on {view['machine']}")
    printed: list[str] = []
    while True:
        view = client.get(f"/scripts/runs/{view['id']}")
        lines = view.get("tail") or []
        if show:
            for line in _new_lines(printed, lines):
                print("  " + line)
            printed = lines
        if view["status"] != "running":
            break
        time.sleep(every)
    if show and view.get("stats"):
        print(f"{view['status']}: {view['stats']}")
    if view["status"] != "done":
        raise RuntimeError(f"The script {view['status']}: see the output above")
    return view


def run_all(
    servers: list[Server], jobs: list[dict[str, Any]], names: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """Several runs ({"script", "params"[, "experiment"]}) spread over the servers (one GPU
    each), one at a time per server; returns the finished runs in job order (or the error).
    `names`: catalog id → installed name; parameter values that are a catalog id are replaced
    (so jobs can name models by catalog id)."""
    import queue
    import threading

    todo: queue.Queue = queue.Queue()
    for i, job in enumerate(jobs):
        todo.put((i, job))
    results: list[dict[str, Any]] = [{} for _ in jobs]

    def worker(server: Server) -> None:
        while True:
            try:
                i, job = todo.get_nowait()
            except queue.Empty:
                return
            label = f"[GPU {server.gpu if server.gpu is not None else '-'} · job {i + 1}]"
            job = {**job, "params": _named(job["params"], names or {})}
            print(f"{label} {job['script']} {job.get('params')}")
            try:
                view = run(server.client, job["script"], job["params"], job.get("experiment"),
                           show=False)  # fmt: skip
                results[i] = {**view, "server": servers.index(server)}
                print(f"{label} done: {view.get('stats')}")
            except Exception as e:
                results[i] = {"error": str(e)}
                print(f"{label} failed: {e}")

    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in servers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _named(params: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    def one(v: Any) -> Any:
        return names.get(v, v) if isinstance(v, str) else v

    return {k: [one(x) for x in v] if isinstance(v, list) else one(v) for k, v in params.items()}


def export_all(
    servers: list[Server], results: list[dict[str, Any]], dest: str | Path | None = None
) -> list[Path]:
    """Export the experiments of run_all's results (each from the server that ran it)."""
    paths = []
    for result in results:
        if "experiment" not in result:
            print("skipped (failed):", result.get("error"))
            continue
        paths.append(export(servers[result.get("server", 0)].client, result["experiment"], dest))
    return paths


def _new_lines(before: list[str], now: list[str]) -> list[str]:
    """The lines of `now` after what `before` ended with (the output is a moving tail)."""
    if not before:
        return now
    for overlap in range(min(len(before), len(now)), 0, -1):
        if now[:overlap] == before[-overlap:]:
            return now[overlap:]
    return now


def export(
    client: Gradient, experiment: str, dest: str | Path | None = None, images: bool = True
) -> Path:
    """The experiment as a zip in `dest` (default: the exports folder): import it at home
    (Gallery → Experiments → Import)."""
    dest = Path(dest) if dest else folders()["exports"]
    dest.mkdir(parents=True, exist_ok=True)
    data = client.request(
        "GET", f"/experiments/{experiment}/export", params={"images": images}, raw=True
    )
    name = client.get(f"/experiments/{experiment}").get("slug") or experiment
    path = dest / f"{name}-{where()}-{time.strftime('%Y%m%d-%H%M%S')}.gradient-experiment.zip"
    path.write_bytes(data)
    print(f"Exported {path} ({len(data) / 1024**2:.1f} MB)")
    return path
