# src/gradient/client.py
"""A small client for GRADIENT's API, for scripts and notebooks (standard library only).

    from gradient.client import Gradient

    g = Gradient("http://127.0.0.1:8000", experiment=None)
    exp = g.start_experiment("Linked noise", "Do small renders predict the big one?")
    out = g.render(model_id="sd15", prompt="a lighthouse", seed=1, width=512, height=512)
    png = g.image(out["images"][0]["output_id"])
    g.save("notes.md", "# What I saw\\n...")

With `experiment` set (start_experiment sets it), every request carries the
`X-Gradient-Experiment` header: the jobs it queues belong to that experiment whatever is
active in the app.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8000"


class GradientError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class Gradient:
    def __init__(
        self,
        url: str = DEFAULT_URL,
        experiment: str | None = None,
        timeout: float = 6 * 3600,
        transport=None,
    ) -> None:
        """`transport(method, path, body, headers) -> (status, bytes)` replaces HTTP (tests)."""
        self.url = url.rstrip("/")
        self.experiment = experiment
        self.timeout = timeout
        self._transport = transport

    # ------------------------------------------------------------------ plumbing
    def request(
        self,
        method: str,
        path: str,
        json_body: Any = None,
        data: bytes | None = None,
        content_type: str | None = None,
        params: dict[str, Any] | None = None,
        raw: bool = False,
    ) -> Any:
        path = "/api/v1" + path if not path.startswith("/api/") else path
        if params:
            path += "?" + urllib.parse.urlencode(
                {k: str(v).lower() if isinstance(v, bool) else v for k, v in params.items()}
            )
        headers = {"Accept": "application/json"}
        if self.experiment:
            headers["X-Gradient-Experiment"] = self.experiment
        body = data
        if json_body is not None:
            body = json.dumps(json_body).encode()
            headers["Content-Type"] = "application/json"
        elif data is not None:
            headers["Content-Type"] = content_type or "application/octet-stream"
        if self._transport is not None:
            status, payload = self._transport(method, path, body, headers)
        else:
            req = urllib.request.Request(self.url + path, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status, payload = resp.status, resp.read()
            except urllib.error.HTTPError as e:
                status, payload = e.code, e.read()
        if status >= 400:
            try:
                detail = json.loads(payload).get("detail", payload.decode("utf-8", "replace"))
            except ValueError:
                detail = payload.decode("utf-8", "replace")
            raise GradientError(status, str(detail))
        if raw:
            return payload
        return json.loads(payload) if payload else None

    def get(self, path: str, **params) -> Any:
        return self.request("GET", path, params=params or None)

    def post(self, path: str, body: Any = None, **params) -> Any:
        return self.request("POST", path, json_body=body if body is not None else {}, params=params)

    # ------------------------------------------------------------------ generation
    def render(self, **params) -> dict[str, Any]:
        """Text-to-image (queued like any render; waits). Returns the response: `images` with
        `output_id`, `seed`, `parameters` (base64 too: use image() for the saved file)."""
        return self.post("/generate/text-to-image", params)

    def image(self, output_id: int) -> bytes:
        """The saved image file (PNG with its settings)."""
        return self.request("GET", f"/history/outputs/{output_id}/image", raw=True)

    def lab(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """A Lab tool, e.g. lab("sensitivity", {...}) → POST /lab/sensitivity."""
        return self.post(f"/lab/{path.lstrip('/')}", body)

    def embed(
        self,
        images: list[bytes] = (),
        output_ids: list[int] = (),
        model: str | None = None,
        spatial: int | None = None,
    ) -> dict[str, Any]:
        """DINO (or CLIP/SigLIP) embeddings of images or gallery images (L2-normalized);
        `spatial`: also DINO's patch features pooled to a spatial x spatial grid of cells."""
        body: dict[str, Any] = {
            "images": [base64.b64encode(b).decode() for b in images],
            "output_ids": list(output_ids),
            "feature_model": model,
        }
        if spatial:
            body["spatial"] = spatial
        return self.post("/lab/embed", body)

    def models(self) -> list[dict[str, Any]]:
        """Installed image models (diffusers folders and single-file checkpoints)."""
        return self.get("/models/local", type="diffusers") + self.get(
            "/models/local", type="checkpoints"
        )

    # ------------------------------------------------------------------ experiments
    def start_experiment(self, name: str, question: str = "", activate: bool = False) -> dict:
        """A new experiment; this client's requests belong to it from now on."""
        exp = self.post("/experiments", {"name": name, "question": question, "activate": activate})
        self.experiment = exp["uuid"]
        return exp

    def save(self, name: str, content: bytes | str, experiment: str | None = None) -> dict:
        """A file (report, table, picture) in the experiment's files/ folder, exported with it."""
        exp = experiment or self.experiment
        if not exp:
            raise ValueError("No experiment: start_experiment() first")
        data = content.encode() if isinstance(content, str) else content
        return self.request("POST", f"/experiments/{exp}/files", data=data, params={"name": name})

    def log(self, message: str, experiment: str | None = None, **data) -> None:
        """A line in the experiment's log."""
        exp = experiment or self.experiment
        if exp:
            self.post(f"/experiments/{exp}/log", {"message": message, "data": data})

    def wait_idle(self, poll: float = 1.0, timeout: float | None = None) -> None:
        """Until the queue has no queued or running jobs."""
        end = time.time() + (timeout or self.timeout)
        while time.time() < end:
            jobs = self.get("/queue")["jobs"]
            if not any(j["status"] in ("queued", "running") for j in jobs):
                return
            time.sleep(poll)
        raise TimeoutError("The queue didn't finish")
