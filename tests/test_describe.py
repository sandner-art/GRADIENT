# tests/test_describe.py
"""Describing a picture: Ollama and OpenAI-compatible servers (fakes on a local port) and
the local transformers path (a stand-in model)."""

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch
from PIL import Image

from gradient.ai import describe as d


def _png(size=(1500, 800)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 120, 40)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class FakeServer:
    """Ollama's /api/* and an OpenAI-compatible /v1/* on one port, recording requests."""

    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, data, status=200):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.requests.append((self.path, {}))
                if self.path == "/api/tags":
                    self._send({"models": [{"name": "llama3:8b"}, {"name": "gemma4:e4b"}]})
                elif self.path == "/v1/models":
                    self._send({"data": [{"id": "joycaption"}]})
                else:
                    self._send({"error": "not found"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                if self.path == "/api/show":
                    caps = (
                        ["completion", "vision"]
                        if body["model"].startswith("gemma")
                        else ["completion"]
                    )
                    self._send({"capabilities": caps})
                elif self.path == "/api/chat":
                    self._send(
                        {
                            "message": {
                                "role": "assistant",
                                "content": "This image shows an orange field at dusk.",
                            }
                        }
                    )
                elif self.path == "/v1/chat/completions":
                    self._send(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": '"<think>hm</think> A copper teapot, studio light"'
                                    }
                                }
                            ]
                        }
                    )
                else:
                    self._send({"error": "not found"}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def fake(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(d, "_urls", lambda: (server.url, server.url + "/v1"))
    yield server
    server.close()


def test_clean():
    assert d.clean("This image shows a red barn.") == "A red barn."
    assert d.clean('<think>x</think>\n"a cat,\n on a mat"') == "A cat, on a mat"
    assert d.clean("  ") == ""
    assert set(d.INSTRUCTIONS) == {"prompt", "tags", "detailed", "scene"}


def test_ollama(fake):
    models = d.list_vision_models()
    assert models.ollama == ["gemma4:e4b"] and models.openai == ["joycaption"]
    out = d.describe(d.DescribeRequest(image_base64=_png(), backend="ollama"))
    assert out.model == "gemma4:e4b" and out.text == "An orange field at dusk."
    path, body = fake.requests[-1]
    assert path == "/api/chat" and body["stream"] is False
    msg = body["messages"][0]
    assert msg["content"] == d.INSTRUCTIONS["prompt"]
    sent = Image.open(io.BytesIO(base64.b64decode(msg["images"][0])))
    assert max(sent.size) == d.MAX_SIDE  # sent smaller


def test_openai_compatible(fake, client):
    r = client.post(
        "/api/v1/describe",
        json={
            "image_base64": "data:image/png;base64," + _png((64, 64)),
            "backend": "openai",
            "style": "tags",
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "A copper teapot, studio light" and r.json()["model"] == "joycaption"
    path, body = fake.requests[-1]
    content = body["messages"][0]["content"]
    assert path == "/v1/chat/completions" and content[0]["text"] == d.INSTRUCTIONS["tags"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    models = client.get("/api/v1/describe/models").json()
    assert models["ollama"] == ["gemma4:e4b"]


def test_no_server_is_a_clear_error(monkeypatch, client):
    monkeypatch.setattr(d, "_urls", lambda: ("http://127.0.0.1:9", "http://127.0.0.1:9/v1"))
    r = client.post("/api/v1/describe", json={"image_base64": _png((32, 32)), "backend": "ollama"})
    assert r.status_code == 400 and "ollama" in r.json()["detail"].lower()
    models = client.get("/api/v1/describe/models").json()
    assert models["ollama"] is None and "ollama" in models["errors"]


def test_local_model_path(monkeypatch):
    """The transformers path with a stand-in processor and model."""

    class Processor:
        def apply_chat_template(self, messages, add_generation_prompt):
            assert messages[0]["content"][0] == {"type": "image"} and add_generation_prompt
            return "<image> describe"

        def __call__(self, text, images, return_tensors):
            assert images[0].size == (64, 64)

            class Inputs(dict):
                def to(self, device):
                    return self

            return Inputs(input_ids=torch.tensor([[1, 2, 3]]), pixel_values=torch.zeros(1, 3, 8, 8))

        def batch_decode(self, ids, skip_special_tokens):
            assert ids.tolist() == [[7, 8]]
            return ["The image depicts a small orange square."]

    class Model:
        device, dtype = "cpu", torch.float32

        def generate(self, **kw):
            assert kw["max_new_tokens"] == 200
            return torch.tensor([[1, 2, 3, 7, 8]])

    monkeypatch.setattr(d, "load_local", lambda name: (Processor(), Model()))
    out = d.describe(
        d.DescribeRequest(image_base64=_png((64, 64)), backend="local", model="smolvlm")
    )
    assert out.text == "A small orange square." and out.backend == "local"
