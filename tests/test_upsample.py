# tests/test_upsample.py
"""Prompt upsampling: FLUX.3's prompt upsampler (or any model given its system prompts), run
locally with transformers or on an Ollama / OpenAI-compatible server."""

import json

import pytest

from gradient.ai import upsample as up


@pytest.fixture(scope="module")
def tiny_pup(workspace):
    from helpers import build_tiny_pup

    target = workspace / "models" / "vision" / "tiny-pup"
    if not target.exists():
        build_tiny_pup(target)
    yield "tiny-pup"
    up.unload()


def test_local_upsampler_end_to_end(client, tiny_pup):
    r = client.post("/api/v1/prompts/upsample", json={"prompt": "a red fox", "max_tokens": 16})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["backend"] == "local" and out["model"] == tiny_pup and out["mode"] == "t2i"
    assert (
        out["system_prompt_from"] == tiny_pup and out["prompt"] and out["original"] == "a red fox"
    )
    assert client.get("/api/v1/prompts/upsamplers").json()["local"] == [tiny_pup]
    # it shows in memory and is freed with the vision models
    freed = client.post("/api/v1/system/unload", json={"targets": ["vision"]}).json()
    assert any("upsampler" in name for name in freed["freed"]["vision"])


def test_the_pups_system_prompt_goes_first(client, tiny_pup, monkeypatch):
    seen = {}

    def fake(name, system, prompt, max_tokens):
        seen.update(name=name, system=system, prompt=prompt)
        return '<think>x</think>Caption: A fox sign that reads "OPEN"'

    monkeypatch.setattr(up, "_local", fake)
    out = up.upsample(up.UpsampleRequest(prompt="a fox sign 'OPEN'"))
    assert seen["system"].startswith("You write detailed prompts") and seen["name"] == tiny_pup
    assert out.prompt == 'A fox sign that reads "OPEN"'  # thinking and label gone, quotes kept
    given = up.upsample(up.UpsampleRequest(prompt="x", system_prompt="Be brief."))
    assert seen["system"] == "Be brief." and given.system_prompt_from == "given"


def test_server_backends_send_the_cards_decoding(tiny_pup, monkeypatch):
    posts = []

    class Response:
        status_code = 200

        def __init__(self, body):
            self.body = body

        def json(self):
            if "/api/chat" in self.body["url"]:
                return {"message": {"content": "A detailed fox."}}
            return {"choices": [{"message": {"content": "A detailed fox."}}]}

    class Client:
        def __init__(self, timeout):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json, headers=None):
            posts.append({"url": url, **json})
            return Response({"url": url})

    monkeypatch.setattr(up.httpx, "Client", Client)
    for backend in ("ollama", "openai"):
        out = up.upsample(up.UpsampleRequest(prompt="a fox", backend=backend, model="pup-gguf"))
        assert out.prompt == "A detailed fox." and out.backend == backend
    ollama, openai = posts
    assert ollama["messages"][0]["role"] == "system" and ollama["think"] is False
    assert ollama["options"]["temperature"] == 0 and ollama["options"]["presence_penalty"] == 1.5
    assert openai["presence_penalty"] == 1.5 and openai["chat_template_kwargs"] == {
        "enable_thinking": False
    }
    assert openai["messages"][1] == {"role": "user", "content": "a fox"}


def test_system_prompt_files(tmp_path):
    f = tmp_path / "system_prompts.json"
    f.write_text(json.dumps({"t2i": {"system": "A"}, "i2i": ["B", "C"], "x": 3}))
    assert up._read_prompts(f) == {"t2i": "A", "i2i": "B\nC"}


def test_no_upsampler_says_what_to_do(client, workspace, monkeypatch):
    monkeypatch.setattr(up, "local_pups", lambda: [])
    r = client.post("/api/v1/prompts/upsample", json={"prompt": "a fox"})
    assert r.status_code == 400 and "Models tab" in r.json()["detail"]


def test_upsampler_experiment(client, tiny_sd, tiny_pup, tiny_vision, workspace):
    """Two versions of each request (as written, upsampled) with the same seeds; adherence to
    the request (CLIP), variety (spatial DINO), quoted text, prompts saved."""
    import csv
    import io

    from helpers import build_tiny_clip
    from test_scripts import _client

    from gradient.experiments.runner import run_script
    from gradient.experiments.scripts import find

    if not (workspace / "models" / "vision" / "clip-tiny").exists():
        build_tiny_clip(workspace / "models" / "vision" / "clip-tiny")
    g = _client(client)
    exp = g.start_experiment("Upsampler test")
    summary = run_script(
        find("builtin.prompt_upsampler")["path"],
        g,
        {
            "model": tiny_sd,
            "requests": 'a red fox\na shop sign that says "OPEN"',
            "upsamplers": "local",
            "seeds": 2,
            "size": 64,
            "steps": 2,
            "guidance": 5.0,
            "clip_model": "clip-tiny",
            "dino_model": "dinov2-tiny",
            "dino_grid": 2,
        },
        out=lambda line: None,
    )
    arms = {a["version"]: a for a in summary["arms"]}
    assert set(arms) == {"as written", "local"}
    up_arm = arms["local"]
    assert len(up_arm["adherence_gain"]) == 3 and 0 <= up_arm["better_share"][0] <= 1
    assert "variety_change" in up_arm and up_arm["quoted_kept"][1] == 1
    detail = client.get(f"/api/v1/experiments/{exp['uuid']}").json()
    names = {f["name"] for f in detail["files"]}
    assert {"report.md", "results.csv", "prompts.json", "prompts.md", "sheet-1.png"} <= names
    assert detail["images"] == 2 * 2 * 2
    rows = list(
        csv.DictReader(
            io.StringIO(client.get(f"/api/v1/experiments/{exp['uuid']}/files/results.csv").text)
        )
    )
    seeds = {(r["request_index"], r["seed"]) for r in rows}
    assert len(rows) == 8 and len(seeds) == 4  # both versions of a request share each seed
    report = client.get(f"/api/v1/experiments/{exp['uuid']}/files/report.md").text
    assert "| as written |" in report and "| local |" in report and "Per request" in report
    client.delete(f"/api/v1/experiments/{exp['uuid']}")
