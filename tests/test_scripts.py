# tests/test_scripts.py
"""Experiment scripts: parameters, the API client, files, the runner, the linked-noise script."""

import csv
import io
import json
import time
import zipfile

import pytest

from gradient.client import Gradient
from gradient.experiments.runner import coerce

BASE = {"width": 64, "height": 64, "num_inference_steps": 2, "prompt": "a red fox"}


def _client(client, experiment=None) -> Gradient:
    """The API client over the test app instead of HTTP."""

    def transport(method, path, body, headers):
        r = client.request(method, path, content=body, headers=headers)
        return r.status_code, r.content

    return Gradient("http://testserver", experiment=experiment, transport=transport)


def test_coerce_parameters():
    spec = {
        "model": {"type": "model", "required": True},
        "n": {"type": "int", "default": 4, "min": 1, "max": 10},
        "w": {"type": "floats", "default": [0.5]},
        "f": {"type": "ints", "default": [2]},
        "lines": {"type": "lines", "default": []},
        "on": {"type": "bool", "default": False},
        "mode": {"type": "choice", "options": ["a", "b"], "default": "a"},
    }
    out = coerce(
        spec, {"model": "sd", "n": "7", "w": "0.25, 1", "f": [2, 4.0], "lines": "x\n\n y "}
    )
    assert out == {
        "model": "sd",
        "n": 7,
        "w": [0.25, 1.0],
        "f": [2, 4],
        "lines": ["x", "y"],
        "on": False,
        "mode": "a",
    }
    with pytest.raises(ValueError) as e:
        coerce(spec, {"n": 11, "mode": "c", "extra": 1, "f": "2.5"})
    text = str(e.value)
    assert "model is required" in text and "n: between 1 and 10" in text
    assert "mode: one of a, b" in text and "Unknown parameter 'extra'" in text
    assert "f: expected ints" in text


def test_header_experiment_and_files(client, tiny_sd):
    g = _client(client)
    active = client.post("/api/v1/experiments", json={"name": "Active one"}).json()
    exp = g.start_experiment("Scripted", "header routing")
    assert client.get("/api/v1/experiments").json()["active"] == active["uuid"]  # unchanged
    out = g.render(**BASE, model_id=tiny_sd, seed=3)
    detail = client.get(f"/api/v1/experiments/{exp['uuid']}").json()
    assert detail["images"] == 1 and detail["run_list"][0]["run_type"] == "text_to_image"
    assert client.get(f"/api/v1/experiments/{active['uuid']}").json()["images"] == 0
    assert g.image(out["images"][0]["output_id"]).startswith(b"\x89PNG")

    g.save("notes.md", "# Notes\nfox")
    g.log("halfway", step=1)
    detail = client.get(f"/api/v1/experiments/{exp['uuid']}").json()
    assert [f["name"] for f in detail["files"]] == ["notes.md"]
    assert detail["log"][-1]["event"] == "message" and detail["log"][-1]["data"] == {"step": 1}
    r = client.get(f"/api/v1/experiments/{exp['uuid']}/files/notes.md")
    assert r.status_code == 200 and r.content == b"# Notes\nfox"
    bad = client.post(
        f"/api/v1/experiments/{exp['uuid']}/files", params={"name": "../x"}, content=b"x"
    )
    assert bad.status_code == 400

    # files travel with the export and come back on import
    z = client.get(f"/api/v1/experiments/{exp['uuid']}/export", params={"images": False}).content
    assert "files/notes.md" in zipfile.ZipFile(io.BytesIO(z)).namelist()
    new = client.post(
        "/api/v1/experiments/import", content=z, headers={"Content-Type": "application/zip"}
    ).json()
    assert [f["name"] for f in new["files"]] == ["notes.md"]
    for e in (active, exp, new):
        client.delete(f"/api/v1/experiments/{e['uuid']}")
    client.post("/api/v1/experiments/deactivate")


def test_listing_and_running_a_script_process(client, workspace):
    folder = workspace / "data" / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "hello.py").write_text(
        '"""Say hello\n\nPrints a greeting a few times."""\n'
        'PARAMETERS = {"times": {"type": "int", "default": 2, "min": 1, "max": 5}}\n'
        "def run(ctx, times):\n"
        "    for i in range(times):\n"
        "        ctx.print('hello', i + 1)\n",
        encoding="utf-8",
    )
    (folder / "broken.py").write_text("PARAMETERS = {'x': {'type': 'colour'}}\n", encoding="utf-8")
    listed = client.get("/api/v1/scripts").json()
    by_id = {s["id"]: s for s in listed["scripts"]}
    assert by_id["builtin.linked_noise"]["parameters"]["factors"]["default"] == [2, 4, 8]
    assert by_id["user.hello"]["title"] == "Say hello" and by_id["user.hello"]["error"] is None
    assert "unknown type colour" in by_id["user.broken"]["error"]

    assert client.post("/api/v1/scripts/user.nope/run", json={}).status_code == 404
    bad = client.post("/api/v1/scripts/user.hello/run", json={"params": {"times": 9}})
    assert bad.status_code == 400 and "between 1 and 5" in bad.text
    assert client.post("/api/v1/scripts/user.broken/run", json={}).status_code == 400

    run = client.post("/api/v1/scripts/user.hello/run", json={"params": {"times": 3}}).json()
    assert run["status"] == "running" and run["params"] == {"times": 3}
    end = time.time() + 60
    while time.time() < end:
        view = client.get(f"/api/v1/scripts/runs/{run['id']}").json()
        if view["status"] != "running":
            break
        time.sleep(0.2)
    assert view["status"] == "done" and view["returncode"] == 0
    assert "hello 3" in view["tail"] and view["tail"][-1] == "Done"
    exp = client.get(f"/api/v1/experiments/{run['experiment']}").json()
    assert exp["name"] == "Say hello" and exp["question"] == "Prints a greeting a few times."
    events = [e["event"] for e in exp["log"]]
    assert "script_started" in events and "script_finished" in events
    assert client.get("/api/v1/scripts/runs", params={"experiment": exp["uuid"]}).json()["runs"]
    client.delete(f"/api/v1/experiments/{exp['uuid']}")


def test_linked_noise_script(client, tiny_sd):
    from gradient.experiments.runner import run_script
    from gradient.experiments.scripts import find

    g = _client(client)
    exp = g.start_experiment("Linked noise test")
    lines: list[str] = []
    summary = run_script(
        find("builtin.linked_noise")["path"],
        g,
        {
            "model": tiny_sd,
            "prompts": "a red fox\na blue house",
            "seeds": 3,
            "size": 64,
            "factors": "2, 3",
            "steps": 2,
        },
        out=lines.append,
    )
    assert any("Factor 3 skipped" in line for line in lines)
    assert summary["factors"] == [2] and len(summary["overall"]) == 2
    detail = client.get(f"/api/v1/experiments/{exp['uuid']}").json()
    names = {f["name"] for f in detail["files"]}
    assert {"report.md", "results.csv", "summary.json", "sheet-1.png", "sheet-2.png"} <= names
    assert detail["images"] == 2 * 3 * 3  # per prompt and seed: full, linked, plain
    rows = list(
        csv.DictReader(
            io.StringIO(client.get(f"/api/v1/experiments/{exp['uuid']}/files/results.csv").text)
        )
    )
    assert len(rows) == 2 * 3 * 2 and {r["kind"] for r in rows} == {"linked", "plain"}
    assert all(1 <= int(r["layout_rank"]) <= 3 for r in rows)
    linked = next(r for r in rows if r["kind"] == "linked")
    params = client.get(f"/api/v1/history/outputs/{linked['output_id']}").json()["parameters"]
    assert params["linked_noise"] == 2 and params["linked_noise_applied"] is True
    assert params["width"] == 32
    report = client.get(f"/api/v1/experiments/{exp['uuid']}/files/report.md").text
    assert "| linked 1/2 (32 px)" in report and "Chance: 33%" in report
    assert json.loads(client.get(f"/api/v1/experiments/{exp['uuid']}/files/summary.json").text)
    client.delete(f"/api/v1/experiments/{exp['uuid']}")


def test_the_user_guide_example_script_runs(client, tiny_sd, tmp_path):
    from pathlib import Path

    from gradient.experiments.runner import run_script

    guide = (Path(__file__).parents[1] / "docs" / "user_guide.md").read_text(encoding="utf-8")
    start = guide.index("```python", guide.index("A minimal one:")) + len("```python")
    code = guide[start : guide.index("```", start)]
    script = tmp_path / "cfg_ladder.py"
    script.write_text(code, encoding="utf-8")
    g = _client(client)
    exp = g.start_experiment("Guide example")
    run_script(script, g, {"model": tiny_sd, "values": "3, 6"}, out=lambda line: None)
    files = client.get(f"/api/v1/experiments/{exp['uuid']}").json()["files"]
    assert [f["name"] for f in files] == ["strip.png"]
    client.delete(f"/api/v1/experiments/{exp['uuid']}")


def test_pbr_diffusion_script(client, tiny_sd):
    from gradient.experiments.runner import run_script
    from gradient.experiments.scripts import find

    g = _client(client)
    exp = g.start_experiment("PBR × diffusion test")
    summary = run_script(
        find("builtin.pbr_diffusion")["path"],
        g,
        {
            "model": tiny_sd,
            "size": 96,
            "steps": 4,
            "presets": "Red and blue gels\nTop light",
            "method": "classical",
            "strengths": "0.5",
            "starts": "0.5",
            "turns": "4",
        },
        out=lambda line: None,
    )
    assert [m["kind"] for m in summary["methods"]] == ["img2img", "explorer"]
    assert summary["turns"]["holes"] is not None and summary["refocus"]["structure"] is not None
    detail = client.get(f"/api/v1/experiments/{exp['uuid']}").json()
    names = {f["name"] for f in detail["files"]}
    assert {"report.md", "results.csv", "summary.json", "sheet-1.png", "sheet-2.png"} <= names
    rows = list(
        csv.DictReader(
            io.StringIO(client.get(f"/api/v1/experiments/{exp['uuid']}/files/results.csv").text)
        )
    )
    kinds = [r["kind"] for r in rows if r["preset"] == "Top light"]
    assert kinds == ["relit", "img2img", "explorer", "refocus", "turn"]
    relit = next(r for r in rows if r["kind"] == "relit")
    assert float(relit["light_kept"]) == 1.0 and float(relit["structure"]) > 0.5
    report = client.get(f"/api/v1/experiments/{exp['uuid']}/files/report.md").text
    assert "Making the light natural" in report and "Turning the view" in report
    client.delete(f"/api/v1/experiments/{exp['uuid']}")


def test_a_run_frees_what_earlier_work_left_loaded(client, workspace, tiny_sd, tiny_flux3):
    """Starting a script unloads image models it doesn't name and the Explorer's caches (VRAM,
    and RAM for offloaded weights); the model it names stays loaded."""
    from gradient.ai.diffusion import loading
    from gradient.ai.lab import explorer

    folder = workspace / "data" / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "uses_model.py").write_text(
        '"""Uses a model"""\n'
        'PARAMETERS = {"model": {"type": "model", "required": True}}\n'
        "def run(ctx, model):\n"
        "    ctx.print('using', model)\n",
        encoding="utf-8",
    )
    base = {"prompt": "a lighthouse", "width": 64, "height": 64, "num_inference_steps": 3}
    for model in (tiny_sd, tiny_flux3):  # two cached, an Explorer path of each
        r = client.post(
            "/api/v1/lab/explore/start", json={"base_request": {**base, "model_id": model}}
        )
        assert r.status_code == 200, r.text
    loading.get_pipeline(tiny_sd)
    old = loading.loaded_pipelines.copy()
    assert {e.model_id for e in old.values()} >= {tiny_sd} and explorer._cache
    del old
    run = client.post(
        "/api/v1/scripts/user.uses_model/run", json={"params": {"model": tiny_flux3}}
    ).json()
    assert run["status"] == "running"
    assert tiny_sd not in {e.model_id for e in loading.loaded_pipelines.values()}
    assert not explorer._cache
    exp = client.get(f"/api/v1/experiments/{run['experiment']}").json()
    freed = next(e for e in exp["log"] if e["event"] == "memory_freed")
    assert tiny_sd in freed["freed"]["diffusion"]
    end = time.time() + 60
    while (
        time.time() < end
        and client.get(f"/api/v1/scripts/runs/{run['id']}").json()["status"] == "running"
    ):
        time.sleep(0.2)
    client.delete(f"/api/v1/experiments/{exp['uuid']}")
