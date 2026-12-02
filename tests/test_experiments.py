# tests/test_experiments.py
"""Experiments: the active one collects jobs and runs, a log, gallery filter, export/import."""

import csv
import io
import json
import time
import zipfile

import pytest

BASE = {"width": 64, "height": 64, "num_inference_steps": 2, "prompt": "a red fox"}


def _render(client, model, **extra):
    r = client.post("/api/v1/generate/text-to-image", json={**BASE, "model_id": model, **extra})
    assert r.status_code == 200, r.text
    return r.json()["images"][0]


def _images(client, **filters):
    r = client.get("/api/v1/history/outputs", params={"limit": 100, **filters})
    assert r.status_code == 200, r.text
    return r.json()["items"]


def _wait_idle(client, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        jobs = client.get("/api/v1/queue").json()["jobs"]
        if not any(j["status"] in ("queued", "running") for j in jobs):
            return
        time.sleep(0.3)
    raise AssertionError("queue didn't finish")


@pytest.fixture
def experiment(client):
    r = client.post(
        "/api/v1/experiments", json={"name": "GGUF vs full", "question": "Is Q5 good enough?"}
    )
    assert r.status_code == 200, r.text
    exp = r.json()
    yield exp
    client.post("/api/v1/experiments/deactivate")
    client.delete(f"/api/v1/experiments/{exp['uuid']}")


def test_active_experiment_collects_renders(client, tiny_sd, experiment):
    uuid = experiment["uuid"]
    assert experiment["active"] and client.get("/api/v1/experiments").json()["active"] == uuid
    image = _render(client, tiny_sd, seed=1)
    grid = client.post(
        "/api/v1/generate/xyz-grid",
        json={
            "base_parameters": {**BASE, "model_id": tiny_sd, "seed": 2},
            "x_axis": {"parameter": "guidance_scale", "values": [2.0, 6.0]},
        },
    )
    assert grid.status_code == 200, grid.text
    ids = {i["id"] for i in _images(client, experiment=uuid)}
    assert image["output_id"] in ids and len(ids) == 3  # the render and both grid cells

    detail = client.get(f"/api/v1/experiments/{uuid}").json()
    assert detail["runs"] == 2 and detail["images"] == 3
    assert {r["run_type"] for r in detail["run_list"]} == {"text_to_image", "xyz_grid"}
    events = [e["event"] for e in detail["log"]]
    assert events[:2] == ["created", "activated"] and events.count("job") == 2
    job = next(e for e in detail["log"] if e["event"] == "job" and e["kind"] == "text_to_image")
    assert job["status"] == "completed" and job["ran_s"] is not None and job["requeue"]
    assert job["request"]["seed"] == 1 and job["model_id"] == tiny_sd
    facets = client.get("/api/v1/history/facets").json()
    assert {"uuid": uuid, "name": "GGUF vs full", "count": 3} in facets["experiments"]
    # the gallery's "Export N…" with the experiment filter: exactly its images
    r = client.post(
        "/api/v1/projects/export",
        json={"filter": {"experiment": uuid}, "name": "exp-export", "sidecars": False},
    )
    assert r.status_code == 200, r.text
    assert r.json()["added"] == 3
    client.delete(f"/api/v1/projects/{r.json()['project']['uuid']}")


def test_inactive_runs_stay_out_until_added(client, tiny_sd, experiment):
    uuid = experiment["uuid"]
    assert client.post("/api/v1/experiments/deactivate").json() == {"active": None}
    image = _render(client, tiny_sd, seed=7)
    assert not _images(client, experiment=uuid)
    r = client.post(f"/api/v1/experiments/{uuid}/runs", json={"output_ids": [image["output_id"]]})
    assert r.status_code == 200 and len(r.json()["added"]) == 1
    assert [i["id"] for i in _images(client, experiment=uuid)] == [image["output_id"]]
    run = r.json()["added"][0]
    assert client.delete(f"/api/v1/experiments/{uuid}/runs/{run}").status_code == 200
    assert not _images(client, experiment=uuid)


def test_notes_status_and_done_ends_active(client, experiment):
    uuid = experiment["uuid"]
    r = client.patch(
        f"/api/v1/experiments/{uuid}", json={"notes": "Q5 looks fine at 30 steps", "status": "done"}
    )
    assert r.status_code == 200, r.text
    assert r.json()["notes"].startswith("Q5") and r.json()["status"] == "done"
    assert client.get("/api/v1/experiments").json()["active"] is None
    edited = [e for e in r.json()["log"] if e["event"] == "edited"][-1]
    assert edited["notes_chars"] == 25 and "notes" not in edited
    assert client.patch(f"/api/v1/experiments/{uuid}", json={"status": "maybe"}).status_code == 422
    assert client.get("/api/v1/experiments/nope").status_code == 404


def test_export_import_and_queue_again(client, tiny_sd, experiment):
    uuid = experiment["uuid"]
    client.patch(f"/api/v1/experiments/{uuid}", json={"notes": "first notes"})
    first = _render(client, tiny_sd, seed=11)
    r = client.get(f"/api/v1/experiments/{uuid}/export", params={"images": True})
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    doc = json.loads(z.read("experiment.json"))
    assert doc["format"] == "gradient-experiment" and doc["experiment"]["notes"] == "first notes"
    rows = list(csv.DictReader(io.StringIO(z.read("results.csv").decode())))
    assert len(rows) == 1 and rows[0]["seed"] == "11" and rows[0]["model_id"] == tiny_sd
    assert rows[0]["file"] in z.namelist() and "log.jsonl" in z.namelist()
    without = client.get(f"/api/v1/experiments/{uuid}/export", params={"images": False})
    assert not [
        n for n in zipfile.ZipFile(io.BytesIO(without.content)).namelist() if "images/" in n
    ]

    client.post("/api/v1/experiments/deactivate")
    imp = client.post(
        "/api/v1/experiments/import",
        content=r.content,
        headers={"Content-Type": "application/zip"},
    )
    assert imp.status_code == 200, imp.text
    new = imp.json()
    assert (
        new["uuid"] != uuid
        and new["name"] == "GGUF vs full (imported)"
        and new["notes"] == "first notes"
    )
    assert new["source"]["uuid"] == uuid and not new["active"]
    copies = _images(client, experiment=new["uuid"])
    assert len(copies) == 1 and copies[0]["id"] != first["output_id"]
    assert copies[0]["seed"] == 11
    log = new["log"]
    assert any(e.get("imported") and e["event"] == "job" for e in log)
    assert log[-1]["event"] == "imported" and log[-1]["jobs_to_queue_again"] == 1

    again = client.post(f"/api/v1/experiments/{new['uuid']}/requeue")
    assert again.status_code == 200 and len(again.json()["queued"]) == 1
    _wait_idle(client)
    assert len(_images(client, experiment=new["uuid"])) == 2  # the copy and the new render
    client.delete(f"/api/v1/experiments/{new['uuid']}")


def test_import_refuses_bad_files(client):
    def post(data):
        return client.post(
            "/api/v1/experiments/import",
            content=data,
            headers={"Content-Type": "application/zip"},
        )

    assert post(b"not a zip").status_code == 400
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("experiment.json", json.dumps({"format": "gradient-experiment", "version": 99}))
    assert "newer GRADIENT" in post(buf.getvalue()).json()["detail"]
    # a file name that climbs out of the folder is ignored
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        doc = {
            "format": "gradient-experiment",
            "version": 1,
            "experiment": {"name": "Sneaky"},
            "runs": [{"run_type": "text_to_image", "outputs": [{"file": "../../evil.png"}]}],
        }
        z.writestr("experiment.json", json.dumps(doc))
        z.writestr("../../evil.png", b"x")
    r = post(buf.getvalue())
    assert r.status_code == 200 and r.json()["images"] == 0
    client.delete(f"/api/v1/experiments/{r.json()['uuid']}")


def test_scrub_removes_inline_images_at_any_depth():
    from gradient.gallery.experiments import scrub

    clean, inline = scrub({"prompt": "x", "loras": [{"name": "a", "weight": 1}], "seed": 3})
    assert not inline and clean["loras"] == [{"name": "a", "weight": 1}]
    payload = {
        "base_request": {"prompt": "x", "init_image_base64": "iVBOR..."},
        "path": [{"op": "swap", "mask_base64": None}],
        "strength": 0.6,
    }
    clean, inline = scrub(payload)
    assert inline and clean == {
        "base_request": {"prompt": "x"},
        "path": [{"op": "swap"}],
        "strength": 0.6,
    }
    assert not scrub({"mask_base64": None, "image_base64": ""})[1]  # empty: nothing was inline
