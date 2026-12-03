# tests/test_model_locations.py
"""Model folders on any drive, in GRADIENT's, ComfyUI's or A1111's layout; downloads to one."""

import json
import shutil

import pytest

from gradient.core import model_locations as ML
from gradient.model_manager import inventory, manifest


@pytest.fixture
def folders(tmp_path, workspace):
    """A ComfyUI and an A1111 models folder with a few files, and an empty GRADIENT folder."""
    comfy = tmp_path / "ComfyUI" / "models"
    for sub, name in (
        ("checkpoints", "sdxl_base.safetensors"),
        ("diffusion_models/flux", "flux1-dev-Q4_K_S.gguf"),
        ("loras/styles/ink", "ink_v2.safetensors"),
        ("vae", "ae.safetensors"),
    ):
        (comfy / sub).mkdir(parents=True, exist_ok=True)
        (comfy / sub / name).write_bytes(b"x" * 10)
    webui = tmp_path / "webui"
    a1111 = webui / "models"
    for sub, name in (
        ("Stable-diffusion", "dreamshaper_8.safetensors"),
        ("Lora", "detail.safetensors"),
    ):
        (a1111 / sub).mkdir(parents=True, exist_ok=True)
        (a1111 / sub / name).write_bytes(b"x" * 10)
    (webui / "embeddings").mkdir()
    (webui / "embeddings" / "easynegative.safetensors").write_bytes(b"x")
    extra = tmp_path / "D_drive" / "gradient_models"
    extra.mkdir(parents=True)
    yield {"comfy": comfy, "a1111": a1111, "extra": extra}
    ML.ui_file().unlink(missing_ok=True)


def test_layouts_are_detected(folders):
    assert ML.detect_layout(folders["comfy"]) == "comfyui"
    assert ML.detect_layout(folders["a1111"]) == "a1111"
    assert ML.detect_layout(folders["extra"]) == "gradient"


def test_models_in_other_apps_folders(client, folders):
    r = client.put(
        "/api/v1/models/locations",
        json={"locations": [{"path": str(folders["comfy"])}, {"path": str(folders["a1111"])}]},
    )
    assert r.status_code == 200, r.text
    view = r.json()
    layouts = {loc["path"]: loc["layout"] for loc in view["locations"]}
    assert layouts[str(folders["comfy"])] == "comfyui" and layouts[str(folders["a1111"])] == "a1111"
    assert view["download_dir"] == str(ML.locations()[0].path)  # still the settings' folder
    names = set(inventory.list_model_names("checkpoints"))
    assert {
        "sdxl_base.safetensors",
        "flux/flux1-dev-Q4_K_S.gguf",
        "dreamshaper_8.safetensors",
    } <= names
    loras = set(inventory.list_model_names("lora"))
    assert {"styles/ink/ink_v2.safetensors", "detail.safetensors"} <= loras
    assert "easynegative.safetensors" in inventory.list_model_names("embeddings")
    path = inventory.find_model_path("styles/ink/ink_v2.safetensors", "lora")
    assert path and path.name == "ink_v2.safetensors"
    gguf = next(m for m in inventory.list_local_models("checkpoints") if m.name.endswith(".gguf"))
    assert gguf.format == "gguf"
    # other apps' files are theirs
    r = client.delete("/api/v1/models/local/checkpoints/sdxl_base.safetensors")
    assert r.status_code == 400 and "comfyui folder" in r.text


def test_downloads_go_to_the_chosen_folder(client, folders):
    r = client.put(
        "/api/v1/models/locations",
        json={
            "locations": [{"path": str(folders["extra"]), "layout": "gradient"}],
            "download_dir": str(folders["extra"]),
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["download_dir"] == str(folders["extra"])
    from gradient.core.config import get_primary_model_dir

    assert get_primary_model_dir("lora") == folders["extra"] / "lora"
    # new manifest entries go there, the old ones are still read
    manifest.set_entry("lora/new.safetensors", {"catalog_id": "x"})
    assert json.loads((folders["extra"] / "manifest.json").read_text())["entries"][
        "lora/new.safetensors"
    ]
    assert manifest.get_entry("lora/new.safetensors") == {"catalog_id": "x"}
    manifest.remove_entry("lora/new.safetensors")
    # a ComfyUI folder can't take GRADIENT's downloads
    r = client.put(
        "/api/v1/models/locations",
        json={
            "locations": [{"path": str(folders["comfy"])}],
            "download_dir": str(folders["comfy"]),
        },
    )
    assert r.status_code == 400
    r = client.put("/api/v1/models/locations", json={"locations": [{"path": "/no/such/folder"}]})
    assert r.status_code == 400
    assert client.get("/api/v1/models/storage").json()["search_dirs"][0]["layout"] == "gradient"


def _wait(client, job_id, timeout=60):
    import time

    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/v1/models/downloads/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still running")


@pytest.mark.parametrize("same_drive", [True, False])
def test_moving_a_model_to_another_folder(client, folders, monkeypatch, same_drive):
    """A file and a folder model move to another GRADIENT folder (a rename on one drive, a
    copy then delete across drives) with their manifest entries; still found by name."""
    from gradient.model_manager import mover

    monkeypatch.setattr(mover, "_same_drive", lambda a, b: same_drive)
    r = client.put(
        "/api/v1/models/locations", json={"locations": [{"path": str(folders["extra"])}]}
    )
    assert r.status_code == 200, r.text
    home = ML.download_base()
    lora = home / "lora" / "move-me.safetensors"
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"w" * 3000)
    model = home / "diffusers" / "move-me-model"
    (model / "unet").mkdir(parents=True, exist_ok=True)
    (model / "model_index.json").write_text('{"_class_name": "StableDiffusionPipeline"}')
    (model / "unet" / "w.safetensors").write_bytes(b"u" * 5000)
    manifest.set_entry("lora/move-me.safetensors", {"repo_id": "someone/lora"})
    try:
        for model_type, name, src in (
            ("lora", "move-me.safetensors", lora),
            ("diffusers", "move-me-model", model),
        ):
            body = {"model_type": model_type, "name": name, "to": str(folders["extra"])}
            job = client.post("/api/v1/models/move", json=body)
            assert job.status_code == 200, job.text
            assert job.json()["kind"] == "move"
            done = _wait(client, job.json()["id"])
            assert done["status"] == "completed" and not done["error"], done
            assert done["downloaded_bytes"] == done["total_bytes"] > 0
            dest = folders["extra"] / model_type / name
            assert dest.exists() and not src.exists()
            assert inventory.find_model_path(name, model_type) == dest.resolve()
        assert (model.parent / "move-me-model").exists() is False
        assert (
            folders["extra"] / "diffusers" / "move-me-model" / "unet" / "w.safetensors"
        ).stat().st_size == 5000
        moved = json.loads((folders["extra"] / "manifest.json").read_text())["entries"]
        assert moved["lora/move-me.safetensors"] == {"repo_id": "someone/lora"}
        assert (
            "lora/move-me.safetensors"
            not in json.loads(manifest.manifest_path().read_text())["entries"]
        )
        # refused: the same folder, a folder that isn't a model folder, a name that isn't there
        back = {"model_type": "lora", "name": "move-me.safetensors"}
        same = client.post("/api/v1/models/move", json={**back, "to": str(folders["extra"])})
        assert same.status_code == 400 and "already in" in same.text
        other = client.post("/api/v1/models/move", json={**back, "to": str(folders["comfy"])})
        assert other.status_code == 400
        missing = client.post(
            "/api/v1/models/move", json={**back, "name": "nope.safetensors", "to": str(home)}
        )
        assert missing.status_code == 404
    finally:
        manifest.remove_entry("lora/move-me.safetensors")
        for p in (folders["extra"] / "lora", folders["extra"] / "diffusers", model):
            shutil.rmtree(p, ignore_errors=True)
        lora.unlink(missing_ok=True)


def test_a_cancelled_move_leaves_the_model(client, folders, monkeypatch):
    from gradient.model_manager import mover

    monkeypatch.setattr(mover, "_same_drive", lambda a, b: False)
    real_copy = mover._copy

    def copy_after_cancel(src, staging, job, stop_event):
        stop_event.wait(30)  # the cancel arrives while copying: it stops at the next chunk
        return real_copy(src, staging, job, stop_event)

    monkeypatch.setattr(mover, "_copy", copy_after_cancel)
    client.put("/api/v1/models/locations", json={"locations": [{"path": str(folders["extra"])}]})
    lora = ML.download_base() / "lora" / "slow.safetensors"
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"s" * 2_000_000)
    try:
        body = {"model_type": "lora", "name": "slow.safetensors", "to": str(folders["extra"])}
        job = client.post("/api/v1/models/move", json=body).json()
        r = client.delete(f"/api/v1/models/downloads/{job['id']}")
        assert r.status_code == 200, r.text
        done = _wait(client, job["id"])
        assert done["status"] == "cancelled"
        assert lora.stat().st_size == 2_000_000
        target = folders["extra"] / "lora"
        assert not (target / "slow.safetensors").exists()
        assert not [p for p in target.iterdir() if p.name.startswith(".moving")]
    finally:
        lora.unlink(missing_ok=True)
