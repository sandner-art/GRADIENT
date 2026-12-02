# tests/test_model_locations.py
"""Model folders on any drive, in GRADIENT's, ComfyUI's or A1111's layout; downloads to one."""

import json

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
