# tests/test_cloud.py
"""gradient.cloud: a headless GRADIENT started and driven from a notebook (Kaggle, Colab)."""

import shutil
import zipfile
from pathlib import Path

import pytest

from gradient import cloud

REPO = Path(__file__).resolve().parents[1]


def test_where_and_folders(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    if not Path("/kaggle/working").is_dir():
        assert cloud.where() == "local"
    dirs = cloud.folders(tmp_path / "w")
    assert {k: v.relative_to(tmp_path).as_posix() for k, v in dirs.items()} == {
        "models": "w/models",
        "data": "w/data",
        "outputs": "w/outputs",
        "exports": "w/exports",
    }
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    assert cloud.hf_token() == "hf_x"


def test_jobs_name_models_by_catalog_id():
    names = {"sdxl-base": "stable-diffusion-xl-base-1.0"}
    params = {"model": "sdxl-base", "models": ["sdxl-base", "x"], "size": 1024}
    assert cloud._named(params, names) == {
        "model": "stable-diffusion-xl-base-1.0",
        "models": ["stable-diffusion-xl-base-1.0", "x"],
        "size": 1024,
    }


def test_new_lines_of_a_moving_tail():
    assert cloud._new_lines([], ["a", "b"]) == ["a", "b"]
    assert cloud._new_lines(["a", "b"], ["a", "b", "c"]) == ["c"]
    assert cloud._new_lines(["a", "b", "c"], ["b", "c", "d", "e"]) == ["d", "e"]  # scrolled
    assert cloud._new_lines(["x"], ["y"]) == ["y"]


@pytest.mark.skipif(not (REPO / ".venv").is_dir(), reason="needs the installed checkout")
def test_start_run_and_export(tmp_path, workspace, tiny_sd):
    """The notebook's path: a server started from the checkout, a script run through the API,
    the experiment exported as a zip that carries the run's machine info."""
    base = tmp_path / "cloud"
    dirs = cloud.folders(base)
    shutil.copytree(
        workspace / "models" / "diffusers" / tiny_sd, dirs["models"] / "diffusers" / tiny_sd
    )
    scripts = dirs["data"] / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "two_renders.py").write_text(
        '"""Two renders"""\n'
        'PARAMETERS = {"model": {"type": "model", "required": True}}\n'
        "def run(ctx, model):\n"
        "    for seed in (1, 2):\n"
        "        ctx.render(model_id=model, prompt='a cube', width=64, height=64,\n"
        "                   num_inference_steps=2, seed=seed)\n"
        "    ctx.save('note.md', 'two renders')\n",
        encoding="utf-8",
    )
    servers = cloud.start(
        REPO, gpu_ids=[None], port=8600, base=base, env={"GRADIENT_DEVICE": "cpu"}
    )
    try:
        g = servers[0].client
        view = cloud.run(g, "user.two_renders", {"model": tiny_sd}, every=1, show=False)
        assert view["stats"]["renders"] == 2
        path = cloud.export(g, view["experiment"], dirs["exports"])
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            assert "files/note.md" in names and "log.jsonl" in names
            assert any(n.startswith("files/run-") for n in names)
            assert b'"machine"' in z.read("log.jsonl")
        # several jobs over the servers (here one): each its own experiment, in job order
        done = cloud.run_all(
            servers, [{"script": "user.two_renders", "params": {"model": tiny_sd}}] * 2
        )
        assert [d["status"] for d in done] == ["done", "done"]
        assert done[0]["experiment"] != done[1]["experiment"] and done[0]["server"] == 0
        assert len(cloud.export_all(servers, [*done, {"error": "x"}], dirs["exports"])) == 2
    finally:
        for s in servers:
            s.stop()
