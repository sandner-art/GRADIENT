# tests/test_profiles.py
"""Profile scripts (model; LoRA, embedding, style) and the scripts' toolkit."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from gradient.client import Gradient
from gradient.experiments import toolkit
from gradient.experiments.runner import run_script
from gradient.experiments.scripts import find

TINY = {"size": 64, "steps": 3, "guidance": 5.0, "seed": 7}


def _client(client) -> Gradient:
    def transport(method, path, body, headers):
        r = client.request(method, path, content=body, headers=headers)
        return r.status_code, r.content

    return Gradient("http://testserver", transport=transport)


def _files(client, exp):
    detail = client.get(f"/api/v1/experiments/{exp}").json()
    return {f["name"] for f in detail["files"]}, detail


def _file(client, exp, name):
    return client.get(f"/api/v1/experiments/{exp}/files/{name}").text


def test_toolkit_numbers():
    assert toolkit.stable_range([1, 3, 5, 7, 9], [10, 2, 3, 9]) == (3.0, 7.0)
    assert toolkit.stable_range([1, 2], []) is None
    assert toolkit.converged_at([8, 16, 24, 32], [10, 3, 1, 0]) == 24.0
    assert toolkit.converged_at([8, 16], [10, 9]) == 16.0
    assert toolkit.kick_in([0.25, 0.5, 1.0], [1, 5, 20]) == 0.5
    assert toolkit.kick_in([1, 2], [0, 0]) is None
    table = toolkit.md_table(["a", "b"], [(1.23456, None), ("x|y", 2)])
    assert table.splitlines() == ["| a | b |", "|---|---|", "| 1.23 | — |", "| x\\|y | 2 |"]
    img = toolkit.heat(np.arange(16, dtype=np.float32).reshape(4, 4))
    assert img.size == (4, 4) and img.getpixel((0, 0)) == (0, 0, 4)
    s = toolkit.sheet(
        [("row one", [("a", Image.new("RGB", (8, 8))), ("b", None)])], cell=32, label_w=40
    )
    assert s.size == (40 + 2 * 32, 32 + 16)


def test_model_profile(client, tiny_sd):
    g = _client(client)
    exp = g.start_experiment("Model profile test")["uuid"]
    card = run_script(
        find("builtin.model_profile")["path"],
        g,
        {
            "model": tiny_sd,
            "prompts": "a red fox\na blue house",
            "cfg_values": "2, 4, 6",
            "step_values": "2, 4",
            "variety_seeds": 2,
            **TINY,
        },
        out=lambda line: None,
    )
    names, detail = _files(client, exp)
    assert {"report.md", "profile.json", "results.csv", "sheet-1.png"} <= names
    assert card["steps_enough"]["max"] in (2.0, 4.0)
    assert card["settle_share"] is not None and card["variety_spread"] > 0
    assert card["guidance_early"] is not None
    report = _file(client, exp, "report.md")
    assert "## Card" in report and "CFG: stable" in report and "a blue house" in report
    profile = json.loads(_file(client, exp, "profile.json"))
    assert len(profile["prompts"]) == 2 and profile["prompts"][0]["cfg"]["values"] == [2, 4, 6]
    # every render of the profile belongs to the experiment
    assert detail["images"] >= 2 * (3 + 2 + 1 + 2 + 1)


def test_lora_profile(client, tiny_sd, tiny_sd_source, workspace):
    from helpers import build_tiny_lora

    lora = build_tiny_lora(
        tiny_sd_source, workspace / "models" / "lora" / "profile-lora.safetensors", seed=9
    ).name
    g = _client(client)
    exp = g.start_experiment("LoRA profile test")["uuid"]
    card = run_script(
        find("builtin.adapter_profile")["path"],
        g,
        {
            "model": tiny_sd,
            "kind": "lora",
            "lora": lora,
            "trigger": "zxq style",
            "prompts": "a red fox",
            "neutral": "a white vase",
            "values": "0.5, 1.5",
            "variety_seeds": 2,
            **TINY,
        },
        out=lambda line: None,
    )
    assert card["reference"] == 1.0 and card["effect_at_reference"] > 0
    assert card["trigger_share"] is not None and card["leakage"] is not None
    assert card["variety"]["with"] > 0 and card["working_range"] != "—"
    names, _ = _files(client, exp)
    assert {"report.md", "profile.json", "results.csv", "sheet-1.png"} <= names
    report = _file(client, exp, "report.md")
    assert "# Lora profile" in report and "Leakage on neutral prompts" in report
    with pytest.raises(ValueError, match="Pick the lora"):
        run_script(
            find("builtin.adapter_profile")["path"], g, {"model": tiny_sd}, out=lambda x: None
        )


def test_embedding_and_style_profiles(client, tiny_sd, workspace):
    from safetensors.torch import save_file

    from gradient.ai.diffusion import styles

    torch.manual_seed(3)
    folder = workspace / "models" / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    save_file({"emb_params": torch.randn(1, 16) * 3}, str(folder / "profemb.safetensors"))
    style_file = styles.styles_dir() / "profile-test.csv"
    style_file.write_text(
        'name,prompt,negative_prompt\nInk Wash,"{prompt}, ink wash painting, sumi-e",\n',
        encoding="utf-8",
    )
    g = _client(client)
    try:
        exp = g.start_experiment("Embedding profile test")["uuid"]
        card = run_script(
            find("builtin.adapter_profile")["path"],
            g,
            {
                "model": tiny_sd,
                "kind": "embedding",
                "embedding": "profemb.safetensors",
                "prompts": "a red fox",
                "neutral": "a white vase",
                "values": "0.5, 1.5",
                "variety_seeds": 0,
                **TINY,
            },
            out=lambda line: None,
        )
        assert card["kind"] == "embedding" and card["effect_at_reference"] > 0
        _, detail = _files(client, exp)
        assert any(r["prompt"] and "profemb" in r["prompt"] for r in detail["run_list"])

        exp = g.start_experiment("Style profile test")["uuid"]
        card = run_script(
            find("builtin.adapter_profile")["path"],
            g,
            {
                "model": tiny_sd,
                "kind": "style",
                "style": "Ink Wash",
                "prompts": "a red fox",
                "neutral": "a white vase",
                "values": "0, 0.5",
                "variety_seeds": 0,
                **TINY,
            },
            out=lambda line: None,
        )
        notes = json.loads(_file(client, exp, "profile.json"))["notes"]
        assert card["reference"] == 0.0 and card["effect_at_reference"] > 0
        if card["style_placements"]:  # with a DINO model installed
            assert card["best_placement"]["position"] in ("template", "before", "after", "chunk")
            assert "## Style placements" in _file(client, exp, "report.md")
        else:  # the test setup has none: said plainly
            assert any("need a vision model" in n for n in notes)
    finally:
        style_file.unlink()


def test_profiles_side_by_side(client):
    import json as _json

    made = []
    for name, card in (
        (
            "Profile A",
            {"model": "a", "cfg_stable": [4, 7], "steps_enough": {"median": 20, "max": 28}},
        ),
        ("Profile B", {"kind": "lora", "name": "ink", "model": "a", "working_range": "0.4 to 1.1"}),
    ):
        exp = client.post("/api/v1/experiments", json={"name": name, "activate": False}).json()
        made.append(exp["uuid"])
        r = client.post(
            f"/api/v1/experiments/{exp['uuid']}/files",
            params={"name": "profile.json"},
            content=_json.dumps({"card": card}).encode(),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert r.status_code == 200, r.text
    plain = client.post(
        "/api/v1/experiments", json={"name": "No profile", "activate": False}
    ).json()
    found = {p["uuid"]: p for p in client.get("/api/v1/experiments/profiles").json()}
    assert found[made[0]]["kind"] == "model" and found[made[0]]["card"]["cfg_stable"] == [4, 7]
    assert found[made[1]]["kind"] == "adapter" and found[made[1]]["name"] == "Profile B"
    assert plain["uuid"] not in found
    for uuid in [*made, plain["uuid"]]:
        client.delete(f"/api/v1/experiments/{uuid}")
