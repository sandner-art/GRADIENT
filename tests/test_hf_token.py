# tests/test_hf_token.py
"""The Hugging Face token: where it comes from, whose it is, access to gated repos, saving it."""

import huggingface_hub
import pytest
from huggingface_hub.errors import GatedRepoError


@pytest.fixture
def hub(monkeypatch):
    calls = {"login": None}

    def whoami(token=None):
        if token == "hf_bad":
            raise ValueError("401 Unauthorized")
        role = "fineGrained" if token == "hf_fine" else "read"
        return {"name": "quant", "auth": {"accessToken": {"displayName": "gradient", "role": role}}}

    def auth_check(repo_id, token=None):
        if repo_id.startswith("black-forest-labs/") and token != "hf_granted":
            import httpx

            response = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co"))
            raise GatedRepoError("gated", response=response)

    monkeypatch.setattr(huggingface_hub, "whoami", whoami)
    monkeypatch.setattr(huggingface_hub, "auth_check", auth_check)
    monkeypatch.setattr(
        huggingface_hub, "login", lambda token, **k: calls.__setitem__("login", token)
    )
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_cached")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return calls


def test_where_the_token_comes_from(client, hub, monkeypatch):
    out = client.get("/api/v1/models/hf-token").json()
    assert out["configured"] and out["source"] == "hf auth login" and out["user"] == "quant"
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert (
        client.get("/api/v1/models/hf-token").json()["source"]
        == "the HF_TOKEN environment variable"
    )


def test_check_access(client, hub):
    r = client.post(
        "/api/v1/models/hf-token/check", json={"repo_id": "black-forest-labs/flux-3-image-klein"}
    ).json()
    assert not r["ok"] and r["reason"] == "gated" and "quant has no access" in r["message"]
    r = client.post(
        "/api/v1/models/hf-token/check",
        json={"repo_id": "black-forest-labs/flux-3-image-klein", "token": "hf_fine"},
    ).json()
    assert r["reason"] == "gated" and "fine-grained" in r["message"]
    r = client.post(
        "/api/v1/models/hf-token/check",
        json={"repo_id": "black-forest-labs/flux-3-image-klein", "token": "hf_granted"},
    ).json()
    assert r["ok"] and r["user"] == "quant"
    r = client.post(
        "/api/v1/models/hf-token/check", json={"repo_id": "a/b", "token": "hf_bad"}
    ).json()
    assert r["reason"] == "invalid"


def test_save_the_token(client, hub):
    r = client.post("/api/v1/models/hf-token", json={"token": "hf_new"})
    assert r.status_code == 200 and hub["login"] == "hf_new" and r.json()["user"] == "quant"
    assert client.post("/api/v1/models/hf-token", json={"token": "hf_bad"}).status_code == 400
