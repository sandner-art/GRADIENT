# tests/test_ui_state.py
"""The UI's session state is saved in the data folder and read back."""


def test_ui_state_round_trip(client):
    client.delete("/api/v1/ui/state")
    assert client.get("/api/v1/ui/state").json() == {}
    state = {"ui": {"tab": "lab"}, "t2i": {"prompt": "a café ☕", "seed": 7}, "explore": None}
    r = client.put("/api/v1/ui/state", json=state)
    assert r.status_code == 200 and r.json()["bytes"] > 0
    assert client.get("/api/v1/ui/state").json() == state
    assert client.delete("/api/v1/ui/state").json() == {"deleted": True}
    assert client.get("/api/v1/ui/state").json() == {}


def test_a_broken_state_file_starts_fresh(client):
    from gradient.api.endpoints.ui_state import state_file

    state_file().write_text("{not json", encoding="utf-8")
    assert client.get("/api/v1/ui/state").json() == {}
    client.delete("/api/v1/ui/state")
