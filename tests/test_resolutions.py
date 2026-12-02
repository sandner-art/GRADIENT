# tests/test_resolutions.py
"""Recommended sizes per model family come from config/resolutions.yaml."""


def test_resolutions(client):
    data = client.get("/api/v1/system/resolutions").json()
    fam = data["families"]
    assert [512, 768] in fam["sd15"]["sizes"]
    assert [1024, 1024] in fam["sdxl"]["sizes"] and fam["sd3"]["sizes"] == fam["sdxl"]["sizes"]
    assert fam["flux3"]["sizes"] == fam["flux1"]["sizes"]  # `like`
    assert [1328, 1328] in fam["qwen-image"]["sizes"]
    for f in fam.values():
        assert all(w % 8 == 0 and h % 8 == 0 for w, h in f["sizes"]), f
    assert data["match"][-1] == {"pattern": ".", "family": "sd15"}
