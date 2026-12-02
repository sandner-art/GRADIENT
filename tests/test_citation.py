# tests/test_citation.py
"""CITATION.cff (GitHub's citation box, Zenodo's release record) matches the package."""

import datetime
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_citation_matches_the_package():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert cff["cff-version"] == "1.2.0" and cff["type"] == "software"
    assert str(cff["version"]) == project["version"], "bump CITATION.cff with the release"
    assert cff["license"] == project["license"]
    datetime.date.fromisoformat(str(cff["date-released"]))
    names = {f"{a['given-names']} {a['family-names']}" for a in cff["authors"]}
    assert {a["name"] for a in project["authors"]} <= names
