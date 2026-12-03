# tests/test_citation.py
"""CITATION.cff (GitHub's citation box, Zenodo's release record) matches the package."""

import datetime
import re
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


def test_doi_and_orcid_are_cited_everywhere():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    doi = cff["doi"]
    assert re.fullmatch(r"10\.5281/zenodo\.\d+", doi)
    assert any(i["type"] == "doi" and i["value"] == doi for i in cff["identifiers"])
    orcids = [a["orcid"] for a in cff["authors"] if "orcid" in a]
    assert orcids and all(
        re.fullmatch(r"https://orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", o) for o in orcids
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"https://doi.org/{doi}" in readme and f"doi = {{{doi}}}" in readme
    m = re.search(r"version = \{([^}]+)\}", readme)
    assert m and m.group(1) == str(cff["version"]), "bump the README's BibTeX with the release"
