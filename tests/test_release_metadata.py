"""Tests for distinct current-release and historical-archive identities."""

import json
import re
import tomllib
from datetime import date
from pathlib import Path

import yaml

from src import __version__
from src.manuscript_variables import _load_archived_release_doi


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_citation_metadata_is_parseable_and_matches_package() -> None:
    metadata = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())

    assert metadata["cff-version"] == "1.2.0"
    assert metadata["type"] == "software"
    assert metadata["version"] == __version__
    assert metadata["license"] == "MIT"
    assert "doi" not in metadata
    assert metadata["repository-code"] == "https://github.com/docxology/thalia"
    assert metadata["url"] == f"{metadata['repository-code']}/releases/tag/v{__version__}"
    assert metadata["authors"]
    assert metadata["title"]
    assert metadata["abstract"]
    date.fromisoformat(str(metadata["date-released"]))


def test_current_release_identity_is_distinct_from_archived_doi() -> None:
    citation = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())
    zenodo = json.loads((PROJECT_ROOT / ".zenodo.json").read_text())
    assert "doi" not in zenodo
    assert zenodo["version"] == __version__
    assert date.fromisoformat(zenodo["publication_date"]) == citation["date-released"]
    identities = [
        item["identifier"]
        for item in zenodo["related_identifiers"]
        if item["relation"] == "isIdenticalTo"
    ]
    assert identities == [citation["url"]]
    archived_doi = _load_archived_release_doi()
    assert archived_doi not in identities
    assert archived_doi in (PROJECT_ROOT / "docs" / "release_receipt.md").read_text()


def test_manuscript_identifies_current_release_without_claiming_archive_doi() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "docs" / "manuscript" / "config.yaml").read_text())
    citation = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())
    assert config["paper"]["version"] == __version__
    assert date.fromisoformat(config["paper"]["date"]) == citation["date-released"]
    assert not config["publication"]["doi"]


def test_mit_metadata_is_consistent_across_package_and_archive_files() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    assert project["project"]["license"] == "MIT"
    assert project["project"]["license-files"] == ["LICENSE"]

    license_text = (PROJECT_ROOT / "LICENSE").read_text()
    assert license_text.startswith("MIT License")
    assert "Copyright (c) 2026 Daniel Ari Friedman" in license_text

    zenodo = json.loads((PROJECT_ROOT / ".zenodo.json").read_text())
    assert zenodo["license"] == "MIT"
    assert zenodo["upload_type"] == "software"
    assert zenodo["creators"]


def test_longmemeval_script_pins_immutable_commit_and_sha256() -> None:
    script = (PROJECT_ROOT / "scripts" / "get_longmemeval.sh").read_text(encoding="utf-8")

    assert "/resolve/main/" not in script
    assert re.search(
        r"https://huggingface\.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/[0-9a-f]{40}/longmemeval_s_cleaned\.json",
        script,
    )
    assert "277383467" in script
    assert "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442" in script
    assert "sha256" in script.lower()


def test_ci_workflow_pins_all_actions_to_full_commit_shas() -> None:
    workflow = yaml.safe_load(
        (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    pin_re = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
    uses_refs: list[str] = []
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            if "uses" in step:
                uses_refs.append(str(step["uses"]))

    assert uses_refs, "expected at least one uses: step in .github/workflows/ci.yml"
    unpinned = [ref for ref in uses_refs if not pin_re.match(ref)]
    assert unpinned == [], f"unpinned GitHub Actions references: {unpinned}"


def test_longmemeval_script_cleans_up_invalid_partial_downloads() -> None:
    script = (PROJECT_ROOT / "scripts" / "get_longmemeval.sh").read_text(encoding="utf-8")

    assert 'PARTIAL="$DIR/longmemeval_s.${COMMIT_SHA:0:12}.json.partial"' in script
    assert re.search(
        r'if\s+!\s+validate_file\s+"\$PARTIAL";\s*then\b[\s\S]*?rm\s+-f\s+"\$PARTIAL"[\s\S]*?exit\s+1',
        script,
    )


def test_ci_whitespace_check_does_not_mask_exit_status() -> None:
    workflow = yaml.safe_load(
        (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["tests"]["steps"]
    whitespace_steps = [
        step for step in steps if step.get("name") == "Check tracked-file whitespace"
    ]
    assert len(whitespace_steps) == 1
    run_block = str(whitespace_steps[0]["run"])

    assert "|| git diff --check" not in run_block
    assert "git diff --check" in run_block
