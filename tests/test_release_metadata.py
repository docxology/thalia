"""Tests for distinct current-release and historical-archive identities."""

import hashlib
import json
import re
import tomllib
from datetime import date
from pathlib import Path

import yaml

from src import __version__
from src.manuscript_variables import _load_archived_release_doi


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE = PROJECT_ROOT / "docs/releases/v0.4.0"


def test_development_version_is_consistent_and_unreleased() -> None:
    import src.evaluation as evaluation

    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    package, = [p for p in lock["package"] if p["name"] == "thalia"]
    assert project["project"]["version"] == evaluation.__version__ == package["version"] == __version__
    assert date.fromisoformat(__version__.replace(".", "-")) == date(2026, 12, 30)
    codemeta = json.loads((PROJECT_ROOT / "codemeta.json").read_text())
    assert codemeta["version"] == __version__
    assert codemeta["license"] == "https://spdx.org/licenses/MIT"
    assert codemeta["codeRepository"] == "https://github.com/docxology/thalia"
    assert f"## [{__version__}] (planned)" in (PROJECT_ROOT / "CHANGELOG.md").read_text()


def test_tagged_release_and_later_pre_calver_record_are_immutable() -> None:
    hashes = {
        "CITATION.cff": "e961ede9cf907ad2dccf2a1f194e11b6638c95fe539d4a62ff84ffc66d1d67c7",
        ".zenodo.json": "dc958278c916775ad54f5a7446f3d1136809c2b041d7035665da7d31d98c9039",
        "config.yaml": "3f968638fc23520caad4e319833354a3363584eb3557a9d718305ebb50144de1",
        "pre-calver-config.yaml": "9ff0d01ac47a0c019efc5716a684411074df0ef2670b67ceb3f17b8841cadfbf",
    }
    for rel, digest in hashes.items():
        assert hashlib.sha256((RELEASE / rel).read_bytes()).hexdigest() == digest
    cited = yaml.safe_load((RELEASE / "CITATION.cff").read_text())
    tagged = json.loads((RELEASE / ".zenodo.json").read_text())
    config = yaml.safe_load((RELEASE / "config.yaml").read_text())
    assert cited["version"] == tagged["version"] == config["paper"]["version"] == "0.4.0"
    assert date.fromisoformat(tagged["publication_date"]) == cited["date-released"] == date(2026, 11, 9)
    assert date.fromisoformat(config["paper"]["date"]) == cited["date-released"]
    assert [v["identifier"] for v in tagged["related_identifiers"] if v["relation"] == "isIdenticalTo"] == [cited["url"]]
    assert "doi" not in cited and "doi" not in tagged and not config["publication"]["doi"]
    current = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())
    previous, = current["references"]
    for field in ("title", "type", "version", "date-released", "url", "authors"):
        assert previous[field] == cited[field]
    assert cited["url"] == "https://github.com/docxology/thalia/releases/tag/v0.4.0"
    assert "{{CURRENT_RELEASE_URL}}" in (PROJECT_ROOT / "docs/manuscript/09_reproducibility.md").read_text()



def test_citation_metadata_is_parseable_and_matches_package() -> None:
    metadata = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())

    assert metadata["cff-version"] == "1.2.0"
    assert metadata["type"] == "software"
    assert metadata["version"] == __version__
    assert metadata["license"] == "MIT"
    assert "doi" not in metadata
    assert metadata["repository-code"] == "https://github.com/docxology/thalia"
    assert metadata["url"] == metadata["repository-code"]
    assert metadata["authors"]
    assert metadata["title"]
    assert metadata["abstract"]
    assert "date-released" not in metadata


def test_current_release_identity_is_distinct_from_archived_doi() -> None:
    citation = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())
    zenodo = json.loads((PROJECT_ROOT / ".zenodo.json").read_text())
    assert "doi" not in zenodo
    assert zenodo["version"] == __version__
    assert "publication_date" not in zenodo and "date-released" not in citation
    identities = [
        item["identifier"]
        for item in zenodo["related_identifiers"]
        if item["relation"] == "isIdenticalTo"
    ]
    assert identities == []
    archived_doi = _load_archived_release_doi()
    assert archived_doi == "10.5281/zenodo.21763245"
    assert archived_doi in (PROJECT_ROOT / "docs" / "release_receipt.md").read_text()


def test_manuscript_identifies_current_release_without_claiming_archive_doi() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "docs" / "manuscript" / "config.yaml").read_text())
    citation = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text())
    assert config["paper"]["version"] == __version__
    assert date.fromisoformat(config["paper"]["date"]) == date.fromisoformat(citation["version"].replace(".", "-"))
    assert config["publication"]["release_status"] == "unreleased"
    assert config["publication"]["last_published_version"] == citation["references"][0]["version"]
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
