"""Repository-standard conformance tests for thalia."""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_standard_docs_and_surfaces_exist() -> None:
    for rel in (
        "docs/README.md",
        "docs/documentation-index.md",
        "docs/repository-standard.md",
        "docs/verification.md",
        "docs/manuscript/README.md",
        "docs/manuscript/config.yaml",
        "docs/manuscript/references.bib",
        "docs/api/README.md",
        "docs/api/index.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "CITATION.cff",
    ):
        assert (ROOT / rel).is_file(), rel
        assert (ROOT / rel).stat().st_size > 0, rel


def test_manuscript_snapshot_has_no_placeholders() -> None:
    text = (ROOT / "docs/manuscript/config.yaml").read_text(encoding="utf-8")
    assert "files:" in text
    pattern = re.compile(r"\{\{[^{}]+\}\}|<<[A-Z][A-Z0-9_]+>>")
    for name in re.findall(r"- (resolved/[^\s]+)", text):
        content = (ROOT / "docs/manuscript" / name).read_text(encoding="utf-8")
        assert content.strip() and not pattern.search(content), name


def test_index_links_to_existing_manuscript_sections_in_render_order() -> None:
    docs = ROOT / "docs"
    index = (docs / "documentation-index.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\((manuscript/[^)#]+\.md)(?:#[^)]*)?\)", index)
    for link in links:
        assert (docs / link).is_file(), link

    config = (docs / "manuscript/config.yaml").read_text(encoding="utf-8")
    sections = re.findall(r"- (resolved/[^\s]+)", config)
    assert sections
    assert [link for link in links if link.startswith("manuscript/resolved/")] == [
        f"manuscript/{name}" for name in sections
    ]


def test_render_rejects_unsupported_formats_before_writing(tmp_path: Path) -> None:
    output_dir = tmp_path / "rendered"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/render_manuscript.py"),
            "--formats",
            "md,hmtl",
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "unsupported manuscript formats: hmtl" in result.stderr
    assert not result.stdout
    assert not output_dir.exists()


def test_check_rejects_stale_config_and_bibliography(tmp_path: Path) -> None:
    manuscript = tmp_path / "docs" / "manuscript"
    manuscript.mkdir(parents=True)
    config = manuscript / "config.yaml"
    initial_config = (
        "paper:\n  title: Original title\n  version: '1'\n"
        "authors:\n  - name: Example Author\nfiles:\n  - section.md\n"
    )
    config.write_text(initial_config, encoding="utf-8")
    bibliography = manuscript / "references.bib"
    bibliography.write_text("@misc{example, title={Original Source}}\n", encoding="utf-8")
    (manuscript / "README.md").write_text("# Manuscript sources\n", encoding="utf-8")
    (manuscript / "section.md").write_text("# Section\n\nExample text.\n", encoding="utf-8")
    command = [sys.executable, str(ROOT / "scripts/render_manuscript.py"), "--root", str(tmp_path)]

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*command, *args], cwd=ROOT, capture_output=True, text=True, check=False)

    rendered = run("--formats", "md")
    assert rendered.returncode == 0, rendered.stderr
    checked = run("--check")
    assert checked.returncode == 0, checked.stdout + checked.stderr

    for path, updated, key in (
        (config, initial_config.replace("Original title", "Revised title"), "config"),
        (bibliography, "@misc{example, title={Revised Source}}\n", "bibliography"),
    ):
        path.write_text(updated, encoding="utf-8")
        checked = run("--check")
        assert checked.returncode == 1, checked.stdout + checked.stderr
        assert f"[FAIL] manuscript.render.{key}: {path.name}" in checked.stdout
        assert "[PASS] manuscript.render.sources" in checked.stdout
        assert "[PASS] manuscript.render.outputs" in checked.stdout

        rendered = run("--formats", "md")
        assert rendered.returncode == 0, rendered.stderr
        checked = run("--check")
        assert checked.returncode == 0, checked.stdout + checked.stderr


def test_check_rejects_manifests_without_digest_maps(tmp_path: Path) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts/render_manuscript.py"),
        "--output-dir",
        str(tmp_path),
    ]
    rendered = subprocess.run(
        [*command, "--formats", "md"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert rendered.returncode == 0, rendered.stderr
    manifest_path = tmp_path / "render_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for invalid, detail in (
        ([], "expected an object"),
        ({key: value for key, value in manifest.items() if key != "sources"}, "sources"),
        ({**manifest, "sources": {}}, "sources"),
        ({**manifest, "outputs": {}}, "outputs"),
        ({**manifest, "outputs": ["_combined_manuscript.md"]}, "outputs"),
    ):
        manifest_path.write_text(json.dumps(invalid), encoding="utf-8")
        checked = subprocess.run(
            [*command, "--check"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        assert checked.returncode == 1, checked.stdout + checked.stderr
        assert "[FAIL] manuscript.render.manifest: invalid manifest" in checked.stdout
        assert detail in checked.stdout
        assert not checked.stderr
