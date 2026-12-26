"""Generated-figure preflight checks for clean-thalía manuscript checkouts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.manuscript_integrity import missing_manuscript_figures

ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path: Path, *, with_figure: bool) -> Path:
    manuscript = tmp_path / "docs" / "manuscript"
    manuscript.mkdir(parents=True)
    (manuscript / "01_intro.md").write_text(
        "![Figure](../../output/figures/retriever_comparison.png)\n",
        encoding="utf-8",
    )
    if with_figure:
        figure = tmp_path / "output" / "figures" / "retriever_comparison.png"
        figure.parent.mkdir(parents=True)
        figure.write_bytes(b"png")
    return tmp_path


def test_missing_manuscript_figures_reports_declared_generated_target(tmp_path: Path) -> None:
    root = _fixture(tmp_path, with_figure=False)
    assert missing_manuscript_figures(root) == (["retriever_comparison.png"], [])


def test_preflight_require_figures_fails_with_actionable_command(tmp_path: Path) -> None:
    root = _fixture(tmp_path, with_figure=False)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_manuscript_figures.py"),
            "--root",
            str(root),
            "--require-figures",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    output = result.stdout + result.stderr
    assert "retriever_comparison.png" in output
    assert "scripts/generate_figures.py" in output


def test_preflight_passes_after_generation(tmp_path: Path) -> None:
    root = _fixture(tmp_path, with_figure=True)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_manuscript_figures.py"),
            "--root",
            str(root),
            "--require-figures",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_undeclared_figure_link_is_rejected(tmp_path: Path) -> None:
    root = _fixture(tmp_path, with_figure=False)
    (root / "docs" / "manuscript" / "01_intro.md").write_text(
        "![Figure](../../output/figures/not_a_real_figure.png)\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_manuscript_figures.py"),
            "--root",
            str(root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    assert "undeclared generated figure" in result.stderr
