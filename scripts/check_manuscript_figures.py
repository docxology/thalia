#!/usr/bin/env python3
"""Thin orchestrator: preflight generated manuscript figure prerequisites."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT.parent.parent):
    text = str(_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from src.manuscript_integrity import missing_manuscript_figures  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--require-figures",
        action="store_true",
        help="fail unless every declared generated figure exists under output/figures/",
    )
    args = parser.parse_args(argv)
    missing, undeclared = missing_manuscript_figures(args.root)
    if undeclared:
        print(
            "[FAIL] undeclared generated figure link(s): "
            + ", ".join(undeclared)
            + "; add each to src/figures/manifest.py or fix the section link.",
            file=sys.stderr,
        )
        return 1
    if missing:
        remediation = (
            "Run `MPLBACKEND=Agg uv run --project . --extra dev python scripts/generate_figures.py` "
            "before manuscript rendering or validation."
        )
        if args.require_figures:
            print(
                "[FAIL] missing generated manuscript figure(s): "
                + ", ".join(missing)
                + ". "
                + remediation,
                file=sys.stderr,
            )
            return 1
        print(
            "[INFO] missing generated manuscript figure(s): "
            + ", ".join(missing)
            + ". "
            + remediation
        )
        return 0
    print("[PASS] all generated manuscript figure links resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
