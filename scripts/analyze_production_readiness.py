#!/usr/bin/env python3
"""Aggregate operational acceptance observations without using model-quality evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT.parent.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from src.evaluation.accounting import fingerprint_json  # noqa: E402
from src.evaluation.production_readiness import (  # noqa: E402
    ProductionControls,
    ProductionObservation,
    ProductionReadinessProtocol,
    build_production_readiness_report,
    collect_request_ledger,
)
from src.evaluation.quality import load_jsonl  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument(
        "--request-ledger",
        type=Path,
        default=None,
        help="Optional request-ledger directory or manifest JSON beneath the observations root",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for name, raw in (("protocol", args.protocol), ("observations", args.observations), ("controls", args.controls)):
        if raw.is_symlink():
            raise ValueError(f"{name} input cannot be a symlink")
    protocol_path = args.protocol.resolve()
    observations_path = args.observations.resolve()
    controls_path = args.controls.resolve()
    protocol = ProductionReadinessProtocol.from_dict(json.loads(protocol_path.read_text(encoding="utf-8")))
    observations = load_jsonl(observations_path, ProductionObservation.from_dict)
    controls = ProductionControls.from_dict(json.loads(controls_path.read_text(encoding="utf-8")))
    provenance: dict[str, object] = {
        "protocol_path": str(protocol_path),
        "protocol_file_sha256": _sha256_file(protocol_path),
        "observations_path": str(observations_path),
        "observations_sha256": _sha256_file(observations_path),
        "controls_path": str(controls_path),
        "controls_sha256": _sha256_file(controls_path),
    }
    if args.request_ledger is not None:
        ledger_entries = collect_request_ledger(args.request_ledger, root=observations_path.parent)
        if not ledger_entries:
            raise ValueError("request ledger contains no entries")
        provenance["request_ledger"] = ledger_entries
        provenance["request_ledger_sha256"] = fingerprint_json(ledger_entries)
    else:
        default_ledger_dir = observations_path.parent / "request_ledger"
        if default_ledger_dir.exists() and not default_ledger_dir.is_symlink() and default_ledger_dir.is_dir():
            ledger_entries = collect_request_ledger(default_ledger_dir, root=observations_path.parent)
            if ledger_entries:
                provenance["request_ledger"] = ledger_entries
                provenance["request_ledger_sha256"] = fingerprint_json(ledger_entries)
    report = build_production_readiness_report(
        protocol,
        observations,
        controls,
        provenance=provenance,
    )
    report.write(args.output)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.status in {"ready", "complete_not_ready", "pending_evidence"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
