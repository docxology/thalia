#!/usr/bin/env python3
"""Thin orchestrator: record the surrogate-vs-learned retrieval measurement.

Compares the deterministic hashing-trigram semantic lane against a real neural
embedder (Ollama) on paraphrase probes the surrogate structurally cannot bridge,
and writes ``data/learned_retrieval.json`` — a tracked, regenerable measurement that
the figure pipeline and §evaluation tokens read. Logic lives in
:mod:`src.retrieval.learned`.

Needs a live Ollama embedding model; otherwise prints a notice, leaves any existing
``data/learned_retrieval.json`` untouched, and exits 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT.parent.parent):
    text = str(_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from src.retrieval.learned import DEFAULT_EMBED_MODEL, embed_model_available  # noqa: E402
from src.evaluation.accounting import runtime_provenance  # noqa: E402
from src.evaluation.statistics import wilson_interval  # noqa: E402


def _rate_ci(
    rate_summary: dict | None,
    recall: float | None,
    n: int,
) -> tuple[float, float, float] | None:
    """Derive a ``(rate, low, high)`` Wilson interval from exact observed trials."""
    if isinstance(rate_summary, dict):
        trials = int(rate_summary.get("trials", 0))
        if trials <= 0:
            return None
        return (float(rate_summary["rate"]), float(rate_summary["low"]), float(rate_summary["high"]))
    if recall is None or n <= 0:
        return None
    return wilson_interval(round(recall * n), n)


def main(output_path: str | Path | None = None) -> int | str:
    """Record the surrogate-vs-learned recall@1 comparison to an aggregate path."""
    if not embed_model_available():
        print(f"[skip] needs a live Ollama serving {DEFAULT_EMBED_MODEL}; tracked aggregate left as-is.")
        return 0

    from src.retrieval.learned import paraphrase_retrieval_probe

    result = paraphrase_retrieval_probe()
    result["runtime_provenance"] = runtime_provenance(
        models={"model": result.get("model"), "model_metadata": result.get("model_metadata")}
    )
    n = int(result["n_probes"])
    accounting = result.setdefault("sample_accounting", {})
    learned_rate = result.get("learned_rate")
    surrogate_rate = result.get("surrogate_rate")
    default_evaluated = int(learned_rate["trials"]) if isinstance(learned_rate, dict) else (0 if result.get("learned_recall_at_1") is None else n)
    n_evaluated = int(accounting.get("n_evaluated", default_evaluated))
    n_failed = int(accounting.get("n_failed", max(0, n - n_evaluated)))
    result["surrogate_recall_ci"] = _rate_ci(surrogate_rate, result.get("surrogate_recall_at_1"), n)
    result["learned_recall_ci"] = _rate_ci(learned_rate, result.get("learned_recall_at_1"), n_evaluated)
    accounting.update({
        "unit": "paraphrase_probe",
        "n_requested": n,
        "n_evaluated": n_evaluated,
        "n_failed": n_failed,
    })
    out_path = Path(output_path) if output_path is not None else PROJECT_ROOT / "data" / "learned_retrieval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    learned_val = result.get("learned_recall_at_1")
    learned_str = f"{learned_val:.3f}" if learned_val is not None else "n/a"
    print(f"recall@1  surrogate {result['surrogate_recall_at_1']:.3f}  |  learned {learned_str}")
    print(str(out_path))
    return str(out_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Record learned retrieval probes.")
    parser.add_argument("--output-path", type=Path, default=None, help="isolated aggregate output path")
    out = main(parser.parse_args().output_path)
    sys.exit(0 if isinstance(out, str) or out == 0 else 1)
