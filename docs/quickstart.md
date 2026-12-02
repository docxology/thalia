# Quickstart

The canonical workflow runs from the standalone THALIA root. Every command
targets the project environment and development dependencies explicitly. A
template checkout can use equivalent `--project working/thalia` paths, but the
sibling template is an external integration boundary rather than a local
runtime prerequisite.

## Install & verify

```bash
uv sync --project . --locked --extra dev
uv run --project . --extra dev python scripts/00_preflight.py
```

On a fresh checkout, the full `pytest tests/` suite collects manuscript-variable,
integrity-advantage, and smoke artifact-validator tests that expect the local
deterministic prerequisites under `output/` — matching `.github/workflows/ci.yml`:

```bash
THALIA_ROOT="$PWD"
THALIA_TEMPLATE_SDK="$(mktemp -d "${TMPDIR:-/tmp}/thalia-template-sdk.XXXXXX")"
git init "$THALIA_TEMPLATE_SDK"
git -C "$THALIA_TEMPLATE_SDK" remote add origin https://github.com/docxology/template.git
git -C "$THALIA_TEMPLATE_SDK" fetch --depth 1 origin 4670c48cc490636455f2eac09ba4396baed9ffd7
git -C "$THALIA_TEMPLATE_SDK" checkout --detach FETCH_HEAD
uv sync --project "$THALIA_TEMPLATE_SDK" --python 3.14 --locked

PYTHONWARNINGS=error::ResourceWarning uv run --project . --extra dev python scripts/run_harness_eval.py
PYTHONWARNINGS=error::ResourceWarning uv run --project . --extra dev python scripts/run_compiler.py
PYTHONWARNINGS=error::ResourceWarning uv run --project . --extra dev python scripts/run_seed_sensitivity.py
PYTHONWARNINGS=error::ResourceWarning uv run --project . --extra dev python scripts/run_compiler_generalization.py \
  --per-category 10 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --gepa-iterations 4
uv run --project . --extra dev python scripts/analyze_integrity_advantage.py
uv run --project . --extra dev python scripts/run_pipeline.py
uv run --project . --extra dev python scripts/generate_figures.py
# Hydrate output/manuscript/ from inside the pinned Template SDK (Python 3.14)
# so find_template_root discovers the SDK from Path.cwd():
(cd "$THALIA_TEMPLATE_SDK" && uv run --locked --python 3.14 python "$THALIA_ROOT/scripts/z_generate_manuscript_variables.py")
uv run --project . --extra dev python scripts/run_demo.py
uv run --project . --extra dev python scripts/build_dashboard.py

PYTHONWARNINGS=error::ResourceWarning \
  uv run --project . --extra dev python -m pytest tests/ \
  --cov=src --cov-report=term-missing \
  --cov-report=json:output/reports/coverage.json \
  --junitxml=output/reports/pytest.xml --cov-fail-under=90
```

Unit tests outside those artifact-dependent suites (and the
[offline recall walkthrough](offline_recall.md)) run standalone without
pre-generating `output/`.

The project Python pin is 3.13. Live neural DSPy tests additionally require
`THALIA_LIVE_TESTS=1`, an installed DSPy SDK, and the local server/model.
They do not generate at collection time; optional DSPy classes skip without the
SDK. Offline HTTP loopback tests do not require a provider key. When running
`scripts/run_dspy.py`, live local Ollama inference is opt-in via `--live`; the
default invocation runs only the offline deterministic path.

For the pinned renderer and exact input order, see the
[manuscript build guide](manuscript/README.md).

## Run a query

Invoking `thalia` or `scripts/run_query.py` with no arguments prints usage help
and exits `0`; pass `--demo` to run the built-in deterministic demo, or supply
`--query` and `--session-history` directly:

```bash
uv run --project . --extra dev python scripts/run_query.py \
  --query "Where do I live?" \
  --session-history "User: I live in Lisbon." --json
```

Configure via a file, environment, or flags (lowest to highest precedence):

```bash
THALIA_TOP_K=4 uv run --project . --extra dev python scripts/run_query.py \
  --query "..." --config config/harness.yaml --rerank mmr --verify \
  --adaptive-windows --adaptive-window-ratio 5
```

Boolean overrides work in both directions: `--no-verify`,
`--no-query-expansion`, `--no-recall-memory`, and `--no-adaptive-windows`
disable an enabled file/environment setting for one invocation. Omission retains
the inherited value. Disabling verification prevents its optional extra model call.

## Multi-turn session (Python)

```python
# Run from the standalone THALIA root so `src` is importable.
from src.session import Session
with Session(db_path="episodes.db", memory_path="MEMORY.md") as s:
    s.ask("My wifi password is bluefish42")
    print(s.ask("What is the wifi password?").answer)
    print("turns:", s.turn_count)
# Session.close() is called automatically on __exit__
```

`Session` (and `EpisodicStore`) implement the context-manager protocol so the
SQLite connection is always closed, even on exception.
Derived-memory persistence errors still propagate, but SQLite is closed in a
`finally` path. If both the context body and flush fail, Python exception chaining
retains the original failure. `reset()` reopens disk-backed state rather than
deleting append-only episodes.


## Compare context-selection methods within a backend

The installed v0.4.0 wheel provides `thalia-benchmark` without a source checkout
or DSPy. For source use, replace that command with
`uv run --project . python scripts/run_backend_benchmark.py`.

Inspect the exact planned workload before allowing any inference:

```bash
thalia-benchmark --plan --ollama-model gemma3:1b \
  --method full_context --method harness --method lexical_only \
  --method adaptive --seed 0 --seed 1 --seed 2 --per-category 2
```

Planning prints JSON to stdout, performs no provider/model probes or completion
calls, and writes no report file. Counts are planned attempts, not observed
successes, cost, tokens, or latency estimates. Remove `--plan` to execute.

```bash
thalia-benchmark --method full_context --method harness \
  --method lexical_only --method adaptive \
  --seed 0 --seed 1 --seed 2 --per-category 2 \
  --n-boot 2000 --analysis-seed 0 --reference-method full_context \
  --output output/data/backend_offline.json
# Add an already-served model for real local inference:
thalia-benchmark --ollama-model gemma3:1b --num-ctx 8192 \
  --method full_context --method harness --seed 0 --seed 1 \
  --per-category 2 --timeout 120 \
  --output output/data/backend_local.json
uv run --project . --extra dev python scripts/build_dashboard.py \
  --backend-benchmark output/data/backend_local.json
uv run --project . --extra dev python \
  scripts/z_generate_manuscript_variables.py \
  --benchmark-report output/data/backend_local.json
```

Output paths are caller-relative. `--method` and `--seed` repeat; defaults are
`harness` and seed 0. `--config PATH` loads base YAML without harness environment
overrides; selected harness methods require verification disabled, while
full-context-only selection ignores unused harness verification settings.
`--num-ctx` is an optional requested
Ollama context, not guaranteed effective retention. Methods share the typed
renderer/query, not selected context. Extractive is always included. No retries,
benchmark response cache, or verification re-answers are performed.

Schema 2 replaces schema 1 with explicit methods, cell/group summaries and paired
within-backend contrasts. Old Python `seed`/root `config` callers must migrate
to `seeds`/`build_benchmark_methods`; old artifacts are rejected, not rewritten.
Preserve historical cohorts. Any missing pair suppresses delta/interval; a
single seed has no interval and small-seed warnings must remain visible.
Prompt characters are not billed tokens; end-to-end timing is not throughput or
cost. This is not expert quality, model ranking, power, or promotion.
Generated per-seed audit tables show the actual requested/complete denominators
and suppress a seed's mean if any of its pairs failed. They do not rescue an
incomplete whole contrast or add independent observations.

Selected model failures return nonzero and print an `.incomplete.json` sidecar,
preserving the last complete destination. Use that actual sidecar explicitly in
both consumers; an old complete file is not a new receipt. The
[benchmark guide](backend_benchmark.md) covers schema/provenance and cloud
consent. Cloud requires model selection plus `--allow-cloud`, sends prompts
outside the local process and may incur cost. A key alone never selects cloud.
The [local method study](local_method_study.md) separates its plan, preserved
original execution receipt and bounded statistical review.
For publication, stage the unchanged selected report under `output/data/` and
run both consumers from that same staged path. Their generated input receipts
bind the exact report bytes and final consumer artifacts; `validate_artifacts.py`
rejects divergent selections, mutation, or external-only missing release evidence.

`run_openrouter.py` is instead an optional direct-DSPy smoke diagnostic. It reads
only the process environment key `THALIA_OPENROUTER_API_KEY` (not `.env`), prints
a skip with no artifact when absent, and returns nonzero on runtime/model errors.
Its success output is `output/data/openrouter_result.json`, not the retained
`data/openrouter_eval.json` and not a matched backend benchmark.

## Regenerate artifacts

```bash
# Quick smoke grid (used by isolated script tests)
uv run --project . --extra dev python scripts/run_harness_eval.py
# Publication-size deterministic audit
uv run --project . --extra dev python scripts/run_harness_eval.py \
  --per-category-values 25 50 100 250 \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --n-boot 2000
uv run --project . --extra dev python scripts/run_compiler.py
uv run --project . --extra dev python scripts/run_seed_sensitivity.py
uv run --project . --extra dev python scripts/run_compiler_generalization.py \
  --per-category 10 \
  --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
  --gepa-iterations 4
# Any deliberately refreshed live evidence must be collected/reviewed BEFORE
# the source-bound integrity screen below. Offline builds retain data/*.json.
uv run --project . --extra dev python scripts/analyze_integrity_advantage.py
uv run --project . --extra dev python scripts/run_pipeline.py
uv run --project . --extra dev python scripts/generate_figures.py
uv run --project . --extra dev python scripts/z_generate_manuscript_variables.py
uv run --project . --extra dev python scripts/run_demo.py
# build_dashboard.py refreshes the manifest after every required output exists
uv run --project . --extra dev python scripts/build_dashboard.py
uv run --project . --extra dev python scripts/validate_artifacts.py

# Render LAST, after fresh artifacts; optional external integration.
# Optional external integration; requires a populated ../template checkout. The
# adapter creates a temporary exact project link and removes it on exit.
uv run --no-sync --project ../template python \
  scripts/render_pdf_external.py --skip-manuscript-hydration --validate
```

The PDF compiler and THALIA's local artifact checks are separable from the
template-side output-structure check. The adapter reports that external
boundary explicitly when optional template output directories are absent; it
never turns that condition into a fabricated local pass.
The template environment must already be provisioned under its own runtime
policy. Its current hydration admission requires Python 3.14 or newer, whereas
THALIA's tested development pin is Python 3.13. The sequence above hydrates and
validates in THALIA first, then renders those exact files with the existing
template runtime. Never skip hydration after changing manuscript inputs.

`run_harness_eval.py` also runs the seeded sample-size audit. Its accounting is
written to `output/reports/evaluation_accounting.json` and its deterministic
event log to `output/reports/evaluation_events.jsonl`, and one record per
example/method to `output/reports/evaluation_ledger.jsonl`. The precision and
stratified effect figures are `output/figures/sample_size_precision.png` and
`output/figures/statistical_audit.png`. The full audit's unique-example and
method-evaluation counts are generated in `output/data/eval_results.json`; inspect
that accounting bundle rather than copying counts into prose. Pass a smaller
grid explicitly when smoke-testing an isolated temporary output directory.

LongMemEval loading validates every record, aligned session array, and turn. The
neural recorder accepts `--neural-limit 100|250|500` and a resumable
`--checkpoint-path`; a timeout leaves the last valid committed aggregate intact.
The current recovery baseline is 50 neural examples, not a fabricated larger run.

## v2 live campaign (optional)

The v2 campaign is resumable and stores raw rows/checkpoints under the external
output root supplied by the caller. Run the campaign and bottleneck
diagnostic scripts with the neural extra only after checking model availability
and free disk space. A timeout or repeated model failure leaves the checkpoint
and marks the tier partial; partial reports are not promoted or used to replace
the retained `data/` aggregates. A valid code/config/model scope mismatch fails
closed rather than recomputing over an existing checkpoint; use a new campaign
ID or the explicit `--allow-scope-change` flag to create a sidecar scope. Inspect
the campaign report before resuming:

```bash
uv run --project . --extra neural python scripts/run_research_campaign.py \
  --output-root /path/to/external/thalia_campaigns
uv run --project . --extra neural python scripts/run_bottleneck_campaign.py \
  --output-root /path/to/external/thalia_campaigns
```

The deterministic extensions remain repository-local and regenerable:

```bash
uv run --project . --extra dev python scripts/run_seed_sensitivity.py
uv run --project . --extra dev python scripts/run_compiler_generalization.py
```

## Model-quality evidence lane

The operational campaign above is not a model-quality pass: it retains answer
hashes and automated diagnostics, not answer-level labels. The publication path
requires two independent expert raters and blinded adjudication. Raw answers and
annotation packets stay outside the repository under the caller's external
quality root.

The pilot supports two distinct modes:

1. **Exploratory local-LLM engineering diagnostic** (default `llm_judge`,
   non-promotable) — exercises packet, rubric, and provenance mechanics using
   local Ollama judge models:

```bash
uv run --project . --extra neural python \
  scripts/run_quality_campaign.py --phase pilot
```

2. **Publication-track expert-human pilot** (`--evaluation-mode expert_human`) —
   writes `pilot/protocol.json`, raw observations, and
   `annotation_template.jsonl` without requiring Ollama judge models:

```bash
uv run --project . --extra neural python \
  scripts/run_quality_campaign.py --phase pilot --evaluation-mode expert_human
```

For the publication track, collect the two independent blinded expert-rater
ledgers and expert adjudication against `annotation_template.jsonl`, analyze the
pilot with `pilot/protocol.json` and those expert-human annotations/adjudications,
review the rubric, and freeze the protocol using that same `pilot/protocol.json`
and pilot report digest before running the confirmatory phase (thresholds are
deliberately chosen only after pilot review):

```bash
uv run --project . --extra dev python scripts/analyze_quality.py --help
uv run --project . --extra dev python scripts/freeze_quality_protocol.py --help
uv run --project . --extra neural python scripts/run_quality_campaign.py \
  --phase confirmatory --protocol /path/to/frozen-quality-protocol.json
```

`promote_quality_report.py` refuses incomplete, below-threshold, or tampered
reports. Production readiness is assessed separately and is never implied by the
quality certificate.
