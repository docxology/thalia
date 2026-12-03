# workflows

`THALIA CI` defines push and pull request triggers. Its test matrix uses
`UV_PYTHON` to select Python 3.11, 3.12, 3.13, or 3.14 for each job. The checkout
defaults to Python 3.14. The current development lock includes dependencies
whose Python support ends at 3.14. The pinned external manuscript SDK runs in
its own locked Python 3.14 environment.
[Workflow definition](ci.yml)

Each matrix job checks the lockfile, whitespace, compilation, types, lint, the
real public LongMemEval download/validation, generated test prerequisites, and
tests with at least 90% coverage of `src/`.

After the full matrix passes, packaging uses Python 3.13 to build and inspect the
wheel, installs it into a fresh environment outside the checkout, and checks the
installed `thalia-benchmark` and `thalia` commands and Python APIs without DSPy. Both
benchmark paths run `--per-category 1 --seed 7 --seed 9` across four methods
(`full_context`, `harness`, `lexical_only`, `adaptive`) and must produce 12
examples and 48 matched offline extractive method observations, with matching
cohort/prompt identities and validated scores, fingerprints, paired contrasts,
and requested/completed/failed accounting. The default benchmark
output must be relative to the caller's working directory. The query must
retrieve the supplied wifi password with citations. The job also regenerates
and validates the deterministic artifacts.

The exact check names to gate before merging or releasing are:

- `Python 3.11`
- `Python 3.12`
- `Python 3.13`
- `Python 3.14`
- `Packaging and deterministic artifacts`

There is no aggregate status job. Keep action and SDK revisions pinned to the
reviewed immutable commits; do not weaken coverage, benchmark, or artifact gates.
