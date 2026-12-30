# Verification — THALIA: Typed Harness with Analytical Lexical-Integrated Architecture

For the `2026.12.30` development checkout, follow the
[Quickstart](quickstart.md#install--verify) from the repository root.
Install the locked development environment first. Run the release metadata
tests on the clean sources, then prepare the real benchmark, generate the
artifacts and inject the manuscript using the pinned Template SDK.
Run the full suite with the coverage gate in the Quickstart.
Check the remaining repository surfaces in the same environment.

```bash
uv run --no-sync python scripts/check_versioning.py --root .
uv run --no-sync python scripts/build_api_docs.py --check
uv run --no-sync python scripts/render_manuscript.py --root . --validate-only
uv run --no-sync python scripts/check_compliance.py --root .
```

| Surface | Verified by |
| --- | --- |
| Repository tests | [Quickstart with coverage](quickstart.md#install--verify) on prepared artifacts |
| CI workflows | `.github/workflows/ci.yml` |
| Manuscript sources | `python scripts/render_manuscript.py --root . --validate-only` (and render/check when applicable) |
| API docs freshness | `python scripts/build_api_docs.py --check` |
| Version consistency | `python scripts/check_versioning.py --root .` |
| Standard conformance | `python scripts/check_compliance.py --root .` |

## What this proves

The checks establish that the code tests pass in the documented environment,
that `docs/manuscript/` sources are complete and have no unresolved
placeholders, that `docs/api/index.md` matches the generated source index,
that development version `2026.12.30` agrees across package metadata, citation, and
changelog, and that all required docxology public-repository standard surfaces
exist. They do not independently validate scientific claims or external
services; repository-specific evidence and limitations live in `docs/` and the
manuscript.
