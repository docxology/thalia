# Verification and reproducibility

Verification combines the repository pytest suite, version consistency checks
(`scripts/check_versioning.py --root .`), generated API documentation freshness
(`scripts/build_api_docs.py --check`), manuscript source validation
(`scripts/render_manuscript.py --root . --validate-only`), and the
public-repository standard audit (`scripts/check_compliance.py --root .`).
Generated experiment outputs belong under `output/` and are gitignored; they
must be regenerated from source rather than inferred from prose.
