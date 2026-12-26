# Testing

Tests live under `tests/` and run with:

```bash
uv run --no-sync pytest tests/ -q
```

CI configuration: `.github/workflows/ci.yml`. The suite is deterministic and offline; tests use real
files or temporary fixtures and avoid mocking conformance-critical behavior.
The repository-standard checks in `../verification.md` accompany the domain
test suite.
