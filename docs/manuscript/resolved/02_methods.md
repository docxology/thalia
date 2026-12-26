# Methods and architecture

The runtime is organized into typed packages: `compiler` (compilation and
optimization traces), `dspy_runtime` (DSPy integration), `evaluation`
(evaluation contracts and reporting), `figures` (deterministic figure output),
`memory` (episodic state and consolidation), `retrieval` (lexical/grep,
embedding, and weighted-RRF retrieval), `signatures` (typed prompt contracts),
and `stages` (pipeline stages). The CLI entry point is `src.cli:main` with the
benchmark command `src.benchmark_cli:main`.

Reproducibility is supported by a locked uv environment, deterministic offline
tests, version checks, generated API documentation, and explicit manuscript
validation. Quantitative manuscript sections are hydrated from generated
evaluation artifacts by `scripts/z_generate_manuscript_variables.py`; the
resolved snapshot here records only repository-level structure and boundaries.
