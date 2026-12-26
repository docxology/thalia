# Introduction

Long-context memory experiments need both flexible prompt optimization and
auditable evidence of what context was selected, stored, retrieved, and scored.
THALIA addresses that need with typed signatures, an inspectable context
inspector, episodic-first memory with gated consolidation, lexical-first hybrid
retrieval, and bounded optimization traces. The repository exposes the
implementation as importable modules under `src/`, thin orchestration scripts
under `scripts/`, and a pytest suite under `tests/`.
