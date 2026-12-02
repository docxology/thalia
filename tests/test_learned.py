"""Tests for the optional learned-embedding semantic lane (Zero-Mock).

The deterministic surrogate side and the pure probe set are tested unconditionally;
the real Ollama embedder is exercised when a model is live and skipped otherwise.
Nothing is mocked.
"""

import os

import pytest

from src.evaluation.schemas import LearnedRetrievalPayload
from src.evaluation.statistics import wilson_interval
from src.retrieval.learned import (
    DEFAULT_DOCUMENT_PREFIX,
    DEFAULT_EMBED_MODEL,
    DEFAULT_QUERY_PREFIX,
    PARAPHRASE_PROBES,
    _with_prefix,
    embed_model_available,
    model_metadata_from_tags,
    summarize_paraphrase_rows,
    surrogate_recall_at_1,
)


class TestSurrogateAndProbes:
    def test_probes_are_well_formed(self):
        assert len(PARAPHRASE_PROBES) >= 3
        for query, docs, gold in PARAPHRASE_PROBES:
            assert isinstance(query, str) and query
            assert len(docs) >= 2 and 0 <= gold < len(docs)

    def test_surrogate_recall_is_a_fraction(self):
        # The hashing surrogate cannot bridge true paraphrases, so it should miss
        # most probes — a real, deterministic measurement (no mock).
        recall = surrogate_recall_at_1()
        assert 0.0 <= recall <= 1.0
        assert recall < 1.0  # the surrogate is morphological, not semantic

    def test_embed_model_probe_returns_bool(self):
        assert isinstance(embed_model_available(api_base="http://localhost:1"), bool)

    def test_model_metadata_from_tags_matches_bare_model_to_latest(self):
        tags = {
            "models": [
                {"name": "nomic-embed-text:latest", "digest": "abc123", "size": 42, "details": {"family": "nomic"}},
            ]
        }
        metadata = model_metadata_from_tags(tags, "nomic-embed-text")
        assert metadata["available"] is True
        assert metadata["model"] == "nomic-embed-text:latest"
        assert metadata["digest"] == "abc123"

    def test_model_metadata_missing_is_explicit(self):
        metadata = model_metadata_from_tags({"models": []}, "nomic-embed-text")
        assert metadata["available"] is False
        assert metadata["digest"] is None

    def test_default_embedding_prefixes_are_nomic_search_tasks(self):
        assert DEFAULT_DOCUMENT_PREFIX == "search_document: "
        assert DEFAULT_QUERY_PREFIX == "search_query: "


class TestWithPrefix:
    def test_none_prefix_returns_text_unchanged(self):
        assert _with_prefix("hello", None) == "hello"

    def test_empty_prefix_returns_text_unchanged(self):
        assert _with_prefix("hello", "") == "hello"

    def test_prefix_is_applied_when_missing(self):
        assert _with_prefix("world", "search_query: ") == "search_query: world"

    def test_prefix_not_doubled_when_already_present(self):
        assert _with_prefix("search_query: world", "search_query: ") == "search_query: world"


@pytest.mark.skipif(
    os.environ.get("THALIA_LIVE_TESTS") != "1" or not embed_model_available(),
    reason=f"opt-in THALIA_LIVE_TESTS=1 and a live Ollama serving {DEFAULT_EMBED_MODEL}",
)
class TestRealLearnedEmbedder:
    """Exercises a real neural embedder; the learned lane must beat the surrogate."""

    def test_learned_embedder_beats_surrogate_on_paraphrases(self):
        from src.retrieval.learned import learned_recall_at_1, surrogate_recall_at_1

        assert learned_recall_at_1() > surrogate_recall_at_1()

    def test_learned_index_ranks_paraphrase_gold_first(self):
        from src.retrieval.learned import LearnedSemanticIndex

        query, docs, gold = PARAPHRASE_PROBES[0]
        top = LearnedSemanticIndex(docs).top_k(query, k=1)
        assert top and top[0][0] == gold

    def test_learned_index_records_prefixes(self):
        from src.retrieval.learned import LearnedSemanticIndex

        _query, docs, _gold = PARAPHRASE_PROBES[0]
        index = LearnedSemanticIndex(docs)
        assert index.document_prefix == DEFAULT_DOCUMENT_PREFIX
        assert index.query_prefix == DEFAULT_QUERY_PREFIX

    def test_dense_rag_baseline_recovers_a_fact(self):
        from src.retrieval.learned import dense_rag_answer

        session = "User: the cat is grey.\nUser: the wifi password is bluefish42.\nUser: lunch is at noon."
        assert "bluefish42" in dense_rag_answer(session, "What is the wifi password?").lower()


class TestPartialAccounting:
    def test_partial_failure_uses_evaluated_denominator(self):
        rows = [
            {"probe": 1, "family": "schedule", "surrogate_hit": True, "learned_hit": True, "error_class": None},
            {"probe": 2, "family": "location", "surrogate_hit": False, "learned_hit": None, "error_class": "URLError"},
            {"probe": 3, "family": "quantity", "surrogate_hit": True, "learned_hit": None, "error_class": "URLError"},
            {"probe": 4, "family": "identity", "surrogate_hit": False, "learned_hit": None, "error_class": "URLError"},
        ]
        summary = summarize_paraphrase_rows(rows)
        assert summary["sample_accounting"] == {
            "unit": "paraphrase_probe",
            "n_requested": 4,
            "n_evaluated": 1,
            "n_failed": 3,
        }
        assert summary["learned_rate"]["trials"] == 1
        assert summary["learned_rate"]["successes"] == 1
        assert summary["learned_recall_ci"] == wilson_interval(1, 1)
        assert summary["surrogate_recall_ci"] == wilson_interval(2, 4)

        payload = LearnedRetrievalPayload.from_json(summary)
        assert payload.n_probes == 4
        assert payload.n_evaluated == 1
        assert payload.n_failed == 3
        assert payload.learned_successes == 1
        assert payload.surrogate_n == 4
        assert payload.surrogate_successes == 2

    def test_all_failed_sets_learned_metrics_to_none(self):
        rows = [
            {"probe": 1, "family": "schedule", "surrogate_hit": True, "learned_hit": None, "error_class": "TimeoutError"},
            {"probe": 2, "family": "location", "surrogate_hit": False, "learned_hit": None, "error_class": "TimeoutError"},
        ]
        summary = summarize_paraphrase_rows(rows)
        assert summary["learned_recall_at_1"] is None
        assert summary["learned_rate"] is None
        assert summary["learned_recall_ci"] is None
        assert summary["paired_binary_comparison"] is None
        assert summary["surrogate_recall_ci"] == wilson_interval(1, 2)
        assert summary["sample_accounting"]["n_evaluated"] == 0
        assert summary["sample_accounting"]["n_failed"] == 2

        payload = LearnedRetrievalPayload.from_json(summary)
        assert payload.learned_recall_at_1 is None
        assert payload.learned_recall_ci is None
        assert payload.n_evaluated == 0
        assert payload.n_failed == 2
