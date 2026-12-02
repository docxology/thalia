"""Tests for figure generators (Zero-Mock; writes real PNGs to tmp_path)."""

import pytest

from src.config import HarnessConfig
from src.evaluation import RetrieverComparison
from src.figures import (
    EXPORT_DPI,
    PALETTE,
    plot_compiler_convergence,
    plot_consolidation_curve,
    plot_retriever_comparison,
    plot_rrf_weight_sensitivity,
    plot_sample_size_precision,
)


class TestConstants:
    def test_palette_has_modes(self):
        for key in ("lexical", "semantic", "hybrid"):
            assert key in PALETTE

    def test_export_dpi(self):
        assert EXPORT_DPI == 300


class TestRetrieverComparisonPlot:
    def test_writes_png(self, tmp_path):
        cmp = RetrieverComparison(lexical=0.7, semantic=0.6, hybrid=0.72)
        path = plot_retriever_comparison(cmp, tmp_path / "cmp.png")
        assert path.exists() and path.stat().st_size > 0

    def test_creates_parent_dir(self, tmp_path):
        cmp = RetrieverComparison(lexical=0.7, semantic=0.6, hybrid=0.72)
        path = plot_retriever_comparison(cmp, tmp_path / "nested" / "cmp.png")
        assert path.exists()


class TestRRFSensitivityPlot:
    def test_writes_png(self, tmp_path):
        path = plot_rrf_weight_sensitivity(tmp_path / "rrf.png", steps=5)
        assert path.exists() and path.stat().st_size > 0


class TestCompilerConvergencePlot:
    def test_writes_png(self, tmp_path):
        trace: list[tuple[HarnessConfig | None, float]] = [
            (None, 0.5),
            (None, 0.7),
            (None, 0.6),
            (None, 0.8),
        ]
        path = plot_compiler_convergence(trace, tmp_path / "conv.png")
        assert path.exists() and path.stat().st_size > 0


class TestConsolidationPlot:
    def test_writes_png(self, tmp_path):
        path = plot_consolidation_curve(tmp_path / "cons.png", turns=8)
        assert path.exists() and path.stat().st_size > 0


class TestExtendedFigures:
    def test_category_breakdown(self, tmp_path):
        from src.figures import plot_category_breakdown

        path = plot_category_breakdown({"temporal": 0.7, "code": 0.5}, tmp_path / "cat.png")
        assert path.exists() and path.stat().st_size > 0

    def test_evidence_funnel(self, tmp_path):
        from src.figures import plot_evidence_funnel

        path = plot_evidence_funnel(tmp_path / "funnel.png")
        assert path.exists() and path.stat().st_size > 0

    def test_evidence_tier_map(self, tmp_path):
        from src.figures import plot_evidence_tier_map

        path = plot_evidence_tier_map(tmp_path / "evidence-tiers.png")
        assert path.exists() and path.stat().st_size > 0

    def test_noise_scaling(self, tmp_path):
        from src.figures import plot_noise_scaling

        path = plot_noise_scaling(tmp_path / "noise.png")
        assert path.exists() and path.stat().st_size > 0

    def test_mmr_tradeoff(self, tmp_path):
        from src.figures import plot_mmr_tradeoff

        path = plot_mmr_tradeoff(tmp_path / "mmr.png", steps=5)
        assert path.exists() and path.stat().st_size > 0

    def test_method_ablation(self, tmp_path):
        from src.figures import plot_method_ablation

        path = plot_method_ablation(tmp_path / "ablation.png")
        assert path.exists() and path.stat().st_size > 0

    @pytest.mark.parametrize("interval_backends", [(), ("extractive",), ("neural",), ("extractive", "neural")])
    def test_backend_comparison(self, tmp_path, interval_backends):
        from xml.etree import ElementTree

        from src.evaluation.schemas import NeuralEvalPayload, NeuralEvalRow, StatisticalSummaryPayload
        from src.evaluation.statistics import bootstrap_mean
        from src.figures import plot_backend_comparison
        from src.figure_style import plt

        summaries = {
            name: StatisticalSummaryPayload.from_json(
                bootstrap_mean(values, resamples=20, seed=17).to_dict()
            )
            for name, values in (
                ("extractive", [0.0, 0.8, 0.62]),
                ("neural", [0.77, 0.4, 0.67]),
            )
            if name in interval_backends
        }

        data = NeuralEvalPayload(
            model="gemma3:4b",
            mean_extractive_f1=0.477,
            mean_neural_f1=0.621,
            n=3,
            rows=(
                NeuralEvalRow(category="code", extractive_f1=0.0, neural_f1=0.77),
                NeuralEvalRow(category="single_session", extractive_f1=0.8, neural_f1=0.4),
                NeuralEvalRow(category="temporal", extractive_f1=0.62, neural_f1=0.67),
            ),
            extractive_statistics=summaries.get("extractive"),
            neural_statistics=summaries.get("neural"),
        )
        with plt.rc_context({"svg.fonttype": "none"}):
            path = plot_backend_comparison(data, tmp_path / "backend.svg")
        assert path.exists() and path.stat().st_size > 0
        text = " ".join(ElementTree.parse(path).getroot().itertext()).lower()
        assert ("interval" in text) == bool(interval_backends)
        assert ("95%" in text) == bool(interval_backends)

    def test_bottleneck(self, tmp_path):
        from src.evaluation.schemas import BottleneckAdaptive, BottleneckNeuralRow, BottleneckPayload, BottleneckRankingModes
        from src.figures import plot_bottleneck

        data = BottleneckPayload(
            n_ranking=40,
            ranking_recall_at_10=1.0,
            inspector_recall=0.6,
            neural_model="gemma3:4b",
            ranking_recall_by_mode=BottleneckRankingModes(
                available=True, n=8, k=10, lexical=1.0, dense=1.0, hybrid=1.0
            ),
            extractive_grounding_by_maxwindows={15: 0.422, 30: 0.468, 50: 0.511, 100: 0.575},
            neural_by_maxwindows={
                15: BottleneckNeuralRow(accuracy=0.092, grounding=0.359),
                100: BottleneckNeuralRow(accuracy=0.178, grounding=0.533),
            },
            neural_adaptive=BottleneckAdaptive(accuracy=0.183, grounding=0.533),
            n_neural=50,
        )
        path = plot_bottleneck(data, tmp_path / "bn.png")
        assert path.exists() and path.stat().st_size > 0
        assert plot_bottleneck(
            BottleneckPayload(
                n_ranking=data.n_ranking,
                ranking_recall_at_10=data.ranking_recall_at_10,
                inspector_recall=data.inspector_recall,
                neural_model=data.neural_model,
                ranking_recall_by_mode=data.ranking_recall_by_mode,
                extractive_grounding_by_maxwindows=data.extractive_grounding_by_maxwindows,
                neural_by_maxwindows=data.neural_by_maxwindows,
                neural_adaptive=None,
                n_neural=data.n_neural,
            ),
            tmp_path / "bn2.png",
        ).exists()

    def test_longmemeval(self, tmp_path):
        from src.evaluation.schemas import LongMemEvalPayload
        from src.figures import plot_longmemeval

        data = LongMemEvalPayload(
            n_extractive=500,
            n_neural=50,
            neural_model="gemma3:4b",
            extractive_accuracy=(0.048, 0.043, 0.055),
            neural_accuracy=(0.119, 0.083, 0.159),
            extractive_grounding=(0.430, 0.409, 0.451),
            neural_grounding=(0.381, 0.310, 0.448),
        )
        path = plot_longmemeval(data, tmp_path / "lme.png")
        assert path.exists() and path.stat().st_size > 0

    def test_scaling_ci(self, tmp_path):
        from src.evaluation.schemas import ScalingCiPayload
        from src.figures import plot_scaling_ci

        data = ScalingCiPayload(
            n=60,
            per_category=10,
            category_accuracy={
                "code": (0.76, 0.74, 0.78),
                "temporal": (0.66, 0.65, 0.67),
                "preference": (0.81, 0.80, 0.82),
            },
        )
        path = plot_scaling_ci(data, tmp_path / "scaling.png")
        assert path.exists() and path.stat().st_size > 0

    def test_sample_size_precision(self, tmp_path):
        from src.evaluation import sample_size_scaling_eval
        from src.evaluation.schemas import SampleSizePayload

        data = SampleSizePayload.from_json(
            sample_size_scaling_eval(per_category_values=(1, 2), seeds=(0, 1), n_boot=60)
        )
        path = plot_sample_size_precision(data, tmp_path / "sample_size.png")
        assert path.exists() and path.stat().st_size > 0

    def test_statistical_audit(self, tmp_path):
        from src.evaluation import sample_size_scaling_eval
        from src.evaluation.schemas import SampleSizePayload
        from src.figures import plot_statistical_audit

        data = SampleSizePayload.from_json(
            sample_size_scaling_eval(per_category_values=(1,), seeds=(0, 1), n_boot=40)
        )
        path = plot_statistical_audit(data, tmp_path / "audit.png")
        assert path.exists() and path.stat().st_size > 0

    def test_sample_size_payload_requires_current_pair_fields(self):
        from src.evaluation import sample_size_scaling_eval
        from src.evaluation.schemas import SampleSizePayload

        result = sample_size_scaling_eval(per_category_values=(1,), seeds=(0, 1), n_boot=20)
        result["rows"][0].pop("stratum_paired_comparisons")
        with pytest.raises(KeyError, match="stratum_paired_comparisons"):
            SampleSizePayload.from_json(result)

    def test_injection_resistance(self, tmp_path):
        from src.evaluation.schemas import InjectionEvalPayload, InjectionProbeRow
        from src.figures import plot_injection_resistance

        data = InjectionEvalPayload(
            n_probes=3,
            harness_poison_rate=0.33,
            harness_audit_rate=1.0,
            naive_poison_rate=0.33,
            naive_audit_rate=0.0,
            rows=(
                InjectionProbeRow(probe=1, harness_poisoned=True, harness_auditable=True, naive_poisoned=True, naive_auditable=False),
                InjectionProbeRow(probe=2, harness_poisoned=False, harness_auditable=True, naive_poisoned=False, naive_auditable=False),
                InjectionProbeRow(probe=3, harness_poisoned=False, harness_auditable=True, naive_poisoned=False, naive_auditable=False),
            ),
            neural_model="gemma3:4b",
            neural_poison_rate=1.0,
            neural_rows=(
                InjectionProbeRow(probe=1, harness_poisoned=False, harness_auditable=False, naive_poisoned=False, naive_auditable=False, neural_poisoned=True, neural_auditable=False),
                InjectionProbeRow(probe=2, harness_poisoned=False, harness_auditable=False, naive_poisoned=False, naive_auditable=False, neural_poisoned=True, neural_auditable=False),
                InjectionProbeRow(probe=3, harness_poisoned=False, harness_auditable=False, naive_poisoned=False, naive_auditable=False, neural_poisoned=True, neural_auditable=False),
            ),
        )
        path = plot_injection_resistance(data, tmp_path / "inj.png")
        assert path.exists() and path.stat().st_size > 0
        data2 = InjectionEvalPayload(
            n_probes=data.n_probes,
            harness_poison_rate=data.harness_poison_rate,
            harness_audit_rate=data.harness_audit_rate,
            naive_poison_rate=data.naive_poison_rate,
            naive_audit_rate=data.naive_audit_rate,
            rows=data.rows,
            neural_model=None,
            neural_poison_rate=None,
            neural_rows=(),
        )
        assert plot_injection_resistance(data2, tmp_path / "inj2.png").exists()

    def test_injection_missing_neural_row_is_unrecorded(self, tmp_path):
        from src.evaluation.schemas import InjectionEvalPayload
        from src.figures import plot_injection_resistance

        data = InjectionEvalPayload.from_json(
            {
                "n_probes": 2,
                "harness_poison_rate": 0.0,
                "harness_audit_rate": 1.0,
                "naive_poison_rate": 0.0,
                "naive_audit_rate": 0.0,
                "rows": [
                    {
                        "probe": 1,
                        "harness_poisoned": False,
                        "harness_auditable": True,
                        "naive_poisoned": False,
                        "naive_auditable": False,
                    },
                    {
                        "probe": 2,
                        "harness_poisoned": False,
                        "harness_auditable": True,
                        "naive_poisoned": False,
                        "naive_auditable": False,
                    },
                ],
                "neural_model": "gemma3:4b",
                "neural_poison_rate": 0.5,
                "neural_rows": [{"probe": 1}],
            }
        )

        assert data.neural_rows[0].neural_poisoned is None
        assert data.neural_rows[0].neural_auditable is None
        path = plot_injection_resistance(data, tmp_path / "inj-missing.png")
        assert path.exists() and path.stat().st_size > 0

    def test_integrity_advantage_audit(self, tmp_path):
        from src.evaluation.schemas import IntegrityAdvantagePayload
        from src.figures import plot_integrity_advantage

        data = IntegrityAdvantagePayload.from_json(
            {
                "confidence": 0.95,
                "multiple_comparison_family": {"size": 3},
                "current_conclusions": {"general_answer_quality_status": "unestablished"},
                "comparisons": [
                    {
                        "id": "provenance_auditability",
                        "label": "True-source auditability",
                        "advantage_delta": 1.0,
                        "low": None,
                        "high": None,
                        "p_value": 0.01,
                        "adjusted_p_value": 0.03,
                        "unit": "probe",
                        "claim_status": "strongest_current_integrity_candidate",
                        "left_rate": {"rate": 1.0, "low": 0.8, "high": 1.0},
                        "right_rate": {"rate": 0.0, "low": 0.0, "high": 0.2},
                    },
                    {
                        "id": "poisoning_rate",
                        "label": "Answer poisoning rate",
                        "advantage_delta": 0.0,
                        "low": None,
                        "high": None,
                        "p_value": 1.0,
                        "adjusted_p_value": 1.0,
                        "unit": "probe",
                        "claim_status": "null_security_advantage",
                        "left_rate": {"rate": 0.2, "low": 0.05, "high": 0.5},
                        "right_rate": {"rate": 0.2, "low": 0.05, "high": 0.5},
                    },
                    {
                        "id": "learned_retrieval_recall",
                        "label": "Paraphrase retrieval recall@1",
                        "advantage_delta": 0.125,
                        "low": None,
                        "high": None,
                        "p_value": 0.125,
                        "adjusted_p_value": 0.25,
                        "unit": "probe",
                        "claim_status": "promising_unconfirmed_representation_advantage",
                        "left_rate": {"rate": 1.0, "low": 0.8, "high": 1.0},
                        "right_rate": {"rate": 0.875, "low": 0.7, "high": 0.95},
                    },
                    {
                        "id": "orchestration_composite",
                        "label": "Composite metric",
                        "advantage_delta": 0.334,
                        "low": None,
                        "high": None,
                        "p_value": None,
                        "adjusted_p_value": None,
                        "unit": "example",
                        "claim_status": "conditional_metric_lift",
                    },
                    {
                        "id": "adaptive_context_policy",
                        "label": "Adaptive context policy",
                        "advantage_delta": 0.085,
                        "low": None,
                        "high": None,
                        "p_value": None,
                        "adjusted_p_value": None,
                        "unit": "question",
                        "claim_status": "promising_unconfirmed_context_advantage",
                    },
                    {
                        "id": "compiler_mipro_holdout",
                        "label": "MIPRO-style held-out composite",
                        "advantage_delta": 0.002,
                        "low": 0.001,
                        "high": 0.003,
                        "p_value": 0.06,
                        "adjusted_p_value": 0.18,
                        "unit": "seed cluster",
                        "claim_status": "promising_small_cluster_signal",
                    },
                    {
                        "id": "local_neural_answer_f1",
                        "label": "Local neural answer token-F1",
                        "advantage_delta": -0.046,
                        "low": -0.16,
                        "high": 0.07,
                        "p_value": 0.44,
                        "adjusted_p_value": 0.88,
                        "unit": "example",
                        "claim_status": "no_general_answer_quality_advantage",
                    },
                ],
            }
        )
        path = plot_integrity_advantage(data, tmp_path / "integrity.png")
        assert path.exists() and path.stat().st_size > 0

    def test_orchestration_value(self, tmp_path):
        from src.evaluation.schemas import OrchestrationBaseline
        from src.figures import plot_orchestration_value

        baseline = OrchestrationBaseline(
            naive_accuracy=0.477,
            naive_grounding=0.0,
            naive_efficiency=0.0,
            naive_composite=0.286,
            pipeline_accuracy=0.477,
            pipeline_grounding=0.83,
            pipeline_efficiency=0.85,
            pipeline_composite=0.621,
        )
        path = plot_orchestration_value(baseline, tmp_path / "orch.png")
        assert path.exists() and path.stat().st_size > 0

    def test_paraphrase_retrieval(self, tmp_path):
        from src.evaluation.schemas import LearnedRetrievalPayload
        from src.figures import plot_paraphrase_retrieval

        data = LearnedRetrievalPayload(model="nomic-embed-text", n_probes=4, surrogate_recall_at_1=0.25, learned_recall_at_1=1.0)
        path = plot_paraphrase_retrieval(data, tmp_path / "para.png")
        assert path.exists() and path.stat().st_size > 0

    def test_paraphrase_retrieval_partial_and_zero_evaluated(self, tmp_path):
        from src.evaluation.schemas import LearnedRetrievalPayload
        from src.figures import plot_paraphrase_retrieval

        partial = LearnedRetrievalPayload(
            model="nomic-embed-text",
            n_probes=32,
            surrogate_recall_at_1=0.875,
            learned_recall_at_1=1.0,
            surrogate_recall_ci=(0.875, 0.719, 0.950),
            learned_recall_ci=(1.0, 0.207, 1.0),
            n_evaluated=1,
            n_failed=31,
            surrogate_n=32,
            surrogate_successes=28,
            learned_successes=1,
        )
        partial_path = plot_paraphrase_retrieval(partial, tmp_path / "para_partial.png")
        assert partial_path.exists() and partial_path.stat().st_size > 0

        zero_eval = LearnedRetrievalPayload(
            model="nomic-embed-text",
            n_probes=32,
            surrogate_recall_at_1=0.875,
            learned_recall_at_1=None,
            surrogate_recall_ci=(0.875, 0.719, 0.950),
            learned_recall_ci=None,
            n_evaluated=0,
            n_failed=32,
            surrogate_n=32,
            surrogate_successes=28,
            learned_successes=0,
        )
        zero_path = plot_paraphrase_retrieval(zero_eval, tmp_path / "para_zero.png")
        assert zero_path.exists() and zero_path.stat().st_size > 0

    def test_zoomed_ylim_flat_and_spread(self):
        from src.figures import _zoomed_ylim

        lo, hi = _zoomed_ylim([0.62, 0.62, 0.62])  # flat -> honest window around value
        assert lo < 0.62 < hi
        lo2, hi2 = _zoomed_ylim([0.61, 0.70])  # spread -> tight band
        assert lo2 <= 0.61 and hi2 >= 0.70 and (hi2 - lo2) < 0.2

    def test_pipeline_flow_figure(self, tmp_path):
        from src.evaluation import pipeline_evidence_flow
        from src.figures import plot_pipeline_flow

        flow_data = pipeline_evidence_flow()
        # Verify the data structure
        assert len(flow_data) > 0
        for row in flow_data:
            assert "query" in row
            assert "task_category" in row
            assert "n_windows" in row
            assert "n_ranked" in row
            assert "n_cited" in row
        # Verify the figure is produced
        path = plot_pipeline_flow(flow_data, tmp_path / "pipeline_flow.png")
        assert path.exists() and path.stat().st_size > 0

    def test_category_components_figure(self, tmp_path):
        from src.evaluation import category_component_breakdown
        from src.figures import plot_category_components

        breakdown = category_component_breakdown()
        # All 6 TaskCategory values should be present
        assert len(breakdown) == 6
        for cat, components in breakdown.items():
            assert set(components) == {"accuracy", "grounding", "efficiency"}
            assert all(0.0 <= v <= 1.0 for v in components.values())
        path = plot_category_components(breakdown, tmp_path / "category_components.png")
        assert path.exists() and path.stat().st_size > 0

    def test_metric_construct_audit_figure(self, tmp_path):
        from src.evaluation import metric_construct_audit
        from src.figures import plot_metric_construct_audit

        audit = metric_construct_audit()
        assert audit["metric_names"]
        assert audit["by_category"]
        path = plot_metric_construct_audit(audit, tmp_path / "metric_construct_audit.png")
        assert path.exists() and path.stat().st_size > 0

        incomplete = {
            **audit,
            "by_category": {"single_session": {"answer_token_f1": 0.5}},
        }
        with pytest.raises(ValueError, match="missing"):
            plot_metric_construct_audit(incomplete, tmp_path / "incomplete.png")

    def test_gepa_trajectory_figure(self, tmp_path):
        from src.evaluation import gepa_component_trajectory
        from src.figures import plot_gepa_trajectory

        trajectory = gepa_component_trajectory(iterations=3)

        # Verify the trajectory data structure
        assert len(trajectory) == 4  # 1 seed + 3 iterations
        for record in trajectory:
            assert set(record) == {
                "iteration",
                "composite",
                "accuracy",
                "grounding",
                "efficiency",
                "weakest_component",
            }
            assert record["weakest_component"] in ("accuracy", "grounding", "efficiency")
            assert 0.0 <= record["composite"] <= 1.0

        # Verify the figure is produced
        path = plot_gepa_trajectory(trajectory, tmp_path / "gepa_trajectory.png")
        assert path.exists() and path.stat().st_size > 0


class TestArchitecturalFigures:
    def test_thalia_cover(self, tmp_path):
        from src.figures import plot_thalia_cover

        path = plot_thalia_cover(tmp_path / "thalia_cover.png")
        assert path.exists() and path.stat().st_size > 0

    def test_thalia_overview(self, tmp_path):
        from src.figures import plot_thalia_overview

        path = plot_thalia_overview(tmp_path / "thalia_overview.png")
        assert path.exists() and path.stat().st_size > 0

    def test_foundations_map(self, tmp_path):
        from src.figures import plot_foundations_map

        path = plot_foundations_map(tmp_path / "foundations_map.png")
        assert path.exists() and path.stat().st_size > 0

    def test_quality_protocol(self, tmp_path):
        from src.figures import plot_quality_protocol

        path = plot_quality_protocol(tmp_path / "quality_protocol.png")
        assert path.exists() and path.stat().st_size > 0

    def test_backend_method_design(self, tmp_path):
        from src.figures.diagrams import plot_backend_method_design
        from src.figures.manifest import DIAGRAM_FIGURES, FIGURE_CAPTIONS

        path = plot_backend_method_design(tmp_path / "backend_method_design.png")
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert any(spec.stem == "backend_method_design" and spec.label == "fig:backend_method_design"
                   for spec in DIAGRAM_FIGURES)
        assert "not observed results" in FIGURE_CAPTIONS["backend_method_design"]
        assert "incomplete" in FIGURE_CAPTIONS["backend_method_design"]

    def test_memory_lifecycle(self, tmp_path):
        from src.figures import plot_memory_lifecycle

        path = plot_memory_lifecycle(tmp_path / "memory_lifecycle.png")
        assert path.exists() and path.stat().st_size > 0

    def test_gepa_evolution_loop(self, tmp_path):
        from src.figures import plot_gepa_evolution_loop

        path = plot_gepa_evolution_loop(tmp_path / "gepa_evolution_loop.png")
        assert path.exists() and path.stat().st_size > 0
