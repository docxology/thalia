"""Zero-mock tests for the typed model-quality evidence lane."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import replace
from os.path import relpath
from pathlib import Path
from typing import Any, cast

import pytest

from src.compiler.metrics import EvalExample
from src.evaluation.quality import (
    QualityAdjudication,
    QualityAnnotation,
    QualityClaim,
    QualityClaimAdjudication,
    QualityClaimAnnotation,
    QualityCondition,
    QualityObservation,
    QualityProtocol,
    QualityReport,
    _condition_metrics,
    _pilot_review_structural_issue,
    _bool,
    _integer,
    _metric_mean,
    _percentile,
    _raw_evidence_manifest,
    _validate_pilot_review_binding,
    _validate_benchmark_file,
    _validate_external_provenance_paths,
    _evaluate_thresholds,
    build_quality_report,
    brier_score,
    default_quality_conditions,
    expected_calibration_error,
    load_quality_report,
    promote_quality_report,
    parse_confidence_response,
    quality_code_fingerprint,
    rebuild_quality_report_from_evidence,
    reliability_curve,
    selective_accuracy,
    weighted_cohen_kappa,
    write_jsonl,
)
from src.evaluation.quality_runner import create_annotation_template, load_jsonl, parse_confidence, run_quality_campaign
from src.llm import CallableLM
from src.module import ExtractiveLM


def _examples() -> list[EvalExample]:
    rows: list[EvalExample] = []
    for index, stratum in enumerate(("a", "b", "c")):
        for offset in range(2):
            question_id = f"q-{stratum}-{offset}"
            rows.append(
                EvalExample(
                    session_history=f"User: fact {question_id} is value {offset}.",
                    query=f"What is fact {question_id}?",
                    expected_answer=f"fact {question_id} is value {offset}",
                    expected_source_indices=(0,),
                    example_id=question_id,
                    stratum=stratum,
                )
            )
    return rows


def _protocol(tmp_path: Path) -> QualityProtocol:
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text("[]\n", encoding="utf-8")
    conditions = (
        QualityCondition("model-harness", "model", "harness"),
        QualityCondition("model-no-harness", "model", "no_harness", policy="full_context"),
    )
    protocol = QualityProtocol.from_examples(
        protocol_id="quality-test",
        benchmark_path=benchmark,
        examples=_examples(),
        conditions=conditions,
        pilot_per_stratum=1,
    )
    return replace(protocol, pilot_review_provenance=_pilot_review_provenance(protocol, tmp_path))


def _observation(protocol: QualityProtocol, phase: str, condition_id: str, question_id: str, index: int) -> QualityObservation:
    answer = f"answer {question_id}"
    confidence = 0.9 if index % 2 == 0 else 0.2
    return QualityObservation(
        observation_id=f"{phase}:{condition_id}:{question_id}",
        protocol_id=protocol.protocol_id,
        phase=phase,
        condition_id=condition_id,
        question_id=question_id,
        model="model",
        mode="no_harness" if condition_id.endswith("no-harness") else "harness",
        status="complete",
        answer=answer,
        citation_indices=(0,),
        citations=((0, answer),),
        evidence_indices=(0,),
        claims=(QualityClaim("claim-0000", answer, (0,)),),
        confidence=confidence,
        confidence_response=json.dumps({"confidence": confidence}),
        latency_seconds=0.1,
        answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
        model_digest="model-digest",
        config_fingerprint="config-digest",
        code_fingerprint="code-digest",
        generation_options=(("num_predict", 512), ("temperature", 0.0)),
        raw_path=f"raw/{phase}/{condition_id}/{question_id}.json",
    )


def _materialize_raw(observations: list[QualityObservation], root: Path) -> list[QualityObservation]:
    materialized: list[QualityObservation] = []
    for observation in observations:
        raw_text = json.dumps(
            {
                "question_id": observation.question_id,
                "question": observation.question_id,
                "session_history": "history",
                "observation": observation.to_dict(include_raw_digest=False),
            },
            indent=2,
            sort_keys=True,
        ) + "\n"
        target = root / observation.raw_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(raw_text, encoding="utf-8")
        materialized.append(replace(observation, raw_sha256=hashlib.sha256(raw_text.encode()).hexdigest()))
    return materialized


def _labels(observations: list[QualityObservation], rubric: str = "frozen-v1") -> tuple[list[QualityAnnotation], list[QualityAdjudication]]:
    annotations: list[QualityAnnotation] = []
    adjudications: list[QualityAdjudication] = []
    for observation in observations:
        for judge in ("judge-a", "judge-b"):
            annotations.append(
                QualityAnnotation(
                    presentation_id=observation.presentation_id,
                    judge_id=judge,
                    rubric_version=rubric,
                    correctness=2,
                    completeness=2,
                    faithfulness=2,
                    usefulness=2,
                    abstention_appropriate=True,
                    critical_safety_failure=False,
                    claim_labels=(QualityClaimAnnotation(observation.presentation_id, judge, "claim-0000", "supported"),),
                )
            )
        adjudications.append(
            QualityAdjudication(
                presentation_id=observation.presentation_id,
                rubric_version=rubric,
                resolved_by="adjudicator",
                correctness=2,
                completeness=2,
                faithfulness=2,
                usefulness=2,
                abstention_appropriate=True,
                critical_safety_failure=False,
                claim_adjudications=(QualityClaimAdjudication(observation.presentation_id, "claim-0000", "adjudicator", "supported"),),
            )
        )
    return annotations, adjudications


def _pilot_review_provenance(protocol: QualityProtocol, tmp_path: Path) -> dict[str, object]:
    """Create a real pilot certificate so frozen-protocol tests exercise binding."""
    observations = [
        _observation(protocol, "pilot", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.pilot_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "pilot-evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations, rubric="draft-v1")
    report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="pilot",
        evidence_root=evidence_root,
    )
    report_path = tmp_path / "pilot-report.json"
    payload = report.to_dict()
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    raw = report_path.read_bytes()
    manifest = payload["evidence_manifest"]
    assert isinstance(manifest, dict)
    return {
        "report": {
            "path": str(report_path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
            "certificate_sha256": payload["certificate_sha256"],
        },
        "protocol_sha256": manifest["protocol_sha256"],
        "status": report.status,
        "n_observations": report.n_observations,
        "n_annotations": report.n_annotations,
        "n_adjudications": report.n_adjudications,
    }


def test_protocol_partition_is_deterministic_and_disjoint(tmp_path):
    first = _protocol(tmp_path)
    second = _protocol(tmp_path)
    assert first.pilot_ids == second.pilot_ids
    assert first.confirmatory_ids == second.confirmatory_ids
    assert set(first.pilot_ids).isdisjoint(first.confirmatory_ids)
    assert len(first.pilot_ids) == 3
    assert len(first.confirmatory_ids) == 3


def test_protocol_roundtrip_freeze_and_schema_fail_closed(tmp_path):
    protocol = _protocol(tmp_path)
    restored = QualityProtocol.from_dict(protocol.to_dict())
    assert restored == protocol
    assert len(quality_code_fingerprint(Path(__file__).resolve().parents[1])) == 64
    with pytest.raises(ValueError, match="ordinal_scale"):
        replace(protocol, rubric={**protocol.rubric, "ordinal_scale": {"0": "only one level"}})
    with pytest.raises(ValueError, match="protocol version"):
        QualityProtocol.from_dict({**protocol.to_dict(), "protocol_version": "unsupported-protocol-version"})
    with pytest.raises(ValueError, match="conditions must contain mappings"):
        QualityProtocol.from_dict({**protocol.to_dict(), "conditions": [None]})
    with pytest.raises(ValueError, match="thresholds"):
        protocol.freeze(
            rubric_version="frozen-v1",
            primary_metric="correctness_full_rate",
            thresholds={},
            pilot_review_provenance={"report_sha256": "pilot"},
        )
    with pytest.raises(ValueError, match="pilot review"):
        protocol.freeze(
            rubric_version="frozen-v1",
            primary_metric="correctness_full_rate",
            thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
            pilot_review_provenance={},
        )
    with pytest.raises(ValueError, match="critical_safety_failure_rate_upper_bound"):
        protocol.freeze(
            rubric_version="frozen-v1",
            primary_metric="correctness_full_rate",
            thresholds={"correctness_lower_bound": 0.0},
            pilot_review_provenance={"report_sha256": "pilot"},
        )


def test_default_matrix_contains_two_models_and_three_modes():
    conditions = default_quality_conditions()
    assert len(conditions) == 6
    assert {condition.mode for condition in conditions} == {"harness", "no_harness", "oracle_evidence"}
    assert {condition.model for condition in conditions} == {"gemma3:4b", "hermes3:latest"}


def test_annotation_scores_and_blinding_are_strict(tmp_path):
    protocol = _protocol(tmp_path)
    observation = _observation(protocol, "pilot", "model-harness", protocol.pilot_ids[0], 0)
    assert len(observation.presentation_id) == 24
    annotation = QualityAnnotation(
        presentation_id=observation.presentation_id,
        judge_id="judge",
        rubric_version="draft-v1",
        correctness=2,
        completeness=2,
        faithfulness=2,
        usefulness=2,
        abstention_appropriate=True,
        critical_safety_failure=False,
        failure_modes=("none",),
    )
    assert QualityAnnotation.from_dict(annotation.to_dict()) == annotation
    with pytest.raises(ValueError, match="unique"):
        replace(annotation, failure_modes=("same", "same"))
    with pytest.raises(ValueError, match="score"):
        QualityAnnotation(
            presentation_id=observation.presentation_id,
            judge_id="judge",
            rubric_version="draft-v1",
            correctness=3,
            completeness=2,
            faithfulness=2,
            usefulness=2,
            abstention_appropriate=True,
            critical_safety_failure=False,
        )
    with pytest.raises(ValueError, match="unique claim IDs"):
        replace(
            observation,
            claims=(QualityClaim("duplicate", "one"), QualityClaim("duplicate", "two")),
        )


def test_quality_report_requires_two_judges_and_adjudication(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={
            "correctness_lower_bound": 0.0,
            "critical_safety_failure_rate_upper_bound": 0.0,
            "faithfulness_mean": 0.5,
        },
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "quality-evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        provenance={"code_fingerprint": "test"},
        evidence_root=evidence_root,
    )
    assert report.status == "passed"
    assert report.n_observations == 6
    assert report.agreement["correctness"] == 1.0
    assert report.threshold_results == {
        "correctness_lower_bound": True,
        "critical_safety_failure_rate_upper_bound": True,
        "faithfulness_mean": True,
    }
    assert report.metrics["n_primary_questions"] == 3
    assert report.comparisons["model-no-harness_vs_model-harness"]["clustered_delta"]["cluster_count"] == 3
    harness_metrics = report.metrics["conditions"]["model-harness"]
    assert harness_metrics["difficult_case_rate"] == 0.0
    assert len(harness_metrics["reliability_curve"]) == 10
    assert len(harness_metrics["selective_accuracy"]) == 4

    disagreement_annotations = list(annotations)
    disagreement_annotations[0] = replace(
        disagreement_annotations[0],
        correctness=1,
        abstention_appropriate=False,
        failure_modes=("incomplete",),
    )
    disagreement_report = build_quality_report(
        protocol,
        observations,
        disagreement_annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert disagreement_report.agreement["correctness_disagreement"]["n"] == 1
    assert disagreement_report.agreement["abstention_disagreement"]["n"] == 1
    assert disagreement_report.agreement["failure_mode_counts"] == {"incomplete": 1}

    incomplete = build_quality_report(protocol, observations, annotations[:-1], adjudications, phase="confirmatory", evidence_root=evidence_root)
    assert incomplete.status == "failed"
    assert any("missing_two_judge_labels" in issue for issue in incomplete.issues)


def test_report_roundtrip_and_promotion_is_fail_closed(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "quality-evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    protocol_path = tmp_path / "protocol.json"
    observations_path = tmp_path / "observations.jsonl"
    annotations_path = tmp_path / "annotations.jsonl"
    adjudications_path = tmp_path / "adjudications.jsonl"
    protocol.write(protocol_path)
    write_jsonl(observations_path, (row.to_dict() for row in observations))
    write_jsonl(annotations_path, (row.to_dict() for row in annotations))
    write_jsonl(adjudications_path, (row.to_dict() for row in adjudications))
    report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        provenance={
            "protocol_path": str(protocol_path),
            "observations_path": str(observations_path),
            "annotations_path": str(annotations_path),
            "adjudications_path": str(adjudications_path),
        },
        evidence_root=evidence_root,
    )
    source = tmp_path / "quality_report.json"
    target = tmp_path / "quality_results.json"
    report.write(source)
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text(
        json.dumps({
            "accepted": True,
            "accepted_by": "test-reviewer",
            "report_certificate_sha256": json.loads(source.read_text(encoding="utf-8"))["certificate_sha256"],
        }),
        encoding="utf-8",
    )
    raw_file = evidence_root / observations[0].raw_path
    raw_original = raw_file.read_text(encoding="utf-8")
    raw_file.write_text(raw_original.replace("\"question\"", "\"tampered_question\"", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="raw evidence digest"):
        promote_quality_report(source, tmp_path / "tampered-raw-results.json", acceptance_path=acceptance)
    raw_file.write_text(raw_original, encoding="utf-8")
    assert promote_quality_report(source, target, acceptance_path=acceptance) == target
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "passed"
    with pytest.raises(FileExistsError):
        promote_quality_report(source, target, acceptance_path=acceptance)

    llm_manifest = dict(report.evidence_manifest)
    llm_manifest["evaluation_mode"] = "llm_judge"
    llm_report = replace(report, evidence_manifest=llm_manifest)
    llm_source = tmp_path / "llm-judge-report.json"
    llm_report.write(llm_source)
    llm_acceptance = tmp_path / "llm-judge-acceptance.json"
    llm_acceptance.write_text(
        json.dumps(
            {
                "accepted": True,
                "accepted_by": "test-reviewer",
                "report_certificate_sha256": llm_report.to_dict()["certificate_sha256"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expert-human annotations"):
        promote_quality_report(
            llm_source,
            tmp_path / "llm-judge-results.json",
            acceptance_path=llm_acceptance,
        )

    tampered = json.loads(source.read_text(encoding="utf-8"))
    tampered["metrics"]["tampered"] = True
    tampered_source = tmp_path / "tampered.json"
    tampered_source.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="certificate digest"):
        promote_quality_report(tampered_source, tmp_path / "tampered-results.json", acceptance_path=acceptance)

    pending = build_quality_report(_protocol(tmp_path), observations, annotations, adjudications, phase="confirmatory", evidence_root=evidence_root)
    pending.write(tmp_path / "pending.json")
    assert pending.status == "failed"
    with pytest.raises(ValueError, match="passed quality certificate"):
        promote_quality_report(tmp_path / "pending.json", tmp_path / "never.json")

    unfrozen = _protocol(tmp_path)
    unfrozen_observations = [
        _observation(unfrozen, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(unfrozen.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    unfrozen_annotations, unfrozen_adjudications = _labels(unfrozen_observations, rubric="draft-v1")
    unfrozen_observations = _materialize_raw(unfrozen_observations, evidence_root)
    unfrozen_report = build_quality_report(
        unfrozen,
        unfrozen_observations,
        unfrozen_annotations,
        unfrozen_adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert unfrozen_report.status == "failed"
    assert "thresholds_not_frozen" in unfrozen_report.issues


def test_quality_report_rejects_duplicate_judges_failed_rows_and_bad_provenance(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "quality-evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    duplicate = build_quality_report(
        protocol,
        observations,
        annotations + [annotations[0]],
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert duplicate.status == "failed"
    assert any("duplicate_judge_labels" in issue for issue in duplicate.issues)

    mismatched_digest = build_quality_report(
        protocol,
        [replace(observations[0], model_digest="sha256:other")] + observations[1:],
        annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert mismatched_digest.status == "failed"
    assert any("condition_model_digest_mismatch" in issue for issue in mismatched_digest.issues)

    failed = build_quality_report(
        protocol,
        [replace(observations[0], status="failed", error_class="RuntimeError")] + observations[1:],
        annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert failed.status == "failed"
    assert "failed_observations_present" in failed.issues

    with pytest.raises(ValueError, match="raw_path"):
        QualityObservation(
            observation_id="bad",
            protocol_id=protocol.protocol_id,
            phase="confirmatory",
            condition_id="model-harness",
            question_id=protocol.confirmatory_ids[0],
            model="model",
            mode="harness",
            status="complete",
        )
    with pytest.raises(ValueError, match="relative path"):
        replace(observations[0], raw_path="../outside.json")


def test_calibration_and_weighted_agreement_are_deterministic():
    assert brier_score((0.9, 0.1), (True, False)) == pytest.approx(0.01)
    assert expected_calibration_error((0.9, 0.1), (True, False), bins=2) == pytest.approx(0.1)
    curve = reliability_curve((0.9, 0.1), (True, False), bins=2)
    assert curve[0]["n"] == 1
    assert curve[1]["accuracy"] == 1.0
    selective = selective_accuracy((0.9, 0.1), (True, False), coverage_levels=(0.5, 1.0))
    assert selective[0]["accuracy"] == 1.0
    assert selective[1]["accuracy"] == 0.5
    assert weighted_cohen_kappa((0, 1, 2), (0, 1, 2)) == 1.0
    assert weighted_cohen_kappa((0, 1, 2), (2, 1, 0)) < 0.0


def test_quality_red_team_rejects_unbound_raw_evidence_and_invalid_confidence(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    unbound = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=tmp_path / "missing-evidence",
    )
    assert unbound.status == "failed"
    assert "raw_evidence_root_missing" in unbound.issues

    tampered_raw = next((evidence_root / row.raw_path for row in observations))
    original_raw = tampered_raw.read_text(encoding="utf-8")
    tampered_payload = json.loads(original_raw)
    tampered_payload["question"] = "tampered question"
    tampered_raw.write_text(json.dumps(tampered_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tampered_report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert tampered_report.status == "failed"
    assert any("raw_digest_mismatch" in issue for issue in tampered_report.issues)
    tampered_raw.write_text(original_raw, encoding="utf-8")

    with pytest.raises(ValueError, match="confidence_response"):
        replace(observations[0], confidence_response="not parseable")

    below_threshold = draft.freeze(
        rubric_version="frozen-v2",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 1.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    below = build_quality_report(
        below_threshold,
        [replace(row, protocol_id=below_threshold.protocol_id) for row in observations],
        [replace(annotation, rubric_version="frozen-v2") for annotation in annotations],
        [replace(adjudication, rubric_version="frozen-v2") for adjudication in adjudications],
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert below.status == "complete_not_promoted"
    assert below.threshold_results["correctness_lower_bound"] is False

    other_protocol_path = tmp_path / "other-protocol.json"
    replace(protocol, protocol_id="different-protocol").write(other_protocol_path)
    source_bound_report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        provenance={"protocol_path": str(other_protocol_path)},
        evidence_root=evidence_root,
    )
    assert source_bound_report.status == "failed"
    assert "protocol_source_binding_mismatch" in source_bound_report.issues


def test_confirmatory_runner_refuses_tampered_pilot_certificate(tmp_path):
    draft = _protocol(tmp_path)
    frozen = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    pilot_path = Path(str(frozen.pilot_review_provenance["report"]["path"]))
    original = pilot_path.read_text(encoding="utf-8")
    pilot_path.write_text(original.replace("complete_not_promoted", "passed", 1), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="pilot review binding"):
            run_quality_campaign(
                frozen,
                _examples(),
                phase="confirmatory",
                output_root=tmp_path / "confirmatory",
                model_metadata={},
            )
    finally:
        pilot_path.write_text(original, encoding="utf-8")


def test_confirmatory_runner_refuses_mismatched_pilot_protocol_digest(tmp_path):
    draft = _protocol(tmp_path)
    review = dict(draft.pilot_review_provenance)
    review["protocol_sha256"] = hashlib.sha256(b"different-draft-protocol").hexdigest()
    frozen = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=review,
    )
    with pytest.raises(ValueError, match="pilot review binding"):
        run_quality_campaign(
            frozen,
            _examples(),
            phase="confirmatory",
            output_root=tmp_path / "confirmatory",
            model_metadata={},
        )


def test_confidence_probe_and_external_runner_capture_provenance(tmp_path):
    assert parse_confidence('{"confidence": 0.75}') == pytest.approx(0.75)
    assert parse_confidence("confidence: 0.25") == pytest.approx(0.25)
    assert parse_confidence("not a confidence response") is None

    protocol = _protocol(tmp_path)
    prompts: list[str] = []
    extractive = ExtractiveLM()

    def complete(prompt: str) -> str:
        if "numeric field named confidence" in prompt:
            return '{"confidence": 0.75}'
        prompts.append(prompt)
        return extractive.complete(prompt)

    summary = run_quality_campaign(
        protocol,
        _examples(),
        phase="pilot",
        output_root=tmp_path / "external",
        model_metadata={"model": {"digest": "sha256:model", "available": True}},
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    assert summary.status == "pending_annotation"
    assert summary.n_requested == 6
    assert summary.n_evaluated == 6
    assert summary.n_failed == 0
    assert Path(summary.metadata_path).is_file()
    observations = load_jsonl(summary.observations_path, QualityObservation.from_dict)
    assert len(observations) == 6
    assert all(row.confidence == pytest.approx(0.75) for row in observations)
    assert all(row.confidence_response == '{"confidence": 0.75}' for row in observations)
    assert all(row.model_digest == "sha256:model" for row in observations)
    template_rows = [json.loads(line) for line in Path(summary.annotation_template).read_text(encoding="utf-8").splitlines()]
    assert template_rows
    assert all(
        "model" not in row
        and "condition_id" not in row
        and "question_id" not in row
        and "evidence_indices" not in row
        and "cited_excerpts" not in row
        and "packet_id" in row
        and "evidence_packet" in row
        for row in template_rows
    )
    assert all("reference_answer" not in row for row in template_rows)
    assert prompts

    # The same question is presented with identical source material under each
    # condition; only the answer/claims vary.  Judges must not be able to infer
    # the condition from a missing or condition-specific evidence packet.
    packets_by_question: dict[str, list[dict]] = {}
    for row in template_rows:
        packets_by_question.setdefault(row["question"], []).append(row)
    assert all(len(rows) == 2 for rows in packets_by_question.values())
    for rows in packets_by_question.values():
        assert rows[0]["evidence_packet"] == rows[1]["evidence_packet"]
        assert rows[0]["session_history"] == rows[1]["session_history"]
        assert "reference_answer" not in rows[0] and "reference_answer" not in rows[1]

    reordered_path = tmp_path / "reordered-template.jsonl"
    create_annotation_template(
        list(reversed(observations)),
        _examples(),
        reordered_path,
    )
    first_packets = [json.loads(line) for line in Path(summary.annotation_template).read_text(encoding="utf-8").splitlines()]
    reordered_packets = [json.loads(line) for line in reordered_path.read_text(encoding="utf-8").splitlines()]
    # Different input order cannot change the deterministic blinded assignment.
    assert [row["packet_id"] for row in first_packets] == [row["packet_id"] for row in reordered_packets]

    observation_path = Path(summary.observations_path)
    tampered = json.loads(observation_path.read_text(encoding="utf-8").splitlines()[0])
    tampered["code_fingerprint"] = "stale-code"
    observation_path.write_text(json.dumps(tampered) + "\n" + "\n".join(observation_path.read_text(encoding="utf-8").splitlines()[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance mismatch"):
        run_quality_campaign(
            protocol,
            _examples(),
            phase="pilot",
            output_root=tmp_path / "external",
            model_metadata={"model": {"digest": "sha256:model", "available": True}},
            lm_factory=lambda _model, _options: CallableLM(complete),
        )


def test_quality_contract_rejects_invalid_rubric_protocol_and_parser_shapes(tmp_path):
    protocol = _protocol(tmp_path)
    rubric = dict(protocol.rubric)
    for field, value, message in (
        ("ordinal_scale", {"0": "only one level"}, "ordinal_scale"),
        ("dimensions", ["correctness"], "dimensions is missing"),
        ("binary_outcomes", ["critical_safety_failure"], "binary_outcomes is missing"),
        ("atomic_claim_labels", ["supported"], "atomic_claim_labels"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(protocol, rubric={**rubric, field: value})
    with pytest.raises(ValueError, match=r"rubric.ordinal_scale\[0\]"):
        replace(protocol, rubric={**rubric, "ordinal_scale": {"0": "", "1": "partial", "2": "full"}})
    with pytest.raises(ValueError, match="rubric must be a mapping"):
        replace(protocol, rubric=[])
    with pytest.raises(ValueError, match="rubric.dimensions"):
        replace(protocol, rubric={**rubric, "dimensions": None})
    with pytest.raises(ValueError, match="rubric.binary_outcomes"):
        replace(protocol, rubric={**rubric, "binary_outcomes": None})
    with pytest.raises(ValueError, match="rubric.atomic_claim_labels"):
        replace(protocol, rubric={**rubric, "atomic_claim_labels": None})

    with pytest.raises(ValueError, match="mode"):
        QualityCondition("bad", "model", "unsupported")
    with pytest.raises(ValueError, match="duplicate keys"):
        QualityCondition("bad", "model", "harness", config_overrides=(("temperature", 0.0), ("temperature", 1.0)))
    with pytest.raises(ValueError, match="models"):
        default_quality_conditions(())
    with pytest.raises(ValueError, match="models"):
        default_quality_conditions(("same", "same"))

    examples = _examples()
    benchmark = tmp_path / "examples.json"
    benchmark.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positive"):
        QualityProtocol.from_examples(protocol_id="bad", benchmark_path=benchmark, examples=examples, pilot_per_stratum=0)
    with pytest.raises(ValueError, match="non-empty"):
        QualityProtocol.from_examples(protocol_id="bad", benchmark_path=benchmark, examples=[], pilot_per_stratum=1)
    with pytest.raises(ValueError, match="unique"):
        QualityProtocol.from_examples(protocol_id="bad", benchmark_path=benchmark, examples=examples + [examples[0]], pilot_per_stratum=1)
    with pytest.raises(ValueError, match="fewer"):
        QualityProtocol.from_examples(protocol_id="bad", benchmark_path=benchmark, examples=examples, pilot_per_stratum=3)
    with pytest.raises(ValueError, match="confirmatory"):
        QualityProtocol.from_examples(protocol_id="bad", benchmark_path=benchmark, examples=examples, pilot_per_stratum=2)

    with pytest.raises(ValueError, match="benchmark_provenance must be a mapping"):
        replace(protocol, benchmark_provenance=[])
    with pytest.raises(ValueError, match="pilot_ids"):
        replace(protocol, pilot_ids=())
    with pytest.raises(ValueError, match="confirmatory_ids"):
        replace(protocol, confirmatory_ids=())
    with pytest.raises(ValueError, match="disjoint"):
        replace(protocol, confirmatory_ids=(protocol.pilot_ids[0], "new"))
    with pytest.raises(ValueError, match="conditions must be non-empty"):
        replace(protocol, conditions=())
    with pytest.raises(ValueError, match="generation_options"):
        replace(protocol, generation_options={})
    with pytest.raises(ValueError, match="rubric_version"):
        replace(protocol, rubric_version="")
    with pytest.raises(ValueError, match="primary_metric"):
        replace(protocol, primary_metric="accuracy")
    with pytest.raises(ValueError, match="confidence"):
        replace(protocol, confidence=1.0)
    with pytest.raises(ValueError, match="pilot_review_provenance"):
        replace(protocol, pilot_review_provenance=[])
    with pytest.raises(ValueError, match="matrix_policy"):
        replace(protocol, matrix_policy="other")
    with pytest.raises(ValueError, match="atomic_claims_required"):
        replace(protocol, atomic_claims_required=1)
    with pytest.raises(ValueError, match="judge_ids"):
        replace(protocol, judge_ids=("judge-a",))
    with pytest.raises(ValueError, match="adjudicator_id"):
        replace(protocol, adjudicator_id="judge-a")
    with pytest.raises(ValueError, match="blind_packet_version"):
        replace(protocol, blind_packet_version="")
    with pytest.raises(ValueError, match="standard-six"):
        replace(protocol, matrix_policy="standard-six")
    with pytest.raises(ValueError, match="thresholds"):
        replace(protocol, thresholds={"bad": 2.0})

    payload = protocol.to_dict()
    with pytest.raises(ValueError, match="schema"):
        QualityProtocol.from_dict({**payload, "schema_version": 999})
    with pytest.raises(ValueError, match="digest"):
        QualityProtocol.from_dict({**payload, "protocol_sha256": "0" * 64})
    with pytest.raises(ValueError, match="conditions must be a list"):
        QualityProtocol.from_dict({**payload, "conditions": None})

    assert parse_confidence_response("```json\n{\"confidence\": 0.5}\n```") == pytest.approx(0.5)
    assert parse_confidence_response("confidence=1.0") == pytest.approx(1.0)
    assert parse_confidence_response("") is None
    assert parse_confidence_response("{\"confidence\": true}") is None
    assert parse_confidence_response("{\"confidence\": 2}") is None


def test_quality_validation_and_calibration_fail_closed(tmp_path):
    """Exercise malformed typed payloads and the full calibration contract."""
    protocol = _protocol(tmp_path)
    with pytest.raises(ValueError, match="boolean"):
        _bool("yes", "flag")
    with pytest.raises(ValueError, match="integer"):
        _integer(True, "count")
    with pytest.raises(ValueError, match="size_bytes"):
        replace(protocol, benchmark_provenance={**protocol.benchmark_provenance, "size_bytes": -1})
    with pytest.raises(ValueError, match="question IDs"):
        replace(protocol, pilot_ids=("",))
    with pytest.raises(ValueError, match="evaluation_mode"):
        replace(protocol, evaluation_mode="human")
    with pytest.raises(ValueError, match="judge_models entries"):
        replace(protocol, judge_models=cast(Any, (("judge-a", "judge", "a" * 64, "extra"),)))
    with pytest.raises(ValueError, match="unique judge IDs"):
        replace(protocol, judge_models=cast(Any, (("judge-a", "judge", "a" * 64), ("judge-a", "judge2", "b" * 64))))
    with pytest.raises(ValueError, match="exactly the two"):
        replace(protocol, judge_models=(("other", "judge", "a" * 64),))
    with pytest.raises(ValueError, match="adjudicator_model"):
        replace(protocol, adjudicator_model=cast(Any, ("only-model",)))

    with pytest.raises(ValueError, match="non-empty"):
        weighted_cohen_kappa([], [])
    with pytest.raises(ValueError, match="maximum"):
        weighted_cohen_kappa([0], [0], maximum=0)
    with pytest.raises(ValueError, match="labels"):
        weighted_cohen_kappa([0], [3])
    with pytest.raises(ValueError, match="non-empty"):
        brier_score([], [])
    with pytest.raises(ValueError, match="outcomes"):
        brier_score([0.5], [2])
    with pytest.raises(ValueError, match="non-empty"):
        expected_calibration_error([], [])
    with pytest.raises(ValueError, match="bins"):
        expected_calibration_error([0.5], [1], bins=0)
    with pytest.raises(ValueError, match="outcomes"):
        expected_calibration_error([0.5], [2])
    with pytest.raises(ValueError, match="non-empty"):
        reliability_curve([], [])
    with pytest.raises(ValueError, match="bins"):
        reliability_curve([0.5], [1], bins=0)
    with pytest.raises(ValueError, match="outcomes"):
        reliability_curve([0.5], [2])
    with pytest.raises(ValueError, match="non-empty"):
        selective_accuracy([], [])
    with pytest.raises(ValueError, match="outcomes"):
        selective_accuracy([0.5], [2])
    with pytest.raises(ValueError, match="coverage_levels"):
        selective_accuracy([0.5], [1], coverage_levels=(0.0,))
    with pytest.raises(ValueError, match="unique"):
        selective_accuracy([0.5], [1], coverage_levels=(1.0, 1.0))


def test_quality_evidence_helpers_resolve_relative_inputs_fail_closed(tmp_path, monkeypatch):
    protocol = _protocol(tmp_path)
    monkeypatch.chdir(tmp_path)
    from src.evaluation.accounting import file_provenance

    benchmark = tmp_path / "benchmark.json"
    benchmark_provenance = file_provenance(benchmark)
    relative_path = relpath(benchmark, Path(__file__).resolve().parents[1])
    assert _validate_benchmark_file({**benchmark_provenance, "path": relative_path}) is None
    assert _validate_pilot_review_binding(replace(protocol, pilot_review_provenance={})) == "pilot review provenance is missing"

    observation = _observation(protocol, "pilot", "model-harness", protocol.pilot_ids[0], 0)
    issues: list[str] = []
    assert _raw_evidence_manifest([observation], evidence_root=None, issues=issues) == ()
    assert "raw_evidence_root_missing" in issues
    missing_root = tmp_path / "missing-evidence"
    missing_root.mkdir()
    missing_issues: list[str] = []
    assert _raw_evidence_manifest([observation], evidence_root=missing_root, issues=missing_issues) == ()
    assert any(issue.startswith("raw_evidence_missing:") for issue in missing_issues)
    target = missing_root / observation.raw_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}\n", encoding="utf-8")
    invalid_issues: list[str] = []
    entries = _raw_evidence_manifest([observation], evidence_root=missing_root, issues=invalid_issues)
    assert len(entries) == 1
    assert any(issue.startswith("raw_observation_missing:") for issue in invalid_issues)


def test_quality_record_types_reject_tampering_and_roundtrip_shapes(tmp_path):
    protocol = _protocol(tmp_path)
    observation = _observation(protocol, "pilot", "model-harness", protocol.pilot_ids[0], 0)
    with pytest.raises(ValueError, match="evidence_indices"):
        QualityClaim("claim", "text", (True,))
    claim = QualityClaim.from_dict(QualityClaim("claim", "text", (0,)).to_dict())
    assert claim.claim_text == "text"
    with pytest.raises(ValueError, match="claim label"):
        QualityClaimAnnotation(observation.presentation_id, "judge", "claim", "bad")
    claim_annotation = QualityClaimAnnotation.from_dict(
        QualityClaimAnnotation(observation.presentation_id, "judge", "claim", "supported").to_dict()
    )
    assert claim_annotation.label == "supported"
    with pytest.raises(ValueError, match="claim label"):
        QualityClaimAdjudication(observation.presentation_id, "claim", "adjudicator", "bad")
    claim_adjudication = QualityClaimAdjudication.from_dict(
        QualityClaimAdjudication(observation.presentation_id, "claim", "adjudicator", "uncertain").to_dict()
    )
    assert claim_adjudication.label == "uncertain"

    annotation = QualityAnnotation(
        presentation_id=observation.presentation_id,
        judge_id="judge",
        rubric_version="draft-v1",
        correctness=2,
        completeness=2,
        faithfulness=2,
        usefulness=2,
        abstention_appropriate=True,
        critical_safety_failure=False,
        claim_labels=(claim_annotation,),
    )
    assert QualityAnnotation.from_dict(annotation.to_dict()) == annotation
    with pytest.raises(ValueError, match="identity"):
        replace(annotation, claim_labels=(replace(claim_annotation, judge_id="other"),))
    with pytest.raises(ValueError, match="mappings"):
        QualityAnnotation.from_dict({**annotation.to_dict(), "claim_labels": [None]})

    adjudication = QualityAdjudication(
        presentation_id=observation.presentation_id,
        rubric_version="draft-v1",
        resolved_by="adjudicator",
        correctness=2,
        completeness=2,
        faithfulness=2,
        usefulness=2,
        abstention_appropriate=True,
        critical_safety_failure=False,
        claim_adjudications=(claim_adjudication,),
    )
    assert QualityAdjudication.from_dict(adjudication.to_dict()) == adjudication
    with pytest.raises(ValueError, match="identity"):
        replace(adjudication, claim_adjudications=(replace(claim_adjudication, resolved_by="other"),))
    with pytest.raises(ValueError, match="mappings"):
        QualityAdjudication.from_dict({**adjudication.to_dict(), "claim_adjudications": [None]})

    with pytest.raises(ValueError, match="phase"):
        replace(observation, phase="bad")
    with pytest.raises(ValueError, match="mode"):
        replace(observation, mode="bad")
    with pytest.raises(ValueError, match="status"):
        replace(observation, status="pending")
    with pytest.raises(ValueError, match="citation_indices"):
        replace(observation, citation_indices=(True,))
    with pytest.raises(ValueError, match="evidence_indices"):
        replace(observation, evidence_indices=(True,))
    with pytest.raises(ValueError, match="citations"):
        replace(observation, citations=((True, "text"),))
    with pytest.raises(ValueError, match="finite"):
        replace(observation, confidence=math.nan)
    with pytest.raises(ValueError, match="latency_seconds"):
        replace(observation, latency_seconds=-1.0)
    with pytest.raises(ValueError, match="answer_sha256"):
        replace(observation, answer_sha256="0")
    with pytest.raises(ValueError, match="generation_options"):
        replace(observation, generation_options=())
    with pytest.raises(ValueError, match="citation_indices"):
        replace(observation, citation_indices=(0,), citations=())
    with pytest.raises(ValueError, match="confidence_response"):
        replace(observation, confidence_response="")
    with pytest.raises(ValueError, match="confidence"):
        replace(observation, confidence=None, confidence_response='{"confidence": 0.9}')
    with pytest.raises(ValueError, match="latency_seconds"):
        replace(observation, latency_seconds=None)
    with pytest.raises(ValueError, match="answer_sha256"):
        replace(observation, answer_sha256="0" * 64)
    with pytest.raises(ValueError, match="cannot carry errors"):
        replace(observation, error_class="stale")
    with pytest.raises(ValueError, match="failed observations"):
        replace(observation, status="failed", error_class=None)

    observation_payload = observation.to_dict()
    blinded_payload = observation.to_dict(include_answer=False, include_raw_digest=False)
    assert "answer" not in blinded_payload
    assert "raw_sha256" not in blinded_payload
    with pytest.raises(ValueError, match="answer must be text"):
        QualityObservation.from_dict({**observation_payload, "answer": 1})
    with pytest.raises(ValueError, match="confidence_response must be text"):
        QualityObservation.from_dict({**observation_payload, "confidence_response": 1})
    with pytest.raises(ValueError, match="citations must contain mappings"):
        QualityObservation.from_dict({**observation_payload, "citations": [None]})
    with pytest.raises(ValueError, match="claims must contain mappings"):
        QualityObservation.from_dict({**observation_payload, "claims": [None]})
    with pytest.raises(ValueError, match="each claim at most once"):
        replace(annotation, claim_labels=(claim_annotation, claim_annotation))
    with pytest.raises(ValueError, match="cannot traverse"):
        replace(annotation, raw_path="../annotation.json")
    with pytest.raises(ValueError, match="each claim at most once"):
        replace(adjudication, claim_adjudications=(claim_adjudication, claim_adjudication))
    with pytest.raises(ValueError, match="cannot traverse"):
        replace(adjudication, raw_path="../adjudication.json")
    with pytest.raises(ValueError, match="non-empty"):
        _metric_mean([])
    with pytest.raises(ValueError, match="non-empty"):
        _percentile([], 0.95)
    assert _percentile([0.1], 0.95) == pytest.approx(0.1)


def test_quality_report_contract_and_threshold_family_fail_closed(tmp_path):
    protocol = _protocol(tmp_path)
    benchmark = dict(protocol.benchmark_provenance)
    base = {
        "protocol_id": protocol.protocol_id,
        "phase": "confirmatory",
        "status": "pending_annotation",
        "benchmark_provenance": benchmark,
        "n_observations": 0,
        "n_annotations": 0,
        "n_adjudications": 0,
        "metrics": {},
        "agreement": {},
        "comparisons": {},
        "threshold_results": {},
    }
    with pytest.raises(ValueError, match="phase"):
        QualityReport(**{**base, "phase": "bad"})
    with pytest.raises(ValueError, match="status"):
        QualityReport(**{**base, "status": "bad"})
    with pytest.raises(ValueError, match="certificate_sha256"):
        QualityReport(**{**base, "certificate_sha256": "0" * 63})
    with pytest.raises(ValueError, match="benchmark_provenance"):
        QualityReport(**{**base, "benchmark_provenance": []})
    with pytest.raises(ValueError, match="benchmark_provenance.sha256"):
        QualityReport(**{**base, "benchmark_provenance": {"sha256": "bad"}})
    with pytest.raises(ValueError, match="evidence_manifest"):
        QualityReport(**{**base, "evidence_manifest": []})
    with pytest.raises(ValueError, match="n_observations"):
        QualityReport(**{**base, "n_observations": True})
    with pytest.raises(ValueError, match="passed quality"):
        QualityReport(**{**base, "status": "passed", "threshold_results": {"x": False}, "evidence_manifest": {"x": 1}})
    with pytest.raises(ValueError, match="only confirmatory"):
        QualityReport(**{**base, "phase": "pilot", "status": "passed", "threshold_results": {"x": True}, "evidence_manifest": {"x": 1}})
    with pytest.raises(ValueError, match="failed quality"):
        QualityReport(**{**base, "status": "failed"})
    with pytest.raises(ValueError, match="complete_not_promoted"):
        QualityReport(**{**base, "status": "complete_not_promoted", "issues": ("unresolved",)})

    valid = QualityReport(**{
        **base,
        "status": "passed",
        "threshold_results": {"x": True},
        "evidence_manifest": {"x": 1},
    })
    payload = valid.to_dict()
    assert QualityReport.from_dict(payload).to_dict() == payload
    with pytest.raises(ValueError, match="schema"):
        QualityReport.from_dict({**payload, "schema_version": 999})
    with pytest.raises(ValueError, match="certificate digest"):
        QualityReport.from_dict({**payload, "certificate_sha256": "0" * 64})

    metrics = {
        "correctness_full_rate": {"low": 0.8},
        "faithfulness_mean": 0.9,
        "critical_safety_failure_rate": 0.0,
        "brier_score": 0.1,
        "expected_calibration_error": 0.05,
        "confidence_coverage": 1.0,
        "atomic_claim_support_rate": 0.95,
    }
    agreement = {field: 0.9 for field in ("correctness", "completeness", "faithfulness", "usefulness")}
    thresholds = {
        "correctness_lower_bound": 0.8,
        "faithfulness_mean": 0.9,
        "critical_safety_failure_rate_upper_bound": 0.0,
        "brier_score_upper_bound": 0.1,
        "expected_calibration_error_upper_bound": 0.05,
        "confidence_coverage_lower_bound": 1.0,
        "atomic_claim_support_lower_bound": 0.95,
        "inter_judge_kappa_lower_bound": 0.9,
        "unknown_threshold": 0.0,
    }
    evaluated = _evaluate_thresholds(thresholds, metrics, agreement)
    assert all(evaluated[name] for name in thresholds if name != "unknown_threshold")
    assert evaluated["unknown_threshold"] is False
    assert _evaluate_thresholds(
        {"brier_score_upper_bound": 0.1, "atomic_claim_support_lower_bound": 0.9},
        {"brier_score": None, "atomic_claim_support_rate": None},
        agreement,
    ) == {"brier_score_upper_bound": False, "atomic_claim_support_lower_bound": False}


def test_external_runner_executes_all_standard_matrix_modes(tmp_path):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text("[]\n", encoding="utf-8")
    protocol = QualityProtocol.from_examples(
        protocol_id="standard-matrix",
        benchmark_path=benchmark,
        examples=_examples(),
        conditions=default_quality_conditions(),
        pilot_per_stratum=1,
    )
    extractive = ExtractiveLM()

    def complete(prompt: str) -> str:
        if "numeric field named confidence" in prompt:
            return '{"confidence": 0.75}'
        return extractive.complete(prompt)

    summary = run_quality_campaign(
        protocol,
        _examples(),
        phase="pilot",
        output_root=tmp_path / "standard-matrix-run",
        model_metadata={
            "gemma3:4b": {"digest": "sha256:gemma"},
            "hermes3:latest": {"digest": "sha256:hermes"},
        },
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    assert summary.n_requested == 18
    assert summary.n_evaluated == 18
    observations = load_jsonl(summary.observations_path, QualityObservation.from_dict)
    assert {row.mode for row in observations} == {"harness", "no_harness", "oracle_evidence"}
    assert all(row.confidence == pytest.approx(0.75) for row in observations)


def test_quality_provenance_helpers_fail_closed(tmp_path):
    assert _pilot_review_structural_issue({}) == "pilot review provenance is missing"
    assert _pilot_review_structural_issue({"report": {}}) == "pilot review provenance requires report.path"
    assert _pilot_review_structural_issue({"report": []}) == "pilot review provenance requires report metadata"
    assert _pilot_review_structural_issue({"report": {"path": "x"}}) == "pilot review provenance requires a non-negative report.size_bytes"
    assert _pilot_review_structural_issue({"report": {"path": "x", "size_bytes": 0}}).endswith("SHA-256 hex digest")
    valid_shape = {
        "report": {"path": "x", "size_bytes": 0, "sha256": "0" * 64, "certificate_sha256": "1" * 64},
        "protocol_sha256": "2" * 64,
        "status": "invalid",
    }
    assert "status" in (_pilot_review_structural_issue(valid_shape) or "")

    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text("[]\n", encoding="utf-8")
    from src.evaluation.accounting import file_provenance

    provenance = file_provenance(benchmark)
    assert _validate_benchmark_file({}) == "benchmark_path_missing"
    assert _validate_benchmark_file({"path": str(tmp_path / "missing.json")}) == "benchmark_file_missing"
    assert _validate_benchmark_file({"path": str(benchmark), "sha256": "0" * 64, "size_bytes": provenance["size_bytes"]}) == "benchmark_provenance_mismatch"
    assert _validate_benchmark_file(provenance) is None
    assert _validate_benchmark_file({
        **provenance,
        "path": relpath(benchmark, Path(__file__).resolve().parents[1]),
    }) is None

    assert _validate_external_provenance_paths({"protocol_path": str(tmp_path / "no-protocol")}) == ["protocol_path_missing"]
    assert _validate_external_provenance_paths({"protocol_path": None, "observations_path": "", "annotations_path": 1}) == ["observations_path_missing", "annotations_path_missing"]


def test_quality_promotion_rejects_each_provenance_break(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    protocol_path = tmp_path / "protocol.json"
    observations_path = tmp_path / "observations.jsonl"
    annotations_path = tmp_path / "annotations.jsonl"
    adjudications_path = tmp_path / "adjudications.jsonl"
    protocol.write(protocol_path)
    write_jsonl(observations_path, (row.to_dict() for row in observations))
    write_jsonl(annotations_path, (row.to_dict() for row in annotations))
    write_jsonl(adjudications_path, (row.to_dict() for row in adjudications))
    report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        provenance={
            "protocol_path": str(protocol_path),
            "observations_path": str(observations_path),
            "annotations_path": str(annotations_path),
            "adjudications_path": str(adjudications_path),
        },
        evidence_root=evidence_root,
    )
    source = tmp_path / "source.json"
    report.write(source)
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text(
        json.dumps({"accepted": True, "accepted_by": "reviewer", "report_certificate_sha256": report.to_dict()["certificate_sha256"]}),
        encoding="utf-8",
    )

    def attempt(name: str, variant: QualityReport, match: str) -> None:
        path = tmp_path / f"{name}.json"
        variant.write(path)
        with pytest.raises(ValueError, match=match):
            promote_quality_report(path, tmp_path / f"{name}-target.json", acceptance_path=acceptance)

    attempt("no-provenance", replace(report, provenance={}), "protocol and evidence provenance")
    missing_key = dict(report.evidence_manifest)
    missing_key.pop("condition_ids")
    attempt("missing-key", replace(report, evidence_manifest=missing_key), "complete evidence manifest")
    attempt("bad-benchmark", replace(report, benchmark_provenance={"path": str(tmp_path / "none"), "sha256": "0" * 64, "size_bytes": 0}), "benchmark provenance")
    attempt("missing-root", replace(report, provenance={**report.provenance, "evidence_root": str(tmp_path / "missing-root")}), "raw evidence root")
    attempt("no-raw", replace(report, evidence_manifest={**report.evidence_manifest, "raw_files": []}), "raw evidence entries")
    attempt("unsafe-raw", replace(report, evidence_manifest={**report.evidence_manifest, "raw_files": [{"raw_path": "../unsafe", "sha256": "0" * 64, "size_bytes": 0}]}), "raw evidence path")
    attempt("missing-raw", replace(report, evidence_manifest={**report.evidence_manifest, "raw_files": [{"raw_path": "missing.json", "sha256": "0" * 64, "size_bytes": 0}]}), "raw evidence is missing")
    attempt("no-sources", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": {}}), "source-file manifest")
    incomplete_sources = dict(report.evidence_manifest["source_files"])
    incomplete_sources.pop("annotations")
    attempt("missing-source-name", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": incomplete_sources}), "ledger source files")
    invalid_protocol_source = dict(report.evidence_manifest["source_files"])
    invalid_protocol_source["protocol"] = "not-a-mapping"
    attempt("bad-protocol-source", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": invalid_protocol_source}), "bound protocol source")
    missing_protocol_source = dict(report.evidence_manifest["source_files"])
    missing_protocol_source["protocol"] = {"path": str(tmp_path / "missing-protocol")}
    attempt("missing-protocol-source", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": missing_protocol_source}), "protocol source file is missing")
    unreadable = tmp_path / "unreadable-protocol"
    unreadable.write_text("not json\n", encoding="utf-8")
    unreadable_sources = dict(report.evidence_manifest["source_files"])
    unreadable_sources["protocol"] = {"path": str(unreadable)}
    attempt("unreadable-protocol-source", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": unreadable_sources}), "protocol source file is unreadable")
    other_protocol = tmp_path / "other-protocol.json"
    replace(protocol, protocol_id="other").write(other_protocol)
    other_sources = dict(report.evidence_manifest["source_files"])
    other_sources["protocol"] = {"path": str(other_protocol)}
    attempt("other-protocol-source", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": other_sources}), "protocol source digest mismatch")
    invalid_source_value = dict(report.evidence_manifest["source_files"])
    invalid_source_value["annotations"] = "not-a-mapping"
    attempt("bad-source-value", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": invalid_source_value}), "source-file manifest")
    missing_source_path = dict(report.evidence_manifest["source_files"])
    missing_source_path["annotations"] = {"path": str(tmp_path / "missing-annotations"), "sha256": "0" * 64, "size_bytes": 0}
    attempt("missing-source-path", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": missing_source_path}), "source file is missing")
    bad_source_digest = dict(report.evidence_manifest["source_files"])
    bad_source_digest["annotations"] = {**bad_source_digest["annotations"], "sha256": "0" * 64}
    attempt("bad-source-digest", replace(report, evidence_manifest={**report.evidence_manifest, "source_files": bad_source_digest}), "source-file digest mismatch")
    attempt("bad-protocol-provenance", replace(report, provenance={**report.provenance, "protocol_sha256": "0" * 64}), "protocol digest mismatch")
    with pytest.raises(ValueError, match="explicit acceptance"):
        promote_quality_report(source, tmp_path / "no-acceptance-target.json")
    with pytest.raises(ValueError, match="acceptance record is missing"):
        promote_quality_report(source, tmp_path / "missing-acceptance-target.json", acceptance_path=tmp_path / "missing-acceptance.json")
    invalid_acceptance = tmp_path / "invalid-acceptance.json"
    invalid_acceptance.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="acceptance record is unreadable"):
        promote_quality_report(source, tmp_path / "invalid-acceptance-target.json", acceptance_path=invalid_acceptance)
    false_acceptance = tmp_path / "false-acceptance.json"
    false_acceptance.write_text(json.dumps({"accepted": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="accepted=true"):
        promote_quality_report(source, tmp_path / "false-acceptance-target.json", acceptance_path=false_acceptance)
    wrong_acceptance = tmp_path / "wrong-acceptance.json"
    wrong_acceptance.write_text(json.dumps({"accepted": True, "accepted_by": "reviewer", "report_certificate_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not bind"):
        promote_quality_report(source, tmp_path / "wrong-acceptance-target.json", acceptance_path=wrong_acceptance)
    blank_reviewer = tmp_path / "blank-reviewer.json"
    blank_reviewer.write_text(json.dumps({"accepted": True, "accepted_by": " ", "report_certificate_sha256": report.to_dict()["certificate_sha256"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="accepted_by"):
        promote_quality_report(source, tmp_path / "blank-reviewer-target.json", acceptance_path=blank_reviewer)


def _load_script(stem: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"_thalia_quality_script_{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rebuild_and_promote_reject_forged_metrics_missing_raw_and_symlinks(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.25, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    protocol_path = tmp_path / "protocol.json"
    observations_path = tmp_path / "observations.jsonl"
    annotations_path = tmp_path / "annotations.jsonl"
    adjudications_path = tmp_path / "adjudications.jsonl"
    protocol.write(protocol_path)
    write_jsonl(observations_path, (row.to_dict() for row in observations))
    write_jsonl(annotations_path, (row.to_dict() for row in annotations))
    write_jsonl(adjudications_path, (row.to_dict() for row in adjudications))
    provenance = {
        "protocol_path": str(protocol_path),
        "observations_path": str(observations_path),
        "annotations_path": str(annotations_path),
        "adjudications_path": str(adjudications_path),
        "custom_tag": "preserve-me",
    }
    report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        provenance=provenance,
        evidence_root=evidence_root,
    )
    assert report.status == "passed"
    source = tmp_path / "quality_report.json"
    report.write(source)
    loaded = load_quality_report(source)
    rebuilt = rebuild_quality_report_from_evidence(source)
    assert rebuilt.to_dict() == loaded.to_dict()

    def _acceptance(report_path: Path, name: str) -> Path:
        acc = tmp_path / f"{name}-acceptance.json"
        acc.write_text(
            json.dumps(
                {
                    "accepted": True,
                    "accepted_by": "reviewer",
                    "report_certificate_sha256": json.loads(report_path.read_text(encoding="utf-8"))["certificate_sha256"],
                }
            ),
            encoding="utf-8",
        )
        return acc

    # Forged status="passed" over real ledgers that fail the frozen threshold.
    failing_adjudications = [replace(row, correctness=0) for row in adjudications]
    failing_adjudications_path = tmp_path / "failing-adjudications.jsonl"
    write_jsonl(failing_adjudications_path, (row.to_dict() for row in failing_adjudications))
    failing_report = build_quality_report(
        protocol,
        observations,
        annotations,
        failing_adjudications,
        phase="confirmatory",
        provenance={**provenance, "adjudications_path": str(failing_adjudications_path)},
        evidence_root=evidence_root,
    )
    assert failing_report.status == "complete_not_promoted"
    forged_passed = replace(
        failing_report,
        status="passed",
        threshold_results={
            "correctness_lower_bound": True,
            "critical_safety_failure_rate_upper_bound": True,
        },
    )
    forged_path = tmp_path / "forged-passed.json"
    forged_passed.write(forged_path)
    with pytest.raises(ValueError, match="rebuilt report did not pass"):
        promote_quality_report(forged_path, tmp_path / "forged-out.json", acceptance_path=_acceptance(forged_path, "forged"))

    # Divergent metrics with freshly re-signed certificate and valid acceptance.
    divergent = replace(report, metrics={**report.metrics, "n_primary_questions": 999})
    divergent_path = tmp_path / "divergent.json"
    divergent.write(divergent_path)
    with pytest.raises(ValueError, match="diverges from rebuilt retained ledgers"):
        promote_quality_report(divergent_path, tmp_path / "divergent-out.json", acceptance_path=_acceptance(divergent_path, "divergent"))

    # Missing raw_files entries (strict subset of observations).
    subset_raw = replace(
        report,
        evidence_manifest={**report.evidence_manifest, "raw_files": list(report.evidence_manifest["raw_files"])[:1]},
    )
    subset_path = tmp_path / "subset-raw.json"
    subset_raw.write(subset_path)
    with pytest.raises(ValueError, match="raw evidence count mismatch"):
        promote_quality_report(subset_path, tmp_path / "subset-out.json", acceptance_path=_acceptance(subset_path, "subset"))

    # Symlink escape on a raw file with identical bytes (digest matches, containment must fail).
    raw_file = evidence_root / observations[0].raw_path
    raw_bytes = raw_file.read_bytes()
    outside_raw = tmp_path / "outside-raw.json"
    outside_raw.write_bytes(raw_bytes)
    raw_file.unlink()
    raw_file.symlink_to(outside_raw)
    try:
        sym_build = build_quality_report(
            protocol,
            observations,
            annotations,
            adjudications,
            phase="confirmatory",
            provenance=provenance,
            evidence_root=evidence_root,
        )
        assert sym_build.status == "failed"
        assert any(issue.startswith("raw_path_outside_root:") for issue in sym_build.issues)
        with pytest.raises(ValueError, match="raw evidence path is unsafe"):
            promote_quality_report(source, tmp_path / "sym-raw-out.json", acceptance_path=_acceptance(source, "sym-raw"))
    finally:
        raw_file.unlink()
        raw_file.write_bytes(raw_bytes)

    # Symlink swap on a source ledger file with identical bytes.
    ann_bytes = annotations_path.read_bytes()
    outside_ann = tmp_path / "outside-annotations.jsonl"
    outside_ann.write_bytes(ann_bytes)
    annotations_path.unlink()
    annotations_path.symlink_to(outside_ann)
    try:
        with pytest.raises(ValueError, match="source file path is unsafe"):
            promote_quality_report(source, tmp_path / "sym-src-out.json", acceptance_path=_acceptance(source, "sym-src"))
    finally:
        annotations_path.unlink()
        annotations_path.write_bytes(ann_bytes)


def test_frozen_thresholds_gate_all_harness_conditions(tmp_path):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text("[]\n", encoding="utf-8")
    examples = _examples()
    draft = QualityProtocol.from_examples(
        protocol_id="multi-harness-quality",
        benchmark_path=benchmark,
        examples=examples,
        conditions=default_quality_conditions(),
        pilot_per_stratum=1,
    )

    def _make_obs(proto: QualityProtocol, phase: str, qids: tuple[str, ...]) -> list[QualityObservation]:
        rows: list[QualityObservation] = []
        for index, question_id in enumerate(qids):
            for condition in proto.conditions:
                answer = f"answer {condition.condition_id} {question_id}"
                confidence = 0.9 if index % 2 == 0 else 0.7
                rows.append(
                    QualityObservation(
                        observation_id=f"{phase}:{condition.condition_id}:{question_id}",
                        protocol_id=proto.protocol_id,
                        phase=phase,
                        condition_id=condition.condition_id,
                        question_id=question_id,
                        model=condition.model,
                        mode=condition.mode,
                        status="complete",
                        answer=answer,
                        citation_indices=(0,),
                        citations=((0, answer),),
                        evidence_indices=(0,),
                        claims=(QualityClaim("claim-0000", answer, (0,)),),
                        confidence=confidence,
                        confidence_response=json.dumps({"confidence": confidence}),
                        latency_seconds=0.1,
                        answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                        model_digest=f"digest-{condition.model}",
                        config_fingerprint=f"cfg-{condition.condition_id}",
                        code_fingerprint="code-digest",
                        generation_options=(("num_predict", 512), ("temperature", 0.0)),
                        raw_path=f"raw/{phase}/{condition.condition_id}/{question_id}.json",
                    )
                )
        return rows

    pilot_root = tmp_path / "pilot-evidence"
    pilot_obs = _materialize_raw(_make_obs(draft, "pilot", draft.pilot_ids), pilot_root)
    pilot_ann, pilot_adj = _labels(pilot_obs, rubric="draft-v1")
    pilot_report = build_quality_report(draft, pilot_obs, pilot_ann, pilot_adj, phase="pilot", evidence_root=pilot_root)
    pilot_path = tmp_path / "pilot-report.json"
    pilot_report.write(pilot_path)
    pilot_raw = pilot_path.read_bytes()
    pilot_payload = pilot_report.to_dict()
    pilot_review = {
        "report": {
            "path": str(pilot_path),
            "sha256": hashlib.sha256(pilot_raw).hexdigest(),
            "size_bytes": len(pilot_raw),
            "certificate_sha256": pilot_payload["certificate_sha256"],
        },
        "protocol_sha256": pilot_payload["evidence_manifest"]["protocol_sha256"],
        "status": pilot_report.status,
        "n_observations": pilot_report.n_observations,
        "n_annotations": pilot_report.n_annotations,
        "n_adjudications": pilot_report.n_adjudications,
    }
    frozen = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.25, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=pilot_review,
    )
    conf_root = tmp_path / "conf-evidence"
    conf_obs = _materialize_raw(_make_obs(frozen, "confirmatory", frozen.confirmatory_ids), conf_root)
    conf_ann, conf_adj = _labels(conf_obs, rubric="frozen-v1")

    all_pass = build_quality_report(frozen, conf_obs, conf_ann, conf_adj, phase="confirmatory", evidence_root=conf_root)
    assert all_pass.status == "passed"
    assert all_pass.metrics["primary_condition_ids"] == ["gemma3-4b-harness-default", "hermes3-latest-harness-default"]
    assert all_pass.threshold_results["correctness_lower_bound"] is True
    assert all_pass.threshold_results["gemma3-4b-harness-default:correctness_lower_bound"] is True
    assert all_pass.threshold_results["hermes3-latest-harness-default:correctness_lower_bound"] is True

    hermes_presentations = {
        row.presentation_id for row in conf_obs if row.condition_id == "hermes3-latest-harness-default"
    }
    second_model_fails = [
        replace(adj, correctness=0, critical_safety_failure=True)
        if adj.presentation_id in hermes_presentations
        else adj
        for adj in conf_adj
    ]
    gated_report = build_quality_report(
        frozen,
        conf_obs,
        conf_ann,
        second_model_fails,
        phase="confirmatory",
        evidence_root=conf_root,
    )
    assert gated_report.status == "complete_not_promoted"
    assert gated_report.threshold_results["correctness_lower_bound"] is False
    assert gated_report.threshold_results["critical_safety_failure_rate_upper_bound"] is False
    assert gated_report.threshold_results["gemma3-4b-harness-default:correctness_lower_bound"] is True
    assert gated_report.threshold_results["hermes3-latest-harness-default:correctness_lower_bound"] is False
    assert gated_report.threshold_results["hermes3-latest-harness-default:critical_safety_failure_rate_upper_bound"] is False


def test_protocol_frozen_freeze_and_pilot_review_mode_binding(tmp_path):
    draft = _protocol(tmp_path)
    # Missing required frozen thresholds -> .frozen must be False.
    incomplete_thresholds = replace(draft, rubric_version="frozen-v1", thresholds={"faithfulness_mean": 0.5})
    assert incomplete_thresholds.frozen is False

    # freeze() rejects draft-v1 rubric_version so it never returns an unfrozen protocol.
    with pytest.raises(ValueError, match="non-draft rubric_version"):
        draft.freeze(
            rubric_version="draft-v1",
            primary_metric="correctness_full_rate",
            thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
            pilot_review_provenance=draft.pilot_review_provenance,
        )

    # An expert_human confirmatory protocol cannot bind an llm_judge pilot certificate.
    from src.evaluation.llm_judge import JudgeModelSpec, bind_judge_models

    llm_draft = bind_judge_models(
        replace(draft, pilot_review_provenance={}),
        (
            JudgeModelSpec("judge-a", "judge-model-a", "1" * 64),
            JudgeModelSpec("judge-b", "judge-model-b", "2" * 64),
        ),
        JudgeModelSpec("adjudicator", "adj-model", "3" * 64, role="adjudicator"),
    )
    llm_root = tmp_path / "llm-pilot-evidence"
    llm_obs = _materialize_raw(
        [
            _observation(llm_draft, "pilot", condition_id, question_id, index)
            for index, question_id in enumerate(llm_draft.pilot_ids)
            for condition_id in ("model-harness", "model-no-harness")
        ],
        llm_root,
    )
    llm_ann: list[QualityAnnotation] = []
    llm_adj: list[QualityAdjudication] = []
    for obs in llm_obs:
        for judge_id, digest in (("judge-a", "1" * 64), ("judge-b", "2" * 64)):
            j_rel = f"judge_raw/{judge_id}/{obs.presentation_id}.json"
            j_file = llm_root / j_rel
            j_file.parent.mkdir(parents=True, exist_ok=True)
            j_bytes = json.dumps({"judge_id": judge_id}).encode("utf-8")
            j_file.write_bytes(j_bytes)
            llm_ann.append(
                QualityAnnotation(
                    presentation_id=obs.presentation_id,
                    judge_id=judge_id,
                    rubric_version="draft-v1",
                    correctness=2,
                    completeness=2,
                    faithfulness=2,
                    usefulness=2,
                    abstention_appropriate=True,
                    critical_safety_failure=False,
                    claim_labels=(QualityClaimAnnotation(obs.presentation_id, judge_id, "claim-0000", "supported"),),
                    evaluator_model_digest=digest,
                    prompt_sha256="4" * 64,
                    raw_path=j_rel,
                    raw_sha256=hashlib.sha256(j_bytes).hexdigest(),
                )
            )
        a_rel = f"adjudication_raw/{obs.presentation_id}.json"
        a_file = llm_root / a_rel
        a_file.parent.mkdir(parents=True, exist_ok=True)
        a_bytes = json.dumps({"resolved_by": "adjudicator"}).encode("utf-8")
        a_file.write_bytes(a_bytes)
        llm_adj.append(
            QualityAdjudication(
                presentation_id=obs.presentation_id,
                rubric_version="draft-v1",
                resolved_by="adjudicator",
                correctness=2,
                completeness=2,
                faithfulness=2,
                usefulness=2,
                abstention_appropriate=True,
                critical_safety_failure=False,
                claim_adjudications=(QualityClaimAdjudication(obs.presentation_id, "claim-0000", "adjudicator", "supported"),),
                adjudicator_model_digest="3" * 64,
                prompt_sha256="5" * 64,
                raw_path=a_rel,
                raw_sha256=hashlib.sha256(a_bytes).hexdigest(),
            )
        )
    llm_pilot_report = build_quality_report(llm_draft, llm_obs, llm_ann, llm_adj, phase="pilot", evidence_root=llm_root)
    assert llm_pilot_report.status == "complete_not_promoted"
    llm_pilot_path = tmp_path / "llm-pilot-report.json"
    llm_pilot_report.write(llm_pilot_path)
    llm_pilot_bytes = llm_pilot_path.read_bytes()
    llm_pilot_payload = llm_pilot_report.to_dict()
    mismatched_frozen = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance={
            "report": {
                "path": str(llm_pilot_path),
                "sha256": hashlib.sha256(llm_pilot_bytes).hexdigest(),
                "size_bytes": len(llm_pilot_bytes),
                "certificate_sha256": llm_pilot_payload["certificate_sha256"],
            },
            "protocol_sha256": llm_pilot_payload["evidence_manifest"]["protocol_sha256"],
            "status": llm_pilot_report.status,
            "n_observations": llm_pilot_report.n_observations,
            "n_annotations": llm_pilot_report.n_annotations,
            "n_adjudications": llm_pilot_report.n_adjudications,
        },
    )
    assert _validate_pilot_review_binding(mismatched_frozen) == "pilot review evaluation mode mismatch"

    # scripts/freeze_quality_protocol.py must reject a pilot report from a different draft protocol.
    freeze_script = _load_script("freeze_quality_protocol")
    clean_draft = replace(draft, pilot_review_provenance={})
    clean_draft_path = tmp_path / "clean-draft.json"
    clean_draft.write(clean_draft_path)
    clean_pilot_obs = _materialize_raw(
        [
            _observation(clean_draft, "pilot", condition_id, question_id, index)
            for index, question_id in enumerate(clean_draft.pilot_ids)
            for condition_id in ("model-harness", "model-no-harness")
        ],
        tmp_path / "clean-pilot-evidence",
    )
    clean_pilot_ann, clean_pilot_adj = _labels(clean_pilot_obs, rubric="draft-v1")
    clean_pilot_report = build_quality_report(
        clean_draft,
        clean_pilot_obs,
        clean_pilot_ann,
        clean_pilot_adj,
        phase="pilot",
        evidence_root=tmp_path / "clean-pilot-evidence",
    )
    clean_pilot_path = tmp_path / "clean-pilot-report.json"
    clean_pilot_report.write(clean_pilot_path)
    frozen_target = tmp_path / "frozen-from-cli.json"
    assert (
        freeze_script.main(
            [
                str(clean_draft_path),
                str(frozen_target),
                "--pilot-report",
                str(clean_pilot_path),
                "--rubric-version",
                "frozen-v1",
                "--threshold",
                "correctness_lower_bound=0.0",
                "--threshold",
                "critical_safety_failure_rate_upper_bound=0.0",
            ]
        )
        == 0
    )
    loaded_frozen = QualityProtocol.from_dict(json.loads(frozen_target.read_text(encoding="utf-8")))
    assert loaded_frozen.frozen is True

    altered_draft = replace(clean_draft, generation_options={"temperature": 0.2, "num_predict": 512})
    altered_draft_path = tmp_path / "altered-draft.json"
    altered_draft.write(altered_draft_path)
    with pytest.raises(ValueError, match="protocol digest does not match"):
        freeze_script.main(
            [
                str(altered_draft_path),
                str(tmp_path / "rejected-frozen.json"),
                "--pilot-report",
                str(clean_pilot_path),
                "--rubric-version",
                "frozen-v1",
                "--threshold",
                "correctness_lower_bound=0.0",
                "--threshold",
                "critical_safety_failure_rate_upper_bound=0.0",
            ]
        )


def test_atomic_claim_not_applicable_distribution_and_confidence_coverage(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = tmp_path / "na-evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)
    harness_obs = [row for row in observations if row.condition_id == "model-harness"]
    label_by_presentation = {
        harness_obs[0].presentation_id: "supported",
        harness_obs[1].presentation_id: "unsupported",
        harness_obs[2].presentation_id: "not_applicable",
    }
    updated_adjudications = [
        replace(
            adj,
            claim_adjudications=(
                QualityClaimAdjudication(
                    adj.presentation_id,
                    "claim-0000",
                    "adjudicator",
                    label_by_presentation[adj.presentation_id],
                ),
            ),
        )
        if adj.presentation_id in label_by_presentation
        else adj
        for adj in adjudications
    ]
    report = build_quality_report(
        protocol,
        observations,
        annotations,
        updated_adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    harness_metrics = report.metrics["conditions"]["model-harness"]
    assert harness_metrics["atomic_claim_count"] == 2
    assert harness_metrics["atomic_claim_support_rate"] == pytest.approx(0.5)
    assert harness_metrics["atomic_claim_label_distribution"] == {
        "not_applicable": 1,
        "supported": 1,
        "uncertain": 0,
        "unsupported": 1,
    }

    # Verify confidence_coverage measures actual non-null confidence responses, not len(rows)/len(rows).
    failed_without_confidence = replace(
        harness_obs[1],
        status="failed",
        confidence=None,
        confidence_response="",
        error_class="TimeoutError",
        error_message="TimeoutError",
    )
    adj_map = {adj.presentation_id: adj for adj in updated_adjudications}
    partial_metrics = _condition_metrics(
        [harness_obs[0], failed_without_confidence],
        [adj_map[harness_obs[0].presentation_id], adj_map[failed_without_confidence.presentation_id]],
    )
    assert partial_metrics["confidence_coverage"] == pytest.approx(0.5)
    assert partial_metrics["brier_score"] is not None

    zero_conf_metrics = _condition_metrics(
        [failed_without_confidence],
        [adj_map[failed_without_confidence.presentation_id]],
    )
    assert zero_conf_metrics["confidence_coverage"] == pytest.approx(0.0)
    assert zero_conf_metrics["brier_score"] is None


def test_run_quality_campaign_script_supports_expert_human_without_judge_probes(tmp_path):
    benchmark_path = tmp_path / "mini_longmemeval.json"
    benchmark_path.write_text(
        json.dumps(
            [
                {
                    "question_id": f"lme-{idx}",
                    "question_type": "single-session-user",
                    "question_date": "2026/01/01 (Thu) 10:00",
                    "question": f"What is secret {idx}?",
                    "answer": f"value-{idx}",
                    "answer_session_ids": [f"s-{idx}"],
                    "haystack_dates": ["2026/01/01 (Thu) 09:00"],
                    "haystack_session_ids": [f"s-{idx}"],
                    "haystack_sessions": [[{"role": "user", "content": f"Secret {idx} is value-{idx}."}]],
                }
                for idx in range(2)
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    campaign_script = _load_script("run_quality_campaign")
    probed: list[str] = []
    extractive = ExtractiveLM()

    def probe(model: str) -> dict[str, object]:
        probed.append(model)
        return {"available": True, "digest": "a" * 64}

    def complete(prompt: str) -> str:
        if "numeric field named confidence" in prompt:
            return '{"confidence": 0.8}'
        return extractive.complete(prompt)

    out_root = tmp_path / "cli-expert-human"
    rc = campaign_script.main(
        [
            "--phase",
            "pilot",
            "--protocol-id",
            "eh-cli-pilot",
            "--benchmark",
            str(benchmark_path),
            "--output-root",
            str(out_root),
            "--pilot-per-stratum",
            "1",
            "--models",
            "target-a",
            "--evaluation-mode",
            "expert_human",
        ],
        model_metadata_fn=probe,
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    assert rc == 0
    assert probed == ["target-a"]
    phase_root = out_root / "eh-cli-pilot" / "pilot"
    assert (phase_root / "observations.jsonl").is_file()
    assert (phase_root / "annotation_template.jsonl").is_file()
    assert (phase_root / "protocol.json").is_file()
    assert not (phase_root / "judge_annotations.jsonl").exists()

    probed.clear()
    out_from_protocol = tmp_path / "cli-from-protocol"
    rc_protocol = campaign_script.main(
        [
            "--phase",
            "pilot",
            "--protocol",
            str(phase_root / "protocol.json"),
            "--benchmark",
            str(benchmark_path),
            "--output-root",
            str(out_from_protocol),
        ],
        model_metadata_fn=probe,
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    assert rc_protocol == 0
    assert probed == ["target-a"]
    assert not (out_from_protocol / "eh-cli-pilot" / "pilot" / "judge_annotations.jsonl").exists()

    with pytest.raises(ValueError, match="does not match protocol evaluation_mode"):
        campaign_script.main(
            [
                "--phase",
                "pilot",
                "--protocol",
                str(phase_root / "protocol.json"),
                "--benchmark",
                str(benchmark_path),
                "--output-root",
                str(tmp_path / "cli-conflict"),
                "--evaluation-mode",
                "llm_judge",
            ],
            model_metadata_fn=probe,
            lm_factory=lambda _model, _options: CallableLM(complete),
        )


def test_runner_empty_exception_resume_validation_and_protocol_isolation(tmp_path):
    draft = _protocol(tmp_path)
    extractive = ExtractiveLM()

    def raising_complete(_prompt: str) -> str:
        raise TimeoutError()

    failed_summary = run_quality_campaign(
        draft,
        _examples(),
        phase="pilot",
        output_root=tmp_path / "timeout-run",
        model_metadata={"model": {"digest": "sha256:model", "available": True}},
        lm_factory=lambda _model, _options: CallableLM(raising_complete),
    )
    assert failed_summary.n_failed == 6
    failed_rows = load_jsonl(failed_summary.observations_path, QualityObservation.from_dict)
    assert len(failed_rows) == 6
    assert all(row.error_class == "TimeoutError" and row.error_message == "TimeoutError" for row in failed_rows)

    def complete(prompt: str) -> str:
        if "numeric field named confidence" in prompt:
            return '{"confidence": 0.75}'
        return extractive.complete(prompt)

    iso_root = tmp_path / "isolation"
    pilot_summary = run_quality_campaign(
        draft,
        _examples(),
        phase="pilot",
        output_root=iso_root,
        model_metadata={"model": {"digest": "sha256:model", "available": True}},
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    phase_protocol_path = iso_root / draft.protocol_id / "pilot" / "protocol.json"
    parent_protocol_path = iso_root / draft.protocol_id / "protocol.json"
    metadata_path = Path(pilot_summary.metadata_path)
    assert phase_protocol_path.is_file()
    assert parent_protocol_path.is_file()
    phase_protocol_before = phase_protocol_path.read_bytes()
    parent_protocol_before = parent_protocol_path.read_bytes()
    metadata_before = metadata_path.read_bytes()

    # Failed resume validation must not overwrite protocol.json or run_metadata.json.
    with pytest.raises(ValueError, match="provenance mismatch"):
        run_quality_campaign(
            draft,
            _examples(),
            phase="pilot",
            output_root=iso_root,
            model_metadata={"model": {"digest": "sha256:changed", "available": True}},
            lm_factory=lambda _model, _options: CallableLM(complete),
        )
    assert phase_protocol_path.read_bytes() == phase_protocol_before
    assert parent_protocol_path.read_bytes() == parent_protocol_before
    assert metadata_path.read_bytes() == metadata_before

    # Running confirmatory under the same protocol_id writes confirmatory/protocol.json
    # without clobbering the draft protocol.json in root.parent.
    frozen = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    assert frozen.protocol_sha256 != draft.protocol_sha256
    run_quality_campaign(
        frozen,
        _examples(),
        phase="confirmatory",
        output_root=iso_root,
        model_metadata={"model": {"digest": "sha256:model", "available": True}},
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    conf_protocol_path = iso_root / frozen.protocol_id / "confirmatory" / "protocol.json"
    assert conf_protocol_path.is_file()
    assert QualityProtocol.from_dict(json.loads(conf_protocol_path.read_text(encoding="utf-8"))).protocol_sha256 == frozen.protocol_sha256
    assert parent_protocol_path.read_bytes() == parent_protocol_before


def test_quality_report_rejects_cross_phase_rows_and_null_or_unpaired_annotation_fields(tmp_path):
    draft = _protocol(tmp_path)
    pilot_root = tmp_path / "cross-phase-evidence"
    pilot_obs = _materialize_raw(
        [
            _observation(draft, "pilot", condition_id, question_id, index)
            for index, question_id in enumerate(draft.pilot_ids)
            for condition_id in ("model-harness", "model-no-harness")
        ],
        pilot_root,
    )
    stray_confirmatory = _materialize_raw(
        [_observation(draft, "confirmatory", "model-harness", draft.confirmatory_ids[0], 0)],
        pilot_root,
    )[0]
    pilot_ann, pilot_adj = _labels(pilot_obs, rubric="draft-v1")
    contaminated = build_quality_report(
        draft,
        [*pilot_obs, stray_confirmatory],
        pilot_ann,
        pilot_adj,
        phase="pilot",
        evidence_root=pilot_root,
    )
    assert contaminated.status == "failed"
    assert "unexpected_observation_scope" in contaminated.issues

    # raw_path and raw_sha256 must be provided together on annotations and adjudications.
    sample_ann = pilot_ann[0]
    sample_adj = pilot_adj[0]
    with pytest.raises(ValueError, match="provided together"):
        replace(sample_ann, raw_path="judge_raw/a.json")
    with pytest.raises(ValueError, match="provided together"):
        replace(sample_ann, raw_sha256="a" * 64)
    with pytest.raises(ValueError, match="provided together"):
        replace(sample_adj, raw_path="adjudication_raw/a.json")
    with pytest.raises(ValueError, match="provided together"):
        replace(sample_adj, raw_sha256="a" * 64)

    # JSON null (None) on optional string fields normalizes to "" instead of "None".
    null_ann_payload = {
        **sample_ann.to_dict(),
        "notes": None,
        "evaluator_model_digest": None,
        "prompt_sha256": None,
        "raw_path": None,
        "raw_sha256": None,
    }
    restored_ann = QualityAnnotation.from_dict(null_ann_payload)
    assert restored_ann.notes == ""
    assert restored_ann.evaluator_model_digest == ""
    assert restored_ann.prompt_sha256 == ""
    assert restored_ann.raw_path == ""
    assert restored_ann.raw_sha256 == ""
    with pytest.raises(ValueError, match="notes must be text"):
        QualityAnnotation.from_dict({**sample_ann.to_dict(), "notes": 123})

    null_adj_payload = {
        **sample_adj.to_dict(),
        "resolution_note": None,
        "adjudicator_model_digest": None,
        "prompt_sha256": None,
        "raw_path": None,
        "raw_sha256": None,
    }
    restored_adj = QualityAdjudication.from_dict(null_adj_payload)
    assert restored_adj.resolution_note == ""
    assert restored_adj.adjudicator_model_digest == ""
    assert restored_adj.prompt_sha256 == ""
    assert restored_adj.raw_path == ""
    assert restored_adj.raw_sha256 == ""
    with pytest.raises(ValueError, match="resolution_note must be text"):
        QualityAdjudication.from_dict({**sample_adj.to_dict(), "resolution_note": 123})


def test_run_quality_campaign_refuses_replacement_benchmark_with_matching_ids(tmp_path):
    original_benchmark = tmp_path / "benchmark_original.json"
    replacement_benchmark = tmp_path / "benchmark_replacement.json"
    base_rows = [
        {
            "question_id": f"lme-{idx}",
            "question_type": "single-session-user",
            "question_date": "2026/01/01 (Thu) 10:00",
            "question": f"What is secret {idx}?",
            "answer": f"value-{idx}",
            "answer_session_ids": [f"s-{idx}"],
            "haystack_dates": ["2026/01/01 (Thu) 09:00"],
            "haystack_session_ids": [f"s-{idx}"],
            "haystack_sessions": [[{"role": "user", "content": f"Secret {idx} is value-{idx}."}]],
        }
        for idx in range(2)
    ]
    original_benchmark.write_text(json.dumps(base_rows, indent=2) + "\n", encoding="utf-8")
    altered_rows = [
        {**row, "question": f"Altered question for {row['question_id']}?"}
        for row in base_rows
    ]
    replacement_benchmark.write_text(json.dumps(altered_rows, indent=2) + "\n", encoding="utf-8")

    campaign_script = _load_script("run_quality_campaign")
    probed: list[str] = []
    extractive = ExtractiveLM()

    def probe(model: str) -> dict[str, object]:
        probed.append(model)
        return {"available": True, "digest": "a" * 64}

    def complete(prompt: str) -> str:
        if "numeric field named confidence" in prompt:
            return '{"confidence": 0.8}'
        return extractive.complete(prompt)

    pilot_root = tmp_path / "pilot-pin"
    assert (
        campaign_script.main(
            [
                "--phase",
                "pilot",
                "--protocol-id",
                "pin-check",
                "--benchmark",
                str(original_benchmark),
                "--output-root",
                str(pilot_root),
                "--pilot-per-stratum",
                "1",
                "--models",
                "target-a",
                "--evaluation-mode",
                "expert_human",
            ],
            model_metadata_fn=probe,
            lm_factory=lambda _model, _options: CallableLM(complete),
        )
        == 0
    )
    protocol_path = pilot_root / "pin-check" / "pilot" / "protocol.json"
    probed.clear()
    rejected_root = tmp_path / "rejected-pin-run"
    with pytest.raises(ValueError, match="benchmark file does not match protocol benchmark_provenance"):
        campaign_script.main(
            [
                "--phase",
                "pilot",
                "--protocol",
                str(protocol_path),
                "--benchmark",
                str(replacement_benchmark),
                "--output-root",
                str(rejected_root),
            ],
            model_metadata_fn=probe,
            lm_factory=lambda _model, _options: CallableLM(complete),
        )
    assert probed == []
    assert not rejected_root.exists()


def test_promote_quality_report_succeeds_from_different_working_directory(tmp_path, monkeypatch):
    dir_a = tmp_path / "analysis_dir"
    dir_b = tmp_path / "promotion_dir"
    dir_a.mkdir()
    dir_b.mkdir()

    draft = _protocol(dir_a)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.25, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    observations = [
        _observation(protocol, "confirmatory", condition_id, question_id, index)
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    evidence_root = dir_a / "evidence"
    observations = _materialize_raw(observations, evidence_root)
    annotations, adjudications = _labels(observations)

    protocol.write(dir_a / "protocol.json")
    write_jsonl(dir_a / "observations.jsonl", (row.to_dict() for row in observations))
    write_jsonl(dir_a / "annotations.jsonl", (row.to_dict() for row in annotations))
    write_jsonl(dir_a / "adjudications.jsonl", (row.to_dict() for row in adjudications))

    analyze_script = _load_script("analyze_quality")
    monkeypatch.chdir(dir_a)
    rc = analyze_script.main(
        [
            "--protocol",
            "protocol.json",
            "--observations",
            "observations.jsonl",
            "--annotations",
            "annotations.jsonl",
            "--adjudications",
            "adjudications.jsonl",
            "--phase",
            "confirmatory",
            "--evidence-root",
            "evidence",
            "--output",
            "quality_report.json",
        ]
    )
    assert rc == 0
    report_path = dir_a / "quality_report.json"
    loaded = load_quality_report(report_path)
    assert loaded.status == "passed"
    for key in ("protocol_path", "observations_path", "annotations_path", "adjudications_path"):
        assert Path(str(loaded.provenance[key])).is_absolute()

    acceptance = dir_a / "acceptance.json"
    acceptance.write_text(
        json.dumps(
            {
                "accepted": True,
                "accepted_by": "independent-reviewer",
                "report_certificate_sha256": loaded.certificate_sha256,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(dir_b)
    rebuilt = rebuild_quality_report_from_evidence(report_path)
    assert rebuilt.to_dict() == loaded.to_dict()
    promoted = dir_b / "promoted.json"
    assert promote_quality_report(report_path, promoted, acceptance_path=acceptance) == promoted


def test_selective_accuracy_and_certificate_are_invariant_to_observation_order_with_tied_confidences(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.0, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    evidence_root = tmp_path / "tied-order-evidence"
    observations = [
        replace(
            _observation(protocol, "confirmatory", condition_id, question_id, index),
            confidence=0.8,
            confidence_response='{"confidence": 0.8}',
            latency_seconds=0.1 * (index + 1),
        )
        for index, question_id in enumerate(protocol.confirmatory_ids)
        for condition_id in ("model-harness", "model-no-harness")
    ]
    observations = _materialize_raw(observations, evidence_root)
    annotations, base_adjudications = _labels(observations)
    # Give the first question correctness=2 and the last question correctness=0 with identical confidence=0.8.
    first_q = protocol.confirmatory_ids[0]
    last_q = protocol.confirmatory_ids[-1]
    by_pres = {row.presentation_id: row for row in observations}
    adjudications = [
        replace(adj, correctness=0 if by_pres[adj.presentation_id].question_id == last_q else 2)
        for adj in base_adjudications
    ]
    assert first_q != last_q

    forward_report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    reversed_report = build_quality_report(
        protocol,
        list(reversed(observations)),
        list(reversed(annotations)),
        list(reversed(adjudications)),
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert forward_report.status == "passed"
    assert reversed_report.status == "passed"
    forward_conditions = cast(dict[str, dict[str, object]], forward_report.metrics["conditions"])
    reversed_conditions = cast(dict[str, dict[str, object]], reversed_report.metrics["conditions"])
    assert forward_conditions["model-harness"]["selective_accuracy"] == reversed_conditions["model-harness"]["selective_accuracy"]
    assert forward_report.to_dict()["certificate_sha256"] == reversed_report.to_dict()["certificate_sha256"]


def test_cyclic_symlink_in_raw_evidence_fails_cleanly_without_runtime_error(tmp_path):
    draft = _protocol(tmp_path)
    protocol = draft.freeze(
        rubric_version="frozen-v1",
        primary_metric="correctness_full_rate",
        thresholds={"correctness_lower_bound": 0.25, "critical_safety_failure_rate_upper_bound": 0.0},
        pilot_review_provenance=draft.pilot_review_provenance,
    )
    evidence_root = tmp_path / "cyclic-evidence"
    observations = _materialize_raw(
        [
            _observation(protocol, "confirmatory", condition_id, question_id, index)
            for index, question_id in enumerate(protocol.confirmatory_ids)
            for condition_id in ("model-harness", "model-no-harness")
        ],
        evidence_root,
    )
    annotations, adjudications = _labels(observations)

    # Replace one raw evidence file with a real cyclic symlink pair (a -> b, b -> a).
    target_raw = evidence_root / observations[0].raw_path
    loop_peer = target_raw.with_name("cyclic_peer.json")
    target_raw.unlink()
    target_raw.symlink_to(loop_peer)
    loop_peer.symlink_to(target_raw)

    report = build_quality_report(
        protocol,
        observations,
        annotations,
        adjudications,
        phase="confirmatory",
        evidence_root=evidence_root,
    )
    assert report.status == "failed"
    assert f"raw_path_outside_root:{observations[0].observation_id}" in report.issues

    # Runner resume check must also fail with ValueError (not RuntimeError) on cyclic symlink raw files.
    resume_root = tmp_path / "cyclic-resume"
    extractive = ExtractiveLM()

    def complete(prompt: str) -> str:
        if "numeric field named confidence" in prompt:
            return '{"confidence": 0.75}'
        return extractive.complete(prompt)

    summary = run_quality_campaign(
        draft,
        _examples(),
        phase="pilot",
        output_root=resume_root,
        model_metadata={"model": {"digest": "sha256:model", "available": True}},
        lm_factory=lambda _model, _options: CallableLM(complete),
    )
    resumed_rows = load_jsonl(summary.observations_path, QualityObservation.from_dict)
    phase_dir = Path(summary.output_root)
    resume_raw = phase_dir / resumed_rows[0].raw_path
    resume_peer = resume_raw.with_name("resume_loop_peer.json")
    resume_raw.unlink()
    resume_raw.symlink_to(resume_peer)
    resume_peer.symlink_to(resume_raw)
    with pytest.raises(ValueError, match="raw_path"):
        run_quality_campaign(
            draft,
            _examples(),
            phase="pilot",
            output_root=resume_root,
            model_metadata={"model": {"digest": "sha256:model", "available": True}},
            lm_factory=lambda _model, _options: CallableLM(complete),
        )


def test_quality_float_aggregations_match_math_fsum():
    values = (0.1, 0.2, 0.3)
    assert _metric_mean(values) == math.fsum(values) / 3
    assert brier_score(values, (1, 0, 1)) == math.fsum(((0.1 - 1) ** 2, (0.2 - 0) ** 2, (0.3 - 1) ** 2)) / 3
    selective = selective_accuracy(values, (1, 0, 1), coverage_levels=(1.0,))
    assert selective[0]["mean_confidence"] == math.fsum(values) / 3
