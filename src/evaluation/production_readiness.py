"""Separate operational acceptance contracts for production readiness.

Model quality and production readiness answer different questions.  This module
records service-level observations and operational controls without importing the
LLM-judged quality certificate or allowing one to stand in for the other.
It is intentionally usable with a real service log, a local replay, or a staged
acceptance fixture; no network or model SDK is required here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .accounting import fingerprint_json
from .quality import load_jsonl


PRODUCTION_SCHEMA_VERSION = 1
PRODUCTION_STATUSES = frozenset({"pending_evidence", "complete_not_ready", "ready", "failed"})
DEFAULT_REQUIRED_CONTROLS = (
    "privacy_controls_verified",
    "data_handling_verified",
    "rollback_verified",
    "monitoring_verified",
    "drift_detection_verified",
)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite numeric")
    return float(value)


def _nonnegative(value: object, name: str) -> float:
    number = _finite(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _items(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _json_write(path: str | Path, payload: Mapping[str, object]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return target


def _certificate_digest(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires non-empty values")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + weight * (ordered[upper] - ordered[lower])


@dataclass(frozen=True)
class ProductionReadinessProtocol:
    """Operational acceptance scope and thresholds for one service deployment."""

    protocol_id: str
    service_name: str
    model_digest: str
    config_fingerprint: str
    expected_observations: int
    thresholds: Mapping[str, float]
    required_controls: tuple[str, ...] = DEFAULT_REQUIRED_CONTROLS

    def __post_init__(self) -> None:
        for name in ("protocol_id", "service_name", "model_digest", "config_fingerprint"):
            _text(getattr(self, name), name)
        _integer(self.expected_observations, "expected_observations")
        if self.expected_observations <= 0:
            raise ValueError("expected_observations must be positive")
        if not self.thresholds:
            raise ValueError("thresholds must be explicit")
        if not self.required_controls or len(set(self.required_controls)) != len(self.required_controls):
            raise ValueError("required_controls must be non-empty and unique")
        for control in self.required_controls:
            _text(control, "required_control")
            if control not in DEFAULT_REQUIRED_CONTROLS:
                raise ValueError(f"unsupported required control: {control}")
        object.__setattr__(
            self,
            "thresholds",
            {str(name): _nonnegative(value, f"thresholds[{name}]") for name, value in self.thresholds.items()},
        )

    def to_dict(self) -> dict[str, object]:
        payload = {
            "schema_version": PRODUCTION_SCHEMA_VERSION,
            "protocol_id": self.protocol_id,
            "service_name": self.service_name,
            "model_digest": self.model_digest,
            "config_fingerprint": self.config_fingerprint,
            "expected_observations": self.expected_observations,
            "thresholds": {str(name): float(value) for name, value in self.thresholds.items()},
            "required_controls": list(self.required_controls),
        }
        payload["protocol_sha256"] = _certificate_digest(payload)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ProductionReadinessProtocol":
        if data.get("schema_version") != PRODUCTION_SCHEMA_VERSION:
            raise ValueError("unsupported production-readiness schema")
        protocol_digest = _text(data.get("protocol_sha256"), "protocol_sha256")
        unsigned = dict(data)
        unsigned.pop("protocol_sha256", None)
        if protocol_digest != _certificate_digest(unsigned):
            raise ValueError("production-readiness protocol digest mismatch")
        controls = _items(data.get("required_controls", list(DEFAULT_REQUIRED_CONTROLS)), "required_controls")
        return cls(
            protocol_id=_text(data.get("protocol_id"), "protocol_id"),
            service_name=_text(data.get("service_name"), "service_name"),
            model_digest=_text(data.get("model_digest"), "model_digest"),
            config_fingerprint=_text(data.get("config_fingerprint"), "config_fingerprint"),
            expected_observations=_integer(data.get("expected_observations"), "expected_observations"),
            thresholds={str(key): _nonnegative(value, f"thresholds[{key}]") for key, value in _mapping(data.get("thresholds", {}), "thresholds").items()},
            required_controls=tuple(_text(value, "required_control") for value in controls),
        )


@dataclass(frozen=True)
class ProductionObservation:
    """One request/response observation from an operational acceptance run."""

    observation_id: str
    protocol_id: str
    status: str
    latency_seconds: float
    cost_usd: float
    retry_count: int
    model_digest: str
    config_fingerprint: str
    privacy_violation: bool = False
    red_team_case: bool = False
    error_class: str | None = None

    def __post_init__(self) -> None:
        for name in ("observation_id", "protocol_id", "model_digest", "config_fingerprint"):
            _text(getattr(self, name), name)
        if self.status not in {"complete", "failed"}:
            raise ValueError("status must be complete or failed")
        object.__setattr__(self, "latency_seconds", _nonnegative(self.latency_seconds, "latency_seconds"))
        object.__setattr__(self, "cost_usd", _nonnegative(self.cost_usd, "cost_usd"))
        _integer(self.retry_count, "retry_count")
        _boolean(self.privacy_violation, "privacy_violation")
        _boolean(self.red_team_case, "red_team_case")
        if self.status == "failed" and not self.error_class:
            raise ValueError("failed observations require error_class")
        if self.status == "complete" and self.error_class is not None:
            raise ValueError("complete observations cannot carry error_class")

    def to_dict(self) -> dict[str, object]:
        return {
            "observation_id": self.observation_id,
            "protocol_id": self.protocol_id,
            "status": self.status,
            "latency_seconds": self.latency_seconds,
            "cost_usd": self.cost_usd,
            "retry_count": self.retry_count,
            "model_digest": self.model_digest,
            "config_fingerprint": self.config_fingerprint,
            "privacy_violation": self.privacy_violation,
            "red_team_case": self.red_team_case,
            "error_class": self.error_class,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ProductionObservation":
        return cls(
            observation_id=_text(data.get("observation_id"), "observation_id"),
            protocol_id=_text(data.get("protocol_id"), "protocol_id"),
            status=_text(data.get("status"), "status"),
            latency_seconds=_nonnegative(data.get("latency_seconds"), "latency_seconds"),
            cost_usd=_nonnegative(data.get("cost_usd"), "cost_usd"),
            retry_count=_integer(data.get("retry_count"), "retry_count"),
            model_digest=_text(data.get("model_digest"), "model_digest"),
            config_fingerprint=_text(data.get("config_fingerprint"), "config_fingerprint"),
            privacy_violation=_boolean(data.get("privacy_violation", False), "privacy_violation"),
            red_team_case=_boolean(data.get("red_team_case", False), "red_team_case"),
            error_class=None if data.get("error_class") is None else _text(data.get("error_class"), "error_class"),
        )


@dataclass(frozen=True)
class ProductionControls:
    """Operational evidence for controls not inferable from request logs."""

    privacy_controls_verified: bool
    data_handling_verified: bool
    rollback_verified: bool
    monitoring_verified: bool
    drift_detection_verified: bool
    red_team_cases: int

    def __post_init__(self) -> None:
        for name in (
            "privacy_controls_verified",
            "data_handling_verified",
            "rollback_verified",
            "monitoring_verified",
            "drift_detection_verified",
        ):
            _boolean(getattr(self, name), name)
        _integer(self.red_team_cases, "red_team_cases")

    def to_dict(self) -> dict[str, object]:
        return {
            "privacy_controls_verified": self.privacy_controls_verified,
            "data_handling_verified": self.data_handling_verified,
            "rollback_verified": self.rollback_verified,
            "monitoring_verified": self.monitoring_verified,
            "drift_detection_verified": self.drift_detection_verified,
            "red_team_cases": self.red_team_cases,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ProductionControls":
        return cls(
            privacy_controls_verified=_boolean(data.get("privacy_controls_verified"), "privacy_controls_verified"),
            data_handling_verified=_boolean(data.get("data_handling_verified"), "data_handling_verified"),
            rollback_verified=_boolean(data.get("rollback_verified"), "rollback_verified"),
            monitoring_verified=_boolean(data.get("monitoring_verified"), "monitoring_verified"),
            drift_detection_verified=_boolean(data.get("drift_detection_verified"), "drift_detection_verified"),
            red_team_cases=_integer(data.get("red_team_cases"), "red_team_cases"),
        )


@dataclass(frozen=True)
class ProductionReadinessReport:
    """Operational acceptance result, independent of model-quality status."""

    protocol_id: str
    status: str
    n_observations: int
    metrics: Mapping[str, object]
    controls: Mapping[str, object]
    threshold_results: Mapping[str, bool]
    issues: tuple[str, ...] = ()
    provenance: Mapping[str, object] = field(default_factory=dict)
    certificate_sha256: str = ""

    def __post_init__(self) -> None:
        _text(self.protocol_id, "protocol_id")
        if self.status not in PRODUCTION_STATUSES:
            raise ValueError(f"status must be one of {sorted(PRODUCTION_STATUSES)}")
        _integer(self.n_observations, "n_observations")
        if self.certificate_sha256 and len(self.certificate_sha256) != 64:
            raise ValueError("certificate_sha256 must be a SHA-256 hex digest")
        if self.status == "ready" and (
            self.issues
            or not self.threshold_results
            or not all(self.threshold_results.values())
            or not self.provenance.get("protocol_sha256")
        ):
            raise ValueError("ready reports require all controls and thresholds to pass")
        if self.status == "failed" and not self.issues:
            raise ValueError("failed readiness reports require explicit issues")
        if self.status in {"complete_not_ready", "pending_evidence"} and self.issues:
            raise ValueError("non-failed readiness reports cannot contain unresolved issues")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": PRODUCTION_SCHEMA_VERSION,
            "protocol_id": self.protocol_id,
            "status": self.status,
            "n_observations": self.n_observations,
            "metrics": dict(self.metrics),
            "controls": dict(self.controls),
            "threshold_results": dict(self.threshold_results),
            "issues": list(self.issues),
            "provenance": dict(self.provenance),
        }
        payload["certificate_sha256"] = _certificate_digest(payload)
        return payload

    def write(self, path: str | Path) -> Path:
        return _json_write(path, self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ProductionReadinessReport":
        if data.get("schema_version") != PRODUCTION_SCHEMA_VERSION:
            raise ValueError("unsupported production-readiness report schema")
        certificate = _text(data.get("certificate_sha256"), "certificate_sha256")
        unsigned = dict(data)
        unsigned.pop("certificate_sha256", None)
        if certificate != _certificate_digest(unsigned):
            raise ValueError("production-readiness certificate digest mismatch")
        return cls(
            protocol_id=_text(data.get("protocol_id"), "protocol_id"),
            status=_text(data.get("status"), "status"),
            n_observations=_integer(data.get("n_observations"), "n_observations"),
            metrics=_mapping(data.get("metrics", {}), "metrics"),
            controls=_mapping(data.get("controls", {}), "controls"),
            threshold_results={str(key): _boolean(value, f"threshold_results[{key}]") for key, value in _mapping(data.get("threshold_results", {}), "threshold_results").items()},
            issues=tuple(str(value) for value in _items(data.get("issues", []), "issues")),
            provenance=_mapping(data.get("provenance", {}), "provenance"),
            certificate_sha256=certificate,
        )


def _evaluate_threshold(name: str, threshold: float, metrics: Mapping[str, object], controls: ProductionControls) -> bool:
    if name in {"p95_latency_upper_bound", "p99_latency_upper_bound", "failure_rate_upper_bound", "retry_rate_upper_bound", "cost_per_request_upper_bound", "privacy_violation_count_upper_bound"}:
        value = metrics.get(name.removesuffix("_upper_bound"))
        return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) <= threshold
    if name == "throughput_lower_bound":
        value = metrics.get("throughput_requests_per_second")
        return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) >= threshold
    if name == "model_pin_match":
        return bool(metrics.get(name)) and threshold <= 1.0
    if name in {
        "privacy_controls_verified",
        "data_handling_verified",
        "rollback_verified",
        "monitoring_verified",
        "drift_detection_verified",
    }:
        return bool(getattr(controls, name)) and threshold <= 1.0
    if name == "red_team_cases_min":
        return controls.red_team_cases >= threshold
    return False


def build_production_readiness_report(
    protocol: ProductionReadinessProtocol,
    observations: Sequence[ProductionObservation],
    controls: ProductionControls,
    *,
    provenance: Mapping[str, object] | None = None,
) -> ProductionReadinessReport:
    """Aggregate service observations and fail closed on structural corruption."""
    issues: list[str] = []
    if len({row.observation_id for row in observations}) != len(observations):
        issues.append("duplicate_observation_ids")
    if len(observations) != protocol.expected_observations:
        issues.append(f"observation_count:{len(observations)}!={protocol.expected_observations}")
    if any(row.protocol_id != protocol.protocol_id for row in observations):
        issues.append("protocol_id_mismatch")
    if any(row.model_digest != protocol.model_digest for row in observations):
        issues.append("model_pin_mismatch")
    if any(row.config_fingerprint != protocol.config_fingerprint for row in observations):
        issues.append("config_fingerprint_mismatch")

    n = len(observations)
    complete = [row for row in observations if row.status == "complete"]
    failed = [row for row in observations if row.status == "failed"]
    latencies = [row.latency_seconds for row in observations]
    total_latency = math.fsum(latencies)
    metrics: dict[str, object] = {
        "n_complete": len(complete),
        "n_failed": len(failed),
        "failure_rate": len(failed) / n if n else 1.0,
        "retry_rate": sum(row.retry_count > 0 for row in observations) / n if n else 1.0,
        "p95_latency": _percentile(latencies, 0.95) if latencies else None,
        "p99_latency": _percentile(latencies, 0.99) if latencies else None,
        "cost_per_request": math.fsum(row.cost_usd for row in observations) / n if n else None,
        "throughput_requests_per_second": n / total_latency if total_latency > 0 else None,
        "privacy_violation_count": sum(row.privacy_violation for row in observations),
        "model_pin_match": not any(row.model_digest != protocol.model_digest for row in observations),
        "red_team_observations": sum(row.red_team_case for row in observations),
    }
    threshold_results: dict[str, bool] = {}
    if not issues:
        threshold_results = {
            name: _evaluate_threshold(name, threshold, metrics, controls)
            for name, threshold in protocol.thresholds.items()
        }
        for control in protocol.required_controls:
            threshold_results[f"required_control:{control}"] = bool(getattr(controls, control, False))
    if issues:
        status = "failed"
    elif not observations:
        status = "pending_evidence"
    elif threshold_results and all(threshold_results.values()):
        status = "ready"
    else:
        status = "complete_not_ready"
    report_provenance = dict(provenance or {})
    protocol_payload = protocol.to_dict()
    report_provenance.setdefault("protocol_sha256", protocol_payload["protocol_sha256"])
    return ProductionReadinessReport(
        protocol_id=protocol.protocol_id,
        status=status,
        n_observations=n,
        metrics=metrics,
        controls=controls.to_dict(),
        threshold_results=threshold_results,
        issues=tuple(issues),
        provenance=report_provenance,
    )


def load_production_readiness_report(path: str | Path) -> ProductionReadinessReport:
    return ProductionReadinessReport.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _read_regular_file(path: Path, name: str) -> bytes:
    """Read a non-symlink regular file, failing closed on missing or unsafe files."""
    try:
        info = path.lstat()
    except OSError as exc:
        raise ValueError(f"production promotion {name} evidence is missing") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f"production promotion {name} evidence cannot be a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"production promotion {name} evidence is missing")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"production promotion {name} evidence is unreadable") from exc


def _resolve_safe_ledger_file(root: Path, root_resolved: Path, relative: object) -> tuple[str, Path, bytes]:
    """Resolve and read one relative request-ledger file strictly below ``root``."""
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("production promotion request ledger path is unsafe")
    rel_path = Path(relative)
    if rel_path.is_absolute() or not rel_path.parts or ".." in rel_path.parts or str(rel_path) in {"", "."}:
        raise ValueError("production promotion request ledger path is unsafe")
    current = root
    for part in rel_path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("production promotion request ledger path is unsafe")
    target = root / rel_path
    try:
        info = target.lstat()
    except OSError as exc:
        raise ValueError(f"production promotion request evidence is missing: {relative}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("production promotion request ledger path is unsafe")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"production promotion request evidence is missing: {relative}")
    target_resolved = target.resolve()
    if not target_resolved.is_relative_to(root_resolved):
        raise ValueError("production promotion request ledger path is unsafe")
    if target_resolved.relative_to(root_resolved).as_posix() != relative:
        raise ValueError("production promotion request ledger path is unsafe")
    try:
        payload = target.read_bytes()
    except OSError as exc:
        raise ValueError(f"production promotion request evidence is unreadable: {relative}") from exc
    return relative, target_resolved, payload


def _check_ledger_dir_ancestors(source: Path, root_path: Path, root_resolved: Path) -> None:
    """Reject symlink components on the un-resolved path from ``root_path`` down to ``source``."""
    base: Path | None = None
    rel_parts: tuple[str, ...] = ()
    source_lexical = source if source.is_absolute() else Path.cwd() / source
    root_lexical = root_path if root_path.is_absolute() else Path.cwd() / root_path
    for candidate_source, candidate_root in (
        (source, root_path),
        (source, root_resolved),
        (source_lexical, root_lexical),
        (source_lexical, root_resolved),
    ):
        if candidate_source.is_relative_to(candidate_root):
            base = candidate_root
            rel_parts = candidate_source.relative_to(candidate_root).parts
            break
    if base is None:
        source_abs = Path(os.path.abspath(source))
        root_abs = Path(os.path.abspath(root_path))
        if source_abs.is_relative_to(root_abs):
            base = root_abs
            rel_parts = source_abs.relative_to(root_abs).parts
        elif source_abs.is_relative_to(root_resolved):
            base = root_resolved
            rel_parts = source_abs.relative_to(root_resolved).parts
        else:
            walk = Path(source_abs.anchor) if source_abs.anchor else Path(".")
            for index, part in enumerate(source_abs.parts):
                walk = Path(part) if index == 0 else walk / part
                if walk.is_symlink():
                    try:
                        if walk.resolve().is_relative_to(root_resolved):
                            raise ValueError("production request ledger directory cannot traverse a symlink")
                    except (OSError, RuntimeError) as exc:
                        raise ValueError("production request ledger directory cannot traverse a symlink") from exc
                    continue
                try:
                    if walk.resolve() == root_resolved:
                        base = walk
                        rel_parts = source_abs.parts[index + 1 :]
                        break
                except (OSError, RuntimeError) as exc:
                    raise ValueError("production request ledger directory cannot traverse a symlink") from exc
    if base is not None:
        current = base
        for part in rel_parts:
            if part == "..":
                raise ValueError("production request ledger directory cannot traverse a symlink")
            current = current / part
            if current.is_symlink():
                raise ValueError("production request ledger directory cannot traverse a symlink")


def collect_request_ledger(ledger_source: str | Path, *, root: str | Path) -> list[dict[str, object]]:
    """Collect verified, sorted request-ledger entries from an existing directory or manifest."""
    source = Path(ledger_source)
    root_path = Path(root)
    root_resolved = root_path.resolve()
    try:
        info = source.lstat()
    except OSError as exc:
        raise ValueError(f"production request ledger source is missing: {source}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("production request ledger source cannot be a symlink")
    entries: list[dict[str, object]] = []
    seen_targets: set[Path] = set()
    if stat.S_ISDIR(info.st_mode):
        _check_ledger_dir_ancestors(source, root_path, root_resolved)
        source_resolved = source.resolve()
        if not source_resolved.is_relative_to(root_resolved):
            raise ValueError("production request ledger directory must reside under observations root")
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            child_info = child.lstat()
            if stat.S_ISLNK(child_info.st_mode):
                raise ValueError("production request ledger cannot contain symlinks")
            if not stat.S_ISREG(child_info.st_mode) or child.suffix != ".json":
                continue
            child_resolved = child.resolve()
            if not child_resolved.is_relative_to(root_resolved):
                raise ValueError("production request ledger entry must reside under observations root")
            payload = child.read_bytes()
            relative = child_resolved.relative_to(root_resolved).as_posix()
            entries.append(
                {
                    "path": relative,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
            )
        return sorted(entries, key=lambda item: str(item["path"]))
    if stat.S_ISREG(info.st_mode):
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("production request ledger file is unreadable") from exc
        raw_list = raw.get("request_ledger") if isinstance(raw, Mapping) else raw
        if not isinstance(raw_list, list):
            raise ValueError("production request ledger file must contain a list of entries")
        for item in raw_list:
            if not isinstance(item, Mapping):
                raise ValueError("production request ledger entry must be a mapping")
            relative, target_resolved, payload = _resolve_safe_ledger_file(root_path, root_resolved, item.get("path"))
            if target_resolved in seen_targets:
                raise ValueError("production promotion request ledger contains duplicate paths")
            seen_targets.add(target_resolved)
            actual_sha = hashlib.sha256(payload).hexdigest()
            actual_size = len(payload)
            if "sha256" in item and item.get("sha256") != actual_sha:
                raise ValueError("production promotion request ledger digest mismatch")
            if "size_bytes" in item and item.get("size_bytes") != actual_size:
                raise ValueError("production promotion request ledger digest mismatch")
            entries.append({"path": relative, "sha256": actual_sha, "size_bytes": actual_size})
        return sorted(entries, key=lambda item: str(item["path"]))
    raise ValueError("production request ledger source must be a directory or JSON file")


def _validate_promotable_evidence(report: ProductionReadinessReport) -> None:
    """Validate mandatory external evidence binding and reproduce the report before promotion."""
    provenance = report.provenance
    bound_specs = (
        ("protocol", provenance.get("protocol_path"), provenance.get("protocol_file_sha256")),
        ("observations", provenance.get("observations_path"), provenance.get("observations_sha256")),
        ("controls", provenance.get("controls_path"), provenance.get("controls_sha256")),
    )
    bound_paths: dict[str, Path] = {}
    bound_bytes: dict[str, bytes] = {}
    for name, raw_path, expected_digest in bound_specs:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"production promotion {name} evidence path is missing")
        if not isinstance(expected_digest, str) or not expected_digest.strip():
            raise ValueError(f"production promotion {name} evidence digest is missing")
        path = Path(raw_path)
        payload = _read_regular_file(path, name)
        actual_digest = hashlib.sha256(payload).hexdigest()
        if actual_digest != expected_digest:
            raise ValueError(f"production promotion {name} evidence digest mismatch")
        bound_paths[name] = path
        bound_bytes[name] = payload

    ledger = provenance.get("request_ledger")
    if not isinstance(ledger, list) or not ledger:
        raise ValueError("production promotion request ledger is missing")
    if len(ledger) != report.n_observations:
        raise ValueError("production promotion request ledger count does not match observations")

    observations_path = bound_paths["observations"]
    root = observations_path.parent
    root_resolved = root.resolve()
    actual_entries: list[dict[str, object]] = []
    ledger_payloads: list[tuple[str, bytes]] = []
    seen_targets: set[Path] = set()
    for entry in ledger:
        if not isinstance(entry, Mapping):
            raise ValueError("production promotion request ledger is invalid")
        relative, target_resolved, payload = _resolve_safe_ledger_file(root, root_resolved, entry.get("path"))
        if target_resolved in seen_targets:
            raise ValueError("production promotion request ledger contains duplicate paths")
        seen_targets.add(target_resolved)
        ledger_payloads.append((relative, payload))
        actual_entries.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        )
    sorted_actual = sorted(actual_entries, key=lambda item: str(item["path"]))
    expected_entries = sorted(
        [dict(entry) for entry in ledger],
        key=lambda item: str(item.get("path", "")),
    )
    if sorted_actual != expected_entries:
        raise ValueError("production promotion request ledger digest mismatch")
    if fingerprint_json(sorted_actual) != provenance.get("request_ledger_sha256"):
        raise ValueError("production promotion request ledger fingerprint mismatch")

    try:
        bound_protocol = ProductionReadinessProtocol.from_dict(
            _mapping(json.loads(bound_bytes["protocol"].decode("utf-8")), "protocol")
        )
        bound_observations: tuple[ProductionObservation, ...] = load_jsonl(
            observations_path,
            lambda item: ProductionObservation.from_dict(_mapping(item, "observation")),
        )
        bound_controls = ProductionControls.from_dict(
            _mapping(json.loads(bound_bytes["controls"].decode("utf-8")), "controls")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("production promotion bound evidence is invalid") from exc

    if provenance.get("protocol_sha256") != bound_protocol.to_dict()["protocol_sha256"]:
        raise ValueError("production promotion protocol digest mismatch")

    receipts_by_id: dict[str, Mapping[str, object]] = {}
    for relative, payload in ledger_payloads:
        try:
            parsed_receipt = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"production promotion request receipt is invalid JSON: {relative}") from exc
        if not isinstance(parsed_receipt, Mapping):
            raise ValueError(f"production promotion request receipt must be a JSON object: {relative}")
        obs_id = parsed_receipt.get("observation_id")
        if not isinstance(obs_id, str) or not obs_id.strip():
            raise ValueError(f"production promotion request receipt missing observation_id: {relative}")
        if obs_id in receipts_by_id:
            raise ValueError(f"production promotion request receipt duplicate observation_id: {obs_id}")
        receipts_by_id[obs_id] = parsed_receipt

    observations_by_id = {obs.observation_id: obs for obs in bound_observations}
    if len(observations_by_id) != len(bound_observations):
        raise ValueError("production promotion bound observations contain duplicate observation_ids")
    if set(receipts_by_id) != set(observations_by_id):
        raise ValueError("production promotion request receipts do not match bound observations")

    for obs_id, obs in observations_by_id.items():
        receipt = receipts_by_id[obs_id]
        attempts = receipt.get("attempts")
        if (
            receipt.get("status") != obs.status
            or isinstance(attempts, bool)
            or not isinstance(attempts, int)
            or attempts != obs.retry_count + 1
            or receipt.get("privacy_violation") is not obs.privacy_violation
            or receipt.get("red_team_case") is not obs.red_team_case
            or receipt.get("error_class") != obs.error_class
        ):
            raise ValueError(f"production promotion request receipt does not match observation: {obs_id}")

    rebuilt = build_production_readiness_report(
        bound_protocol,
        bound_observations,
        bound_controls,
        provenance=report.provenance,
    )
    if rebuilt.status != "ready" or rebuilt.to_dict() != report.to_dict():
        raise ValueError("production promotion report does not reproduce from its bound evidence")


def promote_production_readiness(
    source_path: str | Path,
    target_path: str | Path,
    *,
    overwrite: bool = False,
    acceptance_path: str | Path | None = None,
) -> Path:
    """Promote only an operationally ready report; this is not a quality promotion."""
    report = load_production_readiness_report(source_path)
    if report.status != "ready":
        raise ValueError("only a ready production-readiness report may be promoted")
    _validate_promotable_evidence(report)
    if acceptance_path is None:
        raise ValueError("production promotion requires explicit acceptance")
    acceptance_file = Path(acceptance_path)
    if not acceptance_file.is_file():
        raise ValueError("production promotion acceptance record is missing")
    try:
        acceptance = json.loads(acceptance_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("production promotion acceptance record is unreadable") from exc
    if not isinstance(acceptance, Mapping) or acceptance.get("accepted") is not True:
        raise ValueError("production promotion requires accepted=true")
    if acceptance.get("report_certificate_sha256") != report.certificate_sha256:
        raise ValueError("production acceptance does not bind this certificate")
    if not isinstance(acceptance.get("accepted_by"), str) or not str(acceptance["accepted_by"]).strip():
        raise ValueError("production acceptance requires accepted_by")
    target = Path(target_path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing readiness report: {target}")
    return _json_write(target, report.to_dict())


__all__ = [
    "PRODUCTION_SCHEMA_VERSION",
    "ProductionReadinessProtocol",
    "ProductionObservation",
    "ProductionControls",
    "ProductionReadinessReport",
    "build_production_readiness_report",
    "collect_request_ledger",
    "load_production_readiness_report",
    "promote_production_readiness",
]
