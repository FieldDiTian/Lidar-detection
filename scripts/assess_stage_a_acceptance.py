#!/usr/bin/env python3
"""Combine the independent Stage A acceptance evidence.

This script deliberately keeps four different claims separate:

* the Laguna input/extrinsic contract;
* real-replay data flow and latency;
* two automated quality proxies.
* the same-cohort ground-pair observability A/B audit, including a
  bit-for-bit threshold-zero compatibility run.

Neither quality proxy is manually labelled ground truth.  Exit status 0 means
that every frozen engineering gate below passed, 2 means that assessment
completed with one or more rejected gates, and 1 means an input/report error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


INPUT_EXISTENCE_PROBABILITY_POLICY = (
    "sdk_existence_probability_minimum_uint8"
)
LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8 = 128
VERTICAL_GROUND_CLEANUP_POLICY = (
    "post_merge_vertical_span_lt_minimum_reclassify_ground"
)
LAGUNA_MINIMUM_VERTICAL_SPAN_M = 0.05


@dataclass(frozen=True)
class Thresholds:
    """Frozen Laguna Stage A engineering gates.

    The paper does not publish the normal/PCA/KNN thresholds needed to
    reproduce its reference labels.  These values therefore establish a
    conservative, explicit Laguna adaptation; they are not claimed as paper
    metrics or human-ground-truth accuracy.
    """

    minimum_normal_frames: int = 20
    minimum_normal_coverage: float = 0.90
    minimum_non_ground_tpr: float = 0.75
    minimum_non_ground_ppv: float = 0.90
    minimum_non_ground_f1: float = 0.80
    minimum_sensor_non_ground_f1: float = 0.80
    minimum_sensitivity_reports: int = 5
    maximum_sensitivity_f1_span: float = 0.03
    minimum_opponent_frames: int = 50
    minimum_opponent_usable_frames: int = 10
    minimum_opponent_roi_points: int = 100
    broad_replay_frames: int = 500
    ground_pair_audit_frames: int = 40
    ground_pair_baseline_distance_m: float = 0.0
    ground_pair_guarded_distance_m: float = 0.005
    maximum_ground_pair_guard_p95_fraction: float = 0.01
    maximum_ground_pair_guard_fraction: float = 0.02
    maximum_ground_pair_changed_xyz_p95_fraction: float = 0.01
    maximum_ground_pair_changed_xyz_fraction: float = 0.02
    maximum_ground_pair_zero_support_pixels: int = 0
    minimum_vertical_cleanup_reclassified_clusters: int = 1
    vertical_cleanup_minimum_span_m: float = (
        LAGUNA_MINIMUM_VERTICAL_SPAN_M
    )


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object(value: Any) -> dict[str, Any]:
    """Return a JSON object or an empty object for fail-closed traversal."""

    return value if isinstance(value, dict) else {}


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _vertical_cleanup_totals_valid(report: dict[str, Any]) -> bool:
    """Validate aggregate cluster accounting without imposing a count cap."""

    values = {
        key: report.get(key)
        for key in (
            "candidate_clusters_total",
            "output_clusters_total",
            "reclassified_clusters_total",
            "reclassified_points_total",
        )
    }
    if not all(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
        for value in values.values()
    ):
        return False
    return values["candidate_clusters_total"] == (
        values["output_clusters_total"]
        + values["reclassified_clusters_total"]
    )


def _resolved_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return str(Path(value).expanduser().resolve())
    except (OSError, RuntimeError):
        return None


def load_report(path: Path) -> dict[str, Any]:
    """Load one JSON object report from ``path``."""

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON report {path}: {error}") from error
    if not isinstance(report, dict):
        raise ValueError(f"JSON report {path} must contain an object")
    return report


def _stage_a_assumption_verdict(report: dict[str, Any]) -> bool:
    if isinstance(report.get("stage_a_passed"), bool):
        return bool(report["stage_a_passed"])
    stage_a = report.get("stage_a")
    if isinstance(stage_a, dict) and isinstance(stage_a.get("passed"), bool):
        return bool(stage_a["passed"])
    # Backward compatibility with schema 1, where the map was incorrectly
    # included in the global verdict.  New reports must expose stage_a_passed.
    return bool(report.get("passed"))


def _normal_metrics(report: dict[str, Any]) -> tuple[dict[str, Any], int]:
    aggregate = report.get("aggregate")
    if not isinstance(aggregate, dict):
        return {}, 0
    overall = aggregate.get("overall")
    source_bag = report.get("source_bag")
    if not isinstance(overall, dict) or not isinstance(source_bag, dict):
        return {}, 0
    frames = source_bag.get("evaluated_messages")
    return overall, int(frames) if isinstance(frames, int) else 0


def _minimum_sensor_f1(report: dict[str, Any]) -> tuple[float | None, int]:
    by_sensor = report.get("aggregate", {}).get("by_sensor", {})
    if not isinstance(by_sensor, dict):
        return None, 0
    values = []
    for metrics in by_sensor.values():
        if isinstance(metrics, dict):
            value = _finite_number(metrics.get("f1"))
            if value is not None:
                values.append(value)
    return (min(values), len(values)) if values else (None, 0)


def assess(
    assumptions: dict[str, Any],
    replay: dict[str, Any],
    broad_replay: dict[str, Any],
    normal_primary: dict[str, Any],
    normal_sensitivity: Sequence[dict[str, Any]],
    opponent: dict[str, Any],
    ground_pair_audit: dict[str, Any],
    thresholds: Thresholds = Thresholds(),
) -> dict[str, Any]:
    """Build one fail-closed Stage A verdict from precomputed reports."""
    checks: dict[str, dict[str, Any]] = {}

    def exact(name: str, actual: Any, expected: Any) -> None:
        if isinstance(expected, bool):
            passed = actual is expected
        elif isinstance(expected, (int, float)):
            numeric = _finite_number(actual)
            passed = numeric is not None and numeric == float(expected)
        else:
            passed = actual == expected
        checks[name] = {
            "actual": actual,
            "operator": "==",
            "threshold": expected,
            "passed": passed,
        }

    def at_least(name: str, actual: Any, threshold: float) -> None:
        numeric = _finite_number(actual)
        checks[name] = {
            "actual": actual,
            "operator": ">=",
            "threshold": threshold,
            "passed": numeric is not None and numeric >= threshold,
        }

    def at_most(name: str, actual: Any, threshold: float) -> None:
        numeric = _finite_number(actual)
        checks[name] = {
            "actual": actual,
            "operator": "<=",
            "threshold": threshold,
            "passed": numeric is not None and numeric <= threshold,
        }

    def numeric_exact(name: str, actual: Any, expected: float) -> None:
        numeric = _finite_number(actual)
        checks[name] = {
            "actual": actual,
            "operator": "==",
            "threshold": expected,
            "passed": (
                numeric is not None
                and math.isclose(
                    numeric,
                    expected,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
            ),
        }

    exact(
        "stage_a_input_contract",
        _stage_a_assumption_verdict(assumptions),
        True,
    )
    exact("real_replay_performance_and_data_flow", replay.get("accepted"), True)
    exact(
        "replay_schema_with_strict_paper_semantics",
        replay.get("schema_version"),
        3,
    )
    replay_input_adapter = _object(replay.get("input_adapter"))
    exact(
        "replay_input_adapter_verified",
        replay_input_adapter.get("all_verified"),
        True,
    )
    exact(
        "replay_input_adapter_policy",
        replay_input_adapter.get("input_existence_probability_policy"),
        INPUT_EXISTENCE_PROBABILITY_POLICY,
    )
    exact(
        "replay_input_adapter_threshold_uint8",
        replay_input_adapter.get("minimum_existence_probability_uint8"),
        LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8,
    )
    exact(
        "replay_input_adapter_policy_covers_all_diagnostics",
        replay_input_adapter.get("policy_verified_frames"),
        replay_input_adapter.get("diagnostic_frames"),
    )
    exact(
        "replay_input_adapter_accounting_covers_all_diagnostics",
        replay_input_adapter.get("accounting_verified_frames"),
        replay_input_adapter.get("diagnostic_frames"),
    )
    at_least(
        "replay_input_adapter_diagnostic_frames",
        replay_input_adapter.get("diagnostic_frames"),
        1,
    )
    at_least(
        "replay_input_adapter_rejected_points",
        replay_input_adapter.get(
            "rejected_existence_probability_points_total"
        ),
        1,
    )
    exact(
        "replay_input_adapter_rejection_activated",
        replay_input_adapter.get("rejection_activated"),
        True,
    )
    exact(
        "strict_paper_semantics_verified",
        replay.get("paper_semantics", {}).get("all_verified"),
        True,
    )
    exact(
        "unique_highest_reflectance_collision_policy",
        replay.get("paper_semantics", {}).get("pixel_collision_policy"),
        "highest_reflectance_unique_return",
    )
    exact(
        "same_column_arithmetic_mean_hole_policy",
        replay.get("paper_semantics", {}).get("column_hole_fill_policy"),
        "nearest_same_column_non_empty_arithmetic_mean",
    )
    exact(
        "replay_does_not_claim_quality_ground_truth",
        replay.get("acceptance_scope", {}).get(
            "perception_quality_ground_truth_evaluated"
        ),
        False,
    )
    replay_paper_semantics = _object(replay.get("paper_semantics"))
    exact(
        "replay_input_adapter_covers_paper_diagnostic_cohort",
        replay_input_adapter.get("diagnostic_frames"),
        replay_paper_semantics.get("diagnostic_frames"),
    )
    exact(
        "replay_ground_pair_observability_policy",
        replay_paper_semantics.get("ground_pair_observability_policy"),
        "minimum_3d_connecting_vector_distance",
    )
    numeric_exact(
        "replay_ground_pair_distance_m",
        replay_paper_semantics.get("minimum_ground_pair_distance_m"),
        thresholds.ground_pair_guarded_distance_m,
    )
    at_least(
        "replay_ground_pair_observability_verified_frames",
        replay_paper_semantics.get("observability_verified_frames"),
        1,
    )
    exact(
        "replay_ground_pair_observability_covers_all_diagnostics",
        replay_paper_semantics.get("observability_verified_frames"),
        replay_paper_semantics.get("diagnostic_frames"),
    )
    at_least(
        "replay_observed_ground_pair_guard_activated",
        replay_paper_semantics.get(
            "observed_ground_pairs_below_minimum_distance_total"
        ),
        1,
    )
    at_most(
        "replay_ground_pair_guard_p95_fraction",
        replay_paper_semantics.get(
            "observed_ground_pair_guard_fraction_p95"
        ),
        thresholds.maximum_ground_pair_guard_p95_fraction,
    )
    at_most(
        "replay_ground_pair_guard_maximum_fraction",
        replay_paper_semantics.get(
            "observed_ground_pair_guard_fraction_maximum"
        ),
        thresholds.maximum_ground_pair_guard_fraction,
    )
    exact(
        "replay_ground_pair_zero_support_pixels",
        replay_paper_semantics.get(
            "ground_guard_zero_support_observed_pixels_total"
        ),
        thresholds.maximum_ground_pair_zero_support_pixels,
    )
    replay_vertical_cleanup = _object(
        replay.get("vertical_ground_cleanup")
    )
    exact(
        "replay_vertical_ground_cleanup_verified",
        replay_vertical_cleanup.get("all_verified"),
        True,
    )
    exact(
        "replay_vertical_ground_cleanup_policy",
        replay_vertical_cleanup.get("policy"),
        VERTICAL_GROUND_CLEANUP_POLICY,
    )
    exact(
        "replay_vertical_ground_cleanup_enabled",
        replay_vertical_cleanup.get("enabled"),
        True,
    )
    numeric_exact(
        "replay_vertical_ground_cleanup_minimum_span_m",
        replay_vertical_cleanup.get("minimum_vertical_span_m"),
        thresholds.vertical_cleanup_minimum_span_m,
    )
    exact(
        "replay_vertical_ground_cleanup_diagnostic_frames",
        replay_vertical_cleanup.get("diagnostic_frames"),
        replay_paper_semantics.get("diagnostic_frames"),
    )
    exact(
        "replay_vertical_ground_cleanup_policy_frames",
        replay_vertical_cleanup.get("policy_verified_frames"),
        replay_vertical_cleanup.get("diagnostic_frames"),
    )
    exact(
        "replay_vertical_ground_cleanup_accounting_frames",
        replay_vertical_cleanup.get("accounting_verified_frames"),
        replay_vertical_cleanup.get("diagnostic_frames"),
    )
    exact(
        "replay_vertical_ground_cleanup_cluster_accounting",
        _vertical_cleanup_totals_valid(replay_vertical_cleanup),
        True,
    )
    at_least(
        "replay_vertical_ground_cleanup_reclassified_clusters",
        replay_vertical_cleanup.get("reclassified_clusters_total"),
        thresholds.minimum_vertical_cleanup_reclassified_clusters,
    )
    exact(
        "replay_vertical_ground_cleanup_activated",
        replay_vertical_cleanup.get("activated"),
        True,
    )

    broad_source = _object(broad_replay.get("source_bag"))
    broad_data_flow = _object(broad_replay.get("data_flow"))
    broad_topics = _object(
        _object(broad_replay.get("topic_counts")).get(
            "all_recorded_topics"
        )
    )
    broad_semantics = _object(broad_replay.get("paper_semantics"))
    broad_input_adapter = _object(broad_replay.get("input_adapter"))
    broad_vertical_cleanup = _object(
        broad_replay.get("vertical_ground_cleanup")
    )
    exact(
        "broad_replay_schema",
        broad_replay.get("schema_version"),
        3,
    )
    exact(
        "broad_replay_accepted",
        broad_replay.get("accepted"),
        True,
    )
    exact(
        "broad_replay_failures_empty",
        broad_replay.get("failures"),
        [],
    )
    exact(
        "broad_replay_diagnostic_frames",
        broad_semantics.get("diagnostic_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_observability_frames",
        broad_semantics.get("observability_verified_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_accounting_frames",
        broad_semantics.get("accounting_verified_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_input_adapter_verified",
        broad_input_adapter.get("all_verified"),
        True,
    )
    exact(
        "broad_replay_input_adapter_policy",
        broad_input_adapter.get("input_existence_probability_policy"),
        INPUT_EXISTENCE_PROBABILITY_POLICY,
    )
    exact(
        "broad_replay_input_adapter_threshold_uint8",
        broad_input_adapter.get("minimum_existence_probability_uint8"),
        LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8,
    )
    exact(
        "broad_replay_input_adapter_diagnostic_frames",
        broad_input_adapter.get("diagnostic_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_input_adapter_policy_frames",
        broad_input_adapter.get("policy_verified_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_input_adapter_accounting_frames",
        broad_input_adapter.get("accounting_verified_frames"),
        thresholds.broad_replay_frames,
    )
    at_least(
        "broad_replay_input_adapter_rejected_points",
        broad_input_adapter.get(
            "rejected_existence_probability_points_total"
        ),
        1,
    )
    exact(
        "broad_replay_input_adapter_rejection_activated",
        broad_input_adapter.get("rejection_activated"),
        True,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_verified",
        broad_vertical_cleanup.get("all_verified"),
        True,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_policy",
        broad_vertical_cleanup.get("policy"),
        VERTICAL_GROUND_CLEANUP_POLICY,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_enabled",
        broad_vertical_cleanup.get("enabled"),
        True,
    )
    numeric_exact(
        "broad_replay_vertical_ground_cleanup_minimum_span_m",
        broad_vertical_cleanup.get("minimum_vertical_span_m"),
        thresholds.vertical_cleanup_minimum_span_m,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_diagnostic_frames",
        broad_vertical_cleanup.get("diagnostic_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_policy_frames",
        broad_vertical_cleanup.get("policy_verified_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_accounting_frames",
        broad_vertical_cleanup.get("accounting_verified_frames"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_cluster_accounting",
        _vertical_cleanup_totals_valid(broad_vertical_cleanup),
        True,
    )
    at_least(
        "broad_replay_vertical_ground_cleanup_reclassified_clusters",
        broad_vertical_cleanup.get("reclassified_clusters_total"),
        thresholds.minimum_vertical_cleanup_reclassified_clusters,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_activated",
        broad_vertical_cleanup.get("activated"),
        True,
    )
    exact(
        "broad_replay_processed_sets",
        broad_data_flow.get("processed_sets"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_diagnostic_messages",
        broad_data_flow.get("diagnostic_observations_deserialized"),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_clustered_clouds",
        broad_topics.get(
            "/lidar_detection/clustered_non_ground_points"
        ),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_diagnostic_topic_messages",
        broad_topics.get(
            "/lidar_detection/segmentation_diagnostics"
        ),
        thresholds.broad_replay_frames,
    )
    exact(
        "broad_replay_ground_pair_observability_policy",
        broad_semantics.get("ground_pair_observability_policy"),
        "minimum_3d_connecting_vector_distance",
    )
    numeric_exact(
        "broad_replay_ground_pair_distance_m",
        broad_semantics.get("minimum_ground_pair_distance_m"),
        thresholds.ground_pair_guarded_distance_m,
    )
    at_least(
        "broad_replay_ground_pair_guard_activated",
        broad_semantics.get(
            "observed_ground_pairs_below_minimum_distance_total"
        ),
        1,
    )
    at_most(
        "broad_replay_ground_pair_guard_p95_fraction",
        broad_semantics.get(
            "observed_ground_pair_guard_fraction_p95"
        ),
        thresholds.maximum_ground_pair_guard_p95_fraction,
    )
    at_most(
        "broad_replay_ground_pair_guard_maximum_fraction",
        broad_semantics.get(
            "observed_ground_pair_guard_fraction_maximum"
        ),
        thresholds.maximum_ground_pair_guard_fraction,
    )
    exact(
        "broad_replay_ground_pair_zero_support_pixels",
        broad_semantics.get(
            "ground_guard_zero_support_observed_pixels_total"
        ),
        thresholds.maximum_ground_pair_zero_support_pixels,
    )
    for field in (
        "processing_errors",
        "processing_queue_drops",
        "error_diagnostic_messages",
    ):
        exact(
            f"broad_replay_{field}",
            broad_data_flow.get(field),
            0,
        )
    exact(
        "broad_replay_source_path_present",
        _resolved_path(broad_source.get("path")) is not None,
        True,
    )

    ground_thresholds = _object(ground_pair_audit.get("thresholds"))
    ground_metrics = _object(ground_pair_audit.get("metrics"))
    ground_checks = _object(ground_pair_audit.get("checks"))
    ground_hashes = _object(
        ground_pair_audit.get("cloud_data_sequence_sha256")
    )
    zero_compatibility = _object(
        ground_pair_audit.get("zero_threshold_compatibility")
    )
    zero_hashes = _object(
        zero_compatibility.get("cloud_data_sequence_sha256")
    )

    exact(
        "ground_pair_audit_schema",
        ground_pair_audit.get("schema_version"),
        2,
    )
    exact(
        "ground_pair_audit_kind",
        ground_pair_audit.get("artifact_kind"),
        "stage_a_ground_pair_observability_ab",
    )
    exact(
        "ground_pair_audit_accepted",
        ground_pair_audit.get("accepted"),
        True,
    )
    exact(
        "ground_pair_audit_failures_empty",
        ground_pair_audit.get("failures"),
        [],
    )
    exact(
        "ground_pair_audit_paired_frames",
        ground_pair_audit.get("paired_frames"),
        thresholds.ground_pair_audit_frames,
    )
    exact(
        "ground_pair_same_semantic_stamp_cohort",
        ground_checks.get("same_semantic_stamp_cohort"),
        True,
    )
    first_stamp = ground_pair_audit.get("first_stamp_ns")
    last_stamp = ground_pair_audit.get("last_stamp_ns")
    exact(
        "ground_pair_audit_stamp_bounds_valid",
        (
            isinstance(first_stamp, int)
            and not isinstance(first_stamp, bool)
            and isinstance(last_stamp, int)
            and not isinstance(last_stamp, bool)
            and first_stamp < last_stamp
        ),
        True,
    )

    numeric_exact(
        "ground_pair_baseline_distance_m",
        ground_thresholds.get("baseline_distance_m"),
        thresholds.ground_pair_baseline_distance_m,
    )
    numeric_exact(
        "ground_pair_guarded_distance_m",
        ground_thresholds.get("guarded_distance_m"),
        thresholds.ground_pair_guarded_distance_m,
    )
    exact(
        "ground_pair_audit_minimum_frames",
        ground_thresholds.get("minimum_frames"),
        thresholds.ground_pair_audit_frames,
    )
    numeric_exact(
        "ground_pair_audit_guard_p95_gate",
        ground_thresholds.get("maximum_guard_p95_fraction"),
        thresholds.maximum_ground_pair_guard_p95_fraction,
    )
    numeric_exact(
        "ground_pair_audit_guard_maximum_gate",
        ground_thresholds.get("maximum_guard_fraction"),
        thresholds.maximum_ground_pair_guard_fraction,
    )
    numeric_exact(
        "ground_pair_audit_changed_xyz_p95_gate",
        ground_thresholds.get("maximum_changed_xyz_p95_fraction"),
        thresholds.maximum_ground_pair_changed_xyz_p95_fraction,
    )
    numeric_exact(
        "ground_pair_audit_changed_xyz_maximum_gate",
        ground_thresholds.get("maximum_changed_xyz_fraction"),
        thresholds.maximum_ground_pair_changed_xyz_fraction,
    )
    exact(
        "ground_pair_audit_zero_support_gate",
        ground_thresholds.get("maximum_zero_support_pixels"),
        thresholds.maximum_ground_pair_zero_support_pixels,
    )

    at_most(
        "ground_pair_guard_p95_fraction",
        ground_metrics.get("guard_fraction_p95"),
        thresholds.maximum_ground_pair_guard_p95_fraction,
    )
    at_most(
        "ground_pair_guard_maximum_fraction",
        ground_metrics.get("guard_fraction_maximum"),
        thresholds.maximum_ground_pair_guard_fraction,
    )
    at_most(
        "ground_pair_changed_xyz_p95_fraction",
        ground_metrics.get("changed_xyz_fraction_p95"),
        thresholds.maximum_ground_pair_changed_xyz_p95_fraction,
    )
    at_most(
        "ground_pair_changed_xyz_maximum_fraction",
        ground_metrics.get("changed_xyz_fraction_maximum"),
        thresholds.maximum_ground_pair_changed_xyz_fraction,
    )
    exact(
        "ground_pair_zero_support_pixels",
        ground_metrics.get("zero_support_pixels"),
        thresholds.maximum_ground_pair_zero_support_pixels,
    )
    per_sensor = _object(ground_metrics.get("per_sensor"))
    exact(
        "ground_pair_sensor_set",
        sorted(per_sensor),
        ["front", "left", "right"],
    )
    exact(
        "ground_pair_per_sensor_zero_support",
        {
            sensor: _finite_number(
                _object(per_sensor.get(sensor)).get(
                    "zero_support_pixels"
                )
            )
            for sensor in ("front", "left", "right")
        },
        {"front": 0.0, "left": 0.0, "right": 0.0},
    )
    at_least(
        "ground_pair_observability_guard_activated",
        sum(
            value
            for sensor in ("front", "left", "right")
            if (
                value := _finite_number(
                    _object(per_sensor.get(sensor)).get(
                        "observed_guarded_pairs"
                    )
                )
            )
            is not None
        ),
        1,
    )

    required_ground_checks = {
        "zero_threshold_bit_for_bit_compatibility",
        "same_semantic_stamp_cohort",
        "minimum_paired_frames",
        "guard_p95_fraction",
        "guard_maximum_fraction",
        "changed_xyz_p95_fraction",
        "changed_xyz_maximum_fraction",
        "zero_support_pixels",
        "diagnostic_contract",
    }
    exact(
        "ground_pair_required_checks_present_and_passed",
        sorted(
            name
            for name in required_ground_checks
            if ground_checks.get(name) is True
        ),
        sorted(required_ground_checks),
    )
    exact(
        "ground_pair_all_reported_checks_passed",
        bool(ground_checks)
        and all(value is True for value in ground_checks.values()),
        True,
    )

    exact(
        "ground_pair_zero_threshold_compatibility_accepted",
        zero_compatibility.get("accepted"),
        True,
    )
    exact(
        "ground_pair_zero_threshold_paired_frames",
        zero_compatibility.get("paired_frames"),
        thresholds.ground_pair_audit_frames,
    )
    exact(
        "ground_pair_zero_threshold_same_semantic_stamp_cohort",
        zero_compatibility.get("same_semantic_stamp_cohort"),
        True,
    )
    exact(
        "ground_pair_zero_threshold_bit_for_bit_cloud_data",
        zero_compatibility.get("bit_for_bit_cloud_data_identical"),
        True,
    )
    exact(
        "ground_pair_zero_threshold_mismatched_stamps_empty",
        zero_compatibility.get("mismatched_cloud_stamps"),
        [],
    )
    exact(
        "ground_pair_zero_threshold_failures_empty",
        zero_compatibility.get("failures"),
        [],
    )
    exact(
        "ground_pair_cloud_hashes_well_formed",
        {
            "baseline": _valid_sha256(ground_hashes.get("baseline")),
            "guarded": _valid_sha256(ground_hashes.get("guarded")),
            "reference": _valid_sha256(zero_hashes.get("reference")),
            "current": _valid_sha256(zero_hashes.get("current")),
        },
        {
            "baseline": True,
            "guarded": True,
            "reference": True,
            "current": True,
        },
    )
    exact(
        "ground_pair_zero_threshold_sequence_hashes_identical",
        zero_hashes.get("current"),
        zero_hashes.get("reference"),
    )
    exact(
        "ground_pair_ab_baseline_hash_matches_compatible_current",
        ground_hashes.get("baseline"),
        zero_hashes.get("current"),
    )

    method = normal_primary.get("method", {})
    exact(
        "normal_reference_not_human_ground_truth",
        method.get("is_human_labelled_ground_truth")
        if isinstance(method, dict)
        else None,
        False,
    )
    exact(
        "normal_reference_independent_of_prediction",
        method.get("uses_prediction_to_construct_reference")
        if isinstance(method, dict)
        else None,
        False,
    )
    ignored = method.get("ignored_prediction_fields", []) if isinstance(
        method, dict
    ) else []
    exact("normal_reference_ignores_cluster_label", "label" in ignored, True)

    overall, normal_frames = _normal_metrics(normal_primary)
    sensor_f1, sensor_count = _minimum_sensor_f1(normal_primary)
    at_least(
        "normal_evaluated_frames",
        normal_frames,
        thresholds.minimum_normal_frames,
    )
    at_least(
        "normal_reference_coverage",
        overall.get("coverage"),
        thresholds.minimum_normal_coverage,
    )
    at_least(
        "normal_non_ground_tpr",
        overall.get("tpr"),
        thresholds.minimum_non_ground_tpr,
    )
    at_least(
        "normal_non_ground_ppv",
        overall.get("ppv"),
        thresholds.minimum_non_ground_ppv,
    )
    at_least(
        "normal_non_ground_f1",
        overall.get("f1"),
        thresholds.minimum_non_ground_f1,
    )
    exact("normal_sensor_count", sensor_count, 3)
    at_least(
        "normal_minimum_sensor_f1",
        sensor_f1,
        thresholds.minimum_sensor_non_ground_f1,
    )

    at_least(
        "normal_sensitivity_report_count",
        len(normal_sensitivity),
        thresholds.minimum_sensitivity_reports,
    )
    sensitivity_f1: list[float] = []
    sensitivity_frames: list[int] = []
    sensitivity_sources: list[Any] = []
    sensitivity_parameter_sets: list[str] = []
    sensitivity_worst: dict[str, float | None] = {
        "coverage": None,
        "tpr": None,
        "ppv": None,
        "f1": None,
        "sensor_f1": None,
    }
    for report in normal_sensitivity:
        metrics, frames = _normal_metrics(report)
        sensitivity_frames.append(frames)
        source_bag = report.get("source_bag", {})
        sensitivity_sources.append(
            source_bag.get("path") if isinstance(source_bag, dict) else None
        )
        parameters = report.get("parameters")
        if isinstance(parameters, dict):
            sensitivity_parameter_sets.append(
                json.dumps(parameters, sort_keys=True, separators=(",", ":"))
            )
        minimum_sensor, _ = _minimum_sensor_f1(report)
        for key in ("coverage", "tpr", "ppv", "f1"):
            value = _finite_number(metrics.get(key))
            if value is not None:
                current = sensitivity_worst[key]
                sensitivity_worst[key] = (
                    value if current is None else min(current, value)
                )
        if minimum_sensor is not None:
            current = sensitivity_worst["sensor_f1"]
            sensitivity_worst["sensor_f1"] = (
                minimum_sensor
                if current is None
                else min(current, minimum_sensor)
            )
        f1 = _finite_number(metrics.get("f1"))
        if f1 is not None:
            sensitivity_f1.append(f1)

    primary_source = normal_primary.get("source_bag", {})
    primary_source_path = (
        primary_source.get("path") if isinstance(primary_source, dict) else None
    )
    resolved_broad_source = _resolved_path(broad_source.get("path"))
    exact(
        "normal_sensitivity_same_source_bag",
        bool(normal_sensitivity)
        and primary_source_path is not None
        and all(path == primary_source_path for path in sensitivity_sources),
        True,
    )
    exact(
        "normal_primary_matches_broad_replay_source",
        _resolved_path(primary_source_path),
        resolved_broad_source,
    )
    exact(
        "normal_sensitivity_matches_broad_replay_source",
        sorted(
            path
            for source in sensitivity_sources
            if (path := _resolved_path(source)) is not None
        ),
        [resolved_broad_source] * len(normal_sensitivity),
    )
    exact(
        "normal_sensitivity_unique_parameter_sets",
        len(set(sensitivity_parameter_sets)),
        len(normal_sensitivity),
    )
    at_least(
        "normal_sensitivity_minimum_frames",
        min(sensitivity_frames) if sensitivity_frames else None,
        thresholds.minimum_normal_frames,
    )
    at_least(
        "sensitivity_worst_coverage",
        sensitivity_worst["coverage"],
        thresholds.minimum_normal_coverage,
    )
    at_least(
        "sensitivity_worst_tpr",
        sensitivity_worst["tpr"],
        thresholds.minimum_non_ground_tpr,
    )
    at_least(
        "sensitivity_worst_ppv",
        sensitivity_worst["ppv"],
        thresholds.minimum_non_ground_ppv,
    )
    at_least(
        "sensitivity_worst_f1",
        sensitivity_worst["f1"],
        thresholds.minimum_non_ground_f1,
    )
    at_least(
        "sensitivity_worst_sensor_f1",
        sensitivity_worst["sensor_f1"],
        thresholds.minimum_sensor_non_ground_f1,
    )
    f1_span = (
        max(sensitivity_f1) - min(sensitivity_f1)
        if len(sensitivity_f1) == len(normal_sensitivity)
        and sensitivity_f1
        else None
    )
    at_most(
        "sensitivity_f1_span",
        f1_span,
        thresholds.maximum_sensitivity_f1_span,
    )

    exact(
        "opponent_pose_proxy_not_point_ground_truth",
        opponent.get("proxy_not_point_ground_truth"),
        True,
    )
    exact(
        "opponent_paper_aligned_acceptance",
        opponent.get("acceptance", {}).get("passed"),
        True,
    )
    opponent_acceptance = opponent.get("acceptance", {})
    opponent_checks = (
        opponent_acceptance.get("checks", {})
        if isinstance(opponent_acceptance, dict)
        else {}
    )
    required_opponent_checks = {
        "reference_alignment_fraction",
        "usable_frames",
        "median_non_ground_coverage",
        "p90_significant_vehicle_clusters",
        "maximum_dominant_extent_x_m",
        "maximum_dominant_extent_y_m",
        "maximum_dominant_outside_fraction",
        "probable_mix_frames",
    }
    exact(
        "opponent_required_hard_checks_present",
        sorted(
            name
            for name in required_opponent_checks
            if isinstance(opponent_checks.get(name), dict)
            and opponent_checks[name].get("passed") is True
        ),
        sorted(required_opponent_checks),
    )
    opponent_aggregate = opponent.get("aggregate", {})
    opponent_thresholds = opponent.get("configuration", {}).get(
        "thresholds", {}
    )
    at_least(
        "opponent_total_stage_a_frames",
        opponent_aggregate.get("total_stage_a_frames"),
        thresholds.minimum_opponent_frames,
    )
    at_least(
        "opponent_usable_frames",
        opponent_aggregate.get("usable_frames"),
        thresholds.minimum_opponent_usable_frames,
    )
    at_least(
        "opponent_minimum_roi_points",
        opponent_thresholds.get("minimum_roi_points"),
        thresholds.minimum_opponent_roi_points,
    )
    exact(
        "opponent_maximum_probable_mix_frames",
        opponent_thresholds.get("maximum_probable_mix_frames"),
        0,
    )
    opponent_inputs = _object(opponent.get("inputs"))
    exact(
        "opponent_matches_broad_replay_source",
        _resolved_path(opponent_inputs.get("stage_a_bag")),
        resolved_broad_source,
    )

    failures = [
        (
            f"{name}: expected {check['operator']} {check['threshold']}, "
            f"observed {check['actual']}"
        )
        for name, check in checks.items()
        if not check["passed"]
    ]
    return {
        "schema_version": 2,
        "stage": "A - Point Cloud Segmentation",
        "accepted": not failures,
        "evidence_scope": {
            "human_labelled_ground_truth_available": False,
            "normal_knn_is_automated_geometric_proxy": True,
            "opponent_pose_is_transponder_derived_proxy": True,
            "laguna_vertical_ground_cleanup_is_dataset_adapter": True,
            "ground_pair_observability_is_same_cohort_ab_audit": True,
            "zero_threshold_output_is_bit_for_bit_reference_checked": True,
            "map_required_for_stage_a": False,
        },
        "thresholds": asdict(thresholds),
        "checks": checks,
        "normal_sensitivity_summary": {
            "worst_metrics": sensitivity_worst,
            "f1_minimum": min(sensitivity_f1) if sensitivity_f1 else None,
            "f1_maximum": max(sensitivity_f1) if sensitivity_f1 else None,
            "f1_span": f1_span,
        },
        "failures": failures,
    }


def argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Combine fail-closed Stage A Laguna acceptance reports."
    )
    parser.add_argument("--assumptions", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--broad-replay", type=Path, required=True)
    parser.add_argument("--normal-primary", type=Path, required=True)
    parser.add_argument(
        "--normal-sensitivity",
        type=Path,
        action="append",
        default=[],
        help="repeat for every frozen normal/PCA/KNN sensitivity report",
    )
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--ground-pair-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser


def _report_paths(arguments: argparse.Namespace) -> Iterable[Path]:
    yield arguments.assumptions
    yield arguments.replay
    yield arguments.broad_replay
    yield arguments.normal_primary
    yield from arguments.normal_sensitivity
    yield arguments.opponent
    yield arguments.ground_pair_audit


def main(argv: Sequence[str] | None = None) -> int:
    """Run the combined assessment and return its documented exit code."""

    arguments = argument_parser().parse_args(argv)
    try:
        paths = list(_report_paths(arguments))
        loaded = {path: load_report(path) for path in paths}
        result = assess(
            loaded[arguments.assumptions],
            loaded[arguments.replay],
            loaded[arguments.broad_replay],
            loaded[arguments.normal_primary],
            [loaded[path] for path in arguments.normal_sensitivity],
            loaded[arguments.opponent],
            loaded[arguments.ground_pair_audit],
        )
        result["inputs"] = [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in paths
        ]
        rendered = json.dumps(result, indent=2, sort_keys=True)
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if result["accepted"] else 2
    except (OSError, TypeError, ValueError) as error:
        print(f"Stage A acceptance error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
