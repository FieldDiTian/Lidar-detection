#!/usr/bin/env python3
"""Combine the independent Stage A acceptance evidence.

This script deliberately keeps four different claims separate:

* the Laguna input/extrinsic contract;
* real-replay data flow and latency;
* two automated quality proxies.
* the same-cohort ground-pair observability A/B audit, including a
  bit-for-bit threshold-zero repeatability run.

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
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml


INPUT_EXISTENCE_PROBABILITY_POLICY = (
    "sdk_existence_probability_minimum_uint8"
)
LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8 = 128
VERTICAL_GROUND_CLEANUP_POLICY = (
    "post_merge_thin_cluster_low_or_under_supported_reclassify_ground"
)
LAGUNA_MINIMUM_VERTICAL_SPAN_M = 0.03
LAGUNA_MAXIMUM_GROUND_HEIGHT_M = 0.40
LAGUNA_MINIMUM_ELEVATED_CLUSTER_POINTS = 3
STAGE_A_SUMMARY_SCHEMA_VERSION = 4
SINGLE_DATASET_ACCEPTANCE_SCHEMA_VERSION = 3
CROSS_DATASET_ACCEPTANCE_SCHEMA_VERSION = 4
ACCEPTANCE_MANIFEST_SCHEMA_VERSION = 3
ACCEPTANCE_MANIFEST_ARTIFACT_KIND = (
    "stage_a_laguna_cross_dataset_acceptance_manifest"
)
ACCEPTANCE_COHORT_VERSION = "laguna_jul26_run2_run1_v1"
ACCEPTANCE_DATASET_IDS = frozenset(
    {"laguna_jul26_run2", "laguna_jul26_run1"}
)
EXPECTED_PERCEPTION_WS_DECODER_PATH = Path(
    "/home/roar/Documents/perception-ws/src/pcap/src/decoders/"
    "luminar_iris_decoder.cpp"
)
EXPECTED_PERCEPTION_WS_DECODER_SHA256 = (
    "c6e814760bcdf8c6c190e36b7252db29"
    "a9f540e60456b9ed42ef60a69dff5666"
)
EXPECTED_DECODE_CONFIG_PATHS = {
    "laguna_jul26_run2": Path(
        "/home/roar/Documents/Lidar-detection/config/"
        "laguna_jul26_chasing_run2_3lidar_full.yaml"
    ),
    "laguna_jul26_run1": Path(
        "/home/roar/Documents/perception-ws/config/laguna/"
        "decode_ls_jul_26_lidar.yaml"
    ),
}
EXPECTED_AV24_URDF_PATH = Path(
    "/home/roar/Documents/race_common/src/external/common/"
    "race_metadata/urdf/iac_car/av24.urdf"
)
CAPTURE_REPORT_SCHEMA_VERSION = 1
CAPTURE_REPORT_ARTIFACT_KIND = "stage_b_window_replay_capture_report"
# These values are the formal timing constants in run_stage_b_windows.py.
# The runner source itself is hash-bound by the acceptance manifest; keeping
# the values explicit here makes the assessor independently recompute the
# capture rather than trusting timing fields copied into the capture report.
RUNNER_RAW_PREFILL_S = 12.800412
RUNNER_PREFILL_CLOCK_HEADROOM_S = 0.125
RUNNER_RAW_POSTROLL_S = 2.199588
RUNNER_MINIMUM_PAIR_OVERLAP_FRACTION = 0.90
RUNNER_RAW_TOPIC_TYPES = {
    "/localization/global/odom": "nav_msgs/msg/Odometry",
    "/bmp/actual_path": "nav_msgs/msg/Path",
    "/bmp/left_boundary": "nav_msgs/msg/Path",
    "/bmp/right_boundary": "nav_msgs/msg/Path",
}
GROUND_PAIR_TEMPORAL_CONTRACT = {
    "name": "scan-end-offset-v1",
    "cluster_point_step": 20,
    "cluster_fields": [
        ["x", 0, 7, 1],
        ["y", 4, 7, 1],
        ["z", 8, 7, 1],
        ["label", 12, 5, 1],
        ["relative_time_s", 16, 7, 1],
    ],
    "frame_header_reference": "scan_end",
}
NGRIR_OBSERVED_RECOVERY_POLICY = (
    "original_observed_return_supported_by_original_non_ground_"
    "same_final_bfs_label"
)
NGRIR_OBSERVED_RECOVERY_MAX_RANGE_DELTA_M = 5.0
NGRIR_OBSERVED_RECOVERY_MAX_SAME_LABEL_3D_DISTANCE_M = 1.0
REQUIRED_TOOLING_PATHS = {
    "acceptance_assessor": "scripts/assess_stage_a_acceptance.py",
    "acceptance_manifest_builder": (
        "scripts/build_stage_a_acceptance_manifest.py"
    ),
    "assumption_auditor": "scripts/audit_laguna_assumptions.py",
    "ground_pair_auditor": "scripts/audit_stage_a_ground_pair_guard.py",
    "window_runner": "scripts/run_stage_b_windows.py",
    "replay_summarizer": "scripts/summarize_stage_a_replay.py",
    "normal_evaluator": "scripts/evaluate_stage_a_normal_knn.py",
    "opponent_evaluator": "scripts/evaluate_stage_a_opponent_proxy.py",
}
LIDAR_TOPICS = {
    "front": "/luminar_front/points",
    "left": "/luminar_left/points",
    "right": "/luminar_right/points",
}
POINTCLOUD_TYPE = "sensor_msgs/msg/PointCloud2"
LIDAR_FRAMES = {sensor: f"luminar_{sensor}" for sensor in LIDAR_TOPICS}
ASSUMPTION_REQUIRED_FIELDS = frozenset(
    {
        "x",
        "y",
        "z",
        "reflectance",
        "line_index",
        "sensor_id",
        "timestamp",
        "existence_probability_percent",
    }
)
NORMAL_EXECUTION_PARAMETERS = frozenset({"query_workers", "query_batch_size"})
NORMAL_DEFAULT_SEMANTIC_PARAMETERS = {
    "minimum_geometry_range_m": 2.0,
    "maximum_geometry_range_m": 120.0,
    "normal_neighbors": 24,
    "normal_max_radius_m": 2.5,
    "maximum_surface_variation": 0.08,
    "minimum_middle_eigenvalue_ratio": 0.01,
    "ground_minimum_abs_normal_z": 0.90,
    "ground_maximum_abs_normal_xy_component": 0.35,
    "non_ground_maximum_abs_normal_z": 0.70,
    "non_ground_minimum_abs_normal_xy_component": 0.55,
    "knn_neighbors": 11,
    "knn_minimum_neighbors": 5,
    "knn_max_radius_m": 3.0,
    "knn_minimum_vote_fraction": 0.67,
    "range_edges_m": [0.0, 15.0, 30.0, 50.0, 70.0, 90.0, 120.0],
}
NORMAL_SENSITIVITY_SEMANTIC_PARAMETERS = {
    "default": dict(NORMAL_DEFAULT_SEMANTIC_PARAMETERS),
    "looser": {
        **NORMAL_DEFAULT_SEMANTIC_PARAMETERS,
        "ground_minimum_abs_normal_z": 0.85,
        "ground_maximum_abs_normal_xy_component": 0.45,
        "non_ground_maximum_abs_normal_z": 0.80,
        "non_ground_minimum_abs_normal_xy_component": 0.50,
    },
    "strict": {
        **NORMAL_DEFAULT_SEMANTIC_PARAMETERS,
        "ground_minimum_abs_normal_z": 0.95,
        "ground_maximum_abs_normal_xy_component": 0.25,
        "non_ground_maximum_abs_normal_z": 0.50,
        "non_ground_minimum_abs_normal_xy_component": 0.75,
    },
    "n16_r2": {
        **NORMAL_DEFAULT_SEMANTIC_PARAMETERS,
        "normal_neighbors": 16,
        "normal_max_radius_m": 2.0,
    },
    "n32_r3": {
        **NORMAL_DEFAULT_SEMANTIC_PARAMETERS,
        "normal_neighbors": 32,
        "normal_max_radius_m": 3.0,
    },
}
OPPONENT_PROXY_SCHEMA_VERSION = 2
OPPONENT_REFERENCE_ALIGNED_FRAME_DEFINITION = (
    "scan_end_ego_pose_and_all_points_capture_time_target_aligned"
)
OPPONENT_TARGET_REFERENCE_USAGE = (
    "offline_evaluation_only_never_runtime_perception_input"
)
OPPONENT_POINT_COUNT_FIELDS = (
    "total_points",
    "valid_relative_time_points",
    "invalid_relative_time_points",
    "non_finite_relative_time_points",
    "future_relative_time_points",
    "too_old_relative_time_points",
    "timestamp_overflow_points",
    "target_reference_aligned_points",
    "target_reference_rejected_points",
    "target_no_samples_points",
    "target_unbracketed_points",
    "target_bracket_gap_points",
    "target_non_positive_bracket_points",
    "target_invalid_pose_points",
    "ego_reference_unavailable_points",
)
OPPONENT_POINT_TIME_ALIGNMENT_FIELDS = frozenset(
    set(OPPONENT_POINT_COUNT_FIELDS)
    | {
        "target_reference_alignment_fraction_all_points",
        "target_reference_alignment_fraction_valid_timestamps",
        "maximum_accepted_target_bracket_gap_s",
        "minimum_relative_time_s",
        "maximum_relative_time_s",
    }
)
OPPONENT_GEOMETRY_FIELDS = frozenset(
    {"total_points", "finite_xyz_points", "non_finite_xyz_points"}
)
OPPONENT_EXPECTED_PRISM = {
    "longitudinal_min_m": -1.0,
    "longitudinal_max_m": 5.5,
    "half_width_m": 1.5,
    "minimum_z_m": -0.3,
    "maximum_z_m": 3.0,
    "inflation_longitudinal_m": 1.0,
    "inflation_lateral_m": 1.0,
    "inflation_vertical_m": 0.7,
}
OPPONENT_EXPECTED_THRESHOLDS = {
    "reference_max_bracket_gap_s": 0.25,
    "minimum_usable_frames": 10,
    "minimum_reference_alignment_fraction": 0.50,
    "minimum_roi_points": 100,
    "minimum_non_ground_roi_points": 10,
    "significant_cluster_minimum_points": 5,
    "significant_cluster_minimum_share": 0.05,
    "minimum_median_non_ground_coverage": 0.50,
    "maximum_p90_significant_vehicle_clusters": 3.0,
    "maximum_dominant_extent_x_m": 8.0,
    "maximum_dominant_extent_y_m": 4.0,
    "maximum_dominant_outside_fraction": 0.10,
    "maximum_probable_mix_frames": 0,
}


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
    replay_frames_per_dataset: int = 600
    visualization_frames_per_dataset: int = 120
    windows_per_dataset: int = 5
    frames_per_window: int = 120
    window_duration_s: float = 12.0
    maximum_ngrir_observed_recovery_range_delta_m: float = 5.0
    maximum_ngrir_observed_recovery_same_label_3d_distance_m: float = 5.0
    ground_pair_audit_frames: int = 40
    ground_pair_baseline_distance_m: float = 0.0
    ground_pair_guarded_distance_m: float = 0.005
    maximum_ground_pair_guard_p95_fraction: float = 0.01
    maximum_ground_pair_guard_fraction: float = 0.02
    maximum_ground_pair_changed_xyz_p95_fraction: float = 0.01
    maximum_ground_pair_changed_xyz_fraction: float = 0.02
    maximum_ground_pair_zero_support_pixels: int = 0
    minimum_vertical_cleanup_reclassified_clusters: int = 1
    maximum_vertical_cleanup_minimum_span_m: float = (
        LAGUNA_MINIMUM_VERTICAL_SPAN_M
    )
    expected_vertical_cleanup_maximum_ground_height_m: float = (
        LAGUNA_MAXIMUM_GROUND_HEIGHT_M
    )
    expected_vertical_cleanup_minimum_elevated_cluster_points: int = (
        LAGUNA_MINIMUM_ELEVATED_CLUSTER_POINTS
    )


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _finite_number_or_text(value: Any) -> float | None:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    return _finite_number(value)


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


def _non_negative_integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _point_time_alignment_consistent(report: dict[str, Any]) -> bool:
    counts = {
        name: _non_negative_integer(report.get(name))
        for name in OPPONENT_POINT_COUNT_FIELDS
    }
    if any(value is None for value in counts.values()):
        return False
    total = counts["total_points"]
    valid = counts["valid_relative_time_points"]
    invalid = counts["invalid_relative_time_points"]
    aligned = counts["target_reference_aligned_points"]
    rejected = counts["target_reference_rejected_points"]
    assert total is not None
    assert valid is not None
    assert invalid is not None
    assert aligned is not None
    assert rejected is not None
    invalid_reasons = sum(
        int(counts[name] or 0)
        for name in (
            "non_finite_relative_time_points",
            "future_relative_time_points",
            "too_old_relative_time_points",
            "timestamp_overflow_points",
        )
    )
    target_rejection_reasons = sum(
        int(counts[name] or 0)
        for name in (
            "target_no_samples_points",
            "target_unbracketed_points",
            "target_bracket_gap_points",
            "target_non_positive_bracket_points",
            "target_invalid_pose_points",
            "ego_reference_unavailable_points",
        )
    )
    if (
        total <= 0
        or valid + invalid != total
        or aligned + rejected != valid
        or invalid_reasons != invalid
        or target_rejection_reasons != rejected
    ):
        return False

    fraction_all = _finite_number(
        report.get("target_reference_alignment_fraction_all_points")
    )
    fraction_valid = _finite_number(
        report.get(
            "target_reference_alignment_fraction_valid_timestamps"
        )
    )
    if fraction_all is None or fraction_valid is None or valid <= 0:
        return False
    return (
        0.0 <= fraction_all <= 1.0
        and 0.0 <= fraction_valid <= 1.0
        and math.isclose(
            fraction_all,
            aligned / total,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and math.isclose(
            fraction_valid,
            aligned / valid,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    )


def _geometry_consistent(report: dict[str, Any]) -> bool:
    total = _non_negative_integer(report.get("total_points"))
    finite = _non_negative_integer(report.get("finite_xyz_points"))
    non_finite = _non_negative_integer(report.get("non_finite_xyz_points"))
    return (
        total is not None
        and total > 0
        and finite is not None
        and non_finite is not None
        and finite + non_finite == total
    )


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _opponent_frame_aggregate(frames: Any) -> dict[str, Any] | None:
    """Validate schema-v2 frames and independently derive their aggregate."""

    if not isinstance(frames, list) or not frames:
        return None

    stamps: list[int] = []
    point_totals: Counter[str] = Counter()
    geometry_totals: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()
    accepted_gaps: list[float] = []
    relative_minima: list[float] = []
    relative_maxima: list[float] = []
    coverages: list[float] = []
    dominant_shares: list[float] = []
    significant_counts: list[float] = []
    extents_x: list[float] = []
    extents_y: list[float] = []
    outside_fractions: list[float] = []
    reference_aligned_frames = 0
    usable_frames = 0
    probable_mix_frames = 0

    maximum_capture_span_s = 0.120
    maximum_bracket_gap_s = float(
        OPPONENT_EXPECTED_THRESHOLDS["reference_max_bracket_gap_s"]
    )
    minimum_roi_points = int(
        OPPONENT_EXPECTED_THRESHOLDS["minimum_roi_points"]
    )
    minimum_non_ground_roi_points = int(
        OPPONENT_EXPECTED_THRESHOLDS["minimum_non_ground_roi_points"]
    )
    significant_minimum_points = int(
        OPPONENT_EXPECTED_THRESHOLDS["significant_cluster_minimum_points"]
    )
    significant_minimum_share = float(
        OPPONENT_EXPECTED_THRESHOLDS["significant_cluster_minimum_share"]
    )

    def validate_metrics(
        raw_metrics: Any,
        point_time: dict[str, Any],
        geometry: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not isinstance(raw_metrics, dict):
            return None
        integer_fields = (
            "eligible_points",
            "excluded_target_unaligned_points",
            "roi_points",
            "non_ground_roi_points",
            "significant_vehicle_cluster_count",
            "dominant_roi_points",
            "dominant_cluster_total_points",
        )
        integers = {
            name: _non_negative_integer(raw_metrics.get(name))
            for name in integer_fields
        }
        if any(value is None for value in integers.values()):
            return None
        total = int(point_time["total_points"])
        aligned = int(point_time["target_reference_aligned_points"])
        eligible = int(integers["eligible_points"] or 0)
        excluded = int(integers["excluded_target_unaligned_points"] or 0)
        roi = int(integers["roi_points"] or 0)
        non_ground = int(integers["non_ground_roi_points"] or 0)
        if (
            eligible != aligned
            or excluded != total - aligned
            or eligible > int(geometry["finite_xyz_points"])
            or roi > eligible
            or non_ground > roi
        ):
            return None
        coverage = _finite_number(raw_metrics.get("non_ground_coverage"))
        expected_coverage = non_ground / roi if roi else None
        if expected_coverage is None:
            if raw_metrics.get("non_ground_coverage") is not None:
                return None
        elif coverage is None or not math.isclose(
            coverage,
            expected_coverage,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            return None
        if not isinstance(raw_metrics.get("probable_mix"), bool):
            return None
        reasons = raw_metrics.get("probable_mix_reasons")
        if not isinstance(reasons, list) or not all(
            isinstance(reason, str) for reason in reasons
        ):
            return None
        metric_usable = raw_metrics.get("usable")
        if not isinstance(metric_usable, bool):
            return None
        if not metric_usable:
            expected_reason = (
                "insufficient_roi_points"
                if roi < minimum_roi_points
                else "insufficient_non_ground_roi_points"
                if non_ground < minimum_non_ground_roi_points
                else None
            )
            if (
                expected_reason is None
                or raw_metrics.get("unusable_reason") != expected_reason
                or int(integers["significant_vehicle_cluster_count"] or 0) != 0
                or raw_metrics.get("significant_cluster_point_threshold")
                is not None
                or raw_metrics.get("dominant_label") is not None
                or int(integers["dominant_roi_points"] or 0) != 0
                or raw_metrics.get("dominant_share") is not None
                or int(integers["dominant_cluster_total_points"] or 0) != 0
                or raw_metrics.get("dominant_cluster_extent_x_m") is not None
                or raw_metrics.get("dominant_cluster_extent_y_m") is not None
                or raw_metrics.get(
                    "dominant_cluster_outside_inflated_prism_fraction"
                )
                is not None
                or raw_metrics.get("probable_mix") is not False
                or reasons != []
            ):
                return None
            return raw_metrics

        if (
            roi < minimum_roi_points
            or non_ground < minimum_non_ground_roi_points
            or raw_metrics.get("unusable_reason") is not None
        ):
            return None
        significant_threshold = _non_negative_integer(
            raw_metrics.get("significant_cluster_point_threshold")
        )
        expected_significant_threshold = max(
            significant_minimum_points,
            int(math.ceil(significant_minimum_share * non_ground)),
        )
        significant_count = int(
            integers["significant_vehicle_cluster_count"] or 0
        )
        dominant_label = _non_negative_integer(
            raw_metrics.get("dominant_label")
        )
        dominant_roi = int(integers["dominant_roi_points"] or 0)
        dominant_total = int(
            integers["dominant_cluster_total_points"] or 0
        )
        dominant_share = _finite_number(raw_metrics.get("dominant_share"))
        extent_x = _finite_number(
            raw_metrics.get("dominant_cluster_extent_x_m")
        )
        extent_y = _finite_number(
            raw_metrics.get("dominant_cluster_extent_y_m")
        )
        outside = _finite_number(
            raw_metrics.get(
                "dominant_cluster_outside_inflated_prism_fraction"
            )
        )
        if (
            significant_threshold != expected_significant_threshold
            or significant_count <= 0
            or significant_count
            > non_ground // expected_significant_threshold
            or dominant_label is None
            or dominant_roi <= 0
            or dominant_roi > non_ground
            or dominant_total < dominant_roi
            or dominant_total > eligible
            or dominant_share is None
            or not math.isclose(
                dominant_share,
                dominant_roi / non_ground,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            or extent_x is None
            or extent_x < 0.0
            or extent_y is None
            or extent_y < 0.0
            or outside is None
            or not 0.0 <= outside <= 1.0
        ):
            return None
        expected_reasons = []
        if extent_x > float(
            OPPONENT_EXPECTED_THRESHOLDS["maximum_dominant_extent_x_m"]
        ):
            expected_reasons.append("dominant_extent_x")
        if extent_y > float(
            OPPONENT_EXPECTED_THRESHOLDS["maximum_dominant_extent_y_m"]
        ):
            expected_reasons.append("dominant_extent_y")
        if outside > float(
            OPPONENT_EXPECTED_THRESHOLDS[
                "maximum_dominant_outside_fraction"
            ]
        ):
            expected_reasons.append("dominant_outside_fraction")
        if reasons != expected_reasons or metric_usable is not True:
            return None
        if raw_metrics.get("probable_mix") != bool(expected_reasons):
            return None
        return raw_metrics

    for frame in frames:
        if not isinstance(frame, dict):
            return None
        stamp_ns = _non_negative_integer(frame.get("stamp_ns"))
        stamp_s = _finite_number(frame.get("stamp_s"))
        if (
            stamp_ns is None
            or stamp_s is None
            or not math.isclose(
                stamp_s,
                stamp_ns / 1.0e9,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            or frame.get("frame_id") != "base_link"
        ):
            return None
        stamps.append(stamp_ns)

        point_time = _object(frame.get("point_time_alignment"))
        geometry = _object(frame.get("geometry"))
        if (
            set(OPPONENT_POINT_TIME_ALIGNMENT_FIELDS) - set(point_time)
            or not _point_time_alignment_consistent(point_time)
            or set(OPPONENT_GEOMETRY_FIELDS) - set(geometry)
            or not _geometry_consistent(geometry)
            or geometry.get("total_points") != point_time.get("total_points")
        ):
            return None

        for field_name in OPPONENT_POINT_COUNT_FIELDS:
            point_totals[field_name] += int(point_time[field_name])
        for field_name in OPPONENT_GEOMETRY_FIELDS:
            geometry_totals[field_name] += int(geometry[field_name])

        accepted_gap = point_time.get("maximum_accepted_target_bracket_gap_s")
        if accepted_gap is not None:
            accepted_gap_number = _finite_number(accepted_gap)
            if (
                accepted_gap_number is None
                or accepted_gap_number < 0.0
                or accepted_gap_number > maximum_bracket_gap_s
            ):
                return None
            accepted_gaps.append(accepted_gap_number)
        minimum_relative = point_time.get("minimum_relative_time_s")
        maximum_relative = point_time.get("maximum_relative_time_s")
        if (minimum_relative is None) != (maximum_relative is None):
            return None
        if minimum_relative is not None:
            minimum_number = _finite_number(minimum_relative)
            maximum_number = _finite_number(maximum_relative)
            if (
                minimum_number is None
                or maximum_number is None
                or minimum_number > maximum_number
                or minimum_number < -maximum_capture_span_s
                or maximum_number > 0.0
            ):
                return None
            relative_minima.append(minimum_number)
            relative_maxima.append(maximum_number)

        total = int(point_time["total_points"])
        completely_aligned = (
            int(point_time["valid_relative_time_points"]) == total
            and int(point_time["invalid_relative_time_points"]) == 0
            and int(point_time["target_reference_aligned_points"]) == total
            and int(point_time["target_reference_rejected_points"]) == 0
            and int(point_time["ego_reference_unavailable_points"]) == 0
        )
        reference_aligned_frames += int(completely_aligned)

        usable = frame.get("usable")
        metrics = frame.get("metrics")
        rejection_reason = frame.get("rejection_reason")
        if not isinstance(usable, bool):
            return None
        validated_metrics = (
            validate_metrics(metrics, point_time, geometry)
            if metrics is not None
            else None
        )
        if metrics is not None and validated_metrics is None:
            return None
        if usable:
            if (
                not completely_aligned
                or int(geometry["non_finite_xyz_points"]) != 0
                or validated_metrics is None
                or validated_metrics.get("usable") is not True
                or rejection_reason is not None
            ):
                return None
            coverage = _finite_number(
                validated_metrics.get("non_ground_coverage")
            )
            dominant_share = _finite_number(
                validated_metrics.get("dominant_share")
            )
            significant = _non_negative_integer(
                validated_metrics.get("significant_vehicle_cluster_count")
            )
            extent_x = _finite_number(
                validated_metrics.get("dominant_cluster_extent_x_m")
            )
            extent_y = _finite_number(
                validated_metrics.get("dominant_cluster_extent_y_m")
            )
            outside = _finite_number(
                validated_metrics.get(
                    "dominant_cluster_outside_inflated_prism_fraction"
                )
            )
            probable_mix = validated_metrics.get("probable_mix")
            if (
                coverage is None
                or not 0.0 <= coverage <= 1.0
                or dominant_share is None
                or not 0.0 <= dominant_share <= 1.0
                or significant is None
                or extent_x is None
                or extent_x < 0.0
                or extent_y is None
                or extent_y < 0.0
                or outside is None
                or not 0.0 <= outside <= 1.0
                or not isinstance(probable_mix, bool)
            ):
                return None
            usable_frames += 1
            probable_mix_frames += int(probable_mix)
            coverages.append(coverage)
            dominant_shares.append(dominant_share)
            significant_counts.append(float(significant))
            extents_x.append(extent_x)
            extents_y.append(extent_y)
            outside_fractions.append(outside)
        else:
            if not isinstance(rejection_reason, str) or not rejection_reason:
                return None
            rejection_counts[rejection_reason] += 1
            if metrics is None:
                if (
                    completely_aligned
                    and int(geometry["non_finite_xyz_points"]) == 0
                ):
                    return None
            elif (
                validated_metrics is None
                or validated_metrics.get("usable") is not False
                or not completely_aligned
                or int(geometry["non_finite_xyz_points"]) != 0
                or rejection_reason
                != validated_metrics.get("unusable_reason")
            ):
                return None

    if stamps != sorted(set(stamps)):
        return None

    total_points = int(point_totals["total_points"])
    valid_points = int(point_totals["valid_relative_time_points"])
    aligned_points = int(point_totals["target_reference_aligned_points"])
    point_time_aggregate = {
        field_name: int(point_totals[field_name])
        for field_name in OPPONENT_POINT_COUNT_FIELDS
    }
    point_time_aggregate.update(
        {
            "target_reference_alignment_fraction_all_points": (
                aligned_points / total_points if total_points else 0.0
            ),
            "target_reference_alignment_fraction_valid_timestamps": (
                aligned_points / valid_points if valid_points else 0.0
            ),
            "maximum_accepted_target_bracket_gap_s": (
                max(accepted_gaps) if accepted_gaps else None
            ),
            "minimum_relative_time_s": (
                min(relative_minima) if relative_minima else None
            ),
            "maximum_relative_time_s": (
                max(relative_maxima) if relative_maxima else None
            ),
        }
    )
    geometry_aggregate = {
        field_name: int(geometry_totals[field_name])
        for field_name in OPPONENT_GEOMETRY_FIELDS
    }
    total_frames = len(frames)
    return {
        "total_stage_a_frames": total_frames,
        "reference_aligned_frames": reference_aligned_frames,
        "reference_alignment_fraction": reference_aligned_frames / total_frames,
        "usable_frames": usable_frames,
        "rejected_frames": total_frames - usable_frames,
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "point_time_alignment": point_time_aggregate,
        "geometry": geometry_aggregate,
        "probable_mix_frames": probable_mix_frames,
        "non_ground_coverage": {
            "median": _percentile(coverages, 0.50),
            "p10": _percentile(coverages, 0.10),
            "minimum": min(coverages) if coverages else None,
        },
        "dominant_share": {
            "acceptance_role": "advisory_only",
            "median": _percentile(dominant_shares, 0.50),
            "p10": _percentile(dominant_shares, 0.10),
            "minimum": min(dominant_shares) if dominant_shares else None,
        },
        "significant_vehicle_cluster_count": {
            "median": _percentile(significant_counts, 0.50),
            "p90": _percentile(significant_counts, 0.90),
            "maximum": max(significant_counts) if significant_counts else None,
        },
        "dominant_cluster_extent_x_m": {
            "median": _percentile(extents_x, 0.50),
            "p90": _percentile(extents_x, 0.90),
            "maximum": max(extents_x) if extents_x else None,
        },
        "dominant_cluster_extent_y_m": {
            "median": _percentile(extents_y, 0.50),
            "p90": _percentile(extents_y, 0.90),
            "maximum": max(extents_y) if extents_y else None,
        },
        "dominant_cluster_outside_inflated_prism_fraction": {
            "median": _percentile(outside_fractions, 0.50),
            "p90": _percentile(outside_fractions, 0.90),
            "maximum": max(outside_fractions) if outside_fractions else None,
        },
    }


def _reference_frame_alignment_consistent(report: dict[str, Any]) -> bool:
    total = _non_negative_integer(report.get("total_stage_a_frames"))
    aligned = _non_negative_integer(report.get("reference_aligned_frames"))
    fraction = _finite_number(report.get("reference_alignment_fraction"))
    return (
        total is not None
        and total > 0
        and aligned is not None
        and aligned <= total
        and fraction is not None
        and 0.0 <= fraction <= 1.0
        and math.isclose(
            fraction,
            aligned / total,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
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


def _ngrir_observed_recovery_totals_valid(report: dict[str, Any]) -> bool:
    """Validate recovery accounting without constraining scene target count."""

    count_fields = (
        "recovered_observed_pixels_total",
        "hash_voxels_total",
        "hash_voxels_maximum",
        "exact_distance_checks_total",
        "exact_distance_checks_maximum",
        "merged_recovered_input_points_total",
        "cleanup_retained_recovered_points_total",
        "cleanup_reclassified_recovered_points_total",
    )
    counts = {
        field: _non_negative_integer(report.get(field)) for field in count_fields
    }
    if any(value is None for value in counts.values()):
        return False
    recovered_total = int(counts["recovered_observed_pixels_total"] or 0)
    merged_total = int(counts["merged_recovered_input_points_total"] or 0)
    if (
        recovered_total != merged_total
        or merged_total
        != int(counts["cleanup_retained_recovered_points_total"] or 0)
        + int(counts["cleanup_reclassified_recovered_points_total"] or 0)
    ):
        return False

    per_sensor = _object(report.get("per_sensor"))
    if set(per_sensor) != {"front", "left", "right"}:
        return False
    sensor_reports = [_object(per_sensor[name]) for name in ("front", "left", "right")]
    sensor_fields = (
        "repaired_observed_pixels_total",
        "range_rejected_pixels_total",
        "no_same_label_support_pixels_total",
        "distance_rejected_pixels_total",
        "recovered_observed_pixels_total",
        "hash_voxels_total",
        "hash_voxels_maximum",
        "exact_distance_checks_total",
        "exact_distance_checks_maximum",
    )
    for sensor_report in sensor_reports:
        sensor_counts = {
            field: _non_negative_integer(sensor_report.get(field))
            for field in sensor_fields
        }
        if any(value is None for value in sensor_counts.values()):
            return False
        if int(sensor_counts["repaired_observed_pixels_total"] or 0) != (
            int(sensor_counts["range_rejected_pixels_total"] or 0)
            + int(sensor_counts["no_same_label_support_pixels_total"] or 0)
            + int(sensor_counts["distance_rejected_pixels_total"] or 0)
            + int(sensor_counts["recovered_observed_pixels_total"] or 0)
        ):
            return False
    for total_field in (
        "recovered_observed_pixels_total",
        "hash_voxels_total",
        "exact_distance_checks_total",
    ):
        if (
            sum(int(report[total_field]) for report in sensor_reports)
            != counts[total_field]
        ):
            return False
    for maximum_field in ("hash_voxels_maximum", "exact_distance_checks_maximum"):
        if (
            max(int(report[maximum_field]) for report in sensor_reports)
            != counts[maximum_field]
        ):
            return False
    return True


def _resolved_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return str(Path(value).expanduser().resolve())
    except (OSError, RuntimeError):
        return None


def _semantic_normal_parameters(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    semantic = {
        key: parameter
        for key, parameter in value.items()
        if key not in NORMAL_EXECUTION_PARAMETERS
    }
    return semantic


def _assumption_schema_valid(report: dict[str, Any]) -> bool:
    bag = _object(report.get("bag"))
    perception_ws = _object(report.get("perception_ws"))
    urdf = _object(report.get("urdf"))
    stage_a_gate = _object(
        _object(report.get("stage_gates")).get("stage_a")
    )
    topics = _object(bag.get("topics"))
    samples = _object(bag.get("samples"))
    expected_topics = set(LIDAR_TOPICS.values())
    if (
        report.get("stage_a_passed") is not True
        or report.get("passed") is not True
        or report.get("verdict") != "PASS"
        or bag.get("failures") != []
        or perception_ws.get("failures") != []
        or urdf.get("failures") != []
        or stage_a_gate.get("required_audits")
        != ["perception_ws", "urdf", "bag"]
        or stage_a_gate.get("excluded_later_stage_audits") != ["map"]
        or stage_a_gate.get("failures_by_audit") != {}
        or stage_a_gate.get("passed") is not True
        or stage_a_gate.get("verdict") != "PASS"
        or not _valid_sha256(perception_ws.get("decoder_sha256"))
        or not _valid_sha256(perception_ws.get("decode_config_sha256"))
        or not _valid_sha256(urdf.get("sha256"))
        or not isinstance(perception_ws.get("decoder_path"), str)
        or not Path(perception_ws["decoder_path"]).is_absolute()
        or not isinstance(perception_ws.get("decode_config_path"), str)
        or not Path(perception_ws["decode_config_path"]).is_absolute()
        or not isinstance(urdf.get("path"), str)
        or not Path(urdf["path"]).is_absolute()
        or set(topics) != expected_topics
        or set(samples) != expected_topics
    ):
        return False
    for sensor, topic in LIDAR_TOPICS.items():
        topic_report = _object(topics.get(topic))
        if (
            topic_report.get("type") != POINTCLOUD_TYPE
            or _non_negative_integer(topic_report.get("message_count")) in (None, 0)
        ):
            return False
        observations = samples.get(topic)
        if not isinstance(observations, list) or not observations:
            return False
        for observation in observations:
            sample = _object(observation)
            field_layout = _object(sample.get("field_layout"))
            if (
                sample.get("frame_id") != LIDAR_FRAMES[sensor]
                or sample.get("schema_failures") != []
                or not ASSUMPTION_REQUIRED_FIELDS.issubset(field_layout)
            ):
                return False
    return True


def _assumption_urdf_extrinsics(report: dict[str, Any]) -> dict[str, Any]:
    joints = _object(_object(report.get("urdf")).get("joints"))
    return {
        sensor: {
            "xyz": _object(joints.get(f"luminar_{sensor}_joint")).get("xyz"),
            "rpy": _object(joints.get(f"luminar_{sensor}_joint")).get("rpy"),
        }
        for sensor in LIDAR_TOPICS
    }


def _extrinsics_close(first: Any, second: Any) -> bool:
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    if set(first) != set(LIDAR_TOPICS) or set(second) != set(LIDAR_TOPICS):
        return False
    for sensor in LIDAR_TOPICS:
        for component in ("xyz", "rpy"):
            first_values = _object(first.get(sensor)).get(component)
            second_values = _object(second.get(sensor)).get(component)
            if (
                not isinstance(first_values, list)
                or not isinstance(second_values, list)
                or len(first_values) != 3
                or len(second_values) != 3
            ):
                return False
            for left, right in zip(first_values, second_values, strict=True):
                left_number = _finite_number(left)
                right_number = _finite_number(right)
                if (
                    left_number is None
                    or right_number is None
                    or not math.isclose(
                        left_number,
                        right_number,
                        rel_tol=0.0,
                        abs_tol=1.0e-6,
                    )
                ):
                    return False
    return True


def _bag_manifest_sha256(path: Path) -> str:
    artifact = path.resolve()
    directory_members: tuple[str, ...] | None = None
    if artifact.is_file() and artifact.suffix == ".mcap":
        root = artifact.parent
        files = [artifact]
    elif artifact.is_dir():
        root = artifact
        metadata = artifact / "metadata.yaml"
        mcap_files = sorted(artifact.glob("*.mcap"))
        if not metadata.is_file() or not mcap_files:
            raise ValueError(
                f"artifact is not a finalized MCAP bag: {artifact}"
            )
        files = [metadata, *mcap_files]
        directory_members = tuple(
            file.name for file in sorted(files, key=lambda item: item.name)
        )
    else:
        raise ValueError(f"artifact is not an MCAP file or bag: {artifact}")

    entries = []
    for file in sorted(
        files,
        key=lambda item: item.relative_to(root).as_posix(),
    ):
        before = file.stat()
        digest = _sha256(file)
        after = file.stat()
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise ValueError(f"MCAP artifact changed while hashing: {file}")
        entries.append(
            {
                "path": file.relative_to(root).as_posix(),
                "size_bytes": after.st_size,
                "sha256": digest,
            }
        )
    if directory_members is not None:
        final_metadata = artifact / "metadata.yaml"
        final_files = [final_metadata, *sorted(artifact.glob("*.mcap"))]
        final_members = tuple(
            file.name
            for file in sorted(final_files, key=lambda item: item.name)
        )
        if final_members != directory_members:
            raise ValueError(
                f"MCAP bag membership changed while hashing: {artifact}"
            )
    payload = json.dumps(
        entries,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _read_input_bag_metadata_summary(path: Path) -> dict[str, Any]:
    """Read the live rosbag2 metadata used to schedule one formal capture."""

    resolved = path.resolve()
    if not resolved.exists():
        raise ValueError(f"replay input bag does not exist: {resolved}")
    try:
        import rosbag2_py
    except ImportError as error:
        raise ValueError(
            "rosbag2_py is required to bind formal capture timing"
        ) from error
    try:
        metadata = rosbag2_py.Info().read_metadata(str(resolved), "mcap")
    except Exception as error:
        raise ValueError(
            f"failed to read finalized MCAP metadata from {resolved}: {error}"
        ) from error

    try:
        topics: dict[str, dict[str, Any]] = {}
        for item in getattr(metadata, "topics_with_message_count"):
            topic_metadata = getattr(item, "topic_metadata")
            name = str(getattr(topic_metadata, "name"))
            if name in topics:
                raise ValueError(f"duplicate topic metadata: {name}")
            topics[name] = {
                "message_type": str(getattr(topic_metadata, "type")),
                "message_count": int(getattr(item, "message_count")),
                "serialization_format": str(
                    getattr(topic_metadata, "serialization_format", "")
                ),
            }
        storage_identifier = str(getattr(metadata, "storage_identifier"))
        start_ns = int(getattr(metadata, "starting_time").nanoseconds)
        duration_ns = int(getattr(metadata, "duration").nanoseconds)
        message_count = int(getattr(metadata, "message_count"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            f"invalid rosbag metadata for {resolved}: {error}"
        ) from error
    if storage_identifier != "mcap":
        raise ValueError(
            f"input bag must use MCAP storage: {resolved} has "
            f"{storage_identifier!r}"
        )
    if duration_ns <= 0 or message_count <= 0:
        raise ValueError(
            f"input bag metadata is empty or non-positive: {resolved}"
        )
    return {
        "uri": str(resolved),
        "storage_identifier": storage_identifier,
        "start_ns": start_ns,
        "duration_ns": duration_ns,
        "end_ns": start_ns + duration_ns,
        "message_count": message_count,
        "topics": dict(sorted(topics.items())),
    }


def _recompute_capture_timing(
    raw_summary: Any,
    decoded_summary: Any,
    windows: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Reproduce the formal runner timing formula from live bag metadata."""

    raw = _object(raw_summary)
    decoded = _object(decoded_summary)
    if not isinstance(windows, list) or not windows:
        return None
    if not all(isinstance(window, dict) for window in windows):
        return None

    def integer_field(report: dict[str, Any], name: str) -> int | None:
        value = report.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    raw_start_ns = integer_field(raw, "start_ns")
    raw_duration_ns = integer_field(raw, "duration_ns")
    decoded_start_ns = integer_field(decoded, "start_ns")
    decoded_duration_ns = integer_field(decoded, "duration_ns")
    if (
        raw_start_ns is None
        or raw_duration_ns is None
        or raw_duration_ns <= 0
        or decoded_start_ns is None
        or decoded_duration_ns is None
        or decoded_duration_ns <= 0
    ):
        return None
    if raw.get("storage_identifier") != "mcap":
        return None
    if decoded.get("storage_identifier") != "mcap":
        return None
    raw_message_count = _non_negative_integer(raw.get("message_count"))
    decoded_message_count = _non_negative_integer(
        decoded.get("message_count")
    )
    if (
        raw_message_count is None
        or raw_message_count <= 0
        or decoded_message_count is None
        or decoded_message_count <= 0
    ):
        return None

    raw_topics = _object(raw.get("topics"))
    for topic, expected_type in RUNNER_RAW_TOPIC_TYPES.items():
        topic_report = _object(raw_topics.get(topic))
        count = _non_negative_integer(topic_report.get("message_count"))
        if (
            count is None
            or count <= 0
            or topic_report.get("message_type") != expected_type
        ):
            return None

    decoded_topics = _object(decoded.get("topics"))
    decoded_counts: list[int] = []
    for topic in LIDAR_TOPICS.values():
        topic_report = _object(decoded_topics.get(topic))
        count = _non_negative_integer(topic_report.get("message_count"))
        if (
            count is None
            or count < 2
            or topic_report.get("message_type") != POINTCLOUD_TYPE
            or topic_report.get("serialization_format") != "cdr"
        ):
            return None
        decoded_counts.append(count)
    if set(decoded_topics) != set(LIDAR_TOPICS.values()):
        return None
    if len(set(decoded_counts)) != 1:
        return None

    raw_end_ns = raw_start_ns + raw_duration_ns
    decoded_end_ns = decoded_start_ns + decoded_duration_ns
    if raw.get("end_ns") != raw_end_ns:
        return None
    if decoded.get("end_ns") != decoded_end_ns:
        return None
    overlap_start_ns = max(raw_start_ns, decoded_start_ns)
    overlap_end_ns = min(raw_end_ns, decoded_end_ns)
    overlap_duration_ns = overlap_end_ns - overlap_start_ns
    if overlap_duration_ns <= 0:
        return None
    overlap_fraction = overlap_duration_ns / min(
        raw_duration_ns, decoded_duration_ns
    )
    if overlap_fraction < RUNNER_MINIMUM_PAIR_OVERLAP_FRACTION:
        return None

    decoded_frame_period_ns = decoded_duration_ns / (decoded_counts[0] - 1)
    if not decoded_frame_period_ns > 0.0:
        return None
    prefill_ns = round(RUNNER_RAW_PREFILL_S * 1.0e9)
    postroll_ns = round(RUNNER_RAW_POSTROLL_S * 1.0e9)
    headroom_ns = round(RUNNER_PREFILL_CLOCK_HEADROOM_S * 1.0e9)
    resolved_windows: list[dict[str, Any]] = []
    for window in windows:
        decoded_offset_s = _finite_number(window.get("decoded_offset_s"))
        duration_s = _finite_number(window.get("duration_s"))
        if (
            decoded_offset_s is None
            or decoded_offset_s < 0.0
            or duration_s is None
            or duration_s <= 0.0
        ):
            return None
        decoded_offset_ns = round(decoded_offset_s * 1.0e9)
        duration_ns = round(duration_s * 1.0e9)
        decoded_nominal_start_ns = decoded_start_ns + decoded_offset_ns
        decoded_window_end_ns = decoded_nominal_start_ns + duration_ns
        raw_window_start_ns = decoded_nominal_start_ns - prefill_ns
        raw_window_end_ns = decoded_window_end_ns + postroll_ns
        if (
            decoded_nominal_start_ns < decoded_start_ns
            or decoded_window_end_ns > decoded_end_ns
            or raw_window_start_ns < raw_start_ns
            or raw_window_end_ns > raw_end_ns
        ):
            return None
        expected_frames = round(duration_ns / decoded_frame_period_ns)
        if expected_frames <= 0:
            return None
        resolved_windows.append(
            {
                "decoded_offset_s": decoded_offset_s,
                "duration_s": duration_s,
                "raw_offset_s": (
                    raw_window_start_ns - raw_start_ns
                ) / 1.0e9,
                "decoded_nominal_start_ns": decoded_nominal_start_ns,
                "pause_clock_ns": decoded_nominal_start_ns + headroom_ns,
                "raw_duration_s": (
                    raw_window_end_ns - raw_window_start_ns
                ) / 1.0e9,
                "expected_frames": expected_frames,
            }
        )

    return (
        {
            "source": "rosbag2 MCAP metadata",
            "raw": raw,
            "decoded": decoded,
            "overlap_start_ns": overlap_start_ns,
            "overlap_end_ns": overlap_end_ns,
            "overlap_fraction": overlap_fraction,
            "minimum_pair_overlap_fraction": (
                RUNNER_MINIMUM_PAIR_OVERLAP_FRACTION
            ),
            "raw_prefill_s": RUNNER_RAW_PREFILL_S,
            "raw_postroll_s": RUNNER_RAW_POSTROLL_S,
            "decoded_frame_period_ns": decoded_frame_period_ns,
            "expected_frames": sum(
                window["expected_frames"] for window in resolved_windows
            ),
        },
        resolved_windows,
    )


def _read_output_bag_semantic_stamps(
    path: Path,
    topic: str = "/lidar_detection/segmented_points",
) -> list[int]:
    """Read the exact PointCloud2 header-stamp cohort from a result bag."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ValueError(
            "ROS 2 Python libraries are required to bind output bag stamps"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path.resolve()), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {
        value.name: value.type for value in reader.get_all_topics_and_types()
    }
    if topic_types.get(topic) != POINTCLOUD_TYPE:
        raise ValueError(
            f"output bag {path} does not contain {topic} as {POINTCLOUD_TYPE}"
        )
    message_type = get_message(POINTCLOUD_TYPE)
    stamps: list[int] = []
    while reader.has_next():
        current_topic, serialized, _ = reader.read_next()
        if current_topic != topic:
            continue
        message = deserialize_message(serialized, message_type)
        stamp = message.header.stamp
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if stamp_ns < 0:
            raise ValueError(f"negative semantic stamp in {path}: {stamp_ns}")
        stamps.append(stamp_ns)
    if not stamps or stamps != sorted(set(stamps)):
        raise ValueError(
            f"output bag semantic stamps are empty, duplicate, or unordered: {path}"
        )
    return stamps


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


def _normal_score_from_counts(score: dict[str, Any]) -> dict[str, Any] | None:
    integer_fields = (
        "eligible_points",
        "evaluated_points",
        "reference_ground_points",
        "reference_non_ground_points",
        "predicted_invalid_points",
    )
    values = {
        field: _non_negative_integer(score.get(field))
        for field in integer_fields
    }
    confusion = _object(score.get("confusion"))
    confusion_fields = (
        "true_positive",
        "false_negative",
        "false_positive",
        "true_negative",
    )
    confusion_values = {
        field: _non_negative_integer(confusion.get(field))
        for field in confusion_fields
    }
    if any(value is None for value in (*values.values(), *confusion_values.values())):
        return None
    tp = int(confusion_values["true_positive"] or 0)
    fn = int(confusion_values["false_negative"] or 0)
    fp = int(confusion_values["false_positive"] or 0)
    tn = int(confusion_values["true_negative"] or 0)
    eligible = int(values["eligible_points"] or 0)
    evaluated = int(values["evaluated_points"] or 0)
    if (
        evaluated != tp + fn + fp + tn
        or values["reference_ground_points"] != tn + fp
        or values["reference_non_ground_points"] != tp + fn
        or evaluated > eligible
        or int(values["predicted_invalid_points"] or 0) > evaluated
    ):
        return None
    coverage = evaluated / eligible if eligible else None
    ppv = tp / (tp + fp) if tp + fp else None
    tpr = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {
        **{field: int(values[field] or 0) for field in integer_fields},
        "confusion": {
            field: int(confusion_values[field] or 0)
            for field in confusion_fields
        },
        "coverage": coverage,
        "positive_class": "non_ground",
        "ppv": ppv,
        "tpr": tpr,
        "f1": f1,
    }


def _normal_frame_aggregate(report: dict[str, Any]) -> dict[str, Any] | None:
    frames = report.get("frames")
    if not isinstance(frames, list) or not frames:
        return None
    stamps: list[int] = []
    sensor_counts: dict[str, Counter[str]] = {
        sensor: Counter() for sensor in ("0", "1", "2")
    }
    overall_counts: Counter[str] = Counter()
    confusion_names = (
        "true_positive",
        "false_negative",
        "false_positive",
        "true_negative",
    )
    count_names = (
        "eligible_points",
        "evaluated_points",
        "reference_ground_points",
        "reference_non_ground_points",
        "predicted_invalid_points",
    )

    def add_score(target: Counter[str], raw_score: Any) -> bool:
        score = _normal_score_from_counts(_object(raw_score))
        if score is None:
            return False
        for name in count_names:
            target[name] += int(score[name])
        for name in confusion_names:
            target[f"confusion.{name}"] += int(score["confusion"][name])
        return True

    for frame in frames:
        frame_report = _object(frame)
        stamp = _non_negative_integer(frame_report.get("stamp_ns"))
        by_sensor = _object(frame_report.get("by_sensor"))
        if stamp is None or set(by_sensor) != {"0", "1", "2"}:
            return None
        stamps.append(stamp)
        frame_sensor_sum: Counter[str] = Counter()
        for sensor in ("0", "1", "2"):
            if not add_score(sensor_counts[sensor], by_sensor.get(sensor)):
                return None
            if not add_score(frame_sensor_sum, by_sensor.get(sensor)):
                return None
        frame_overall = Counter()
        if not add_score(frame_overall, frame_report.get("overall")):
            return None
        if frame_overall != frame_sensor_sum:
            return None
        overall_counts.update(frame_overall)
    if stamps != sorted(set(stamps)):
        return None

    def render(counts: Counter[str]) -> dict[str, Any] | None:
        raw = {name: int(counts[name]) for name in count_names}
        raw["confusion"] = {
            name: int(counts[f"confusion.{name}"]) for name in confusion_names
        }
        return _normal_score_from_counts(raw)

    overall = render(overall_counts)
    by_sensor = {sensor: render(counts) for sensor, counts in sensor_counts.items()}
    if overall is None or any(value is None for value in by_sensor.values()):
        return None
    return {
        "frames": len(frames),
        "stamps": stamps,
        "overall": overall,
        "by_sensor": by_sensor,
    }


def _report_frame_stamps(report: dict[str, Any]) -> list[int] | None:
    frames = report.get("frames")
    if not isinstance(frames, list) or not frames:
        return None
    stamps = [
        _non_negative_integer(_object(frame).get("stamp_ns"))
        for frame in frames
    ]
    if any(stamp is None for stamp in stamps):
        return None
    normalized = [int(stamp) for stamp in stamps if stamp is not None]
    return normalized if normalized == sorted(set(normalized)) else None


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
    ngrir_expected: dict[str, Any] | None = None,
    vertical_cleanup_expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one fail-closed Stage A verdict from precomputed reports."""
    checks: dict[str, dict[str, Any]] = {}
    expected_recovery = ngrir_expected or {
        "enabled": True,
        "max_range_delta_m": NGRIR_OBSERVED_RECOVERY_MAX_RANGE_DELTA_M,
        "max_same_label_3d_distance_m": (
            NGRIR_OBSERVED_RECOVERY_MAX_SAME_LABEL_3D_DISTANCE_M
        ),
    }
    expected_recovery_range_delta = _finite_number(
        expected_recovery.get("max_range_delta_m")
    )
    expected_recovery_distance = _finite_number(
        expected_recovery.get("max_same_label_3d_distance_m")
    )
    expected_vertical_cleanup = vertical_cleanup_expected or {
        "enabled": True,
        "minimum_vertical_span_m": LAGUNA_MINIMUM_VERTICAL_SPAN_M,
        "maximum_ground_height_m": LAGUNA_MAXIMUM_GROUND_HEIGHT_M,
        "minimum_elevated_cluster_points": (
            LAGUNA_MINIMUM_ELEVATED_CLUSTER_POINTS
        ),
    }
    expected_vertical_span = _finite_number(
        expected_vertical_cleanup.get("minimum_vertical_span_m")
    )
    expected_maximum_ground_height = _finite_number(
        expected_vertical_cleanup.get("maximum_ground_height_m")
    )
    expected_minimum_elevated_cluster_points = _non_negative_integer(
        expected_vertical_cleanup.get("minimum_elevated_cluster_points")
    )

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
        STAGE_A_SUMMARY_SCHEMA_VERSION,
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
        expected_vertical_cleanup.get("enabled"),
    )
    numeric_exact(
        "replay_vertical_ground_cleanup_minimum_span_m",
        replay_vertical_cleanup.get("minimum_vertical_span_m"),
        expected_vertical_span
        if expected_vertical_span is not None
        else math.nan,
    )
    numeric_exact(
        "replay_vertical_ground_cleanup_maximum_ground_height_m",
        replay_vertical_cleanup.get("maximum_ground_height_m"),
        expected_maximum_ground_height
        if expected_maximum_ground_height is not None
        else math.nan,
    )
    exact(
        "replay_vertical_ground_cleanup_minimum_elevated_cluster_points",
        replay_vertical_cleanup.get("minimum_elevated_cluster_points"),
        expected_minimum_elevated_cluster_points,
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
        STAGE_A_SUMMARY_SCHEMA_VERSION,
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
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_observability_frames",
        broad_semantics.get("observability_verified_frames"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_accounting_frames",
        broad_semantics.get("accounting_verified_frames"),
        thresholds.replay_frames_per_dataset,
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
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_input_adapter_policy_frames",
        broad_input_adapter.get("policy_verified_frames"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_input_adapter_accounting_frames",
        broad_input_adapter.get("accounting_verified_frames"),
        thresholds.replay_frames_per_dataset,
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
        expected_vertical_cleanup.get("enabled"),
    )
    numeric_exact(
        "broad_replay_vertical_ground_cleanup_minimum_span_m",
        broad_vertical_cleanup.get("minimum_vertical_span_m"),
        expected_vertical_span
        if expected_vertical_span is not None
        else math.nan,
    )
    numeric_exact(
        "broad_replay_vertical_ground_cleanup_maximum_ground_height_m",
        broad_vertical_cleanup.get("maximum_ground_height_m"),
        expected_maximum_ground_height
        if expected_maximum_ground_height is not None
        else math.nan,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_minimum_elevated_cluster_points",
        broad_vertical_cleanup.get("minimum_elevated_cluster_points"),
        expected_minimum_elevated_cluster_points,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_diagnostic_frames",
        broad_vertical_cleanup.get("diagnostic_frames"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_policy_frames",
        broad_vertical_cleanup.get("policy_verified_frames"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_vertical_ground_cleanup_accounting_frames",
        broad_vertical_cleanup.get("accounting_verified_frames"),
        thresholds.replay_frames_per_dataset,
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
    ngrir_recovery = _object(
        broad_replay.get("ngrir_observed_recovery")
    )
    exact(
        "broad_replay_ngrir_observed_recovery_verified",
        ngrir_recovery.get("all_verified"),
        True,
    )
    exact(
        "broad_replay_ngrir_observed_recovery_failures_empty",
        ngrir_recovery.get("failures"),
        [],
    )
    exact(
        "broad_replay_ngrir_observed_recovery_policy",
        ngrir_recovery.get("policy"),
        NGRIR_OBSERVED_RECOVERY_POLICY,
    )
    exact(
        "broad_replay_ngrir_observed_recovery_enabled",
        ngrir_recovery.get("enabled"),
        expected_recovery.get("enabled"),
    )
    numeric_exact(
        "broad_replay_ngrir_observed_recovery_max_range_delta_m",
        ngrir_recovery.get("max_range_delta_m"),
        expected_recovery_range_delta
        if expected_recovery_range_delta is not None
        else math.nan,
    )
    numeric_exact(
        "broad_replay_ngrir_observed_recovery_max_same_label_3d_distance_m",
        ngrir_recovery.get("max_same_label_3d_distance_m"),
        expected_recovery_distance
        if expected_recovery_distance is not None
        else math.nan,
    )
    for field_name in (
        "diagnostic_frames",
        "policy_verified_frames",
        "sensor_accounting_verified_frames",
        "merge_accounting_verified_frames",
    ):
        exact(
            f"broad_replay_ngrir_observed_recovery_{field_name}",
            ngrir_recovery.get(field_name),
            thresholds.replay_frames_per_dataset,
        )
    exact(
        "broad_replay_ngrir_observed_recovery_accounting",
        _ngrir_observed_recovery_totals_valid(ngrir_recovery),
        True,
    )
    at_least(
        "broad_replay_ngrir_observed_recovery_candidates",
        sum(
            int(_object(sensor).get("repaired_observed_pixels_total", 0))
            for sensor in _object(ngrir_recovery.get("per_sensor")).values()
            if isinstance(sensor, dict)
        ),
        1,
    )
    at_least(
        "broad_replay_ngrir_observed_recovery_recovered_points",
        ngrir_recovery.get("recovered_observed_pixels_total"),
        1,
    )
    exact(
        "broad_replay_ngrir_observed_recovery_activated",
        ngrir_recovery.get("activated"),
        True,
    )
    exact(
        "broad_replay_processed_sets",
        broad_data_flow.get("processed_sets"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_diagnostic_messages",
        broad_data_flow.get("diagnostic_observations_deserialized"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_clustered_clouds",
        broad_topics.get(
            "/lidar_detection/clustered_non_ground_points"
        ),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "broad_replay_diagnostic_topic_messages",
        broad_topics.get(
            "/lidar_detection/segmentation_diagnostics"
        ),
        thresholds.replay_frames_per_dataset,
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
    zero_repeatability = _object(
        ground_pair_audit.get("zero_threshold_repeatability")
    )
    zero_hashes = _object(
        zero_repeatability.get("cloud_data_sequence_sha256")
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
        "zero_threshold_bit_for_bit_repeatability",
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
        "ground_pair_zero_threshold_repeatability_accepted",
        zero_repeatability.get("accepted"),
        True,
    )
    exact(
        "ground_pair_zero_threshold_paired_frames",
        zero_repeatability.get("paired_frames"),
        thresholds.ground_pair_audit_frames,
    )
    exact(
        "ground_pair_zero_threshold_same_semantic_stamp_cohort",
        zero_repeatability.get("same_semantic_stamp_cohort"),
        True,
    )
    exact(
        "ground_pair_zero_threshold_bit_for_bit_cloud_data",
        zero_repeatability.get("bit_for_bit_cloud_data_identical"),
        True,
    )
    exact(
        "ground_pair_zero_threshold_mismatched_stamps_empty",
        zero_repeatability.get("mismatched_cloud_stamps"),
        [],
    )
    exact(
        "ground_pair_zero_threshold_failures_empty",
        zero_repeatability.get("failures"),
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
        "ground_pair_ab_baseline_hash_matches_repeatability_current",
        ground_hashes.get("baseline"),
        zero_hashes.get("current"),
    )

    method = normal_primary.get("method", {})
    exact("normal_primary_schema", normal_primary.get("schema_version"), 1)
    primary_recomputed = _normal_frame_aggregate(normal_primary)
    exact(
        "normal_primary_frames_recompute_valid",
        primary_recomputed is not None,
        True,
    )
    primary_recomputed = primary_recomputed or {}
    exact(
        "normal_primary_recomputed_frame_count",
        primary_recomputed.get("frames"),
        _object(normal_primary.get("source_bag")).get("evaluated_messages"),
    )
    exact(
        "normal_primary_recomputed_overall",
        primary_recomputed.get("overall"),
        _object(normal_primary.get("aggregate")).get("overall"),
    )
    exact(
        "normal_primary_recomputed_by_sensor",
        primary_recomputed.get("by_sensor"),
        _object(normal_primary.get("aggregate")).get("by_sensor"),
    )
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
    exact(
        "normal_sensitivity_schemas",
        [report.get("schema_version") for report in normal_sensitivity],
        [1] * len(normal_sensitivity),
    )
    recomputed_sensitivity = [
        _normal_frame_aggregate(report) for report in normal_sensitivity
    ]
    exact(
        "normal_sensitivity_frames_recompute_valid",
        all(report is not None for report in recomputed_sensitivity),
        True,
    )
    for index, (report, recomputed) in enumerate(
        zip(normal_sensitivity, recomputed_sensitivity, strict=True)
    ):
        recomputed = recomputed or {}
        exact(
            f"normal_sensitivity_{index}_recomputed_frame_count",
            recomputed.get("frames"),
            _object(report.get("source_bag")).get("evaluated_messages"),
        )
        exact(
            f"normal_sensitivity_{index}_recomputed_overall",
            recomputed.get("overall"),
            _object(report.get("aggregate")).get("overall"),
        )
        exact(
            f"normal_sensitivity_{index}_recomputed_by_sensor",
            recomputed.get("by_sensor"),
            _object(report.get("aggregate")).get("by_sensor"),
        )
    exact(
        "normal_primary_and_sensitivity_same_stamp_cohort",
        bool(recomputed_sensitivity)
        and primary_recomputed.get("stamps") is not None
        and all(
            _object(recomputed).get("stamps")
            == primary_recomputed.get("stamps")
            for recomputed in recomputed_sensitivity
        ),
        True,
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
        "opponent_proxy_schema",
        opponent.get("schema_version"),
        OPPONENT_PROXY_SCHEMA_VERSION,
    )
    opponent_methodology = _object(opponent.get("methodology"))
    exact(
        "opponent_target_reference_offline_only",
        opponent_methodology.get("target_reference_usage"),
        OPPONENT_TARGET_REFERENCE_USAGE,
    )
    exact(
        "opponent_pose_proxy_not_point_ground_truth",
        opponent.get("proxy_not_point_ground_truth"),
        True,
    )
    exact("opponent_proxy_verdict", opponent.get("verdict"), "PASS")
    opponent_acceptance = _object(opponent.get("acceptance"))
    exact(
        "opponent_paper_aligned_acceptance",
        opponent_acceptance.get("passed"),
        True,
    )
    exact(
        "opponent_proxy_failures_empty",
        opponent_acceptance.get("failures"),
        [],
    )
    opponent_checks = _object(opponent_acceptance.get("checks"))
    required_opponent_checks = {
        "invalid_point_geometry",
        "invalid_point_timestamps",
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
    invalid_timestamp_check = _object(
        opponent_checks.get("invalid_point_timestamps")
    )
    exact(
        "opponent_invalid_point_timestamps_check_passed",
        invalid_timestamp_check.get("passed"),
        True,
    )
    exact(
        "opponent_invalid_point_timestamps_actual",
        invalid_timestamp_check.get("actual"),
        0,
    )
    exact(
        "opponent_invalid_point_timestamps_operator",
        invalid_timestamp_check.get("operator"),
        "<=",
    )
    exact(
        "opponent_invalid_point_timestamps_threshold",
        invalid_timestamp_check.get("threshold"),
        0,
    )
    invalid_geometry_check = _object(
        opponent_checks.get("invalid_point_geometry")
    )
    exact(
        "opponent_invalid_point_geometry_check_passed",
        invalid_geometry_check.get("passed"),
        True,
    )
    exact(
        "opponent_invalid_point_geometry_actual",
        invalid_geometry_check.get("actual"),
        0,
    )
    exact(
        "opponent_invalid_point_geometry_operator",
        invalid_geometry_check.get("operator"),
        "<=",
    )
    exact(
        "opponent_invalid_point_geometry_threshold",
        invalid_geometry_check.get("threshold"),
        0,
    )
    opponent_aggregate = _object(opponent.get("aggregate"))
    derived_opponent_aggregate = _opponent_frame_aggregate(
        opponent.get("frames")
    )
    exact(
        "opponent_frames_recompute_valid",
        derived_opponent_aggregate is not None,
        True,
    )
    derived_opponent_aggregate = derived_opponent_aggregate or {}
    for aggregate_field in (
        "total_stage_a_frames",
        "reference_aligned_frames",
        "reference_alignment_fraction",
        "usable_frames",
        "rejected_frames",
        "rejection_counts",
        "point_time_alignment",
        "geometry",
        "probable_mix_frames",
        "non_ground_coverage",
        "dominant_share",
        "significant_vehicle_cluster_count",
        "dominant_cluster_extent_x_m",
        "dominant_cluster_extent_y_m",
        "dominant_cluster_outside_inflated_prism_fraction",
    ):
        exact(
            f"opponent_aggregate_recomputed_{aggregate_field}",
            opponent_aggregate.get(aggregate_field),
            derived_opponent_aggregate.get(aggregate_field),
        )
    opponent_point_time_alignment = _object(
        opponent_aggregate.get("point_time_alignment")
    )
    exact(
        "opponent_point_time_alignment_fields",
        sorted(
            field
            for field in OPPONENT_POINT_TIME_ALIGNMENT_FIELDS
            if field in opponent_point_time_alignment
        ),
        sorted(OPPONENT_POINT_TIME_ALIGNMENT_FIELDS),
    )
    exact(
        "opponent_point_time_alignment_consistent",
        _point_time_alignment_consistent(opponent_point_time_alignment),
        True,
    )
    exact(
        "opponent_invalid_point_timestamps_aggregate",
        opponent_point_time_alignment.get("invalid_relative_time_points"),
        0,
    )
    opponent_geometry = _object(opponent_aggregate.get("geometry"))
    exact(
        "opponent_geometry_fields",
        sorted(
            field
            for field in OPPONENT_GEOMETRY_FIELDS
            if field in opponent_geometry
        ),
        sorted(OPPONENT_GEOMETRY_FIELDS),
    )
    exact(
        "opponent_geometry_consistent",
        _geometry_consistent(opponent_geometry),
        True,
    )
    exact(
        "opponent_invalid_point_geometry_aggregate",
        opponent_geometry.get("non_finite_xyz_points"),
        0,
    )
    exact(
        "opponent_reference_aligned_frame_definition",
        opponent_aggregate.get("reference_aligned_frame_definition"),
        OPPONENT_REFERENCE_ALIGNED_FRAME_DEFINITION,
    )
    exact(
        "opponent_reference_frame_alignment_consistent",
        _reference_frame_alignment_consistent(opponent_aggregate),
        True,
    )
    derived_point_time = _object(
        derived_opponent_aggregate.get("point_time_alignment")
    )
    derived_geometry = _object(derived_opponent_aggregate.get("geometry"))
    derived_coverage = _object(
        derived_opponent_aggregate.get("non_ground_coverage")
    )
    derived_significant = _object(
        derived_opponent_aggregate.get("significant_vehicle_cluster_count")
    )
    derived_extent_x = _object(
        derived_opponent_aggregate.get("dominant_cluster_extent_x_m")
    )
    derived_extent_y = _object(
        derived_opponent_aggregate.get("dominant_cluster_extent_y_m")
    )
    derived_outside = _object(
        derived_opponent_aggregate.get(
            "dominant_cluster_outside_inflated_prism_fraction"
        )
    )
    expected_hard_checks = (
        (
            "invalid_point_timestamps",
            derived_point_time.get("invalid_relative_time_points"),
            "<=",
            0,
        ),
        (
            "invalid_point_geometry",
            derived_geometry.get("non_finite_xyz_points"),
            "<=",
            0,
        ),
        (
            "usable_frames",
            derived_opponent_aggregate.get("usable_frames"),
            ">=",
            OPPONENT_EXPECTED_THRESHOLDS["minimum_usable_frames"],
        ),
        (
            "reference_alignment_fraction",
            derived_opponent_aggregate.get("reference_alignment_fraction"),
            ">=",
            OPPONENT_EXPECTED_THRESHOLDS[
                "minimum_reference_alignment_fraction"
            ],
        ),
        (
            "median_non_ground_coverage",
            derived_coverage.get("median"),
            ">=",
            OPPONENT_EXPECTED_THRESHOLDS[
                "minimum_median_non_ground_coverage"
            ],
        ),
        (
            "p90_significant_vehicle_clusters",
            derived_significant.get("p90"),
            "<=",
            OPPONENT_EXPECTED_THRESHOLDS[
                "maximum_p90_significant_vehicle_clusters"
            ],
        ),
        (
            "maximum_dominant_extent_x_m",
            derived_extent_x.get("maximum"),
            "<=",
            OPPONENT_EXPECTED_THRESHOLDS["maximum_dominant_extent_x_m"],
        ),
        (
            "maximum_dominant_extent_y_m",
            derived_extent_y.get("maximum"),
            "<=",
            OPPONENT_EXPECTED_THRESHOLDS["maximum_dominant_extent_y_m"],
        ),
        (
            "maximum_dominant_outside_fraction",
            derived_outside.get("maximum"),
            "<=",
            OPPONENT_EXPECTED_THRESHOLDS[
                "maximum_dominant_outside_fraction"
            ],
        ),
        (
            "probable_mix_frames",
            derived_opponent_aggregate.get("probable_mix_frames"),
            "<=",
            OPPONENT_EXPECTED_THRESHOLDS["maximum_probable_mix_frames"],
        ),
    )
    for check_name, actual, operator, threshold in expected_hard_checks:
        numeric = _finite_number(actual)
        passed = (
            numeric is not None
            and (
                numeric >= float(threshold)
                if operator == ">="
                else numeric <= float(threshold)
            )
        )
        exact(
            f"opponent_hard_check_recomputed_{check_name}",
            _object(opponent_checks.get(check_name)),
            {
                "actual": actual,
                "operator": operator,
                "threshold": threshold,
                "passed": passed,
            },
        )
    opponent_configuration = _object(opponent.get("configuration"))
    opponent_prism = _object(opponent_configuration.get("prism"))
    opponent_thresholds = _object(opponent_configuration.get("thresholds"))
    exact(
        "opponent_configuration_fields",
        sorted(opponent_configuration),
        ["cg_offset_x_m", "maximum_capture_span_s", "prism", "target_id", "thresholds"],
    )
    exact(
        "opponent_configuration_target_id",
        opponent_configuration.get("target_id"),
        10,
    )
    numeric_exact(
        "opponent_configuration_cg_offset_x_m",
        opponent_configuration.get("cg_offset_x_m"),
        1.248,
    )
    numeric_exact(
        "opponent_configuration_maximum_capture_span_s",
        opponent_configuration.get("maximum_capture_span_s"),
        0.120,
    )
    exact(
        "opponent_configuration_prism_fields",
        sorted(opponent_prism),
        sorted(OPPONENT_EXPECTED_PRISM),
    )
    for field_name, expected in OPPONENT_EXPECTED_PRISM.items():
        numeric_exact(
            f"opponent_configuration_prism_{field_name}",
            opponent_prism.get(field_name),
            expected,
        )
    exact(
        "opponent_configuration_threshold_fields",
        sorted(opponent_thresholds),
        sorted(OPPONENT_EXPECTED_THRESHOLDS),
    )
    for field_name, expected in OPPONENT_EXPECTED_THRESHOLDS.items():
        numeric_exact(
            f"opponent_configuration_threshold_{field_name}",
            opponent_thresholds.get(field_name),
            float(expected),
        )
    at_least(
        "opponent_total_stage_a_frames",
        derived_opponent_aggregate.get("total_stage_a_frames"),
        thresholds.minimum_opponent_frames,
    )
    at_least(
        "opponent_usable_frames",
        derived_opponent_aggregate.get("usable_frames"),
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
    stage_a_bag_value = opponent_inputs.get("stage_a_bag")
    raw_bag_value = opponent_inputs.get("raw_bag")
    stage_a_bag_is_absolute = (
        isinstance(stage_a_bag_value, str)
        and bool(stage_a_bag_value)
        and Path(stage_a_bag_value).is_absolute()
    )
    raw_bag_is_absolute = (
        isinstance(raw_bag_value, str)
        and bool(raw_bag_value)
        and Path(raw_bag_value).is_absolute()
    )
    resolved_stage_a_bag = (
        _resolved_path(stage_a_bag_value) if stage_a_bag_is_absolute else None
    )
    resolved_raw_bag = (
        _resolved_path(raw_bag_value) if raw_bag_is_absolute else None
    )
    exact(
        "opponent_stage_a_bag_absolute",
        stage_a_bag_is_absolute,
        True,
    )
    exact("opponent_raw_bag_absolute", raw_bag_is_absolute, True)
    exact(
        "opponent_raw_bag_differs_from_stage_a_bag",
        (
            resolved_raw_bag is not None
            and resolved_stage_a_bag is not None
            and resolved_raw_bag != resolved_stage_a_bag
        ),
        True,
    )
    exact(
        "opponent_stage_a_topic",
        opponent_inputs.get("stage_a_topic"),
        "/lidar_detection/segmented_points",
    )
    exact(
        "opponent_target_topic",
        opponent_inputs.get("target_topic"),
        "/perception/tracked_objects",
    )
    exact(
        "opponent_ego_odom_topic",
        opponent_inputs.get("ego_odom_topic"),
        "/localization/global/odom",
    )
    exact(
        "opponent_matches_broad_replay_source",
        resolved_stage_a_bag,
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
        "schema_version": SINGLE_DATASET_ACCEPTANCE_SCHEMA_VERSION,
        "stage": "A - Point Cloud Segmentation",
        "accepted": not failures,
        "evidence_scope": {
            "human_labelled_ground_truth_available": False,
            "normal_knn_is_automated_geometric_proxy": True,
            "opponent_pose_is_transponder_derived_proxy": True,
            "laguna_vertical_ground_cleanup_is_dataset_adapter": True,
            "ground_pair_observability_is_same_cohort_ab_audit": True,
            "zero_threshold_output_repeatability_is_bit_for_bit_checked": True,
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


def _capture_contract_checks(
    capture: dict[str, Any],
    summary: dict[str, Any],
    normal_primary: dict[str, Any],
    normal_sensitivity: Sequence[dict[str, Any]],
    opponent: dict[str, Any],
    canonical_config: dict[str, Any],
    thresholds: Thresholds,
) -> dict[str, dict[str, Any]]:
    """Bind a live window capture to every report derived from its bag."""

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

    exact(
        "capture_schema",
        capture.get("schema_version"),
        CAPTURE_REPORT_SCHEMA_VERSION,
    )
    exact(
        "capture_artifact_kind",
        capture.get("artifact_kind"),
        CAPTURE_REPORT_ARTIFACT_KIND,
    )
    exact("capture_pipeline", capture.get("pipeline"), "stage-b")
    exact("capture_execution_mode", capture.get("execution_mode"), "standalone")
    exact("capture_completed", capture.get("capture_completed"), True)
    exact(
        "capture_execution_status",
        capture.get("execution_status"),
        "CAPTURE_COMPLETE",
    )
    exact("capture_accepted", capture.get("accepted"), True)

    windows = capture.get("windows")
    windows_valid = isinstance(windows, list) and all(
        isinstance(window, dict) for window in windows
    )
    exact(
        "capture_window_count",
        len(windows) if windows_valid else None,
        thresholds.windows_per_dataset,
    )
    expected_by_window = (
        [window.get("expected_frames") for window in windows]
        if windows_valid
        else []
    )
    exact(
        "capture_frames_per_window",
        expected_by_window,
        [thresholds.frames_per_window] * thresholds.windows_per_dataset,
    )
    exact(
        "capture_window_durations_s",
        [window.get("duration_s") for window in windows]
        if windows_valid
        else [],
        [thresholds.window_duration_s] * thresholds.windows_per_dataset,
    )
    offsets = (
        [window.get("decoded_offset_s") for window in windows]
        if windows_valid
        else []
    )
    exact(
        "capture_window_offsets_unique",
        len(offsets) == len(set(offsets)) if offsets else False,
        True,
    )
    exact(
        "capture_expected_frame_sum",
        sum(expected_by_window)
        if all(_non_negative_integer(value) is not None for value in expected_by_window)
        else None,
        thresholds.replay_frames_per_dataset,
    )

    capture_inputs = _object(capture.get("inputs"))
    timing_contract = _object(capture_inputs.get("timing_contract"))
    exact(
        "capture_timing_expected_frames",
        timing_contract.get("expected_frames"),
        thresholds.replay_frames_per_dataset,
    )
    raw_bag_value = capture_inputs.get("raw_bag")
    decoded_bag_value = capture_inputs.get("decoded_bag")
    raw_bag_is_absolute = (
        isinstance(raw_bag_value, str)
        and bool(raw_bag_value)
        and Path(raw_bag_value).is_absolute()
    )
    decoded_bag_is_absolute = (
        isinstance(decoded_bag_value, str)
        and bool(decoded_bag_value)
        and Path(decoded_bag_value).is_absolute()
    )
    raw_bag = _resolved_path(raw_bag_value) if raw_bag_is_absolute else None
    decoded_bag = (
        _resolved_path(decoded_bag_value) if decoded_bag_is_absolute else None
    )
    exact("capture_raw_bag_absolute", raw_bag_is_absolute, True)
    exact("capture_decoded_bag_absolute", decoded_bag_is_absolute, True)
    exact("capture_raw_and_decoded_bags_distinct", raw_bag != decoded_bag, True)
    exact(
        "capture_raw_bag_matches_timing_contract",
        raw_bag,
        _resolved_path(_object(timing_contract.get("raw")).get("uri")),
    )
    exact(
        "capture_decoded_bag_matches_timing_contract",
        decoded_bag,
        _resolved_path(_object(timing_contract.get("decoded")).get("uri")),
    )

    output_bag_value = capture.get("output_bag")
    output_bag_is_absolute = (
        isinstance(output_bag_value, str)
        and bool(output_bag_value)
        and Path(output_bag_value).is_absolute()
    )
    output_bag = (
        _resolved_path(output_bag_value) if output_bag_is_absolute else None
    )
    summary_source = _resolved_path(
        _object(summary.get("source_bag")).get("path")
    )
    normal_source = _resolved_path(
        _object(normal_primary.get("source_bag")).get("path")
    )
    opponent_inputs = _object(opponent.get("inputs"))
    exact("capture_output_bag_absolute", output_bag_is_absolute, True)
    exact("capture_matches_summary_source", output_bag, summary_source)
    exact("capture_matches_normal_source", output_bag, normal_source)
    exact(
        "capture_normal_primary_frames",
        _object(normal_primary.get("source_bag")).get("evaluated_messages"),
        thresholds.visualization_frames_per_dataset,
    )
    exact(
        "capture_normal_sensitivity_frames",
        [
            _object(report.get("source_bag")).get("evaluated_messages")
            for report in normal_sensitivity
            if isinstance(report, dict)
        ],
        [thresholds.visualization_frames_per_dataset]
        * thresholds.minimum_sensitivity_reports,
    )
    exact(
        "capture_matches_opponent_stage_a_source",
        output_bag,
        _resolved_path(opponent_inputs.get("stage_a_bag")),
    )
    exact(
        "capture_matches_opponent_raw_source",
        raw_bag,
        _resolved_path(opponent_inputs.get("raw_bag")),
    )
    exact(
        "capture_opponent_frames",
        _object(opponent.get("aggregate")).get("total_stage_a_frames"),
        thresholds.visualization_frames_per_dataset,
    )

    topic_counts = _object(capture.get("topic_counts"))
    for topic in (
        "/lidar_detection/clustered_non_ground_points",
        "/lidar_detection/segmentation_diagnostics",
        "/lidar_detection/segmentation_latency_ms",
    ):
        exact(
            f"capture_topic_{topic.rsplit('/', 1)[-1]}",
            topic_counts.get(topic),
            thresholds.replay_frames_per_dataset,
        )
    for topic in (
        "/lidar_detection/segmented_points",
        "/lidar_detection/non_ground_points",
        "/lidar_detection/cluster_markers",
    ):
        exact(
            f"capture_visualization_topic_{topic.rsplit('/', 1)[-1]}",
            topic_counts.get(topic),
            thresholds.visualization_frames_per_dataset,
        )

    runtime_binding = _object(capture.get("runtime_binding"))
    exact(
        "capture_stage_a_parameter_overrides",
        runtime_binding.get("stage_a_parameter_overrides"),
        {},
    )
    capture_config = _object(runtime_binding.get("segmentation_config"))
    exact(
        "capture_canonical_config_path",
        _resolved_path(capture_config.get("resolved_path")),
        _resolved_path(canonical_config.get("path")),
    )
    exact(
        "capture_canonical_config_sha256",
        capture_config.get("sha256"),
        canonical_config.get("sha256"),
    )
    expected_launch = _expected_stage_b_launch_command(
        runtime_binding,
        _resolved_path(canonical_config.get("path")),
        ground_pair_distance_m_override=None,
    )
    exact(
        "capture_launch_command_contract_constructed",
        expected_launch is not None,
        True,
    )
    exact(
        "capture_launch_command_exact",
        runtime_binding.get("launch_command"),
        expected_launch if expected_launch is not None else [],
    )
    segmentation_node = _object(
        _object(_object(runtime_binding.get("runtime_package")).get("executables")).get(
            "segmentation_node"
        )
    )
    exact(
        "capture_segmentation_executable_hash_well_formed",
        _valid_sha256(segmentation_node.get("sha256")),
        True,
    )
    return checks


def _expected_stage_b_launch_command(
    runtime_binding: dict[str, Any],
    canonical_stage_a_config_path: str | None,
    *,
    ground_pair_distance_m_override: float | None,
) -> list[str] | None:
    """Reconstruct the only Stage-B launch command accepted as evidence."""

    if canonical_stage_a_config_path is None:
        return None
    stage_a_config = _object(runtime_binding.get("segmentation_config"))
    if (
        stage_a_config.get("selection") != "explicit_override"
        or _resolved_path(stage_a_config.get("resolved_path"))
        != canonical_stage_a_config_path
    ):
        return None
    command = [
        "ros2",
        "launch",
        "lidar_detection",
        "laguna_detection.launch.py",
        "use_sim_time:=true",
        f"stage_a_params_file:={canonical_stage_a_config_path}",
    ]
    stage_b_config = _object(
        runtime_binding.get("vehicle_detection_config")
    )
    stage_b_selection = stage_b_config.get("selection")
    if stage_b_selection == "explicit_override":
        stage_b_path = _resolved_path(stage_b_config.get("resolved_path"))
        if stage_b_path is None:
            return None
        command.append(f"stage_b_params_file:={stage_b_path}")
    elif stage_b_selection != "installed_launch_default":
        return None
    if ground_pair_distance_m_override is not None:
        override = _finite_number(ground_pair_distance_m_override)
        if override is None:
            return None
        command.append(
            "minimum_ground_pair_distance_m_override:=" + repr(override)
        )
    return command


def assess_cross_dataset(
    manifest: dict[str, Any],
    evidence: dict[str, Any],
    thresholds: Thresholds = Thresholds(),
) -> dict[str, Any]:
    """Assess the versioned run2+run1 Laguna cohort, independently per run."""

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

    exact(
        "manifest_schema_version",
        manifest.get("schema_version"),
        ACCEPTANCE_MANIFEST_SCHEMA_VERSION,
    )
    exact(
        "manifest_artifact_kind",
        manifest.get("artifact_kind"),
        ACCEPTANCE_MANIFEST_ARTIFACT_KIND,
    )
    cohort = _object(manifest.get("cohort"))
    exact("cohort_version", cohort.get("version"), ACCEPTANCE_COHORT_VERSION)
    exact(
        "cohort_replay_frames_per_dataset",
        cohort.get("replay_frames_per_dataset"),
        thresholds.replay_frames_per_dataset,
    )
    exact(
        "cohort_visualization_frames_per_dataset",
        cohort.get("visualization_frames_per_dataset"),
        thresholds.visualization_frames_per_dataset,
    )
    exact(
        "cohort_windows_per_dataset",
        cohort.get("windows_per_dataset"),
        thresholds.windows_per_dataset,
    )
    exact(
        "cohort_frames_per_window",
        cohort.get("frames_per_window"),
        thresholds.frames_per_window,
    )
    exact(
        "cohort_window_duration_s",
        cohort.get("window_duration_s"),
        thresholds.window_duration_s,
    )

    dataset_entries = manifest.get("datasets")
    manifest_dataset_ids = (
        [entry.get("dataset_id") for entry in dataset_entries]
        if isinstance(dataset_entries, list)
        and all(isinstance(entry, dict) for entry in dataset_entries)
        else []
    )
    exact(
        "cohort_dataset_ids",
        sorted(manifest_dataset_ids),
        sorted(ACCEPTANCE_DATASET_IDS),
    )
    exact(
        "cohort_dataset_ids_unique",
        len(manifest_dataset_ids) == len(set(manifest_dataset_ids)),
        True,
    )
    manifest_datasets_by_id = {
        entry["dataset_id"]: entry
        for entry in dataset_entries
        if isinstance(entry, dict)
        and isinstance(entry.get("dataset_id"), str)
    } if isinstance(dataset_entries, list) else {}

    canonical_config = _object(manifest.get("canonical_config"))
    exact(
        "canonical_config_hash_well_formed",
        _valid_sha256(canonical_config.get("sha256")),
        True,
    )
    ngrir_expected = _object(manifest.get("ngrir_observed_recovery"))
    exact(
        "manifest_ngrir_observed_recovery_fields",
        sorted(ngrir_expected),
        [
            "enabled",
            "max_range_delta_m",
            "max_same_label_3d_distance_m",
        ],
    )
    exact(
        "manifest_ngrir_observed_recovery_enabled",
        ngrir_expected.get("enabled"),
        True,
    )
    expected_range_delta = _finite_number(
        ngrir_expected.get("max_range_delta_m")
    )
    expected_same_label_distance = _finite_number(
        ngrir_expected.get("max_same_label_3d_distance_m")
    )
    exact(
        "manifest_ngrir_observed_recovery_range_delta_bounded",
        expected_range_delta is not None
        and 0.0 < expected_range_delta
        <= thresholds.maximum_ngrir_observed_recovery_range_delta_m,
        True,
    )
    exact(
        "manifest_ngrir_observed_recovery_same_label_distance_bounded",
        expected_same_label_distance is not None
        and 0.0 < expected_same_label_distance
        <= thresholds.maximum_ngrir_observed_recovery_same_label_3d_distance_m,
        True,
    )
    canonical_config_values = _object(
        evidence.get("canonical_config_values")
    )
    exact(
        "canonical_config_ngrir_observed_recovery",
        canonical_config_values,
        ngrir_expected,
    )
    vertical_cleanup_expected = _object(
        manifest.get("vertical_ground_cleanup")
    )
    exact(
        "manifest_vertical_ground_cleanup_fields",
        sorted(vertical_cleanup_expected),
        [
            "enabled",
            "maximum_ground_height_m",
            "minimum_elevated_cluster_points",
            "minimum_vertical_span_m",
        ],
    )
    exact(
        "manifest_vertical_ground_cleanup_enabled",
        vertical_cleanup_expected.get("enabled"),
        True,
    )
    expected_vertical_span = _finite_number(
        vertical_cleanup_expected.get("minimum_vertical_span_m")
    )
    exact(
        "manifest_vertical_ground_cleanup_span_bounded",
        expected_vertical_span is not None
        and 0.0 < expected_vertical_span
        <= thresholds.maximum_vertical_cleanup_minimum_span_m,
        True,
    )
    exact(
        "manifest_vertical_ground_cleanup_maximum_ground_height_m",
        vertical_cleanup_expected.get("maximum_ground_height_m"),
        thresholds.expected_vertical_cleanup_maximum_ground_height_m,
    )
    exact(
        "manifest_vertical_ground_cleanup_minimum_elevated_cluster_points",
        vertical_cleanup_expected.get("minimum_elevated_cluster_points"),
        thresholds.expected_vertical_cleanup_minimum_elevated_cluster_points,
    )
    exact(
        "canonical_config_vertical_ground_cleanup",
        _object(evidence.get("canonical_vertical_ground_cleanup")),
        vertical_cleanup_expected,
    )
    tooling = _object(manifest.get("tooling"))
    exact("tooling_keys", sorted(tooling), sorted(REQUIRED_TOOLING_PATHS))
    for name in REQUIRED_TOOLING_PATHS:
        reference = _object(tooling.get(name))
        exact(
            f"tooling_{name}_hash_well_formed",
            _valid_sha256(reference.get("sha256")),
            True,
        )

    ground_pair_audit = _object(evidence.get("ground_pair_audit"))
    datasets = _object(evidence.get("datasets"))
    dataset_results: dict[str, Any] = {}
    sensitivity_parameter_sets_by_dataset: dict[str, list[str]] = {}
    primary_parameters_by_dataset: dict[str, str | None] = {}
    raw_bags: list[str | None] = []
    output_bags: list[str | None] = []
    executable_hashes: list[Any] = []
    executable_paths: list[str | None] = []
    decoded_bags: dict[str, str | None] = {}
    decoder_hashes: list[Any] = []
    urdf_hashes: list[Any] = []
    urdf_extrinsics_by_dataset: dict[str, dict[str, Any]] = {}
    recomputed_bag_hashes = _object(
        evidence.get("bag_artifact_manifest_hashes")
    )

    for dataset_id in sorted(ACCEPTANCE_DATASET_IDS):
        manifest_dataset = _object(manifest_datasets_by_id.get(dataset_id))
        dataset = _object(datasets.get(dataset_id))
        assumptions = _object(dataset.get("assumptions"))
        capture = _object(dataset.get("capture_report"))
        summary = _object(dataset.get("summary"))
        normal_primary = _object(dataset.get("normal_primary"))
        normal_sensitivity = dataset.get("normal_sensitivity")
        if not isinstance(normal_sensitivity, list):
            normal_sensitivity = []
        opponent = _object(dataset.get("opponent"))
        capture_inputs = _object(capture.get("inputs"))
        expected_raw_bag_value = manifest_dataset.get("expected_raw_bag")
        expected_decoded_bag_value = manifest_dataset.get(
            "expected_decoded_bag"
        )
        expected_raw_bag_is_absolute = (
            isinstance(expected_raw_bag_value, str)
            and bool(expected_raw_bag_value)
            and Path(expected_raw_bag_value).is_absolute()
        )
        expected_decoded_bag_is_absolute = (
            isinstance(expected_decoded_bag_value, str)
            and bool(expected_decoded_bag_value)
            and Path(expected_decoded_bag_value).is_absolute()
        )
        expected_raw_bag = (
            _resolved_path(expected_raw_bag_value)
            if expected_raw_bag_is_absolute
            else None
        )
        expected_decoded_bag = (
            _resolved_path(expected_decoded_bag_value)
            if expected_decoded_bag_is_absolute
            else None
        )
        exact(
            f"{dataset_id}.manifest_expected_raw_bag_absolute",
            expected_raw_bag_is_absolute,
            True,
        )
        exact(
            f"{dataset_id}.manifest_expected_decoded_bag_absolute",
            expected_decoded_bag_is_absolute,
            True,
        )
        capture_raw_bag = _resolved_path(capture_inputs.get("raw_bag"))
        decoded_bag = _resolved_path(capture_inputs.get("decoded_bag"))
        timing_contract = _object(capture_inputs.get("timing_contract"))
        raw_contract = _object(timing_contract.get("raw"))
        decoded_contract = _object(
            timing_contract.get("decoded")
        )
        exact(
            f"{dataset_id}.capture_matches_manifest_raw_bag",
            capture_raw_bag,
            expected_raw_bag,
        )
        exact(
            f"{dataset_id}.capture_matches_manifest_decoded_bag",
            decoded_bag,
            expected_decoded_bag,
        )
        exact(
            f"{dataset_id}.raw_timing_contract_matches_manifest",
            _resolved_path(raw_contract.get("uri")),
            expected_raw_bag,
        )
        exact(
            f"{dataset_id}.decoded_timing_contract_matches_manifest",
            _resolved_path(decoded_contract.get("uri")),
            expected_decoded_bag,
        )
        live_metadata = _object(
            _object(evidence.get("input_bag_metadata_summaries")).get(
                dataset_id
            )
        )
        exact(
            f"{dataset_id}.live_input_metadata_roles",
            sorted(live_metadata),
            ["decoded", "raw"],
        )
        live_raw_metadata = _object(live_metadata.get("raw"))
        live_decoded_metadata = _object(live_metadata.get("decoded"))
        exact(
            f"{dataset_id}.live_raw_metadata_matches_manifest",
            _resolved_path(live_raw_metadata.get("uri")),
            expected_raw_bag,
        )
        exact(
            f"{dataset_id}.live_decoded_metadata_matches_manifest",
            _resolved_path(live_decoded_metadata.get("uri")),
            expected_decoded_bag,
        )
        recomputed_timing = _recompute_capture_timing(
            live_raw_metadata,
            live_decoded_metadata,
            capture.get("windows"),
        )
        exact(
            f"{dataset_id}.capture_timing_recomputation_available",
            recomputed_timing is not None,
            True,
        )
        expected_timing_contract = (
            recomputed_timing[0] if recomputed_timing is not None else {}
        )
        expected_resolved_windows = (
            recomputed_timing[1] if recomputed_timing is not None else []
        )
        exact(
            f"{dataset_id}.capture_timing_contract_recomputed",
            timing_contract,
            expected_timing_contract,
        )
        exact(
            f"{dataset_id}.capture_windows_recomputed",
            capture.get("windows"),
            expected_resolved_windows,
        )
        decoded_bags[dataset_id] = decoded_bag
        manifest_bag_artifacts = _object(
            manifest_dataset.get("bag_artifacts")
        )
        exact(
            f"{dataset_id}.manifest_bag_artifact_roles",
            sorted(manifest_bag_artifacts),
            ["decoded", "output", "raw"],
        )
        expected_artifact_paths = {
            "raw": expected_raw_bag,
            "decoded": expected_decoded_bag,
            "output": _resolved_path(capture.get("output_bag")),
        }
        dataset_recomputed_hashes = _object(
            recomputed_bag_hashes.get(dataset_id)
        )
        for artifact_role, expected_artifact_path in (
            expected_artifact_paths.items()
        ):
            artifact = _object(
                manifest_bag_artifacts.get(artifact_role)
            )
            artifact_path_value = artifact.get("path")
            artifact_path_is_absolute = (
                isinstance(artifact_path_value, str)
                and bool(artifact_path_value)
                and Path(artifact_path_value).is_absolute()
            )
            artifact_path = (
                _resolved_path(artifact_path_value)
                if artifact_path_is_absolute
                else None
            )
            exact(
                f"{dataset_id}.{artifact_role}_bag_artifact_fields",
                sorted(artifact),
                ["manifest_sha256", "path"],
            )
            exact(
                f"{dataset_id}.{artifact_role}_bag_artifact_path_absolute",
                artifact_path_is_absolute,
                True,
            )
            exact(
                f"{dataset_id}.{artifact_role}_bag_artifact_path",
                artifact_path,
                expected_artifact_path,
            )
            exact(
                f"{dataset_id}.{artifact_role}_bag_artifact_hash_well_formed",
                _valid_sha256(artifact.get("manifest_sha256")),
                True,
            )
            exact(
                f"{dataset_id}.{artifact_role}_bag_artifact_hash_recomputed",
                artifact.get("manifest_sha256"),
                dataset_recomputed_hashes.get(artifact_role),
            )
        exact(
            f"{dataset_id}.assumption_schema_contract",
            _assumption_schema_valid(assumptions),
            True,
        )
        exact(
            f"{dataset_id}.assumption_matches_decoded_bag",
            _resolved_path(_object(assumptions.get("bag")).get("uri")),
            decoded_bag,
        )
        assumption_bag = _object(assumptions.get("bag"))
        exact(
            f"{dataset_id}.assumption_matches_decoded_contract_uri",
            _resolved_path(assumption_bag.get("uri")),
            _resolved_path(decoded_contract.get("uri")),
        )
        exact(
            f"{dataset_id}.assumption_matches_decoded_message_count",
            assumption_bag.get("message_count"),
            decoded_contract.get("message_count"),
        )
        assumption_topics = {
            topic: {
                "message_count": _object(report).get("message_count"),
                "message_type": _object(report).get("type"),
            }
            for topic, report in _object(assumption_bag.get("topics")).items()
        }
        decoded_topics = _object(decoded_contract.get("topics"))
        decoded_topic_projection = {
            topic: {
                "message_count": _object(report).get("message_count"),
                "message_type": _object(report).get("message_type"),
            }
            for topic, report in decoded_topics.items()
        }
        exact(
            f"{dataset_id}.assumption_matches_decoded_topics",
            assumption_topics,
            decoded_topic_projection,
        )
        exact(
            f"{dataset_id}.decoded_topic_serialization_formats",
            {
                topic: _object(report).get("serialization_format")
                for topic, report in decoded_topics.items()
            },
            {topic: "cdr" for topic in LIDAR_TOPICS.values()},
        )
        perception_ws = _object(assumptions.get("perception_ws"))
        assumption_source_hashes = _object(
            _object(evidence.get("assumption_source_hashes")).get(
                dataset_id
            )
        )
        exact(
            f"{dataset_id}.assumption_decoder_path",
            _resolved_path(perception_ws.get("decoder_path")),
            str(EXPECTED_PERCEPTION_WS_DECODER_PATH.resolve()),
        )
        exact(
            f"{dataset_id}.assumption_decode_config_path",
            _resolved_path(perception_ws.get("decode_config_path")),
            str(EXPECTED_DECODE_CONFIG_PATHS[dataset_id].resolve()),
        )
        exact(
            f"{dataset_id}.assumption_decoder_hash_well_formed",
            _valid_sha256(perception_ws.get("decoder_sha256")),
            True,
        )
        exact(
            f"{dataset_id}.assumption_decoder_expected_sha256",
            perception_ws.get("decoder_sha256"),
            EXPECTED_PERCEPTION_WS_DECODER_SHA256,
        )
        exact(
            f"{dataset_id}.assumption_decoder_sha256_recomputed",
            perception_ws.get("decoder_sha256"),
            assumption_source_hashes.get("decoder"),
        )
        exact(
            f"{dataset_id}.assumption_decode_config_sha256_recomputed",
            perception_ws.get("decode_config_sha256"),
            assumption_source_hashes.get("decode_config"),
        )
        decoder_hashes.append(perception_ws.get("decoder_sha256"))
        urdf = _object(assumptions.get("urdf"))
        exact(
            f"{dataset_id}.assumption_urdf_path",
            _resolved_path(urdf.get("path")),
            str(EXPECTED_AV24_URDF_PATH.resolve()),
        )
        exact(
            f"{dataset_id}.assumption_urdf_sha256_recomputed",
            urdf.get("sha256"),
            assumption_source_hashes.get("urdf"),
        )
        urdf_hashes.append(urdf.get("sha256"))
        urdf_extrinsics_by_dataset[dataset_id] = (
            _assumption_urdf_extrinsics(assumptions)
        )
        exact(
            f"{dataset_id}.normal_sensitivity_exact_report_count",
            len(normal_sensitivity),
            thresholds.minimum_sensitivity_reports,
        )
        output_bag_stamps = _object(
            evidence.get("output_bag_semantic_stamps")
        ).get(dataset_id)
        output_stamps_valid = (
            isinstance(output_bag_stamps, list)
            and len(output_bag_stamps)
            == thresholds.visualization_frames_per_dataset
            and all(
                _non_negative_integer(stamp) is not None
                for stamp in output_bag_stamps
            )
            and output_bag_stamps == sorted(set(output_bag_stamps))
        )
        exact(
            f"{dataset_id}.output_bag_semantic_stamp_count",
            len(output_bag_stamps)
            if isinstance(output_bag_stamps, list)
            else None,
            thresholds.visualization_frames_per_dataset,
        )
        exact(
            f"{dataset_id}.output_bag_semantic_stamps_valid",
            output_stamps_valid,
            True,
        )
        frozen_stamp_cohort = (
            output_bag_stamps
            if output_stamps_valid
            else None
        )
        exact(
            f"{dataset_id}.normal_primary_matches_frozen_output_stamps",
            _report_frame_stamps(normal_primary),
            frozen_stamp_cohort,
        )
        exact(
            f"{dataset_id}.normal_sensitivity_matches_frozen_output_stamps",
            [_report_frame_stamps(report) for report in normal_sensitivity],
            [frozen_stamp_cohort] * len(normal_sensitivity),
        )
        exact(
            f"{dataset_id}.opponent_matches_frozen_output_stamps",
            _report_frame_stamps(opponent),
            frozen_stamp_cohort,
        )

        dataset_result = assess(
            assumptions,
            summary,
            summary,
            normal_primary,
            normal_sensitivity,
            opponent,
            ground_pair_audit,
            thresholds,
            ngrir_expected,
            vertical_cleanup_expected,
        )
        for name, check in dataset_result["checks"].items():
            checks[f"{dataset_id}.{name}"] = check
        capture_checks = _capture_contract_checks(
            capture,
            summary,
            normal_primary,
            normal_sensitivity,
            opponent,
            canonical_config,
            thresholds,
        )
        for name, check in capture_checks.items():
            checks[f"{dataset_id}.{name}"] = check

        primary_parameters = _semantic_normal_parameters(
            normal_primary.get("parameters")
        )
        primary_parameters_by_dataset[dataset_id] = (
            json.dumps(primary_parameters, sort_keys=True, separators=(",", ":"))
            if isinstance(primary_parameters, dict)
            else None
        )
        sensitivity_parameter_sets_by_dataset[dataset_id] = sorted(
            json.dumps(
                _semantic_normal_parameters(report.get("parameters")),
                sort_keys=True,
                separators=(",", ":"),
            )
            for report in normal_sensitivity
            if isinstance(report, dict) and isinstance(report.get("parameters"), dict)
        )
        raw_bags.append(_resolved_path(capture_inputs.get("raw_bag")))
        output_bags.append(_resolved_path(capture.get("output_bag")))
        runtime_package = _object(
            _object(capture.get("runtime_binding")).get("runtime_package")
        )
        segmentation_node = _object(
            _object(runtime_package.get("executables")).get("segmentation_node")
        )
        executable_hashes.append(segmentation_node.get("sha256"))
        executable_paths.append(
            _resolved_path(segmentation_node.get("resolved_path"))
        )
        exact(
            f"{dataset_id}.capture_segmentation_executable_sha256_recomputed",
            segmentation_node.get("sha256"),
            _object(evidence.get("runtime_executable_hashes")).get(dataset_id),
        )
        dataset_results[dataset_id] = {
            "accepted": dataset_result["accepted"]
            and all(check["passed"] for check in capture_checks.values()),
            "normal_sensitivity_summary": dataset_result[
                "normal_sensitivity_summary"
            ],
        }

        expected_default = json.dumps(
            NORMAL_DEFAULT_SEMANTIC_PARAMETERS,
            sort_keys=True,
            separators=(",", ":"),
        )
        exact(
            f"{dataset_id}.normal_primary_is_frozen_default",
            primary_parameters_by_dataset[dataset_id],
            expected_default,
        )
        expected_sensitivity = sorted(
            json.dumps(parameters, sort_keys=True, separators=(",", ":"))
            for parameters in NORMAL_SENSITIVITY_SEMANTIC_PARAMETERS.values()
        )
        exact(
            f"{dataset_id}.normal_sensitivity_frozen_semantic_set",
            sensitivity_parameter_sets_by_dataset[dataset_id],
            expected_sensitivity,
        )

    exact(
        "cross_dataset_primary_parameters_identical",
        len(set(primary_parameters_by_dataset.values())) == 1
        and None not in primary_parameters_by_dataset.values(),
        True,
    )
    exact(
        "cross_dataset_sensitivity_parameter_sets_identical",
        len(
            {
                tuple(parameters)
                for parameters in sensitivity_parameter_sets_by_dataset.values()
            }
        )
        == 1,
        True,
    )
    exact(
        "cross_dataset_raw_bags_distinct",
        all(path is not None for path in raw_bags)
        and len(set(raw_bags)) == len(ACCEPTANCE_DATASET_IDS),
        True,
    )
    exact(
        "cross_dataset_decoded_bags_distinct",
        all(path is not None for path in decoded_bags.values())
        and len(set(decoded_bags.values())) == len(ACCEPTANCE_DATASET_IDS),
        True,
    )
    exact(
        "cross_dataset_output_bags_distinct",
        all(path is not None for path in output_bags)
        and len(set(output_bags)) == len(ACCEPTANCE_DATASET_IDS),
        True,
    )
    exact(
        "cross_dataset_segmentation_executable_identical",
        len(set(executable_hashes)) == 1
        and all(_valid_sha256(value) for value in executable_hashes),
        True,
    )
    exact(
        "cross_dataset_segmentation_executable_path_identical",
        all(path is not None for path in executable_paths)
        and len(set(executable_paths)) == 1,
        True,
    )
    exact(
        "cross_dataset_decoder_hash_identical",
        len(set(decoder_hashes)) == 1
        and all(_valid_sha256(value) for value in decoder_hashes),
        True,
    )
    exact(
        "cross_dataset_urdf_hash_identical",
        len(set(urdf_hashes)) == 1
        and all(_valid_sha256(value) for value in urdf_hashes),
        True,
    )
    exact(
        "cross_dataset_urdf_extrinsics_identical",
        len(
            {
                json.dumps(value, sort_keys=True, separators=(",", ":"))
                for value in urdf_extrinsics_by_dataset.values()
            }
        )
        == 1,
        True,
    )
    exact(
        "canonical_config_extrinsics_match_assumptions",
        _extrinsics_close(
            _object(evidence.get("canonical_extrinsics")),
            next(iter(urdf_extrinsics_by_dataset.values()), {}),
        ),
        True,
    )

    shared_evidence = _object(manifest.get("shared_evidence"))
    ground_pair_dataset_id = shared_evidence.get("ground_pair_dataset_id")
    exact(
        "ground_pair_dataset_id_valid",
        ground_pair_dataset_id in ACCEPTANCE_DATASET_IDS,
        True,
    )
    exact(
        "ground_pair_source_matches_declared_dataset",
        _resolved_path(
            _object(ground_pair_audit.get("source_window")).get("source_bag")
        ),
        decoded_bags.get(ground_pair_dataset_id),
    )
    exact(
        "ground_pair_temporal_contract",
        ground_pair_audit.get("temporal_contract"),
        GROUND_PAIR_TEMPORAL_CONTRACT,
    )
    ground_source_window = _object(ground_pair_audit.get("source_window"))
    observed_source_window = _object(
        evidence.get("ground_source_window_observed")
    )
    exact(
        "ground_pair_source_window_fields",
        sorted(ground_source_window),
        [
            "duration_s",
            "mcap_files",
            "metadata_sha256",
            "qos_profile",
            "qos_profile_sha256",
            "source_bag",
            "start_offset_s",
            "topics",
        ],
    )
    for field in (
        "source_bag",
        "metadata_sha256",
        "mcap_files",
        "qos_profile",
        "qos_profile_sha256",
        "topics",
    ):
        exact(
            f"ground_pair_source_window_{field}_recomputed",
            ground_source_window.get(field),
            observed_source_window.get(field),
        )
    ground_runtime = _object(ground_pair_audit.get("runtime_provenance"))
    exact(
        "ground_pair_runtime_provenance_fields",
        sorted(ground_runtime),
        [
            "artifacts",
            "canonical_config",
            "capture_reports",
            "segmentation_executable",
        ],
    )
    ground_executable = _object(
        ground_runtime.get("segmentation_executable")
    )
    exact(
        "ground_pair_executable_path",
        _resolved_path(ground_executable.get("path")),
        executable_paths[0] if executable_paths else None,
    )
    exact(
        "ground_pair_executable_sha256",
        ground_executable.get("sha256"),
        executable_hashes[0] if executable_hashes else None,
    )
    exact(
        "ground_pair_executable_sha256_recomputed",
        ground_executable.get("sha256"),
        evidence.get("ground_executable_hash"),
    )
    ground_config = _object(ground_runtime.get("canonical_config"))
    exact(
        "ground_pair_canonical_config_path",
        _resolved_path(ground_config.get("path")),
        _resolved_path(canonical_config.get("path")),
    )
    exact(
        "ground_pair_canonical_config_sha256",
        ground_config.get("sha256"),
        canonical_config.get("sha256"),
    )
    ground_artifacts = _object(ground_runtime.get("artifacts"))
    ground_report_thresholds = _object(ground_pair_audit.get("thresholds"))
    artifact_names = {"zero_threshold_reference", "baseline", "guarded"}
    exact(
        "ground_pair_artifact_names",
        sorted(ground_artifacts),
        sorted(artifact_names),
    )
    artifact_paths: list[str | None] = []
    recomputed_artifact_hashes = _object(
        evidence.get("ground_artifact_manifest_hashes")
    )
    for artifact_name in sorted(artifact_names):
        artifact = _object(ground_artifacts.get(artifact_name))
        artifact_path = _resolved_path(artifact.get("path"))
        artifact_paths.append(artifact_path)
        exact(
            f"ground_pair_{artifact_name}_fields",
            sorted(artifact),
            [
                "ground_pair_distance_m_override",
                "manifest_sha256",
                "path",
            ],
        )
        if artifact_name == "zero_threshold_reference":
            expected_override = 0.0
        elif artifact_name == "baseline":
            expected_override = ground_report_thresholds.get(
                "baseline_distance_m"
            )
        else:
            expected_override = ground_report_thresholds.get(
                "guarded_distance_m"
            )
        exact(
            f"ground_pair_{artifact_name}_distance_override",
            artifact.get("ground_pair_distance_m_override"),
            expected_override,
        )
        exact(
            f"ground_pair_{artifact_name}_path_absolute",
            artifact_path is not None
            and isinstance(artifact.get("path"), str)
            and Path(artifact["path"]).is_absolute(),
            True,
        )
        exact(
            f"ground_pair_{artifact_name}_manifest_sha256_well_formed",
            _valid_sha256(artifact.get("manifest_sha256")),
            True,
        )
        exact(
            f"ground_pair_{artifact_name}_manifest_sha256_recomputed",
            artifact.get("manifest_sha256"),
            recomputed_artifact_hashes.get(artifact_name),
        )
    exact(
        "ground_pair_artifact_paths_distinct",
        all(path is not None for path in artifact_paths)
        and len(set(artifact_paths)) == len(artifact_names),
        True,
    )

    capture_provenance = _object(ground_runtime.get("capture_reports"))
    capture_references = _object(capture_provenance.get("reports"))
    exact(
        "ground_pair_capture_provenance_fields",
        sorted(capture_provenance),
        [
            "cohort_sha256",
            "decoded_bag",
            "duration_s",
            "raw_bag",
            "reports",
            "start_offset_s",
        ],
    )
    exact(
        "ground_pair_capture_cohort_sha256_well_formed",
        _valid_sha256(capture_provenance.get("cohort_sha256")),
        True,
    )
    exact(
        "ground_pair_capture_report_roles",
        sorted(capture_references),
        sorted(artifact_names),
    )
    ground_dataset_capture = _object(
        _object(datasets.get(ground_pair_dataset_id)).get("capture_report")
    )
    ground_dataset_inputs = _object(ground_dataset_capture.get("inputs"))
    exact(
        "ground_pair_capture_decoded_bag",
        _resolved_path(capture_provenance.get("decoded_bag")),
        decoded_bags.get(ground_pair_dataset_id),
    )
    exact(
        "ground_pair_capture_raw_bag",
        _resolved_path(capture_provenance.get("raw_bag")),
        _resolved_path(ground_dataset_inputs.get("raw_bag")),
    )
    exact(
        "ground_pair_capture_source_start_offset_s",
        capture_provenance.get("start_offset_s"),
        ground_source_window.get("start_offset_s"),
    )
    exact(
        "ground_pair_capture_source_duration_s",
        capture_provenance.get("duration_s"),
        ground_source_window.get("duration_s"),
    )
    recomputed_capture_hashes = _object(
        evidence.get("ground_capture_report_hashes")
    )
    loaded_capture_reports = _object(
        evidence.get("ground_capture_reports")
    )
    ground_live_metadata = _object(
        _object(evidence.get("input_bag_metadata_summaries")).get(
            ground_pair_dataset_id
        )
    )
    capture_paths: list[str | None] = []
    capture_cohort_hashes: list[str] = []
    for capture_role in sorted(artifact_names):
        reference = _object(capture_references.get(capture_role))
        capture_path = _resolved_path(reference.get("path"))
        capture_paths.append(capture_path)
        expected_override = (
            ground_report_thresholds.get("guarded_distance_m")
            if capture_role == "guarded"
            else ground_report_thresholds.get("baseline_distance_m")
        )
        artifact = _object(ground_artifacts.get(capture_role))
        exact(
            f"ground_pair_{capture_role}_capture_reference_fields",
            sorted(reference),
            [
                "ground_pair_distance_m_override",
                "output_bag",
                "path",
                "sha256",
            ],
        )
        exact(
            f"ground_pair_{capture_role}_capture_hash_well_formed",
            _valid_sha256(reference.get("sha256")),
            True,
        )
        exact(
            f"ground_pair_{capture_role}_capture_hash_recomputed",
            reference.get("sha256"),
            recomputed_capture_hashes.get(capture_role),
        )
        exact(
            f"ground_pair_{capture_role}_capture_output_bag",
            _resolved_path(reference.get("output_bag")),
            _resolved_path(artifact.get("path")),
        )
        exact(
            f"ground_pair_{capture_role}_capture_override",
            reference.get("ground_pair_distance_m_override"),
            expected_override,
        )
        capture_report = _object(loaded_capture_reports.get(capture_role))
        exact(
            f"ground_pair_{capture_role}_capture_status",
            {
                "schema_version": capture_report.get("schema_version"),
                "artifact_kind": capture_report.get("artifact_kind"),
                "pipeline": capture_report.get("pipeline"),
                "execution_mode": capture_report.get("execution_mode"),
                "capture_completed": capture_report.get("capture_completed"),
                "execution_status": capture_report.get("execution_status"),
                "accepted": capture_report.get("accepted"),
            },
            {
                "schema_version": CAPTURE_REPORT_SCHEMA_VERSION,
                "artifact_kind": CAPTURE_REPORT_ARTIFACT_KIND,
                "pipeline": "stage-b",
                "execution_mode": "standalone",
                "capture_completed": True,
                "execution_status": "CAPTURE_COMPLETE",
                "accepted": True,
            },
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_output",
            _resolved_path(capture_report.get("output_bag")),
            _resolved_path(artifact.get("path")),
        )
        capture_inputs = _object(capture_report.get("inputs"))
        exact(
            f"ground_pair_{capture_role}_capture_report_inputs",
            {
                "raw_bag": _resolved_path(capture_inputs.get("raw_bag")),
                "decoded_bag": _resolved_path(
                    capture_inputs.get("decoded_bag")
                ),
            },
            {
                "raw_bag": _resolved_path(
                    capture_provenance.get("raw_bag")
                ),
                "decoded_bag": _resolved_path(
                    capture_provenance.get("decoded_bag")
                ),
            },
        )
        capture_windows = capture_report.get("windows")
        capture_window = (
            capture_windows[0]
            if isinstance(capture_windows, list)
            and len(capture_windows) == 1
            and isinstance(capture_windows[0], dict)
            else {}
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_window",
            {
                "decoded_offset_s": capture_window.get("decoded_offset_s"),
                "duration_s": capture_window.get("duration_s"),
                "expected_frames": capture_window.get("expected_frames"),
            },
            {
                "decoded_offset_s": capture_provenance.get(
                    "start_offset_s"
                ),
                "duration_s": capture_provenance.get("duration_s"),
                "expected_frames": ground_report_thresholds.get(
                    "minimum_frames"
                ),
            },
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_timing_frames",
            _object(capture_inputs.get("timing_contract")).get(
                "expected_frames"
            ),
            ground_report_thresholds.get("minimum_frames"),
        )
        recomputed_ground_timing = _recompute_capture_timing(
            _object(ground_live_metadata.get("raw")),
            _object(ground_live_metadata.get("decoded")),
            capture_windows,
        )
        exact(
            f"ground_pair_{capture_role}_capture_timing_"
            "recomputation_available",
            recomputed_ground_timing is not None,
            True,
        )
        expected_ground_timing_contract = (
            recomputed_ground_timing[0]
            if recomputed_ground_timing is not None
            else {}
        )
        expected_ground_windows = (
            recomputed_ground_timing[1]
            if recomputed_ground_timing is not None
            else []
        )
        exact(
            f"ground_pair_{capture_role}_capture_timing_contract_"
            "recomputed",
            _object(capture_inputs.get("timing_contract")),
            expected_ground_timing_contract,
        )
        exact(
            f"ground_pair_{capture_role}_capture_windows_recomputed",
            capture_windows,
            expected_ground_windows,
        )
        capture_runtime = _object(capture_report.get("runtime_binding"))
        capture_config = _object(
            capture_runtime.get("segmentation_config")
        )
        capture_executable = _object(
            _object(
                _object(capture_runtime.get("runtime_package")).get(
                    "executables"
                )
            ).get("segmentation_node")
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_runtime",
            {
                "config_path": _resolved_path(
                    capture_config.get("resolved_path")
                ),
                "config_sha256": capture_config.get("sha256"),
                "executable_path": _resolved_path(
                    capture_executable.get("resolved_path")
                ),
                "executable_sha256": capture_executable.get("sha256"),
            },
            {
                "config_path": _resolved_path(ground_config.get("path")),
                "config_sha256": ground_config.get("sha256"),
                "executable_path": _resolved_path(
                    ground_executable.get("path")
                ),
                "executable_sha256": ground_executable.get("sha256"),
            },
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_override",
            _object(
                capture_runtime.get("stage_a_parameter_overrides")
            ),
            {
                "segmentation.minimum_ground_pair_distance_m": (
                    expected_override
                )
            },
        )
        launch_command = capture_runtime.get("launch_command")
        expected_launch_prefix = [
            "ros2",
            "launch",
            "lidar_detection",
            "laguna_detection.launch.py",
            "use_sim_time:=true",
        ]
        prefix = "minimum_ground_pair_distance_m_override:="
        launch_overrides = (
            [
                item[len(prefix) :]
                for item in launch_command
                if isinstance(item, str) and item.startswith(prefix)
            ]
            if isinstance(launch_command, list)
            else []
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_launch_prefix",
            launch_command[: len(expected_launch_prefix)]
            if isinstance(launch_command, list)
            else None,
            expected_launch_prefix,
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_launch_override",
            len(launch_overrides) == 1
            and _finite_number_or_text(launch_overrides[0]) == _finite_number(
                expected_override
            ),
            True,
        )
        expected_ground_launch = _expected_stage_b_launch_command(
            capture_runtime,
            _resolved_path(ground_config.get("path")),
            ground_pair_distance_m_override=_finite_number(
                expected_override
            ),
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_launch_constructed",
            expected_ground_launch is not None,
            True,
        )
        exact(
            f"ground_pair_{capture_role}_capture_report_launch_exact",
            launch_command,
            (
                expected_ground_launch
                if expected_ground_launch is not None
                else []
            ),
        )
        cohort_payload = {
            "raw_bag": _resolved_path(capture_inputs.get("raw_bag")),
            "decoded_bag": _resolved_path(capture_inputs.get("decoded_bag")),
            "window": capture_window,
            "timing_contract": capture_inputs.get("timing_contract"),
        }
        capture_cohort_hashes.append(
            hashlib.sha256(
                json.dumps(
                    cohort_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                ).encode("ascii")
            ).hexdigest()
        )
    exact(
        "ground_pair_capture_report_paths_distinct",
        all(path is not None for path in capture_paths)
        and len(set(capture_paths)) == len(artifact_names),
        True,
    )
    exact(
        "ground_pair_capture_report_cohort_identical",
        len(set(capture_cohort_hashes)) == 1
        and capture_cohort_hashes
        == [capture_provenance.get("cohort_sha256")] * len(artifact_names),
        True,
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
        "schema_version": CROSS_DATASET_ACCEPTANCE_SCHEMA_VERSION,
        "artifact_kind": "stage_a_cross_dataset_acceptance",
        "stage": "A - Point Cloud Segmentation",
        "cohort_version": ACCEPTANCE_COHORT_VERSION,
        "accepted": not failures,
        "thresholds": asdict(thresholds),
        "datasets": dataset_results,
        "checks": checks,
        "failures": failures,
    }


def argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Combine the versioned run2+run1 fail-closed Stage A Laguna "
            "acceptance cohort."
        )
    )
    parser.add_argument("--evidence-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser


def _bound_path(
    reference: Any,
    *,
    description: str,
    required_path: Path | None = None,
) -> tuple[Path, str]:
    """Resolve one manifest reference and verify its full-file SHA-256."""

    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError(
            f"{description} must contain exactly path and sha256"
        )
    path_value = reference.get("path")
    expected_hash = reference.get("sha256")
    if not isinstance(path_value, str) or not Path(path_value).is_absolute():
        raise ValueError(f"{description} path must be absolute")
    if not _valid_sha256(expected_hash):
        raise ValueError(f"{description} sha256 is malformed")
    path = Path(path_value).resolve()
    if required_path is not None and path != required_path.resolve():
        raise ValueError(
            f"{description} must bind {required_path.resolve()}, got {path}"
        )
    observed_hash = _sha256(path)
    if observed_hash != expected_hash:
        raise ValueError(
            f"{description} hash mismatch: expected {expected_hash}, "
            f"observed {observed_hash}"
        )
    return path, observed_hash


def _load_manifest_evidence(
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Load every manifest artifact only after its path/hash binding passes."""

    repository = Path(__file__).resolve().parents[1]
    inputs: list[dict[str, str]] = []

    def load_reference(reference: Any, description: str) -> dict[str, Any]:
        path, digest = _bound_path(reference, description=description)
        inputs.append({"role": description, "path": str(path), "sha256": digest})
        return load_report(path)

    canonical_config = _object(manifest.get("canonical_config"))
    config_path, config_hash = _bound_path(
        canonical_config,
        description="canonical_config",
        required_path=repository / "config" / "laguna_segmentation.yaml",
    )
    inputs.append(
        {
            "role": "canonical_config",
            "path": str(config_path),
            "sha256": config_hash,
        }
    )
    config_document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_parameters = _object(
        _object(_object(config_document).get("laguna_segmentation")).get(
            "ros__parameters"
        )
    )
    config_recovery = _object(
        _object(config_parameters.get("segmentation")).get(
            "ngrir_observed_recovery"
        )
    )
    canonical_config_values = {
        "enabled": config_recovery.get("enabled"),
        "max_range_delta_m": config_recovery.get("max_range_delta_m"),
        "max_same_label_3d_distance_m": config_recovery.get(
            "max_same_label_3d_distance_m"
        ),
    }
    config_sensors = _object(config_parameters.get("sensors"))
    canonical_extrinsics: dict[str, Any] = {}
    for sensor in LIDAR_TOPICS:
        values = _object(config_sensors.get(sensor)).get("extrinsic_xyz_rpy")
        canonical_extrinsics[sensor] = {
            "xyz": values[:3] if isinstance(values, list) else None,
            "rpy": values[3:] if isinstance(values, list) else None,
        }
    config_vertical_cleanup = _object(
        _object(config_parameters.get("merge")).get("vertical_ground_cleanup")
    )
    canonical_vertical_cleanup = {
        "enabled": config_vertical_cleanup.get("enabled"),
        "minimum_vertical_span_m": config_vertical_cleanup.get(
            "minimum_vertical_span_m"
        ),
        "maximum_ground_height_m": config_vertical_cleanup.get(
            "maximum_ground_height_m"
        ),
        "minimum_elevated_cluster_points": config_vertical_cleanup.get(
            "minimum_elevated_cluster_points"
        ),
    }

    tooling = _object(manifest.get("tooling"))
    if set(tooling) != set(REQUIRED_TOOLING_PATHS):
        raise ValueError(
            "tooling must contain exactly "
            + ", ".join(sorted(REQUIRED_TOOLING_PATHS))
        )
    for name, relative_path in REQUIRED_TOOLING_PATHS.items():
        path, digest = _bound_path(
            tooling.get(name),
            description=f"tooling.{name}",
            required_path=repository / relative_path,
        )
        inputs.append(
            {"role": f"tooling.{name}", "path": str(path), "sha256": digest}
        )

    shared = _object(manifest.get("shared_evidence"))
    if set(shared) != {"ground_pair_audit", "ground_pair_dataset_id"}:
        raise ValueError(
            "shared_evidence must contain exactly ground_pair_audit and "
            "ground_pair_dataset_id"
        )
    ground_pair_audit = load_reference(
        shared.get("ground_pair_audit"), "ground_pair_audit"
    )
    ground_artifacts = _object(
        _object(ground_pair_audit.get("runtime_provenance")).get("artifacts")
    )
    ground_artifact_manifest_hashes: dict[str, str] = {}
    for artifact_name in ("zero_threshold_reference", "baseline", "guarded"):
        artifact = _object(ground_artifacts.get(artifact_name))
        path_value = artifact.get("path")
        if not isinstance(path_value, str) or not Path(path_value).is_absolute():
            raise ValueError(
                f"ground_pair_audit {artifact_name} path must be absolute"
            )
        ground_artifact_manifest_hashes[artifact_name] = _bag_manifest_sha256(
            Path(path_value)
        )
    ground_capture_provenance = _object(
        _object(ground_pair_audit.get("runtime_provenance")).get(
            "capture_reports"
        )
    )
    ground_capture_references = _object(
        ground_capture_provenance.get("reports")
    )
    ground_capture_report_hashes: dict[str, str] = {}
    ground_capture_reports: dict[str, dict[str, Any]] = {}
    for capture_role in ("zero_threshold_reference", "baseline", "guarded"):
        reference = _object(ground_capture_references.get(capture_role))
        capture_path, capture_hash = _bound_path(
            {
                "path": reference.get("path"),
                "sha256": reference.get("sha256"),
            },
            description=f"ground_pair_capture_report.{capture_role}",
        )
        inputs.append(
            {
                "role": f"ground_pair_capture_report.{capture_role}",
                "path": str(capture_path),
                "sha256": capture_hash,
            }
        )
        ground_capture_report_hashes[capture_role] = capture_hash
        ground_capture_reports[capture_role] = load_report(capture_path)
    ground_executable = _object(
        _object(ground_pair_audit.get("runtime_provenance")).get(
            "segmentation_executable"
        )
    )
    ground_executable_path = ground_executable.get("path")
    if (
        not isinstance(ground_executable_path, str)
        or not Path(ground_executable_path).is_absolute()
    ):
        raise ValueError(
            "ground_pair_audit segmentation executable path must be absolute"
        )
    ground_executable_hash = _sha256(Path(ground_executable_path))
    ground_source_window = _object(ground_pair_audit.get("source_window"))
    ground_source_path_value = ground_source_window.get("source_bag")
    if (
        not isinstance(ground_source_path_value, str)
        or not Path(ground_source_path_value).is_absolute()
    ):
        raise ValueError("ground_pair_audit source bag path must be absolute")
    ground_source_path = Path(ground_source_path_value).resolve()
    ground_source_metadata = ground_source_path / "metadata.yaml"
    ground_source_mcaps = sorted(ground_source_path.glob("*.mcap"))
    if not ground_source_metadata.is_file() or not ground_source_mcaps:
        raise ValueError(
            "ground_pair_audit source bag must be a finalized MCAP bag"
        )
    expected_qos_path = (
        repository / "config" / "laguna_replay_reliable_qos.yaml"
    ).resolve()
    expected_qos_hash = _sha256(expected_qos_path)
    inputs.append(
        {
            "role": "ground_pair_qos_profile",
            "path": str(expected_qos_path),
            "sha256": expected_qos_hash,
        }
    )
    ground_source_window_observed = {
        "source_bag": str(ground_source_path),
        "metadata_sha256": _sha256(ground_source_metadata),
        "mcap_files": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in ground_source_mcaps
        ],
        "qos_profile": str(expected_qos_path),
        "qos_profile_sha256": expected_qos_hash,
        "topics": list(LIDAR_TOPICS.values()),
    }
    evidence: dict[str, Any] = {
        "ground_pair_audit": ground_pair_audit,
        "canonical_config_values": canonical_config_values,
        "canonical_vertical_ground_cleanup": canonical_vertical_cleanup,
        "canonical_extrinsics": canonical_extrinsics,
        "ground_artifact_manifest_hashes": ground_artifact_manifest_hashes,
        "ground_capture_report_hashes": ground_capture_report_hashes,
        "ground_capture_reports": ground_capture_reports,
        "ground_source_window_observed": ground_source_window_observed,
        "ground_executable_hash": ground_executable_hash,
        "runtime_executable_hashes": {},
        "bag_artifact_manifest_hashes": {},
        "input_bag_metadata_summaries": {},
        "assumption_source_hashes": {},
        "output_bag_semantic_stamps": {},
        "datasets": {},
    }
    bag_hash_cache: dict[Path, str] = {}
    bag_metadata_cache: dict[Path, dict[str, Any]] = {}

    dataset_entries = manifest.get("datasets")
    if not isinstance(dataset_entries, list):
        raise ValueError("datasets must be a list")
    for entry in dataset_entries:
        if not isinstance(entry, dict):
            raise ValueError("every dataset manifest entry must be an object")
        dataset_id = entry.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("every dataset requires a non-empty dataset_id")
        if dataset_id in evidence["datasets"]:
            raise ValueError(f"duplicate dataset_id {dataset_id}")
        required_keys = {
            "bag_artifacts",
            "dataset_id",
            "expected_raw_bag",
            "expected_decoded_bag",
            "assumptions",
            "capture_report",
            "summary",
            "normal_primary",
            "normal_sensitivity",
            "opponent",
        }
        if set(entry) != required_keys:
            raise ValueError(
                f"dataset {dataset_id} must contain exactly "
                + ", ".join(sorted(required_keys))
            )
        for bag_key in ("expected_raw_bag", "expected_decoded_bag"):
            bag_value = entry.get(bag_key)
            if (
                not isinstance(bag_value, str)
                or not bag_value
                or not Path(bag_value).is_absolute()
            ):
                raise ValueError(
                    f"dataset {dataset_id} {bag_key} must be an absolute path"
                )
        bag_artifacts = entry.get("bag_artifacts")
        if not isinstance(bag_artifacts, dict) or set(bag_artifacts) != {
            "raw",
            "decoded",
            "output",
        }:
            raise ValueError(
                f"dataset {dataset_id} bag_artifacts must contain exactly "
                "raw, decoded, and output"
            )
        evidence["bag_artifact_manifest_hashes"][dataset_id] = {}
        evidence["input_bag_metadata_summaries"][dataset_id] = {}
        for artifact_role in ("raw", "decoded", "output"):
            artifact = bag_artifacts.get(artifact_role)
            if not isinstance(artifact, dict) or set(artifact) != {
                "path",
                "manifest_sha256",
            }:
                raise ValueError(
                    f"dataset {dataset_id} bag_artifacts.{artifact_role} "
                    "must contain exactly path and manifest_sha256"
                )
            artifact_path_value = artifact.get("path")
            expected_manifest_hash = artifact.get("manifest_sha256")
            if (
                not isinstance(artifact_path_value, str)
                or not artifact_path_value
                or not Path(artifact_path_value).is_absolute()
            ):
                raise ValueError(
                    f"dataset {dataset_id} bag_artifacts.{artifact_role} "
                    "path must be absolute"
                )
            if not _valid_sha256(expected_manifest_hash):
                raise ValueError(
                    f"dataset {dataset_id} bag_artifacts.{artifact_role} "
                    "manifest_sha256 is malformed"
                )
            artifact_path = Path(artifact_path_value).resolve()
            observed_manifest_hash = bag_hash_cache.get(artifact_path)
            if observed_manifest_hash is None:
                observed_manifest_hash = _bag_manifest_sha256(artifact_path)
                bag_hash_cache[artifact_path] = observed_manifest_hash
            evidence["bag_artifact_manifest_hashes"][dataset_id][
                artifact_role
            ] = observed_manifest_hash
            if artifact_role in {"raw", "decoded"}:
                metadata_summary = bag_metadata_cache.get(artifact_path)
                if metadata_summary is None:
                    metadata_summary = _read_input_bag_metadata_summary(
                        artifact_path
                    )
                    bag_metadata_cache[artifact_path] = metadata_summary
                evidence["input_bag_metadata_summaries"][dataset_id][
                    artifact_role
                ] = metadata_summary
            else:
                evidence["output_bag_semantic_stamps"][dataset_id] = (
                    _read_output_bag_semantic_stamps(artifact_path)
                )
        sensitivity_references = entry.get("normal_sensitivity")
        if not isinstance(sensitivity_references, list):
            raise ValueError(
                f"dataset {dataset_id} normal_sensitivity must be a list"
            )
        loaded_dataset = {
            "assumptions": load_reference(
                entry.get("assumptions"), f"{dataset_id}.assumptions"
            ),
            "capture_report": load_reference(
                entry.get("capture_report"), f"{dataset_id}.capture_report"
            ),
            "summary": load_reference(
                entry.get("summary"), f"{dataset_id}.summary"
            ),
            "normal_primary": load_reference(
                entry.get("normal_primary"), f"{dataset_id}.normal_primary"
            ),
            "normal_sensitivity": [
                load_reference(reference, f"{dataset_id}.normal_sensitivity[{index}]")
                for index, reference in enumerate(sensitivity_references)
            ],
            "opponent": load_reference(
                entry.get("opponent"), f"{dataset_id}.opponent"
            ),
        }
        assumptions = _object(loaded_dataset["assumptions"])
        perception_ws = _object(assumptions.get("perception_ws"))
        urdf = _object(assumptions.get("urdf"))
        source_paths = {
            "decoder": perception_ws.get("decoder_path"),
            "decode_config": perception_ws.get("decode_config_path"),
            "urdf": urdf.get("path"),
        }
        evidence["assumption_source_hashes"][dataset_id] = {}
        for source_role, source_path_value in source_paths.items():
            if (
                not isinstance(source_path_value, str)
                or not source_path_value
                or not Path(source_path_value).is_absolute()
            ):
                raise ValueError(
                    f"dataset {dataset_id} assumption {source_role} path "
                    "must be absolute"
                )
            evidence["assumption_source_hashes"][dataset_id][
                source_role
            ] = _sha256(Path(source_path_value).resolve())
        segmentation_node = _object(
            _object(
                _object(loaded_dataset["capture_report"].get("runtime_binding")).get(
                    "runtime_package"
                )
            ).get("executables")
        ).get("segmentation_node")
        segmentation_node = _object(segmentation_node)
        executable_path = segmentation_node.get("resolved_path")
        if (
            not isinstance(executable_path, str)
            or not Path(executable_path).is_absolute()
        ):
            raise ValueError(
                f"dataset {dataset_id} segmentation executable path must be absolute"
            )
        evidence["runtime_executable_hashes"][dataset_id] = _sha256(
            Path(executable_path)
        )
        evidence["datasets"][dataset_id] = loaded_dataset
    return evidence, inputs


def main(argv: Sequence[str] | None = None) -> int:
    """Run the combined assessment and return its documented exit code."""

    arguments = argument_parser().parse_args(argv)
    try:
        manifest_path = arguments.evidence_manifest.resolve()
        manifest = load_report(manifest_path)
        evidence, inputs = _load_manifest_evidence(manifest)
        result = assess_cross_dataset(manifest, evidence)
        result["manifest"] = {
            "path": str(manifest_path),
            "sha256": _sha256(manifest_path),
        }
        result["inputs"] = inputs
        rendered = json.dumps(result, indent=2, sort_keys=True)
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if result["accepted"] else 2
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        print(f"Stage A acceptance error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
