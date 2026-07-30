#!/usr/bin/env python3
"""Audit a paired Stage-B center-policy replay without changing either bag.

The two inputs must be strict 84-byte ``scan-end-offset-v1`` Stage-B result
bags produced from the same raw/decoded inputs and the same executables.  The
ON and OFF capture reports provide that runtime provenance; accepted canonical
manifests bind the complete result bags and semantic-stamp sequence.

The center-policy predicate is recomputed exclusively from fields already
published by Stage B:

* variance heading selected;
* at least 100 points;
* ``(variance_inliers - reference_inliers) / point_count >= 0.05``;
* observed length at least 2 m and observed width at least 1 m.

Ground truth is read only after that predicate has been evaluated.  It is used
offline to associate/scoring id=10 at each detection's
``measurement_time_offset_s``.  It is never an input to the online predicate.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from build_stage_b_result_manifest import (
    canonical_result_binding,
    directory_identity,
    sha256_file,
)
from evaluate_stage_a_opponent_proxy import (
    EGO_ODOM_TOPIC,
    TARGET_TOPIC,
    PoseSample,
    percentile,
    read_truth_samples,
)
from evaluate_stage_b_pose import (
    DETECTION_TOPIC,
    SCAN_END_TEMPORAL_CONTRACT,
    Detection,
    DetectionFrame,
    _deduplicate,
    _interpolate_ordered_with_side_gate,
    _validated_scan_end_offset_s,
    read_detection_bag,
    target_cg_in_base,
)


SCHEMA_VERSION = 1
ARTIFACT_KIND = "stage_b_center_policy_paired_audit"
POLICY_VERSION = "strong-variance-frozen-bias-guard-v1"
VARIANCE_HEADING_SOURCE = 1
MINIMUM_POINT_COUNT = 100
MINIMUM_GAP_RATIO = 0.05
MINIMUM_OBSERVED_LENGTH_M = 2.0
MINIMUM_OBSERVED_WIDTH_M = 1.0
MINIMUM_VALID_GT_COHORT = 30
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

GUARD_DIAGNOSTIC_PARAMETERS = {
    "strong_variance_bias_bypass_minimum_point_count": (
        MINIMUM_POINT_COUNT
    ),
    "strong_variance_bias_bypass_minimum_gap_ratio": MINIMUM_GAP_RATIO,
    "strong_variance_bias_bypass_minimum_observed_length_m": (
        MINIMUM_OBSERVED_LENGTH_M
    ),
    "strong_variance_bias_bypass_minimum_observed_width_m": (
        MINIMUM_OBSERVED_WIDTH_M
    ),
}

NMS_COUNTER_PAIRS = (
    (
        "duplicate_suppression_candidates_frame",
        "duplicate_suppression_candidates_total",
    ),
    ("duplicate_suppressed_frame", "duplicate_suppressed_total"),
    (
        "ego_footprint_candidates_frame",
        "ego_footprint_candidates_total",
    ),
    ("ego_footprint_filtered_frame", "ego_footprint_filtered_total"),
    (
        "final_pose_duplicate_suppression_candidates_frame",
        "final_pose_duplicate_suppression_candidates_total",
    ),
    (
        "final_pose_duplicate_suppressed_frame",
        "final_pose_duplicate_suppressed_total",
    ),
)

# These quantities are upstream of the guarded frozen-bias decision and must
# therefore be identical in a true same-input paired replay.
PRE_POLICY_FRAME_DIAGNOSTICS = (
    "duplicate_suppression_candidates_frame",
    "duplicate_suppressed_frame",
    "ego_footprint_candidates_frame",
    "soft_boundary_centers_applied_frame",
    "reference_selected_frame",
    "variance_selected_frame",
)


class AuditError(RuntimeError):
    """Raised when a paired audit contract cannot be proven."""


@dataclass(frozen=True)
class TruthContext:
    target_samples: tuple[PoseSample, ...]
    target_stamps: tuple[int, ...]
    ego_samples: tuple[PoseSample, ...]
    ego_stamps: tuple[int, ...]
    target_header_max_side_gap_s: float
    target_measurement_max_side_gap_s: float
    ego_max_side_gap_s: float
    ego_rear_to_cg_x_m: float


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AuditError(f"{label} must be an object")
    return value


def _read_json(path: Path, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(
            path.resolve(strict=True).read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as error:
        raise AuditError(f"cannot read {label} {path}: {error}") from error
    return _mapping(value, label)


def _valid_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise AuditError(f"{label} must be a lowercase SHA-256")
    return value


def _same_path(first: Any, second: Path, label: str) -> None:
    if not isinstance(first, str) or not first:
        raise AuditError(f"{label} path is invalid")
    if Path(first).resolve() != second.resolve():
        raise AuditError(
            f"{label} path differs: "
            f"{Path(first).resolve()} != {second.resolve()}"
        )


def _path_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if resolved.is_dir():
        return directory_identity(resolved)
    if not resolved.is_file():
        raise AuditError(f"input is not a regular file or directory: {path}")
    return {
        "path": str(resolved),
        "hash_kind": "full-file SHA-256",
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _json_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "hash_kind": "full-file SHA-256",
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _flatten_parameters(
    value: Any, prefix: str = ""
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        flattened: dict[str, Any] = {}
        for key in sorted(value, key=str):
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_parameters(value[key], name))
        return flattened
    return {prefix: value}


def _captured_vehicle_config(
    config: Mapping[str, Any], label: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    path_value = config.get("resolved_path")
    if not isinstance(path_value, str) or not path_value:
        raise AuditError(f"{label} config resolved_path is invalid")
    path = Path(path_value).resolve(strict=True)
    identity = _path_identity(path)
    if identity.get("hash_kind") != "full-file SHA-256":
        raise AuditError(f"{label} vehicle config must be a regular file")
    captured_sha = _valid_sha256(
        config.get("sha256"), f"{label} config SHA-256"
    )
    captured_size = int(config.get("size_bytes", -1))
    if (
        identity.get("sha256") != captured_sha
        or identity.get("size_bytes") != captured_size
    ):
        raise AuditError(
            f"{label} live vehicle config identity differs from capture"
        )
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise AuditError(
            f"cannot parse {label} vehicle config {path}: {error}"
        ) from error
    root = _mapping(document, f"{label} vehicle config")
    node = _mapping(
        root.get("laguna_vehicle_detection"),
        f"{label} vehicle config laguna_vehicle_detection",
    )
    parameters = _mapping(
        node.get("ros__parameters"),
        f"{label} vehicle config ros__parameters",
    )
    return dict(parameters), identity


def strong_variance_predicate(detection: Detection) -> bool:
    """Recompute the exact GT-free applicability predicate."""

    if detection.heading_source not in (0, VARIANCE_HEADING_SOURCE):
        raise AuditError(
            "heading_source must be REF=0 or VAR=1, got "
            f"{detection.heading_source}"
        )
    if detection.point_count < 0:
        raise AuditError("point_count must be non-negative")
    if (
        detection.reference_inliers < 0
        or detection.variance_inliers < 0
        or detection.reference_inliers > detection.point_count
        or detection.variance_inliers > detection.point_count
    ):
        raise AuditError("detection inlier counts violate point_count")
    dimensions = (
        float(detection.observed_length),
        float(detection.observed_width),
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in dimensions):
        raise AuditError("observed detection dimensions must be finite")
    advantage = max(
        0, detection.variance_inliers - detection.reference_inliers
    )
    ratio = (
        advantage / detection.point_count
        if detection.point_count > 0
        else 0.0
    )
    return (
        detection.heading_source == VARIANCE_HEADING_SOURCE
        and detection.point_count >= MINIMUM_POINT_COUNT
        and ratio >= MINIMUM_GAP_RATIO
        and detection.observed_length >= MINIMUM_OBSERVED_LENGTH_M
        and detection.observed_width >= MINIMUM_OBSERVED_WIDTH_M
    )


def _frame_map(
    frames: Sequence[DetectionFrame], label: str
) -> dict[int, DetectionFrame]:
    if not frames:
        raise AuditError(f"{label} has no detection frames")
    result: dict[int, DetectionFrame] = {}
    previous: int | None = None
    for frame in frames:
        stamp = int(frame.stamp_ns)
        if frame.frame_id != "base_link":
            raise AuditError(
                f"{label} frame {stamp} is not in base_link"
            )
        if stamp in result:
            raise AuditError(f"{label} has duplicate semantic stamp {stamp}")
        if previous is not None and stamp <= previous:
            raise AuditError(
                f"{label} semantic stamps are not strictly ascending"
            )
        result[stamp] = frame
        previous = stamp
    return result


def _detections_by_label(
    frame: DetectionFrame, run_label: str
) -> dict[int, Detection]:
    result: dict[int, Detection] = {}
    for detection in frame.detections:
        label = int(detection.cluster_label)
        if label < 0:
            raise AuditError(
                f"{run_label} frame {frame.stamp_ns} has negative "
                "cluster_label"
            )
        if label in result:
            raise AuditError(
                f"{run_label} frame {frame.stamp_ns} has duplicate "
                f"cluster_label {label}"
            )
        # Validate every published detection, not only predicate positives.
        strong_variance_predicate(detection)
        _validated_scan_end_offset_s(
            detection.measurement_time_offset_s
        )
        result[label] = detection
    return result


def _same_float(
    first: float, second: float, label: str, tolerance: float = 1.0e-6
) -> None:
    if not math.isclose(
        float(first), float(second), rel_tol=0.0, abs_tol=tolerance
    ):
        raise AuditError(f"paired {label} differs: {first} != {second}")


def _validate_paired_evidence(
    on: Detection, off: Detection, stamp_ns: int, cluster_label: int
) -> None:
    prefix = f"{stamp_ns}/{cluster_label}"
    for name in (
        "heading_source",
        "point_count",
        "reference_inliers",
        "variance_inliers",
    ):
        if getattr(on, name) != getattr(off, name):
            raise AuditError(
                f"paired predicate evidence {prefix}/{name} differs"
            )
    _same_float(
        on.observed_length,
        off.observed_length,
        f"predicate evidence {prefix}/observed_length",
    )
    _same_float(
        on.observed_width,
        off.observed_width,
        f"predicate evidence {prefix}/observed_width",
    )
    _same_float(
        on.measurement_time_offset_s,
        off.measurement_time_offset_s,
        f"temporal evidence {prefix}/measurement_time_offset_s",
        tolerance=1.0e-9,
    )
    if strong_variance_predicate(on) != strong_variance_predicate(off):
        raise AuditError(f"paired predicate result {prefix} differs")


def _integer(values: Mapping[str, str], name: str, label: str) -> int:
    if name not in values:
        raise AuditError(f"{label} is missing diagnostic {name}")
    try:
        value = int(values[name])
    except (TypeError, ValueError) as error:
        raise AuditError(
            f"{label} diagnostic {name} is not an integer"
        ) from error
    if value < 0:
        raise AuditError(f"{label} diagnostic {name} is negative")
    return value


def _diagnostics_by_stamp(
    diagnostics: Sequence[Mapping[str, Any]],
    stamps: Sequence[int],
    label: str,
) -> dict[int, Mapping[str, Any]]:
    result: dict[int, Mapping[str, Any]] = {}
    for index, diagnostic in enumerate(diagnostics):
        item = _mapping(diagnostic, f"{label} diagnostic {index}")
        stamp = int(item.get("header_stamp_ns", -1))
        if stamp in result:
            raise AuditError(f"{label} has duplicate diagnostic stamp {stamp}")
        result[stamp] = item
    if set(result) != set(stamps):
        missing = sorted(set(stamps) - set(result))
        extra = sorted(set(result) - set(stamps))
        raise AuditError(
            f"{label} diagnostic stamps differ; missing={missing[:5]}, "
            f"extra={extra[:5]}"
        )
    return result


def _validate_guard_parameter_values(
    values: Mapping[str, str], enabled: bool, label: str
) -> None:
    expected_enabled = "true" if enabled else "false"
    if values.get("strong_variance_bias_bypass_enabled") != expected_enabled:
        raise AuditError(
            f"{label} strong_variance_bias_bypass_enabled is not "
            f"{expected_enabled}"
        )
    if values.get("soft_boundary_center_enabled") != "true":
        raise AuditError(f"{label} soft boundary center is not enabled")
    if (
        values.get("offline_reference_bias_correction_enabled")
        != "true"
    ):
        raise AuditError(f"{label} frozen bias correction is not enabled")
    for name, expected in GUARD_DIAGNOSTIC_PARAMETERS.items():
        if name not in values:
            raise AuditError(f"{label} is missing diagnostic {name}")
        try:
            observed = float(values[name])
        except (TypeError, ValueError) as error:
            raise AuditError(
                f"{label} diagnostic {name} is not numeric"
            ) from error
        if not math.isfinite(observed) or not math.isclose(
            observed, float(expected), rel_tol=0.0, abs_tol=1.0e-9
        ):
            raise AuditError(
                f"{label} diagnostic {name} differs: "
                f"{observed} != {expected}"
            )


def audit_diagnostics(
    frames: Sequence[DetectionFrame],
    diagnostics: Sequence[Mapping[str, Any]],
    *,
    enabled: bool,
    label: str,
) -> dict[str, Any]:
    """Validate per-frame/cumulative guard and NMS diagnostics."""

    stamps = [int(frame.stamp_ns) for frame in frames]
    by_stamp = _diagnostics_by_stamp(diagnostics, stamps, label)
    cumulative_bypass = 0
    cumulative_detections = 0
    cumulative_nms = {total: 0 for _, total in NMS_COUNTER_PAIRS}
    frame_values: dict[int, dict[str, int]] = {}
    for frame in frames:
        stamp = int(frame.stamp_ns)
        diagnostic = by_stamp[stamp]
        if int(diagnostic.get("level", -1)) != 0:
            raise AuditError(f"{label} diagnostic {stamp} is not level OK")
        values = _mapping(
            diagnostic.get("values"), f"{label} diagnostic {stamp}.values"
        )
        string_values = {str(key): str(value) for key, value in values.items()}
        _validate_guard_parameter_values(
            string_values, enabled, f"{label} diagnostic {stamp}"
        )
        predicted = sum(
            strong_variance_predicate(detection)
            for detection in frame.detections
        )
        expected_frame_bypass = predicted if enabled else 0
        observed_frame_bypass = _integer(
            string_values,
            "strong_variance_bias_bypasses_frame",
            f"{label} diagnostic {stamp}",
        )
        if observed_frame_bypass != expected_frame_bypass:
            raise AuditError(
                f"{label} diagnostic {stamp} bypass frame count differs: "
                f"{observed_frame_bypass} != {expected_frame_bypass}"
            )
        cumulative_bypass += expected_frame_bypass
        observed_total_bypass = _integer(
            string_values,
            "strong_variance_bias_bypasses_total",
            f"{label} diagnostic {stamp}",
        )
        if observed_total_bypass != cumulative_bypass:
            raise AuditError(
                f"{label} diagnostic {stamp} bypass total differs: "
                f"{observed_total_bypass} != {cumulative_bypass}"
            )

        cumulative_detections += len(frame.detections)
        observed_detections = _integer(
            string_values,
            "detections_total",
            f"{label} diagnostic {stamp}",
        )
        if observed_detections != cumulative_detections:
            raise AuditError(
                f"{label} diagnostic {stamp} detections_total differs: "
                f"{observed_detections} != {cumulative_detections}"
            )

        parsed: dict[str, int] = {}
        for frame_name, total_name in NMS_COUNTER_PAIRS:
            frame_count = _integer(
                string_values,
                frame_name,
                f"{label} diagnostic {stamp}",
            )
            total_count = _integer(
                string_values,
                total_name,
                f"{label} diagnostic {stamp}",
            )
            cumulative_nms[total_name] += frame_count
            if total_count != cumulative_nms[total_name]:
                raise AuditError(
                    f"{label} diagnostic {stamp} {total_name} differs "
                    f"from cumulative frame counts"
                )
            parsed[frame_name] = frame_count
            parsed[total_name] = total_count
        for name in (
            "soft_boundary_centers_applied_frame",
            "reference_selected_frame",
            "variance_selected_frame",
        ):
            parsed[name] = _integer(
                string_values, name, f"{label} diagnostic {stamp}"
            )
        parsed["strong_variance_bias_bypasses_frame"] = (
            observed_frame_bypass
        )
        frame_values[stamp] = parsed

    final_values = frame_values[stamps[-1]]
    return {
        "samples": len(stamps),
        "bypass_enabled": enabled,
        "recomputed_published_predicate_count": sum(
            strong_variance_predicate(detection)
            for frame in frames
            for detection in frame.detections
        ),
        "reported_bypass_total": cumulative_bypass,
        "published_detection_total": cumulative_detections,
        "nms_totals": {
            name: final_values[name]
            for _, name in NMS_COUNTER_PAIRS
        },
        "_frame_values": frame_values,
    }


def _ordered_truth_context(
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    *,
    target_header_max_side_gap_s: float,
    target_measurement_max_side_gap_s: float,
    ego_max_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
) -> TruthContext:
    numeric = (
        target_header_max_side_gap_s,
        target_measurement_max_side_gap_s,
        ego_max_side_gap_s,
        ego_rear_to_cg_x_m,
    )
    if (
        not all(math.isfinite(value) for value in numeric)
        or target_header_max_side_gap_s <= 0.0
        or target_measurement_max_side_gap_s <= 0.0
        or ego_max_side_gap_s <= 0.0
    ):
        raise AuditError("truth interpolation parameters are invalid")
    ordered_target = tuple(_deduplicate(target_samples))
    ordered_ego = tuple(_deduplicate(ego_samples))
    if not ordered_target or not ordered_ego:
        raise AuditError("raw GT contains no target or ego samples")
    return TruthContext(
        target_samples=ordered_target,
        target_stamps=tuple(sample.stamp_ns for sample in ordered_target),
        ego_samples=ordered_ego,
        ego_stamps=tuple(sample.stamp_ns for sample in ordered_ego),
        target_header_max_side_gap_s=target_header_max_side_gap_s,
        target_measurement_max_side_gap_s=(
            target_measurement_max_side_gap_s
        ),
        ego_max_side_gap_s=ego_max_side_gap_s,
        ego_rear_to_cg_x_m=ego_rear_to_cg_x_m,
    )


def _header_context(
    context: TruthContext, stamp_ns: int
) -> tuple[Any | None, str | None]:
    """Resolve the S_ref header-time target/ego gate.

    Laguna raw data does not contain id=10 throughout every Stage-B window.
    Such frames remain in S_all and are reported as reference-unresolved; they
    are not silently treated as misses or scored with extrapolated truth.
    """

    target = _interpolate_ordered_with_side_gate(
        context.target_samples,
        context.target_stamps,
        stamp_ns,
        context.target_header_max_side_gap_s,
    )
    if target.pose is None:
        return None, f"target_{target.reason}"
    ego = _interpolate_ordered_with_side_gate(
        context.ego_samples,
        context.ego_stamps,
        stamp_ns,
        context.ego_max_side_gap_s,
    )
    if ego.pose is None:
        return None, f"ego_{ego.reason}"
    return ego.pose, None


def _detection_error(
    context: TruthContext,
    frame_stamp_ns: int,
    ego_header_pose: Any,
    detection: Detection,
) -> tuple[dict[str, Any] | None, str | None]:
    offset_s = _validated_scan_end_offset_s(
        detection.measurement_time_offset_s
    )
    measurement_stamp_ns = frame_stamp_ns + int(round(offset_s * 1.0e9))
    target = _interpolate_ordered_with_side_gate(
        context.target_samples,
        context.target_stamps,
        measurement_stamp_ns,
        context.target_measurement_max_side_gap_s,
    )
    if target.pose is None:
        if target.reason in ("side_gap", "unbracketed"):
            return None, f"measurement_target_{target.reason}"
        raise AuditError(
            "id=10 measurement-time GT interpolation is structurally "
            f"invalid for {frame_stamp_ns}/{detection.cluster_label}: "
            f"{target.reason}"
        )
    target_base = target_cg_in_base(
        ego_header_pose, target.pose, context.ego_rear_to_cg_x_m
    )
    return {
        "measurement_time_offset_s": offset_s,
        "measurement_stamp_ns": measurement_stamp_ns,
        "base_position_error_m": math.hypot(
            detection.x - target_base.x,
            detection.y - target_base.y,
        ),
        "map_position_error_m": math.hypot(
            detection.map_x - target.pose.x,
            detection.map_y - target.pose.y,
        ),
        "target_base_x_m": target_base.x,
        "target_base_y_m": target_base.y,
        "target_map_x_m": target.pose.x,
        "target_map_y_m": target.pose.y,
    }, None


def _position_distribution(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "median": None,
            "p95": None,
            "mean": None,
            "minimum": None,
            "maximum": None,
        }
    finite = [float(value) for value in values]
    if not all(math.isfinite(value) and value >= 0.0 for value in finite):
        raise AuditError("position errors must be finite and non-negative")
    return {
        "count": len(finite),
        "median": percentile(finite, 0.5),
        "p95": percentile(finite, 0.95),
        "mean": statistics.fmean(finite),
        "minimum": min(finite),
        "maximum": max(finite),
    }


def _run_recall(
    frames: Sequence[DetectionFrame],
    context: TruthContext,
    association_gate_m: float,
) -> dict[str, Any]:
    matched = 0
    reference_resolved = 0
    unresolved_reasons: dict[str, int] = {}
    measurement_ineligible_reasons: dict[str, int] = {}
    scored_frames = 0
    detection_total = 0
    reference_detection_total = 0
    per_frame_counts: list[int] = []
    for frame in frames:
        ego, unresolved_reason = _header_context(
            context, frame.stamp_ns
        )
        detection_total += len(frame.detections)
        per_frame_counts.append(len(frame.detections))
        if ego is None:
            assert unresolved_reason is not None
            unresolved_reasons[unresolved_reason] = (
                unresolved_reasons.get(unresolved_reason, 0) + 1
            )
            continue
        reference_resolved += 1
        reference_detection_total += len(frame.detections)
        resolved_errors: list[float] = []
        measurement_reason: str | None = None
        for detection in frame.detections:
            error, reason = _detection_error(
                context, frame.stamp_ns, ego, detection
            )
            if error is None:
                assert reason is not None
                measurement_reason = reason
                break
            resolved_errors.append(error["base_position_error_m"])
        if measurement_reason is not None:
            measurement_ineligible_reasons[measurement_reason] = (
                measurement_ineligible_reasons.get(
                    measurement_reason, 0
                )
                + 1
            )
            continue
        scored_frames += 1
        matched += int(
            any(error <= association_gate_m for error in resolved_errors)
        )
    if scored_frames == 0:
        raise AuditError("paired replay has no measurement-GT-scorable frames")
    return {
        "all_frames": len(frames),
        "reference_resolved_frames": reference_resolved,
        "reference_unresolved_frames": len(frames) - reference_resolved,
        "reference_unresolved_reasons": unresolved_reasons,
        "measurement_gt_scorable_frames": scored_frames,
        "measurement_gt_ineligible_frames": (
            reference_resolved - scored_frames
        ),
        "measurement_gt_ineligible_reasons": (
            measurement_ineligible_reasons
        ),
        "matched_frames": matched,
        "recall": matched / scored_frames,
        "published_detections": detection_total,
        "reference_resolved_published_detections": (
            reference_detection_total
        ),
        "detections_per_frame": _position_distribution(per_frame_counts),
        "association_gate_m": association_gate_m,
    }


def audit_pair(
    on_frames: Sequence[DetectionFrame],
    off_frames: Sequence[DetectionFrame],
    on_diagnostics: Sequence[Mapping[str, Any]],
    off_diagnostics: Sequence[Mapping[str, Any]],
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    *,
    association_gate_m: float = 5.0,
    target_header_max_side_gap_s: float = 0.25,
    target_measurement_max_side_gap_s: float = 0.40,
    ego_max_side_gap_s: float = 0.020,
    ego_rear_to_cg_x_m: float = 1.248,
    minimum_valid_gt_cohort: int = MINIMUM_VALID_GT_COHORT,
) -> dict[str, Any]:
    """Audit already-decoded paired runs; all inputs remain immutable."""

    if not math.isfinite(association_gate_m) or association_gate_m <= 0.0:
        raise AuditError("association_gate_m must be finite and positive")
    if minimum_valid_gt_cohort < 1:
        raise AuditError("minimum_valid_gt_cohort must be positive")
    on_map = _frame_map(on_frames, "ON")
    off_map = _frame_map(off_frames, "OFF")
    if tuple(on_map) != tuple(off_map):
        raise AuditError("ON/OFF semantic stamp sequences differ")
    stamps = tuple(on_map)

    on_diag = audit_diagnostics(
        on_frames, on_diagnostics, enabled=True, label="ON"
    )
    off_diag = audit_diagnostics(
        off_frames, off_diagnostics, enabled=False, label="OFF"
    )
    on_diag_frames = on_diag.pop("_frame_values")
    off_diag_frames = off_diag.pop("_frame_values")
    for stamp in stamps:
        for name in PRE_POLICY_FRAME_DIAGNOSTICS:
            if on_diag_frames[stamp][name] != off_diag_frames[stamp][name]:
                raise AuditError(
                    f"pre-policy diagnostic {stamp}/{name} differs "
                    "between ON and OFF"
                )

    context = _ordered_truth_context(
        target_samples,
        ego_samples,
        target_header_max_side_gap_s=target_header_max_side_gap_s,
        target_measurement_max_side_gap_s=(
            target_measurement_max_side_gap_s
        ),
        ego_max_side_gap_s=ego_max_side_gap_s,
        ego_rear_to_cg_x_m=ego_rear_to_cg_x_m,
    )

    paired_count = 0
    on_only_count = 0
    off_only_count = 0
    paired_predicate_count = 0
    paired_predicate_reference_unresolved_count = 0
    paired_predicate_measurement_ineligible_count = 0
    paired_predicate_measurement_ineligible_reasons: dict[str, int] = {}
    predicated_union_associated: list[dict[str, Any]] = []
    association_partition = {
        "both": 0,
        "on_only": 0,
        "off_only": 0,
        "neither": 0,
    }
    for stamp in stamps:
        on_by_label = _detections_by_label(on_map[stamp], "ON")
        off_by_label = _detections_by_label(off_map[stamp], "OFF")
        labels = sorted(set(on_by_label) | set(off_by_label))
        paired_count += len(set(on_by_label) & set(off_by_label))
        on_only_count += len(set(on_by_label) - set(off_by_label))
        off_only_count += len(set(off_by_label) - set(on_by_label))
        ego, unresolved_reason = _header_context(context, stamp)
        for cluster_label in labels:
            on = on_by_label.get(cluster_label)
            off = off_by_label.get(cluster_label)
            if on is None or off is None:
                continue
            _validate_paired_evidence(on, off, stamp, cluster_label)
            if not strong_variance_predicate(on):
                continue
            paired_predicate_count += 1
            if ego is None:
                assert unresolved_reason is not None
                paired_predicate_reference_unresolved_count += 1
                continue
            on_error, on_reason = _detection_error(
                context, stamp, ego, on
            )
            off_error, off_reason = _detection_error(
                context, stamp, ego, off
            )
            if (on_error is None) != (off_error is None):
                raise AuditError(
                    f"paired measurement GT eligibility {stamp}/"
                    f"{cluster_label} differs"
                )
            if on_error is None:
                if on_reason != off_reason or on_reason is None:
                    raise AuditError(
                        f"paired measurement GT reason {stamp}/"
                        f"{cluster_label} differs"
                    )
                paired_predicate_measurement_ineligible_count += 1
                paired_predicate_measurement_ineligible_reasons[
                    on_reason
                ] = (
                    paired_predicate_measurement_ineligible_reasons.get(
                        on_reason, 0
                    )
                    + 1
                )
                continue
            assert off_error is not None
            on_associated = (
                on_error["base_position_error_m"] <= association_gate_m
            )
            off_associated = (
                off_error["base_position_error_m"] <= association_gate_m
            )
            if on_associated and off_associated:
                partition = "both"
            elif on_associated:
                partition = "on_only"
            elif off_associated:
                partition = "off_only"
            else:
                partition = "neither"
            association_partition[partition] += 1
            if on_associated or off_associated:
                predicated_union_associated.append(
                    {
                        "semantic_stamp_ns": stamp,
                        "cluster_label": cluster_label,
                        "measurement_time_offset_s": on_error[
                            "measurement_time_offset_s"
                        ],
                        "measurement_stamp_ns": on_error[
                            "measurement_stamp_ns"
                        ],
                        "association_partition": partition,
                        "on_base_position_error_m": on_error[
                            "base_position_error_m"
                        ],
                        "off_base_position_error_m": off_error[
                            "base_position_error_m"
                        ],
                        "on_map_position_error_m": on_error[
                            "map_position_error_m"
                        ],
                        "off_map_position_error_m": off_error[
                            "map_position_error_m"
                        ],
                    }
                )

    if paired_predicate_count == 0:
        raise AuditError("paired replay contains no predicate-positive cohort")
    if len(predicated_union_associated) < minimum_valid_gt_cohort:
        raise AuditError(
            "predicate-positive paired id=10-associated cohort is too "
            f"small: {len(predicated_union_associated)} < "
            f"{minimum_valid_gt_cohort}"
        )

    on_base = [
        item["on_base_position_error_m"]
        for item in predicated_union_associated
    ]
    off_base = [
        item["off_base_position_error_m"]
        for item in predicated_union_associated
    ]
    on_map_error = [
        item["on_map_position_error_m"]
        for item in predicated_union_associated
    ]
    off_map_error = [
        item["off_map_position_error_m"]
        for item in predicated_union_associated
    ]
    on_base_summary = _position_distribution(on_base)
    off_base_summary = _position_distribution(off_base)
    on_map_summary = _position_distribution(on_map_error)
    off_map_summary = _position_distribution(off_map_error)

    return {
        "semantic_frames": len(stamps),
        "semantic_stamps": list(stamps),
        "alignment": {
            "key": ["semantic_stamp_ns", "cluster_label"],
            "paired_published_detections": paired_count,
            "on_only_published_detections": on_only_count,
            "off_only_published_detections": off_only_count,
        },
        "predicate": {
            "version": POLICY_VERSION,
            "gt_free": True,
            "fields": [
                "heading_source",
                "point_count",
                "reference_inliers",
                "variance_inliers",
                "observed_length",
                "observed_width",
            ],
            "minimum_point_count": MINIMUM_POINT_COUNT,
            "minimum_gap_ratio": MINIMUM_GAP_RATIO,
            "minimum_observed_length_m": MINIMUM_OBSERVED_LENGTH_M,
            "minimum_observed_width_m": MINIMUM_OBSERVED_WIDTH_M,
            "paired_positive_count": paired_predicate_count,
            "paired_positive_reference_unresolved_count": (
                paired_predicate_reference_unresolved_count
            ),
            "paired_positive_measurement_gt_ineligible_count": (
                paired_predicate_measurement_ineligible_count
            ),
            "paired_positive_measurement_gt_ineligible_reasons": (
                paired_predicate_measurement_ineligible_reasons
            ),
            "on_published_positive_count": on_diag[
                "recomputed_published_predicate_count"
            ],
            "off_counterfactual_published_positive_count": off_diag[
                "recomputed_published_predicate_count"
            ],
        },
        "gt_association": {
            "target_id": 10,
            "target_topic": TARGET_TOPIC,
            "ego_topic": EGO_ODOM_TOPIC,
            "association_gate_m": association_gate_m,
            "cohort_definition": (
                "GT-free predicate-positive paired keys associated to id=10 "
                "in ON or OFF; partition is reported to expose transitions"
            ),
            "partition": association_partition,
            "union_associated_count": len(predicated_union_associated),
            "minimum_valid_cohort": minimum_valid_gt_cohort,
            "ground_truth_use": (
                "offline interpolation, association, and scoring only; "
                "never an online predicate input"
            ),
        },
        "predicated_gt_associated_position": {
            "base_frame": {
                "on": on_base_summary,
                "off": off_base_summary,
                "on_minus_off": {
                    "median": (
                        on_base_summary["median"]
                        - off_base_summary["median"]
                    ),
                    "p95": (
                        on_base_summary["p95"] - off_base_summary["p95"]
                    ),
                },
            },
            "map_frame": {
                "on": on_map_summary,
                "off": off_map_summary,
                "on_minus_off": {
                    "median": (
                        on_map_summary["median"]
                        - off_map_summary["median"]
                    ),
                    "p95": on_map_summary["p95"] - off_map_summary["p95"],
                },
            },
            "samples": predicated_union_associated,
        },
        "run_metrics": {
            "on": _run_recall(on_frames, context, association_gate_m),
            "off": _run_recall(off_frames, context, association_gate_m),
        },
        "diagnostics": {
            "on": on_diag,
            "off": off_diag,
            "on_bypass_count_matches_recomputed_published_predicate": (
                on_diag["reported_bypass_total"]
                == on_diag["recomputed_published_predicate_count"]
            ),
            "pre_policy_frame_diagnostics_identical": True,
        },
    }


def _capture_runtime_identity(
    capture: Mapping[str, Any],
    *,
    label: str,
    bag: Path,
    raw_gt: Path,
) -> dict[str, Any]:
    if capture.get("schema_version") != 1:
        raise AuditError(f"{label} capture schema_version must be 1")
    if (
        capture.get("artifact_kind")
        != "stage_b_window_replay_capture_report"
    ):
        raise AuditError(f"{label} is not a Stage-B capture report")
    if capture.get("accepted") is not True:
        raise AuditError(f"{label} capture is not accepted")
    if capture.get("capture_completed") is not True:
        raise AuditError(f"{label} capture is incomplete")
    if capture.get("execution_status") != "CAPTURE_COMPLETE":
        raise AuditError(f"{label} capture execution did not complete")
    _same_path(capture.get("output_bag"), bag, f"{label} output_bag")
    inputs = _mapping(capture.get("inputs"), f"{label}.inputs")
    _same_path(inputs.get("raw_bag"), raw_gt, f"{label} raw_bag")
    decoded = inputs.get("decoded_bag")
    if not isinstance(decoded, str) or not decoded:
        raise AuditError(f"{label} decoded_bag is invalid")
    runtime = _mapping(
        capture.get("runtime_binding"), f"{label}.runtime_binding"
    )
    package = _mapping(
        runtime.get("runtime_package"), f"{label}.runtime_package"
    )
    executables = _mapping(
        package.get("executables"), f"{label}.executables"
    )
    executable_identity: dict[str, Any] = {}
    for name in ("segmentation_node", "vehicle_detection_node"):
        item = _mapping(
            executables.get(name), f"{label}.executables.{name}"
        )
        executable_identity[name] = {
            "sha256": _valid_sha256(
                item.get("sha256"), f"{label} {name} SHA-256"
            ),
            "size_bytes": int(item.get("size_bytes", -1)),
        }
        if executable_identity[name]["size_bytes"] <= 0:
            raise AuditError(f"{label} {name} size is invalid")
    config = _mapping(
        runtime.get("vehicle_detection_config"),
        f"{label}.vehicle_detection_config",
    )
    config_parameters, config_identity = _captured_vehicle_config(
        config, label
    )
    segmentation_config = _mapping(
        runtime.get("segmentation_config"),
        f"{label}.segmentation_config",
    )
    segmentation_config_identity = {
        "sha256": _valid_sha256(
            segmentation_config.get("sha256"),
            f"{label} segmentation config SHA-256",
        ),
        "size_bytes": int(segmentation_config.get("size_bytes", -1)),
    }
    if segmentation_config_identity["size_bytes"] <= 0:
        raise AuditError(f"{label} segmentation config size is invalid")
    return {
        "execution_mode": capture.get("execution_mode"),
        "raw_bag": str(Path(str(inputs["raw_bag"])).resolve()),
        "decoded_bag": str(Path(decoded).resolve()),
        "reliable_qos": str(
            Path(str(inputs.get("reliable_qos", ""))).resolve()
        ),
        "executables": executable_identity,
        "segmentation_config": segmentation_config_identity,
        "vehicle_detection_config": config_identity,
        "_vehicle_detection_parameters": config_parameters,
    }


def validate_capture_pair(
    on_capture: Mapping[str, Any],
    off_capture: Mapping[str, Any],
    *,
    on_bag: Path,
    off_bag: Path,
    raw_gt: Path,
) -> dict[str, Any]:
    """Prove same code/input and distinct ON/OFF parameter artifacts."""

    on = _capture_runtime_identity(
        on_capture, label="ON", bag=on_bag, raw_gt=raw_gt
    )
    off = _capture_runtime_identity(
        off_capture, label="OFF", bag=off_bag, raw_gt=raw_gt
    )
    on_parameters = _flatten_parameters(
        on.pop("_vehicle_detection_parameters")
    )
    off_parameters = _flatten_parameters(
        off.pop("_vehicle_detection_parameters")
    )
    parameter_names = sorted(set(on_parameters) | set(off_parameters))
    differences = [
        {
            "path": name,
            "on": on_parameters.get(name),
            "off": off_parameters.get(name),
        }
        for name in parameter_names
        if on_parameters.get(name) != off_parameters.get(name)
    ]
    expected_path = "estimator.strong_variance_bias_bypass_enabled"
    if differences != [
        {"path": expected_path, "on": True, "off": False}
    ]:
        raise AuditError(
            "ON/OFF vehicle configs must differ only at "
            f"{expected_path}; observed={differences}"
        )

    for name in (
        "execution_mode",
        "raw_bag",
        "decoded_bag",
        "reliable_qos",
        "executables",
        "segmentation_config",
    ):
        if on[name] != off[name]:
            raise AuditError(f"ON/OFF capture runtime {name} differs")
    if (
        on["vehicle_detection_config"]["sha256"]
        == off["vehicle_detection_config"]["sha256"]
    ):
        raise AuditError(
            "ON/OFF vehicle-detection config hashes must differ"
        )
    return {
        "same_executables": True,
        "same_raw_bag": True,
        "same_decoded_bag": True,
        "same_reliable_qos": True,
        "execution_mode": on["execution_mode"],
        "executables": on["executables"],
        "segmentation_config": on["segmentation_config"],
        "raw_bag": on["raw_bag"],
        "decoded_bag": on["decoded_bag"],
        "reliable_qos": on["reliable_qos"],
        "on_vehicle_detection_config": on[
            "vehicle_detection_config"
        ],
        "off_vehicle_detection_config": off[
            "vehicle_detection_config"
        ],
        "vehicle_detection_config_semantic_diff": differences,
        "vehicle_detection_config_semantic_parameter_count": len(
            parameter_names
        ),
    }


def _manifest_bag(
    manifest: Mapping[str, Any], label: str
) -> Path:
    result_bag = _mapping(
        manifest.get("result_bag"), f"{label}.result_bag"
    )
    path = result_bag.get("path")
    if not isinstance(path, str) or not path:
        raise AuditError(f"{label}.result_bag.path is invalid")
    return Path(path).resolve(strict=True)


def _verify_live_manifest(
    manifest: Mapping[str, Any],
    *,
    manifest_path: Path,
    bag: Path,
    semantic_stamps: Sequence[int],
    label: str,
) -> dict[str, Any]:
    try:
        binding = canonical_result_binding(
            manifest,
            result_bag=bag,
            semantic_stamps=semantic_stamps,
        )
    except ValueError as error:
        raise AuditError(f"{label} canonical binding failed: {error}") from error
    expected = _mapping(
        manifest.get("result_bag"), f"{label}.result_bag"
    )
    actual = directory_identity(bag)
    for name in (
        "aggregate_sha256",
        "file_count",
        "total_size_bytes",
        "files",
    ):
        if expected.get(name) != actual.get(name):
            raise AuditError(
                f"{label} live result bag {name} differs from manifest"
            )
    return {
        "manifest": _json_identity(manifest_path),
        "result_bag": actual,
        "result_binding": binding,
        "live_content_matches_manifest": True,
    }


def audit_from_paths(
    *,
    on_manifest_path: Path,
    off_manifest_path: Path,
    on_capture_path: Path,
    off_capture_path: Path,
    raw_gt_path: Path,
    association_gate_m: float = 5.0,
    target_header_max_side_gap_s: float = 0.25,
    target_measurement_max_side_gap_s: float = 0.40,
    ego_max_side_gap_s: float = 0.020,
    ego_rear_to_cg_x_m: float = 1.248,
    minimum_valid_gt_cohort: int = MINIMUM_VALID_GT_COHORT,
) -> dict[str, Any]:
    """Read and audit immutable paired artifacts."""

    on_manifest = _read_json(on_manifest_path, "ON canonical manifest")
    off_manifest = _read_json(off_manifest_path, "OFF canonical manifest")
    on_capture = _read_json(on_capture_path, "ON capture report")
    off_capture = _read_json(off_capture_path, "OFF capture report")
    on_bag = _manifest_bag(on_manifest, "ON manifest")
    off_bag = _manifest_bag(off_manifest, "OFF manifest")
    raw_gt = raw_gt_path.resolve(strict=True)

    runtime_binding = validate_capture_pair(
        on_capture,
        off_capture,
        on_bag=on_bag,
        off_bag=off_bag,
        raw_gt=raw_gt,
    )
    (
        on_frames,
        _on_latencies,
        _on_total_latencies,
        on_diagnostics,
        _on_segmentation_diagnostics,
    ) = read_detection_bag(on_bag, SCAN_END_TEMPORAL_CONTRACT)
    (
        off_frames,
        _off_latencies,
        _off_total_latencies,
        off_diagnostics,
        _off_segmentation_diagnostics,
    ) = read_detection_bag(off_bag, SCAN_END_TEMPORAL_CONTRACT)
    on_stamps = [int(frame.stamp_ns) for frame in on_frames]
    off_stamps = [int(frame.stamp_ns) for frame in off_frames]
    if on_stamps != off_stamps:
        raise AuditError("ON/OFF detection semantic stamps differ")

    on_input = _verify_live_manifest(
        on_manifest,
        manifest_path=on_manifest_path,
        bag=on_bag,
        semantic_stamps=on_stamps,
        label="ON",
    )
    off_input = _verify_live_manifest(
        off_manifest,
        manifest_path=off_manifest_path,
        bag=off_bag,
        semantic_stamps=off_stamps,
        label="OFF",
    )
    if (
        on_input["result_binding"]["semantic_stamp_sha256"]
        != off_input["result_binding"]["semantic_stamp_sha256"]
    ):
        raise AuditError("ON/OFF canonical semantic bindings differ")

    target_samples, ego_samples = read_truth_samples(
        raw_gt,
        on_stamps[0],
        on_stamps[-1],
        target_id=10,
    )
    comparison = audit_pair(
        on_frames,
        off_frames,
        on_diagnostics,
        off_diagnostics,
        target_samples,
        ego_samples,
        association_gate_m=association_gate_m,
        target_header_max_side_gap_s=target_header_max_side_gap_s,
        target_measurement_max_side_gap_s=(
            target_measurement_max_side_gap_s
        ),
        ego_max_side_gap_s=ego_max_side_gap_s,
        ego_rear_to_cg_x_m=ego_rear_to_cg_x_m,
        minimum_valid_gt_cohort=minimum_valid_gt_cohort,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "policy_version": POLICY_VERSION,
        "accepted": True,
        "failures": [],
        "read_only": True,
        "temporal_contract": {
            "name": SCAN_END_TEMPORAL_CONTRACT,
            "point_step_bytes": 84,
            "alignment": ["semantic_stamp_ns", "cluster_label"],
            "truth_time": (
                "semantic_stamp_ns + measurement_time_offset_s"
            ),
        },
        "runtime_binding": runtime_binding,
        "inputs": {
            "on": on_input,
            "off": off_input,
            "on_capture": _json_identity(on_capture_path),
            "off_capture": _json_identity(off_capture_path),
            "raw_gt": _path_identity(raw_gt),
        },
        "audit_source": _json_identity(Path(__file__)),
        "comparison": comparison,
    }


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on-manifest", type=Path, required=True)
    parser.add_argument("--off-manifest", type=Path, required=True)
    parser.add_argument("--on-capture", type=Path, required=True)
    parser.add_argument("--off-capture", type=Path, required=True)
    parser.add_argument("--raw-gt", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--association-gate-m", type=float, default=5.0)
    parser.add_argument(
        "--target-header-max-side-gap-s", type=float, default=0.25
    )
    parser.add_argument(
        "--target-measurement-max-side-gap-s",
        type=float,
        default=0.40,
    )
    parser.add_argument("--ego-max-side-gap-s", type=float, default=0.020)
    parser.add_argument("--ego-rear-to-cg-x-m", type=float, default=1.248)
    parser.add_argument(
        "--minimum-valid-gt-cohort",
        type=int,
        default=MINIMUM_VALID_GT_COHORT,
        help=(
            "minimum predicate-positive id=10-associated sample count "
            f"(formal default: {MINIMUM_VALID_GT_COHORT})"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.minimum_valid_gt_cohort < MINIMUM_VALID_GT_COHORT:
        parser.error(
            "--minimum-valid-gt-cohort cannot weaken the formal gate below "
            f"{MINIMUM_VALID_GT_COHORT}"
        )
    try:
        report = audit_from_paths(
            on_manifest_path=arguments.on_manifest,
            off_manifest_path=arguments.off_manifest,
            on_capture_path=arguments.on_capture,
            off_capture_path=arguments.off_capture,
            raw_gt_path=arguments.raw_gt,
            association_gate_m=arguments.association_gate_m,
            target_header_max_side_gap_s=(
                arguments.target_header_max_side_gap_s
            ),
            target_measurement_max_side_gap_s=(
                arguments.target_measurement_max_side_gap_s
            ),
            ego_max_side_gap_s=arguments.ego_max_side_gap_s,
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            minimum_valid_gt_cohort=arguments.minimum_valid_gt_cohort,
        )
    except Exception as error:
        print(f"Stage B center-policy audit failed: {error}", file=sys.stderr)
        return 1

    encoded = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
