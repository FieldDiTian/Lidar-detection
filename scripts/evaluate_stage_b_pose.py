#!/usr/bin/env python3
"""Evaluate Stage B 2D detections against the Laguna transponder proxy.

The reference is not independent perception ground truth: the race-stack
``/perception/tracked_objects`` stream is derived directly from
``/transponder/in`` and labels only id=10.  Consequently detections outside the
id=10 association family are reported as a candidate *proxy*, not as proven
semantic false positives.  Multiple hypotheses inside the association gate are
absorbed into one target family so Stage-A over-segmentation is not silently
relabelled as a semantic detection error.

All association and pose metrics are planar.  Detection boxes represent the
fixed-rectangle geometrical center in ``base_link``; the reference is the
transponder-derived target CG expressed from the EGO rear-axle/base origin.
The small physical anchor mismatch is exposed as a limitation rather than
hidden with a fitted offset.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from evaluate_stage_a_opponent_proxy import (
    EGO_ODOM_TOPIC,
    Pose2,
    PoseSample,
    TARGET_TOPIC,
    _open_reader,
    _ros_imports,
    percentile,
    read_truth_samples,
    ros_stamp_ns,
    wrap_angle,
)
from build_stage_b_result_manifest import load_canonical_result_binding


DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
DIAGNOSTIC_TOPIC = "/lidar_detection/vehicle_detection_diagnostics"
LATENCY_TOPIC = "/lidar_detection/vehicle_detection_latency_ms"
TOTAL_LATENCY_TOPIC = (
    "/lidar_detection/vehicle_detection_total_latency_ms"
)
SEGMENTATION_DIAGNOSTIC_TOPIC = (
    "/lidar_detection/segmentation_diagnostics"
)

LEGACY_TEMPORAL_CONTRACT = "legacy-header"
SCAN_END_TEMPORAL_CONTRACT = "scan-end-offset-v1"
TEMPORAL_CONTRACTS = (
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
)
SCAN_END_MAXIMUM_PAST_OFFSET_S = 0.12
SCAN_END_FUTURE_TOLERANCE_S = 1.0e-9

# Exact publisher schemas.  The scan-end contract is deliberately the same
# field-for-field contract consumed by VehicleDetectionMeasurementAdapter.
_LEGACY_DETECTION_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("yaw", 12, 7, 1),
    ("length", 16, 7, 1),
    ("width", 20, 7, 1),
    ("map_x", 24, 7, 1),
    ("map_y", 28, 7, 1),
    ("map_yaw", 32, 7, 1),
    ("heading_source", 36, 6, 1),
    ("cluster_label", 40, 5, 1),
    ("point_count", 44, 6, 1),
    ("reference_inliers", 48, 6, 1),
    ("variance_inliers", 52, 6, 1),
    ("variance_score", 56, 7, 1),
    ("observed_length", 60, 7, 1),
    ("observed_width", 64, 7, 1),
    ("map_support_distance", 68, 7, 1),
    ("track_lateral", 72, 7, 1),
    ("track_half_width", 76, 7, 1),
)
_SCAN_END_DETECTION_FIELDS = (
    *_LEGACY_DETECTION_FIELDS,
    ("measurement_time_offset_s", 80, 7, 1),
)


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    yaw: float
    map_x: float
    map_y: float
    map_yaw: float
    heading_source: int
    cluster_label: int
    point_count: int
    reference_inliers: int
    variance_inliers: int
    variance_score: float = 0.0
    observed_length: float = 0.0
    observed_width: float = 0.0
    map_support_distance: float = 0.0
    track_lateral: float = 0.0
    track_half_width: float = 0.0
    measurement_time_offset_s: float = 0.0


@dataclass(frozen=True)
class DetectionFrame:
    stamp_ns: int
    frame_id: str
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class TimedInterpolation:
    pose: Pose2 | None
    before_gap_s: float | None
    after_gap_s: float | None
    reason: str | None


@dataclass(frozen=True)
class Thresholds:
    """Legacy project-side diagnostics, not numerical limits from the paper.

    In particular, Figure 12 publishes separate planar axis-error
    distributions and does not define a radial-position p95 pass threshold.
    The combined Stage B assessor preserves these checks and their values but
    classifies paper comparisons separately from engineering acceptance.
    """

    target_max_side_gap_s: float = 0.25
    measurement_target_max_side_gap_s: float = 0.40
    ego_max_side_gap_s: float = 0.020
    maximum_reference_range_m: float = 100.0
    association_gate_m: float = 5.0
    minimum_eligible_scans: int = 50
    minimum_associated_scans: int = 30
    minimum_overall_recall: float = 0.70
    minimum_overall_recall_wilson_lower: float = 0.55
    minimum_near_recall: float = 0.75
    minimum_near_recall_wilson_lower: float = 0.60
    maximum_unmatched_detections_per_scan: float = 0.05
    maximum_scans_with_unmatched_rate: float = 0.05
    maximum_scans_with_unmatched_wilson_upper: float = 0.10
    maximum_median_position_error_m: float = 1.5
    maximum_p95_position_error_m: float = 3.0
    maximum_absolute_axis_bias_m: float = 1.0
    maximum_median_axial_yaw_error_deg: float = 15.0
    maximum_p95_axial_yaw_error_deg: float = 45.0
    maximum_median_directed_yaw_error_deg: float = 15.0
    maximum_p95_directed_yaw_error_deg: float = 45.0
    maximum_directed_yaw_flip_rate: float = 0.05
    maximum_latency_p95_ms: float = 20.0
    maximum_latency_ms: float = 50.0
    maximum_total_latency_p95_ms: float = 50.0
    maximum_total_latency_ms: float = 100.0


def _deduplicate(samples: Sequence[PoseSample]) -> list[PoseSample]:
    by_stamp = {sample.stamp_ns: sample for sample in samples}
    return [by_stamp[stamp] for stamp in sorted(by_stamp)]


def interpolate_with_side_gate(
    samples: Sequence[PoseSample],
    stamp_ns: int,
    maximum_side_gap_s: float,
) -> TimedInterpolation:
    """Interpolate XY/shortest-yaw with an independent gate on each side."""

    ordered = _deduplicate(samples)
    stamps = [sample.stamp_ns for sample in ordered]
    return _interpolate_ordered_with_side_gate(
        ordered, stamps, stamp_ns, maximum_side_gap_s
    )


def _interpolate_ordered_with_side_gate(
    ordered: Sequence[PoseSample],
    stamps: Sequence[int],
    stamp_ns: int,
    maximum_side_gap_s: float,
) -> TimedInterpolation:
    """Interpolate a pre-sorted, de-duplicated pose series in O(log n)."""

    if maximum_side_gap_s <= 0.0:
        raise ValueError("maximum_side_gap_s must be positive")
    if not ordered:
        return TimedInterpolation(None, None, None, "no_samples")
    if len(stamps) != len(ordered):
        raise ValueError("ordered samples and stamps differ in length")
    index = bisect.bisect_left(stamps, stamp_ns)
    if index < len(ordered) and ordered[index].stamp_ns == stamp_ns:
        return TimedInterpolation(ordered[index].pose, 0.0, 0.0, None)
    if index == 0 or index == len(ordered):
        return TimedInterpolation(None, None, None, "unbracketed")
    before = ordered[index - 1]
    after = ordered[index]
    bracket_ns = after.stamp_ns - before.stamp_ns
    if bracket_ns <= 0:
        return TimedInterpolation(None, None, None, "invalid_bracket")
    before_gap_s = (stamp_ns - before.stamp_ns) / 1.0e9
    after_gap_s = (after.stamp_ns - stamp_ns) / 1.0e9
    if (
        before_gap_s > maximum_side_gap_s
        or after_gap_s > maximum_side_gap_s
    ):
        return TimedInterpolation(
            None, before_gap_s, after_gap_s, "side_gap"
        )
    fraction = (stamp_ns - before.stamp_ns) / bracket_ns
    yaw_delta = wrap_angle(after.pose.yaw - before.pose.yaw)
    return TimedInterpolation(
        Pose2(
            x=before.pose.x + fraction * (after.pose.x - before.pose.x),
            y=before.pose.y + fraction * (after.pose.y - before.pose.y),
            yaw=wrap_angle(before.pose.yaw + fraction * yaw_delta),
        ),
        before_gap_s,
        after_gap_s,
        None,
    )


def target_cg_in_base(
    ego_cg: Pose2, target_cg: Pose2, ego_rear_to_cg_x_m: float
) -> Pose2:
    """Express the target CG from EGO base/rear axle coordinates."""

    dx = target_cg.x - ego_cg.x
    dy = target_cg.y - ego_cg.y
    cosine = math.cos(ego_cg.yaw)
    sine = math.sin(ego_cg.yaw)
    return Pose2(
        x=cosine * dx + sine * dy + ego_rear_to_cg_x_m,
        y=-sine * dx + cosine * dy,
        yaw=wrap_angle(target_cg.yaw - ego_cg.yaw),
    )


def axial_error(first: float, second: float) -> float:
    difference = abs(wrap_angle(first - second))
    return min(difference, math.pi - difference)


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (math.nan, math.nan)
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return (max(0.0, center - radius), min(1.0, center + radius))


def _validate_temporal_contract(value: str) -> str:
    contract = str(value)
    if contract not in TEMPORAL_CONTRACTS:
        raise ValueError(
            f"unsupported Stage B temporal contract {contract!r}"
        )
    return contract


def _validated_scan_end_offset_s(value: Any) -> float:
    raw_offset_s = float(value)
    if not math.isfinite(raw_offset_s):
        raise RuntimeError("measurement_time_offset_s must be finite")
    if raw_offset_s > SCAN_END_FUTURE_TOLERANCE_S:
        raise RuntimeError(
            "scan-end measurement_time_offset_s is in the future"
        )
    if (
        raw_offset_s
        < -SCAN_END_MAXIMUM_PAST_OFFSET_S
        - SCAN_END_FUTURE_TOLERANCE_S
    ):
        raise RuntimeError(
            "scan-end measurement_time_offset_s exceeds "
            "the maximum past offset"
        )
    # Match the online tracker: a sub-nanosecond positive boundary value is
    # numerical tolerance, not a future measurement.
    return min(0.0, raw_offset_s)


def _required_detection_fields(
    cloud: Any,
    temporal_contract: str,
) -> dict[str, Any]:
    contract = _validate_temporal_contract(temporal_contract)
    expected_fields = (
        _SCAN_END_DETECTION_FIELDS
        if contract == SCAN_END_TEMPORAL_CONTRACT
        else _LEGACY_DETECTION_FIELDS
    )
    expected_point_step = (
        84 if contract == SCAN_END_TEMPORAL_CONTRACT else 80
    )
    actual_fields = [
        (
            str(field.name),
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in cloud.fields
    ]
    if actual_fields != list(expected_fields):
        raise RuntimeError(
            "detection cloud fields differ from the exact "
            f"{contract} publisher schema"
        )
    if int(cloud.point_step) != expected_point_step:
        raise RuntimeError(
            f"{contract} detection point_step must be "
            f"{expected_point_step}"
        )
    return {field.name: field for field in cloud.fields}


def ros_uint8(value: Any) -> int:
    """Normalize Jazzy Python uint8 fields represented as int or one byte."""

    if isinstance(value, (bytes, bytearray)):
        if len(value) != 1:
            raise RuntimeError(f"invalid ROS uint8 byte width {len(value)}")
        return value[0]
    return int(value)


def detections_from_cloud(
    cloud: Any,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> tuple[Detection, ...]:
    contract = _validate_temporal_contract(temporal_contract)
    if str(cloud.header.frame_id) != "base_link":
        raise RuntimeError(
            f"detection frame must be base_link, got {cloud.header.frame_id!r}"
        )
    fields = _required_detection_fields(cloud, contract)
    if int(cloud.height) != 1:
        raise RuntimeError("detection cloud must have height=1")
    if not bool(cloud.is_dense):
        raise RuntimeError("detection cloud must retain is_dense=true")
    count = int(cloud.width) * int(cloud.height)
    if bool(cloud.is_bigendian):
        raise RuntimeError("big-endian detection clouds are unsupported")
    if int(cloud.row_step) != int(cloud.point_step) * int(cloud.width):
        raise RuntimeError("detection cloud row padding is unsupported")
    expected = int(cloud.row_step) * int(cloud.height)
    if len(cloud.data) != expected:
        raise RuntimeError("detection cloud data size differs")
    if count == 0:
        return ()
    names = [
        "x",
        "y",
        "z",
        "yaw",
        "map_x",
        "map_y",
        "map_yaw",
        "heading_source",
        "cluster_label",
        "point_count",
        "reference_inliers",
        "variance_inliers",
        "variance_score",
        "observed_length",
        "observed_width",
        "map_support_distance",
        "track_lateral",
        "track_half_width",
    ]
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        names.append("measurement_time_offset_s")
    formats = (
        ["<f4"] * 7
        + ["<u4", "<i4", "<u4", "<u4", "<u4"]
        + ["<f4"] * 7
    )
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        formats.append("<f4")
    dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": [int(fields[name].offset) for name in names],
            "itemsize": int(cloud.point_step),
        }
    )
    view = np.frombuffer(cloud.data, dtype=dtype, count=count)
    output = []
    for point in view:
        values = [float(point[name]) for name in names[:7]]
        diagnostic_values = [
            float(point[name])
            for name in (
                "variance_score",
                "observed_length",
                "observed_width",
                "map_support_distance",
                "track_lateral",
                "track_half_width",
            )
        ]
        if not all(
            math.isfinite(value)
            for value in values + diagnostic_values
        ):
            raise RuntimeError("detection cloud contains non-finite pose")
        if abs(values[2]) > 1.0e-6:
            raise RuntimeError("Stage B is 2D but detection z is non-zero")
        measurement_time_offset_s = 0.0
        if contract == SCAN_END_TEMPORAL_CONTRACT:
            measurement_time_offset_s = _validated_scan_end_offset_s(
                point["measurement_time_offset_s"]
            )
        output.append(
            Detection(
                x=values[0],
                y=values[1],
                yaw=values[3],
                map_x=values[4],
                map_y=values[5],
                map_yaw=values[6],
                heading_source=int(point["heading_source"]),
                cluster_label=int(point["cluster_label"]),
                point_count=int(point["point_count"]),
                reference_inliers=int(point["reference_inliers"]),
                variance_inliers=int(point["variance_inliers"]),
                variance_score=float(point["variance_score"]),
                observed_length=float(point["observed_length"]),
                observed_width=float(point["observed_width"]),
                map_support_distance=float(
                    point["map_support_distance"]
                ),
                track_lateral=float(point["track_lateral"]),
                track_half_width=float(point["track_half_width"]),
                measurement_time_offset_s=measurement_time_offset_s,
            )
        )
    return tuple(output)


def read_detection_bag(
    bag: Path,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> tuple[
    list[DetectionFrame],
    list[float],
    list[float],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    contract = _validate_temporal_contract(temporal_contract)
    reader, topic_types, deserialize_message, get_message = _open_reader(bag)
    required = {
        DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
        DIAGNOSTIC_TOPIC: "diagnostic_msgs/msg/DiagnosticArray",
        LATENCY_TOPIC: "std_msgs/msg/Float64",
        TOTAL_LATENCY_TOPIC: "std_msgs/msg/Float64",
    }
    optional = {
        SEGMENTATION_DIAGNOSTIC_TOPIC: (
            "diagnostic_msgs/msg/DiagnosticArray"
        )
    }
    classes = {}
    for topic, type_name in required.items():
        actual = topic_types.get(topic)
        if actual != type_name:
            raise RuntimeError(
                f"{topic} has type {actual!r}, expected {type_name!r}"
            )
        classes[topic] = get_message(type_name)
    for topic, type_name in optional.items():
        actual = topic_types.get(topic)
        if actual is None:
            continue
        if actual != type_name:
            raise RuntimeError(
                f"{topic} has type {actual!r}, expected {type_name!r}"
            )
        classes[topic] = get_message(type_name)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(classes)))
    frames: list[DetectionFrame] = []
    latencies: list[float] = []
    total_latencies: list[float] = []
    diagnostics: list[dict[str, Any]] = []
    segmentation_diagnostics: list[dict[str, Any]] = []
    while reader.has_next():
        topic, serialized, record_stamp_ns = reader.read_next()
        message = deserialize_message(serialized, classes[topic])
        if topic == DETECTION_TOPIC:
            frames.append(
                DetectionFrame(
                    stamp_ns=ros_stamp_ns(message.header.stamp),
                    frame_id=str(message.header.frame_id),
                    detections=detections_from_cloud(message, contract),
                )
            )
        elif topic in (LATENCY_TOPIC, TOTAL_LATENCY_TOPIC):
            value = float(message.data)
            if not math.isfinite(value) or value < 0.0:
                raise RuntimeError("invalid Stage B latency sample")
            if topic == LATENCY_TOPIC:
                latencies.append(value)
            else:
                total_latencies.append(value)
        elif topic in (
            DIAGNOSTIC_TOPIC,
            SEGMENTATION_DIAGNOSTIC_TOPIC,
        ):
            for status in message.status:
                expected_name = (
                    "lidar_detection/vehicle_detection"
                    if topic == DIAGNOSTIC_TOPIC
                    else "lidar_detection/point_cloud_segmentation"
                )
                if status.name != expected_name:
                    continue
                destination = (
                    diagnostics
                    if topic == DIAGNOSTIC_TOPIC
                    else segmentation_diagnostics
                )
                destination.append(
                    {
                        "record_stamp_ns": int(record_stamp_ns),
                        "header_stamp_ns": ros_stamp_ns(message.header.stamp),
                        "level": ros_uint8(status.level),
                        "message": str(status.message),
                        "values": {
                            str(pair.key): str(pair.value)
                            for pair in status.values
                        },
                    }
                )
    by_stamp = {frame.stamp_ns: frame for frame in frames}
    frames = [by_stamp[stamp] for stamp in sorted(by_stamp)]
    if not frames:
        raise RuntimeError(f"{bag} contains no detection frames")
    if not latencies:
        raise RuntimeError(f"{bag} contains no Stage B latency samples")
    if not total_latencies:
        raise RuntimeError(
            f"{bag} contains no Stage B total-latency samples"
        )
    return (
        frames,
        latencies,
        total_latencies,
        diagnostics,
        segmentation_diagnostics,
    )


def vehicle_intersects_union_fov(
    target: Pose2,
    length_m: float,
    width_m: float,
    maximum_range_m: float,
) -> bool:
    """Independent geometric proxy; this is not an occlusion/return test."""

    samples = [(target.x, target.y)]
    cosine = math.cos(target.yaw)
    sine = math.sin(target.yaw)
    for longitudinal in (-0.5 * length_m, 0.5 * length_m):
        for lateral in (-0.5 * width_m, 0.5 * width_m):
            samples.append(
                (
                    target.x + cosine * longitudinal - sine * lateral,
                    target.y + sine * longitudinal + cosine * lateral,
                )
            )
    sensors = (
        (2.222, 0.005, 0.0),
        (1.564, 0.149, 1.9634954084936207),
        (1.574, -0.153, -1.9634954084936207),
    )
    for point_x, point_y in samples:
        for sensor_x, sensor_y, sensor_yaw in sensors:
            dx = point_x - sensor_x
            dy = point_y - sensor_y
            if math.hypot(dx, dy) > maximum_range_m:
                continue
            bearing = wrap_angle(math.atan2(dy, dx) - sensor_yaw)
            if -1.11 <= bearing <= 1.11:
                return True
    return False


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return legacy summaries plus the explicit Figure-12 quantiles.

    The signed distributions retain their sign.  ``absolute_p95`` is included
    separately so a signed p95 is never mistaken for a magnitude error bound.
    """

    if not values:
        return {
            "count": 0,
            "n": 0,
            "minimum": None,
            "mean": None,
            "q2_5": None,
            "q25": None,
            "median": None,
            "q50": None,
            "q75": None,
            "p95": None,
            "q97_5": None,
            "absolute_p95": None,
            "maximum": None,
        }
    finite_values = [float(value) for value in values]
    return {
        "count": len(finite_values),
        "n": len(finite_values),
        "minimum": min(finite_values),
        "mean": statistics.fmean(finite_values),
        "q2_5": percentile(finite_values, 0.025),
        "q25": percentile(finite_values, 0.25),
        "median": percentile(finite_values, 0.5),
        "q50": percentile(finite_values, 0.5),
        "q75": percentile(finite_values, 0.75),
        "p95": percentile(finite_values, 0.95),
        "q97_5": percentile(finite_values, 0.975),
        "absolute_p95": percentile(
            [abs(value) for value in finite_values], 0.95
        ),
        "maximum": max(finite_values),
    }


def _check(
    checks: dict[str, Any],
    failures: list[str],
    name: str,
    value: Any,
    operator: str,
    threshold: Any,
    passed: bool,
) -> None:
    checks[name] = {
        "value": value,
        "operator": operator,
        "threshold": threshold,
        "passed": bool(passed),
    }
    if not passed:
        failures.append(name)


def evaluate(
    frames: Sequence[DetectionFrame],
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    latencies_ms: Sequence[float],
    diagnostics: Sequence[dict[str, Any]],
    thresholds: Thresholds,
    ego_rear_to_cg_x_m: float,
    vehicle_length_m: float,
    vehicle_width_m: float,
    segmentation_diagnostics: Sequence[dict[str, Any]] = (),
    total_latencies_ms: Sequence[float] = (),
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> dict[str, Any]:
    contract = _validate_temporal_contract(temporal_contract)
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        if not segmentation_diagnostics:
            raise RuntimeError(
                "scan-end Stage B evaluation requires Stage A diagnostics"
            )
        final_segmentation_values = segmentation_diagnostics[-1].get(
            "values"
        )
        if not isinstance(final_segmentation_values, dict):
            raise RuntimeError(
                "final Stage A diagnostic has no values object"
            )
        if (
            final_segmentation_values.get(
                "motion_compensation_reference_time"
            )
            != "scan_end"
        ):
            raise RuntimeError(
                "scan-end Stage B evaluation requires "
                "motion_compensation_reference_time=scan_end"
            )
    frame_reports = []
    rejection_counts: Counter[str] = Counter()
    associated_reports = []
    reference_reports = []
    geometric_reports = []
    unmatched_detections = 0
    scans_with_unmatched = 0
    unresolved_detections = 0
    unresolved_scans_with_detections = 0
    family_hypotheses = 0
    fragment_hypotheses = 0
    scans_with_fragments = 0
    family_multiplicity: Counter[int] = Counter()
    family_label_multiplicity: Counter[int] = Counter()
    excluded_x_by_bin: Counter[str] = Counter()
    excluded_scans_by_bin: defaultdict[str, set[int]] = defaultdict(set)
    unresolved_x_by_bin: Counter[str] = Counter()
    unresolved_scans_by_bin: defaultdict[str, set[int]] = defaultdict(set)
    heading_sources: Counter[str] = Counter()
    measurement_target_before_gaps_s: list[float] = []
    measurement_target_after_gaps_s: list[float] = []
    measurement_target_extended_gate_uses = 0
    ordered_target_samples = _deduplicate(target_samples)
    ordered_target_stamps = [
        sample.stamp_ns for sample in ordered_target_samples
    ]
    ordered_ego_samples = _deduplicate(ego_samples)
    ordered_ego_stamps = [
        sample.stamp_ns for sample in ordered_ego_samples
    ]

    def signed_x_bin(value: float) -> str | None:
        if not -100.0 <= value < 100.0:
            return None
        lower = int(math.floor(value / 10.0) * 10)
        return f"[{lower},{lower + 10})"

    for frame in frames:
        target_interp = _interpolate_ordered_with_side_gate(
            ordered_target_samples,
            ordered_target_stamps,
            frame.stamp_ns,
            thresholds.target_max_side_gap_s,
        )
        ego_interp = _interpolate_ordered_with_side_gate(
            ordered_ego_samples,
            ordered_ego_stamps,
            frame.stamp_ns,
            thresholds.ego_max_side_gap_s,
        )
        report: dict[str, Any] = {
            "stamp_ns": frame.stamp_ns,
            "detection_count": len(frame.detections),
            "all_scan": True,
            "reference_resolved": False,
            "geometric_eligible": False,
            "eligible": False,
            "rejection_reason": None,
            "target": None,
            "target_at_header": None,
            "detection_references": [],
            "geometric_fov_proxy": None,
            "association": None,
            "target_family_count": None,
            "fragmentation_proxy_count": None,
            "id10_excluded_candidate_proxy_count": None,
            "unresolved_candidate_count": 0,
        }
        if target_interp.pose is None:
            reason = f"target_{target_interp.reason}"
            report["rejection_reason"] = reason
            rejection_counts[reason] += 1
            report["unresolved_candidate_count"] = len(frame.detections)
            unresolved_detections += len(frame.detections)
            unresolved_scans_with_detections += int(bool(frame.detections))
            for detection in frame.detections:
                label = signed_x_bin(detection.x)
                if label is not None:
                    unresolved_x_by_bin[label] += 1
                    unresolved_scans_by_bin[label].add(frame.stamp_ns)
            frame_reports.append(report)
            continue
        if ego_interp.pose is None:
            reason = f"ego_{ego_interp.reason}"
            report["rejection_reason"] = reason
            rejection_counts[reason] += 1
            report["unresolved_candidate_count"] = len(frame.detections)
            unresolved_detections += len(frame.detections)
            unresolved_scans_with_detections += int(bool(frame.detections))
            for detection in frame.detections:
                label = signed_x_bin(detection.x)
                if label is not None:
                    unresolved_x_by_bin[label] += 1
                    unresolved_scans_by_bin[label].add(frame.stamp_ns)
            frame_reports.append(report)
            continue
        target_at_header = target_cg_in_base(
            ego_interp.pose, target_interp.pose, ego_rear_to_cg_x_m
        )
        target_range = math.hypot(
            target_at_header.x, target_at_header.y
        )
        in_fov = vehicle_intersects_union_fov(
            target_at_header,
            vehicle_length_m,
            vehicle_width_m,
            thresholds.maximum_reference_range_m,
        )
        header_target_report = {
            "stamp_ns": frame.stamp_ns,
            "x_m": target_at_header.x,
            "y_m": target_at_header.y,
            "yaw_rad": target_at_header.yaw,
            "range_m": target_range,
            "map_x_m": target_interp.pose.x,
            "map_y_m": target_interp.pose.y,
            "map_yaw_rad": target_interp.pose.yaw,
        }
        # Compatibility: Stage C historically consumes ``target``.  It remains
        # an exact alias of the explicit scan/header-time target and must never
        # be replaced with a per-detection measurement-time reference.
        report["target"] = dict(header_target_report)
        report["target_at_header"] = dict(header_target_report)
        report["reference_resolved"] = True
        report["reference_in_operating_range"] = (
            target_range <= thresholds.maximum_reference_range_m
        )
        report["geometric_fov_proxy"] = in_fov
        report["geometric_eligible"] = in_fov
        # Compatibility: "eligible" now means reference-resolved.  The
        # independent geometric subset is exposed separately.
        report["eligible"] = True
        detection_reference_poses: list[
            tuple[int, Pose2, Pose2]
        ] = []
        detection_reference_reports: list[dict[str, Any]] = []
        for detection_index, detection in enumerate(frame.detections):
            if contract == SCAN_END_TEMPORAL_CONTRACT:
                applied_offset_s = _validated_scan_end_offset_s(
                    detection.measurement_time_offset_s
                )
                measurement_stamp_ns = frame.stamp_ns + int(
                    round(applied_offset_s * 1.0e9)
                )
                measurement_target_interp = (
                    _interpolate_ordered_with_side_gate(
                        ordered_target_samples,
                        ordered_target_stamps,
                        measurement_stamp_ns,
                        thresholds.measurement_target_max_side_gap_s,
                    )
                )
                if measurement_target_interp.pose is None:
                    raise RuntimeError(
                        "measurement-time id=10 reference interpolation "
                        f"failed for frame {frame.stamp_ns}, detection "
                        f"{detection_index}: "
                        f"{measurement_target_interp.reason}; "
                        "before_gap_s="
                        f"{measurement_target_interp.before_gap_s}, "
                        "after_gap_s="
                        f"{measurement_target_interp.after_gap_s}, "
                        "maximum_side_gap_s="
                        f"{thresholds.measurement_target_max_side_gap_s}"
                    )
                target_at_measurement_map = (
                    measurement_target_interp.pose
                )
                before_gap_s = measurement_target_interp.before_gap_s
                after_gap_s = measurement_target_interp.after_gap_s
                if before_gap_s is None or after_gap_s is None:
                    raise RuntimeError(
                        "resolved measurement-time interpolation is missing "
                        "side-gap evidence"
                    )
                measurement_target_before_gaps_s.append(before_gap_s)
                measurement_target_after_gaps_s.append(after_gap_s)
                used_extended_gate = (
                    before_gap_s > thresholds.target_max_side_gap_s
                    or after_gap_s > thresholds.target_max_side_gap_s
                )
                measurement_target_extended_gate_uses += int(
                    used_extended_gate
                )
            else:
                applied_offset_s = 0.0
                measurement_stamp_ns = frame.stamp_ns
                target_at_measurement_map = target_interp.pose
                before_gap_s = target_interp.before_gap_s
                after_gap_s = target_interp.after_gap_s
                used_extended_gate = False
            # Deskewed Stage-A points and Stage-B base coordinates are
            # expressed in the common header/reference base frame.  Only the
            # moving target is sampled at measurement time; using ego(t_meas)
            # here would put the truth into a different coordinate frame.
            target_at_measurement_base = target_cg_in_base(
                ego_interp.pose,
                target_at_measurement_map,
                ego_rear_to_cg_x_m,
            )
            target_measurement_report = {
                "stamp_ns": measurement_stamp_ns,
                "x_m": target_at_measurement_base.x,
                "y_m": target_at_measurement_base.y,
                "yaw_rad": target_at_measurement_base.yaw,
                "range_m": math.hypot(
                    target_at_measurement_base.x,
                    target_at_measurement_base.y,
                ),
                "map_x_m": target_at_measurement_map.x,
                "map_y_m": target_at_measurement_map.y,
                "map_yaw_rad": target_at_measurement_map.yaw,
            }
            distance = math.hypot(
                detection.x - target_at_measurement_base.x,
                detection.y - target_at_measurement_base.y,
            )
            detection_reference_poses.append(
                (
                    measurement_stamp_ns,
                    target_at_measurement_base,
                    target_at_measurement_map,
                )
            )
            detection_reference_reports.append(
                {
                    "detection_index": detection_index,
                    "measurement_time_offset_s": applied_offset_s,
                    "measurement_stamp_ns": measurement_stamp_ns,
                    "target_interpolation": {
                        "before_gap_s": before_gap_s,
                        "after_gap_s": after_gap_s,
                        "maximum_side_gap_s": (
                            thresholds.measurement_target_max_side_gap_s
                            if contract == SCAN_END_TEMPORAL_CONTRACT
                            else thresholds.target_max_side_gap_s
                        ),
                        "used_measurement_time_extended_gate": (
                            used_extended_gate
                        ),
                    },
                    "target_at_measurement": target_measurement_report,
                    "distance_m": distance,
                }
            )
        report["detection_references"] = detection_reference_reports
        distances = [
            float(reference["distance_m"])
            for reference in detection_reference_reports
        ]
        nearest_index = (
            min(range(len(distances)), key=distances.__getitem__)
            if distances
            else None
        )
        associated = (
            nearest_index is not None
            and distances[nearest_index] <= thresholds.association_gate_m
        )
        family_indices = [
            index
            for index, distance in enumerate(distances)
            if distance <= thresholds.association_gate_m
        ]
        family_index_set = set(family_indices)
        excluded_indices = [
            index
            for index in range(len(frame.detections))
            if index not in family_index_set
        ]
        family_count = len(family_indices)
        fragments = max(0, family_count - 1)
        unmatched = len(excluded_indices)
        family_hypotheses += family_count
        fragment_hypotheses += fragments
        scans_with_fragments += int(fragments > 0)
        if family_count:
            family_multiplicity[family_count] += 1
            family_label_multiplicity[
                len(
                    {
                        frame.detections[index].cluster_label
                        for index in family_indices
                    }
                )
            ] += 1
        unmatched_detections += unmatched
        scans_with_unmatched += int(unmatched > 0)
        for index in excluded_indices:
            label = signed_x_bin(frame.detections[index].x)
            if label is not None:
                excluded_x_by_bin[label] += 1
                excluded_scans_by_bin[label].add(frame.stamp_ns)
        report["target_family_count"] = family_count
        report["fragmentation_proxy_count"] = fragments
        report["id10_excluded_candidate_proxy_count"] = unmatched
        report["unmatched_detection_proxy_count"] = unmatched
        report["association"] = {
            "matched": associated,
            "target_family_count": family_count,
            "target_family_cluster_labels": [
                frame.detections[index].cluster_label
                for index in family_indices
            ],
            "fragmentation_proxy_count": fragments,
            "id10_excluded_candidate_proxy_count": unmatched,
            "nearest_distance_m": (
                distances[nearest_index] if nearest_index is not None else None
            ),
        }
        if nearest_index is not None:
            nearest_reference = detection_reference_reports[nearest_index]
            report["association"].update(
                {
                    "measurement_time_offset_s": nearest_reference[
                        "measurement_time_offset_s"
                    ],
                    "measurement_stamp_ns": nearest_reference[
                        "measurement_stamp_ns"
                    ],
                    "target_at_measurement": nearest_reference[
                        "target_at_measurement"
                    ],
                }
            )
        reference_reports.append(report)
        if in_fov:
            geometric_reports.append(report)
        if associated and nearest_index is not None:
            detection = frame.detections[nearest_index]
            (
                _,
                target_at_measurement_base,
                target_at_measurement_map,
            ) = detection_reference_poses[nearest_index]
            error_x = detection.x - target_at_measurement_base.x
            error_y = detection.y - target_at_measurement_base.y
            position_error = math.hypot(error_x, error_y)
            directed_signed_yaw = wrap_angle(
                detection.yaw - target_at_measurement_base.yaw
            )
            directed_yaw = abs(directed_signed_yaw)
            axial_yaw = axial_error(
                detection.yaw, target_at_measurement_base.yaw
            )
            map_error_x = detection.map_x - target_at_measurement_map.x
            map_error_y = detection.map_y - target_at_measurement_map.y
            map_position_error = math.hypot(map_error_x, map_error_y)
            map_directed_signed_yaw = wrap_angle(
                detection.map_yaw - target_at_measurement_map.yaw
            )
            map_directed_yaw = abs(map_directed_signed_yaw)
            map_axial_yaw = axial_error(
                detection.map_yaw, target_at_measurement_map.yaw
            )
            source = (
                "REF"
                if detection.heading_source == 0
                else ("VAR" if detection.heading_source == 1 else "UNKNOWN")
            )
            heading_sources[source] += 1
            association = report["association"]
            association.update(
                {
                    "detection_index": nearest_index,
                    "cluster_label": detection.cluster_label,
                    "heading_source": source,
                    "error_x_m": error_x,
                    "error_y_m": error_y,
                    "position_error_m": position_error,
                    "directed_signed_yaw_error_rad": directed_signed_yaw,
                    "directed_yaw_error_rad": directed_yaw,
                    "axial_yaw_error_rad": axial_yaw,
                    "map_error_x_m": map_error_x,
                    "map_error_y_m": map_error_y,
                    "map_position_error_m": map_position_error,
                    "map_directed_signed_yaw_error_rad": (
                        map_directed_signed_yaw
                    ),
                    "map_directed_yaw_error_rad": map_directed_yaw,
                    "map_axial_yaw_error_rad": map_axial_yaw,
                    "reference_inliers": detection.reference_inliers,
                    "variance_inliers": detection.variance_inliers,
                }
            )
            associated_reports.append(report)
        frame_reports.append(report)

    all_scan_count = len(frame_reports)
    reference_count = len(reference_reports)
    geometric_count = len(geometric_reports)
    eligible_count = reference_count
    associated_count = len(associated_reports)
    recall = associated_count / reference_count if reference_count else 0.0
    recall_interval = wilson_interval(associated_count, reference_count)
    geometric_associated = sum(
        bool(report["association"]["matched"]) for report in geometric_reports
    )
    geometric_recall = (
        geometric_associated / geometric_count if geometric_count else 0.0
    )
    geometric_interval = wilson_interval(
        geometric_associated, geometric_count
    )
    near = [
        report
        for report in reference_reports
        if abs(float(report["target"]["x_m"])) <= 40.0
    ]
    near_associated = sum(
        bool(report["association"]["matched"]) for report in near
    )
    near_recall = near_associated / len(near) if near else 0.0
    near_interval = wilson_interval(near_associated, len(near))

    position_errors = [
        float(report["association"]["position_error_m"])
        for report in associated_reports
    ]
    error_x = [
        float(report["association"]["error_x_m"])
        for report in associated_reports
    ]
    error_y = [
        float(report["association"]["error_y_m"])
        for report in associated_reports
    ]
    axial_yaw_deg = [
        math.degrees(float(report["association"]["axial_yaw_error_rad"]))
        for report in associated_reports
    ]
    directed_signed_yaw_deg = [
        math.degrees(
            float(report["association"]["directed_signed_yaw_error_rad"])
        )
        for report in associated_reports
    ]
    directed_yaw = [
        float(report["association"]["directed_yaw_error_rad"])
        for report in associated_reports
    ]
    directed_yaw_deg = [math.degrees(value) for value in directed_yaw]
    map_position_errors = [
        float(report["association"]["map_position_error_m"])
        for report in associated_reports
    ]
    map_error_x = [
        float(report["association"]["map_error_x_m"])
        for report in associated_reports
    ]
    map_error_y = [
        float(report["association"]["map_error_y_m"])
        for report in associated_reports
    ]
    map_axial_yaw_deg = [
        math.degrees(
            float(report["association"]["map_axial_yaw_error_rad"])
        )
        for report in associated_reports
    ]
    map_directed_signed_yaw_deg = [
        math.degrees(
            float(
                report["association"][
                    "map_directed_signed_yaw_error_rad"
                ]
            )
        )
        for report in associated_reports
    ]
    map_directed_yaw_deg = [
        math.degrees(
            float(report["association"]["map_directed_yaw_error_rad"])
        )
        for report in associated_reports
    ]
    directed_flips = sum(error > 0.5 * math.pi for error in directed_yaw)
    directed_flip_rate = (
        directed_flips / associated_count if associated_count else 1.0
    )
    unmatched_per_scan = (
        unmatched_detections / reference_count
        if reference_count
        else None
    )
    unmatched_per_all_scan = (
        unmatched_detections / all_scan_count if all_scan_count else None
    )
    scans_unmatched_rate = (
        scans_with_unmatched / all_scan_count if all_scan_count else 1.0
    )
    unmatched_interval = wilson_interval(
        scans_with_unmatched, all_scan_count
    )
    unresolved_scan_rate = (
        unresolved_scans_with_detections / all_scan_count
        if all_scan_count
        else 1.0
    )
    unresolved_interval = wilson_interval(
        unresolved_scans_with_detections, all_scan_count
    )

    bins: dict[str, dict[str, Any]] = {}
    for lower in range(-100, 100, 10):
        upper = lower + 10
        label = f"[{lower},{upper})"
        entries = [
            report
            for report in reference_reports
            if lower <= float(report["target"]["x_m"]) < upper
        ]
        matched = sum(
            bool(report["association"]["matched"]) for report in entries
        )
        interval = wilson_interval(matched, len(entries))
        geometric_entries = [
            report for report in entries if report["geometric_eligible"]
        ]
        geometric_matched = sum(
            bool(report["association"]["matched"])
            for report in geometric_entries
        )
        geometric_bin_interval = wilson_interval(
            geometric_matched, len(geometric_entries)
        )
        excluded_bin_count = excluded_x_by_bin[label]
        excluded_bin_scans = len(excluded_scans_by_bin[label])
        unresolved_bin_count = unresolved_x_by_bin[label]
        unresolved_bin_scans = len(unresolved_scans_by_bin[label])
        bins[label] = {
            # Compatibility alias: this is now the reference-resolved
            # denominator required by Figure 11, not an FOV-filtered set.
            "eligible": len(entries),
            "reference_resolved": len(entries),
            "matched": matched,
            "recall": matched / len(entries) if entries else None,
            "wilson_95": (
                [interval[0], interval[1]] if entries else [None, None]
            ),
            "geometric_eligible": len(geometric_entries),
            "geometric_matched": geometric_matched,
            "geometric_recall": (
                geometric_matched / len(geometric_entries)
                if geometric_entries
                else None
            ),
            "geometric_wilson_95": (
                [geometric_bin_interval[0], geometric_bin_interval[1]]
                if geometric_entries
                else [None, None]
            ),
            "id10_excluded_candidates": excluded_bin_count,
            "id10_excluded_candidates_per_all_scan": (
                excluded_bin_count / all_scan_count
                if all_scan_count
                else None
            ),
            "scans_with_id10_excluded_candidates": excluded_bin_scans,
            "id10_excluded_scan_rate_per_all_scan": (
                excluded_bin_scans / all_scan_count
                if all_scan_count
                else None
            ),
            "unresolved_candidates": unresolved_bin_count,
            "scans_with_unresolved_candidates": unresolved_bin_scans,
            "unresolved_candidates_per_all_scan": (
                unresolved_bin_count / all_scan_count
                if all_scan_count
                else None
            ),
            "section_v_comparable_denominator": len(entries) >= 100,
            "paper_requires_minimum_100_scans": False,
        }

    latency = _distribution(latencies_ms)
    total_latency = _distribution(total_latencies_ms)
    checks: dict[str, Any] = {}
    failures: list[str] = []
    recall_wilson_lower = (
        recall_interval[0] if reference_count else None
    )
    near_wilson_lower = near_interval[0] if near else None
    _check(
        checks,
        failures,
        "eligible_scans",
        eligible_count,
        ">=",
        thresholds.minimum_eligible_scans,
        eligible_count >= thresholds.minimum_eligible_scans,
    )
    _check(
        checks,
        failures,
        "associated_scans",
        associated_count,
        ">=",
        thresholds.minimum_associated_scans,
        associated_count >= thresholds.minimum_associated_scans,
    )
    _check(
        checks,
        failures,
        "overall_recall",
        recall,
        ">=",
        thresholds.minimum_overall_recall,
        recall >= thresholds.minimum_overall_recall,
    )
    _check(
        checks,
        failures,
        "overall_recall_wilson_lower",
        recall_wilson_lower,
        ">=",
        thresholds.minimum_overall_recall_wilson_lower,
        recall_wilson_lower is not None
        and recall_wilson_lower
        >= thresholds.minimum_overall_recall_wilson_lower,
    )
    _check(
        checks,
        failures,
        "near_abs_x_le_40_recall",
        near_recall,
        ">=",
        thresholds.minimum_near_recall,
        near_recall >= thresholds.minimum_near_recall,
    )
    _check(
        checks,
        failures,
        "near_recall_wilson_lower",
        near_wilson_lower,
        ">=",
        thresholds.minimum_near_recall_wilson_lower,
        near_wilson_lower is not None
        and near_wilson_lower
        >= thresholds.minimum_near_recall_wilson_lower,
    )
    median_position = percentile(position_errors, 0.5)
    p95_position = percentile(position_errors, 0.95)
    _check(
        checks,
        failures,
        "median_position_error_m",
        median_position,
        "<=",
        thresholds.maximum_median_position_error_m,
        median_position is not None
        and median_position <= thresholds.maximum_median_position_error_m,
    )
    _check(
        checks,
        failures,
        "p95_position_error_m",
        p95_position,
        "<=",
        thresholds.maximum_p95_position_error_m,
        p95_position is not None
        and p95_position <= thresholds.maximum_p95_position_error_m,
    )
    map_median_position = percentile(map_position_errors, 0.5)
    map_p95_position = percentile(map_position_errors, 0.95)
    _check(
        checks,
        failures,
        "map_median_position_error_m",
        map_median_position,
        "<=",
        thresholds.maximum_median_position_error_m,
        map_median_position is not None
        and map_median_position
        <= thresholds.maximum_median_position_error_m,
    )
    _check(
        checks,
        failures,
        "map_p95_position_error_m",
        map_p95_position,
        "<=",
        thresholds.maximum_p95_position_error_m,
        map_p95_position is not None
        and map_p95_position <= thresholds.maximum_p95_position_error_m,
    )
    mean_error_x = statistics.fmean(error_x) if error_x else None
    mean_error_y = statistics.fmean(error_y) if error_y else None
    mean_map_error_x = (
        statistics.fmean(map_error_x) if map_error_x else None
    )
    mean_map_error_y = (
        statistics.fmean(map_error_y) if map_error_y else None
    )
    _check(
        checks,
        failures,
        "absolute_x_bias_m",
        abs(mean_error_x) if mean_error_x is not None else None,
        "<=",
        thresholds.maximum_absolute_axis_bias_m,
        mean_error_x is not None
        and abs(mean_error_x) <= thresholds.maximum_absolute_axis_bias_m,
    )
    _check(
        checks,
        failures,
        "absolute_y_bias_m",
        abs(mean_error_y) if mean_error_y is not None else None,
        "<=",
        thresholds.maximum_absolute_axis_bias_m,
        mean_error_y is not None
        and abs(mean_error_y) <= thresholds.maximum_absolute_axis_bias_m,
    )
    _check(
        checks,
        failures,
        "map_absolute_x_bias_m",
        abs(mean_map_error_x) if mean_map_error_x is not None else None,
        "<=",
        thresholds.maximum_absolute_axis_bias_m,
        mean_map_error_x is not None
        and abs(mean_map_error_x)
        <= thresholds.maximum_absolute_axis_bias_m,
    )
    _check(
        checks,
        failures,
        "map_absolute_y_bias_m",
        abs(mean_map_error_y) if mean_map_error_y is not None else None,
        "<=",
        thresholds.maximum_absolute_axis_bias_m,
        mean_map_error_y is not None
        and abs(mean_map_error_y)
        <= thresholds.maximum_absolute_axis_bias_m,
    )
    median_axial = percentile(axial_yaw_deg, 0.5)
    p95_axial = percentile(axial_yaw_deg, 0.95)
    map_median_axial = percentile(map_axial_yaw_deg, 0.5)
    map_p95_axial = percentile(map_axial_yaw_deg, 0.95)
    median_directed = percentile(directed_yaw_deg, 0.5)
    p95_directed = percentile(directed_yaw_deg, 0.95)
    map_median_directed = percentile(map_directed_yaw_deg, 0.5)
    map_p95_directed = percentile(map_directed_yaw_deg, 0.95)
    _check(
        checks,
        failures,
        "median_directed_yaw_error_deg",
        median_directed,
        "<=",
        thresholds.maximum_median_directed_yaw_error_deg,
        median_directed is not None
        and median_directed
        <= thresholds.maximum_median_directed_yaw_error_deg,
    )
    _check(
        checks,
        failures,
        "p95_directed_yaw_error_deg",
        p95_directed,
        "<=",
        thresholds.maximum_p95_directed_yaw_error_deg,
        p95_directed is not None
        and p95_directed <= thresholds.maximum_p95_directed_yaw_error_deg,
    )
    _check(
        checks,
        failures,
        "map_median_directed_yaw_error_deg",
        map_median_directed,
        "<=",
        thresholds.maximum_median_directed_yaw_error_deg,
        map_median_directed is not None
        and map_median_directed
        <= thresholds.maximum_median_directed_yaw_error_deg,
    )
    _check(
        checks,
        failures,
        "map_p95_directed_yaw_error_deg",
        map_p95_directed,
        "<=",
        thresholds.maximum_p95_directed_yaw_error_deg,
        map_p95_directed is not None
        and map_p95_directed
        <= thresholds.maximum_p95_directed_yaw_error_deg,
    )
    _check(
        checks,
        failures,
        "directed_yaw_flip_rate",
        directed_flip_rate,
        "<=",
        thresholds.maximum_directed_yaw_flip_rate,
        directed_flip_rate <= thresholds.maximum_directed_yaw_flip_rate,
    )
    _check(
        checks,
        failures,
        "latency_p95_ms",
        latency["p95"],
        "<=",
        thresholds.maximum_latency_p95_ms,
        latency["p95"] is not None
        and float(latency["p95"]) <= thresholds.maximum_latency_p95_ms,
    )
    _check(
        checks,
        failures,
        "latency_maximum_ms",
        latency["maximum"],
        "<=",
        thresholds.maximum_latency_ms,
        latency["maximum"] is not None
        and float(latency["maximum"]) <= thresholds.maximum_latency_ms,
    )
    if total_latencies_ms:
        _check(
            checks,
            failures,
            "total_latency_p95_ms",
            total_latency["p95"],
            "<=",
            thresholds.maximum_total_latency_p95_ms,
            total_latency["p95"] is not None
            and float(total_latency["p95"])
            <= thresholds.maximum_total_latency_p95_ms,
        )
        _check(
            checks,
            failures,
            "total_latency_maximum_ms",
            total_latency["maximum"],
            "<=",
            thresholds.maximum_total_latency_ms,
            total_latency["maximum"] is not None
            and float(total_latency["maximum"])
            <= thresholds.maximum_total_latency_ms,
        )

    sensitivity = {}
    frames_by_stamp = {frame.stamp_ns: frame for frame in frames}
    for gate in (3.0, 5.0, 8.0):
        matched = 0
        hypotheses = 0
        fragments = 0
        multiple_frames = 0
        for report in reference_reports:
            frame = frames_by_stamp[int(report["stamp_ns"])]
            references = report["detection_references"]
            family_count = sum(
                math.hypot(
                    detection.x
                    - float(
                        references[index]["target_at_measurement"][
                            "x_m"
                        ]
                    ),
                    detection.y
                    - float(
                        references[index]["target_at_measurement"][
                            "y_m"
                        ]
                    ),
                )
                <= gate
                for index, detection in enumerate(frame.detections)
            )
            matched += int(family_count > 0)
            hypotheses += family_count
            fragments += max(0, family_count - 1)
            multiple_frames += int(family_count > 1)
        sensitivity[str(gate)] = {
            "matched": matched,
            "eligible": reference_count,
            "reference_resolved": reference_count,
            "recall": matched / reference_count if reference_count else None,
            "target_family_hypotheses": hypotheses,
            "fragmentation_proxy_count": fragments,
            "scans_with_multiple_target_family_hypotheses": multiple_frames,
        }

    final_diagnostic = diagnostics[-1] if diagnostics else None
    final_segmentation_diagnostic = (
        segmentation_diagnostics[-1]
        if segmentation_diagnostics
        else None
    )
    runtime_audit: dict[str, Any] = {
        "available": final_diagnostic is not None,
        "segmentation_available": (
            final_segmentation_diagnostic is not None
        ),
    }
    if final_diagnostic is not None:
        values = final_diagnostic["values"]

        def counter(name: str) -> int:
            if name not in values:
                raise RuntimeError(
                    f"final Stage B diagnostic is missing {name}"
                )
            return int(values[name])

        input_clouds = counter("input_clouds")
        output_frames = counter("output_frames")
        processed_frames = counter("processed_frames")
        pending_cloud_depth = counter("pending_cloud_depth")
        ros_time_epoch_resets = counter("ros_time_epoch_resets")
        pending_clouds_discarded = counter(
            "pending_clouds_discarded_on_epoch_reset"
        )
        pending_clouds_finalized = counter(
            "pending_clouds_finalized_on_epoch_reset"
        )
        runtime_rejections = sum(
            counter(name)
            for name in (
                "no_pose_frames",
                "no_track_frames",
                "stale_track_frames",
                "ego_outside_track_frames",
                "frame_errors",
                "processing_errors",
            )
        )
        pending_failures = sum(
            counter(name)
            for name in (
                "odometry_wait_timeouts",
                "pending_cloud_overflows",
            )
        ) + (
            pending_cloud_depth
            + ros_time_epoch_resets
            + pending_clouds_discarded
            + pending_clouds_finalized
        )
        monotonic_counter_names = (
            "input_clouds",
            "output_frames",
            "processed_frames",
            "no_pose_frames",
            "no_track_frames",
            "stale_track_frames",
            "ego_outside_track_frames",
            "frame_errors",
            "processing_errors",
            "odometry_wait_timeouts",
            "pending_cloud_overflows",
            "ros_time_epoch_resets",
            "pending_clouds_discarded_on_epoch_reset",
            "pending_clouds_finalized_on_epoch_reset",
        )
        counter_monotonic: dict[str, bool] = {}
        counter_ranges: dict[str, dict[str, int]] = {}
        for name in monotonic_counter_names:
            series: list[int] = []
            for index, diagnostic in enumerate(diagnostics):
                diagnostic_values = diagnostic.get("values")
                if not isinstance(diagnostic_values, dict):
                    raise RuntimeError(
                        "Stage B diagnostic "
                        f"{index} has no values object"
                    )
                if name not in diagnostic_values:
                    raise RuntimeError(
                        "Stage B diagnostic "
                        f"{index} is missing {name}"
                    )
                value = int(diagnostic_values[name])
                if value < 0:
                    raise RuntimeError(
                        f"Stage B diagnostic {index} has negative {name}"
                    )
                series.append(value)
            monotonic = all(
                current >= previous
                for previous, current in zip(series, series[1:])
            )
            counter_monotonic[name] = monotonic
            counter_ranges[name] = {
                "first": series[0],
                "last": series[-1],
            }
        completeness_counts = {
            "input_clouds": input_clouds,
            "output_frames": output_frames,
            "bag_detection_frames": len(frames),
            "latency_samples": len(latencies_ms),
            "diagnostic_samples": len(diagnostics),
        }
        if total_latencies_ms:
            completeness_counts["total_latency_samples"] = len(
                total_latencies_ms
            )
        complete = len(set(completeness_counts.values())) == 1
        _check(
            checks,
            failures,
            "stage_b_output_completeness",
            completeness_counts,
            "all_equal",
            True,
            complete,
        )
        _check(
            checks,
            failures,
            "stage_b_runtime_rejections",
            runtime_rejections,
            "==",
            0,
            runtime_rejections == 0,
        )
        _check(
            checks,
            failures,
            "stage_b_pending_failures",
            pending_failures,
            "==",
            0,
            pending_failures == 0,
        )
        for name, value in (
            ("stage_b_pending_cloud_depth", pending_cloud_depth),
            ("stage_b_ros_time_epoch_resets", ros_time_epoch_resets),
            (
                "stage_b_pending_clouds_discarded_on_epoch_reset",
                pending_clouds_discarded,
            ),
            (
                "stage_b_pending_clouds_finalized_on_epoch_reset",
                pending_clouds_finalized,
            ),
        ):
            _check(
                checks,
                failures,
                name,
                value,
                "==",
                0,
                value == 0,
            )
        _check(
            checks,
            failures,
            "stage_b_runtime_counters_monotonic",
            counter_monotonic,
            "all_true",
            True,
            all(counter_monotonic.values()),
        )
        _check(
            checks,
            failures,
            "stage_b_processed_frames",
            processed_frames,
            "==",
            input_clouds,
            processed_frames == input_clouds,
        )
        runtime_audit.update(
            {
                "input_clouds": input_clouds,
                "output_frames": output_frames,
                "processed_frames": processed_frames,
                "runtime_rejections": runtime_rejections,
                "pending_failures": pending_failures,
                "pending_cloud_depth": pending_cloud_depth,
                "ros_time_epoch_resets": ros_time_epoch_resets,
                "pending_clouds_discarded_on_epoch_reset": (
                    pending_clouds_discarded
                ),
                "pending_clouds_finalized_on_epoch_reset": (
                    pending_clouds_finalized
                ),
                "counter_monotonic": counter_monotonic,
                "counter_ranges": counter_ranges,
                "diagnostic_samples_checked_for_monotonicity": len(
                    diagnostics
                ),
            }
        )
    if final_segmentation_diagnostic is not None:
        segmentation_values = final_segmentation_diagnostic["values"]
        processed_sets = int(segmentation_values["processed_sets"])
        segmentation_failures = sum(
            int(segmentation_values[name])
            for name in (
                "processing_errors",
                "processing_queue_drops",
                "sync_drops_total",
            )
        )
        _check(
            checks,
            failures,
            "stage_a_to_b_delivery",
            {
                "stage_a_processed_sets": processed_sets,
                "stage_b_input_clouds": runtime_audit.get(
                    "input_clouds"
                ),
            },
            "equal",
            True,
            runtime_audit.get("input_clouds") == processed_sets,
        )
        _check(
            checks,
            failures,
            "stage_a_runtime_failures",
            segmentation_failures,
            "==",
            0,
            segmentation_failures == 0,
        )
        runtime_audit.update(
            {
                "stage_a_processed_sets": processed_sets,
                "stage_a_runtime_failures": segmentation_failures,
            }
        )
    recall_interval_json = (
        list(recall_interval) if reference_count else [None, None]
    )
    geometric_interval_json = (
        list(geometric_interval) if geometric_count else [None, None]
    )
    near_interval_json = list(near_interval) if near else [None, None]
    unmatched_interval_json = (
        list(unmatched_interval) if all_scan_count else [None, None]
    )
    unresolved_interval_json = (
        list(unresolved_interval) if all_scan_count else [None, None]
    )
    base_x_distribution = {
        **_distribution(error_x),
        "bias": mean_error_x,
    }
    base_y_distribution = {
        **_distribution(error_y),
        "bias": mean_error_y,
    }
    map_x_distribution = {
        **_distribution(map_error_x),
        "bias": mean_map_error_x,
    }
    map_y_distribution = {
        **_distribution(map_error_y),
        "bias": mean_map_error_y,
    }
    base_directed_yaw_distribution = _distribution(
        directed_signed_yaw_deg
    )
    map_directed_yaw_distribution = _distribution(
        map_directed_signed_yaw_deg
    )
    id10_excluded_proxy = {
        "semantic_false_positive_ground_truth": False,
        "name": "id10_excluded_candidate_proxy",
        "definition": (
            "detections outside the frozen id=10 target-family gate on "
            "reference-resolved scans; this is not exhaustive semantic FP"
        ),
        "normalization": "S_all",
        "acceptance_gated": False,
        "detections": unmatched_detections,
        "detections_per_all_scan": unmatched_per_all_scan,
        # Legacy key retained; the canonical normalization is S_all above.
        "detections_per_eligible_scan": unmatched_per_scan,
        "scans_with_any": scans_with_unmatched,
        "scan_rate": scans_unmatched_rate,
        "scan_rate_wilson_95": unmatched_interval_json,
    }
    return {
        "schema_version": 2,
        "verdict": "PASS" if not failures else "FAIL",
        "accepted": not failures,
        "independent_ground_truth": False,
        "temporal_contract": {
            "name": contract,
            "frame_header_reference": (
                "scan_end"
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else "legacy_header"
            ),
            "stage_b_truth_time": (
                "header_plus_per_detection_offset"
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else "frame_header"
            ),
            "stage_b_base_frame_ego_time": "frame_header",
            "stage_c_truth_time": (
                "frame_header_scan_end"
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else "frame_header"
            ),
            "maximum_past_offset_s": (
                SCAN_END_MAXIMUM_PAST_OFFSET_S
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else 0.0
            ),
            "future_tolerance_s": (
                SCAN_END_FUTURE_TOLERANCE_S
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else 0.0
            ),
            "target_header_max_side_gap_s": (
                thresholds.target_max_side_gap_s
            ),
            "measurement_target_max_side_gap_s": (
                thresholds.measurement_target_max_side_gap_s
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else None
            ),
            "measurement_target_interpolation": {
                "samples": len(measurement_target_before_gaps_s),
                "maximum_before_gap_s": (
                    max(measurement_target_before_gaps_s)
                    if measurement_target_before_gaps_s
                    else None
                ),
                "maximum_after_gap_s": (
                    max(measurement_target_after_gaps_s)
                    if measurement_target_after_gaps_s
                    else None
                ),
                "maximum_observed_side_gap_s": (
                    max(
                        measurement_target_before_gaps_s
                        + measurement_target_after_gaps_s
                    )
                    if measurement_target_before_gaps_s
                    else None
                ),
                "extended_gate_usage_count": (
                    measurement_target_extended_gate_uses
                ),
                "extended_gate_definition": (
                    "resolved measurement-time interpolation whose before "
                    "or after side gap exceeds target_header_max_side_gap_s"
                ),
            },
        },
        "reference": {
            "description": (
                "transponder-derived id=10 target-CG pose proxy; not "
                "exhaustive semantic labels"
            ),
            "target_topic": TARGET_TOPIC,
            "ego_topic": EGO_ODOM_TOPIC,
            "planar_only": True,
            "detection_anchor": "fixed-rectangle geometrical center",
            "reference_anchor": "target CG",
            "anchor_mismatch_is_not_fitted_away": True,
            "map_coordinate_contract": (
                "direct comparison in the fixed master map frame; no fitted "
                "or dataset-external re-anchor is applied"
            ),
        },
        "scan_sets": {
            "S_all": {
                "definition": (
                    "every Stage-B output frame, including zero-detection "
                    "frames"
                ),
                "scans": all_scan_count,
            },
            "S_ref": {
                "definition": (
                    "S_all with valid target id=10 and ego frame-header "
                    "interpolation; no FOV, return, or detection-result gate"
                ),
                "scans": reference_count,
                "coverage_of_all": (
                    reference_count / all_scan_count
                    if all_scan_count
                    else None
                ),
            },
            "S_geom": {
                "definition": (
                    "S_ref whose fixed target rectangle intersects the "
                    "three-LiDAR horizontal geometric frustum; not an "
                    "occlusion, visibility, or return guarantee"
                ),
                "scans": geometric_count,
                "coverage_of_reference": (
                    geometric_count / reference_count
                    if reference_count
                    else None
                ),
            },
            "S_pose": {
                "definition": (
                    "S_ref with at least one target-family hypothesis; the "
                    "nearest family member is used for pose"
                ),
                "scans": associated_count,
                "coverage_of_reference": recall,
                "coverage_of_all": (
                    associated_count / all_scan_count
                    if all_scan_count
                    else None
                ),
            },
        },
        "eligibility": {
            "definition": (
                "compatibility view: eligible means S_ref; geometric "
                "eligibility is reported separately as S_geom"
            ),
            "total_detection_frames": all_scan_count,
            "eligible_scans": reference_count,
            "reference_resolved_scans": reference_count,
            "geometric_eligible_scans": geometric_count,
            "rejection_counts": dict(sorted(rejection_counts.items())),
        },
        "association": {
            "gate_m": thresholds.association_gate_m,
            "denominator": "S_ref",
            "matched": associated_count,
            "recall": recall,
            "wilson_95": recall_interval_json,
            "sensitivity": sensitivity,
        },
        "geometric_fov_association": {
            "denominator": "S_geom",
            "eligible": geometric_count,
            "matched": geometric_associated,
            "recall": geometric_recall,
            "wilson_95": geometric_interval_json,
        },
        "near_abs_x_le_40_m": {
            "denominator": "S_ref with abs(target_x)<=40m",
            "eligible": len(near),
            "matched": near_associated,
            "recall": near_recall,
            "wilson_95": near_interval_json,
        },
        "signed_x_bins_m": bins,
        "target_family": {
            "gate_m": thresholds.association_gate_m,
            "matched_scans": associated_count,
            "hypotheses": family_hypotheses,
            "fragmentation_proxy_count": fragment_hypotheses,
            "fragmentation_proxy_per_all_scan": (
                fragment_hypotheses / all_scan_count
                if all_scan_count
                else None
            ),
            "fragmentation_proxy_per_matched_scan": (
                fragment_hypotheses / associated_count
                if associated_count
                else None
            ),
            "scans_with_multiple_hypotheses": scans_with_fragments,
            "multiple_hypothesis_rate_of_matched": (
                scans_with_fragments / associated_count
                if associated_count
                else None
            ),
            "multiplicity_histogram": {
                str(key): value
                for key, value in sorted(
                    {
                        **dict(family_multiplicity),
                        0: reference_count - associated_count,
                    }.items()
                )
            },
            "distinct_cluster_label_histogram": {
                str(key): value
                for key, value in sorted(
                    family_label_multiplicity.items()
                )
            },
        },
        "id10_excluded_candidate_proxy": id10_excluded_proxy,
        # Retain the legacy name while changing its numerator to exclude every
        # member of the id=10 target family, not merely the primary match.
        "unmatched_detection_proxy": {
            **id10_excluded_proxy,
            "deprecated_legacy_name": True,
        },
        "unresolved_candidates": {
            "definition": (
                "detections on S_all-S_ref; target membership cannot be "
                "resolved and they are not included in the id10-excluded proxy"
            ),
            "frames": all_scan_count - reference_count,
            "detections": unresolved_detections,
            "detections_per_all_scan": (
                unresolved_detections / all_scan_count
                if all_scan_count
                else None
            ),
            "scans_with_any": unresolved_scans_with_detections,
            "scan_rate": unresolved_scan_rate,
            "scan_rate_wilson_95": unresolved_interval_json,
        },
        "pose": {
            "position_error_m": _distribution(position_errors),
            "signed_x_error_m": base_x_distribution,
            "signed_y_error_m": base_y_distribution,
            "directed_signed_yaw_error_deg": (
                base_directed_yaw_distribution
            ),
            "directed_absolute_yaw_error_deg": _distribution(
                directed_yaw_deg
            ),
            "axial_yaw_error_deg": _distribution(axial_yaw_deg),
            "directed_yaw_flip_count": directed_flips,
            "directed_yaw_flip_rate": directed_flip_rate,
            "heading_source_counts": dict(sorted(heading_sources.items())),
        },
        "pose_map_frame": {
            "position_error_m": _distribution(map_position_errors),
            "signed_x_error_m": map_x_distribution,
            "signed_y_error_m": map_y_distribution,
            "directed_signed_yaw_error_deg": (
                map_directed_yaw_distribution
            ),
            "directed_absolute_yaw_error_deg": _distribution(
                map_directed_yaw_deg
            ),
            "axial_yaw_error_deg": _distribution(map_axial_yaw_deg),
        },
        "figure_12": {
            "selection": (
                "nearest member of the id=10 target family on S_pose; "
                "Cartesian association is ground-truth-assisted"
            ),
            "matched_scans": associated_count,
            "coverage_of_reference": recall,
            "violin_crop_definition": (
                "central 95 percent [q2.5,q97.5]; q25, q75, and mean are "
                "reported explicitly"
            ),
            "base_link": {
                "x_rel_error_m": base_x_distribution,
                "y_rel_error_m": base_y_distribution,
                "directed_signed_psi_error_deg": (
                    base_directed_yaw_distribution
                ),
            },
            "map": {
                "x_map_error_m": map_x_distribution,
                "y_map_error_m": map_y_distribution,
                "directed_signed_psi_error_deg": (
                    map_directed_yaw_distribution
                ),
            },
            "axial_yaw_is_advisory_only": True,
            "velocity_error_mps": {
                "available": False,
                "stage": "Stage C target tracking",
            },
        },
        "latency_ms": {
            "samples": len(latencies_ms),
            **latency,
        },
        "total_latency_ms": {
            "samples": len(total_latencies_ms),
            **total_latency,
        },
        "diagnostics": {
            "samples": len(diagnostics),
            "final": final_diagnostic,
            "segmentation_samples": len(segmentation_diagnostics),
            "segmentation_final": final_segmentation_diagnostic,
            "runtime_audit": runtime_audit,
        },
        "thresholds": thresholds.__dict__,
        "acceptance": {
            "checks": checks,
            "failures": failures,
            "advisory_only": {
                "id10_excluded_candidate_proxy": {
                    "acceptance_gated": False,
                    "reason": (
                        "single id=10 transponder is not exhaustive semantic "
                        "false-positive ground truth"
                    ),
                },
                "axial_yaw_error_deg": {
                    "acceptance_gated": False,
                    "median": median_axial,
                    "p95": p95_axial,
                    "map_median": map_median_axial,
                    "map_p95": map_p95_axial,
                    "reason": (
                        "axial error can hide a near-180-degree heading flip"
                    ),
                },
            },
        },
        "frames": frame_reports,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detection_bag", type=Path)
    parser.add_argument("reference_bag", type=Path)
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="accepted canonical manifest for detection_bag",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--association-gate-m", type=float, default=5.0)
    parser.add_argument(
        "--target-max-side-gap-s", type=float, default=0.25
    )
    parser.add_argument(
        "--measurement-target-max-side-gap-s",
        type=float,
        default=0.40,
        help=(
            "independent per-detection id=10 interpolation side-gap gate "
            "for scan-end-offset-v1; never falls back to header-time truth"
        ),
    )
    parser.add_argument("--ego-max-side-gap-s", type=float, default=0.020)
    parser.add_argument("--ego-rear-to-cg-x-m", type=float, default=1.248)
    parser.add_argument("--vehicle-length-m", type=float, default=4.8666334)
    parser.add_argument("--vehicle-width-m", type=float, default=2.0241857)
    parser.add_argument(
        "--temporal-contract",
        choices=TEMPORAL_CONTRACTS,
        default=LEGACY_TEMPORAL_CONTRACT,
        help=(
            "legacy 80-byte header-time detections or strict 84-byte "
            "scan-end detections with per-object measurement offsets"
        ),
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        (
            frames,
            latencies,
            total_latencies,
            diagnostics,
            segmentation_diagnostics,
        ) = read_detection_bag(
            arguments.detection_bag.resolve(),
            arguments.temporal_contract,
        )
        target_samples, ego_samples = read_truth_samples(
            arguments.reference_bag.resolve(),
            frames[0].stamp_ns,
            frames[-1].stamp_ns,
            target_id=10,
        )
        thresholds = Thresholds(
            association_gate_m=arguments.association_gate_m,
            target_max_side_gap_s=arguments.target_max_side_gap_s,
            measurement_target_max_side_gap_s=(
                arguments.measurement_target_max_side_gap_s
            ),
            ego_max_side_gap_s=arguments.ego_max_side_gap_s,
        )
        report = evaluate(
            frames,
            target_samples,
            ego_samples,
            latencies,
            diagnostics,
            thresholds,
            arguments.ego_rear_to_cg_x_m,
            arguments.vehicle_length_m,
            arguments.vehicle_width_m,
            segmentation_diagnostics,
            total_latencies,
            arguments.temporal_contract,
        )
        report["result_binding"] = load_canonical_result_binding(
            arguments.result_manifest,
            result_bag=arguments.detection_bag,
            semantic_stamps=[
                int(frame["stamp_ns"]) for frame in report["frames"]
            ],
        )
    except Exception as error:
        print(f"Stage B evaluation failed: {error}", file=sys.stderr)
        return 1

    encoded = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
