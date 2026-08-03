#!/usr/bin/env python3
"""Capture full-run online A/B/C evidence without recording a result bag.

This process is deliberately a subscriber-only observer.  It never publishes
ground truth, detections, or tracks and it never creates a rosbag.  The JSON
artifact preserves exact topic/stamp accounting plus compact Stage-B,
Stage-C, and transponder-reference sequences so the continuous run can be
evaluated after the ROS processes have stopped.

The PointCloud2 contracts below mirror the production publishers and the
formal Stage-B/Stage-C evaluators.  Any wire-contract violation fails closed:
the monitor atomically writes a failed artifact and exits non-zero.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = 3
ARTIFACT_KIND = "lidar_detection_full_live_online_evidence"
GT_TOPIC = "/perception/tracked_objects"

# The 13 synchronous/core outputs requested for the terminal-only full run.
# Headerless latency topics are ordinally synchronous but cannot participate
# in the semantic-stamp equality comparison.
CORE_TOPIC_KINDS: dict[str, str] = {
    "/lidar_detection/segmentation_diagnostics": "diagnostic",
    "/lidar_detection/segmentation_latency_ms": "latency",
    "/lidar_detection/vehicle_detections": "stage_b_cloud",
    "/lidar_detection/ego_vehicle_markers": "marker_array",
    "/lidar_detection/vehicle_detection_map_poses": "pose_array",
    "/lidar_detection/vehicle_detection_diagnostics": "diagnostic",
    "/lidar_detection/vehicle_detection_latency_ms": "latency",
    "/lidar_detection/vehicle_detection_total_latency_ms": "latency",
    "/lidar_detection/tracked_vehicles": "stage_c_confirmed_cloud",
    "/lidar_detection/tracked_vehicles_all": "stage_c_all_cloud",
    "/lidar_detection/tracked_vehicle_poses": "pose_array",
    "/lidar_detection/target_tracking_diagnostics": "diagnostic",
    "/lidar_detection/target_tracking_latency_ms": "latency",
}
CORE_TOPICS = tuple(CORE_TOPIC_KINDS)
DIAGNOSTIC_TOPICS = tuple(
    topic for topic, kind in CORE_TOPIC_KINDS.items() if kind == "diagnostic"
)
LATENCY_TOPICS = tuple(
    topic for topic, kind in CORE_TOPIC_KINDS.items() if kind == "latency"
)
STAMPED_CORE_TOPICS = tuple(
    topic for topic, kind in CORE_TOPIC_KINDS.items() if kind != "latency"
)
POINTCLOUD_TOPICS = (
    "/lidar_detection/vehicle_detections",
    "/lidar_detection/tracked_vehicles",
    "/lidar_detection/tracked_vehicles_all",
)
STAMP_REFERENCE_TOPIC = "/lidar_detection/vehicle_detections"

# A source-limited frame can legitimately delay downstream publication while
# Stage A/B wait for a bounded odometry bracket.  The Jul26 run_2 raw-MCAP
# hole produces the largest observed legitimate excess: about 186.11 ms over
# the same-ordinal semantic gap.  Keep a small, explicit margin above that
# measured case, but never allow an arbitrarily large publisher/RMW stall just
# because it happens to share an attributed semantic/timeout ordinal.
ATTRIBUTED_TRANSPORT_GAP_SLACK_MS = 250.0

SCAN_END_MAXIMUM_PAST_OFFSET_S = 0.12
SCAN_END_FUTURE_TOLERANCE_S = 1.0e-9
STAGE_B_POINT_STEP = 84
STAGE_B_FIELDS = (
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
    ("measurement_time_offset_s", 80, 7, 1),
)

STAGE_C_POINT_STEP = 176
STAGE_C_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("track_epoch", 12, 6, 1),
    ("track_id", 16, 6, 1),
    ("speed_mps", 20, 7, 1),
    ("course_rad", 24, 7, 1),
    ("yaw_rate_radps", 28, 7, 1),
    ("lifecycle", 32, 6, 1),
    ("age_iterations", 36, 6, 1),
    ("total_hits", 40, 6, 1),
    ("hits_in_window", 44, 6, 1),
    ("history_size", 48, 6, 1),
    ("consecutive_misses", 52, 6, 1),
    ("associated", 56, 6, 1),
    ("kinematics_initialized", 60, 6, 1),
    ("source_index", 64, 5, 1),
    ("innovation_squared", 68, 7, 1),
    ("covariance", 72, 7, 25),
    ("position_covariance_trace", 172, 7, 1),
)

STAGE_B_SEQUENCE_FIELDS = (
    "measurement_stamp_ns",
    "map_x_m",
    "map_y_m",
    "map_yaw_rad",
    "base_x_m",
    "base_y_m",
    "base_yaw_rad",
    "measurement_time_offset_s",
    "cluster_label",
    "point_count",
)
STAGE_C_SEQUENCE_FIELDS = (
    "track_epoch",
    "track_id",
    "map_x_m",
    "map_y_m",
    "speed_mps",
    "course_rad",
    "yaw_rate_radps",
    "lifecycle_code",
    "associated",
    "kinematics_initialized",
    "source_index",
    "consecutive_misses",
    "age_iterations",
    "total_hits",
)
GT_SEQUENCE_FIELDS = (
    "stamp_ns",
    "map_x_m",
    "map_y_m",
    "map_yaw_rad",
    "body_speed_mps",
)

DIAGNOSTIC_FULL_EVENT_HEAD_CAPACITY = 64
DIAGNOSTIC_FULL_EVENT_TAIL_CAPACITY = 64
DIAGNOSTIC_RUN_HEAD_CAPACITY = 256
DIAGNOSTIC_RUN_TAIL_CAPACITY = 256
TRANSPORT_TIMING_EVENT_HEAD_CAPACITY = 64
TRANSPORT_TIMING_EVENT_TAIL_CAPACITY = 64
TRANSPORT_TIMING_METRICS = (
    "source_timestamp_gap_ms",
    "received_timestamp_gap_ms",
    "callback_entry_gap_ms",
    "source_to_received_ms",
    "received_to_callback_entry_ms",
    "callback_work_ms",
)
HOST_SUSPEND_THRESHOLD_NS = 50_000_000
STAGE_A_DIAGNOSTIC_TOPIC = "/lidar_detection/segmentation_diagnostics"
STAGE_B_DIAGNOSTIC_TOPIC = "/lidar_detection/vehicle_detection_diagnostics"
STAGE_C_DIAGNOSTIC_TOPIC = "/lidar_detection/target_tracking_diagnostics"
STAGE_A_DIAGNOSTIC_NAME = "lidar_detection/point_cloud_segmentation"
STAGE_B_DIAGNOSTIC_NAME = "lidar_detection/vehicle_detection"
STAGE_C_DIAGNOSTIC_NAME = "lidar_detection/target_tracking"
_CRITICAL_COUNTER_TOKENS = frozenset(
    {
        "error",
        "errors",
        "drop",
        "drops",
        "dropped",
        "failure",
        "failures",
        "mismatch",
        "mismatches",
        "overflow",
        "overflows",
        "reset",
        "resets",
        "timeout",
        "timeouts",
    }
)


class ContractError(RuntimeError):
    """Raised when live evidence differs from a required wire contract."""


def sample_host_suspend_clock_offset() -> dict[str, int]:
    """Sample BOOTTIME-MONOTONIC with a bounded midpoint uncertainty."""

    monotonic_before_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    boottime_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    monotonic_after_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    monotonic_midpoint_ns = (monotonic_before_ns + monotonic_after_ns) // 2
    return {
        "monotonic_midpoint_ns": monotonic_midpoint_ns,
        "boottime_ns": boottime_ns,
        "boottime_minus_monotonic_ns": boottime_ns - monotonic_midpoint_ns,
        "sampling_uncertainty_ns": monotonic_after_ns - monotonic_before_ns,
    }


def host_suspend_report(
    start: Mapping[str, int], end: Mapping[str, int]
) -> dict[str, Any]:
    offset_change_ns = int(end["boottime_minus_monotonic_ns"]) - int(
        start["boottime_minus_monotonic_ns"]
    )
    suspend_duration_ns = max(0, offset_change_ns)
    return {
        "clock_contract": "CLOCK_BOOTTIME_MINUS_CLOCK_MONOTONIC",
        "threshold_ns": HOST_SUSPEND_THRESHOLD_NS,
        "threshold_ms": HOST_SUSPEND_THRESHOLD_NS / 1.0e6,
        "start": dict(start),
        "end": dict(end),
        "offset_change_ns": offset_change_ns,
        "suspend_duration_ns": suspend_duration_ns,
        "suspend_duration_ms": suspend_duration_ns / 1.0e6,
        "within_threshold": suspend_duration_ns <= HOST_SUSPEND_THRESHOLD_NS,
        "host_suspend_detected": suspend_duration_ns > HOST_SUSPEND_THRESHOLD_NS,
    }


def ros_uint8(value: Any) -> int:
    """Normalize Jazzy uint8 values represented as int or one-byte bytes."""

    if isinstance(value, (bytes, bytearray)):
        if len(value) != 1:
            raise ContractError(f"ROS uint8 byte width is {len(value)}, not 1")
        return value[0]
    return int(value)


def stamp_ns(stamp: Any) -> int:
    try:
        seconds = int(stamp.sec)
        nanoseconds = int(stamp.nanosec)
    except AttributeError as error:
        raise ContractError("message stamp lacks sec/nanosec") from error
    if nanoseconds < 0 or nanoseconds >= 1_000_000_000:
        raise ContractError(f"invalid stamp nanosec value {nanoseconds}")
    return seconds * 1_000_000_000 + nanoseconds


def _finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def numeric_stats(values: Sequence[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0}
    return {
        "count": len(finite),
        "minimum": min(finite),
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "p95": percentile(finite, 0.95),
        "maximum": max(finite),
    }


def timing_metric_report(
    values: Sequence[float], *, threshold_ms: float
) -> dict[str, Any]:
    """Summarize one signed timing domain without hiding clock reversals."""

    finite = [float(value) for value in values if math.isfinite(float(value))]
    return {
        **numeric_stats(finite),
        "over_threshold_count": sum(value > threshold_ms for value in finite),
        "negative_value_count": sum(value < 0.0 for value in finite),
    }


def _optional_message_info_integer(value: Any) -> int | None:
    """Return an RMW metadata integer, treating absent/non-integral values as unknown."""

    if value is None or isinstance(value, bool):
        return None
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return converted


def normalize_message_info(message_info: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize Jazzy's callback metadata dict without requiring RMW support.

    Jazzy delivers the second subscription callback argument as a dict.  RMW
    implementations are allowed to report timestamp zero or omit optional
    sequence metadata; those cases are evidence of unavailability, not a wire
    contract failure.
    """

    supplied = isinstance(message_info, Mapping)
    values: Mapping[str, Any] = message_info if supplied else {}
    source = _optional_message_info_integer(values.get("source_timestamp"))
    received = _optional_message_info_integer(values.get("received_timestamp"))
    return {
        "message_info_supplied": supplied,
        "source_timestamp_ns": source if source is not None and source > 0 else None,
        "received_timestamp_ns": (
            received if received is not None and received > 0 else None
        ),
        "publication_sequence_number": _optional_message_info_integer(
            values.get("publication_sequence_number")
        ),
        "reception_sequence_number": _optional_message_info_integer(
            values.get("reception_sequence_number")
        ),
    }


def semantic_stamp_sha256(stamps: Sequence[int]) -> str:
    payload = "".join(f"{int(value)}\n" for value in stamps).encode()
    return hashlib.sha256(payload).hexdigest()


def analyze_stamp_sequence(
    stamps: Sequence[int],
    *,
    observed_message_count: int,
    semantic_gap_threshold_ms: float,
) -> dict[str, Any]:
    values = [int(value) for value in stamps]
    differences_ms = [
        (right - left) / 1.0e6
        for left, right in zip(values, values[1:], strict=False)
    ]
    reversed_indices = [
        index
        for index, (left, right) in enumerate(
            zip(values, values[1:], strict=False), start=1
        )
        if right < left
    ]
    return {
        "message_count": int(observed_message_count),
        "stamp_count": len(values),
        "messages_without_stamp": int(observed_message_count) - len(values),
        "first_stamp_ns": values[0] if values else None,
        "last_stamp_ns": values[-1] if values else None,
        "unique_stamp_count": len(set(values)),
        "duplicate_stamp_count": len(values) - len(set(values)),
        "reversed_transition_count": len(reversed_indices),
        "first_reversed_transition_ordinal": (
            reversed_indices[0] if reversed_indices else None
        ),
        "semantic_stamp_sha256": semantic_stamp_sha256(values),
        "semantic_gap_ms": numeric_stats(differences_ms),
        "semantic_gaps_over_threshold": sum(
            value > semantic_gap_threshold_ms for value in differences_ms
        ),
        "semantic_gap_threshold_ms": semantic_gap_threshold_ms,
    }


def compare_stamp_sequences(
    sequences: Mapping[str, Sequence[int]], reference_topic: str
) -> dict[str, Any]:
    if reference_topic not in sequences:
        raise ValueError(f"stamp reference topic is absent: {reference_topic}")
    reference = [int(value) for value in sequences[reference_topic]]
    comparisons: dict[str, Any] = {}
    for topic in sorted(sequences):
        observed = [int(value) for value in sequences[topic]]
        mismatch = None
        for index, (expected, actual) in enumerate(
            zip(reference, observed, strict=False)
        ):
            if actual != expected:
                mismatch = {
                    "ordinal": index,
                    "reference_stamp_ns": expected,
                    "observed_stamp_ns": actual,
                }
                break
        if mismatch is None and len(observed) != len(reference):
            index = min(len(observed), len(reference))
            mismatch = {
                "ordinal": index,
                "reference_stamp_ns": (
                    reference[index] if index < len(reference) else None
                ),
                "observed_stamp_ns": (
                    observed[index] if index < len(observed) else None
                ),
            }
        comparisons[topic] = {
            "exactly_equal": observed == reference,
            "stamp_count": len(observed),
            "first_mismatch": mismatch,
        }
    return {
        "reference_topic": reference_topic,
        "compared_topics": sorted(sequences),
        "all_sequences_exactly_equal": all(
            value["exactly_equal"] for value in comparisons.values()
        ),
        "comparisons": comparisons,
    }


def _observed_fields(message: Any) -> tuple[tuple[str, int, int, int], ...]:
    try:
        return tuple(
            (
                str(field.name),
                int(field.offset),
                int(field.datatype),
                int(field.count),
            )
            for field in message.fields
        )
    except AttributeError as error:
        raise ContractError("PointCloud2 lacks a valid fields array") from error


def _validate_pointcloud_storage(
    message: Any,
    *,
    topic: str,
    expected_fields: tuple[tuple[str, int, int, int], ...],
    expected_point_step: int,
    expected_frame: str,
) -> bytes:
    if _observed_fields(message) != expected_fields:
        raise ContractError(f"{topic} PointCloud2 fields differ")
    try:
        frame_id = str(message.header.frame_id)
        bigendian = bool(message.is_bigendian)
        height = int(message.height)
        width = int(message.width)
        point_step = int(message.point_step)
        row_step = int(message.row_step)
        dense = bool(message.is_dense)
        raw = bytes(message.data)
    except AttributeError as error:
        raise ContractError(f"{topic} is not a complete PointCloud2") from error
    if frame_id != expected_frame:
        raise ContractError(
            f"{topic} frame must be {expected_frame}, got {frame_id!r}"
        )
    if bigendian:
        raise ContractError(f"{topic} must be little-endian")
    if height != 1:
        raise ContractError(f"{topic} height must be one")
    if width < 0:
        raise ContractError(f"{topic} width is negative")
    if point_step != expected_point_step:
        raise ContractError(
            f"{topic} point_step must be {expected_point_step}"
        )
    if row_step != width * expected_point_step:
        raise ContractError(f"{topic} row_step is not tightly packed")
    if len(raw) != row_step:
        raise ContractError(f"{topic} payload byte count differs")
    if not dense:
        raise ContractError(f"{topic} must retain is_dense=true")
    return raw


def decode_stage_b_cloud(message: Any) -> tuple[int, list[list[Any]]]:
    """Validate/decode the scan-end Stage-B schema and apply each offset."""

    topic = "/lidar_detection/vehicle_detections"
    raw = _validate_pointcloud_storage(
        message,
        topic=topic,
        expected_fields=STAGE_B_FIELDS,
        expected_point_step=STAGE_B_POINT_STEP,
        expected_frame="base_link",
    )
    header_ns = stamp_ns(message.header.stamp)
    detections: list[list[Any]] = []
    for index in range(int(message.width)):
        offset = index * STAGE_B_POINT_STEP
        values = struct.unpack_from("<9f", raw, offset)
        x, y, z, yaw, _length, _width, map_x, map_y, map_yaw = values
        cluster_label = struct.unpack_from("<i", raw, offset + 40)[0]
        point_count = struct.unpack_from("<I", raw, offset + 44)[0]
        diagnostic_floats = struct.unpack_from("<6f", raw, offset + 56)
        measurement_offset_s = struct.unpack_from("<f", raw, offset + 80)[0]
        finite_values = [*values, *diagnostic_floats, measurement_offset_s]
        if not all(math.isfinite(value) for value in finite_values):
            raise ContractError(f"Stage-B point {index} contains non-finite data")
        if abs(z) > 1.0e-6:
            raise ContractError("Stage-B output must be planar (z=0)")
        if measurement_offset_s > SCAN_END_FUTURE_TOLERANCE_S:
            raise ContractError("measurement_time_offset_s is in the future")
        if (
            measurement_offset_s
            < -SCAN_END_MAXIMUM_PAST_OFFSET_S
            - SCAN_END_FUTURE_TOLERANCE_S
        ):
            raise ContractError(
                "measurement_time_offset_s exceeds maximum capture span"
            )
        applied_offset_s = min(0.0, float(measurement_offset_s))
        measurement_ns = header_ns + int(round(applied_offset_s * 1.0e9))
        detections.append(
            [
                measurement_ns,
                float(map_x),
                float(map_y),
                float(map_yaw),
                float(x),
                float(y),
                float(yaw),
                applied_offset_s,
                int(cluster_label),
                int(point_count),
            ]
        )
    return header_ns, detections


def decode_stage_c_cloud(
    message: Any,
    *,
    topic: str,
    confirmed_only: bool,
) -> tuple[int, list[list[Any]]]:
    """Validate/decode the exact 176-byte production Stage-C schema."""

    raw = _validate_pointcloud_storage(
        message,
        topic=topic,
        expected_fields=STAGE_C_FIELDS,
        expected_point_step=STAGE_C_POINT_STEP,
        expected_frame="map",
    )
    header_ns = stamp_ns(message.header.stamp)
    tracks: list[list[Any]] = []
    identities: set[tuple[int, int]] = set()
    for index in range(int(message.width)):
        offset = index * STAGE_C_POINT_STEP
        x, y, z = struct.unpack_from("<fff", raw, offset)
        track_epoch, track_id = struct.unpack_from("<II", raw, offset + 12)
        speed, course, yaw_rate = struct.unpack_from("<fff", raw, offset + 20)
        (
            lifecycle,
            age_iterations,
            total_hits,
            _hits_in_window,
            _history_size,
            consecutive_misses,
            associated,
            kinematics_initialized,
        ) = struct.unpack_from("<IIIIIIII", raw, offset + 32)
        source_index = struct.unpack_from("<i", raw, offset + 64)[0]
        innovation_squared = struct.unpack_from("<f", raw, offset + 68)[0]
        covariance = struct.unpack_from("<25f", raw, offset + 72)
        position_covariance_trace = struct.unpack_from(
            "<f", raw, offset + 172
        )[0]
        finite_values = (
            x,
            y,
            z,
            speed,
            course,
            yaw_rate,
            innovation_squared,
            *covariance,
            position_covariance_trace,
        )
        if not all(math.isfinite(value) for value in finite_values):
            raise ContractError(f"Stage-C point {index} contains non-finite data")
        if abs(z) > 1.0e-6:
            raise ContractError("Stage-C output must be planar (z=0)")
        if lifecycle not in (0, 1):
            raise ContractError(f"invalid Stage-C lifecycle {lifecycle}")
        if confirmed_only and lifecycle != 1:
            raise ContractError("canonical Stage-C cloud contains tentative track")
        if associated not in (0, 1) or kinematics_initialized not in (0, 1):
            raise ContractError("Stage-C boolean fields must be 0 or 1")
        if lifecycle == 1 and kinematics_initialized != 1:
            raise ContractError("confirmed Stage-C track lacks kinematics")
        identity = (int(track_epoch), int(track_id))
        if track_id == 0 or identity in identities:
            raise ContractError(f"invalid/duplicate Stage-C identity {identity}")
        identities.add(identity)
        expected_trace = covariance[0] + covariance[6]
        if not math.isclose(
            position_covariance_trace,
            expected_trace,
            rel_tol=1.0e-5,
            abs_tol=1.0e-4,
        ):
            raise ContractError("Stage-C position covariance trace differs")
        tracks.append(
            [
                int(track_epoch),
                int(track_id),
                float(x),
                float(y),
                float(speed),
                float(course),
                float(yaw_rate),
                int(lifecycle),
                int(associated),
                int(kinematics_initialized),
                int(source_index),
                int(consecutive_misses),
                int(age_iterations),
                int(total_hits),
            ]
        )
    return header_ns, tracks


def quaternion_yaw(orientation: Any) -> float:
    x = _finite(orientation.x, "orientation.x")
    y = _finite(orientation.y, "orientation.y")
    z = _finite(orientation.z, "orientation.z")
    w = _finite(orientation.w, "orientation.w")
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1.0e-12:
        raise ContractError("reference quaternion norm is zero")
    x, y, z, w = (value / norm for value in (x, y, z, w))
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def decode_gt_message(
    message: Any,
    *,
    target_id: int,
    expected_source: int,
) -> tuple[int, list[list[Any]]]:
    """Decode read-only transponder GT; the caller never republishes it."""

    try:
        array_ns = stamp_ns(message.stamp)
        objects = message.objects
    except AttributeError as error:
        raise ContractError("review GT is not a TrackedObjectArray") from error
    samples: list[list[Any]] = []
    for tracked in objects:
        try:
            object_id = int(tracked.header.id)
            source = ros_uint8(tracked.header.source)
        except AttributeError as error:
            raise ContractError("review GT object lacks race header") from error
        if object_id != target_id or source != expected_source:
            continue
        object_ns = stamp_ns(tracked.header.stamp)
        if object_ns != array_ns:
            raise ContractError("GT target stamp differs from array stamp")
        if str(tracked.header.frame_id) != "map":
            raise ContractError("GT target frame must be map")
        x = _finite(tracked.pose.position.x, "GT map_x")
        y = _finite(tracked.pose.position.y, "GT map_y")
        yaw = quaternion_yaw(tracked.pose.orientation)
        speed = _finite(tracked.velocity.linear.x, "GT body speed")
        samples.append([array_ns, x, y, yaw, speed])
    if len(samples) > 1:
        raise ContractError("GT array contains duplicate target objects")
    return array_ns, samples


def message_semantic_stamp_ns(topic: str, kind: str, message: Any) -> int | None:
    if kind == "latency":
        return None
    if kind == "marker_array":
        try:
            markers = list(message.markers)
        except AttributeError as error:
            raise ContractError(f"{topic} is not a MarkerArray") from error
        if not markers:
            raise ContractError(f"{topic} MarkerArray is empty")
        stamps = [stamp_ns(marker.header.stamp) for marker in markers]
        if any(value != stamps[0] for value in stamps[1:]):
            raise ContractError(f"{topic} marker stamps differ within array")
        return stamps[0]
    try:
        return stamp_ns(message.header.stamp)
    except AttributeError as error:
        raise ContractError(f"{topic} lacks a header stamp") from error


def _interpolate_gt(
    samples: Sequence[Sequence[Any]],
    requested_stamp_ns: int,
    maximum_side_gap_s: float,
) -> tuple[float, float, float, float] | None:
    if not samples:
        return None
    stamps = [int(sample[0]) for sample in samples]
    index = bisect_left(stamps, int(requested_stamp_ns))
    if index < len(samples) and stamps[index] == requested_stamp_ns:
        sample = samples[index]
        return tuple(float(sample[position]) for position in (1, 2, 3, 4))
    if len(samples) < 2:
        return None
    if index == 0 or index == len(samples):
        return None
    before = samples[index - 1]
    after = samples[index]
    before_gap_s = (requested_stamp_ns - int(before[0])) / 1.0e9
    after_gap_s = (int(after[0]) - requested_stamp_ns) / 1.0e9
    if before_gap_s > maximum_side_gap_s or after_gap_s > maximum_side_gap_s:
        return None
    span = int(after[0]) - int(before[0])
    if span <= 0:
        return None
    alpha = (requested_stamp_ns - int(before[0])) / span
    # Position, yaw, and speed interpolation is sufficient for this compact
    # online audit.  Position/speed drive the reported accuracy metrics.
    return tuple(
        float(before[position])
        + alpha * (float(after[position]) - float(before[position]))
        for position in (1, 2, 3, 4)
    )


def normalize_gt_samples(samples: Sequence[Sequence[Any]]) -> list[list[Any]]:
    by_stamp: dict[int, list[Any]] = {}
    for sample in samples:
        normalized = [int(sample[0]), *(float(value) for value in sample[1:])]
        previous = by_stamp.get(normalized[0])
        if previous is not None and previous != normalized:
            raise ContractError(
                f"conflicting GT samples share stamp {normalized[0]}"
            )
        by_stamp[normalized[0]] = normalized
    return [by_stamp[value] for value in sorted(by_stamp)]


def evaluate_compact_sequences(
    stage_b_frames: Sequence[Sequence[Any]],
    stage_c_frames: Sequence[Sequence[Any]],
    gt_samples: Sequence[Sequence[Any]],
    *,
    association_gate_m: float,
    maximum_gt_side_gap_s: float,
    maximum_stage_b_measurement_gt_side_gap_s: float = 0.40,
) -> dict[str, Any]:
    """Compute continuous-run GT association without feeding A/B/C."""

    ordered_gt = normalize_gt_samples(gt_samples)
    detection_reference_frames = 0
    detection_matches = 0
    detection_extra_gate_objects = 0
    detection_errors: list[float] = []
    for frame in stage_b_frames:
        header_ns, detections = frame
        header_target = _interpolate_gt(
            ordered_gt,
            int(header_ns),
            maximum_gt_side_gap_s,
        )
        if header_target is None:
            continue
        detection_reference_frames += 1
        candidates: list[float] = []
        for detection in detections:
            target = _interpolate_gt(
                ordered_gt,
                int(detection[0]),
                maximum_stage_b_measurement_gt_side_gap_s,
            )
            if target is None:
                continue
            distance = math.hypot(
                float(detection[1]) - target[0],
                float(detection[2]) - target[1],
            )
            if distance <= association_gate_m:
                candidates.append(distance)
        if candidates:
            detection_matches += 1
            detection_errors.append(min(candidates))
            detection_extra_gate_objects += max(0, len(candidates) - 1)

    track_reference_frames = 0
    track_matches = 0
    track_errors: list[float] = []
    speed_errors: list[float] = []
    duplicate_target_gate_tracks = 0
    fragmentations = 0
    recovered_same_id_after_gap = 0
    previous_uid: tuple[int, int] | None = None
    had_unmatched_gap = False
    for frame in stage_c_frames:
        header_ns, tracks = frame
        target = _interpolate_gt(
            ordered_gt,
            int(header_ns),
            maximum_gt_side_gap_s,
        )
        if target is None:
            continue
        track_reference_frames += 1
        candidates: list[tuple[float, list[Any]]] = []
        for track in tracks:
            distance = math.hypot(
                float(track[2]) - target[0],
                float(track[3]) - target[1],
            )
            if distance <= association_gate_m:
                candidates.append((distance, list(track)))
        duplicate_target_gate_tracks += max(0, len(candidates) - 1)
        if not candidates:
            if previous_uid is not None:
                had_unmatched_gap = True
            continue
        retained = [
            candidate
            for candidate in candidates
            if (int(candidate[1][0]), int(candidate[1][1])) == previous_uid
        ]
        distance, selected = min(
            retained or candidates,
            key=lambda value: (value[0], int(value[1][0]), int(value[1][1])),
        )
        uid = (int(selected[0]), int(selected[1]))
        if previous_uid is not None and uid != previous_uid:
            fragmentations += 1
        elif previous_uid is not None and had_unmatched_gap:
            recovered_same_id_after_gap += 1
        previous_uid = uid
        had_unmatched_gap = False
        track_matches += 1
        track_errors.append(distance)
        speed_errors.append(abs(float(selected[4]) - target[3]))

    return {
        "scope": "independent read-only subscriber; never an A/B/C input",
        "gt_contract": "SOURCE_TRANSPONDER id=10 map-frame pose/direct body speed",
        "stage_b_time": "header_plus_per_detection_measurement_time_offset_s",
        "stage_c_time": "scan_end_header_stamp",
        "association_gate_m": association_gate_m,
        "maximum_gt_interpolation_side_gap_s": maximum_gt_side_gap_s,
        "maximum_stage_b_measurement_gt_interpolation_side_gap_s": (
            maximum_stage_b_measurement_gt_side_gap_s
        ),
        "gt_samples": len(ordered_gt),
        "stage_b": {
            "reference_frames": detection_reference_frames,
            "matched_frames": detection_matches,
            "detection_probability": (
                detection_matches / detection_reference_frames
                if detection_reference_frames
                else None
            ),
            "position_error_m": numeric_stats(detection_errors),
            "extra_target_gate_detection_proxy": detection_extra_gate_objects,
        },
        "stage_c": {
            "reference_frames": track_reference_frames,
            "matched_frames": track_matches,
            "tracking_probability": (
                track_matches / track_reference_frames
                if track_reference_frames
                else None
            ),
            "position_error_m": numeric_stats(track_errors),
            "absolute_speed_error_mps": numeric_stats(speed_errors),
            "duplicate_target_gate_track_proxy": duplicate_target_gate_tracks,
            "fragmentations": fragmentations,
            "tracking_gaps_recovered_same_id": recovered_same_id_after_gap,
        },
        "open_world_note": (
            "unmatched tracks are unresolved; Cybertruck has no GT and no "
            "semantic false-positive rate is invented"
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    return {
        "supplied_path": str(path.absolute()),
        "resolved_path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(resolved),
    }


def dataset_artifact_identity(path: Path) -> dict[str, Any]:
    """Bind huge bag inputs by resolved path and immutable stat inventory."""

    resolved = path.resolve(strict=True)
    if resolved.is_file():
        files = [resolved]
        root = resolved.parent
    elif resolved.is_dir():
        files = sorted(value for value in resolved.rglob("*") if value.is_file())
        root = resolved
    else:
        raise ContractError(f"bag artifact is not file/directory: {resolved}")
    records = []
    for value in files:
        stat = value.stat()
        records.append(
            {
                "relative_path": (
                    value.name if resolved.is_file() else str(value.relative_to(root))
                ),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    if not records:
        raise ContractError(f"bag artifact contains no files: {resolved}")
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {
        "path": str(resolved),
        "identity_scope": "resolved path plus recursive file size/mtime inventory",
        "file_count": len(records),
        "total_size_bytes": sum(record["size_bytes"] for record in records),
        "inventory_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": records,
    }


def git_snapshot(repository: Path) -> dict[str, Any]:
    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return completed.stdout.rstrip("\n")

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "path": str(repository.resolve()),
        "head": head,
        "worktree_status_porcelain_sha256": hashlib.sha256(
            status.encode()
        ).hexdigest(),
        "worktree_clean": not bool(status),
        "worktree_status_line_count": len(status.splitlines()) if status else 0,
    }


def validate_map_config_binding(stage_b_config: Path, map_path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as error:
        raise ContractError("PyYAML is required to bind Stage-B map config") from error
    try:
        document = yaml.safe_load(stage_b_config.read_text(encoding="utf-8"))
        root = next(iter(document.values()))
        map_config = root["ros__parameters"]["map"]
        declared_path = Path(str(map_config["path"])).resolve(strict=True)
        declared_sha256 = str(map_config["sha256"])
    except (AttributeError, KeyError, OSError, StopIteration, TypeError) as error:
        raise ContractError("Stage-B config lacks map.path/map.sha256") from error
    actual_path = map_path.resolve(strict=True)
    actual_sha256 = sha256_file(actual_path)
    if declared_path != actual_path:
        raise ContractError("explicit map differs from Stage-B config map.path")
    if declared_sha256 != actual_sha256:
        raise ContractError("Stage-B config map.sha256 differs from explicit map")
    return {
        "declared_path": str(declared_path),
        "declared_sha256": declared_sha256,
        "matches_explicit_map": True,
    }


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    )
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def _diagnostic_values(status: Any) -> dict[str, str]:
    values: dict[str, str] = {}
    for pair in status.values:
        key = str(pair.key)
        if key in values:
            raise ContractError(f"duplicate diagnostic key {key!r}")
        values[key] = str(pair.value)
    return values


def is_critical_diagnostic_counter(key: str) -> bool:
    """Select cumulative failure/transport counters, not routine progress."""

    tokens = {token for token in re.split(r"[^a-z0-9]+", key.lower()) if token}
    return bool(tokens & _CRITICAL_COUNTER_TOKENS)


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def diagnostic_state_signature(statuses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the compact state whose changes justify a full snapshot.

    Routine counters such as ``processed_sets`` and live latency values are
    intentionally excluded.  They remain available in the final status and
    the per-frame latency streams, while anomaly counters remain losslessly
    represented in the state signature.
    """

    names = [str(status["name"]) for status in statuses]
    if len(names) != len(set(names)):
        raise ContractError("diagnostic array contains duplicate status names")
    compact = []
    for status in sorted(statuses, key=lambda value: str(value["name"])):
        values = status.get("values", {})
        critical = {
            str(key): str(value)
            for key, value in sorted(values.items())
            if is_critical_diagnostic_counter(str(key))
        }
        compact.append(
            {
                "name": str(status["name"]),
                "level": int(status["level"]),
                "message": str(status["message"]),
                "hardware_id": str(status["hardware_id"]),
                "critical_counters": critical,
            }
        )
    return {"statuses": compact}


def diagnostic_change_reasons(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any],
) -> list[str]:
    if previous is None:
        return ["initial_status"]
    before = {
        str(value["name"]): value for value in previous.get("statuses", [])
    }
    after = {str(value["name"]): value for value in current.get("statuses", [])}
    reasons = []
    if set(before) != set(after):
        reasons.append("status_set_change")
    shared = sorted(set(before) & set(after))
    if any(before[name]["level"] != after[name]["level"] for name in shared):
        reasons.append("level_transition")
    if any(before[name]["message"] != after[name]["message"] for name in shared):
        reasons.append("message_change")
    if any(
        before[name]["hardware_id"] != after[name]["hardware_id"]
        for name in shared
    ):
        reasons.append("hardware_id_change")
    if any(
        before[name]["critical_counters"] != after[name]["critical_counters"]
        for name in shared
    ):
        reasons.append("critical_counter_change")
    # A structural change can introduce the first WARN/ERROR status without a
    # shared name.  Make that level transition explicit in addition to the
    # status-set reason.
    previous_maximum = max(
        (int(value["level"]) for value in before.values()), default=0
    )
    current_maximum = max(
        (int(value["level"]) for value in after.values()), default=0
    )
    if previous_maximum != current_maximum and "level_transition" not in reasons:
        reasons.append("level_transition")
    return reasons


class BoundedEventLog:
    """Keep first/last detail plus a digest/accounting of every event."""

    def __init__(self, *, head_capacity: int, tail_capacity: int) -> None:
        if head_capacity <= 0 or tail_capacity <= 0:
            raise ValueError("bounded event capacities must be positive")
        self.head_capacity = int(head_capacity)
        self.tail_capacity = int(tail_capacity)
        self.head: list[dict[str, Any]] = []
        self.tail: deque[dict[str, Any]] = deque(maxlen=self.tail_capacity)
        self.total_count = 0
        self.digest = hashlib.sha256()
        self.reason_histogram: Counter[str] = Counter()
        self.first_omitted_event: dict[str, Any] | None = None
        self.last_omitted_event: dict[str, Any] | None = None

    @staticmethod
    def _metadata(event: Mapping[str, Any]) -> dict[str, Any]:
        selected = {
            key: event[key]
            for key in (
                "ordinal",
                "stamp_ns",
                "first_ordinal",
                "last_ordinal",
                "first_stamp_ns",
                "last_stamp_ns",
                "count",
                "reasons",
                "signature_sha256",
            )
            if key in event
        }
        selected["event_sha256"] = _canonical_sha256(event)
        return selected

    def append(self, event: Mapping[str, Any]) -> None:
        normalized = json.loads(json.dumps(event, sort_keys=True))
        encoded = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
        self.digest.update(len(encoded).to_bytes(8, "little"))
        self.digest.update(encoded)
        self.total_count += 1
        for reason in normalized.get("reasons", []):
            self.reason_histogram[str(reason)] += 1
        if len(self.head) < self.head_capacity:
            self.head.append(normalized)
            return
        if len(self.tail) == self.tail_capacity:
            omitted = self._metadata(self.tail[0])
            if self.first_omitted_event is None:
                self.first_omitted_event = omitted
            self.last_omitted_event = omitted
        self.tail.append(normalized)

    def _clone(self) -> "BoundedEventLog":
        cloned = BoundedEventLog(
            head_capacity=self.head_capacity,
            tail_capacity=self.tail_capacity,
        )
        cloned.head = list(self.head)
        cloned.tail = deque(self.tail, maxlen=self.tail_capacity)
        cloned.total_count = self.total_count
        cloned.digest = self.digest.copy()
        cloned.reason_histogram = Counter(self.reason_histogram)
        cloned.first_omitted_event = self.first_omitted_event
        cloned.last_omitted_event = self.last_omitted_event
        return cloned

    def report(
        self, *, additional_event: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        if additional_event is not None:
            cloned = self._clone()
            cloned.append(additional_event)
            return cloned.report()
        stored_count = len(self.head) + len(self.tail)
        return {
            "bounded": True,
            "head_capacity": self.head_capacity,
            "tail_capacity": self.tail_capacity,
            "total_event_count": self.total_count,
            "stored_event_count": stored_count,
            "omitted_middle_event_count": self.total_count - stored_count,
            "canonical_event_stream_sha256": self.digest.hexdigest(),
            "reason_histogram": dict(sorted(self.reason_histogram.items())),
            "head_events": list(self.head),
            "tail_events": list(self.tail),
            "first_omitted_middle_event": self.first_omitted_event,
            "last_omitted_middle_event": self.last_omitted_event,
        }


def _diagnostic_run_summary(
    *,
    signature: Mapping[str, Any],
    first_status_sha256: str,
    ordinal: int,
    stamp_value_ns: int | None,
) -> dict[str, Any]:
    maximum = max(
        (int(value["level"]) for value in signature.get("statuses", [])),
        default=0,
    )
    return {
        "first_ordinal": int(ordinal),
        "last_ordinal": int(ordinal),
        "first_stamp_ns": stamp_value_ns,
        "last_stamp_ns": stamp_value_ns,
        "count": 1,
        "maximum_level": maximum,
        "signature_sha256": _canonical_sha256(signature),
        "state": dict(signature),
        "first_full_status_sha256": first_status_sha256,
        "last_full_status_sha256": first_status_sha256,
    }


def _diagnostic_counter(
    status: Mapping[str, Any] | None,
    key: str,
    label: str,
    reasons: list[str],
) -> int | None:
    if status is None:
        reasons.append(f"{label} diagnostic status is missing")
        return None
    values = status.get("values")
    if not isinstance(values, Mapping) or key not in values:
        reasons.append(f"{label} diagnostic counter {key!r} is missing")
        return None
    raw = values[key]
    try:
        value = int(str(raw))
    except (TypeError, ValueError):
        reasons.append(
            f"{label} diagnostic counter {key!r} is not an integer: {raw!r}"
        )
        return None
    if value < 0:
        reasons.append(
            f"{label} diagnostic counter {key!r} is negative: {value}"
        )
        return None
    return value


def _optional_zero_diagnostic_counter(
    status: Mapping[str, Any] | None,
    key: str,
    label: str,
    reasons: list[str],
) -> None:
    """Require an optional hardening counter to be an integer zero if present."""

    if status is None:
        return
    values = status.get("values")
    if not isinstance(values, Mapping) or key not in values:
        return
    value = _diagnostic_counter(status, key, label, reasons)
    if value is not None and value != 0:
        reasons.append(f"{label} {key} must be zero, got {value}")


def _final_diagnostic_status(
    diagnostics: Mapping[str, Any], topic: str, name: str
) -> Mapping[str, Any] | None:
    topic_report = diagnostics.get(topic)
    if not isinstance(topic_report, Mapping):
        return None
    statuses = topic_report.get("last_statuses_and_counters")
    if not isinstance(statuses, Mapping):
        return None
    status = statuses.get(name)
    return status if isinstance(status, Mapping) else None


def _diagnostic_non_ok_attribution(
    diagnostics: Mapping[str, Any],
    *,
    skew_drops: int,
    motion_drops: int,
    no_pose_frames: int,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    observed = {
        "stage_a_sync_skew_warning": False,
        "stage_a_motion_drop_error": False,
        "stage_b_no_pose_warning": False,
    }
    motion_drop_ordinals: set[int] = set()
    no_pose_ordinals: set[int] = set()
    for topic in DIAGNOSTIC_TOPICS:
        topic_report = diagnostics.get(topic)
        if not isinstance(topic_report, Mapping):
            reasons.append(f"diagnostic report is missing for {topic}")
            continue
        runs = topic_report.get("repeat_runs")
        if not isinstance(runs, Mapping):
            reasons.append(f"diagnostic repeat runs are missing for {topic}")
            continue
        if int(runs.get("omitted_middle_event_count", 0)) != 0:
            reasons.append(
                f"diagnostic repeat runs omitted non-OK audit state for {topic}"
            )
            continue
        events = list(runs.get("head_events", [])) + list(
            runs.get("tail_events", [])
        )
        for event in events:
            state = event.get("state", {})
            event_attributions: set[str] = set()
            for status in state.get("statuses", []):
                level = int(status.get("level", 0))
                if level == 0:
                    continue
                name = str(status.get("name", ""))
                message = str(status.get("message", ""))
                if (
                    topic == STAGE_A_DIAGNOSTIC_TOPIC
                    and name == STAGE_A_DIAGNOSTIC_NAME
                    and level == 1
                    and message
                    == "three-LiDAR synchronization dropped input clouds"
                    and skew_drops > 0
                ):
                    observed["stage_a_sync_skew_warning"] = True
                    continue
                if (
                    topic == STAGE_A_DIAGNOSTIC_TOPIC
                    and name == STAGE_A_DIAGNOSTIC_NAME
                    and level == 2
                    and message.startswith(
                        "motion compensation dropped synchronized set:"
                    )
                    and motion_drops > 0
                ):
                    observed["stage_a_motion_drop_error"] = True
                    event_attributions.add("stage_a_motion_drop")
                    continue
                if (
                    topic == STAGE_B_DIAGNOSTIC_TOPIC
                    and name == STAGE_B_DIAGNOSTIC_NAME
                    and level == 1
                    and message == "ego pose interpolation unavailable"
                    and no_pose_frames > 0
                ):
                    observed["stage_b_no_pose_warning"] = True
                    event_attributions.add("stage_b_no_pose")
                    continue
                reasons.append(
                    "unattributed non-OK diagnostic: "
                    f"topic={topic}, name={name!r}, level={level}, "
                    f"message={message!r}"
                )
            if not event_attributions:
                continue
            try:
                first_ordinal = int(event["first_ordinal"])
                last_ordinal = int(event["last_ordinal"])
                count = int(event["count"])
            except (KeyError, TypeError, ValueError):
                reasons.append(
                    "allowed timeout diagnostic run is missing an exact ordinal "
                    f"range for {topic}"
                )
                continue
            if (
                first_ordinal < 0
                or last_ordinal < first_ordinal
                or count != last_ordinal - first_ordinal + 1
            ):
                reasons.append(
                    "allowed timeout diagnostic run has inconsistent ordinal "
                    f"accounting for {topic}: first={first_ordinal}, "
                    f"last={last_ordinal}, count={count}"
                )
                continue
            event_ordinals = set(range(first_ordinal, last_ordinal + 1))
            if "stage_a_motion_drop" in event_attributions:
                motion_drop_ordinals.update(event_ordinals)
            if "stage_b_no_pose" in event_attributions:
                no_pose_ordinals.update(event_ordinals)
    required = {
        "stage_a_sync_skew_warning": skew_drops > 0,
        "stage_a_motion_drop_error": motion_drops > 0,
        "stage_b_no_pose_warning": no_pose_frames > 0,
    }
    for key, needed in required.items():
        if needed and not observed[key]:
            reasons.append(f"required attributed diagnostic was not observed: {key}")
    if len(motion_drop_ordinals) != motion_drops:
        reasons.append(
            "Stage A allowed motion-drop diagnostic ordinal count does not "
            f"match drops/timeouts: ordinals={len(motion_drop_ordinals)}, "
            f"count={motion_drops}"
        )
    if len(no_pose_ordinals) != no_pose_frames:
        reasons.append(
            "Stage B allowed no-pose diagnostic ordinal count does not match "
            f"no-pose/timeouts: ordinals={len(no_pose_ordinals)}, "
            f"count={no_pose_frames}"
        )
    observed["stage_a_motion_drop_ordinals"] = sorted(motion_drop_ordinals)
    observed["stage_b_no_pose_ordinals"] = sorted(no_pose_ordinals)
    return not reasons, reasons, observed


def _over_threshold_ordinals(
    values: Sequence[float], threshold_ms: float
) -> set[int]:
    return {
        ordinal
        for ordinal, value in enumerate(values, start=1)
        if float(value) > threshold_ms
    }


def evaluate_source_limited_completion(
    *,
    expected_frames: int,
    expected_source_frames: int | None,
    strict_checks: Mapping[str, bool],
    diagnostics: Mapping[str, Any],
    semantic_stamps: Mapping[str, Sequence[int]],
    transport_metric_values: Mapping[str, Mapping[str, Sequence[float]]],
    semantic_gap_threshold_ms: float,
) -> dict[str, Any]:
    """Classify an exactly accounted input limitation without hiding stalls."""

    reasons: list[str] = []
    common_keys = (
        "all_13_core_topic_counts_exact",
        "all_stamped_core_sequences_exactly_equal",
        "all_stamped_core_sequences_unique_and_ordered",
        "all_three_pointcloud_contracts_validated_per_frame",
        "all_latency_samples_finite_and_counted",
        "all_13_core_rmw_timestamps_valid_positive",
        "all_13_core_rmw_timestamps_unique_and_ordered",
        "monitor_contract_errors_empty",
        "host_suspend_duration_within_50ms",
        "runtime_files_unchanged",
    )
    common_exact = all(bool(strict_checks.get(key, False)) for key in common_keys)
    if not common_exact:
        reasons.append("one or more source-limited common completion checks failed")
    if expected_source_frames is None:
        reasons.append("expected_source_frames was not explicitly supplied")

    stage_a_reasons: list[str] = []
    stage_a = _final_diagnostic_status(
        diagnostics, STAGE_A_DIAGNOSTIC_TOPIC, STAGE_A_DIAGNOSTIC_NAME
    )
    synchronized = _diagnostic_counter(
        stage_a, "synchronized_sets", "Stage A", stage_a_reasons
    )
    processed = _diagnostic_counter(
        stage_a, "processed_sets", "Stage A", stage_a_reasons
    )
    published = _diagnostic_counter(
        stage_a, "published_output_sets", "Stage A", stage_a_reasons
    )
    applied = _diagnostic_counter(
        stage_a, "motion_compensation_applied_sets", "Stage A", stage_a_reasons
    )
    motion_drops = _diagnostic_counter(
        stage_a, "motion_compensation_dropped_sets", "Stage A", stage_a_reasons
    )
    stage_a_timeouts = _diagnostic_counter(
        stage_a, "odometry_wait_timeouts", "Stage A", stage_a_reasons
    )
    for key in ("processing_queue_drops", "processing_errors"):
        value = _diagnostic_counter(stage_a, key, "Stage A", stage_a_reasons)
        if value is not None and value != 0:
            stage_a_reasons.append(f"Stage A {key} must be zero, got {value}")
    for key in (
        "processing_queue_abandoned_on_shutdown",
        "processing_queue_rejected_after_stop",
        "odometry_frame_errors",
        "odometry_buffer_epoch_resets",
    ):
        _optional_zero_diagnostic_counter(
            stage_a, key, "Stage A", stage_a_reasons
        )
    for key, value in (
        ("synchronized_sets", synchronized),
        ("processed_sets", processed),
        ("published_output_sets", published),
    ):
        if value is not None and value != expected_frames:
            stage_a_reasons.append(
                f"Stage A {key} must equal expected output {expected_frames}, "
                f"got {value}"
            )
    if None not in (applied, motion_drops, processed):
        assert applied is not None and motion_drops is not None
        assert processed is not None
        if applied + motion_drops != processed:
            stage_a_reasons.append(
                "Stage A motion accounting is not exact: "
                f"applied={applied}, dropped={motion_drops}, processed={processed}"
            )
    if None not in (motion_drops, stage_a_timeouts):
        assert motion_drops is not None and stage_a_timeouts is not None
        if motion_drops != stage_a_timeouts:
            stage_a_reasons.append(
                "Stage A motion drop/odometry timeout accounting is not exact: "
                f"drops={motion_drops}, timeouts={stage_a_timeouts}"
            )

    skew_by_sensor: dict[str, int] = {}
    for sensor in ("front", "left", "right"):
        received = _diagnostic_counter(
            stage_a, f"{sensor}.received_messages", "Stage A", stage_a_reasons
        )
        skew = _diagnostic_counter(
            stage_a, f"{sensor}.sync_skew_drops", "Stage A", stage_a_reasons
        )
        overflow = _diagnostic_counter(
            stage_a,
            f"{sensor}.sync_queue_overflow_drops",
            "Stage A",
            stage_a_reasons,
        )
        mismatch = _diagnostic_counter(
            stage_a, f"{sensor}.frame_mismatches", "Stage A", stage_a_reasons
        )
        if skew is not None:
            skew_by_sensor[sensor] = skew
        if (
            received is not None
            and expected_source_frames is not None
            and received != expected_source_frames
        ):
            stage_a_reasons.append(
                f"Stage A {sensor} received {received}, expected "
                f"{expected_source_frames}"
            )
        if None not in (received, synchronized, skew, overflow):
            assert received is not None and synchronized is not None
            assert skew is not None and overflow is not None
            if received != synchronized + skew + overflow:
                stage_a_reasons.append(
                    f"Stage A {sensor} input accounting is not exact: "
                    f"received={received}, synchronized={synchronized}, "
                    f"skew={skew}, overflow={overflow}"
                )
        if overflow is not None and overflow != 0:
            stage_a_reasons.append(
                f"Stage A {sensor} sync overflow must be zero, got {overflow}"
            )
        if mismatch is not None and mismatch != 0:
            stage_a_reasons.append(
                f"Stage A {sensor} frame mismatch must be zero, got {mismatch}"
            )

    stage_b_reasons: list[str] = []
    stage_b = _final_diagnostic_status(
        diagnostics, STAGE_B_DIAGNOSTIC_TOPIC, STAGE_B_DIAGNOSTIC_NAME
    )
    stage_b_input = _diagnostic_counter(
        stage_b, "input_clouds", "Stage B", stage_b_reasons
    )
    stage_b_processed = _diagnostic_counter(
        stage_b, "processed_frames", "Stage B", stage_b_reasons
    )
    stage_b_output = _diagnostic_counter(
        stage_b, "output_frames", "Stage B", stage_b_reasons
    )
    no_pose = _diagnostic_counter(
        stage_b, "no_pose_frames", "Stage B", stage_b_reasons
    )
    stage_b_timeouts = _diagnostic_counter(
        stage_b, "odometry_wait_timeouts", "Stage B", stage_b_reasons
    )
    for key, value in (("input_clouds", stage_b_input), ("output_frames", stage_b_output)):
        if value is not None and value != expected_frames:
            stage_b_reasons.append(
                f"Stage B {key} must equal expected output {expected_frames}, "
                f"got {value}"
            )
    if None not in (stage_b_processed, no_pose, stage_b_input):
        assert stage_b_processed is not None and no_pose is not None
        assert stage_b_input is not None
        if stage_b_processed + no_pose != stage_b_input:
            stage_b_reasons.append(
                "Stage B processing accounting is not exact: "
                f"processed={stage_b_processed}, no_pose={no_pose}, "
                f"input={stage_b_input}"
            )
    if None not in (no_pose, stage_b_timeouts):
        assert no_pose is not None and stage_b_timeouts is not None
        if no_pose != stage_b_timeouts:
            stage_b_reasons.append(
                "Stage B no-pose/odometry timeout accounting is not exact: "
                f"no_pose={no_pose}, timeouts={stage_b_timeouts}"
            )
    for key in (
        "no_track_frames",
        "stale_track_frames",
        "ego_outside_track_frames",
        "frame_errors",
        "processing_errors",
        "odometry_frame_errors",
        "pending_cloud_overflows",
        "pending_clouds_discarded_on_epoch_reset",
        "pending_clouds_finalized_on_epoch_reset",
        "pending_cloud_depth",
    ):
        value = _diagnostic_counter(stage_b, key, "Stage B", stage_b_reasons)
        if value is not None and value != 0:
            stage_b_reasons.append(f"Stage B {key} must be zero, got {value}")
    _optional_zero_diagnostic_counter(
        stage_b, "ros_time_epoch_resets", "Stage B", stage_b_reasons
    )

    stage_c_reasons: list[str] = []
    stage_c = _final_diagnostic_status(
        diagnostics, STAGE_C_DIAGNOSTIC_TOPIC, STAGE_C_DIAGNOSTIC_NAME
    )
    for key in ("input_frames", "valid_frames", "output_frames"):
        value = _diagnostic_counter(stage_c, key, "Stage C", stage_c_reasons)
        if value is not None and value != expected_frames:
            stage_c_reasons.append(
                f"Stage C {key} must equal expected output {expected_frames}, "
                f"got {value}"
            )
    for key in ("adapter_errors", "processing_errors", "ui_selection_errors"):
        value = _diagnostic_counter(stage_c, key, "Stage C", stage_c_reasons)
        if value is not None and value != 0:
            stage_c_reasons.append(f"Stage C {key} must be zero, got {value}")
    for key in ("backward_time_resets", "large_gap_resets"):
        _optional_zero_diagnostic_counter(
            stage_c, key, "Stage C", stage_c_reasons
        )

    total_skew = sum(skew_by_sensor.values())
    motion_drop_count = motion_drops or 0
    no_pose_count = no_pose or 0
    diagnostics_attributed, diagnostic_reasons, observed_diagnostics = (
        _diagnostic_non_ok_attribution(
            diagnostics,
            skew_drops=total_skew,
            motion_drops=motion_drop_count,
            no_pose_frames=no_pose_count,
        )
    )

    reference = list(semantic_stamps.get(STAMP_REFERENCE_TOPIC, []))
    reference_gap_ordinals = {
        ordinal
        for ordinal, (left, right) in enumerate(
            zip(reference, reference[1:], strict=False), start=1
        )
        if (right - left) / 1.0e6 > semantic_gap_threshold_ms
    }
    allowed_timeout_diagnostic_ordinals = set(
        observed_diagnostics["stage_a_motion_drop_ordinals"]
    ) | set(observed_diagnostics["stage_b_no_pose_ordinals"])
    allowed_gap_ordinals = (
        reference_gap_ordinals | allowed_timeout_diagnostic_ordinals
    )
    transport_details: dict[str, Any] = {
        "reference_semantic_gap_ordinals": sorted(reference_gap_ordinals),
        "allowed_timeout_diagnostic_ordinals": sorted(
            allowed_timeout_diagnostic_ordinals
        ),
        "allowed_gap_ordinals": sorted(allowed_gap_ordinals),
        "maximum_attributed_transport_excess_ms": (
            ATTRIBUTED_TRANSPORT_GAP_SLACK_MS
        ),
        "topics": {},
    }
    transport_reasons: list[str] = []
    reference_gap_values_ms = [
        (right - left) / 1.0e6
        for left, right in zip(reference, reference[1:], strict=False)
    ]
    for topic in CORE_TOPICS:
        topic_metrics = transport_metric_values.get(topic, {})
        source_values = [
            float(value)
            for value in topic_metrics.get("source_timestamp_gap_ms", [])
        ]
        received_values = [
            float(value)
            for value in topic_metrics.get("received_timestamp_gap_ms", [])
        ]
        source_ordinals = _over_threshold_ordinals(
            source_values,
            semantic_gap_threshold_ms,
        )
        received_ordinals = _over_threshold_ordinals(
            received_values,
            semantic_gap_threshold_ms,
        )
        extra_source = source_ordinals - allowed_gap_ordinals
        extra_received = received_ordinals - allowed_gap_ordinals

        def oversized_allowed_gaps(
            values: Sequence[float], ordinals: set[int]
        ) -> list[dict[str, float | int | None]]:
            oversized: list[dict[str, float | int | None]] = []
            for ordinal in sorted(ordinals & allowed_gap_ordinals):
                index = ordinal - 1
                if index < 0 or index >= len(reference_gap_values_ms):
                    oversized.append(
                        {
                            "ordinal": ordinal,
                            "transport_gap_ms": float(values[index]),
                            "reference_semantic_gap_ms": None,
                            "maximum_allowed_gap_ms": None,
                        }
                    )
                    continue
                semantic_gap_ms = reference_gap_values_ms[index]
                maximum_allowed_ms = (
                    semantic_gap_ms + ATTRIBUTED_TRANSPORT_GAP_SLACK_MS
                )
                if values[index] > maximum_allowed_ms:
                    oversized.append(
                        {
                            "ordinal": ordinal,
                            "transport_gap_ms": values[index],
                            "reference_semantic_gap_ms": semantic_gap_ms,
                            "maximum_allowed_gap_ms": maximum_allowed_ms,
                        }
                    )
            return oversized

        oversized_source = oversized_allowed_gaps(source_values, source_ordinals)
        oversized_received = oversized_allowed_gaps(
            received_values, received_ordinals
        )
        transport_details["topics"][topic] = {
            "publisher_source_gap_ordinals": sorted(source_ordinals),
            "rmw_received_gap_ordinals": sorted(received_ordinals),
            "allowed_diagnostic_publisher_source_gap_ordinals": sorted(
                source_ordinals & allowed_timeout_diagnostic_ordinals
            ),
            "allowed_diagnostic_rmw_received_gap_ordinals": sorted(
                received_ordinals & allowed_timeout_diagnostic_ordinals
            ),
            "unattributed_publisher_source_gap_ordinals": sorted(extra_source),
            "unattributed_rmw_received_gap_ordinals": sorted(extra_received),
            "oversized_attributed_publisher_source_gaps": oversized_source,
            "oversized_attributed_rmw_received_gaps": oversized_received,
        }
        if extra_source:
            transport_reasons.append(
                f"{topic} publisher source gaps are not semantic or allowed "
                f"timeout-diagnostic attributed: {sorted(extra_source)}"
            )
        if extra_received:
            transport_reasons.append(
                f"{topic} RMW received gaps are not semantic or allowed "
                f"timeout-diagnostic attributed: {sorted(extra_received)}"
            )
        if oversized_source:
            transport_reasons.append(
                f"{topic} attributed publisher source gaps exceed the "
                f"same-ordinal semantic gap plus "
                f"{ATTRIBUTED_TRANSPORT_GAP_SLACK_MS:.3f} ms: "
                f"{[item['ordinal'] for item in oversized_source]}"
            )
        if oversized_received:
            transport_reasons.append(
                f"{topic} attributed RMW received gaps exceed the "
                f"same-ordinal semantic gap plus "
                f"{ATTRIBUTED_TRANSPORT_GAP_SLACK_MS:.3f} ms: "
                f"{[item['ordinal'] for item in oversized_received]}"
            )

    limitation_observed = total_skew > 0 or motion_drop_count > 0 or no_pose_count > 0
    if not limitation_observed:
        reasons.append("no exact source limitation was observed")
    reasons.extend(stage_a_reasons)
    reasons.extend(stage_b_reasons)
    reasons.extend(stage_c_reasons)
    reasons.extend(diagnostic_reasons)
    reasons.extend(transport_reasons)
    checks = {
        "common_completion_checks_passed": common_exact,
        "expected_source_frames_explicit": expected_source_frames is not None,
        "stage_a_source_input_and_output_accounting_exact": not stage_a_reasons,
        "stage_b_odometry_limited_accounting_exact": not stage_b_reasons,
        "stage_c_output_accounting_exact": not stage_c_reasons,
        "all_non_ok_diagnostics_source_attributed": diagnostics_attributed,
        "all_transport_gaps_semantic_source_attributed": not transport_reasons,
        "all_transport_gaps_semantic_or_allowed_diagnostic_attributed": not transport_reasons,
        "all_attributed_transport_gaps_within_semantic_plus_slack": not any(
            reason for reason in transport_reasons if "same-ordinal" in reason
        ),
        "at_least_one_source_limitation_observed": limitation_observed,
    }
    complete = all(checks.values()) and not reasons
    return {
        "complete": complete,
        "checks": checks,
        "blocking_reasons": reasons,
        "input_limited_details": {
            "stage_a_sync_skew_drops_by_sensor": skew_by_sensor,
            "stage_a_motion_compensation_dropped_sets": motion_drop_count,
            "stage_a_odometry_wait_timeouts": stage_a_timeouts or 0,
            "stage_b_no_pose_frames": no_pose_count,
            "stage_b_odometry_wait_timeouts": stage_b_timeouts or 0,
        },
        "diagnostic_attribution": observed_diagnostics,
        "transport_gap_attribution": transport_details,
        "source_attribution_verified": False,
        "source_audit_required": complete,
        "source_audit_status": (
            "EXTERNAL_RAW_MCAP_CORRELATION_REQUIRED" if complete else "NOT_APPLICABLE"
        ),
    }


class EvidenceAccumulator:
    """ROS-independent state machine used by the live subscriber node."""

    def __init__(
        self,
        *,
        run_label: str,
        expected_frames: int,
        expected_source_frames: int | None = None,
        semantic_gap_threshold_ms: float = 150.0,
        association_gate_m: float = 5.0,
        maximum_gt_side_gap_s: float = 0.25,
        maximum_stage_b_measurement_gt_side_gap_s: float = 0.40,
        gt_target_id: int = 10,
        gt_source: int = 1,
    ) -> None:
        if expected_frames <= 0:
            raise ValueError("expected_frames must be positive")
        if expected_source_frames is not None and (
            expected_source_frames <= 0
            or expected_source_frames < expected_frames
        ):
            raise ValueError(
                "expected_source_frames must be at least expected_frames"
            )
        self.run_label = str(run_label)
        self.expected_frames = int(expected_frames)
        self.expected_source_frames = (
            int(expected_source_frames)
            if expected_source_frames is not None
            else None
        )
        self.semantic_gap_threshold_ms = float(semantic_gap_threshold_ms)
        self.association_gate_m = float(association_gate_m)
        self.maximum_gt_side_gap_s = float(maximum_gt_side_gap_s)
        self.maximum_stage_b_measurement_gt_side_gap_s = float(
            maximum_stage_b_measurement_gt_side_gap_s
        )
        self.gt_target_id = int(gt_target_id)
        self.gt_source = int(gt_source)
        self.started_wall_time_ns = time.time_ns()
        self.started_monotonic_ns = time.monotonic_ns()
        self.host_suspend_clock_start = sample_host_suspend_clock_offset()
        self.counts: Counter[str] = Counter()
        # Callback-entry monotonic stamps retain the legacy wall-gap summary.
        # They are deliberately distinct from RMW receive timestamps and from
        # the callback completion time.
        self.wall_monotonic_ns: dict[str, list[int]] = defaultdict(list)
        self.transport_metric_values: dict[
            str, dict[str, list[float]]
        ] = defaultdict(lambda: defaultdict(list))
        self.transport_metadata_counts: dict[str, Counter[str]] = defaultdict(
            Counter
        )
        self.transport_previous_samples: dict[str, dict[str, Any]] = {}
        self.transport_timing_event_logs: dict[str, BoundedEventLog] = {
            topic: BoundedEventLog(
                head_capacity=TRANSPORT_TIMING_EVENT_HEAD_CAPACITY,
                tail_capacity=TRANSPORT_TIMING_EVENT_TAIL_CAPACITY,
            )
            for topic in (*CORE_TOPICS, GT_TOPIC)
        }
        self.semantic_stamps: dict[str, list[int]] = defaultdict(list)
        self.stage_b_frames: list[list[Any]] = []
        self.stage_c_frames: list[list[Any]] = []
        self.stage_c_all_frames: list[list[Any]] = []
        self.gt_samples: list[list[Any]] = []
        self.latencies: dict[str, list[float]] = defaultdict(list)
        self.diagnostic_histograms: dict[str, Counter[int]] = defaultdict(Counter)
        self.diagnostic_level_sequences: dict[str, list[list[int]]] = defaultdict(list)
        self.diagnostic_transitions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.diagnostic_last_statuses: dict[str, dict[str, Any]] = defaultdict(dict)
        self.diagnostic_last_signatures: dict[str, dict[str, Any]] = {}
        self.diagnostic_active_runs: dict[str, dict[str, Any]] = {}
        self.diagnostic_full_event_logs: dict[str, BoundedEventLog] = {
            topic: BoundedEventLog(
                head_capacity=DIAGNOSTIC_FULL_EVENT_HEAD_CAPACITY,
                tail_capacity=DIAGNOSTIC_FULL_EVENT_TAIL_CAPACITY,
            )
            for topic in DIAGNOSTIC_TOPICS
        }
        self.diagnostic_run_logs: dict[str, BoundedEventLog] = {
            topic: BoundedEventLog(
                head_capacity=DIAGNOSTIC_RUN_HEAD_CAPACITY,
                tail_capacity=DIAGNOSTIC_RUN_TAIL_CAPACITY,
            )
            for topic in DIAGNOSTIC_TOPICS
        }
        self.pointcloud_validated: Counter[str] = Counter()
        self.contract_errors: list[dict[str, Any]] = []

    def _record_transport_timing(
        self,
        *,
        topic: str,
        ordinal: int,
        semantic_stamp_ns: int | None,
        callback_entry_monotonic_ns: int,
        callback_entry_wall_time_ns: int,
        callback_finished_monotonic_ns: int,
        message_info: Mapping[str, Any] | None,
    ) -> None:
        if callback_finished_monotonic_ns < callback_entry_monotonic_ns:
            raise ContractError("callback finish precedes monotonic entry time")

        normalized = normalize_message_info(message_info)
        metadata = self.transport_metadata_counts[topic]
        metadata["message_count"] += 1
        if normalized["message_info_supplied"]:
            metadata["message_info_supplied_count"] += 1
        for field in (
            "source_timestamp_ns",
            "received_timestamp_ns",
            "publication_sequence_number",
            "reception_sequence_number",
        ):
            if normalized[field] is not None:
                metadata[f"{field}_available_count"] += 1

        current = {
            "semantic_stamp_ns": semantic_stamp_ns,
            "source_timestamp_ns": normalized["source_timestamp_ns"],
            "received_timestamp_ns": normalized["received_timestamp_ns"],
            "callback_entry_wall_time_ns": int(callback_entry_wall_time_ns),
            "callback_entry_monotonic_ns": int(callback_entry_monotonic_ns),
            "callback_finished_monotonic_ns": int(callback_finished_monotonic_ns),
            "publication_sequence_number": normalized[
                "publication_sequence_number"
            ],
            "reception_sequence_number": normalized["reception_sequence_number"],
        }
        previous = self.transport_previous_samples.get(topic)
        metrics: dict[str, float | None] = {
            metric: None for metric in TRANSPORT_TIMING_METRICS
        }
        if previous is not None:
            if (
                previous["source_timestamp_ns"] is not None
                and current["source_timestamp_ns"] is not None
            ):
                metrics["source_timestamp_gap_ms"] = (
                    current["source_timestamp_ns"]
                    - previous["source_timestamp_ns"]
                ) / 1.0e6
            if (
                previous["received_timestamp_ns"] is not None
                and current["received_timestamp_ns"] is not None
            ):
                metrics["received_timestamp_gap_ms"] = (
                    current["received_timestamp_ns"]
                    - previous["received_timestamp_ns"]
                ) / 1.0e6
            metrics["callback_entry_gap_ms"] = (
                current["callback_entry_monotonic_ns"]
                - previous["callback_entry_monotonic_ns"]
            ) / 1.0e6
        if (
            current["source_timestamp_ns"] is not None
            and current["received_timestamp_ns"] is not None
        ):
            metrics["source_to_received_ms"] = (
                current["received_timestamp_ns"] - current["source_timestamp_ns"]
            ) / 1.0e6
        if current["received_timestamp_ns"] is not None:
            metrics["received_to_callback_entry_ms"] = (
                current["callback_entry_wall_time_ns"]
                - current["received_timestamp_ns"]
            ) / 1.0e6
        metrics["callback_work_ms"] = (
            current["callback_finished_monotonic_ns"]
            - current["callback_entry_monotonic_ns"]
        ) / 1.0e6

        for metric, value in metrics.items():
            if value is not None:
                self.transport_metric_values[topic][metric].append(value)

        reasons = [
            f"{metric}_over_threshold"
            for metric, value in metrics.items()
            if value is not None and value > self.semantic_gap_threshold_ms
        ]
        if reasons:
            self.transport_timing_event_logs[topic].append(
                {
                    "ordinal": int(ordinal),
                    "stamp_ns": semantic_stamp_ns,
                    "threshold_ms": self.semantic_gap_threshold_ms,
                    "reasons": reasons,
                    "metrics_ms": metrics,
                    "previous_sample": previous,
                    "current_sample": current,
                }
            )
        self.transport_previous_samples[topic] = current
        self.wall_monotonic_ns[topic].append(callback_entry_monotonic_ns)

    def record_contract_error(self, topic: str, error: BaseException) -> None:
        self.contract_errors.append(
            {
                "topic": str(topic),
                "attempted_ordinal": int(self.counts[topic]),
                "error_type": type(error).__name__,
                "message": str(error),
                "monotonic_ns_since_start": (
                    time.monotonic_ns() - self.started_monotonic_ns
                ),
            }
        )

    def observe_core(
        self,
        topic: str,
        message: Any,
        *,
        callback_entry_monotonic_ns: int | None = None,
        callback_entry_wall_time_ns: int | None = None,
        callback_finished_monotonic_ns: int | None = None,
        message_info: Mapping[str, Any] | None = None,
    ) -> None:
        entry_monotonic_ns = int(
            callback_entry_monotonic_ns
            if callback_entry_monotonic_ns is not None
            else time.monotonic_ns()
        )
        entry_wall_time_ns = int(
            callback_entry_wall_time_ns
            if callback_entry_wall_time_ns is not None
            else time.time_ns()
        )
        if topic not in CORE_TOPIC_KINDS:
            raise ContractError(f"unexpected core topic {topic}")
        kind = CORE_TOPIC_KINDS[topic]
        semantic = message_semantic_stamp_ns(topic, kind, message)
        decoded_frame: list[Any] | None = None
        if kind == "stage_b_cloud":
            frame_stamp, decoded = decode_stage_b_cloud(message)
            if semantic != frame_stamp:
                raise ContractError("Stage-B decoded/header stamps differ")
            decoded_frame = [frame_stamp, decoded]
        elif kind in {"stage_c_confirmed_cloud", "stage_c_all_cloud"}:
            frame_stamp, decoded = decode_stage_c_cloud(
                message,
                topic=topic,
                confirmed_only=kind == "stage_c_confirmed_cloud",
            )
            if semantic != frame_stamp:
                raise ContractError("Stage-C decoded/header stamps differ")
            decoded_frame = [frame_stamp, decoded]
        elif kind == "latency":
            _finite(message.data, f"{topic}.data")

        ordinal = int(self.counts[topic])
        self.counts[topic] += 1
        if semantic is not None:
            self.semantic_stamps[topic].append(semantic)
        if kind == "stage_b_cloud":
            self.stage_b_frames.append(decoded_frame or [])
            self.pointcloud_validated[topic] += 1
        elif kind == "stage_c_confirmed_cloud":
            self.stage_c_frames.append(decoded_frame or [])
            self.pointcloud_validated[topic] += 1
        elif kind == "stage_c_all_cloud":
            self.stage_c_all_frames.append(decoded_frame or [])
            self.pointcloud_validated[topic] += 1
        elif kind == "latency":
            self.latencies[topic].append(float(message.data))
        elif kind == "diagnostic":
            statuses = []
            for status in message.status:
                statuses.append(
                    {
                        "name": str(status.name),
                        "level": ros_uint8(status.level),
                        "message": str(status.message),
                        "hardware_id": str(status.hardware_id),
                        "values": _diagnostic_values(status),
                    }
                )
            maximum = max((status["level"] for status in statuses), default=0)
            previous = (
                self.diagnostic_level_sequences[topic][-1][1]
                if self.diagnostic_level_sequences[topic]
                else None
            )
            self.diagnostic_histograms[topic][maximum] += 1
            self.diagnostic_level_sequences[topic].append([semantic or 0, maximum])
            if previous != maximum:
                self.diagnostic_transitions[topic].append(
                    {
                        "ordinal": ordinal,
                        "stamp_ns": semantic,
                        "previous_level": previous,
                        "level": maximum,
                    }
                )
            signature = diagnostic_state_signature(statuses)
            previous_signature = self.diagnostic_last_signatures.get(topic)
            full_status_sha256 = _canonical_sha256(statuses)
            if signature != previous_signature:
                active = self.diagnostic_active_runs.get(topic)
                if active is not None:
                    self.diagnostic_run_logs[topic].append(active)
                reasons = diagnostic_change_reasons(previous_signature, signature)
                self.diagnostic_full_event_logs[topic].append(
                    {
                        "ordinal": ordinal,
                        "stamp_ns": semantic,
                        "maximum_level": maximum,
                        "reasons": reasons,
                        "signature_sha256": _canonical_sha256(signature),
                        "full_statuses": statuses,
                    }
                )
                self.diagnostic_active_runs[topic] = _diagnostic_run_summary(
                    signature=signature,
                    first_status_sha256=full_status_sha256,
                    ordinal=ordinal,
                    stamp_value_ns=semantic,
                )
                self.diagnostic_last_signatures[topic] = signature
            else:
                active = self.diagnostic_active_runs[topic]
                active["last_ordinal"] = ordinal
                active["last_stamp_ns"] = semantic
                active["count"] += 1
                active["last_full_status_sha256"] = full_status_sha256
            self.diagnostic_last_statuses[topic] = {
                status["name"]: status for status in statuses
            }
        finished_monotonic_ns = int(
            callback_finished_monotonic_ns
            if callback_finished_monotonic_ns is not None
            else time.monotonic_ns()
        )
        self._record_transport_timing(
            topic=topic,
            ordinal=ordinal,
            semantic_stamp_ns=semantic,
            callback_entry_monotonic_ns=entry_monotonic_ns,
            callback_entry_wall_time_ns=entry_wall_time_ns,
            callback_finished_monotonic_ns=finished_monotonic_ns,
            message_info=message_info,
        )

    def observe_gt(
        self,
        message: Any,
        *,
        callback_entry_monotonic_ns: int | None = None,
        callback_entry_wall_time_ns: int | None = None,
        callback_finished_monotonic_ns: int | None = None,
        message_info: Mapping[str, Any] | None = None,
    ) -> None:
        entry_monotonic_ns = int(
            callback_entry_monotonic_ns
            if callback_entry_monotonic_ns is not None
            else time.monotonic_ns()
        )
        entry_wall_time_ns = int(
            callback_entry_wall_time_ns
            if callback_entry_wall_time_ns is not None
            else time.time_ns()
        )
        array_stamp, samples = decode_gt_message(
            message,
            target_id=self.gt_target_id,
            expected_source=self.gt_source,
        )
        ordinal = int(self.counts[GT_TOPIC])
        self.counts[GT_TOPIC] += 1
        self.semantic_stamps[GT_TOPIC].append(array_stamp)
        self.gt_samples.extend(samples)
        finished_monotonic_ns = int(
            callback_finished_monotonic_ns
            if callback_finished_monotonic_ns is not None
            else time.monotonic_ns()
        )
        self._record_transport_timing(
            topic=GT_TOPIC,
            ordinal=ordinal,
            semantic_stamp_ns=array_stamp,
            callback_entry_monotonic_ns=entry_monotonic_ns,
            callback_entry_wall_time_ns=entry_wall_time_ns,
            callback_finished_monotonic_ns=finished_monotonic_ns,
            message_info=message_info,
        )

    def report(
        self,
        *,
        bindings: Mapping[str, Any],
        termination: Mapping[str, Any],
    ) -> dict[str, Any]:
        suspend = host_suspend_report(
            self.host_suspend_clock_start,
            sample_host_suspend_clock_offset(),
        )
        topic_reports: dict[str, Any] = {}
        for topic in (*CORE_TOPICS, GT_TOPIC):
            walls = self.wall_monotonic_ns[topic]
            wall_gaps_ms = [
                (right - left) / 1.0e6
                for left, right in zip(walls, walls[1:], strict=False)
            ]
            stamp_report = analyze_stamp_sequence(
                self.semantic_stamps[topic],
                observed_message_count=int(self.counts[topic]),
                semantic_gap_threshold_ms=self.semantic_gap_threshold_ms,
            )
            metadata = self.transport_metadata_counts[topic]
            metric_reports = {
                metric: timing_metric_report(
                    self.transport_metric_values[topic][metric],
                    threshold_ms=self.semantic_gap_threshold_ms,
                )
                for metric in TRANSPORT_TIMING_METRICS
            }
            message_count = int(self.counts[topic])
            source_available = int(
                metadata["source_timestamp_ns_available_count"]
            )
            received_available = int(
                metadata["received_timestamp_ns_available_count"]
            )
            expected_gap_count = max(0, message_count - 1)
            source_gaps = self.transport_metric_values[topic][
                "source_timestamp_gap_ms"
            ]
            received_gaps = self.transport_metric_values[topic][
                "received_timestamp_gap_ms"
            ]
            topic_reports[topic] = {
                "kind": (
                    CORE_TOPIC_KINDS[topic] if topic in CORE_TOPIC_KINDS else "review_gt"
                ),
                "count": int(self.counts[topic]),
                "expected_exact_frames": (
                    self.expected_frames if topic in CORE_TOPIC_KINDS else None
                ),
                "count_matches_expected": (
                    self.counts[topic] == self.expected_frames
                    if topic in CORE_TOPIC_KINDS
                    else None
                ),
                "wall_clock_source": "callback_entry_time.monotonic_ns",
                "wall_gap_ms": numeric_stats(wall_gaps_ms),
                "wall_gaps_over_150ms": sum(value > 150.0 for value in wall_gaps_ms),
                "stamps": stamp_report,
                "transport_timing": {
                    "threshold_ms": self.semantic_gap_threshold_ms,
                    "message_info": {
                        "message_count": message_count,
                        "message_info_supplied_count": int(
                            metadata["message_info_supplied_count"]
                        ),
                        "message_info_missing_count": message_count
                        - int(metadata["message_info_supplied_count"]),
                        "source_timestamp_available_count": source_available,
                        "source_timestamp_unavailable_count": message_count
                        - source_available,
                        "received_timestamp_available_count": received_available,
                        "received_timestamp_unavailable_count": message_count
                        - received_available,
                        "publication_sequence_number_available_count": int(
                            metadata[
                                "publication_sequence_number_available_count"
                            ]
                        ),
                        "reception_sequence_number_available_count": int(
                            metadata["reception_sequence_number_available_count"]
                        ),
                    },
                    "source_timestamp_complete": source_available == message_count,
                    "received_timestamp_complete": (
                        received_available == message_count
                    ),
                    "source_timestamp_strictly_increasing": (
                        source_available == message_count
                        and len(source_gaps) == expected_gap_count
                        and all(value > 0.0 for value in source_gaps)
                    ),
                    "received_timestamp_strictly_increasing": (
                        received_available == message_count
                        and len(received_gaps) == expected_gap_count
                        and all(value > 0.0 for value in received_gaps)
                    ),
                    "metrics_ms": metric_reports,
                    "over_threshold_events": self.transport_timing_event_logs[
                        topic
                    ].report(),
                },
            }

        stamped_sequences = {
            topic: self.semantic_stamps[topic] for topic in STAMPED_CORE_TOPICS
        }
        cross_topic = compare_stamp_sequences(
            stamped_sequences, STAMP_REFERENCE_TOPIC
        )
        latency_report = {
            topic: {
                **numeric_stats(self.latencies[topic]),
                "all_samples_finite": (
                    len(self.latencies[topic]) == self.counts[topic]
                    and all(math.isfinite(value) for value in self.latencies[topic])
                ),
            }
            for topic in LATENCY_TOPICS
        }
        diagnostics = {}
        for topic in DIAGNOSTIC_TOPICS:
            histogram = self.diagnostic_histograms[topic]
            last_statuses = self.diagnostic_last_statuses[topic]
            active_run = self.diagnostic_active_runs.get(topic)
            diagnostics[topic] = {
                "maximum_level": max(histogram, default=0),
                "level_histogram": {
                    str(level): count for level, count in sorted(histogram.items())
                },
                "level_sequence": self.diagnostic_level_sequences[topic],
                "level_transitions": self.diagnostic_transitions[topic],
                "full_status_change_event_contract": {
                    "recorded_when": [
                        "initial_status",
                        "level_transition",
                        "message_change",
                        "critical_counter_change",
                        "status_set_or_hardware_id_change",
                    ],
                    "routine_progress_counters_excluded_from_change_signature": True,
                    "critical_counter_tokens": sorted(_CRITICAL_COUNTER_TOKENS),
                },
                "full_status_change_events": self.diagnostic_full_event_logs[
                    topic
                ].report(),
                "repeat_runs": self.diagnostic_run_logs[topic].report(
                    additional_event=active_run
                ),
                "last_statuses_and_counters": last_statuses,
            }

        ordered_gt = normalize_gt_samples(self.gt_samples)
        evaluation = evaluate_compact_sequences(
            self.stage_b_frames,
            self.stage_c_frames,
            ordered_gt,
            association_gate_m=self.association_gate_m,
            maximum_gt_side_gap_s=self.maximum_gt_side_gap_s,
            maximum_stage_b_measurement_gt_side_gap_s=(
                self.maximum_stage_b_measurement_gt_side_gap_s
            ),
        )
        all_core_counts = all(
            self.counts[topic] == self.expected_frames for topic in CORE_TOPICS
        )
        all_stamps_unique_ordered = all(
            topic_reports[topic]["stamps"]["duplicate_stamp_count"] == 0
            and topic_reports[topic]["stamps"]["reversed_transition_count"] == 0
            for topic in STAMPED_CORE_TOPICS
        )
        pointclouds_exact = all(
            self.pointcloud_validated[topic] == self.expected_frames
            for topic in POINTCLOUD_TOPICS
        )
        latency_finite = all(
            value["all_samples_finite"] for value in latency_report.values()
        )
        diagnostics_zero = all(
            value["maximum_level"] == 0 for value in diagnostics.values()
        )
        core_transport_timestamps_complete = all(
            topic_reports[topic]["transport_timing"][
                "source_timestamp_complete"
            ]
            and topic_reports[topic]["transport_timing"][
                "received_timestamp_complete"
            ]
            for topic in CORE_TOPICS
        )
        core_transport_timestamps_ordered = all(
            topic_reports[topic]["transport_timing"][
                "source_timestamp_strictly_increasing"
            ]
            and topic_reports[topic]["transport_timing"][
                "received_timestamp_strictly_increasing"
            ]
            for topic in CORE_TOPICS
        )
        core_source_gaps_continuous = all(
            topic_reports[topic]["transport_timing"]["metrics_ms"][
                "source_timestamp_gap_ms"
            ]["over_threshold_count"]
            == 0
            for topic in CORE_TOPICS
        )
        core_received_gaps_continuous = all(
            topic_reports[topic]["transport_timing"]["metrics_ms"][
                "received_timestamp_gap_ms"
            ]["over_threshold_count"]
            == 0
            for topic in CORE_TOPICS
        )
        checks = {
            "all_13_core_topic_counts_exact": all_core_counts,
            "all_stamped_core_sequences_exactly_equal": cross_topic[
                "all_sequences_exactly_equal"
            ],
            "all_stamped_core_sequences_unique_and_ordered": all_stamps_unique_ordered,
            "all_three_pointcloud_contracts_validated_per_frame": pointclouds_exact,
            "all_latency_samples_finite_and_counted": latency_finite,
            "all_diagnostic_maximum_levels_zero": diagnostics_zero,
            "all_13_core_rmw_timestamps_valid_positive": (
                core_transport_timestamps_complete
            ),
            "all_13_core_rmw_timestamps_unique_and_ordered": (
                core_transport_timestamps_ordered
            ),
            "all_13_core_publisher_source_gaps_within_threshold": (
                core_source_gaps_continuous
            ),
            "all_13_core_rmw_received_gaps_within_threshold": (
                core_received_gaps_continuous
            ),
            "monitor_contract_errors_empty": not self.contract_errors,
            "host_suspend_duration_within_50ms": suspend["within_threshold"],
            "runtime_files_unchanged": bool(
                bindings.get("runtime_files_unchanged_during_monitor", True)
            ),
        }
        strict_complete = all(checks.values())
        source_limited = evaluate_source_limited_completion(
            expected_frames=self.expected_frames,
            expected_source_frames=self.expected_source_frames,
            strict_checks=checks,
            diagnostics=diagnostics,
            semantic_stamps=self.semantic_stamps,
            transport_metric_values=self.transport_metric_values,
            semantic_gap_threshold_ms=self.semantic_gap_threshold_ms,
        )
        source_limited_complete = (
            not strict_complete and bool(source_limited["complete"])
        )
        accepted = strict_complete or source_limited_complete
        classification = (
            "PASS"
            if strict_complete
            else (
                "SOURCE_LIMITED_COMPLETE"
                if source_limited_complete
                else "INCOMPLETE"
            )
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": ARTIFACT_KIND,
            "execution_status": classification,
            "completion_classification": classification,
            "result_bag_created": False,
            "run_label": self.run_label,
            "expected_exact_frames": self.expected_frames,
            "expected_source_frames": self.expected_source_frames,
            "bindings": dict(bindings),
            "observer_contract": {
                "core_output_topics": list(CORE_TOPICS),
                "core_output_topic_count": len(CORE_TOPICS),
                "review_gt_topic": GT_TOPIC,
                "publishers_created": 0,
                "algorithm_input_topics": [],
                "gt_usage": "read-only offline evaluation within this report",
                "gt_target_id": self.gt_target_id,
                "gt_expected_source": self.gt_source,
                "cybertruck_gt_available": False,
                "executor": "rclpy_global_single_threaded_executor",
                "transport_timing": {
                    "rmw_message_info_callback_argument": "Jazzy dict",
                    "source_timestamp_semantics": (
                        "RMW publisher write time; missing, non-integral, or "
                        "non-positive values are unavailable"
                    ),
                    "received_timestamp_semantics": (
                        "RMW receive time; missing, non-integral, or non-positive "
                        "values are unavailable"
                    ),
                    "callback_entry_semantics": (
                        "sampled before decoding at the first Python callback line"
                    ),
                    "source_to_received_clock": "RMW system-time domain",
                    "received_to_callback_entry_clock": (
                        "signed time.time_ns minus RMW received timestamp; requires "
                        "the host system-time clock shared by rclpy and RMW"
                    ),
                    "callback_gap_acceptance_role": (
                        "observer-health diagnostic only; never an algorithm "
                        "acceptance failure"
                    ),
                    "core_timestamp_policy": (
                        "all 13 core topics require valid positive strictly "
                        "increasing source/received timestamps and no source or "
                        "received inter-message gap above threshold"
                    ),
                    "review_gt_policy": (
                        "MessageInfo is reported but excluded from core completion"
                    ),
                },
            },
            "timing": {
                "started_wall_time_ns": self.started_wall_time_ns,
                "finished_wall_time_ns": time.time_ns(),
                "elapsed_monotonic_s": (
                    time.monotonic_ns() - self.started_monotonic_ns
                )
                / 1.0e9,
                "termination": dict(termination),
                "host_suspend_detection": suspend,
            },
            "topics": topic_reports,
            "cross_topic_semantic_stamps": cross_topic,
            "pointcloud_validation": {
                "validated_frame_counts": {
                    topic: int(self.pointcloud_validated[topic])
                    for topic in POINTCLOUD_TOPICS
                },
                "stage_b": {
                    "frame_id": "base_link",
                    "little_endian": True,
                    "point_step": STAGE_B_POINT_STEP,
                    "fields": [list(field) for field in STAGE_B_FIELDS],
                    "temporal_contract": "scan-end-offset-v1",
                },
                "stage_c": {
                    "frame_id": "map",
                    "little_endian": True,
                    "point_step": STAGE_C_POINT_STEP,
                    "fields": [list(field) for field in STAGE_C_FIELDS],
                },
            },
            "diagnostics": diagnostics,
            "latency_ms": latency_report,
            "compact_sequences": {
                "stage_b_frame_fields": [
                    "header_stamp_ns",
                    f"detections[{','.join(STAGE_B_SEQUENCE_FIELDS)}]",
                ],
                "stage_b_frames": self.stage_b_frames,
                "stage_c_frame_fields": [
                    "header_stamp_ns",
                    f"tracks[{','.join(STAGE_C_SEQUENCE_FIELDS)}]",
                ],
                "stage_c_confirmed_frames": self.stage_c_frames,
                "stage_c_all_frames": self.stage_c_all_frames,
                "gt_sample_fields": list(GT_SEQUENCE_FIELDS),
                "gt_samples": ordered_gt,
            },
            "gt_evaluation": evaluation,
            "monitor_contract_errors": self.contract_errors,
            "completion_checks": checks,
            "strict_complete_online_evidence": strict_complete,
            "source_limited_complete_online_evidence": source_limited_complete,
            "source_limited_completion": source_limited,
            "accepted_complete_online_evidence": accepted,
        }


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-source-frames", type=int)
    parser.add_argument("--replay-window", required=True)
    parser.add_argument("--playback-rate", type=float, required=True)
    parser.add_argument("--raw-bag", type=Path, required=True)
    parser.add_argument("--decoded-bag", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--segmentation-config", type=Path, required=True)
    parser.add_argument("--stage-b-config", type=Path, required=True)
    parser.add_argument("--stage-c-config", type=Path, required=True)
    parser.add_argument("--map", dest="map_path", type=Path, required=True)
    parser.add_argument("--segmentation-component-so", type=Path, required=True)
    parser.add_argument("--vehicle-detection-component-so", type=Path, required=True)
    parser.add_argument("--target-tracking-component-so", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--semantic-gap-threshold-ms", type=float, default=150.0)
    parser.add_argument("--association-gate-m", type=float, default=5.0)
    parser.add_argument("--maximum-gt-side-gap-s", type=float, default=0.25)
    parser.add_argument(
        "--maximum-stage-b-measurement-gt-side-gap-s",
        type=float,
        default=0.40,
    )
    parser.add_argument("--gt-target-id", type=int, default=10)
    parser.add_argument("--gt-source", type=int, default=1)
    return parser.parse_args(argv)


def validate_arguments(arguments: argparse.Namespace) -> None:
    if arguments.expected_frames <= 0:
        raise ContractError("--expected-frames must be positive")
    expected_source_frames = getattr(arguments, "expected_source_frames", None)
    if expected_source_frames is not None and (
        expected_source_frames <= 0
        or expected_source_frames < arguments.expected_frames
    ):
        raise ContractError(
            "--expected-source-frames must be at least --expected-frames"
        )
    if not math.isfinite(arguments.playback_rate) or arguments.playback_rate <= 0:
        raise ContractError("--playback-rate must be finite and positive")
    if not arguments.run_label.strip():
        raise ContractError("--run-label must not be empty")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?:[0-9]+(?:\.[0-9]+)?", arguments.replay_window):
        raise ContractError("--replay-window must be START:DURATION in seconds")
    for name in (
        "semantic_gap_threshold_ms",
        "association_gate_m",
        "maximum_gt_side_gap_s",
        "maximum_stage_b_measurement_gt_side_gap_s",
    ):
        value = float(getattr(arguments, name))
        if not math.isfinite(value) or value <= 0:
            raise ContractError(f"--{name.replace('_', '-')} must be positive")
    if arguments.gt_target_id < 0 or arguments.gt_source < 0:
        raise ContractError("GT id/source must be non-negative")
    if arguments.output.exists():
        raise ContractError(f"output already exists: {arguments.output}")
    if not arguments.repository.resolve().is_dir():
        raise ContractError("--repository must be a directory")
    for name in (
        "segmentation_config",
        "stage_b_config",
        "stage_c_config",
        "map_path",
        "segmentation_component_so",
        "vehicle_detection_component_so",
        "target_tracking_component_so",
    ):
        path = Path(getattr(arguments, name))
        if not path.resolve().is_file():
            raise ContractError(f"--{name.replace('_', '-')} must be a file")
    for name in ("raw_bag", "decoded_bag"):
        path = Path(getattr(arguments, name))
        if not path.resolve().exists():
            raise ContractError(f"--{name.replace('_', '-')} does not exist")


def capture_rmw_runtime_binding() -> dict[str, Any]:
    """Bind the implementation actually loaded by rclpy and its env request."""

    try:
        import rclpy
    except ImportError as error:
        raise ContractError(
            "rclpy is unavailable; cannot bind the active RMW implementation"
        ) from error
    try:
        actual_identifier = str(
            rclpy.get_rmw_implementation_identifier()
        ).strip()
    except (AttributeError, RuntimeError) as error:
        raise ContractError(
            "rclpy could not report the active RMW implementation"
        ) from error
    if not actual_identifier:
        raise ContractError("rclpy reported an empty RMW implementation identifier")

    environment_name = "RMW_IMPLEMENTATION"
    explicitly_set = environment_name in os.environ
    environment_value = os.environ.get(environment_name)
    return {
        "actual_implementation_identifier": actual_identifier,
        "actual_identifier_source": (
            "rclpy.get_rmw_implementation_identifier()"
        ),
        "environment_override": {
            "name": environment_name,
            "status": "explicitly_set" if explicitly_set else "unset",
            "explicitly_set": explicitly_set,
            "value": environment_value if explicitly_set else None,
            "matches_actual_identifier": (
                environment_value == actual_identifier if explicitly_set else None
            ),
        },
    }


def capture_environment_variable_binding(name: str) -> dict[str, Any]:
    """Record one environment variable verbatim without interpreting it."""

    explicitly_set = name in os.environ
    return {
        "name": name,
        "status": "explicitly_set" if explicitly_set else "unset",
        "explicitly_set": explicitly_set,
        "value": os.environ.get(name) if explicitly_set else None,
    }


def capture_fastrtps_default_profiles_file_binding() -> dict[str, Any]:
    """Bind an explicitly selected Fast DDS profile as an immutable input."""

    binding = capture_environment_variable_binding(
        "FASTRTPS_DEFAULT_PROFILES_FILE"
    )
    result = {
        **binding,
        "absolute_path": None,
        "file_identity": None,
    }
    if not binding["explicitly_set"]:
        return result

    absolute_path = Path(str(binding["value"])).expanduser().absolute()
    if not absolute_path.is_file():
        raise ContractError(
            "FASTRTPS_DEFAULT_PROFILES_FILE does not resolve to a regular "
            f"file: {absolute_path}"
        )
    result["absolute_path"] = str(absolute_path)
    result["file_identity"] = file_identity(absolute_path)
    return result


def finalize_fastrtps_default_profiles_file_binding(
    start: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-read an explicit Fast DDS profile and report identity drift."""

    result = {
        **dict(start),
        "end_file_identity": None,
        "unchanged_during_monitor": True,
    }
    if not bool(start.get("explicitly_set", False)):
        return result

    absolute_path = start.get("absolute_path")
    start_identity = start.get("file_identity")
    if not isinstance(absolute_path, str) or not isinstance(
        start_identity, Mapping
    ):
        raise ContractError(
            "Fast DDS profile start binding lacks path/file identity"
        )
    try:
        end_identity = file_identity(Path(absolute_path))
    except (OSError, RuntimeError) as error:
        result["finalization_error"] = str(error)
        result["unchanged_during_monitor"] = False
        return result

    identity_keys = ("resolved_path", "size_bytes", "mtime_ns", "sha256")
    result["end_file_identity"] = end_identity
    result["unchanged_during_monitor"] = all(
        start_identity.get(key) == end_identity.get(key)
        for key in identity_keys
    )
    return result


def capture_start_bindings(arguments: argparse.Namespace) -> dict[str, Any]:
    repository = arguments.repository.resolve(strict=True)
    script = Path(__file__).resolve(strict=True)
    map_identity = file_identity(arguments.map_path)
    stage_b_map_binding = validate_map_config_binding(
        arguments.stage_b_config, arguments.map_path
    )
    return {
        "parameters": {
            "run_label": arguments.run_label,
            "expected_exact_frames": arguments.expected_frames,
            "expected_source_frames": getattr(
                arguments, "expected_source_frames", None
            ),
            "replay_window": arguments.replay_window,
            "playback_rate": arguments.playback_rate,
            "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        },
        "runtime": {
            "rmw": capture_rmw_runtime_binding(),
            "fastrtps_builtin_transports": (
                capture_environment_variable_binding(
                    "FASTDDS_BUILTIN_TRANSPORTS"
                )
            ),
            "fastrtps_default_profiles_file": (
                capture_fastrtps_default_profiles_file_binding()
            ),
        },
        "repository_start": git_snapshot(repository),
        "monitor": file_identity(script),
        "inputs": {
            "raw_bag": dataset_artifact_identity(arguments.raw_bag),
            "decoded_bag": dataset_artifact_identity(arguments.decoded_bag),
        },
        "configs": {
            "segmentation": file_identity(arguments.segmentation_config),
            "stage_b": file_identity(arguments.stage_b_config),
            "stage_c": file_identity(arguments.stage_c_config),
        },
        "map": map_identity,
        "stage_b_config_map_binding": stage_b_map_binding,
        "composed_shared_libraries": {
            "segmentation_component": file_identity(
                arguments.segmentation_component_so
            ),
            "vehicle_detection_component": file_identity(
                arguments.vehicle_detection_component_so
            ),
            "target_tracking_component": file_identity(
                arguments.target_tracking_component_so
            ),
        },
    }


def finalize_bindings(
    arguments: argparse.Namespace, start: Mapping[str, Any]
) -> dict[str, Any]:
    end_hashes = {
        "monitor_sha256": sha256_file(Path(__file__).resolve()),
        "segmentation_config_sha256": sha256_file(
            arguments.segmentation_config.resolve()
        ),
        "stage_b_config_sha256": sha256_file(arguments.stage_b_config.resolve()),
        "stage_c_config_sha256": sha256_file(arguments.stage_c_config.resolve()),
        "map_sha256": sha256_file(arguments.map_path.resolve()),
        "segmentation_component_sha256": sha256_file(
            arguments.segmentation_component_so.resolve()
        ),
        "vehicle_detection_component_sha256": sha256_file(
            arguments.vehicle_detection_component_so.resolve()
        ),
        "target_tracking_component_sha256": sha256_file(
            arguments.target_tracking_component_so.resolve()
        ),
    }
    expected = {
        "monitor_sha256": start["monitor"]["sha256"],
        "segmentation_config_sha256": start["configs"]["segmentation"]["sha256"],
        "stage_b_config_sha256": start["configs"]["stage_b"]["sha256"],
        "stage_c_config_sha256": start["configs"]["stage_c"]["sha256"],
        "map_sha256": start["map"]["sha256"],
        "segmentation_component_sha256": start["composed_shared_libraries"]["segmentation_component"]["sha256"],
        "vehicle_detection_component_sha256": start["composed_shared_libraries"]["vehicle_detection_component"]["sha256"],
        "target_tracking_component_sha256": start["composed_shared_libraries"]["target_tracking_component"]["sha256"],
    }
    raw_end = dataset_artifact_identity(arguments.raw_bag)
    decoded_end = dataset_artifact_identity(arguments.decoded_bag)
    runtime = dict(start["runtime"])
    finalized_profiles = finalize_fastrtps_default_profiles_file_binding(
        runtime["fastrtps_default_profiles_file"]
    )
    runtime["fastrtps_default_profiles_file"] = finalized_profiles
    return {
        **dict(start),
        "runtime": runtime,
        "repository_end": git_snapshot(arguments.repository.resolve()),
        "end_hashes": end_hashes,
        "runtime_files_unchanged_during_monitor": (
            end_hashes == expected
            and finalized_profiles["unchanged_during_monitor"]
        ),
        "raw_bag_inventory_unchanged": raw_end == start["inputs"]["raw_bag"],
        "decoded_bag_inventory_unchanged": (
            decoded_end == start["inputs"]["decoded_bag"]
        ),
    }


def run_ros_monitor(
    arguments: argparse.Namespace,
    accumulator: EvidenceAccumulator,
) -> tuple[dict[str, Any], BaseException | None]:
    try:
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseArray
        from race_msgs.msg import TrackedObjectArray
        from rclpy.executors import ExternalShutdownException
        from rclpy.node import Node
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSHistoryPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Float64
        from visualization_msgs.msg import MarkerArray
    except ImportError as error:
        raise ContractError(
            "ROS 2/race_msgs imports unavailable; source Jazzy and race_common"
        ) from error

    message_types = {
        "diagnostic": DiagnosticArray,
        "latency": Float64,
        "stage_b_cloud": PointCloud2,
        "stage_c_confirmed_cloud": PointCloud2,
        "stage_c_all_cloud": PointCloud2,
        "marker_array": MarkerArray,
        "pose_array": PoseArray,
    }
    reliable = QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1000,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
    )
    best_effort = QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1000,
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
    )
    callback_failure: list[BaseException] = []

    class MonitorNode(Node):
        def __init__(self) -> None:
            super().__init__("lidar_detection_full_live_evidence_monitor")
            # ``Node.subscriptions`` is a read-only rclpy introspection
            # property.  Keep strong references under a private name so the
            # subscriptions remain alive without shadowing that property.
            self._evidence_subscriptions = []
            for topic, kind in CORE_TOPIC_KINDS.items():
                self._evidence_subscriptions.append(
                    self.create_subscription(
                        message_types[kind],
                        topic,
                        self.make_core_callback(topic),
                        reliable,
                    )
                )
            self._evidence_subscriptions.append(
                self.create_subscription(
                    TrackedObjectArray,
                    GT_TOPIC,
                    self.observe_gt,
                    best_effort,
                )
            )
            self.timer = self.create_timer(10.0, self.progress)

        def make_core_callback(self, topic: str):
            # rclpy accepts exactly one- or two-argument subscription callbacks.
            # Use a closure factory instead of a defaulted third lambda argument
            # so callback signature inspection is unambiguous on Jazzy.
            def callback(message: Any, message_info: Mapping[str, Any]) -> None:
                self.observe_core(topic, message, message_info)

            return callback

        def observe_core(
            self, topic: str, message: Any, message_info: Mapping[str, Any]
        ) -> None:
            callback_entry_monotonic_ns, callback_entry_wall_time_ns = (
                time.monotonic_ns(), time.time_ns()
            )
            try:
                accumulator.observe_core(
                    topic,
                    message,
                    callback_entry_monotonic_ns=callback_entry_monotonic_ns,
                    callback_entry_wall_time_ns=callback_entry_wall_time_ns,
                    message_info=message_info,
                )
            except BaseException as error:
                accumulator.record_contract_error(topic, error)
                callback_failure.append(error)
                self.get_logger().error(f"monitor contract failure: {error}")
                raise

        def observe_gt(
            self, message: Any, message_info: Mapping[str, Any]
        ) -> None:
            callback_entry_monotonic_ns, callback_entry_wall_time_ns = (
                time.monotonic_ns(), time.time_ns()
            )
            try:
                accumulator.observe_gt(
                    message,
                    callback_entry_monotonic_ns=callback_entry_monotonic_ns,
                    callback_entry_wall_time_ns=callback_entry_wall_time_ns,
                    message_info=message_info,
                )
            except BaseException as error:
                accumulator.record_contract_error(GT_TOPIC, error)
                callback_failure.append(error)
                self.get_logger().error(f"GT monitor contract failure: {error}")
                raise

        def progress(self) -> None:
            observed = accumulator.counts[STAMP_REFERENCE_TOPIC]
            print(
                json.dumps(
                    {
                        "monitor": arguments.run_label,
                        "vehicle_detection_frames": observed,
                        "expected_frames": arguments.expected_frames,
                        "progress": observed / arguments.expected_frames,
                        "contract_errors": len(accumulator.contract_errors),
                        "diagnostic_max": {
                            topic: max(accumulator.diagnostic_histograms[topic], default=0)
                            for topic in DIAGNOSTIC_TOPICS
                        },
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    rclpy.init(args=[])
    node = MonitorNode()
    termination: dict[str, Any] = {"reason": None, "keyboard_interrupt": False}
    failure: BaseException | None = None
    try:
        rclpy.spin(node)
        termination["reason"] = "rclpy_spin_returned"
    except KeyboardInterrupt:
        termination["reason"] = "SIGINT"
        termination["keyboard_interrupt"] = True
    except ExternalShutdownException:
        termination["reason"] = "external_shutdown"
    except BaseException as error:
        termination["reason"] = "monitor_exception"
        termination["exception_type"] = type(error).__name__
        termination["exception_message"] = str(error)
        failure = error
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if failure is None and callback_failure:
        failure = callback_failure[0]
    return termination, failure


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        validate_arguments(arguments)
        bindings_start = capture_start_bindings(arguments)
    except Exception as error:
        print(f"full-live monitor preflight failed: {error}", file=sys.stderr)
        return 2

    accumulator = EvidenceAccumulator(
        run_label=arguments.run_label,
        expected_frames=arguments.expected_frames,
        expected_source_frames=arguments.expected_source_frames,
        semantic_gap_threshold_ms=arguments.semantic_gap_threshold_ms,
        association_gate_m=arguments.association_gate_m,
        maximum_gt_side_gap_s=arguments.maximum_gt_side_gap_s,
        maximum_stage_b_measurement_gt_side_gap_s=(
            arguments.maximum_stage_b_measurement_gt_side_gap_s
        ),
        gt_target_id=arguments.gt_target_id,
        gt_source=arguments.gt_source,
    )
    termination: dict[str, Any]
    failure: BaseException | None
    try:
        termination, failure = run_ros_monitor(arguments, accumulator)
    except BaseException as error:
        termination = {
            "reason": "monitor_startup_exception",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        }
        failure = error

    try:
        bindings = finalize_bindings(arguments, bindings_start)
        report = accumulator.report(bindings=bindings, termination=termination)
        if not bindings["runtime_files_unchanged_during_monitor"]:
            report["completion_checks"]["runtime_files_unchanged"] = False
            report["strict_complete_online_evidence"] = False
            report["source_limited_complete_online_evidence"] = False
            report["source_limited_completion"]["complete"] = False
            report["accepted_complete_online_evidence"] = False
            report["completion_classification"] = "INCOMPLETE"
            report["execution_status"] = "INCOMPLETE"
        else:
            report["completion_checks"]["runtime_files_unchanged"] = True
        report["completion_checks"]["monitor_runtime_failure_absent"] = (
            failure is None
        )
        if failure is not None:
            report["strict_complete_online_evidence"] = False
            report["source_limited_complete_online_evidence"] = False
            report["source_limited_completion"]["complete"] = False
            report["source_limited_completion"]["blocking_reasons"].append(
                "monitor runtime failure: " + repr(failure)
            )
            report["accepted_complete_online_evidence"] = False
            report["completion_classification"] = "INCOMPLETE"
            report["execution_status"] = "INCOMPLETE"
        atomic_write_json(arguments.output, report)
    except BaseException as error:
        print(f"full-live monitor could not write evidence: {error}", file=sys.stderr)
        return 3

    summary = {
        "output": str(arguments.output.resolve()),
        "execution_status": report["execution_status"],
        "accepted_complete_online_evidence": report[
            "accepted_complete_online_evidence"
        ],
        "vehicle_detection_frames": report["topics"][STAMP_REFERENCE_TOPIC][
            "count"
        ],
        "expected_frames": arguments.expected_frames,
        "result_bag_created": False,
    }
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if report["accepted_complete_online_evidence"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
