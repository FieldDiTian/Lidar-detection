#!/usr/bin/env python3
"""Audit the durable planar Stage-B detection and marker wire contract.

The audit reads every message from the two published visualization topics in an
existing MCAP bag.  It does not inspect source code, rerun detection, or infer
3D boxes.  The checks are deliberately byte/message level:

* every detection cloud has the explicitly selected exact legacy 80-byte or
  scan-end 84-byte schema and ``base_link`` frame;
* every published detection has exactly zero Z and the fixed vehicle L/W;
* scan-end detections carry a finite, causal measurement-time offset;
* every marker array starts by clearing the previous frame and contains one
  planar ``LINE_STRIP`` plus one planar ``ARROW`` per detection;
* no marker in the bag has type ``CUBE``.
* every detection has one finite, unit-quaternion planar pose in ``map``.

The resulting JSON is suitable for preserving alongside a formal replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from build_stage_b_result_manifest import load_canonical_result_binding


DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
MARKER_TOPIC = "/lidar_detection/vehicle_detection_markers"
MAP_POSE_TOPIC = "/lidar_detection/vehicle_detection_map_poses"
POINTCLOUD_TYPE = "sensor_msgs/msg/PointCloud2"
MARKER_ARRAY_TYPE = "visualization_msgs/msg/MarkerArray"
POSE_ARRAY_TYPE = "geometry_msgs/msg/PoseArray"

FLOAT32 = 7
UINT32 = 6
INT32 = 5

MARKER_ARROW = 0
MARKER_CUBE = 1
MARKER_LINE_STRIP = 4
MARKER_ADD = 0
MARKER_DELETEALL = 3

LEGACY_TEMPORAL_CONTRACT = "legacy-header"
SCAN_END_TEMPORAL_CONTRACT = "scan-end-offset-v1"
TEMPORAL_CONTRACTS = (
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
)
SCAN_END_MAXIMUM_PAST_OFFSET_S = 0.12
SCAN_END_FUTURE_TOLERANCE_S = 1.0e-9

LEGACY_DETECTION_POINT_STEP = 80
SCAN_END_DETECTION_POINT_STEP = 84
LEGACY_DETECTION_FIELDS = (
    ("x", 0, FLOAT32, 1),
    ("y", 4, FLOAT32, 1),
    ("z", 8, FLOAT32, 1),
    ("yaw", 12, FLOAT32, 1),
    ("length", 16, FLOAT32, 1),
    ("width", 20, FLOAT32, 1),
    ("map_x", 24, FLOAT32, 1),
    ("map_y", 28, FLOAT32, 1),
    ("map_yaw", 32, FLOAT32, 1),
    ("heading_source", 36, UINT32, 1),
    ("cluster_label", 40, INT32, 1),
    ("point_count", 44, UINT32, 1),
    ("reference_inliers", 48, UINT32, 1),
    ("variance_inliers", 52, UINT32, 1),
    ("variance_score", 56, FLOAT32, 1),
    ("observed_length", 60, FLOAT32, 1),
    ("observed_width", 64, FLOAT32, 1),
    ("map_support_distance", 68, FLOAT32, 1),
    ("track_lateral", 72, FLOAT32, 1),
    ("track_half_width", 76, FLOAT32, 1),
)
SCAN_END_DETECTION_FIELDS = (
    *LEGACY_DETECTION_FIELDS,
    ("measurement_time_offset_s", 80, FLOAT32, 1),
)

# Backward-compatible names retain the legacy wire meaning. Selection is never
# inferred from these aliases or from an observed point_step.
DETECTION_POINT_STEP = LEGACY_DETECTION_POINT_STEP
DETECTION_FIELDS = LEGACY_DETECTION_FIELDS


@dataclass(frozen=True)
class WireConfig:
    expected_frames: int = 960
    frame_id: str = "base_link"
    map_frame_id: str = "map"
    vehicle_length_m: float = 4.8666334
    vehicle_width_m: float = 2.0241857
    float_tolerance: float = 1.0e-6
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT

    def validate(self) -> None:
        _validate_temporal_contract(self.temporal_contract)
        if self.expected_frames <= 0:
            raise ValueError("expected_frames must be positive")
        if not self.frame_id:
            raise ValueError("frame_id must not be empty")
        if not self.map_frame_id:
            raise ValueError("map_frame_id must not be empty")
        for name, value in (
            ("vehicle_length_m", self.vehicle_length_m),
            ("vehicle_width_m", self.vehicle_width_m),
            ("float_tolerance", self.float_tolerance),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass
class FailureBook:
    counts: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )
    maximum_examples_per_code: int = 5

    def add(self, code: str, detail: str) -> None:
        self.counts[code] += 1
        if len(self.examples[code]) < self.maximum_examples_per_code:
            self.examples[code].append(str(detail))

    def as_list(self) -> list[dict[str, Any]]:
        return [
            {
                "code": code,
                "count": int(self.counts[code]),
                "examples": list(self.examples[code]),
            }
            for code in sorted(self.counts)
        ]


@dataclass
class WireAuditState:
    failures: FailureBook = field(default_factory=FailureBook)
    detection_frames: int = 0
    detection_points: int = 0
    empty_detection_frames: int = 0
    detection_frame_ids: Counter[str] = field(default_factory=Counter)
    detection_point_steps: Counter[int] = field(default_factory=Counter)
    detection_stamps: Counter[int] = field(default_factory=Counter)
    detection_points_by_stamp: dict[int, int] = field(default_factory=dict)
    observed_lengths: Counter[float] = field(default_factory=Counter)
    observed_widths: Counter[float] = field(default_factory=Counter)
    maximum_absolute_detection_z_m: float = 0.0
    minimum_measurement_time_offset_s: float | None = None
    maximum_measurement_time_offset_s: float | None = None

    marker_frames: int = 0
    marker_messages: int = 0
    marker_frame_ids: Counter[str] = field(default_factory=Counter)
    marker_stamps: Counter[int] = field(default_factory=Counter)
    marker_counts_by_stamp: dict[int, dict[str, int]] = field(
        default_factory=dict
    )
    deleteall_markers: int = 0
    line_strip_markers: int = 0
    arrow_markers: int = 0
    cube_markers: int = 0
    other_markers: int = 0
    maximum_absolute_marker_z_m: float = 0.0

    map_pose_frames: int = 0
    map_poses: int = 0
    empty_map_pose_frames: int = 0
    map_pose_frame_ids: Counter[str] = field(default_factory=Counter)
    map_pose_stamps: Counter[int] = field(default_factory=Counter)
    map_pose_counts_by_stamp: dict[int, int] = field(default_factory=dict)
    maximum_absolute_map_pose_z_m: float = 0.0
    maximum_absolute_map_pose_qx_qy: float = 0.0
    maximum_map_pose_quaternion_norm_error: float = 0.0


def stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _close(first: float, second: float, tolerance: float) -> bool:
    return (
        math.isfinite(first)
        and math.isfinite(second)
        and abs(first - second) <= tolerance
    )


def _field_contract(message: Any) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(
        (
            str(item.name),
            int(item.offset),
            int(item.datatype),
            int(item.count),
        )
        for item in message.fields
    )


def _validate_temporal_contract(value: str) -> str:
    contract = str(value)
    if contract not in TEMPORAL_CONTRACTS:
        raise ValueError(
            f"unsupported Stage B temporal contract {contract!r}"
        )
    return contract


def _detection_wire_contract(
    temporal_contract: str,
) -> tuple[int, tuple[tuple[str, int, int, int], ...]]:
    contract = _validate_temporal_contract(temporal_contract)
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        return SCAN_END_DETECTION_POINT_STEP, SCAN_END_DETECTION_FIELDS
    return LEGACY_DETECTION_POINT_STEP, LEGACY_DETECTION_FIELDS


def validate_detection_cloud(
    cloud: Any,
    config: WireConfig,
    state: WireAuditState,
    *,
    sequence: int,
) -> None:
    """Validate one detection PointCloud2 and update aggregate evidence."""

    contract = _validate_temporal_contract(config.temporal_contract)
    expected_point_step, expected_fields = _detection_wire_contract(contract)
    state.detection_frames += 1
    frame_id = str(cloud.header.frame_id)
    semantic_stamp = stamp_ns(cloud.header.stamp)
    state.detection_frame_ids[frame_id] += 1
    state.detection_stamps[semantic_stamp] += 1
    if state.detection_stamps[semantic_stamp] > 1:
        state.failures.add(
            "duplicate_detection_header_stamp",
            f"sequence={sequence} stamp_ns={semantic_stamp}",
        )
    if frame_id != config.frame_id:
        state.failures.add(
            "detection_frame_id",
            f"sequence={sequence} value={frame_id!r}",
        )

    point_step = int(cloud.point_step)
    width = int(cloud.width)
    height = int(cloud.height)
    row_step = int(cloud.row_step)
    point_count = width * height
    state.detection_point_steps[point_step] += 1
    state.detection_points += point_count
    if point_count == 0:
        state.empty_detection_frames += 1
    if height != 1:
        state.failures.add(
            "detection_height",
            f"sequence={sequence} value={height}",
        )
    if bool(cloud.is_bigendian):
        state.failures.add(
            "detection_big_endian", f"sequence={sequence}"
        )
    if not bool(cloud.is_dense):
        state.failures.add(
            "detection_not_dense", f"sequence={sequence}"
        )
    if point_step != expected_point_step:
        state.failures.add(
            "detection_point_step",
            (
                f"sequence={sequence} value={point_step} "
                f"expected={expected_point_step} contract={contract}"
            ),
        )
    if row_step != point_step * width:
        state.failures.add(
            "detection_row_step",
            (
                f"sequence={sequence} row_step={row_step} "
                f"expected={point_step * width}"
            ),
        )
    expected_bytes = row_step * height
    if len(cloud.data) != expected_bytes:
        state.failures.add(
            "detection_data_size",
            (
                f"sequence={sequence} bytes={len(cloud.data)} "
                f"expected={expected_bytes}"
            ),
        )

    actual_fields = _field_contract(cloud)
    if actual_fields != expected_fields:
        state.failures.add(
            "detection_field_schema",
            (
                f"sequence={sequence} value={actual_fields!r} "
                f"expected={expected_fields!r} contract={contract}"
            ),
        )

    if semantic_stamp not in state.detection_points_by_stamp:
        state.detection_points_by_stamp[semantic_stamp] = point_count

    storage_valid = (
        height == 1
        and point_step == expected_point_step
        and row_step == point_step * width
        and len(cloud.data) == expected_bytes
        and actual_fields == expected_fields
        and not bool(cloud.is_bigendian)
        and bool(cloud.is_dense)
    )
    if not storage_valid or point_count == 0:
        return

    names = ["x", "y", "z", "length", "width"]
    offsets = [0, 4, 8, 16, 20]
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        names.append("measurement_time_offset_s")
        offsets.append(80)
    dtype = np.dtype(
        {
            "names": names,
            "formats": ["<f4"] * len(names),
            "offsets": offsets,
            "itemsize": expected_point_step,
        }
    )
    points = np.frombuffer(cloud.data, dtype=dtype, count=point_count)
    finite = np.column_stack(
        [points[name] for name in ("x", "y", "z", "length", "width")]
    )
    if not np.isfinite(finite).all():
        count = int(np.count_nonzero(~np.isfinite(finite).all(axis=1)))
        state.failures.add(
            "detection_non_finite_geometry",
            f"sequence={sequence} points={count}",
        )

    z = np.asarray(points["z"], dtype=np.float64)
    if len(z):
        state.maximum_absolute_detection_z_m = max(
            state.maximum_absolute_detection_z_m,
            float(np.nanmax(np.abs(z))),
        )
    nonzero_z = int(np.count_nonzero(z != 0.0))
    if nonzero_z:
        state.failures.add(
            "detection_nonzero_z",
            f"sequence={sequence} points={nonzero_z}",
        )

    expected_length = np.float32(config.vehicle_length_m)
    expected_width = np.float32(config.vehicle_width_m)
    lengths = np.asarray(points["length"], dtype=np.float32)
    widths = np.asarray(points["width"], dtype=np.float32)
    wrong_length = int(np.count_nonzero(lengths != expected_length))
    wrong_width = int(np.count_nonzero(widths != expected_width))
    if wrong_length:
        state.failures.add(
            "detection_nonfixed_length",
            f"sequence={sequence} points={wrong_length}",
        )
    if wrong_width:
        state.failures.add(
            "detection_nonfixed_width",
            f"sequence={sequence} points={wrong_width}",
        )
    for value, count in zip(*np.unique(lengths, return_counts=True)):
        state.observed_lengths[float(value)] += int(count)
    for value, count in zip(*np.unique(widths, return_counts=True)):
        state.observed_widths[float(value)] += int(count)

    if contract == SCAN_END_TEMPORAL_CONTRACT:
        measurement_offsets = np.asarray(
            points["measurement_time_offset_s"], dtype=np.float64
        )
        finite_offsets = measurement_offsets[
            np.isfinite(measurement_offsets)
        ]
        if len(finite_offsets):
            minimum = float(np.min(finite_offsets))
            maximum = float(np.max(finite_offsets))
            state.minimum_measurement_time_offset_s = (
                minimum
                if state.minimum_measurement_time_offset_s is None
                else min(state.minimum_measurement_time_offset_s, minimum)
            )
            state.maximum_measurement_time_offset_s = (
                maximum
                if state.maximum_measurement_time_offset_s is None
                else max(state.maximum_measurement_time_offset_s, maximum)
            )
        non_finite = int(
            np.count_nonzero(~np.isfinite(measurement_offsets))
        )
        if non_finite:
            state.failures.add(
                "detection_measurement_time_offset_non_finite",
                f"sequence={sequence} points={non_finite}",
            )
        future = int(
            np.count_nonzero(
                measurement_offsets > SCAN_END_FUTURE_TOLERANCE_S
            )
        )
        if future:
            state.failures.add(
                "detection_measurement_time_offset_future",
                f"sequence={sequence} points={future}",
            )
        too_old = int(
            np.count_nonzero(
                measurement_offsets
                < -SCAN_END_MAXIMUM_PAST_OFFSET_S
                - SCAN_END_FUTURE_TOLERANCE_S
            )
        )
        if too_old:
            state.failures.add(
                "detection_measurement_time_offset_too_old",
                f"sequence={sequence} points={too_old}",
            )


def _finite_planar_position(position: Any) -> bool:
    return all(
        math.isfinite(float(value))
        for value in (position.x, position.y, position.z)
    )


def validate_marker_array(
    marker_array: Any,
    config: WireConfig,
    state: WireAuditState,
    *,
    sequence: int,
) -> None:
    """Validate one marker array and update aggregate evidence."""

    state.marker_frames += 1
    markers = list(marker_array.markers)
    state.marker_messages += len(markers)
    if not markers:
        state.failures.add(
            "empty_marker_array", f"sequence={sequence}"
        )
        return

    semantic_stamp = stamp_ns(markers[0].header.stamp)
    state.marker_stamps[semantic_stamp] += 1
    if state.marker_stamps[semantic_stamp] > 1:
        state.failures.add(
            "duplicate_marker_header_stamp",
            f"sequence={sequence} stamp_ns={semantic_stamp}",
        )

    counts = {"deleteall": 0, "line_strip": 0, "arrow": 0, "total": len(markers)}
    line_ids: set[int] = set()
    arrow_ids: set[int] = set()
    if int(markers[0].action) != MARKER_DELETEALL:
        state.failures.add(
            "marker_first_not_deleteall",
            f"sequence={sequence} action={int(markers[0].action)}",
        )

    for index, marker in enumerate(markers):
        frame_id = str(marker.header.frame_id)
        marker_stamp = stamp_ns(marker.header.stamp)
        marker_type = int(marker.type)
        action = int(marker.action)
        state.marker_frame_ids[frame_id] += 1
        if frame_id != config.frame_id:
            state.failures.add(
                "marker_frame_id",
                (
                    f"sequence={sequence} marker={index} "
                    f"value={frame_id!r}"
                ),
            )
        if marker_stamp != semantic_stamp:
            state.failures.add(
                "marker_mixed_header_stamps",
                (
                    f"sequence={sequence} marker={index} "
                    f"value={marker_stamp} expected={semantic_stamp}"
                ),
            )
        if marker_type == MARKER_CUBE:
            state.cube_markers += 1
            state.failures.add(
                "marker_cube_present",
                f"sequence={sequence} marker={index}",
            )

        position = marker.pose.position
        if not _finite_planar_position(position):
            state.failures.add(
                "marker_non_finite_position",
                f"sequence={sequence} marker={index}",
            )
        elif math.isfinite(float(position.z)):
            state.maximum_absolute_marker_z_m = max(
                state.maximum_absolute_marker_z_m, abs(float(position.z))
            )
            if float(position.z) != 0.0:
                state.failures.add(
                    "marker_nonzero_pose_z",
                    (
                        f"sequence={sequence} marker={index} "
                        f"value={float(position.z)}"
                    ),
                )

        if action == MARKER_DELETEALL:
            counts["deleteall"] += 1
            state.deleteall_markers += 1
            if index != 0:
                state.failures.add(
                    "marker_deleteall_not_first",
                    f"sequence={sequence} marker={index}",
                )
            continue
        if action != MARKER_ADD:
            state.other_markers += 1
            state.failures.add(
                "marker_unsupported_action",
                (
                    f"sequence={sequence} marker={index} "
                    f"action={action}"
                ),
            )
            continue

        if marker_type == MARKER_LINE_STRIP:
            counts["line_strip"] += 1
            state.line_strip_markers += 1
            marker_id = int(marker.id)
            if marker_id in line_ids:
                state.failures.add(
                    "marker_duplicate_line_id",
                    f"sequence={sequence} id={marker_id}",
                )
            line_ids.add(marker_id)
            if str(marker.ns) != "stage_b_fixed_2d_box":
                state.failures.add(
                    "marker_line_namespace",
                    (
                        f"sequence={sequence} marker={index} "
                        f"value={marker.ns!r}"
                    ),
                )
            points = list(marker.points)
            if len(points) != 5:
                state.failures.add(
                    "marker_line_point_count",
                    (
                        f"sequence={sequence} marker={index} "
                        f"value={len(points)}"
                    ),
                )
                continue
            point_values = [
                (float(point.x), float(point.y), float(point.z))
                for point in points
            ]
            if not all(
                math.isfinite(value)
                for point in point_values
                for value in point
            ):
                state.failures.add(
                    "marker_line_non_finite_point",
                    f"sequence={sequence} marker={index}",
                )
                continue
            maximum_z = max(abs(point[2]) for point in point_values)
            state.maximum_absolute_marker_z_m = max(
                state.maximum_absolute_marker_z_m, maximum_z
            )
            if any(point[2] != 0.0 for point in point_values):
                state.failures.add(
                    "marker_line_nonzero_z",
                    (
                        f"sequence={sequence} marker={index} "
                        f"maximum_abs_z={maximum_z}"
                    ),
                )
            if point_values[0] != point_values[-1]:
                state.failures.add(
                    "marker_line_not_closed",
                    f"sequence={sequence} marker={index}",
                )
            edge_lengths = sorted(
                math.hypot(
                    point_values[edge + 1][0] - point_values[edge][0],
                    point_values[edge + 1][1] - point_values[edge][1],
                )
                for edge in range(4)
            )
            expected_edges = sorted(
                [
                    config.vehicle_length_m,
                    config.vehicle_length_m,
                    config.vehicle_width_m,
                    config.vehicle_width_m,
                ]
            )
            if not all(
                _close(actual, expected, config.float_tolerance)
                for actual, expected in zip(edge_lengths, expected_edges)
            ):
                state.failures.add(
                    "marker_line_nonfixed_dimensions",
                    (
                        f"sequence={sequence} marker={index} "
                        f"edges={edge_lengths}"
                    ),
                )
            continue

        if marker_type == MARKER_ARROW:
            counts["arrow"] += 1
            state.arrow_markers += 1
            marker_id = int(marker.id)
            if marker_id in arrow_ids:
                state.failures.add(
                    "marker_duplicate_arrow_id",
                    f"sequence={sequence} id={marker_id}",
                )
            arrow_ids.add(marker_id)
            if str(marker.ns) != "stage_b_heading":
                state.failures.add(
                    "marker_arrow_namespace",
                    (
                        f"sequence={sequence} marker={index} "
                        f"value={marker.ns!r}"
                    ),
                )
            orientation = marker.pose.orientation
            quaternion = tuple(
                float(value)
                for value in (
                    orientation.x,
                    orientation.y,
                    orientation.z,
                    orientation.w,
                )
            )
            if not all(math.isfinite(value) for value in quaternion):
                state.failures.add(
                    "marker_arrow_non_finite_orientation",
                    f"sequence={sequence} marker={index}",
                )
            else:
                norm = math.sqrt(sum(value * value for value in quaternion))
                if (
                    quaternion[0] != 0.0
                    or quaternion[1] != 0.0
                    or not _close(norm, 1.0, config.float_tolerance)
                ):
                    state.failures.add(
                        "marker_arrow_nonplanar_orientation",
                        (
                            f"sequence={sequence} marker={index} "
                            f"quaternion={quaternion}"
                        ),
                    )
            if not _close(
                float(marker.scale.x),
                0.5 * config.vehicle_length_m,
                config.float_tolerance,
            ):
                state.failures.add(
                    "marker_arrow_nonfixed_length",
                    (
                        f"sequence={sequence} marker={index} "
                        f"value={float(marker.scale.x)}"
                    ),
                )
            continue

        state.other_markers += 1
        state.failures.add(
            "marker_unsupported_type",
            (
                f"sequence={sequence} marker={index} "
                f"type={marker_type}"
            ),
        )

    if counts["deleteall"] != 1:
        state.failures.add(
            "marker_deleteall_count",
            f"sequence={sequence} value={counts['deleteall']}",
        )
    if line_ids != arrow_ids:
        state.failures.add(
            "marker_line_arrow_id_mismatch",
            (
                f"sequence={sequence} line={sorted(line_ids)} "
                f"arrow={sorted(arrow_ids)}"
            ),
        )
    if semantic_stamp not in state.marker_counts_by_stamp:
        state.marker_counts_by_stamp[semantic_stamp] = counts


def validate_map_pose_array(
    pose_array: Any,
    config: WireConfig,
    state: WireAuditState,
    *,
    sequence: int,
) -> None:
    """Validate one map-frame planar PoseArray."""

    state.map_pose_frames += 1
    frame_id = str(pose_array.header.frame_id)
    semantic_stamp = stamp_ns(pose_array.header.stamp)
    poses = list(pose_array.poses)
    state.map_poses += len(poses)
    if not poses:
        state.empty_map_pose_frames += 1
    state.map_pose_frame_ids[frame_id] += 1
    state.map_pose_stamps[semantic_stamp] += 1
    if state.map_pose_stamps[semantic_stamp] > 1:
        state.failures.add(
            "duplicate_map_pose_header_stamp",
            f"sequence={sequence} stamp_ns={semantic_stamp}",
        )
    if frame_id != config.map_frame_id:
        state.failures.add(
            "map_pose_frame_id",
            f"sequence={sequence} value={frame_id!r}",
        )
    if semantic_stamp not in state.map_pose_counts_by_stamp:
        state.map_pose_counts_by_stamp[semantic_stamp] = len(poses)

    for index, pose in enumerate(poses):
        position = tuple(
            float(value)
            for value in (
                pose.position.x,
                pose.position.y,
                pose.position.z,
            )
        )
        if not all(math.isfinite(value) for value in position):
            state.failures.add(
                "map_pose_non_finite_position",
                f"sequence={sequence} pose={index} value={position}",
            )
        else:
            state.maximum_absolute_map_pose_z_m = max(
                state.maximum_absolute_map_pose_z_m, abs(position[2])
            )
            if position[2] != 0.0:
                state.failures.add(
                    "map_pose_nonzero_z",
                    (
                        f"sequence={sequence} pose={index} "
                        f"value={position[2]}"
                    ),
                )

        orientation = tuple(
            float(value)
            for value in (
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            )
        )
        if not all(math.isfinite(value) for value in orientation):
            state.failures.add(
                "map_pose_non_finite_orientation",
                f"sequence={sequence} pose={index} value={orientation}",
            )
            continue
        state.maximum_absolute_map_pose_qx_qy = max(
            state.maximum_absolute_map_pose_qx_qy,
            abs(orientation[0]),
            abs(orientation[1]),
        )
        if orientation[0] != 0.0 or orientation[1] != 0.0:
            state.failures.add(
                "map_pose_nonplanar_orientation",
                f"sequence={sequence} pose={index} value={orientation}",
            )
        norm = math.sqrt(sum(value * value for value in orientation))
        norm_error = abs(norm - 1.0)
        state.maximum_map_pose_quaternion_norm_error = max(
            state.maximum_map_pose_quaternion_norm_error, norm_error
        )
        if norm_error > config.float_tolerance:
            state.failures.add(
                "map_pose_nonunit_quaternion",
                (
                    f"sequence={sequence} pose={index} "
                    f"norm={norm} value={orientation}"
                ),
            )


def finalize_cross_topic_checks(
    config: WireConfig, state: WireAuditState
) -> None:
    if state.detection_frames != config.expected_frames:
        state.failures.add(
            "detection_frame_count",
            (
                f"value={state.detection_frames} "
                f"expected={config.expected_frames}"
            ),
        )
    if state.marker_frames != config.expected_frames:
        state.failures.add(
            "marker_frame_count",
            f"value={state.marker_frames} expected={config.expected_frames}",
        )
    if state.map_pose_frames != config.expected_frames:
        state.failures.add(
            "map_pose_frame_count",
            (
                f"value={state.map_pose_frames} "
                f"expected={config.expected_frames}"
            ),
        )
    if len(state.detection_stamps) != config.expected_frames:
        state.failures.add(
            "detection_unique_stamp_count",
            (
                f"value={len(state.detection_stamps)} "
                f"expected={config.expected_frames}"
            ),
        )
    if len(state.marker_stamps) != config.expected_frames:
        state.failures.add(
            "marker_unique_stamp_count",
            (
                f"value={len(state.marker_stamps)} "
                f"expected={config.expected_frames}"
            ),
        )
    if len(state.map_pose_stamps) != config.expected_frames:
        state.failures.add(
            "map_pose_unique_stamp_count",
            (
                f"value={len(state.map_pose_stamps)} "
                f"expected={config.expected_frames}"
            ),
        )

    detection_stamps = set(state.detection_points_by_stamp)
    marker_stamps = set(state.marker_counts_by_stamp)
    map_pose_stamps = set(state.map_pose_counts_by_stamp)
    missing_marker = sorted(detection_stamps - marker_stamps)
    missing_detection = sorted(marker_stamps - detection_stamps)
    if missing_marker:
        state.failures.add(
            "marker_stamps_missing",
            f"count={len(missing_marker)} first={missing_marker[:5]}",
        )
    if missing_detection:
        state.failures.add(
            "detection_stamps_missing",
            f"count={len(missing_detection)} first={missing_detection[:5]}",
        )
    missing_map_pose = sorted(detection_stamps - map_pose_stamps)
    extra_map_pose = sorted(map_pose_stamps - detection_stamps)
    if missing_map_pose:
        state.failures.add(
            "map_pose_stamps_missing",
            f"count={len(missing_map_pose)} first={missing_map_pose[:5]}",
        )
    if extra_map_pose:
        state.failures.add(
            "detection_stamps_missing_for_map_pose",
            f"count={len(extra_map_pose)} first={extra_map_pose[:5]}",
        )

    for semantic_stamp in sorted(detection_stamps & marker_stamps):
        detections = state.detection_points_by_stamp[semantic_stamp]
        markers = state.marker_counts_by_stamp[semantic_stamp]
        expected_total = 1 + 2 * detections
        if (
            markers["deleteall"] != 1
            or markers["line_strip"] != detections
            or markers["arrow"] != detections
            or markers["total"] != expected_total
        ):
            state.failures.add(
                "marker_detection_cardinality",
                (
                    f"stamp_ns={semantic_stamp} detections={detections} "
                    f"markers={markers} expected_total={expected_total}"
                ),
            )
    for semantic_stamp in sorted(detection_stamps & map_pose_stamps):
        detections = state.detection_points_by_stamp[semantic_stamp]
        poses = state.map_pose_counts_by_stamp[semantic_stamp]
        if poses != detections:
            state.failures.add(
                "map_pose_detection_cardinality",
                (
                    f"stamp_ns={semantic_stamp} poses={poses} "
                    f"detections={detections}"
                ),
            )


def _counter_rows(counter: Mapping[Any, int]) -> list[dict[str, Any]]:
    return [
        {"value": value, "count": int(count)}
        for value, count in sorted(counter.items(), key=lambda item: item[0])
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(bag: Path) -> dict[str, Any]:
    bag = bag.resolve()
    files = sorted(
        path
        for path in bag.iterdir()
        if path.is_file() and (path.suffix == ".mcap" or path.name == "metadata.yaml")
    )
    return {
        "bag_uri": str(bag),
        "files": [
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
        ],
    }


def build_report(
    config: WireConfig,
    state: WireAuditState,
    *,
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    contract = _validate_temporal_contract(config.temporal_contract)
    detection_point_step, detection_fields = _detection_wire_contract(contract)
    failures = state.failures.as_list()
    return {
        "schema_version": 1,
        "audit": "stage_b_planar_wire_and_marker_contract",
        "accepted": not failures,
        "source": dict(source or {}),
        "temporal_contract": {
            "name": contract,
            "frame_header_reference": (
                "scan_end"
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else "legacy_header"
            ),
            "measurement_time_offset_field": (
                "measurement_time_offset_s"
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else None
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
        },
        "expected": {
            "frames_per_topic": config.expected_frames,
            "frame_id": config.frame_id,
            "map_frame_id": config.map_frame_id,
            "vehicle_length_m": config.vehicle_length_m,
            "vehicle_width_m": config.vehicle_width_m,
            "detection_point_step": detection_point_step,
            "detection_fields": [
                {
                    "name": name,
                    "offset": offset,
                    "datatype": datatype,
                    "count": count,
                }
                for name, offset, datatype, count in detection_fields
            ],
            "marker_semantics": [
                "DELETEALL",
                "ADD/LINE_STRIP",
                "ADD/ARROW",
            ],
            "forbidden_marker_type": "CUBE",
        },
        "topics": {
            "detections": {
                "topic": DETECTION_TOPIC,
                "type": POINTCLOUD_TYPE,
                "frames": state.detection_frames,
                "unique_header_stamps": len(state.detection_stamps),
                "points": state.detection_points,
                "empty_frames": state.empty_detection_frames,
                "frame_ids": _counter_rows(state.detection_frame_ids),
                "point_steps": _counter_rows(state.detection_point_steps),
                "observed_lengths_m": _counter_rows(
                    state.observed_lengths
                ),
                "observed_widths_m": _counter_rows(state.observed_widths),
                "maximum_absolute_z_m": (
                    state.maximum_absolute_detection_z_m
                ),
                "measurement_time_offset_s": {
                    "minimum": state.minimum_measurement_time_offset_s,
                    "maximum": state.maximum_measurement_time_offset_s,
                },
            },
            "markers": {
                "topic": MARKER_TOPIC,
                "type": MARKER_ARRAY_TYPE,
                "frames": state.marker_frames,
                "unique_header_stamps": len(state.marker_stamps),
                "marker_messages": state.marker_messages,
                "frame_ids": _counter_rows(state.marker_frame_ids),
                "deleteall": state.deleteall_markers,
                "line_strip_add": state.line_strip_markers,
                "arrow_add": state.arrow_markers,
                "cube_any_action": state.cube_markers,
                "other": state.other_markers,
                "maximum_absolute_geometry_z_m": (
                    state.maximum_absolute_marker_z_m
                ),
            },
            "map_poses": {
                "topic": MAP_POSE_TOPIC,
                "type": POSE_ARRAY_TYPE,
                "frames": state.map_pose_frames,
                "unique_header_stamps": len(state.map_pose_stamps),
                "poses": state.map_poses,
                "empty_frames": state.empty_map_pose_frames,
                "frame_ids": _counter_rows(state.map_pose_frame_ids),
                "maximum_absolute_z_m": (
                    state.maximum_absolute_map_pose_z_m
                ),
                "maximum_absolute_qx_qy": (
                    state.maximum_absolute_map_pose_qx_qy
                ),
                "maximum_quaternion_norm_error": (
                    state.maximum_map_pose_quaternion_norm_error
                ),
            },
        },
        "cross_topic": {
            "shared_unique_header_stamps": len(
                set(state.detection_points_by_stamp)
                & set(state.marker_counts_by_stamp)
            ),
            "detection_map_pose_shared_unique_header_stamps": len(
                set(state.detection_points_by_stamp)
                & set(state.map_pose_counts_by_stamp)
            ),
            "marker_contract": (
                "one DELETEALL plus one planar LINE_STRIP and one planar "
                "ARROW per detection at the same semantic header stamp"
            ),
            "map_pose_contract": (
                "one planar map-frame pose per detection at the same "
                "semantic header stamp"
            ),
        },
        "failures": failures,
    }


def _open_reader(uri: Path) -> tuple[Any, dict[str, str], Any, Any]:
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise RuntimeError(
            "ROS 2 Python modules are unavailable; source "
            "/opt/ros/jazzy/setup.bash before running this audit"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(uri), storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    return reader, topic_types, deserialize_message, get_message


def audit_bag(
    bag: Path,
    config: WireConfig,
    *,
    result_manifest: Path | None = None,
) -> dict[str, Any]:
    config.validate()
    bag = bag.resolve()
    state = WireAuditState()
    reader, topic_types, deserialize_message, get_message = _open_reader(bag)
    expected_types = {
        DETECTION_TOPIC: POINTCLOUD_TYPE,
        MARKER_TOPIC: MARKER_ARRAY_TYPE,
        MAP_POSE_TOPIC: POSE_ARRAY_TYPE,
    }
    classes: dict[str, Any] = {}
    for topic, expected_type in expected_types.items():
        actual_type = topic_types.get(topic)
        if actual_type != expected_type:
            state.failures.add(
                "topic_type",
                (
                    f"topic={topic} value={actual_type!r} "
                    f"expected={expected_type!r}"
                ),
            )
            continue
        classes[topic] = get_message(actual_type)

    if len(classes) == len(expected_types):
        import rosbag2_py

        reader.set_filter(
            rosbag2_py.StorageFilter(topics=list(expected_types))
        )
        detection_sequence = 0
        marker_sequence = 0
        while reader.has_next():
            topic, serialized, _ = reader.read_next()
            if topic == DETECTION_TOPIC:
                message = deserialize_message(serialized, classes[topic])
                validate_detection_cloud(
                    message,
                    config,
                    state,
                    sequence=detection_sequence,
                )
                detection_sequence += 1
            elif topic == MARKER_TOPIC:
                message = deserialize_message(serialized, classes[topic])
                validate_marker_array(
                    message,
                    config,
                    state,
                    sequence=marker_sequence,
                )
                marker_sequence += 1
            elif topic == MAP_POSE_TOPIC:
                message = deserialize_message(serialized, classes[topic])
                validate_map_pose_array(
                    message,
                    config,
                    state,
                    sequence=state.map_pose_frames,
                )

    finalize_cross_topic_checks(config, state)
    report = build_report(config, state, source=source_manifest(bag))
    if result_manifest is not None:
        report["result_binding"] = load_canonical_result_binding(
            result_manifest,
            result_bag=bag,
            semantic_stamps=sorted(state.detection_stamps),
        )
    return report


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="accepted canonical manifest for bag",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-frames", type=int, default=960)
    parser.add_argument(
        "--temporal-contract",
        choices=TEMPORAL_CONTRACTS,
        default=LEGACY_TEMPORAL_CONTRACT,
        help=(
            "legacy 80-byte detections or strict 84-byte scan-end "
            "detections with per-object measurement_time_offset_s"
        ),
    )
    parser.add_argument("--frame-id", default="base_link")
    parser.add_argument("--map-frame-id", default="map")
    parser.add_argument("--vehicle-length-m", type=float, default=4.8666334)
    parser.add_argument("--vehicle-width-m", type=float, default=2.0241857)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        report = audit_bag(
            arguments.bag,
            WireConfig(
                expected_frames=arguments.expected_frames,
                temporal_contract=arguments.temporal_contract,
                frame_id=arguments.frame_id,
                map_frame_id=arguments.map_frame_id,
                vehicle_length_m=arguments.vehicle_length_m,
                vehicle_width_m=arguments.vehicle_width_m,
            ),
            result_manifest=arguments.result_manifest,
        )
    except Exception as error:
        print(f"Stage B wire audit failed: {error}", file=sys.stderr)
        return 1

    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(payload, encoding="utf-8")
        print(arguments.output)
    return 0 if bool(report["accepted"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
