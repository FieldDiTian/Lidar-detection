#!/usr/bin/env python3
"""Audit the offline target-evidence lineage from visibility to Stage B.

This tool is deliberately an evaluator, not part of the online detector.  It
joins an existing Stage-A clustered cloud, the Stage-B detection cloud and its
false-positive-proxy evidence at the exact semantic header stamp.  Opponent
truth is used only here, offline, to answer the following progressively
narrower questions:

* was the target visible in the independent raw-return audit;
* did the Stage-A clustered cloud retain points in the capture-time target
  footprint;
* did at least ``N`` of those points share one Stage-A cluster label; and
* did Stage B emit a detection carrying that exact label?

Every clustered point is evaluated at ``header_stamp + relative_time_s``.
The target pose is interpolated at that capture time, while the already
deskewed Stage-A point remains in the scan-end ``base_link`` frame.  The ego
pose is therefore fixed at the cloud header.  Truth comes directly from the
raw Laguna information MCAP.  Any broad Cartesian association supplied to
``analyze_cloud_frame`` is an optional diagnostic only and can never become
the target-truth authority.

The output never supplies online labels, changes runtime configuration, caps
the number of targets, or turns the 5 m Cartesian association into semantic
ground truth.  Basic geometry on exact-label Stage-B drops is diagnostic only;
``downstream_gate_or_nms_unresolved`` intentionally avoids claiming which
runtime gate rejected a cluster when the evidence cannot prove it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from build_stage_b_result_manifest import (
    build_result_manifest,
    canonical_result_binding,
)
from evaluate_stage_a_opponent_proxy import (
    Pose2,
    PoseSample,
    _open_reader,
    read_truth_samples,
    ros_stamp_ns,
)


SCHEMA_VERSION = 2
ARTIFACT_KIND = "stage_b_target_lineage_audit"

CLUSTER_TOPIC = "/lidar_detection/clustered_non_ground_points"
DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
DIAGNOSTIC_TOPIC = "/lidar_detection/vehicle_detection_diagnostics"
POINTCLOUD_TYPE = "sensor_msgs/msg/PointCloud2"
DIAGNOSTIC_TYPE = "diagnostic_msgs/msg/DiagnosticArray"
EXPECTED_FRAME_ID = "base_link"
EXPECTED_DIAGNOSTIC_NAME = "lidar_detection/vehicle_detection"

NS_PER_SECOND = 1_000_000_000
DEFAULT_TARGET_ID = 10
DEFAULT_EGO_REAR_TO_CG_X_M = 1.248
DEFAULT_VEHICLE_LENGTH_M = 4.8666334
DEFAULT_VEHICLE_WIDTH_M = 2.0241857
DEFAULT_MINIMUM_NONCOLLINEAR_TRANSVERSE_RMS_M = 0.01
DEFAULT_ROBUST_SIZE_TRIM_FRACTION = 0.02
DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE = 1.12


@dataclass(frozen=True)
class ClusteredPoints:
    """Fields consumed from one Stage-A clustered cloud."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    label: np.ndarray
    relative_time_s: np.ndarray

    def __post_init__(self) -> None:
        lengths = {
            len(self.x),
            len(self.y),
            len(self.z),
            len(self.label),
            len(self.relative_time_s),
        }
        if len(lengths) != 1:
            raise ValueError("clustered point arrays must have equal lengths")


@dataclass(frozen=True)
class InterpolatedPoses:
    """Vectorized interpolation result at semantic nanosecond stamps."""

    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class MinimumRectangle:
    """Minimum-area planar bounding rectangle diagnostics."""

    valid: bool
    length_m: float | None = None
    width_m: float | None = None
    yaw_rad: float | None = None
    area_m2: float | None = None


@dataclass(frozen=True)
class LineageConfig:
    """Offline target-footprint and runtime-geometry mirror settings."""

    target_id: int = DEFAULT_TARGET_ID
    ego_rear_to_cg_x_m: float = DEFAULT_EGO_REAR_TO_CG_X_M
    vehicle_length_m: float = DEFAULT_VEHICLE_LENGTH_M
    vehicle_width_m: float = DEFAULT_VEHICLE_WIDTH_M
    longitudinal_padding_m: float = 0.0
    lateral_padding_m: float = 0.0
    minimum_z_m: float = 0.15
    maximum_z_m: float = 2.5
    minimum_raw_visibility_points: int = 3
    minimum_noncollinear_transverse_rms_m: float = (
        DEFAULT_MINIMUM_NONCOLLINEAR_TRANSVERSE_RMS_M
    )
    minimum_clustered_visibility_points: int = 3
    minimum_same_label_points: int = 3
    target_maximum_side_gap_s: float = 0.25
    ego_maximum_side_gap_s: float = 0.020
    maximum_point_past_offset_s: float = 0.125
    maximum_point_future_offset_s: float = 0.001
    robust_size_trim_fraction: float = (
        DEFAULT_ROBUST_SIZE_TRIM_FRACTION
    )
    robust_size_hard_cap_scale: float = (
        DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE
    )
    robust_size_gate_enabled: bool = True
    runtime_geometry_config_bound: bool = False
    runtime_binary_identity_bound: bool = False
    runtime_diagnostics_bound: bool = False
    maximum_operating_range_m: float = 100.0

    def validate(self) -> None:
        positive = {
            "vehicle_length_m": self.vehicle_length_m,
            "vehicle_width_m": self.vehicle_width_m,
            "target_maximum_side_gap_s": self.target_maximum_side_gap_s,
            "ego_maximum_side_gap_s": self.ego_maximum_side_gap_s,
            "maximum_point_past_offset_s": self.maximum_point_past_offset_s,
            "maximum_point_future_offset_s": (
                self.maximum_point_future_offset_s
            ),
            "maximum_operating_range_m": self.maximum_operating_range_m,
            "minimum_noncollinear_transverse_rms_m": (
                self.minimum_noncollinear_transverse_rms_m
            ),
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name, value in {
            "longitudinal_padding_m": self.longitudinal_padding_m,
            "lateral_padding_m": self.lateral_padding_m,
        }.items():
            if not math.isfinite(value) or value != 0.0:
                raise ValueError(
                    f"{name} must be exactly zero for the paper-primary "
                    "target footprint"
                )
        if (
            not math.isfinite(self.minimum_z_m)
            or not math.isfinite(self.maximum_z_m)
            or self.maximum_z_m <= self.minimum_z_m
        ):
            raise ValueError("maximum_z_m must exceed minimum_z_m")
        for name, value in {
            "minimum_raw_visibility_points": (
                self.minimum_raw_visibility_points
            ),
            "minimum_clustered_visibility_points": (
                self.minimum_clustered_visibility_points
            ),
            "minimum_same_label_points": self.minimum_same_label_points,
        }.items():
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if self.target_id < 0:
            raise ValueError("target_id must be non-negative")
        if not isinstance(self.robust_size_gate_enabled, bool):
            raise ValueError("robust_size_gate_enabled must be boolean")
        if not isinstance(self.runtime_geometry_config_bound, bool):
            raise ValueError("runtime_geometry_config_bound must be boolean")
        if not isinstance(self.runtime_binary_identity_bound, bool):
            raise ValueError("runtime_binary_identity_bound must be boolean")
        if not isinstance(self.runtime_diagnostics_bound, bool):
            raise ValueError("runtime_diagnostics_bound must be boolean")
        if (
            not math.isfinite(self.ego_rear_to_cg_x_m)
            or self.ego_rear_to_cg_x_m < 0.0
        ):
            raise ValueError(
                "ego_rear_to_cg_x_m must be finite and non-negative"
            )
        if (
            not math.isfinite(self.robust_size_trim_fraction)
            or self.robust_size_trim_fraction <= 0.0
            or self.robust_size_trim_fraction >= 0.5
        ):
            raise ValueError(
                "robust_size_trim_fraction must be in (0, 0.5)"
            )
        if (
            not math.isfinite(self.robust_size_hard_cap_scale)
            or self.robust_size_hard_cap_scale < 1.0
        ):
            raise ValueError(
                "robust_size_hard_cap_scale must be finite and at least 1"
            )


@dataclass(frozen=True)
class PoseTrajectory:
    """Prepared immutable arrays for repeated point-time interpolation."""

    stamps_ns: np.ndarray = field(compare=False, repr=False)
    x: np.ndarray = field(compare=False, repr=False)
    y: np.ndarray = field(compare=False, repr=False)
    yaw: np.ndarray = field(compare=False, repr=False)


@dataclass(frozen=True)
class TruthContext:
    """Target map trajectory and scan-end ego pose authority."""

    source: str
    target_samples: tuple[PoseSample, ...]
    ego_samples: tuple[PoseSample, ...] = ()
    ego_by_header_stamp: Mapping[int, Pose2] | None = None
    target_trajectory: PoseTrajectory = field(init=False, repr=False)
    ego_trajectory: PoseTrajectory = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.ego_by_header_stamp is not None:
            for stamp, pose in self.ego_by_header_stamp.items():
                if int(stamp) < 0 or not all(
                    math.isfinite(value)
                    for value in (pose.x, pose.y, pose.yaw)
                ):
                    raise ValueError(
                        "ego_by_header_stamp contains invalid truth"
                    )
        object.__setattr__(
            self,
            "target_trajectory",
            prepare_pose_trajectory(self.target_samples),
        )
        object.__setattr__(
            self,
            "ego_trajectory",
            prepare_pose_trajectory(self.ego_samples),
        )

    def target_at(
        self, stamps_ns: np.ndarray, maximum_side_gap_s: float
    ) -> InterpolatedPoses:
        return interpolate_pose_trajectory(
            self.target_trajectory, stamps_ns, maximum_side_gap_s
        )

    def ego_at_header(
        self, stamp_ns: int, maximum_side_gap_s: float
    ) -> Pose2 | None:
        if self.ego_by_header_stamp is not None:
            return self.ego_by_header_stamp.get(int(stamp_ns))
        result = interpolate_pose_trajectory(
            self.ego_trajectory,
            np.asarray([stamp_ns], dtype=np.int64),
            maximum_side_gap_s,
        )
        if not bool(result.valid[0]):
            return None
        return Pose2(
            float(result.x[0]), float(result.y[0]), float(result.yaw[0])
        )


def wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    """Wrap scalar or array angles to ``[-pi, pi)``."""

    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _deduplicate_pose_samples(
    samples: Sequence[PoseSample], *, tolerance: float = 1.0e-6
) -> tuple[PoseSample, ...]:
    by_stamp: dict[int, PoseSample] = {}
    for sample in samples:
        stamp = int(sample.stamp_ns)
        if stamp < 0 or not all(
            math.isfinite(value)
            for value in (sample.pose.x, sample.pose.y, sample.pose.yaw)
        ):
            raise RuntimeError("truth trajectory contains invalid sample")
        previous = by_stamp.get(stamp)
        if previous is not None:
            differences = (
                abs(previous.pose.x - sample.pose.x),
                abs(previous.pose.y - sample.pose.y),
                abs(float(wrap_angle(previous.pose.yaw - sample.pose.yaw))),
            )
            if max(differences) > tolerance:
                raise RuntimeError(
                    f"conflicting truth samples at semantic stamp {stamp}"
                )
        by_stamp[stamp] = sample
    return tuple(by_stamp[stamp] for stamp in sorted(by_stamp))


def prepare_pose_trajectory(samples: Sequence[PoseSample]) -> PoseTrajectory:
    """Deduplicate and prepare one pose series exactly once."""

    ordered = _deduplicate_pose_samples(samples)
    return PoseTrajectory(
        stamps_ns=np.asarray(
            [item.stamp_ns for item in ordered], dtype=np.int64
        ),
        x=np.asarray([item.pose.x for item in ordered], dtype=np.float64),
        y=np.asarray([item.pose.y for item in ordered], dtype=np.float64),
        yaw=np.asarray([item.pose.yaw for item in ordered], dtype=np.float64),
    )


def interpolate_pose_arrays(
    samples: Sequence[PoseSample],
    query_stamps_ns: np.ndarray,
    maximum_side_gap_s: float,
) -> InterpolatedPoses:
    """Interpolate planar poses with an independent gate on each side."""

    if maximum_side_gap_s <= 0.0 or not math.isfinite(maximum_side_gap_s):
        raise ValueError("maximum_side_gap_s must be finite and positive")
    return interpolate_pose_trajectory(
        prepare_pose_trajectory(samples),
        query_stamps_ns,
        maximum_side_gap_s,
    )


def interpolate_pose_trajectory(
    trajectory: PoseTrajectory,
    query_stamps_ns: np.ndarray,
    maximum_side_gap_s: float,
) -> InterpolatedPoses:
    """Interpolate a trajectory already validated and sorted by stamp."""

    if maximum_side_gap_s <= 0.0 or not math.isfinite(maximum_side_gap_s):
        raise ValueError("maximum_side_gap_s must be finite and positive")
    queries = np.asarray(query_stamps_ns, dtype=np.int64)
    shape = queries.shape
    flat_queries = queries.reshape(-1)
    output_x = np.full(flat_queries.shape, np.nan, dtype=np.float64)
    output_y = np.full(flat_queries.shape, np.nan, dtype=np.float64)
    output_yaw = np.full(flat_queries.shape, np.nan, dtype=np.float64)
    valid = np.zeros(flat_queries.shape, dtype=np.bool_)
    stamps = trajectory.stamps_ns
    xs = trajectory.x
    ys = trajectory.y
    yaws = trajectory.yaw
    if not len(stamps) or flat_queries.size == 0:
        return InterpolatedPoses(
            output_x.reshape(shape),
            output_y.reshape(shape),
            output_yaw.reshape(shape),
            valid.reshape(shape),
        )

    indices = np.searchsorted(stamps, flat_queries, side="left")

    bounded = indices < len(stamps)
    exact = np.zeros(flat_queries.shape, dtype=np.bool_)
    exact[bounded] = stamps[indices[bounded]] == flat_queries[bounded]
    if np.any(exact):
        exact_indices = indices[exact]
        output_x[exact] = xs[exact_indices]
        output_y[exact] = ys[exact_indices]
        output_yaw[exact] = yaws[exact_indices]
        valid[exact] = True

    bracketed = (~exact) & (indices > 0) & (indices < len(stamps))
    if np.any(bracketed):
        right = indices[bracketed]
        left = right - 1
        query = flat_queries[bracketed]
        before_ns = query - stamps[left]
        after_ns = stamps[right] - query
        maximum_gap_ns = maximum_side_gap_s * NS_PER_SECOND
        accepted = (before_ns <= maximum_gap_ns) & (
            after_ns <= maximum_gap_ns
        )
        accepted_positions = np.flatnonzero(bracketed)[accepted]
        if accepted_positions.size:
            accepted_left = left[accepted]
            accepted_right = right[accepted]
            accepted_query = query[accepted]
            bracket_ns = (
                stamps[accepted_right] - stamps[accepted_left]
            ).astype(np.float64)
            fraction = (
                accepted_query - stamps[accepted_left]
            ).astype(np.float64) / bracket_ns
            output_x[accepted_positions] = xs[accepted_left] + fraction * (
                xs[accepted_right] - xs[accepted_left]
            )
            output_y[accepted_positions] = ys[accepted_left] + fraction * (
                ys[accepted_right] - ys[accepted_left]
            )
            yaw_delta = wrap_angle(
                yaws[accepted_right] - yaws[accepted_left]
            )
            output_yaw[accepted_positions] = wrap_angle(
                yaws[accepted_left] + fraction * yaw_delta
            )
            valid[accepted_positions] = True

    return InterpolatedPoses(
        output_x.reshape(shape),
        output_y.reshape(shape),
        output_yaw.reshape(shape),
        valid.reshape(shape),
    )


def target_in_header_base_arrays(
    target_map: InterpolatedPoses,
    ego_at_header: Pose2,
    ego_rear_to_cg_x_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express capture-time target poses in the scan-end base frame."""

    dx = target_map.x - ego_at_header.x
    dy = target_map.y - ego_at_header.y
    cosine = math.cos(ego_at_header.yaw)
    sine = math.sin(ego_at_header.yaw)
    return (
        cosine * dx + sine * dy + ego_rear_to_cg_x_m,
        -sine * dx + cosine * dy,
        np.asarray(wrap_angle(target_map.yaw - ego_at_header.yaw)),
    )


def target_footprint_masks(
    points: ClusteredPoints,
    header_stamp_ns: int,
    truth: TruthContext,
    config: LineageConfig,
) -> tuple[np.ndarray, np.ndarray, int, Pose2 | None]:
    """Return planar-paper and height-consistent capture-time masks."""

    count = len(points.x)
    if count == 0:
        ego = truth.ego_at_header(
            header_stamp_ns, config.ego_maximum_side_gap_s
        )
        empty = np.zeros(0, dtype=np.bool_)
        return empty, empty, 0, ego
    if not np.all(np.isfinite(points.relative_time_s)):
        raise RuntimeError(
            f"cloud {header_stamp_ns} has non-finite relative_time_s"
        )
    minimum_offset = float(np.min(points.relative_time_s))
    maximum_offset = float(np.max(points.relative_time_s))
    if minimum_offset < -config.maximum_point_past_offset_s:
        raise RuntimeError(
            f"cloud {header_stamp_ns} point time {minimum_offset:.9f}s "
            "precedes the configured scan-end bound"
        )
    if maximum_offset > config.maximum_point_future_offset_s:
        raise RuntimeError(
            f"cloud {header_stamp_ns} point time {maximum_offset:.9f}s "
            "is beyond the configured future tolerance"
        )
    relative_ns = np.rint(
        points.relative_time_s * NS_PER_SECOND
    ).astype(np.int64)
    capture_stamps = np.int64(header_stamp_ns) + relative_ns
    target_map = truth.target_at(
        capture_stamps,
        config.target_maximum_side_gap_s,
    )
    ego = truth.ego_at_header(
        header_stamp_ns, config.ego_maximum_side_gap_s
    )
    if ego is None:
        empty = np.zeros(count, dtype=np.bool_)
        return empty, empty, count, None
    target_x, target_y, target_yaw = target_in_header_base_arrays(
        target_map, ego, config.ego_rear_to_cg_x_m
    )
    dx = points.x - target_x
    dy = points.y - target_y
    cosine = np.cos(target_yaw)
    sine = np.sin(target_yaw)
    longitudinal = cosine * dx + sine * dy
    lateral = -sine * dx + cosine * dy
    planar_inside = (
        target_map.valid
        & np.isfinite(points.x)
        & np.isfinite(points.y)
        & np.isfinite(points.z)
        & (
            np.abs(longitudinal)
            <= 0.5 * config.vehicle_length_m
            + config.longitudinal_padding_m
        )
        & (
            np.abs(lateral)
            <= 0.5 * config.vehicle_width_m
            + config.lateral_padding_m
        )
    )
    height_consistent_inside = (
        planar_inside
        & np.isfinite(points.z)
        & (points.z >= config.minimum_z_m)
        & (points.z <= config.maximum_z_m)
    )
    invalid_truth_points = int(np.count_nonzero(~target_map.valid))
    return (
        np.asarray(planar_inside, dtype=np.bool_),
        np.asarray(height_consistent_inside, dtype=np.bool_),
        invalid_truth_points,
        ego,
    )


def _pointcloud_view(
    cloud: Any,
    required_fields: Mapping[str, tuple[int, int]],
) -> np.ndarray:
    """Build a validated zero-copy structured view of PointCloud2 data."""

    if str(cloud.header.frame_id) != EXPECTED_FRAME_ID:
        raise RuntimeError(
            f"PointCloud2 frame_id={cloud.header.frame_id!r}, expected "
            f"{EXPECTED_FRAME_ID!r}"
        )
    fields = {str(field.name): field for field in cloud.fields}
    missing = sorted(set(required_fields) - set(fields))
    if missing:
        raise RuntimeError(f"PointCloud2 is missing fields: {missing}")
    endian = ">" if bool(cloud.is_bigendian) else "<"
    type_formats = {2: "u1", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    names: list[str] = []
    formats: list[str] = []
    offsets: list[int] = []
    for name, (expected_datatype, expected_count) in required_fields.items():
        field = fields[name]
        datatype = int(field.datatype)
        count = int(field.count)
        if datatype != expected_datatype or count != expected_count:
            raise RuntimeError(
                f"{name} must have datatype={expected_datatype}, "
                f"count={expected_count}; got datatype={datatype}, "
                f"count={count}"
            )
        names.append(name)
        formats.append(endian + type_formats[datatype])
        offsets.append(int(field.offset))
    width = int(cloud.width)
    height = int(cloud.height)
    point_step = int(cloud.point_step)
    row_step = int(cloud.row_step)
    if width < 0 or height < 0 or point_step <= 0:
        raise RuntimeError("invalid PointCloud2 dimensions")
    if row_step != point_step * width:
        raise RuntimeError("row-padded PointCloud2 is unsupported")
    point_count = width * height
    expected_size = row_step * height
    if len(cloud.data) < expected_size:
        raise RuntimeError(
            f"PointCloud2 data is truncated: {len(cloud.data)} < "
            f"{expected_size}"
        )
    dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": point_step,
        }
    )
    return np.frombuffer(cloud.data, dtype=dtype, count=point_count)


def clustered_points_from_cloud(cloud: Any) -> ClusteredPoints:
    """Decode the exact Stage-A-to-Stage-B compact cloud contract."""

    view = _pointcloud_view(
        cloud,
        {
            "x": (7, 1),
            "y": (7, 1),
            "z": (7, 1),
            "label": (5, 1),
            "relative_time_s": (7, 1),
        },
    )
    labels = np.asarray(view["label"], dtype=np.int32)
    if np.any(labels < 0):
        raise RuntimeError("clustered_non_ground_points has a negative label")
    return ClusteredPoints(
        x=np.asarray(view["x"], dtype=np.float64),
        y=np.asarray(view["y"], dtype=np.float64),
        z=np.asarray(view["z"], dtype=np.float64),
        label=labels,
        relative_time_s=np.asarray(
            view["relative_time_s"], dtype=np.float64
        ),
    )


def detection_labels_from_cloud(cloud: Any) -> tuple[int, ...]:
    """Read only the persistent Stage-A cluster label from Stage B output."""

    view = _pointcloud_view(cloud, {"cluster_label": (5, 1)})
    labels = tuple(int(value) for value in view["cluster_label"])
    if any(label < 0 for label in labels):
        raise RuntimeError("vehicle_detections has a negative cluster_label")
    if len(set(labels)) != len(labels):
        raise RuntimeError("vehicle_detections repeats a cluster_label")
    return labels


def validate_detection_runtime_geometry(
    cloud: Any, config: LineageConfig
) -> tuple[int, ...]:
    """Validate published fixed W/L against the capture-bound estimator."""

    view = _pointcloud_view(
        cloud,
        {
            "cluster_label": (5, 1),
            "length": (7, 1),
            "width": (7, 1),
        },
    )
    labels = tuple(int(value) for value in view["cluster_label"])
    if any(label < 0 for label in labels):
        raise RuntimeError("vehicle_detections has a negative cluster_label")
    if len(set(labels)) != len(labels):
        raise RuntimeError("vehicle_detections repeats a cluster_label")
    for name, expected in (
        ("length", config.vehicle_length_m),
        ("width", config.vehicle_width_m),
    ):
        values = np.asarray(view[name], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"vehicle_detections has non-finite {name}")
        if len(values) and not np.allclose(
            values, expected, rtol=1.0e-6, atol=1.0e-6
        ):
            raise RuntimeError(
                f"vehicle_detections {name} differs from capture-bound "
                f"runtime config {expected}"
            )
    return labels


def validate_runtime_diagnostics(
    message: Any, config: LineageConfig
) -> dict[str, str]:
    """Validate robust-size parameters published by the running node."""

    if str(message.header.frame_id) != EXPECTED_FRAME_ID:
        raise RuntimeError(
            "vehicle-detection diagnostics frame_id differs from base_link"
        )
    matching = [
        status
        for status in message.status
        if str(status.name) == EXPECTED_DIAGNOSTIC_NAME
    ]
    if len(matching) != 1:
        raise RuntimeError(
            "vehicle-detection diagnostics must contain exactly one "
            f"{EXPECTED_DIAGNOSTIC_NAME!r} status"
        )
    pairs = list(matching[0].values)
    values = {str(pair.key): str(pair.value) for pair in pairs}
    if len(values) != len(pairs):
        raise RuntimeError("vehicle-detection diagnostics repeats a key")
    required = {
        "robust_size_gate_enabled",
        "robust_size_quantile_method",
        "robust_size_trim_fraction",
        "robust_size_hard_cap_scale",
        "maximum_operating_range_m",
    }
    missing = sorted(required - set(values))
    if missing:
        raise RuntimeError(
            f"vehicle-detection diagnostics lacks runtime keys: {missing}"
        )
    expected_enabled = "true" if config.robust_size_gate_enabled else "false"
    if values["robust_size_gate_enabled"].strip().lower() != expected_enabled:
        raise RuntimeError(
            "diagnostic robust_size_gate_enabled differs from bound config"
        )
    if values["robust_size_quantile_method"] != "linear":
        raise RuntimeError("diagnostic robust quantile method is not linear")
    expected_numbers = {
        "robust_size_trim_fraction": config.robust_size_trim_fraction,
        "robust_size_hard_cap_scale": config.robust_size_hard_cap_scale,
        "maximum_operating_range_m": config.maximum_operating_range_m,
    }
    for key, expected in expected_numbers.items():
        try:
            observed = float(values[key])
        except ValueError as error:
            raise RuntimeError(f"diagnostic {key} is not numeric") from error
        if not math.isfinite(observed) or not math.isclose(
            observed, expected, rel_tol=1.0e-9, abs_tol=1.0e-9
        ):
            raise RuntimeError(
                f"diagnostic {key}={observed} differs from bound config "
                f"{expected}"
            )
    return {key: values[key] for key in sorted(required)}


def _convex_hull(points_xy: np.ndarray) -> np.ndarray:
    """Andrew monotone-chain hull matching the runtime's planar predicate."""

    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must have shape (N,2)")
    if not np.all(np.isfinite(points)):
        return np.empty((0, 2), dtype=np.float64)
    unique = sorted(set((float(x), float(y)) for x, y in points))
    if len(unique) <= 2:
        return np.asarray(unique, dtype=np.float64)

    def cross(
        origin: tuple[float, float],
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def minimum_bounding_rectangle(points_xy: np.ndarray) -> MinimumRectangle:
    """Compute the runtime-equivalent minimum-area planar rectangle."""

    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        return MinimumRectangle(False)
    hull = _convex_hull(points)
    if len(hull) < 3:
        return MinimumRectangle(False)
    best: MinimumRectangle | None = None
    for index in range(len(hull)):
        first = hull[index]
        second = hull[(index + 1) % len(hull)]
        yaw = math.atan2(second[1] - first[1], second[0] - first[0])
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        longitudinal = cosine * hull[:, 0] + sine * hull[:, 1]
        lateral = -sine * hull[:, 0] + cosine * hull[:, 1]
        extent_u = float(np.max(longitudinal) - np.min(longitudinal))
        extent_v = float(np.max(lateral) - np.min(lateral))
        area = extent_u * extent_v
        if best is None or area < float(best.area_m2) - 1.0e-12:
            u_is_long = extent_u >= extent_v
            best = MinimumRectangle(
                True,
                max(extent_u, extent_v),
                min(extent_u, extent_v),
                float(wrap_angle(yaw if u_is_long else yaw + 0.5 * math.pi)),
                area,
            )
    return best if best is not None else MinimumRectangle(False)


def trimmed_longest_span(
    points_xy: np.ndarray, yaw_rad: float, trim_fraction: float
) -> float:
    """Mirror the runtime's linear-quantile robust longest planar span."""

    points = np.asarray(points_xy, dtype=np.float64)
    if len(points) == 0:
        raise ValueError("trimmed span requires points")
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    longitudinal = cosine * points[:, 0] + sine * points[:, 1]
    lateral = -sine * points[:, 0] + cosine * points[:, 1]
    lower = trim_fraction
    upper = 1.0 - trim_fraction
    return float(
        max(
            np.quantile(longitudinal, upper, method="linear")
            - np.quantile(longitudinal, lower, method="linear"),
            np.quantile(lateral, upper, method="linear")
            - np.quantile(lateral, lower, method="linear"),
        )
    )


def cluster_geometry(
    points: ClusteredPoints,
    label: int,
    inside_mask: np.ndarray,
    config: LineageConfig,
) -> dict[str, Any]:
    """Return basic geometry and a conservative inferred Stage-B drop reason."""

    selected = points.label == int(label)
    xy = np.column_stack((points.x[selected], points.y[selected]))
    total = int(np.count_nonzero(selected))
    inside = int(np.count_nonzero(selected & inside_mask))
    finite_xy = bool(np.all(np.isfinite(xy)))
    rectangle = (
        minimum_bounding_rectangle(xy)
        if finite_xy
        else MinimumRectangle(False)
    )
    trimmed_span: float | None = None
    reason = "downstream_gate_or_nms_unresolved"
    gate_order_closure = "unresolved"
    runtime_evidence_bound = bool(
        config.runtime_geometry_config_bound
        and config.runtime_binary_identity_bound
        and config.runtime_diagnostics_bound
    )
    centroid_range = (
        float(np.hypot(np.mean(xy[:, 0]), np.mean(xy[:, 1])))
        if total and finite_xy
        else None
    )
    reason_is_proven = False
    if total < 3:
        reason = "runtime_too_few_points_gate_would_reject"
        gate_order_closure = "first_runtime_cluster_gate"
        reason_is_proven = runtime_evidence_bound
    elif not finite_xy or not np.all(np.isfinite(points.z[selected])):
        reason = "runtime_non_finite_gate_would_reject"
        gate_order_closure = "second_runtime_cluster_gate"
        reason_is_proven = runtime_evidence_bound
    elif centroid_range is not None and (
        centroid_range > config.maximum_operating_range_m
    ):
        reason = "runtime_operating_range_gate_would_reject"
        gate_order_closure = "pre_track_range_gate"
        reason_is_proven = runtime_evidence_bound
    elif not rectangle.valid:
        reason = (
            "minimum_bounding_rectangle_degenerate_but_preceding_"
            "track_gate_unresolved"
        )
        gate_order_closure = "preceding_track_gate_unresolved"
    else:
        assert rectangle.length_m is not None
        assert rectangle.yaw_rad is not None
        trimmed_span = trimmed_longest_span(
            xy, rectangle.yaw_rad, config.robust_size_trim_fraction
        )
        if rectangle.length_m > config.vehicle_length_m:
            if not config.robust_size_gate_enabled:
                reason = (
                    "nominal_size_predicate_would_reject_but_preceding_"
                    "track_gate_unresolved"
                )
            else:
                hard_cap = (
                    config.robust_size_hard_cap_scale
                    * config.vehicle_length_m
                )
                if rectangle.length_m > hard_cap:
                    reason = (
                        "robust_size_hard_cap_would_reject_but_preceding_"
                        "track_gate_unresolved"
                    )
                elif trimmed_span > config.vehicle_length_m:
                    reason = (
                        "robust_trimmed_size_predicate_would_reject_but_"
                        "preceding_track_gate_unresolved"
                    )
            if reason != "downstream_gate_or_nms_unresolved":
                gate_order_closure = "preceding_track_gate_unresolved"
    finite_z = points.z[selected & np.isfinite(points.z)]
    return {
        "cluster_label": int(label),
        "target_footprint_points": inside,
        "cluster_total_points": total,
        "target_footprint_purity": inside / total if total else None,
        "centroid_range_m": centroid_range,
        "minimum_z_m": float(np.min(finite_z)) if len(finite_z) else None,
        "maximum_z_m": float(np.max(finite_z)) if len(finite_z) else None,
        "minimum_bounding_rectangle": {
            "valid": rectangle.valid,
            "length_m": rectangle.length_m,
            "width_m": rectangle.width_m,
            "yaw_rad": rectangle.yaw_rad,
            "area_m2": rectangle.area_m2,
        },
        "trimmed_longest_planar_span_m": trimmed_span,
        "runtime_vehicle_length_m": config.vehicle_length_m,
        "runtime_robust_size_hard_cap_m": (
            config.robust_size_hard_cap_scale * config.vehicle_length_m
        ),
        "runtime_robust_size_gate_enabled": (
            config.robust_size_gate_enabled
        ),
        "runtime_evidence_fully_bound": runtime_evidence_bound,
        "gate_order_closure": gate_order_closure,
        "inferred_drop_reason": reason,
        "reason_is_proven": reason_is_proven,
    }


def signed_x_bin(value: float) -> str:
    """Return stable 10 m longitudinal bins including overflow."""

    if value < -100.0:
        return "<-100"
    if value >= 100.0:
        return ">=100"
    lower = int(math.floor(value / 10.0) * 10)
    return f"[{lower},{lower + 10})"


def _read_regular_file_bytes(
    path: Path, label: str
) -> tuple[Path, bytes]:
    """Read one regular file once and return the exact consumed bytes."""

    try:
        resolved = path.resolve(strict=True)
        with resolved.open("rb") as stream:
            status = os.fstat(stream.fileno())
            if not stat.S_ISREG(status.st_mode):
                raise RuntimeError(
                    f"{label} must be a regular file: {resolved}"
                )
            payload = stream.read()
    except OSError as error:
        raise RuntimeError(f"cannot read {label} {path}: {error}") from error
    return resolved, payload


def _load_json_artifact(
    path: Path, name: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse and identify one JSON artifact from the same byte snapshot."""

    resolved, payload = _read_regular_file_bytes(path, name)
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read {name} {path}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"{name} must contain a JSON object: {path}")
    return value, {
        "path": str(resolved),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _load_json_object(path: Path, name: str) -> dict[str, Any]:
    value, _ = _load_json_artifact(path, name)
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_file_identity(path: Path, label: str) -> dict[str, Any]:
    """Return a live, full-file identity for one consumed JSON artifact."""

    resolved, payload = _read_regular_file_bytes(path, label)
    return {
        "path": str(resolved),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _normalize_json_snapshot(
    report: Mapping[str, Any],
    identity: Mapping[str, Any],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate an externally read-once JSON snapshot without re-reading it."""

    if not isinstance(report, Mapping):
        raise RuntimeError(f"{label} snapshot must contain a JSON object")
    if not isinstance(identity, Mapping):
        raise RuntimeError(f"{label} snapshot identity is absent")
    path_value = identity.get("path")
    size = identity.get("size_bytes")
    digest = identity.get("sha256")
    if not isinstance(path_value, str) or not path_value:
        raise RuntimeError(f"{label} snapshot path is invalid")
    if (
        not isinstance(size, int)
        or isinstance(size, bool)
        or size < 0
    ):
        raise RuntimeError(f"{label} snapshot size is invalid")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise RuntimeError(f"{label} snapshot SHA-256 is invalid")
    resolved = Path(path_value).expanduser().resolve()
    if path_value != str(resolved):
        raise RuntimeError(f"{label} snapshot path is not resolved")
    return dict(report), {
        "path": str(resolved),
        "size_bytes": size,
        "sha256": digest,
    }


def _input_artifact_path(value: Any, name: str) -> Path:
    if isinstance(value, str) and value:
        return Path(value).resolve()
    if isinstance(value, Mapping):
        for key in ("path", "resolved_path", "uri"):
            if isinstance(value.get(key), str) and value[key]:
                return Path(str(value[key])).resolve()
    raise RuntimeError(f"{name} does not contain a source path")


def _validate_bound_file_identity(
    identity: Any,
    label: str,
    *,
    invoked_path_required: bool = False,
) -> dict[str, Any]:
    """Rehash one capture-bound config or executable identity."""

    if not isinstance(identity, Mapping):
        raise RuntimeError(f"capture report has no {label} identity")
    path = _input_artifact_path(identity, label)
    if not path.is_file():
        raise RuntimeError(f"bound {label} is absent: {path}")
    size = path.stat().st_size
    digest = _sha256_file(path)
    if (
        identity.get("hash_kind") != "full-file SHA-256"
        or int(identity.get("size_bytes", -1)) != size
        or identity.get("sha256") != digest
    ):
        raise RuntimeError(f"{label} differs from capture identity")
    invoked_path: Path | None = None
    if invoked_path_required:
        value = identity.get("invoked_path")
        if not isinstance(value, str) or not value:
            raise RuntimeError(f"{label} has no invoked_path")
        invoked_path = Path(value).resolve(strict=True)
        if invoked_path != path.resolve(strict=True):
            raise RuntimeError(
                f"{label} invoked_path resolves to a different file"
            )
    return {
        "path": str(path),
        "size_bytes": size,
        "sha256": digest,
        "selection": identity.get("selection"),
        **(
            {"invoked_path": str(invoked_path)}
            if invoked_path is not None
            else {}
        ),
    }


def _artifact_identity_signature(identity: Any, label: str) -> dict[str, Any]:
    """Normalize a full-file manifest while ignoring redundant file paths."""

    if not isinstance(identity, Mapping):
        raise RuntimeError(f"{label} has no artifact identity")
    files = identity.get("files")
    if not isinstance(files, list) or not files:
        raise RuntimeError(f"{label} has no file identities")
    normalized_files: list[dict[str, Any]] = []
    for index, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            raise RuntimeError(f"{label} file identity {index} is invalid")
        relative = entry.get("relative_path")
        digest = entry.get("sha256")
        size = entry.get("size_bytes")
        if (
            not isinstance(relative, str)
            or not relative
            or not isinstance(digest, str)
            or len(digest) != 64
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
        ):
            raise RuntimeError(f"{label} file identity {index} is invalid")
        normalized_files.append(
            {
                "relative_path": relative,
                "size_bytes": size,
                "sha256": digest,
            }
        )
    signature = {
        "path": str(_input_artifact_path(identity, label)),
        "hash_kind": identity.get("hash_kind"),
        "file_count": identity.get("file_count"),
        "total_size_bytes": identity.get("total_size_bytes"),
        "aggregate_sha256": identity.get("aggregate_sha256"),
        "files": normalized_files,
    }
    if (
        signature["hash_kind"] != "full-file SHA-256 manifest"
        or signature["file_count"] != len(normalized_files)
        or signature["total_size_bytes"]
        != sum(entry["size_bytes"] for entry in normalized_files)
        or not isinstance(signature["aggregate_sha256"], str)
        or len(signature["aggregate_sha256"]) != 64
    ):
        raise RuntimeError(f"{label} aggregate identity is invalid")
    return signature


def _validate_authority_file_identity(
    identity: Any, label: str
) -> dict[str, Any]:
    """Rehash a normalized Stage-A capture-authority file identity."""

    if not isinstance(identity, Mapping):
        raise RuntimeError(f"raw-observability authority lacks {label}")
    path_value = identity.get("resolved_path")
    if not isinstance(path_value, str) or not path_value:
        raise RuntimeError(f"raw-observability {label} path is invalid")
    path = Path(path_value).resolve(strict=True)
    size = path.stat().st_size
    digest = _sha256_file(path)
    if (
        str(path) != path_value
        or identity.get("size_bytes") != size
        or identity.get("sha256") != digest
    ):
        raise RuntimeError(
            f"raw-observability {label} current identity differs"
        )
    return {"path": str(path), "size_bytes": size, "sha256": digest}


def validate_raw_truth_authority(
    raw_bag: Path,
    result_bag: Path,
    fp_report: Mapping[str, Any],
    raw_report: Mapping[str, Any],
    capture_report: Mapping[str, Any],
    target_id: int,
) -> dict[str, Any]:
    """Close every upstream raw-bag reference to the CLI truth MCAP."""

    raw_bag = raw_bag.resolve()
    if not raw_bag.is_file() or raw_bag.suffix != ".mcap":
        raise RuntimeError(
            f"raw truth authority must be one MCAP file: {raw_bag}"
        )
    fp_inputs = fp_report.get("inputs")
    raw_inputs = raw_report.get("inputs")
    capture_inputs = capture_report.get("inputs")
    if not all(
        isinstance(value, Mapping)
        for value in (fp_inputs, raw_inputs, capture_inputs)
    ):
        raise RuntimeError("an upstream report has no inputs object")
    assert isinstance(fp_inputs, Mapping)
    assert isinstance(raw_inputs, Mapping)
    assert isinstance(capture_inputs, Mapping)
    paths = {
        "CLI raw truth": raw_bag,
        "FP evidence raw reference": _input_artifact_path(
            fp_inputs.get("raw_reference_bag"),
            "FP evidence raw_reference_bag",
        ),
        "raw-observability raw reference": _input_artifact_path(
            raw_inputs.get("raw_reference_bag"),
            "raw-observability raw_reference_bag",
        ),
        "capture raw input": _input_artifact_path(
            capture_inputs.get("raw_bag"), "capture raw_bag"
        ),
    }
    if len(set(paths.values())) != 1:
        detail = ", ".join(f"{name}={path}" for name, path in paths.items())
        raise RuntimeError(f"raw truth sources differ: {detail}")
    stamp_source = _input_artifact_path(
        raw_inputs.get("stamp_source"), "raw-observability stamp_source"
    )
    if stamp_source != result_bag.resolve():
        raise RuntimeError(
            "raw-observability stamp source differs from result bag"
        )
    decoded_paths = {
        "raw-observability decoded source": _input_artifact_path(
            raw_inputs.get("decoded_perception_ws_bag"),
            "raw-observability decoded_perception_ws_bag",
        ),
        "capture decoded input": _input_artifact_path(
            capture_inputs.get("decoded_bag"), "capture decoded_bag"
        ),
    }
    if len(set(decoded_paths.values())) != 1:
        detail = ", ".join(
            f"{name}={path}" for name, path in decoded_paths.items()
        )
        raise RuntimeError(f"decoded source bags differ: {detail}")
    if int(raw_inputs.get("target_id", -1)) != target_id:
        raise RuntimeError("raw-observability target_id differs from CLI")
    if raw_inputs.get("target_topic") != "/perception/tracked_objects":
        raise RuntimeError("raw-observability target truth topic differs")
    if raw_inputs.get("ego_topic") != "/localization/global/odom":
        raise RuntimeError("raw-observability ego truth topic differs")
    fp_configuration = fp_report.get("configuration")
    if not isinstance(fp_configuration, Mapping) or int(
        fp_configuration.get("target_id", -1)
    ) != target_id:
        raise RuntimeError("FP evidence target_id differs from CLI")

    fp_identity = fp_inputs.get("raw_reference_bag")
    if not isinstance(fp_identity, Mapping):
        raise RuntimeError("FP evidence has no raw-bag content identity")
    files = fp_identity.get("files")
    if not isinstance(files, list) or len(files) != 1:
        raise RuntimeError("FP raw-bag identity must contain one file")
    entry = files[0]
    if not isinstance(entry, Mapping):
        raise RuntimeError("FP raw-bag file identity is invalid")
    expected_size = raw_bag.stat().st_size
    expected_sha = _sha256_file(raw_bag)
    if (
        _input_artifact_path(entry, "FP raw-bag file identity") != raw_bag
        or entry.get("relative_path") != raw_bag.name
        or fp_identity.get("hash_kind")
        != "full-file SHA-256 manifest"
    ):
        raise RuntimeError("FP raw-bag file identity path/kind is invalid")
    observed_size = int(entry.get("size_bytes", -1))
    observed_sha = entry.get("sha256")
    if observed_size != expected_size or observed_sha != expected_sha:
        raise RuntimeError(
            "CLI raw MCAP bytes differ from FP evidence identity"
        )
    relative_path = str(entry.get("relative_path", ""))
    manifest_payload = (
        f"{relative_path}\0{expected_size}\0{expected_sha}\n"
    ).encode("utf-8")
    aggregate = hashlib.sha256(manifest_payload).hexdigest()
    if (
        fp_identity.get("aggregate_sha256") != aggregate
        or int(fp_identity.get("total_size_bytes", -1)) != expected_size
        or int(fp_identity.get("file_count", -1)) != 1
    ):
        raise RuntimeError("FP raw-bag aggregate identity is invalid")
    return {
        "path": str(raw_bag),
        "size_bytes": expected_size,
        "sha256": expected_sha,
        "aggregate_sha256": aggregate,
        "all_upstream_paths_equal": True,
        "decoded_source_path": str(next(iter(decoded_paths.values()))),
        "decoded_source_paths_equal": True,
        "result_stamp_source_equal": True,
        "target_id_equal": True,
    }


def validate_capture_semantic_cohort(
    report: Mapping[str, Any], semantic_stamps: Sequence[int]
) -> dict[str, Any]:
    """Bind capture counts/topics to the exact manifest-bound cohort."""

    stamps = [int(stamp) for stamp in semantic_stamps]
    if not stamps or len(set(stamps)) != len(stamps):
        raise RuntimeError("semantic cohort is empty or has duplicate stamps")
    if any(second <= first for first, second in zip(stamps, stamps[1:])):
        raise RuntimeError("semantic cohort is not strictly ascending")
    topic_counts = report.get("topic_counts")
    runtime = report.get("runtime_binding")
    windows = report.get("windows")
    if not isinstance(topic_counts, Mapping):
        raise RuntimeError("capture report has no topic_counts")
    if not isinstance(runtime, Mapping):
        raise RuntimeError("capture report has no runtime_binding")
    if not isinstance(windows, list) or not windows:
        raise RuntimeError("capture report has no semantic windows")
    frame_count = len(stamps)
    required_topics = (CLUSTER_TOPIC, DETECTION_TOPIC, DIAGNOSTIC_TOPIC)
    for topic in required_topics:
        if int(topic_counts.get(topic, -1)) != frame_count:
            raise RuntimeError(
                f"capture {topic} count differs from semantic cohort"
            )
    recorded = runtime.get("recorded_output_topics")
    if not isinstance(recorded, list) or not set(required_topics).issubset(
        {str(topic) for topic in recorded}
    ):
        raise RuntimeError("capture did not record all lineage topics")
    expected_from_windows = 0
    for index, window in enumerate(windows):
        if not isinstance(window, Mapping):
            raise RuntimeError(f"capture window {index} is invalid")
        count = int(window.get("expected_frames", -1))
        if count <= 0:
            raise RuntimeError(f"capture window {index} has invalid count")
        expected_from_windows += count
    if expected_from_windows != frame_count:
        raise RuntimeError(
            "capture window frame total differs from semantic cohort"
        )
    inputs = report.get("inputs")
    timing = inputs.get("timing_contract") if isinstance(inputs, Mapping) else None
    if not isinstance(timing, Mapping):
        raise RuntimeError("capture has no input timing contract")
    raw_timing = timing.get("raw")
    decoded_timing = timing.get("decoded")
    if not isinstance(raw_timing, Mapping) or not isinstance(
        decoded_timing, Mapping
    ):
        raise RuntimeError("capture raw/decoded timing contract is absent")
    if _input_artifact_path(raw_timing, "capture raw timing URI") != (
        _input_artifact_path(inputs.get("raw_bag"), "capture raw_bag")
    ):
        raise RuntimeError("capture raw timing URI differs from raw input")
    if _input_artifact_path(decoded_timing, "capture decoded timing URI") != (
        _input_artifact_path(inputs.get("decoded_bag"), "capture decoded_bag")
    ):
        raise RuntimeError(
            "capture decoded timing URI differs from decoded input"
        )
    return {
        "frame_count": frame_count,
        "window_count": len(windows),
        "window_expected_frame_total": expected_from_windows,
        "required_topic_counts_equal": True,
        "raw_decoded_timing_inputs_equal": True,
    }


def recompute_canonical_result_binding(
    manifest_path: Path,
    result_bag: Path,
    semantic_stamps: Sequence[int],
    upstream_reports: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    preloaded_manifest: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Rehash the current bag before accepting the consumed manifest."""

    manifest = (
        _load_json_object(manifest_path, "canonical result manifest")
        if preloaded_manifest is None
        else preloaded_manifest
    )
    contract = manifest.get("semantic_contract")
    if not isinstance(contract, Mapping):
        raise RuntimeError("canonical result manifest has no semantic contract")
    expected_values: dict[str, int] = {}
    for key in (
        "expected_frame_count",
        "expected_window_count",
        "expected_frames_per_window",
    ):
        value = contract.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise RuntimeError(f"canonical result manifest {key} is invalid")
        expected_values[key] = value
    recomputed = build_result_manifest(
        result_bag,
        expected_frames=expected_values["expected_frame_count"],
        expected_windows=expected_values["expected_window_count"],
        expected_frames_per_window=expected_values[
            "expected_frames_per_window"
        ],
    )
    stored_identity = _artifact_identity_signature(
        manifest.get("result_bag"), "canonical stored result bag"
    )
    actual_identity = _artifact_identity_signature(
        recomputed.get("result_bag"), "recomputed current result bag"
    )
    if stored_identity != actual_identity:
        raise RuntimeError(
            "current result bag bytes differ from canonical manifest"
        )
    for key in (
        "rosbag",
        "semantic_contract",
        "result_binding",
        "accepted",
        "failures",
    ):
        if manifest.get(key) != recomputed.get(key):
            raise RuntimeError(
                f"recomputed current result bag {key} differs from manifest"
            )
    canonical = canonical_result_binding(
        manifest,
        result_bag=result_bag,
        semantic_stamps=semantic_stamps,
        upstream_reports=upstream_reports,
    )
    for label, report in upstream_reports:
        if report.get("artifact_kind") != "stage_b_false_positive_proxy_audit":
            continue
        inputs = report.get("inputs")
        if not isinstance(inputs, Mapping):
            raise RuntimeError(f"{label} inputs are absent")
        fp_identity = _artifact_identity_signature(
            inputs.get("stage_b_result_bag"), f"{label} result bag"
        )
        if fp_identity != actual_identity:
            raise RuntimeError(
                f"{label} full result-bag identity differs from current bag"
            )
    topic_digests = recomputed["semantic_contract"].get(
        "topic_semantic_stamp_sha256"
    )
    if not isinstance(topic_digests, Mapping) or any(
        topic_digests.get(topic) != canonical["semantic_stamp_sha256"]
        for topic in (CLUSTER_TOPIC, DETECTION_TOPIC, DIAGNOSTIC_TOPIC)
    ):
        raise RuntimeError("lineage topic semantic digests are not canonical")
    return canonical, {
        "actual_result_bag_identity": actual_identity,
        "recomputed_semantic_contract_equal": True,
        "lineage_topic_semantic_digests_equal": True,
    }


def load_bound_runtime_config(
    capture_path: Path,
    result_bag: Path,
    raw_bag: Path,
    *,
    preloaded_report: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate replay capture and parse its content-bound Stage-B YAML."""

    report = (
        _load_json_object(capture_path, "Stage-B capture report")
        if preloaded_report is None
        else preloaded_report
    )
    expected_header = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
    }
    for key, expected in expected_header.items():
        if report.get(key) != expected:
            raise RuntimeError(
                f"Stage-B capture report {key} differs from {expected!r}"
            )
    if _input_artifact_path(report.get("output_bag"), "capture output_bag") != (
        result_bag.resolve()
    ):
        raise RuntimeError("capture report is bound to a different result bag")
    inputs = report.get("inputs")
    if not isinstance(inputs, Mapping) or _input_artifact_path(
        inputs.get("raw_bag"), "capture raw_bag"
    ) != raw_bag.resolve():
        raise RuntimeError("capture report is bound to a different raw bag")
    runtime = report.get("runtime_binding")
    if not isinstance(runtime, Mapping):
        raise RuntimeError("capture report has no runtime_binding")

    segmentation_identity = _validate_bound_file_identity(
        runtime.get("segmentation_config"), "segmentation config"
    )
    vehicle_identity = _validate_bound_file_identity(
        runtime.get("vehicle_detection_config"),
        "vehicle-detection config",
    )
    package = runtime.get("runtime_package")
    executables = (
        package.get("executables") if isinstance(package, Mapping) else None
    )
    if not isinstance(executables, Mapping):
        raise RuntimeError("capture report has no runtime executable binding")
    vehicle_executable_identity = _validate_bound_file_identity(
        executables.get("vehicle_detection_node"),
        "vehicle_detection_node executable",
        invoked_path_required=True,
    )
    config_path = Path(vehicle_identity["path"])
    try:
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        parameters = document["laguna_vehicle_detection"]["ros__parameters"]
        estimator = parameters["estimator"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise RuntimeError(
            f"cannot parse bound vehicle-detection config: {error}"
        ) from error

    def finite_number(key: str) -> float:
        value = estimator.get(key) if isinstance(estimator, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(
                f"bound vehicle-detection config {key} is not numeric"
            )
        converted = float(value)
        if not math.isfinite(converted):
            raise RuntimeError(
                f"bound vehicle-detection config {key} is non-finite"
            )
        return converted

    enabled = (
        estimator.get("robust_size_gate_enabled")
        if isinstance(estimator, Mapping)
        else None
    )
    if not isinstance(enabled, bool):
        raise RuntimeError(
            "bound robust_size_gate_enabled must be a YAML boolean"
        )
    required = {
        "vehicle_length_m": finite_number("vehicle_length_m"),
        "vehicle_width_m": finite_number("vehicle_width_m"),
        "ego_rear_to_cg_x_m": finite_number("ego_rear_to_cg_x_m"),
        "maximum_operating_range_m": finite_number(
            "maximum_operating_range_m"
        ),
        "robust_size_gate_enabled": enabled,
        "robust_size_trim_fraction": finite_number(
            "robust_size_trim_fraction"
        ),
        "robust_size_hard_cap_scale": finite_number(
            "robust_size_hard_cap_scale"
        ),
    }
    if not all(
        math.isfinite(value)
        for key, value in required.items()
        if key != "robust_size_gate_enabled"
    ):
        raise RuntimeError("bound vehicle-detection geometry config is non-finite")
    return report, {
        "segmentation_config": segmentation_identity,
        "vehicle_detection_node": vehicle_executable_identity,
        "vehicle_detection_config": {
            **vehicle_identity,
            "estimator": required,
        },
    }


def load_fp_evidence(
    path: Path,
    result_bag: Path,
    *,
    preloaded_report: dict[str, Any] | None = None,
) -> tuple[dict[int, tuple[int, ...]], dict[str, Any]]:
    """Load exact emitted-label evidence and validate its source path."""

    report = (
        _load_json_object(path, "Stage-B FP evidence")
        if preloaded_report is None
        else preloaded_report
    )
    expected_header = {
        "schema_version": 2,
        "artifact_kind": "stage_b_false_positive_proxy_audit",
        "accepted": True,
        "failures": [],
        "verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
    }
    for key, expected in expected_header.items():
        if report.get(key) != expected:
            raise RuntimeError(
                f"Stage-B FP evidence {key} differs from {expected!r}"
            )
    contract = report.get("contract")
    configuration = report.get("configuration")
    source_binding = report.get("source_binding")
    result_integrity = report.get("result_integrity")
    if (
        not isinstance(contract, Mapping)
        or contract.get("temporal_contract") != "scan-end-offset-v1"
    ):
        raise RuntimeError("FP evidence temporal contract is not scan-end")
    expected_configuration = {
        "assume_single_opponent_no_other_on_track_obstacle": False,
        "known_untracked_observation_vehicle_present": True,
        "outside_id10_classification": "unresolved",
        "unresolved_reason": "known_untracked_observation_vehicle_present",
    }
    if not isinstance(configuration, Mapping) or any(
        configuration.get(key) != expected
        for key, expected in expected_configuration.items()
    ):
        raise RuntimeError("FP evidence is not the declared open-world policy")
    if (
        not isinstance(source_binding, Mapping)
        or source_binding.get("all_verified") is not True
    ):
        raise RuntimeError("FP evidence source binding is not verified")
    if (
        not isinstance(result_integrity, Mapping)
        or result_integrity.get("exact_stamp_multiset_join") is not True
        or result_integrity.get("temporal_contract")
        != "scan-end-offset-v1"
    ):
        raise RuntimeError("FP evidence result integrity is not exact/scan-end")
    inputs = report.get("inputs")
    if not isinstance(inputs, Mapping):
        raise RuntimeError("Stage-B FP evidence has no inputs object")
    embedded = inputs.get("stage_b_result_bag")
    embedded_identity = _artifact_identity_signature(
        embedded, "Stage-B FP result bag"
    )
    _artifact_identity_signature(
        inputs.get("raw_reference_bag"), "Stage-B FP raw bag"
    )
    if Path(embedded_identity["path"]).resolve() != result_bag.resolve():
        raise RuntimeError(
            "Stage-B FP evidence is bound to a different result bag: "
            f"{embedded_identity['path']}"
        )
    nominal = report.get("nominal")
    frames = nominal.get("frames") if isinstance(nominal, Mapping) else None
    if not isinstance(frames, list) or not frames:
        raise RuntimeError("Stage-B FP evidence has no nominal frames")
    by_stamp: dict[int, tuple[int, ...]] = {}
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise RuntimeError(f"FP frame {index} is not an object")
        stamp = int(frame["stamp_ns"])
        if stamp in by_stamp:
            raise RuntimeError(f"duplicate FP evidence stamp {stamp}")
        classifications = frame.get("classifications")
        if not isinstance(classifications, list):
            raise RuntimeError(f"FP frame {stamp} lacks classifications")
        labels = tuple(
            int(item["cluster_label"])
            for item in classifications
            if isinstance(item, Mapping)
        )
        if len(labels) != len(classifications):
            raise RuntimeError(f"FP frame {stamp} has invalid classification")
        if any(label < 0 for label in labels) or len(set(labels)) != len(labels):
            raise RuntimeError(f"FP frame {stamp} has invalid labels")
        by_stamp[stamp] = tuple(sorted(labels))
    return by_stamp, report


def _nonnegative_json_integer(value: Any) -> int | None:
    """Return a schema-exact non-negative JSON integer, or ``None``."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def _sum_sensor_visibility_points(frame: Mapping[str, Any]) -> int | None:
    direct_keys = (
        "authentic_visibility_roi_points",
        "stage_a_authentic_roi_points",
        "visibility_roi_points",
    )
    for key in direct_keys:
        if key in frame:
            raw_value = frame.get(key)
            if raw_value is None:
                return None
            value = _nonnegative_json_integer(raw_value)
            if value is None:
                raise RuntimeError(
                    f"{key} must be a non-negative integer or null"
                )
            return value
    sensors = frame.get("sensors")
    if not isinstance(sensors, Mapping) or not sensors:
        return None
    values: list[int] = []
    for sensor in sensors.values():
        if not isinstance(sensor, Mapping):
            return None
        raw_value = sensor.get("visibility_roi_points")
        if raw_value is None:
            return None
        value = _nonnegative_json_integer(raw_value)
        if value is None:
            raise RuntimeError(
                "sensor visibility_roi_points must be a non-negative "
                "integer or null"
            )
        values.append(value)
    return sum(values)


def load_raw_observability(
    path: Path,
    *,
    capture_path: Path,
    capture_report: Mapping[str, Any],
    capture_artifact_identity: Mapping[str, Any] | None = None,
    result_bag: Path,
    raw_bag: Path,
    config: LineageConfig,
    preloaded_report: dict[str, Any] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Load only schema-3 Stage-A-authentic visibility authority."""

    report = (
        _load_json_object(path, "raw-observability report")
        if preloaded_report is None
        else preloaded_report
    )
    qualification = report.get("visibility_qualification")
    configuration = report.get("configuration")
    inputs = report.get("inputs")
    authority = report.get("stage_a_capture_authority")
    if report.get("schema_version") != 3:
        raise RuntimeError("raw-observability report must use schema_version=3")
    if (
        not isinstance(qualification, Mapping)
        or qualification.get("mode") != "stage-a-authentic"
    ):
        raise RuntimeError(
            "raw-observability visibility mode must be stage-a-authentic"
        )
    if not isinstance(configuration, Mapping) or not isinstance(
        inputs, Mapping
    ):
        raise RuntimeError("raw-observability report contract is incomplete")
    roi = configuration.get("roi")
    authentic_config = configuration.get("stage_a_authentic_visibility")
    if not isinstance(roi, Mapping) or not isinstance(
        authentic_config, Mapping
    ):
        raise RuntimeError("raw-observability authentic config is absent")
    expected_numbers = {
        "vehicle_length_m": config.vehicle_length_m,
        "vehicle_width_m": config.vehicle_width_m,
        "visibility_longitudinal_padding_m": 0.0,
        "visibility_lateral_padding_m": 0.0,
        "minimum_noncollinear_transverse_rms_m": (
            config.minimum_noncollinear_transverse_rms_m
        ),
    }
    for key, expected in expected_numbers.items():
        value = roi.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isclose(
                float(value), expected, rel_tol=0.0, abs_tol=1.0e-12
            )
        ):
            raise RuntimeError(
                f"raw-observability ROI {key} differs from lineage config"
            )
    if roi.get("minimum_visibility_points") != (
        config.minimum_raw_visibility_points
    ):
        raise RuntimeError(
            "raw-observability minimum visibility points differs"
        )
    ego_offset = configuration.get("ego_rear_to_cg_x_m")
    if (
        isinstance(ego_offset, bool)
        or not isinstance(ego_offset, (int, float))
        or not math.isclose(
            float(ego_offset),
            config.ego_rear_to_cg_x_m,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        raise RuntimeError("raw-observability ego offset differs")
    if authentic_config.get("mode") != "stage-a-authentic":
        raise RuntimeError("raw-observability authentic config mode differs")
    for key, expected in (
        ("target_max_side_gap_s", config.target_maximum_side_gap_s),
        ("ego_max_side_gap_s", config.ego_maximum_side_gap_s),
    ):
        observed = configuration.get(key)
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isclose(
                float(observed), expected, rel_tol=0.0, abs_tol=1.0e-12
            )
        ):
            raise RuntimeError(f"raw-observability {key} differs")

    expected_authority = {
        "binding_kind": "accepted_stage_b_window_capture_report",
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "execution_status": "CAPTURE_COMPLETE",
        "accepted": True,
    }
    if not isinstance(authority, Mapping) or any(
        authority.get(key) != expected
        for key, expected in expected_authority.items()
    ):
        raise RuntimeError(
            "raw-observability Stage-A capture authority is not accepted"
        )
    resolved_capture = capture_path.resolve(
        strict=capture_artifact_identity is None
    )
    capture_identity = (
        _regular_file_identity(capture_path, "Stage-B capture report")
        if capture_artifact_identity is None
        else capture_artifact_identity
    )
    captured_path = _input_artifact_path(
        capture_identity, "consumed Stage-B capture report"
    )
    captured_sha = capture_identity.get("sha256")
    if (
        captured_path != resolved_capture
        or not isinstance(captured_sha, str)
        or len(captured_sha) != 64
    ):
        raise RuntimeError("consumed capture-report identity is invalid")
    if (
        _input_artifact_path(
            authority.get("capture_report_path"),
            "raw-observability capture report",
        )
        != resolved_capture
        or authority.get("capture_report_sha256")
        != captured_sha
    ):
        raise RuntimeError(
            "raw-observability capture-report path/SHA differs from CLI"
        )
    capture_inputs = capture_report.get("inputs")
    if not isinstance(capture_inputs, Mapping):
        raise RuntimeError("capture report inputs are absent")
    decoded_bag = _input_artifact_path(
        inputs.get("decoded_perception_ws_bag"),
        "raw-observability decoded source",
    )
    expected_paths = {
        "output_bag": result_bag.resolve(),
        "raw_bag": raw_bag.resolve(),
        "decoded_bag": decoded_bag,
    }
    for key, expected in expected_paths.items():
        observed = _input_artifact_path(
            authority.get(key), f"raw-observability authority {key}"
        )
        if observed != expected:
            raise RuntimeError(
                f"raw-observability authority {key} differs from CLI"
            )
    if _input_artifact_path(
        capture_inputs.get("decoded_bag"), "capture decoded_bag"
    ) != decoded_bag:
        raise RuntimeError(
            "raw-observability decoded bag differs from capture"
        )
    runtime_authority = authority.get("stage_a_runtime_authority")
    configured_reconstruction = (
        runtime_authority.get("configured_reconstruction")
        if isinstance(runtime_authority, Mapping)
        else None
    )
    if (
        not isinstance(runtime_authority, Mapping)
        or runtime_authority.get("authoritative") is not True
        or not isinstance(runtime_authority.get("authority_scope"), str)
        or not runtime_authority.get("authority_scope")
        or not isinstance(configured_reconstruction, Mapping)
        or not configured_reconstruction
    ):
        raise RuntimeError(
            "raw-observability Stage-A runtime authority is incomplete"
        )
    timestamp_config = configuration.get("timestamp_alignment")
    if not isinstance(timestamp_config, Mapping):
        raise RuntimeError("raw-observability timestamp config is absent")
    if authentic_config.get("deskew_reference") != timestamp_config.get(
        "resolved_stage_a_stamp_mode"
    ):
        raise RuntimeError(
            "raw-observability deskew/reference config differs"
        )
    expected_reconstruction = {
        "stage_a_header_sync_tolerance_ns": timestamp_config.get(
            "stage_a_header_sync_tolerance_ns"
        ),
        "stage_a_sync_queue_size": timestamp_config.get(
            "stage_a_sync_queue_size"
        ),
        "minimum_existence_probability_uint8": timestamp_config.get(
            "minimum_existence_probability_uint8"
        ),
        "maximum_capture_span_ns": timestamp_config.get(
            "maximum_capture_span_ns"
        ),
        "stage_a_stamp_mode": timestamp_config.get(
            "resolved_stage_a_stamp_mode"
        ),
        "motion_bucket_width_ns": authentic_config.get(
            "motion_bucket_width_ns"
        ),
        "ego_maximum_side_gap_ns": int(
            round(config.ego_maximum_side_gap_s * NS_PER_SECOND)
        ),
        "ego_rear_to_cg_x_m": config.ego_rear_to_cg_x_m,
        "range_image_rows": authentic_config.get("range_image_rows"),
        "range_image_columns": authentic_config.get(
            "range_image_columns"
        ),
        "range_image_minimum_azimuth_rad": authentic_config.get(
            "range_image_minimum_azimuth_rad"
        ),
        "range_image_maximum_azimuth_rad": authentic_config.get(
            "range_image_maximum_azimuth_rad"
        ),
        "range_image_wrap_azimuth": False,
        "motion_compensation_enabled": True,
    }
    assert isinstance(configured_reconstruction, Mapping)
    for key, expected in expected_reconstruction.items():
        observed = configured_reconstruction.get(key)
        if isinstance(expected, float):
            matches = isinstance(observed, (int, float)) and not isinstance(
                observed, bool
            ) and math.isclose(
                float(observed), expected, rel_tol=0.0, abs_tol=1.0e-12
            )
        else:
            matches = observed == expected and expected is not None
        if not matches:
            raise RuntimeError(
                "raw-observability configured reconstruction differs: "
                f"{key}"
            )
    overrides = runtime_authority.get("stage_a_parameter_overrides")
    if (
        not isinstance(overrides, Mapping)
        or overrides.get("raw_authentic_boundary_affected") is not False
        or not isinstance(overrides.get("effective_values"), Mapping)
        or not isinstance(overrides.get("explicit_overrides"), Mapping)
    ):
        raise RuntimeError(
            "raw-observability Stage-A override authority is invalid"
        )
    raw_stage_a_config = _validate_authority_file_identity(
        runtime_authority.get("segmentation_config"),
        "segmentation config",
    )
    raw_stage_a_executable = _validate_authority_file_identity(
        runtime_authority.get("segmentation_executable"),
        "segmentation executable",
    )
    capture_runtime = capture_report.get("runtime_binding")
    package = (
        capture_runtime.get("runtime_package")
        if isinstance(capture_runtime, Mapping)
        else None
    )
    executables = (
        package.get("executables") if isinstance(package, Mapping) else None
    )
    if not isinstance(capture_runtime, Mapping) or not isinstance(
        executables, Mapping
    ):
        raise RuntimeError("capture Stage-A runtime binding is absent")
    capture_stage_a_config = _validate_bound_file_identity(
        capture_runtime.get("segmentation_config"),
        "segmentation config",
    )
    capture_stage_a_executable = _validate_bound_file_identity(
        executables.get("segmentation_node"),
        "segmentation_node executable",
        invoked_path_required=True,
    )
    for label, first, second in (
        (
            "segmentation config",
            raw_stage_a_config,
            capture_stage_a_config,
        ),
        (
            "segmentation executable",
            raw_stage_a_executable,
            capture_stage_a_executable,
        ),
    ):
        if any(
            first[key] != second[key]
            for key in ("path", "size_bytes", "sha256")
        ):
            raise RuntimeError(
                f"raw-observability {label} differs from capture"
            )

    frames = report.get("frames")
    if not isinstance(frames, list) or not frames:
        raise RuntimeError("raw-observability report has no frames")
    by_stamp: dict[int, dict[str, Any]] = {}
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise RuntimeError(f"raw-observability frame {index} is invalid")
        stamp = int(frame["stamp_ns"])
        if stamp in by_stamp:
            raise RuntimeError(f"duplicate raw-observability stamp {stamp}")
        raw_points = frame.get("raw_roi_points")
        if raw_points is not None and _nonnegative_json_integer(
            raw_points
        ) is None:
            raise RuntimeError(f"invalid raw_roi_points at stamp {stamp}")
        normalized = dict(frame)
        if not isinstance(frame.get("S_authentic_complete"), bool) or not (
            isinstance(frame.get("S_visible"), bool)
        ):
            raise RuntimeError(
                f"raw-observability authentic state missing at {stamp}"
            )
        authentic_points = _sum_sensor_visibility_points(frame)
        if frame["S_authentic_complete"] and (
            authentic_points is None or authentic_points < 0
        ):
            raise RuntimeError(
                f"raw-observability authentic points missing at {stamp}"
            )
        rms_value = frame.get("noncollinear_transverse_rms_m")
        if rms_value is None:
            transverse_rms_m = None
        elif (
            isinstance(rms_value, bool)
            or not isinstance(rms_value, (int, float))
            or not math.isfinite(float(rms_value))
            or float(rms_value) < 0.0
        ):
            raise RuntimeError(
                "invalid noncollinear_transverse_rms_m at stamp "
                f"{stamp}"
            )
        else:
            transverse_rms_m = float(rms_value)
        expected_visible = bool(
            frame["S_authentic_complete"]
            and authentic_points is not None
            and authentic_points >= config.minimum_raw_visibility_points
            and transverse_rms_m is not None
            and transverse_rms_m
            >= config.minimum_noncollinear_transverse_rms_m
        )
        if frame["S_visible"] is not expected_visible:
            raise RuntimeError(
                "raw-observability S_visible formula differs at stamp "
                f"{stamp}"
            )
        normalized["source_authentic_roi_points"] = authentic_points
        normalized["source_authentic_complete"] = frame[
            "S_authentic_complete"
        ]
        normalized["source_authentic_visible"] = frame["S_visible"]
        normalized["source_authentic_transverse_rms_m"] = (
            transverse_rms_m
        )
        by_stamp[stamp] = normalized
    return by_stamp, report


def load_raw_truth(
    raw_bag: Path,
    requested_stamps: Sequence[int],
    config: LineageConfig,
) -> TruthContext:
    """Read bounded target and ego truth samples from a raw information MCAP."""

    if not requested_stamps:
        raise RuntimeError("no semantic stamps were requested")
    target, ego = read_truth_samples(
        raw_bag,
        min(requested_stamps),
        max(requested_stamps),
        config.target_id,
    )
    return TruthContext(
        source="raw_reference_bag",
        target_samples=_deduplicate_pose_samples(target),
        ego_samples=_deduplicate_pose_samples(ego),
    )


def _target_at_header(
    stamp_ns: int, truth: TruthContext, config: LineageConfig
) -> tuple[Pose2 | None, Pose2 | None]:
    target = truth.target_at(
        np.asarray([stamp_ns], dtype=np.int64),
        config.target_maximum_side_gap_s,
    )
    ego = truth.ego_at_header(stamp_ns, config.ego_maximum_side_gap_s)
    if ego is None or not bool(target.valid[0]):
        return None, ego
    target_map = InterpolatedPoses(
        target.x[:1], target.y[:1], target.yaw[:1], target.valid[:1]
    )
    x, y, yaw = target_in_header_base_arrays(
        target_map, ego, config.ego_rear_to_cg_x_m
    )
    return Pose2(float(x[0]), float(y[0]), float(yaw[0])), ego


def analyze_cloud_frame(
    stamp_ns: int,
    points: ClusteredPoints,
    emitted_labels: Sequence[int],
    raw_frame: Mapping[str, Any],
    truth: TruthContext,
    config: LineageConfig,
    evaluation_frame: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute one exact-label evidence lineage frame."""

    planar_inside, inside, invalid_truth_points, ego = target_footprint_masks(
        points, stamp_ns, truth, config
    )
    target_at_header, _ = _target_at_header(stamp_ns, truth, config)
    raw_points_value = raw_frame.get("raw_roi_points")
    raw_points = int(raw_points_value) if raw_points_value is not None else None
    raw_reference = bool(raw_frame.get("S_ref", False))
    decoded_complete = bool(raw_frame.get("S_decoded_complete", False))
    raw_visible = bool(
        raw_reference
        and decoded_complete
        and raw_points is not None
        and raw_points >= config.minimum_raw_visibility_points
    )
    source_authentic_points = raw_frame.get("source_authentic_roi_points")
    source_authentic_complete = raw_frame.get("source_authentic_complete")
    source_authentic_visible = raw_frame.get("source_authentic_visible")
    if not isinstance(source_authentic_complete, bool) or not isinstance(
        source_authentic_visible, bool
    ):
        raise RuntimeError(
            f"frame {stamp_ns} lacks Stage-A-authentic visibility"
        )
    lineage_visibility_source = "stage_a_authentic_S_visible"
    lineage_visibility_resolved = source_authentic_complete
    lineage_visible = bool(
        source_authentic_complete and source_authentic_visible
    )
    clustered_points = int(np.count_nonzero(planar_inside))
    height_consistent_clustered_points = int(np.count_nonzero(inside))
    clustered_visible = (
        clustered_points >= config.minimum_clustered_visibility_points
    )
    label_counts: Counter[int] = Counter(
        int(value) for value in points.label[planar_inside]
    )
    height_consistent_label_counts: Counter[int] = Counter(
        int(value) for value in points.label[inside]
    )
    target_labels = tuple(
        label
        for label, count in sorted(label_counts.items())
        if count >= config.minimum_same_label_points
    )
    height_consistent_target_labels = tuple(
        label
        for label, count in sorted(height_consistent_label_counts.items())
        if count >= config.minimum_same_label_points
    )
    emitted = tuple(sorted(int(label) for label in emitted_labels))
    same_labels = tuple(sorted(set(target_labels) & set(emitted)))
    height_consistent_same_labels = tuple(
        sorted(set(height_consistent_target_labels) & set(emitted))
    )
    a_label_present = bool(target_labels)
    target_family_any_label_emitted = bool(same_labels)
    height_consistent_target_family_any_label_emitted = bool(
        height_consistent_same_labels
    )
    truth_complete = ego is not None and invalid_truth_points == 0

    if not lineage_visibility_resolved:
        category = "lineage_visibility_unresolved"
    elif not lineage_visible:
        category = "lineage_not_visible"
    elif not truth_complete:
        category = "lineage_visible_point_time_truth_incomplete"
    elif not clustered_visible:
        category = "lineage_visible_stage_a_clustered_not_visible"
    elif not a_label_present:
        category = "lineage_visible_clustered_visible_no_a_label"
    elif target_family_any_label_emitted:
        category = "lineage_visible_a_label_b_same_label"
    else:
        category = "lineage_visible_a_label_b_drop"

    geometry_by_label = {
        label: cluster_geometry(points, label, planar_inside, config)
        for label in target_labels
    }
    height_consistent_geometry_by_label = {
        label: cluster_geometry(points, label, inside, config)
        for label in height_consistent_target_labels
    }
    primary_label = (
        min(
            target_labels,
            key=lambda label: (
                -label_counts[label],
                -geometry_by_label[label]["target_footprint_purity"],
                label,
            ),
        )
        if target_labels
        else None
    )
    dominant_same_label_emitted = bool(
        primary_label is not None and primary_label in emitted
    )
    height_consistent_primary_label = (
        min(
            height_consistent_target_labels,
            key=lambda label: (
                -height_consistent_label_counts[label],
                -height_consistent_geometry_by_label[label][
                    "target_footprint_purity"
                ],
                label,
            ),
        )
        if height_consistent_target_labels
        else None
    )
    height_consistent_dominant_same_label_emitted = bool(
        height_consistent_primary_label is not None
        and height_consistent_primary_label in emitted
    )
    broad_matched = None
    if evaluation_frame is not None:
        association = evaluation_frame.get("association")
        if isinstance(association, Mapping):
            broad_matched = bool(association.get("matched", False))

    if target_at_header is not None:
        target_x = target_at_header.x
        target_y = target_at_header.y
        target_yaw = target_at_header.yaw
        x_bin = signed_x_bin(target_x)
    else:
        target_value = raw_frame.get("target")
        target_x = (
            float(target_value["x_m"])
            if isinstance(target_value, Mapping)
            and isinstance(target_value.get("x_m"), (int, float))
            else None
        )
        target_y = None
        target_yaw = None
        x_bin = (
            str(target_value["signed_x_bin_m"])
            if isinstance(target_value, Mapping)
            and isinstance(target_value.get("signed_x_bin_m"), str)
            else signed_x_bin(target_x)
            if target_x is not None
            else "unresolved"
        )

    return {
        "stamp_ns": int(stamp_ns),
        "signed_x_bin_m": x_bin,
        "target_at_header": {
            "x_m": target_x,
            "y_m": target_y,
            "yaw_rad": target_yaw,
        },
        "raw_visibility": {
            "reference_resolved": raw_reference,
            "decoded_complete": decoded_complete,
            "roi_points": raw_points,
            "visible": raw_visible,
        },
        "source_stage_a_authentic_visibility": {
            "available": source_authentic_visible is not None,
            "complete": source_authentic_complete,
            "roi_points": (
                int(source_authentic_points)
                if source_authentic_points is not None
                else None
            ),
            "visible": source_authentic_visible,
        },
        "lineage_visibility": {
            "denominator_source": lineage_visibility_source,
            "resolved": lineage_visibility_resolved,
            "visible": lineage_visible,
        },
        "stage_a_clustered_visibility": {
            "cloud_points": len(points.x),
            "target_footprint_points": clustered_points,
            "visible": clustered_visible,
            "height_consistent_sensitivity_target_footprint_points": (
                height_consistent_clustered_points
            ),
            "point_time_truth_invalid_points": invalid_truth_points,
            "point_time_truth_complete": truth_complete,
        },
        "stage_a_target_family_labels": [
            {
                "cluster_label": label,
                "target_footprint_points": label_counts[label],
                "cluster_total_points": int(
                    np.count_nonzero(points.label == label)
                ),
                "emitted_by_stage_b": label in emitted,
            }
            for label in target_labels
        ],
        "height_consistent_sensitivity_target_family_labels": [
            {
                "cluster_label": label,
                "target_footprint_points": (
                    height_consistent_label_counts[label]
                ),
                "cluster_total_points": int(
                    np.count_nonzero(points.label == label)
                ),
                "emitted_by_stage_b": label in emitted,
            }
            for label in height_consistent_target_labels
        ],
        "stage_a_label_present": a_label_present,
        "stage_b_emitted_labels": list(emitted),
        "stage_b_same_target_family_labels": list(same_labels),
        "target_family_any_label_emitted": (
            target_family_any_label_emitted
        ),
        "height_consistent_sensitivity_target_family_any_label_emitted": (
            height_consistent_target_family_any_label_emitted
        ),
        "height_consistent_sensitivity_same_target_family_labels": list(
            height_consistent_same_labels
        ),
        "dominant_target_label": primary_label,
        "dominant_same_label_emitted": dominant_same_label_emitted,
        "height_consistent_sensitivity_dominant_target_label": (
            height_consistent_primary_label
        ),
        "height_consistent_sensitivity_dominant_same_label_emitted": (
            height_consistent_dominant_same_label_emitted
        ),
        "dominant_target_label_geometry": (
            geometry_by_label[primary_label]
            if primary_label is not None
            else None
        ),
        "all_target_label_geometry": [
            geometry_by_label[label] for label in target_labels
        ],
        "broad_cartesian_association_matched": broad_matched,
        "broad_association_substituted_exact_label_miss": bool(
            broad_matched
            and lineage_visible
            and a_label_present
            and not target_family_any_label_emitted
        ),
        "lineage_category": category,
    }


def _distribution(values: Iterable[int | float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "p95": None,
            "maximum": None,
        }
    return {
        "count": int(len(array)),
        "minimum": float(np.min(array)),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95, method="linear")),
        "maximum": float(np.max(array)),
    }


def _summarize_frames(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    categories = Counter(str(frame["lineage_category"]) for frame in frames)
    raw_visible = [
        frame for frame in frames if frame["raw_visibility"]["visible"]
    ]
    primary_visible = [
        frame for frame in frames if frame["lineage_visibility"]["visible"]
    ]
    lineage_eligible = [
        frame
        for frame in primary_visible
        if frame["stage_a_clustered_visibility"][
            "point_time_truth_complete"
        ]
    ]
    truth_complete = [
        frame
        for frame in primary_visible
        if frame["stage_a_clustered_visibility"][
            "point_time_truth_complete"
        ]
    ]
    with_a_label = [
        frame for frame in lineage_eligible if frame["stage_a_label_present"]
    ]
    family_same_label = [
        frame
        for frame in with_a_label
        if frame["target_family_any_label_emitted"]
    ]
    b_drop = [
        frame
        for frame in with_a_label
        if not frame["target_family_any_label_emitted"]
    ]
    dominant_same_label = [
        frame for frame in with_a_label if frame["dominant_same_label_emitted"]
    ]
    family_fragment_substitutions = [
        frame
        for frame in with_a_label
        if frame["target_family_any_label_emitted"]
        and not frame["dominant_same_label_emitted"]
    ]
    height_consistent_family_same_label = [
        frame
        for frame in lineage_eligible
        if frame[
            "height_consistent_sensitivity_target_family_any_label_emitted"
        ]
    ]
    planar_only_height_inconsistent = [
        frame
        for frame in lineage_eligible
        if frame["target_family_any_label_emitted"]
        and not frame[
            "height_consistent_sensitivity_target_family_any_label_emitted"
        ]
    ]
    no_a_label = [
        frame for frame in lineage_eligible if not frame["stage_a_label_present"]
    ]
    source_authentic_available = [
        frame
        for frame in frames
        if frame["source_stage_a_authentic_visibility"]["available"]
    ]
    broad_substitutions = sum(
        bool(frame["broad_association_substituted_exact_label_miss"])
        for frame in frames
    )
    raw_invisible_broad_matches = sum(
        bool(frame["broad_cartesian_association_matched"])
        and not bool(frame["raw_visibility"]["visible"])
        for frame in frames
    )
    denominator_sources = Counter(
        str(frame["lineage_visibility"]["denominator_source"])
        for frame in frames
    )
    return {
        "frames": len(frames),
        "lineage_category_counts": dict(sorted(categories.items())),
        "raw_visible_frames": len(raw_visible),
        "lineage_denominator_source_counts": dict(
            sorted(denominator_sources.items())
        ),
        "lineage_visible_frames": len(primary_visible),
        "point_time_truth_complete_given_lineage_visible": (
            len(truth_complete)
        ),
        "point_time_truth_complete_primary_denominator_frames": len(
            lineage_eligible
        ),
        "source_stage_a_authentic_visibility": {
            "available_frames": len(source_authentic_available),
            "visible_frames": sum(
                frame["source_stage_a_authentic_visibility"]["visible"]
                is True
                for frame in source_authentic_available
            ),
        },
        "stage_a_clustered_visible_given_lineage_visible": sum(
            frame["stage_a_clustered_visibility"]["visible"]
            for frame in lineage_eligible
        ),
        "a_label_present_given_lineage_visible": len(with_a_label),
        "a_label_absent_given_lineage_visible": len(no_a_label),
        "target_family_any_label_given_lineage_visible": (
            len(family_same_label)
        ),
        "target_family_any_label_rate_given_lineage_visible": (
            len(family_same_label) / len(lineage_eligible)
            if lineage_eligible
            else None
        ),
        "target_family_any_label_rate_given_a_label": (
            len(family_same_label) / len(with_a_label)
            if with_a_label
            else None
        ),
        "dominant_same_label_given_lineage_visible": len(
            dominant_same_label
        ),
        "dominant_same_label_rate_given_a_label": (
            len(dominant_same_label) / len(with_a_label)
            if with_a_label
            else None
        ),
        "dominant_dropped_but_target_family_fragment_emitted": (
            len(family_fragment_substitutions)
        ),
        "height_consistent_sensitivity_family_any_label_given_lineage_visible": (
            len(height_consistent_family_same_label)
        ),
        "paper_primary_family_emitted_but_height_sensitivity_rejects": (
            len(planar_only_height_inconsistent)
        ),
        "target_family_b_drop_given_a_label": len(b_drop),
        "broad_cartesian_substitution_of_exact_label_miss": (
            broad_substitutions
        ),
        "broad_cartesian_match_while_raw_not_visible": (
            raw_invisible_broad_matches
        ),
        "raw_roi_points_given_raw_visible": _distribution(
            frame["raw_visibility"]["roi_points"] for frame in raw_visible
        ),
        "stage_a_clustered_target_points_given_lineage_visible": _distribution(
            frame["stage_a_clustered_visibility"]["target_footprint_points"]
            for frame in lineage_eligible
        ),
        "stage_a_clustered_target_points_when_no_a_label": _distribution(
            frame["stage_a_clustered_visibility"]["target_footprint_points"]
            for frame in no_a_label
        ),
        "b_drop_dominant_label_inside_points": _distribution(
            frame["dominant_target_label_geometry"][
                "target_footprint_points"
            ]
            for frame in b_drop
            if frame["dominant_target_label_geometry"] is not None
        ),
        "b_drop_dominant_label_total_points": _distribution(
            frame["dominant_target_label_geometry"]["cluster_total_points"]
            for frame in b_drop
            if frame["dominant_target_label_geometry"] is not None
        ),
        "b_drop_dominant_reason_counts": dict(
            sorted(
                Counter(
                    frame["dominant_target_label_geometry"][
                        "inferred_drop_reason"
                    ]
                    for frame in b_drop
                    if frame["dominant_target_label_geometry"] is not None
                ).items()
            )
        ),
    }


def build_report(
    frames: Sequence[dict[str, Any]],
    config: LineageConfig,
    inputs: Mapping[str, str | None],
    input_artifact_identities: Mapping[str, Mapping[str, Any]],
    result_binding: tuple[str, str],
    truth_source: str,
    bag_integrity: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the stable JSON report from exact-stamp frame evidence."""

    ordered = sorted(frames, key=lambda frame: int(frame["stamp_ns"]))
    bins: dict[str, list[dict[str, Any]]] = {}
    for frame in ordered:
        bins.setdefault(str(frame["signed_x_bin_m"]), []).append(frame)
    signed_bins = {
        name: _summarize_frames(items)
        for name, items in sorted(bins.items())
    }
    b_drop_frames = [
        frame
        for frame in ordered
        if frame["lineage_category"] == "lineage_visible_a_label_b_drop"
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "contract": {
            "scope": "OFFLINE_TARGET_LINEAGE_AUDIT",
            "planar_target_state": "{x,y,psi,W,L}",
            "point_truth_time": "cloud_header_plus_relative_time_s",
            "point_frame": "deskewed_scan_end_base_link",
            "paper_planar_target_membership": (
                "capture_time_oriented_xy_footprint_proxy_zero_padding"
            ),
            "height_consistent_sensitivity_target_membership": (
                "paper_planar_footprint_plus_offline_z_prism"
            ),
            "paper_primary_membership_uses_height_gate": False,
            "paper_primary_membership_uses_padding": False,
            "stage_a_to_stage_b_identity": "exact_cluster_label",
            "broad_cartesian_association_is_semantic_truth": False,
            "gt_used_online": False,
            "runtime_or_configuration_changed": False,
            "target_count_or_direction_cap_added": False,
        },
        "inputs": dict(inputs),
        "input_artifact_identities": {
            name: dict(identity)
            for name, identity in sorted(input_artifact_identities.items())
        },
        "result_binding": {
            "aggregate_sha256": result_binding[0],
            "semantic_stamp_sha256": result_binding[1],
        },
        "truth_source": truth_source,
        "configuration": {
            "target_id": config.target_id,
            "ego_rear_to_cg_x_m": config.ego_rear_to_cg_x_m,
            "vehicle_length_m": config.vehicle_length_m,
            "vehicle_width_m": config.vehicle_width_m,
            "longitudinal_padding_m": config.longitudinal_padding_m,
            "lateral_padding_m": config.lateral_padding_m,
            "height_consistency_sensitivity": {
                "minimum_z_m": config.minimum_z_m,
                "maximum_z_m": config.maximum_z_m,
            },
            "minimum_raw_visibility_points": (
                config.minimum_raw_visibility_points
            ),
            "minimum_noncollinear_transverse_rms_m": (
                config.minimum_noncollinear_transverse_rms_m
            ),
            "minimum_clustered_visibility_points": (
                config.minimum_clustered_visibility_points
            ),
            "minimum_same_label_points": config.minimum_same_label_points,
            "target_maximum_side_gap_s": (
                config.target_maximum_side_gap_s
            ),
            "ego_maximum_side_gap_s": config.ego_maximum_side_gap_s,
            "maximum_point_past_offset_s": (
                config.maximum_point_past_offset_s
            ),
            "maximum_point_future_offset_s": (
                config.maximum_point_future_offset_s
            ),
            "robust_size_trim_fraction": config.robust_size_trim_fraction,
            "robust_size_hard_cap_scale": (
                config.robust_size_hard_cap_scale
            ),
            "robust_size_gate_enabled": config.robust_size_gate_enabled,
            "maximum_operating_range_m": (
                config.maximum_operating_range_m
            ),
            "runtime_geometry_config_bound": (
                config.runtime_geometry_config_bound
            ),
            "runtime_binary_identity_bound": (
                config.runtime_binary_identity_bound
            ),
            "runtime_diagnostics_bound": config.runtime_diagnostics_bound,
        },
        "integrity": dict(bag_integrity),
        "aggregate": _summarize_frames(ordered),
        "signed_x_bins_m": signed_bins,
        "b_drop_frames": b_drop_frames,
        "frames": ordered,
        "limitations": [
            (
                "The target footprint is a pose-aligned proxy; Laguna has no "
                "point-level semantic ground truth."
            ),
            (
                "The paper-primary footprint is planar with exactly zero "
                "padding; the offline z prism is reported only as a "
                "height-consistency sensitivity."
            ),
            (
                "The primary denominator requires schema-3 Stage-A-authentic "
                "visibility and complete target/ego truth at every clustered "
                "point capture time; no legacy or partial-truth fallback is "
                "permitted."
            ),
            (
                "A size predicate cannot establish the observed drop cause "
                "because the per-label preceding track gate is not captured; "
                "only earlier ordered gates may be marked proven."
            ),
            (
                "The Cybertruck has no truth and is never classified as a "
                "false positive by this audit."
            ),
        ],
    }


def audit_result_bag(
    result_bag: Path,
    fp_labels: Mapping[int, tuple[int, ...]],
    raw_frames: Mapping[int, Mapping[str, Any]],
    truth: TruthContext,
    config: LineageConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any], LineageConfig]:
    """Stream and close the exact cluster/detection/diagnostic cohort."""

    reader, topic_types, deserialize_message, get_message = _open_reader(
        result_bag
    )
    expected = {
        CLUSTER_TOPIC: POINTCLOUD_TYPE,
        DETECTION_TOPIC: POINTCLOUD_TYPE,
        DIAGNOSTIC_TOPIC: DIAGNOSTIC_TYPE,
    }
    for topic, expected_type in expected.items():
        actual = topic_types.get(topic)
        if actual != expected_type:
            raise RuntimeError(
                f"{topic} has type {actual!r}, expected {expected_type!r}"
            )
    message_classes = {
        topic: get_message(type_name) for topic, type_name in expected.items()
    }
    rosbag2_py = sys.modules.get("rosbag2_py")
    if rosbag2_py is None:
        import rosbag2_py as imported_rosbag2_py

        rosbag2_py = imported_rosbag2_py
    reader.set_filter(
        rosbag2_py.StorageFilter(topics=list(expected))
    )
    cluster_stamps: list[int] = []
    cluster_seen: set[int] = set()
    cluster_points: dict[int, ClusteredPoints] = {}
    detection_labels: dict[int, tuple[int, ...]] = {}
    detection_stamps: list[int] = []
    diagnostic_values: dict[int, dict[str, str]] = {}
    diagnostic_stamps: list[int] = []
    try:
        while reader.has_next():
            topic, serialized, _ = reader.read_next()
            message = deserialize_message(serialized, message_classes[topic])
            stamp = ros_stamp_ns(message.header.stamp)
            if topic == DETECTION_TOPIC:
                if stamp in detection_labels:
                    raise RuntimeError(f"duplicate detection stamp {stamp}")
                detection_stamps.append(stamp)
                detection_labels[stamp] = tuple(
                    sorted(validate_detection_runtime_geometry(message, config))
                )
                continue
            if topic == DIAGNOSTIC_TOPIC:
                if stamp in diagnostic_values:
                    raise RuntimeError(f"duplicate diagnostic stamp {stamp}")
                diagnostic_stamps.append(stamp)
                diagnostic_values[stamp] = validate_runtime_diagnostics(
                    message, config
                )
                continue
            if topic != CLUSTER_TOPIC:
                continue
            if stamp in cluster_seen:
                raise RuntimeError(f"duplicate clustered cloud stamp {stamp}")
            cluster_seen.add(stamp)
            cluster_stamps.append(stamp)
            if stamp not in fp_labels:
                raise RuntimeError(f"cluster stamp {stamp} absent from FP evidence")
            raw_frame = raw_frames.get(stamp)
            if raw_frame is None:
                raise RuntimeError(
                    f"cluster stamp {stamp} absent from raw observability"
                )
            cluster_points[stamp] = clustered_points_from_cloud(message)
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize Stage-B result bag {result_bag}: {error}"
        ) from error

    expected_sequence = list(fp_labels)
    expected_stamps = set(expected_sequence)
    raw_sequence = list(raw_frames)
    failures: list[str] = []
    for name, sequence in (
        ("clustered cloud", cluster_stamps),
        ("detection cloud", detection_stamps),
        ("vehicle-detection diagnostics", diagnostic_stamps),
        ("raw observability", raw_sequence),
    ):
        stamps = set(sequence)
        missing = expected_stamps - stamps
        extra = stamps - expected_stamps
        if missing or extra or sequence != expected_sequence:
            failures.append(
                f"{name} stamp sequence mismatch: missing={len(missing)}, "
                f"extra={len(extra)}, order_equal="
                f"{sequence == expected_sequence}"
            )
    label_mismatches = [
        stamp
        for stamp in sorted(expected_stamps & set(detection_stamps))
        if detection_labels[stamp] != fp_labels[stamp]
    ]
    if label_mismatches:
        failures.append(
            "detection-cloud/FP-evidence label mismatch at "
            f"{len(label_mismatches)} stamps"
        )
    diagnostic_config_drift = [
        stamp
        for stamp in diagnostic_stamps[1:]
        if diagnostic_values[stamp]
        != diagnostic_values[diagnostic_stamps[0]]
    ]
    if diagnostic_config_drift:
        failures.append(
            "vehicle-detection runtime diagnostic parameters drifted at "
            f"{len(diagnostic_config_drift)} stamps"
        )
    if failures:
        raise RuntimeError("; ".join(failures))
    proof_config = replace(config, runtime_diagnostics_bound=True)
    proof_config.validate()
    frames = [
        analyze_cloud_frame(
            stamp,
            cluster_points[stamp],
            fp_labels[stamp],
            raw_frames[stamp],
            truth,
            proof_config,
        )
        for stamp in cluster_stamps
    ]
    incomplete_primary_truth = [
        int(frame["stamp_ns"])
        for frame in frames
        if frame["lineage_visibility"]["visible"]
        and not frame["stage_a_clustered_visibility"][
            "point_time_truth_complete"
        ]
    ]
    if incomplete_primary_truth:
        raise RuntimeError(
            "primary lineage has incomplete point-time truth at "
            f"{len(incomplete_primary_truth)} stamps"
        )
    return frames, {
        "exact_stamp_join": True,
        "clustered_cloud_frames": len(cluster_stamps),
        "detection_cloud_frames": len(detection_stamps),
        "vehicle_detection_diagnostic_frames": len(diagnostic_stamps),
        "fp_evidence_frames": len(fp_labels),
        "raw_observability_frames": len(raw_frames),
        "detection_fp_label_multiset_equal": True,
        "detection_fixed_geometry_config_equal": True,
        "runtime_diagnostics_config_equal": True,
        "runtime_diagnostic_parameters": (
            diagnostic_values[diagnostic_stamps[0]]
            if diagnostic_stamps
            else None
        ),
        "primary_lineage_point_time_truth_complete": True,
    }, proof_config


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-b-result-bag",
        type=Path,
        required=True,
        help="Existing 600-frame Stage-B rosbag2 directory or MCAP",
    )
    parser.add_argument(
        "--stage-b-fp-evidence",
        type=Path,
        required=True,
        help="Existing audit_stage_b_false_positive_proxy JSON",
    )
    parser.add_argument(
        "--raw-observability-report",
        type=Path,
        required=True,
        help="Existing independent raw-return observability JSON",
    )
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="Canonical Stage-B result manifest",
    )
    parser.add_argument(
        "--capture-report",
        type=Path,
        required=True,
        help="Accepted replay capture report binding runtime configs",
    )
    parser.add_argument(
        "--raw-reference-bag",
        type=Path,
        required=True,
        help="Authoritative raw information MCAP containing target/ego truth",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--target-id", type=int, default=DEFAULT_TARGET_ID)
    parser.add_argument(
        "--minimum-z-m",
        type=float,
        default=0.15,
        help="Sensitivity-only z-prism lower bound; not paper-primary",
    )
    parser.add_argument(
        "--maximum-z-m",
        type=float,
        default=2.5,
        help="Sensitivity-only z-prism upper bound; not paper-primary",
    )
    parser.add_argument(
        "--minimum-raw-visibility-points", type=int, default=3
    )
    parser.add_argument(
        "--minimum-noncollinear-transverse-rms-m",
        type=float,
        default=DEFAULT_MINIMUM_NONCOLLINEAR_TRANSVERSE_RMS_M,
    )
    parser.add_argument(
        "--minimum-clustered-visibility-points", type=int, default=3
    )
    parser.add_argument("--minimum-same-label-points", type=int, default=3)
    parser.add_argument(
        "--target-maximum-side-gap-s", type=float, default=0.25
    )
    parser.add_argument("--ego-maximum-side-gap-s", type=float, default=0.020)
    parser.add_argument(
        "--maximum-point-past-offset-s", type=float, default=0.125
    )
    parser.add_argument(
        "--maximum-point-future-offset-s", type=float, default=0.001
    )
    return parser


def _existing_input(path: Path | None, name: str) -> Path | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise RuntimeError(f"{name} does not exist: {resolved}")
    return resolved


def recompute_lineage_evidence(
    *,
    stage_b_result_bag: Path,
    raw_reference_bag: Path,
    stage_b_fp_evidence: Mapping[str, Any],
    stage_b_fp_evidence_identity: Mapping[str, Any],
    raw_observability_report: Mapping[str, Any],
    raw_observability_report_identity: Mapping[str, Any],
    result_manifest: Mapping[str, Any],
    result_manifest_identity: Mapping[str, Any],
    capture_report: Mapping[str, Any],
    capture_report_identity: Mapping[str, Any],
    config: LineageConfig | None = None,
) -> dict[str, Any]:
    """Recompute complete live lineage evidence without writing a file.

    The four JSON reports and their identities must come from caller-owned
    read-once byte snapshots.  This function never opens those JSON paths;
    only the live result bag, raw truth bag, and capture-bound runtime files
    are read during validation.
    """

    result_bag = _existing_input(stage_b_result_bag, "Stage-B result bag")
    raw_bag = _existing_input(raw_reference_bag, "raw reference bag")
    assert result_bag is not None
    assert raw_bag is not None
    fp_report, fp_identity = _normalize_json_snapshot(
        stage_b_fp_evidence,
        stage_b_fp_evidence_identity,
        "Stage-B FP evidence",
    )
    raw_report, raw_report_identity = _normalize_json_snapshot(
        raw_observability_report,
        raw_observability_report_identity,
        "raw-observability report",
    )
    manifest, manifest_identity = _normalize_json_snapshot(
        result_manifest,
        result_manifest_identity,
        "canonical result manifest",
    )
    capture, capture_identity = _normalize_json_snapshot(
        capture_report,
        capture_report_identity,
        "Stage-B capture report",
    )
    fp_path = Path(fp_identity["path"])
    raw_report_path = Path(raw_report_identity["path"])
    manifest_path = Path(manifest_identity["path"])
    capture_path = Path(capture_identity["path"])

    requested_config = config if config is not None else LineageConfig()
    requested_config.validate()
    capture, runtime_config_binding = load_bound_runtime_config(
        capture_path,
        result_bag,
        raw_bag,
        preloaded_report=capture,
    )
    estimator = runtime_config_binding["vehicle_detection_config"][
        "estimator"
    ]
    requested_runtime = {
        "ego_rear_to_cg_x_m": requested_config.ego_rear_to_cg_x_m,
        "vehicle_length_m": requested_config.vehicle_length_m,
        "vehicle_width_m": requested_config.vehicle_width_m,
        "maximum_operating_range_m": (
            requested_config.maximum_operating_range_m
        ),
        "robust_size_gate_enabled": (
            requested_config.robust_size_gate_enabled
        ),
        "robust_size_trim_fraction": (
            requested_config.robust_size_trim_fraction
        ),
        "robust_size_hard_cap_scale": (
            requested_config.robust_size_hard_cap_scale
        ),
    }
    runtime_mismatches = []
    for name, expected in requested_runtime.items():
        observed = estimator.get(name)
        equal = (
            observed is expected
            if isinstance(expected, bool)
            else isinstance(observed, (int, float))
            and not isinstance(observed, bool)
            and math.isclose(
                float(observed),
                float(expected),
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        )
        if not equal:
            runtime_mismatches.append(
                f"{name}: capture={observed!r}, requested={expected!r}"
            )
    if runtime_mismatches:
        raise RuntimeError(
            "capture-bound runtime differs from frozen lineage config: "
            + "; ".join(runtime_mismatches)
        )
    bound_config = replace(
        requested_config,
        ego_rear_to_cg_x_m=estimator["ego_rear_to_cg_x_m"],
        vehicle_length_m=estimator["vehicle_length_m"],
        vehicle_width_m=estimator["vehicle_width_m"],
        robust_size_trim_fraction=estimator["robust_size_trim_fraction"],
        robust_size_hard_cap_scale=estimator["robust_size_hard_cap_scale"],
        robust_size_gate_enabled=estimator["robust_size_gate_enabled"],
        runtime_geometry_config_bound=True,
        runtime_binary_identity_bound=True,
        runtime_diagnostics_bound=False,
        maximum_operating_range_m=estimator["maximum_operating_range_m"],
    )
    bound_config.validate()
    fp_labels, fp_report = load_fp_evidence(
        fp_path, result_bag, preloaded_report=fp_report
    )
    raw_frames, raw_report = load_raw_observability(
        raw_report_path,
        capture_path=capture_path,
        capture_report=capture,
        capture_artifact_identity=capture_identity,
        result_bag=result_bag,
        raw_bag=raw_bag,
        config=bound_config,
        preloaded_report=raw_report,
    )
    raw_truth_binding = validate_raw_truth_authority(
        raw_bag,
        result_bag,
        fp_report,
        raw_report,
        capture,
        bound_config.target_id,
    )
    truth = load_raw_truth(raw_bag, sorted(fp_labels), bound_config)

    frames, bag_integrity, proof_config = audit_result_bag(
        result_bag,
        fp_labels,
        raw_frames,
        truth,
        bound_config,
    )
    canonical, recomputed_result_binding = (
        recompute_canonical_result_binding(
            manifest_path,
            result_bag,
            [int(frame["stamp_ns"]) for frame in frames],
            (
                ("Stage-B FP evidence", fp_report),
                ("raw-observability report", raw_report),
            ),
            preloaded_manifest=manifest,
        )
    )
    capture_semantic_binding = validate_capture_semantic_cohort(
        capture, [int(frame["stamp_ns"]) for frame in frames]
    )
    bag_integrity = {
        **bag_integrity,
        "canonical_result_manifest": str(manifest_path),
        "canonical_binding_validated": True,
        "independently_recomputed_result_binding": (
            recomputed_result_binding
        ),
        "raw_truth_authority": raw_truth_binding,
        "runtime_config_binding": runtime_config_binding,
        "capture_semantic_cohort": capture_semantic_binding,
    }
    return build_report(
        frames,
        proof_config,
        {
            "stage_b_result_bag": str(result_bag),
            "stage_b_fp_evidence": str(fp_path),
            "raw_observability_report": str(raw_report_path),
            "result_manifest": str(manifest_path),
            "capture_report": str(capture_path),
            "raw_reference_bag": str(raw_bag),
        },
        {
            "stage_b_fp_evidence": fp_identity,
            "raw_observability_report": raw_report_identity,
            "result_manifest": manifest_identity,
            "capture_report": capture_identity,
        },
        (
            canonical["aggregate_sha256"],
            canonical["semantic_stamp_sha256"],
        ),
        truth.source,
        bag_integrity,
    )


def run(arguments: argparse.Namespace) -> dict[str, Any]:
    result_bag = _existing_input(
        arguments.stage_b_result_bag, "Stage-B result bag"
    )
    fp_path = _existing_input(
        arguments.stage_b_fp_evidence, "Stage-B FP evidence"
    )
    raw_report_path = _existing_input(
        arguments.raw_observability_report, "raw-observability report"
    )
    manifest_path = _existing_input(
        arguments.result_manifest, "canonical result manifest"
    )
    capture_path = _existing_input(
        arguments.capture_report, "Stage-B capture report"
    )
    raw_bag = _existing_input(arguments.raw_reference_bag, "raw reference bag")
    output = arguments.output.expanduser().resolve()
    if not output.parent.is_dir():
        raise RuntimeError(f"output parent directory does not exist: {output.parent}")
    if output.exists() and not arguments.force:
        raise RuntimeError(f"output already exists; pass --force: {output}")
    assert result_bag is not None
    assert fp_path is not None
    assert raw_report_path is not None
    assert manifest_path is not None
    assert capture_path is not None
    assert raw_bag is not None

    capture_report, capture_identity = _load_json_artifact(
        capture_path, "Stage-B capture report"
    )
    fp_report, fp_identity = _load_json_artifact(
        fp_path, "Stage-B FP evidence"
    )
    raw_report, raw_report_identity = _load_json_artifact(
        raw_report_path, "raw-observability report"
    )
    manifest, manifest_identity = _load_json_artifact(
        manifest_path, "canonical result manifest"
    )
    requested_config = LineageConfig(
        target_id=arguments.target_id,
        minimum_z_m=arguments.minimum_z_m,
        maximum_z_m=arguments.maximum_z_m,
        minimum_raw_visibility_points=(
            arguments.minimum_raw_visibility_points
        ),
        minimum_noncollinear_transverse_rms_m=(
            arguments.minimum_noncollinear_transverse_rms_m
        ),
        minimum_clustered_visibility_points=(
            arguments.minimum_clustered_visibility_points
        ),
        minimum_same_label_points=arguments.minimum_same_label_points,
        target_maximum_side_gap_s=arguments.target_maximum_side_gap_s,
        ego_maximum_side_gap_s=arguments.ego_maximum_side_gap_s,
        maximum_point_past_offset_s=arguments.maximum_point_past_offset_s,
        maximum_point_future_offset_s=(
            arguments.maximum_point_future_offset_s
        ),
    )
    report = recompute_lineage_evidence(
        stage_b_result_bag=result_bag,
        raw_reference_bag=raw_bag,
        stage_b_fp_evidence=fp_report,
        stage_b_fp_evidence_identity=fp_identity,
        raw_observability_report=raw_report,
        raw_observability_report_identity=raw_report_identity,
        result_manifest=manifest,
        result_manifest_identity=manifest_identity,
        capture_report=capture_report,
        capture_report_identity=capture_identity,
        config=requested_config,
    )
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = argument_parser().parse_args(argv)
        report = run(arguments)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    aggregate = report["aggregate"]
    print(
        "target-lineage audit: "
        f"lineage_visible={aggregate['lineage_visible_frames']}, "
        "family_same_label="
        f"{aggregate['target_family_any_label_given_lineage_visible']}, "
        f"family_b_drop={aggregate['target_family_b_drop_given_a_label']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
