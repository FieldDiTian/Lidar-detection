#!/usr/bin/env python3
"""Audit raw three-LiDAR observability of the Laguna id=10 target.

This is a diagnostic audit, not a detector and not a decoder.  It reads the
existing perception-ws decoded ``PointCloud2`` topics, transforms XYZ with the
frozen race_common AV-24 extrinsics, and counts raw returns in a target-oriented
3D ROI.  Target and ego poses come from the raw Laguna bag and use the same
header-time interpolation and planar CG/base convention as the Stage B
evaluator.

The scan sets are deliberately separate:

* ``S_all``: every requested Stage B/source stamp;
* ``S_ref``: target id=10 and ego pose are both resolved at that stamp;
* ``S_geom``: the independent planar union-FOV proxy within ``S_ref``;
* ``S_raw``: all three decoded topics are present and the 3D ROI contains at
  least ``--minimum-raw-return-points`` raw returns.

Figure 11's primary denominator remains ``S_ref``.  Neither ``S_geom`` nor
``S_raw`` prefilters it.  A raw ROI return is only an observability proxy:
Laguna has no point-level vehicle labels, so it cannot prove that every counted
point belongs to the target.

The decoded bag can be 85+ GiB.  Requested stamps are split into bounded
windows and each window is reached with ``rosbag2_py.SequentialReader.seek``.
Stamps may be supplied directly with repeated ``--stamp-ns`` arguments or
streamed from a Stage B output bag's detection headers.  No PCAP decoding is
implemented here.  Laguna's current Stage A deskew contract stamps an output
at the end of the synchronized triplet's physical emitted-ray capture interval,
not at any decoded cloud header.  This audit reconstructs that exact contract
from the timestamp bounds of all finite adapter-emitted rays; it never
estimates a lag from target truth.  The former scan-midpoint and no-deskew
front-header contracts remain available only as explicit comparison modes.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from evaluate_stage_a_opponent_proxy import (
    Pose2,
    PoseSample,
    _open_reader,
    percentile,
    read_truth_samples,
    ros_stamp_ns,
)
from evaluate_stage_b_pose import (
    DETECTION_TOPIC,
    _deduplicate,
    _interpolate_ordered_with_side_gate,
    target_cg_in_base,
    vehicle_intersects_union_fov,
)
from build_stage_b_result_manifest import load_canonical_result_binding


POINTCLOUD_TYPE = "sensor_msgs/msg/PointCloud2"
NS_PER_SECOND = 1_000_000_000
STAGE_A_SENSOR_ORDER = ("front", "left", "right")
LEGACY_RAW_VISIBILITY_MODE = "legacy-raw"
STAGE_A_AUTHENTIC_VISIBILITY_MODE = "stage-a-authentic"
VISIBILITY_MODES = (
    LEGACY_RAW_VISIBILITY_MODE,
    STAGE_A_AUTHENTIC_VISIBILITY_MODE,
)

# Exact post-decode PointCloud2 layout validated by the C++
# PerceptionWsLuminarAdapter.  This is a view of an already-decoded message,
# never a PCAP decoder.
PERCEPTION_WS_LUMINAR_FIELDS = (
    ("timestamp", 0, 8, 1),
    ("x", 8, 7, 1),
    ("y", 12, 7, 1),
    ("z", 16, 7, 1),
    ("reflectance", 20, 7, 1),
    ("return_index", 24, 2, 1),
    ("last_return_index", 25, 2, 1),
    ("sensor_id", 26, 2, 1),
    ("azimuth", 32, 7, 1),
    ("elevation", 36, 7, 1),
    ("depth", 40, 7, 1),
    ("line_index", 44, 4, 1),
    ("frame_index", 46, 2, 1),
    ("detector_site_id", 47, 2, 1),
    ("scan_checkpoint", 48, 2, 1),
    ("existence_probability_percent", 49, 2, 1),
    ("data_qualifier", 50, 2, 1),
    ("blockage_level", 51, 2, 1),
)
VISIBILITY_MOMENT_FIELDS = (
    "visibility_longitudinal_sum_m",
    "visibility_lateral_sum_m",
    "visibility_longitudinal_squared_sum_m2",
    "visibility_lateral_squared_sum_m2",
    "visibility_cross_sum_m2",
)


@dataclass(frozen=True)
class SensorExtrinsic:
    """One race_common AV-24 LiDAR pose in ``base_link``."""

    name: str
    sensor_id: int
    frame_id: str
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float


SENSORS: Mapping[str, SensorExtrinsic] = {
    "/luminar_front/points": SensorExtrinsic(
        "front", 0, "luminar_front", 2.222, 0.005, 0.448, 0.0
    ),
    "/luminar_left/points": SensorExtrinsic(
        "left",
        1,
        "luminar_left",
        1.564,
        0.149,
        0.535,
        1.9634954084936207,
    ),
    "/luminar_right/points": SensorExtrinsic(
        "right",
        2,
        "luminar_right",
        1.574,
        -0.153,
        0.535,
        -1.9634954084936207,
    ),
}


@dataclass(frozen=True)
class RoiConfig:
    """Target-CG-centred raw-return ROI configuration."""

    vehicle_length_m: float = 4.8666334
    vehicle_width_m: float = 2.0241857
    longitudinal_padding_m: float = 0.5
    lateral_padding_m: float = 0.5
    minimum_z_m: float = 0.15
    maximum_z_m: float = 2.5
    minimum_raw_return_points: int = 1
    visibility_longitudinal_padding_m: float = 0.0
    visibility_lateral_padding_m: float = 0.0
    minimum_visibility_points: int = 3
    minimum_noncollinear_transverse_rms_m: float = 0.01

    def validate(self) -> None:
        positive = {
            "vehicle_length_m": self.vehicle_length_m,
            "vehicle_width_m": self.vehicle_width_m,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        nonnegative = {
            "longitudinal_padding_m": self.longitudinal_padding_m,
            "lateral_padding_m": self.lateral_padding_m,
            "visibility_longitudinal_padding_m": (
                self.visibility_longitudinal_padding_m
            ),
            "visibility_lateral_padding_m": (
                self.visibility_lateral_padding_m
            ),
        }
        for name, value in nonnegative.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (
            not math.isfinite(self.minimum_z_m)
            or not math.isfinite(self.maximum_z_m)
            or self.maximum_z_m <= self.minimum_z_m
        ):
            raise ValueError("maximum_z_m must exceed minimum_z_m")
        if self.minimum_raw_return_points < 1:
            raise ValueError("minimum_raw_return_points must be positive")
        if self.minimum_visibility_points < 3:
            raise ValueError("minimum_visibility_points must be at least 3")
        if (
            not math.isfinite(
                self.minimum_noncollinear_transverse_rms_m
            )
            or self.minimum_noncollinear_transverse_rms_m <= 0.0
        ):
            raise ValueError(
                "minimum_noncollinear_transverse_rms_m must be finite and "
                "positive"
            )


@dataclass(frozen=True)
class ReferenceFrame:
    """Reference state at one requested cloud header stamp."""

    stamp_ns: int
    target: Pose2 | None
    rejection_reason: str | None
    geometric_fov: bool | None

    @property
    def reference_resolved(self) -> bool:
        return self.target is not None


@dataclass(frozen=True)
class SensorRoiObservation:
    """Raw ROI result from one sensor message."""

    message_stamp_ns: int
    stamp_delta_ns: int
    finite_xyz_points: int
    roi_points: int
    scan_reference_stamp_ns: int | None = None
    scan_reference_delta_ns: int | None = None
    minimum_capture_stamp_ns: int | None = None
    maximum_capture_stamp_ns: int | None = None
    timestamp_alignment_mode: str | None = None
    input_points: int | None = None
    stage_a_adapter_accepted_points: int | None = None
    stage_a_range_image_retained_points: int | None = None
    stage_a_rejected_non_finite_points: int | None = None
    stage_a_rejected_zero_or_negative_depth_points: int | None = None
    stage_a_rejected_existence_probability_points: int | None = None
    stage_a_rejected_ring_points: int | None = None
    stage_a_rejected_azimuth_points: int | None = None
    stage_a_range_image_collision_points: int | None = None
    visibility_roi_points: int | None = None
    visibility_longitudinal_sum_m: float | None = None
    visibility_lateral_sum_m: float | None = None
    visibility_longitudinal_squared_sum_m2: float | None = None
    visibility_lateral_squared_sum_m2: float | None = None
    visibility_cross_sum_m2: float | None = None
    pointwise_ego_deskew_applied: bool | None = None
    pointwise_target_roi_applied: bool | None = None
    visibility_rejection_reason: str | None = None


@dataclass(frozen=True)
class DecodedCloudMessage:
    """One decoded cloud at the Stage A header-synchronization boundary."""

    sensor_name: str
    header_stamp_ns: int
    payload: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class StageACloudTiming:
    """Adapter point count and physical emitted-ray capture-time bounds."""

    header_stamp_ns: int
    accepted_points: int
    minimum_capture_stamp_ns: int | None
    maximum_capture_stamp_ns: int | None


@dataclass(frozen=True)
class StageAAuthenticPoints:
    """Stage-A adapter/range-image retained decoded returns."""

    header_stamp_ns: int
    xyz_sensor: np.ndarray = field(compare=False, repr=False)
    relative_time_s: np.ndarray = field(compare=False, repr=False)
    adapter_relative_time_s: np.ndarray = field(compare=False, repr=False)
    input_points: int
    adapter_accepted_points: int
    range_image_retained_points: int
    rejected_non_finite_points: int
    rejected_zero_or_negative_depth_points: int
    rejected_existence_probability_points: int
    rejected_ring_points: int
    rejected_azimuth_points: int
    range_image_collision_points: int


@dataclass(frozen=True)
class InterpolatedPoseArrays:
    """Vectorized fail-closed planar pose interpolation result."""

    x: np.ndarray = field(compare=False, repr=False)
    y: np.ndarray = field(compare=False, repr=False)
    yaw: np.ndarray = field(compare=False, repr=False)
    valid: np.ndarray = field(compare=False, repr=False)


@dataclass(frozen=True)
class PreparedPoseSeries:
    """Deduplicated pose samples prepared once for repeated interpolation."""

    stamps_ns: np.ndarray = field(compare=False, repr=False)
    x: np.ndarray = field(compare=False, repr=False)
    y: np.ndarray = field(compare=False, repr=False)
    yaw: np.ndarray = field(compare=False, repr=False)


@dataclass(frozen=True)
class PointwiseVisibilityResult:
    """Per-sensor points in capture-time target-local coordinates."""

    valid: bool
    rejection_reason: str | None
    longitudinal_m: np.ndarray = field(compare=False, repr=False)
    lateral_m: np.ndarray = field(compare=False, repr=False)
    accepted: StageAAuthenticPoints = field(compare=False, repr=False)


@dataclass(frozen=True)
class FrameAudit:
    """One requested scan and its three independent observability states."""

    stamp_ns: int
    target: Pose2 | None
    rejection_reason: str | None
    geometric_fov: bool | None
    sensors: Mapping[str, SensorRoiObservation]
    required_sensor_names: tuple[str, ...] = ("front", "left", "right")

    @property
    def reference_resolved(self) -> bool:
        return self.target is not None

    @property
    def decoded_complete(self) -> bool:
        return self.reference_resolved and all(
            name in self.sensors for name in self.required_sensor_names
        )

    @property
    def raw_roi_points(self) -> int | None:
        if not self.decoded_complete:
            return None
        return sum(
            self.sensors[name].roi_points
            for name in self.required_sensor_names
        )

    @property
    def visibility_roi_points(self) -> int | None:
        if not self.decoded_complete:
            return None
        values = [
            self.sensors[name].visibility_roi_points
            for name in self.required_sensor_names
        ]
        if any(value is None for value in values):
            return None
        return sum(int(value) for value in values if value is not None)

    @property
    def visibility_transverse_rms_m(self) -> float | None:
        """Small principal-axis RMS of combined target-local XY points."""

        count = self.visibility_roi_points
        if count is None or count < 1:
            return None
        observations = [self.sensors[name] for name in self.required_sensor_names]
        moment_values = {
            field_name: [getattr(item, field_name) for item in observations]
            for field_name in VISIBILITY_MOMENT_FIELDS
        }
        if any(
            value is None
            for values in moment_values.values()
            for value in values
        ):
            return None
        sum_x = sum(
            float(value)
            for value in moment_values["visibility_longitudinal_sum_m"]
            if value is not None
        )
        sum_y = sum(
            float(value)
            for value in moment_values["visibility_lateral_sum_m"]
            if value is not None
        )
        sum_xx = sum(
            float(value)
            for value in moment_values[
                "visibility_longitudinal_squared_sum_m2"
            ]
            if value is not None
        )
        sum_yy = sum(
            float(value)
            for value in moment_values[
                "visibility_lateral_squared_sum_m2"
            ]
            if value is not None
        )
        sum_xy = sum(
            float(value)
            for value in moment_values["visibility_cross_sum_m2"]
            if value is not None
        )
        covariance_xx = max(0.0, sum_xx / count - (sum_x / count) ** 2)
        covariance_yy = max(0.0, sum_yy / count - (sum_y / count) ** 2)
        covariance_xy = sum_xy / count - (sum_x * sum_y) / (count * count)
        trace = covariance_xx + covariance_yy
        determinant_term = math.hypot(
            covariance_xx - covariance_yy, 2.0 * covariance_xy
        )
        minimum_eigenvalue = max(0.0, 0.5 * (trace - determinant_term))
        return math.sqrt(minimum_eigenvalue)


def signed_x_bin(value: float) -> str | None:
    """Return the paper-style 10 m signed longitudinal bin."""

    if not -100.0 <= value < 100.0:
        return None
    lower = int(math.floor(value / 10.0) * 10)
    return f"[{lower},{lower + 10})"


def group_stamp_windows(
    stamps_ns: Sequence[int], maximum_gap_ns: int
) -> list[tuple[int, ...]]:
    """Split sorted unique stamps so large replay gaps are never scanned."""

    if maximum_gap_ns < 0:
        raise ValueError("maximum_gap_ns must be non-negative")
    ordered = sorted({int(stamp) for stamp in stamps_ns})
    if not ordered:
        return []
    windows: list[list[int]] = [[ordered[0]]]
    for stamp in ordered[1:]:
        if stamp - windows[-1][-1] > maximum_gap_ns:
            windows.append([stamp])
        else:
            windows[-1].append(stamp)
    return [tuple(window) for window in windows]


def nearest_requested_stamp(
    ordered_stamps_ns: Sequence[int],
    stamp_ns: int,
    maximum_delta_ns: int,
) -> int | None:
    """Return the deterministic nearest requested stamp within tolerance."""

    if maximum_delta_ns < 0:
        raise ValueError("maximum_delta_ns must be non-negative")
    if not ordered_stamps_ns:
        return None
    index = bisect.bisect_left(ordered_stamps_ns, int(stamp_ns))
    candidates = []
    if index:
        candidates.append(int(ordered_stamps_ns[index - 1]))
    if index < len(ordered_stamps_ns):
        candidates.append(int(ordered_stamps_ns[index]))
    if not candidates:
        return None
    # Earlier stamp wins an exact distance tie.
    nearest = min(candidates, key=lambda item: (abs(item - stamp_ns), item))
    return (
        nearest
        if abs(nearest - int(stamp_ns)) <= maximum_delta_ns
        else None
    )


def iter_stage_a_synchronized_sets(
    messages: Iterable[DecodedCloudMessage],
    *,
    header_sync_tolerance_ns: int,
    queue_size: int,
) -> Iterable[tuple[DecodedCloudMessage, ...]]:
    """Reproduce Stage A's deterministic three-header synchronizer.

    This mirrors ``SegmentationNode::extract_synchronized_locked``: messages
    are inserted after equal header stamps, each per-sensor queue is bounded,
    the candidate with the smallest span (then earliest latest stamp) wins,
    and otherwise the oldest front/left/right queue head is discarded.
    """

    if header_sync_tolerance_ns < 0:
        raise ValueError("header_sync_tolerance_ns must be non-negative")
    if queue_size < 1:
        raise ValueError("queue_size must be positive")
    queues: dict[str, list[DecodedCloudMessage]] = {
        name: [] for name in STAGE_A_SENSOR_ORDER
    }
    for message in messages:
        if message.sensor_name not in queues:
            raise ValueError(
                f"unexpected Stage A sensor name {message.sensor_name!r}"
            )
        queue = queues[message.sensor_name]
        insertion = bisect.bisect_right(
            [candidate.header_stamp_ns for candidate in queue],
            int(message.header_stamp_ns),
        )
        queue.insert(insertion, message)
        while len(queue) > queue_size:
            queue.pop(0)

        while all(queues[name] for name in STAGE_A_SENSOR_ORDER):
            best_indices: tuple[int, int, int] | None = None
            best_span: int | None = None
            best_latest: int | None = None
            ranges = [
                range(len(queues[name])) for name in STAGE_A_SENSOR_ORDER
            ]
            for indices in itertools.product(*ranges):
                stamps = [
                    queues[name][index].header_stamp_ns
                    for name, index in zip(STAGE_A_SENSOR_ORDER, indices)
                ]
                earliest = min(stamps)
                latest = max(stamps)
                span = latest - earliest
                if span > header_sync_tolerance_ns:
                    continue
                if (
                    best_indices is None
                    or span < best_span
                    or (span == best_span and latest < best_latest)
                ):
                    best_indices = tuple(int(index) for index in indices)
                    best_span = span
                    best_latest = latest

            if best_indices is not None:
                selected = tuple(
                    queues[name][index]
                    for name, index in zip(
                        STAGE_A_SENSOR_ORDER, best_indices
                    )
                )
                for name, index in zip(STAGE_A_SENSOR_ORDER, best_indices):
                    del queues[name][: index + 1]
                yield selected
                continue

            oldest_sensor = STAGE_A_SENSOR_ORDER[0]
            oldest_stamp = queues[oldest_sensor][0].header_stamp_ns
            latest_stamp = oldest_stamp
            for name in STAGE_A_SENSOR_ORDER[1:]:
                stamp = queues[name][0].header_stamp_ns
                if stamp < oldest_stamp:
                    oldest_sensor = name
                    oldest_stamp = stamp
                latest_stamp = max(latest_stamp, stamp)
            if latest_stamp - oldest_stamp > header_sync_tolerance_ns:
                queues[oldest_sensor].pop(0)
                continue
            break


def _cpp_llround(value: float) -> int:
    """Return C++ ``std::llround`` semantics for a finite scalar."""

    if not math.isfinite(value):
        raise ValueError("cannot round a non-finite value")
    if value >= 0.0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def _stage_a_cloud_timing(
    cloud: Any,
    *,
    minimum_existence_probability_uint8: int,
) -> StageACloudTiming:
    """Reconstruct the point-time bounds consumed by ``EgoMotionDeskewer``.

    The perception-ws adapter defines the physical scan interval from every
    finite emitted-ray timestamp before applying its geometry, depth and
    SDK-existence gates.  ``accepted_points`` still mirrors those gates, but
    the returned extrema deliberately do not depend on scene content.
    """

    if not 0 <= minimum_existence_probability_uint8 <= 255:
        raise ValueError(
            "minimum_existence_probability_uint8 must be in [0, 255]"
        )
    if bool(cloud.is_bigendian):
        raise RuntimeError(
            "perception-ws Luminar output must be little-endian"
        )
    if int(cloud.height) != 1 or not bool(cloud.is_dense):
        raise RuntimeError(
            "perception-ws Luminar output must be a dense unstructured cloud"
        )

    fields = {point_field.name: point_field for point_field in cloud.fields}
    float64_names = ("timestamp",)
    float32_names = (
        "x",
        "y",
        "z",
        "reflectance",
        "azimuth",
        "elevation",
        "depth",
    )
    uint8_names = ("existence_probability_percent",)
    required = set(float64_names + float32_names + uint8_names)
    missing = sorted(required - set(fields))
    if missing:
        raise RuntimeError(
            f"decoded cloud is missing Stage A timing fields {missing}"
        )
    for name in float64_names:
        if int(fields[name].datatype) != 8 or int(fields[name].count) != 1:
            raise RuntimeError(f"decoded {name} must be scalar FLOAT64")
    for name in float32_names:
        if int(fields[name].datatype) != 7 or int(fields[name].count) != 1:
            raise RuntimeError(f"decoded {name} must be scalar FLOAT32")
    for name in uint8_names:
        if int(fields[name].datatype) != 2 or int(fields[name].count) != 1:
            raise RuntimeError(f"decoded {name} must be scalar UINT8")

    count = int(cloud.width) * int(cloud.height)
    expected_row_step = int(cloud.point_step) * int(cloud.width)
    if int(cloud.row_step) != expected_row_step:
        raise RuntimeError("decoded cloud row padding is unsupported")
    if len(cloud.data) != expected_row_step * int(cloud.height):
        raise RuntimeError("decoded cloud storage size is inconsistent")

    names = list(float64_names + float32_names + uint8_names)
    view = np.frombuffer(
        cloud.data,
        dtype=np.dtype(
            {
                "names": names,
                "formats": ["<f8"] + ["<f4"] * len(float32_names) + ["u1"],
                "offsets": [int(fields[name].offset) for name in names],
                "itemsize": int(cloud.point_step),
            }
        ),
        count=count,
    )
    finite_emitted_ray_timestamp = np.isfinite(view["timestamp"])
    accepted = finite_emitted_ray_timestamp.copy()
    for name in float32_names:
        accepted &= np.isfinite(view[name])
    accepted &= view["depth"] > 0.0
    accepted &= ~(
        (view["x"] == 0.0)
        & (view["y"] == 0.0)
        & (view["z"] == 0.0)
    )
    accepted &= (
        view["existence_probability_percent"]
        >= minimum_existence_probability_uint8
    )
    accepted_count = int(np.count_nonzero(accepted))
    header_stamp_ns = ros_stamp_ns(cloud.header.stamp)
    emitted_ray_count = int(np.count_nonzero(finite_emitted_ray_timestamp))
    if not emitted_ray_count:
        return StageACloudTiming(
            header_stamp_ns=header_stamp_ns,
            accepted_points=accepted_count,
            minimum_capture_stamp_ns=None,
            maximum_capture_stamp_ns=None,
        )

    relative_times = view["timestamp"][finite_emitted_ray_timestamp]
    minimum_relative_ns = _cpp_llround(
        float(np.min(relative_times)) * NS_PER_SECOND
    )
    maximum_relative_ns = _cpp_llround(
        float(np.max(relative_times)) * NS_PER_SECOND
    )
    return StageACloudTiming(
        header_stamp_ns=header_stamp_ns,
        accepted_points=accepted_count,
        minimum_capture_stamp_ns=header_stamp_ns + minimum_relative_ns,
        maximum_capture_stamp_ns=header_stamp_ns + maximum_relative_ns,
    )


def stage_a_authentic_points(
    cloud: Any,
    *,
    expected_frame_id: str,
    minimum_existence_probability_uint8: int = 128,
    maximum_rows: int = 64,
    columns: int = 1100,
    minimum_azimuth_rad: float = -1.11,
    maximum_azimuth_rad: float = 1.11,
) -> StageAAuthenticPoints:
    """Mirror Stage A's decoded-return and range-pixel input boundary.

    The returned arrays contain only finite, positive-depth, nonzero XYZ
    returns whose Luminar existence probability is at least the configured
    inclusive threshold.  Ring/azimuth bounds then mirror the Laguna range
    image and one return per ``(line_index, azimuth column)`` is retained by
    largest reflectance (first input wins an exact tie).
    """

    if not 0 <= minimum_existence_probability_uint8 <= 255:
        raise ValueError(
            "minimum_existence_probability_uint8 must be in [0, 255]"
        )
    if maximum_rows < 1 or columns < 1:
        raise ValueError("maximum_rows and columns must be positive")
    if (
        not math.isfinite(minimum_azimuth_rad)
        or not math.isfinite(maximum_azimuth_rad)
        or maximum_azimuth_rad <= minimum_azimuth_rad
    ):
        raise ValueError("azimuth bounds must be finite and increasing")
    if str(cloud.header.frame_id) != expected_frame_id:
        raise RuntimeError(
            f"decoded cloud frame {cloud.header.frame_id!r} != "
            f"{expected_frame_id!r}"
        )
    observed_layout = tuple(
        (
            str(point_field.name),
            int(point_field.offset),
            int(point_field.datatype),
            int(point_field.count),
        )
        for point_field in cloud.fields
    )
    if observed_layout != PERCEPTION_WS_LUMINAR_FIELDS:
        raise RuntimeError(
            "decoded cloud field layout differs from the exact "
            "perception-ws Luminar contract"
        )
    if bool(cloud.is_bigendian) or int(cloud.height) != 1:
        raise RuntimeError(
            "perception-ws Luminar cloud must be little-endian and height=1"
        )
    if not bool(cloud.is_dense) or int(cloud.point_step) != 56:
        raise RuntimeError(
            "perception-ws Luminar cloud must use dense 56-byte records"
        )
    point_count = int(cloud.width) * int(cloud.height)
    expected_row_step = int(cloud.point_step) * int(cloud.width)
    if int(cloud.row_step) != expected_row_step:
        raise RuntimeError("decoded cloud row padding is unsupported")
    if len(cloud.data) != expected_row_step * int(cloud.height):
        raise RuntimeError("decoded cloud storage size is inconsistent")

    names = (
        "timestamp",
        "x",
        "y",
        "z",
        "reflectance",
        "azimuth",
        "elevation",
        "depth",
        "line_index",
        "existence_probability_percent",
    )
    offsets = {name: offset for name, offset, _, _ in observed_layout}
    view = np.frombuffer(
        cloud.data,
        dtype=np.dtype(
            {
                "names": names,
                "formats": (
                    "<f8",
                    "<f4",
                    "<f4",
                    "<f4",
                    "<f4",
                    "<f4",
                    "<f4",
                    "<f4",
                    "<u2",
                    "u1",
                ),
                "offsets": [offsets[name] for name in names],
                "itemsize": int(cloud.point_step),
            }
        ),
        count=point_count,
    )
    # The C++ adapter retains finite elevation metadata for every emitted ray,
    # including depth-zero/no-return records. RangeImageSegmenter rejects the
    # entire cloud when that metadata vector extends beyond max_rows; it does
    # not silently discard only the offending return.
    if np.any(
        np.isfinite(view["elevation"])
        & (view["line_index"] >= maximum_rows)
    ):
        raise RuntimeError(
            "Stage A layer elevation metadata exceeds configured max_rows"
        )
    finite = np.ones(point_count, dtype=bool)
    for name in (
        "timestamp",
        "x",
        "y",
        "z",
        "reflectance",
        "azimuth",
        "elevation",
        "depth",
    ):
        finite &= np.isfinite(view[name])
    zero_or_negative = finite & (
        (view["depth"] <= 0.0)
        | (
            (view["x"] == 0.0)
            & (view["y"] == 0.0)
            & (view["z"] == 0.0)
        )
    )
    positive_finite = finite & ~zero_or_negative
    rejected_existence = positive_finite & (
        view["existence_probability_percent"]
        < minimum_existence_probability_uint8
    )
    adapter_mask = positive_finite & ~rejected_existence
    adapter_indices = np.flatnonzero(adapter_mask)
    ring_mask = adapter_mask
    rejected_ring = np.zeros(point_count, dtype=bool)
    azimuth_mask = ring_mask & (
        (view["azimuth"] >= minimum_azimuth_rad)
        & (view["azimuth"] <= maximum_azimuth_rad)
    )
    rejected_azimuth = ring_mask & ~azimuth_mask
    candidate_indices = np.flatnonzero(azimuth_mask)

    if len(candidate_indices):
        normalized = (
            view["azimuth"][candidate_indices] - minimum_azimuth_rad
        ) / (maximum_azimuth_rad - minimum_azimuth_rad)
        image_columns = np.minimum(
            columns - 1,
            np.floor(normalized * columns).astype(np.int64),
        )
        pixel_keys = (
            view["line_index"][candidate_indices].astype(np.int64)
            * columns
            + image_columns
        )
        # Primary key is pixel, then descending reflectance, then original
        # input order. This exactly preserves Stage A's strict '>' replacement
        # and first-return-wins tie behavior.
        order = np.lexsort(
            (
                candidate_indices,
                -view["reflectance"][candidate_indices].astype(np.float64),
                pixel_keys,
            )
        )
        ordered_keys = pixel_keys[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = ordered_keys[1:] != ordered_keys[:-1]
        retained_indices = np.sort(candidate_indices[order[first]])
    else:
        retained_indices = np.empty(0, dtype=np.int64)

    adapter_count = int(np.count_nonzero(adapter_mask))
    retained_count = int(len(retained_indices))
    timing = _stage_a_cloud_timing(
        cloud,
        minimum_existence_probability_uint8=(
            minimum_existence_probability_uint8
        ),
    )
    if timing.accepted_points != adapter_count:
        raise RuntimeError(
            "Stage A authenticity view disagrees with timing adapter count"
        )
    return StageAAuthenticPoints(
        header_stamp_ns=ros_stamp_ns(cloud.header.stamp),
        xyz_sensor=np.column_stack(
            (
                view["x"][retained_indices],
                view["y"][retained_indices],
                view["z"][retained_indices],
            )
        ).astype(np.float64, copy=False),
        relative_time_s=np.asarray(
            view["timestamp"][retained_indices], dtype=np.float64
        ),
        adapter_relative_time_s=np.asarray(
            view["timestamp"][adapter_indices], dtype=np.float64
        ),
        input_points=point_count,
        adapter_accepted_points=adapter_count,
        range_image_retained_points=retained_count,
        rejected_non_finite_points=int(np.count_nonzero(~finite)),
        rejected_zero_or_negative_depth_points=int(
            np.count_nonzero(zero_or_negative)
        ),
        rejected_existence_probability_points=int(
            np.count_nonzero(rejected_existence)
        ),
        rejected_ring_points=int(np.count_nonzero(rejected_ring)),
        rejected_azimuth_points=int(np.count_nonzero(rejected_azimuth)),
        range_image_collision_points=(len(candidate_indices) - retained_count),
    )


def prepare_pose_series(samples: Sequence[PoseSample]) -> PreparedPoseSeries:
    """Sort and deduplicate a trajectory once for repeated interpolation."""

    ordered = _deduplicate(samples)
    return PreparedPoseSeries(
        stamps_ns=np.asarray(
            [sample.stamp_ns for sample in ordered], dtype=np.int64
        ),
        x=np.asarray([sample.pose.x for sample in ordered], dtype=np.float64),
        y=np.asarray([sample.pose.y for sample in ordered], dtype=np.float64),
        yaw=np.asarray(
            [sample.pose.yaw for sample in ordered], dtype=np.float64
        ),
    )


def interpolate_pose_arrays_with_side_gate(
    samples: Sequence[PoseSample] | PreparedPoseSeries,
    requested_stamps_ns: np.ndarray,
    maximum_side_gap_s: float,
) -> InterpolatedPoseArrays:
    """Vectorized counterpart of Stage B's no-extrapolation interpolator."""

    if not math.isfinite(maximum_side_gap_s) or maximum_side_gap_s <= 0.0:
        raise ValueError("maximum_side_gap_s must be finite and positive")
    requested = np.asarray(requested_stamps_ns, dtype=np.int64)
    output_x = np.full(len(requested), np.nan, dtype=np.float64)
    output_y = np.full(len(requested), np.nan, dtype=np.float64)
    output_yaw = np.full(len(requested), np.nan, dtype=np.float64)
    valid = np.zeros(len(requested), dtype=bool)
    prepared = (
        samples
        if isinstance(samples, PreparedPoseSeries)
        else prepare_pose_series(samples)
    )
    if not len(prepared.stamps_ns) or not len(requested):
        return InterpolatedPoseArrays(output_x, output_y, output_yaw, valid)
    sample_stamps = prepared.stamps_ns
    sample_x = prepared.x
    sample_y = prepared.y
    sample_yaw = prepared.yaw
    insertion = np.searchsorted(sample_stamps, requested, side="left")
    in_bounds = insertion < len(sample_stamps)
    exact = np.zeros(len(requested), dtype=bool)
    exact[in_bounds] = (
        sample_stamps[insertion[in_bounds]] == requested[in_bounds]
    )
    if np.any(exact):
        positions = np.flatnonzero(exact)
        sources = insertion[positions]
        finite = (
            np.isfinite(sample_x[sources])
            & np.isfinite(sample_y[sources])
            & np.isfinite(sample_yaw[sources])
        )
        positions = positions[finite]
        sources = sources[finite]
        output_x[positions] = sample_x[sources]
        output_y[positions] = sample_y[sources]
        output_yaw[positions] = sample_yaw[sources]
        valid[positions] = True

    bracketed = ~exact & (insertion > 0) & (insertion < len(sample_stamps))
    positions = np.flatnonzero(bracketed)
    if len(positions):
        before = insertion[positions] - 1
        after = insertion[positions]
        before_gap = requested[positions] - sample_stamps[before]
        after_gap = sample_stamps[after] - requested[positions]
        maximum_side_gap_ns = int(round(maximum_side_gap_s * NS_PER_SECOND))
        accepted = (
            (before_gap >= 0)
            & (after_gap >= 0)
            & (before_gap <= maximum_side_gap_ns)
            & (after_gap <= maximum_side_gap_ns)
            & np.isfinite(sample_x[before])
            & np.isfinite(sample_y[before])
            & np.isfinite(sample_yaw[before])
            & np.isfinite(sample_x[after])
            & np.isfinite(sample_y[after])
            & np.isfinite(sample_yaw[after])
        )
        positions = positions[accepted]
        before = before[accepted]
        after = after[accepted]
        bracket = sample_stamps[after] - sample_stamps[before]
        fraction = (requested[positions] - sample_stamps[before]) / bracket
        yaw_delta = np.arctan2(
            np.sin(sample_yaw[after] - sample_yaw[before]),
            np.cos(sample_yaw[after] - sample_yaw[before]),
        )
        output_x[positions] = sample_x[before] + fraction * (
            sample_x[after] - sample_x[before]
        )
        output_y[positions] = sample_y[before] + fraction * (
            sample_y[after] - sample_y[before]
        )
        output_yaw[positions] = np.arctan2(
            np.sin(sample_yaw[before] + fraction * yaw_delta),
            np.cos(sample_yaw[before] + fraction * yaw_delta),
        )
        valid[positions] = True
    return InterpolatedPoseArrays(output_x, output_y, output_yaw, valid)


def _capture_stamps(
    header_stamp_ns: int, relative_time_s: np.ndarray
) -> np.ndarray:
    """Reconstruct decoded capture stamps with C++ half-away rounding."""

    relative = np.asarray(relative_time_s, dtype=np.float64)
    if not np.isfinite(relative).all():
        raise ValueError("accepted Stage A point times must be finite")
    scaled = relative.astype(np.longdouble) * np.longdouble(NS_PER_SECOND)
    rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
    offsets = rounded.astype(np.int64)
    if np.any(offsets < -int(header_stamp_ns)):
        raise ValueError("decoded point timestamp underflows ROS time")
    return np.int64(header_stamp_ns) + offsets


def _nearest_motion_bucket_stamps(
    capture_stamps_ns: np.ndarray,
    reference_stamp_ns: int,
    bucket_width_ns: int,
    minimum_capture_stamp_ns: int,
    maximum_capture_stamp_ns: int,
) -> np.ndarray:
    """Mirror EgoMotionDeskewer's nearest globally-clamped bucket center."""

    if bucket_width_ns <= 0:
        raise ValueError("bucket_width_ns must be positive")
    capture = np.asarray(capture_stamps_ns, dtype=np.int64)
    delta = capture - np.int64(reference_stamp_ns)
    magnitude = np.abs(delta)
    bucket = magnitude // bucket_width_ns
    remainder = magnitude % bucket_width_ns
    threshold = bucket_width_ns // 2 + bucket_width_ns % 2
    bucket += remainder >= threshold
    signed_bucket = np.where(delta < 0, -bucket, bucket)
    centers = np.int64(reference_stamp_ns) + signed_bucket * bucket_width_ns
    return np.clip(
        centers,
        np.int64(minimum_capture_stamp_ns),
        np.int64(maximum_capture_stamp_ns),
    )


def _motion_bucket_grid_stamps(
    reference_stamp_ns: int,
    bucket_width_ns: int,
    minimum_capture_stamp_ns: int,
    maximum_capture_stamp_ns: int,
) -> np.ndarray:
    """Materialize every C++ motion bucket center over the global interval."""

    endpoints = _nearest_motion_bucket_stamps(
        np.asarray(
            [minimum_capture_stamp_ns, maximum_capture_stamp_ns],
            dtype=np.int64,
        ),
        reference_stamp_ns,
        bucket_width_ns,
        minimum_capture_stamp_ns,
        maximum_capture_stamp_ns,
    )
    minimum_delta = int(endpoints[0]) - int(reference_stamp_ns)
    maximum_delta = int(endpoints[1]) - int(reference_stamp_ns)
    minimum_bucket = math.floor(minimum_delta / bucket_width_ns)
    maximum_bucket = math.ceil(maximum_delta / bucket_width_ns)
    bucket_indices = np.arange(
        minimum_bucket, maximum_bucket + 1, dtype=np.int64
    )
    centers = (
        np.int64(reference_stamp_ns) + bucket_indices * bucket_width_ns
    )
    return np.clip(
        centers,
        np.int64(minimum_capture_stamp_ns),
        np.int64(maximum_capture_stamp_ns),
    )


def pointwise_visibility_in_target_rectangle(
    accepted: StageAAuthenticPoints,
    extrinsic: SensorExtrinsic,
    *,
    scan_reference_stamp_ns: int,
    minimum_capture_stamp_ns: int,
    maximum_capture_stamp_ns: int,
    target_samples: Sequence[PoseSample] | PreparedPoseSeries,
    ego_samples: Sequence[PoseSample] | PreparedPoseSeries,
    config: RoiConfig,
    ego_rear_to_cg_x_m: float = 1.248,
    ego_maximum_side_gap_s: float = 0.020,
    target_maximum_side_gap_s: float = 0.25,
    maximum_capture_span_ns: int = 120_000_000,
    motion_bucket_width_ns: int = 5_000_000,
) -> PointwiseVisibilityResult:
    """Deskew authentic returns and test capture-time target-local geometry.

    This evaluator uses the planar component of Stage A's odometry deskew,
    which is the coordinate domain of the paper's Stage B rectangle.  GT only
    moves the offline ROI at each point capture time; it never changes the
    online cloud or detector output.
    """

    config.validate()
    count = accepted.range_image_retained_points
    empty = np.empty(0, dtype=np.float64)
    if maximum_capture_stamp_ns < minimum_capture_stamp_ns:
        return PointwiseVisibilityResult(
            False, "invalid_global_capture_interval", empty, empty, accepted
        )
    if (
        maximum_capture_stamp_ns - minimum_capture_stamp_ns
        > maximum_capture_span_ns
    ):
        return PointwiseVisibilityResult(
            False, "global_capture_span_exceeded", empty, empty, accepted
        )
    if scan_reference_stamp_ns != maximum_capture_stamp_ns:
        return PointwiseVisibilityResult(
            False,
            "authentic_reference_is_not_scan_end",
            empty,
            empty,
            accepted,
        )
    raw_captures = _capture_stamps(
        accepted.header_stamp_ns, accepted.adapter_relative_time_s
    )
    if (
        np.any(raw_captures > maximum_capture_stamp_ns)
        or np.any(raw_captures < minimum_capture_stamp_ns)
    ):
        return PointwiseVisibilityResult(
            False,
            "capture_time_outside_global_interval",
            empty,
            empty,
            accepted,
        )
    # C++ transactionally proves every adapter-emitted raw point is bracketed
    # without extrapolation and satisfies both side-gap limits. Bucket-center
    # poses do not substitute for that per-point coverage check.
    ego_capture_coverage = interpolate_pose_arrays_with_side_gate(
        ego_samples, raw_captures, ego_maximum_side_gap_s
    )
    if not np.all(ego_capture_coverage.valid):
        return PointwiseVisibilityResult(
            False, "ego_capture_pose_unresolved", empty, empty, accepted
        )
    bucket_grid_stamps = _motion_bucket_grid_stamps(
        scan_reference_stamp_ns,
        motion_bucket_width_ns,
        minimum_capture_stamp_ns,
        maximum_capture_stamp_ns,
    )
    ego_bucket_grid = interpolate_pose_arrays_with_side_gate(
        ego_samples, bucket_grid_stamps, ego_maximum_side_gap_s
    )
    ego_reference = interpolate_pose_arrays_with_side_gate(
        ego_samples,
        np.asarray([scan_reference_stamp_ns], dtype=np.int64),
        ego_maximum_side_gap_s,
    )
    if not bool(ego_reference.valid[0]) or not np.all(ego_bucket_grid.valid):
        return PointwiseVisibilityResult(
            False, "ego_deskew_pose_unresolved", empty, empty, accepted
        )
    if count == 0:
        return PointwiseVisibilityResult(True, None, empty, empty, accepted)
    captures = _capture_stamps(
        accepted.header_stamp_ns, accepted.relative_time_s
    )
    if (
        np.any(captures > maximum_capture_stamp_ns)
        or np.any(captures < minimum_capture_stamp_ns)
    ):
        return PointwiseVisibilityResult(
            False,
            "capture_time_outside_global_interval",
            empty,
            empty,
            accepted,
        )
    bucket_stamps = _nearest_motion_bucket_stamps(
        captures,
        scan_reference_stamp_ns,
        motion_bucket_width_ns,
        minimum_capture_stamp_ns,
        maximum_capture_stamp_ns,
    )
    unique_buckets, inverse = np.unique(bucket_stamps, return_inverse=True)
    ego_bucket = interpolate_pose_arrays_with_side_gate(
        ego_samples, unique_buckets, ego_maximum_side_gap_s
    )
    if not bool(ego_reference.valid[0]) or not np.all(ego_bucket.valid):
        return PointwiseVisibilityResult(
            False, "ego_deskew_pose_unresolved", empty, empty, accepted
        )
    target_capture = interpolate_pose_arrays_with_side_gate(
        target_samples, captures, target_maximum_side_gap_s
    )
    if not np.all(target_capture.valid):
        return PointwiseVisibilityResult(
            False, "target_capture_pose_unresolved", empty, empty, accepted
        )

    sensor_cosine = math.cos(extrinsic.yaw_rad)
    sensor_sine = math.sin(extrinsic.yaw_rad)
    sensor_x = accepted.xyz_sensor[:, 0]
    sensor_y = accepted.xyz_sensor[:, 1]
    base_capture_x = (
        sensor_cosine * sensor_x
        - sensor_sine * sensor_y
        + extrinsic.x_m
    )
    base_capture_y = (
        sensor_sine * sensor_x
        + sensor_cosine * sensor_y
        + extrinsic.y_m
    )
    base_capture_z = accepted.xyz_sensor[:, 2] + extrinsic.z_m

    ego_x = ego_bucket.x[inverse]
    ego_y = ego_bucket.y[inverse]
    ego_yaw = ego_bucket.yaw[inverse]
    ego_cosine = np.cos(ego_yaw)
    ego_sine = np.sin(ego_yaw)
    base_map_x = ego_x - ego_cosine * ego_rear_to_cg_x_m
    base_map_y = ego_y - ego_sine * ego_rear_to_cg_x_m
    point_map_x = (
        ego_cosine * base_capture_x - ego_sine * base_capture_y + base_map_x
    )
    point_map_y = (
        ego_sine * base_capture_x + ego_cosine * base_capture_y + base_map_y
    )

    reference_yaw = float(ego_reference.yaw[0])
    reference_cosine = math.cos(reference_yaw)
    reference_sine = math.sin(reference_yaw)
    reference_base_map_x = float(ego_reference.x[0]) - (
        reference_cosine * ego_rear_to_cg_x_m
    )
    reference_base_map_y = float(ego_reference.y[0]) - (
        reference_sine * ego_rear_to_cg_x_m
    )
    point_delta_x = point_map_x - reference_base_map_x
    point_delta_y = point_map_y - reference_base_map_y
    point_reference_x = (
        reference_cosine * point_delta_x + reference_sine * point_delta_y
    )
    point_reference_y = (
        -reference_sine * point_delta_x + reference_cosine * point_delta_y
    )

    target_delta_x = target_capture.x - reference_base_map_x
    target_delta_y = target_capture.y - reference_base_map_y
    target_reference_x = (
        reference_cosine * target_delta_x + reference_sine * target_delta_y
    )
    target_reference_y = (
        -reference_sine * target_delta_x + reference_cosine * target_delta_y
    )
    target_reference_yaw = np.arctan2(
        np.sin(target_capture.yaw - reference_yaw),
        np.cos(target_capture.yaw - reference_yaw),
    )
    dx = point_reference_x - target_reference_x
    dy = point_reference_y - target_reference_y
    target_cosine = np.cos(target_reference_yaw)
    target_sine = np.sin(target_reference_yaw)
    longitudinal = target_cosine * dx + target_sine * dy
    lateral = -target_sine * dx + target_cosine * dy
    half_length = (
        0.5 * config.vehicle_length_m
        + config.visibility_longitudinal_padding_m
    )
    half_width = (
        0.5 * config.vehicle_width_m + config.visibility_lateral_padding_m
    )
    inside = (
        (np.abs(longitudinal) <= half_length)
        & (np.abs(lateral) <= half_width)
        & (base_capture_z >= config.minimum_z_m)
        & (base_capture_z <= config.maximum_z_m)
    )
    return PointwiseVisibilityResult(
        True,
        None,
        np.asarray(longitudinal[inside], dtype=np.float64),
        np.asarray(lateral[inside], dtype=np.float64),
        accepted,
    )


def stage_a_semantic_reference_stamp(
    timings: Sequence[StageACloudTiming],
    *,
    reference_mode: str = "scan_end",
    maximum_capture_span_ns: int = 120_000_000,
) -> tuple[int, int, int]:
    """Return ``(reference, min_capture, max_capture)`` for one Stage A set."""

    allowed = {"scan_end", "deskew_midpoint"}
    if reference_mode not in allowed:
        raise ValueError(f"reference_mode must be one of {sorted(allowed)}")
    if maximum_capture_span_ns <= 0:
        raise ValueError("maximum_capture_span_ns must be positive")

    minimum_candidates = [
        timing.minimum_capture_stamp_ns
        for timing in timings
        if timing.minimum_capture_stamp_ns is not None
    ]
    maximum_candidates = [
        timing.maximum_capture_stamp_ns
        for timing in timings
        if timing.maximum_capture_stamp_ns is not None
    ]
    if not minimum_candidates or not maximum_candidates:
        raise RuntimeError(
            "synchronized Stage A set contains no finite emitted-ray timestamp"
        )
    minimum_capture_stamp_ns = min(minimum_candidates)
    maximum_capture_stamp_ns = max(maximum_candidates)
    if maximum_capture_stamp_ns < minimum_capture_stamp_ns:
        raise RuntimeError("Stage A capture-time bounds are inverted")
    capture_span_ns = maximum_capture_stamp_ns - minimum_capture_stamp_ns
    if capture_span_ns > maximum_capture_span_ns:
        raise RuntimeError(
            "Stage A finite emitted-ray capture span exceeds the configured "
            f"runtime bound: {capture_span_ns} > "
            f"{maximum_capture_span_ns} ns"
        )
    if reference_mode == "scan_end":
        reference_stamp_ns = maximum_capture_stamp_ns
    else:
        reference_stamp_ns = minimum_capture_stamp_ns + (
            capture_span_ns
        ) // 2
    return (
        reference_stamp_ns,
        minimum_capture_stamp_ns,
        maximum_capture_stamp_ns,
    )


def match_stage_a_semantic_stamp(
    requested_stamps_ns: Sequence[int],
    *,
    front_header_stamp_ns: int,
    scan_end_reference_stamp_ns: int,
    deskew_midpoint_reference_stamp_ns: int,
    maximum_delta_ns: int,
    stamp_mode: str,
) -> tuple[int, int, str] | None:
    """Match one triplet under an explicit Stage A publication contract.

    ``scan_end`` is Laguna's current contract. ``deskew_midpoint`` and
    ``front_header`` preserve legacy comparison behavior. ``auto`` resolves
    deterministically to the current ``scan_end`` contract; it never considers
    legacy modes, fits an offset, or uses target truth.
    """

    allowed = {"auto", "scan_end", "deskew_midpoint", "front_header"}
    if stamp_mode not in allowed:
        raise ValueError(f"stamp_mode must be one of {sorted(allowed)}")
    if maximum_delta_ns < 0:
        raise ValueError("maximum_delta_ns must be non-negative")
    selected_mode = "scan_end" if stamp_mode == "auto" else stamp_mode
    reference_stamp_ns = {
        "scan_end": scan_end_reference_stamp_ns,
        "deskew_midpoint": deskew_midpoint_reference_stamp_ns,
        "front_header": front_header_stamp_ns,
    }[selected_mode]
    requested = nearest_requested_stamp(
        requested_stamps_ns, reference_stamp_ns, maximum_delta_ns
    )
    if requested is None:
        return None
    return requested, reference_stamp_ns, selected_mode


def transform_sensor_xyz_to_base(
    xyz_sensor: np.ndarray, extrinsic: SensorExtrinsic
) -> np.ndarray:
    """Apply the frozen planar-yaw plus XYZ race_common extrinsic."""

    xyz = np.asarray(xyz_sensor, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_sensor must have shape (N, 3)")
    cosine = math.cos(extrinsic.yaw_rad)
    sine = math.sin(extrinsic.yaw_rad)
    output = np.empty_like(xyz, dtype=np.float64)
    output[:, 0] = (
        cosine * xyz[:, 0] - sine * xyz[:, 1] + extrinsic.x_m
    )
    output[:, 1] = (
        sine * xyz[:, 0] + cosine * xyz[:, 1] + extrinsic.y_m
    )
    output[:, 2] = xyz[:, 2] + extrinsic.z_m
    return output


def target_roi_mask(
    xyz_base: np.ndarray, target: Pose2, config: RoiConfig
) -> np.ndarray:
    """Select finite XYZ inside the target-CG-oriented 3D prism."""

    config.validate()
    xyz = np.asarray(xyz_base, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_base must have shape (N, 3)")
    finite = np.isfinite(xyz).all(axis=1)
    dx = xyz[:, 0] - target.x
    dy = xyz[:, 1] - target.y
    cosine = math.cos(target.yaw)
    sine = math.sin(target.yaw)
    longitudinal = cosine * dx + sine * dy
    lateral = -sine * dx + cosine * dy
    half_length = (
        0.5 * config.vehicle_length_m
        + config.longitudinal_padding_m
    )
    half_width = (
        0.5 * config.vehicle_width_m + config.lateral_padding_m
    )
    return (
        finite
        & (np.abs(longitudinal) <= half_length)
        & (np.abs(lateral) <= half_width)
        & (xyz[:, 2] >= config.minimum_z_m)
        & (xyz[:, 2] <= config.maximum_z_m)
    )


def observe_sensor_points(
    xyz_sensor: np.ndarray,
    extrinsic: SensorExtrinsic,
    target: Pose2,
    config: RoiConfig,
    *,
    message_stamp_ns: int,
    requested_stamp_ns: int,
    scan_reference_stamp_ns: int | None = None,
    minimum_capture_stamp_ns: int | None = None,
    maximum_capture_stamp_ns: int | None = None,
    timestamp_alignment_mode: str | None = None,
) -> SensorRoiObservation:
    """Count finite decoded XYZ and raw target-ROI points for one sensor."""

    xyz = np.asarray(xyz_sensor, dtype=np.float64)
    finite_count = int(np.count_nonzero(np.isfinite(xyz).all(axis=1)))
    xyz_base = transform_sensor_xyz_to_base(xyz, extrinsic)
    roi_count = int(np.count_nonzero(target_roi_mask(xyz_base, target, config)))
    return SensorRoiObservation(
        message_stamp_ns=int(message_stamp_ns),
        stamp_delta_ns=int(message_stamp_ns) - int(requested_stamp_ns),
        finite_xyz_points=finite_count,
        roi_points=roi_count,
        scan_reference_stamp_ns=scan_reference_stamp_ns,
        scan_reference_delta_ns=(
            None
            if scan_reference_stamp_ns is None
            else int(scan_reference_stamp_ns) - int(requested_stamp_ns)
        ),
        minimum_capture_stamp_ns=minimum_capture_stamp_ns,
        maximum_capture_stamp_ns=maximum_capture_stamp_ns,
        timestamp_alignment_mode=timestamp_alignment_mode,
    )


def build_reference_frames(
    stamps_ns: Sequence[int],
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    *,
    target_max_side_gap_s: float,
    ego_max_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
    vehicle_length_m: float,
    vehicle_width_m: float,
    maximum_reference_range_m: float,
) -> list[ReferenceFrame]:
    """Apply the existing Stage B reference and geometric-FOV contract."""

    ordered_target = _deduplicate(target_samples)
    ordered_target_stamps = [sample.stamp_ns for sample in ordered_target]
    ordered_ego = _deduplicate(ego_samples)
    ordered_ego_stamps = [sample.stamp_ns for sample in ordered_ego]
    output = []
    for stamp_ns in sorted({int(stamp) for stamp in stamps_ns}):
        target_interp = _interpolate_ordered_with_side_gate(
            ordered_target,
            ordered_target_stamps,
            stamp_ns,
            target_max_side_gap_s,
        )
        ego_interp = _interpolate_ordered_with_side_gate(
            ordered_ego,
            ordered_ego_stamps,
            stamp_ns,
            ego_max_side_gap_s,
        )
        if target_interp.pose is None:
            output.append(
                ReferenceFrame(
                    stamp_ns,
                    None,
                    f"target_{target_interp.reason}",
                    None,
                )
            )
            continue
        if ego_interp.pose is None:
            output.append(
                ReferenceFrame(
                    stamp_ns,
                    None,
                    f"ego_{ego_interp.reason}",
                    None,
                )
            )
            continue
        target = target_cg_in_base(
            ego_interp.pose, target_interp.pose, ego_rear_to_cg_x_m
        )
        output.append(
            ReferenceFrame(
                stamp_ns=stamp_ns,
                target=target,
                rejection_reason=None,
                geometric_fov=vehicle_intersects_union_fov(
                    target,
                    vehicle_length_m,
                    vehicle_width_m,
                    maximum_reference_range_m,
                ),
            )
        )
    return output


def _pointcloud_xyz(cloud: Any, expected_frame_id: str) -> np.ndarray:
    """View decoded perception-ws XYZ fields without per-point iteration."""

    if str(cloud.header.frame_id) != expected_frame_id:
        raise RuntimeError(
            f"decoded cloud frame {cloud.header.frame_id!r} != "
            f"{expected_frame_id!r}"
        )
    fields = {field.name: field for field in cloud.fields}
    missing = sorted({"x", "y", "z"} - set(fields))
    if missing:
        raise RuntimeError(f"decoded cloud is missing fields {missing}")
    for name in ("x", "y", "z"):
        if int(fields[name].datatype) != 7 or int(fields[name].count) != 1:
            raise RuntimeError(f"decoded {name} must be scalar FLOAT32")
    count = int(cloud.width) * int(cloud.height)
    if bool(cloud.is_bigendian):
        endian = ">"
    else:
        endian = "<"
    if int(cloud.row_step) != int(cloud.point_step) * int(cloud.width):
        raise RuntimeError("decoded cloud row padding is unsupported")
    if len(cloud.data) < int(cloud.row_step) * int(cloud.height):
        raise RuntimeError("decoded cloud data is truncated")
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4"] * 3,
            "offsets": [
                int(fields["x"].offset),
                int(fields["y"].offset),
                int(fields["z"].offset),
            ],
            "itemsize": int(cloud.point_step),
        }
    )
    view = np.frombuffer(cloud.data, dtype=dtype, count=count)
    # A dense copy makes the downstream vector operations contiguous while
    # retaining only the three fields needed by this audit.
    return np.column_stack((view["x"], view["y"], view["z"])).astype(
        np.float64, copy=False
    )


def read_stage_b_stamps(
    stage_b_bag: Path,
    *,
    topic: str = DETECTION_TOPIC,
    start_stamp_ns: int | None = None,
    end_stamp_ns: int | None = None,
) -> list[int]:
    """Stream unique semantic header stamps from a Stage B output bag."""

    reader, topic_types, deserialize_message, get_message = _open_reader(
        stage_b_bag
    )
    actual = topic_types.get(topic)
    if actual != POINTCLOUD_TYPE:
        raise RuntimeError(
            f"{topic} has type {actual!r}, expected {POINTCLOUD_TYPE!r}"
        )
    message_class = get_message(actual)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    stamps: set[int] = set()
    while reader.has_next():
        message_topic, serialized, _ = reader.read_next()
        if message_topic != topic:
            continue
        cloud = deserialize_message(serialized, message_class)
        stamp_ns = ros_stamp_ns(cloud.header.stamp)
        if start_stamp_ns is not None and stamp_ns < start_stamp_ns:
            continue
        if end_stamp_ns is not None and stamp_ns > end_stamp_ns:
            continue
        stamps.add(stamp_ns)
    if not stamps:
        raise RuntimeError(
            f"{stage_b_bag} yielded no {topic} header stamps in the "
            "requested interval"
        )
    return sorted(stamps)


def dataset_artifact_identity(path: Path) -> dict[str, Any]:
    """Recompute the monitor's path plus recursive size/mtime inventory."""

    resolved = path.resolve(strict=True)
    if resolved.is_file():
        files = [resolved]
        root = resolved.parent
    elif resolved.is_dir():
        files = sorted(value for value in resolved.rglob("*") if value.is_file())
        root = resolved
    else:
        raise ValueError(f"bag artifact is not a file/directory: {resolved}")
    records = []
    for value in files:
        stat = value.stat()
        records.append(
            {
                "relative_path": (
                    value.name
                    if resolved.is_file()
                    else str(value.relative_to(root))
                ),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    if not records:
        raise ValueError(f"bag artifact contains no files: {resolved}")
    canonical = json.dumps(
        records, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "path": str(resolved),
        "identity_scope": (
            "resolved path plus recursive file size/mtime inventory"
        ),
        "file_count": len(records),
        "total_size_bytes": sum(record["size_bytes"] for record in records),
        "inventory_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": records,
    }


def _bound_runtime_file_identity(
    bound: Any, *, label: str
) -> dict[str, Any]:
    """Validate one monitor-bound runtime file against its current bytes."""

    if not isinstance(bound, dict):
        raise ValueError(f"full monitor has no {label} file binding")
    required = ("resolved_path", "size_bytes", "mtime_ns", "sha256")
    if any(field_name not in bound for field_name in required):
        raise ValueError(f"full monitor {label} file binding is incomplete")
    path = Path(str(bound["resolved_path"]))
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError(
            f"full monitor {label} bound file is unavailable: {path}"
        ) from error
    stat = resolved.stat()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if (
        str(resolved) != str(bound["resolved_path"])
        or int(stat.st_size) != bound["size_bytes"]
        or int(stat.st_mtime_ns) != bound["mtime_ns"]
        or digest != bound["sha256"]
    ):
        raise ValueError(
            f"full monitor {label} bound file identity has changed"
        )
    return {
        "resolved_path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": digest,
    }


def _bound_capture_file_identity(
    bound: Any, *, label: str, invoked_path_required: bool = False
) -> dict[str, Any]:
    """Validate schema-1 capture path/size/SHA against current bytes."""

    if not isinstance(bound, Mapping):
        raise ValueError(f"capture report has no {label} file binding")
    required = ("resolved_path", "size_bytes", "sha256", "hash_kind")
    if any(field_name not in bound for field_name in required):
        raise ValueError(f"capture report {label} file binding is incomplete")
    if bound.get("hash_kind") != "full-file SHA-256":
        raise ValueError(f"capture report {label} does not use full-file SHA-256")
    if invoked_path_required and not isinstance(bound.get("invoked_path"), str):
        raise ValueError(f"capture report {label} has no invoked_path")
    recorded_path = Path(str(bound["resolved_path"]))
    try:
        resolved = recorded_path.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError(
            f"capture report {label} bound file is unavailable: "
            f"{recorded_path}"
        ) from error
    if not resolved.is_file():
        raise ValueError(f"capture report {label} is not a regular file")
    if invoked_path_required:
        invoked = Path(str(bound["invoked_path"]))
        try:
            invoked_resolved = invoked.resolve(strict=True)
        except FileNotFoundError as error:
            raise ValueError(
                f"capture report {label} invoked file is unavailable: "
                f"{invoked}"
            ) from error
        if invoked_resolved != resolved:
            raise ValueError(
                f"capture report {label} invoked/resolved paths differ"
            )
    stat = resolved.stat()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if (
        str(resolved) != str(bound["resolved_path"])
        or int(stat.st_size) != bound["size_bytes"]
        or digest != bound["sha256"]
    ):
        raise ValueError(
            f"capture report {label} bound file identity has changed"
        )
    return {
        "resolved_path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": digest,
        **(
            {"invoked_path": str(bound["invoked_path"])}
            if invoked_path_required
            else {}
        ),
    }


def _nested_mapping(root: Mapping[str, Any], *keys: str) -> Mapping[str, Any]:
    value: Any = root
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(
                "segmentation config is missing " + ".".join(keys)
            )
        value = value[key]
    if not isinstance(value, Mapping):
        raise ValueError(
            "segmentation config value is not a mapping: "
            + ".".join(keys)
        )
    return value


def _validate_stage_a_runtime_authority(
    payload: Mapping[str, Any],
    reconstruction: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind an authentic reconstruction to v21's executed Stage-A bytes.

    Schema-3 v21 records the executed component binary and its ROS parameter
    file, but not an independent source-file manifest.  Therefore this closes
    runtime/config authority without claiming source-checkout equivalence.
    """

    bindings = payload.get("bindings")
    if not isinstance(bindings, Mapping):
        raise ValueError("full monitor has no bindings object")
    configs = bindings.get("configs")
    components = bindings.get("composed_shared_libraries")
    end_hashes = bindings.get("end_hashes")
    if not isinstance(configs, Mapping):
        raise ValueError("full monitor has no runtime config bindings")
    if not isinstance(components, Mapping):
        raise ValueError("full monitor has no component bindings")
    if not isinstance(end_hashes, Mapping):
        raise ValueError("full monitor has no end-hash bindings")
    config_identity = _bound_runtime_file_identity(
        configs.get("segmentation"), label="segmentation config"
    )
    component_identity = _bound_runtime_file_identity(
        components.get("segmentation_component"),
        label="segmentation component",
    )
    if end_hashes.get("segmentation_config_sha256") != config_identity[
        "sha256"
    ]:
        raise ValueError("full monitor segmentation config end hash differs")
    if end_hashes.get("segmentation_component_sha256") != component_identity[
        "sha256"
    ]:
        raise ValueError(
            "full monitor segmentation component end hash differs"
        )

    document = yaml.safe_load(
        Path(config_identity["resolved_path"]).read_text(encoding="utf-8")
    )
    parameters = _nested_mapping(
        document, "laguna_segmentation", "ros__parameters"
    )
    synchronization = _nested_mapping(parameters, "synchronization")
    motion = _nested_mapping(parameters, "motion_compensation")
    adapter = _nested_mapping(parameters, "input_adapter")
    segmentation = _nested_mapping(parameters, "segmentation")
    sensors = _nested_mapping(parameters, "sensors")

    required_config_fields = (
        (synchronization, "tolerance_ms", "synchronization"),
        (synchronization, "queue_size", "synchronization"),
        (motion, "enabled", "motion_compensation"),
        (motion, "maximum_capture_span_s", "motion_compensation"),
        (motion, "reference_time", "motion_compensation"),
        (motion, "bucket_width_s", "motion_compensation"),
        (motion, "odom_maximum_side_gap_s", "motion_compensation"),
        (motion, "ego_rear_to_cg_x_m", "motion_compensation"),
        (motion, "ego_odometry_topic", "motion_compensation"),
        (motion, "map_frame", "motion_compensation"),
        (motion, "ego_child_frame", "motion_compensation"),
        (
            adapter,
            "minimum_existence_probability_uint8",
            "input_adapter",
        ),
        (segmentation, "max_rows", "segmentation"),
        (segmentation, "columns", "segmentation"),
        (segmentation, "min_azimuth_rad", "segmentation"),
        (segmentation, "max_azimuth_rad", "segmentation"),
        (segmentation, "wrap_azimuth", "segmentation"),
    )
    for section, field_name, section_name in required_config_fields:
        if field_name not in section:
            raise ValueError(
                "runtime-bound segmentation config is missing "
                f"{section_name}.{field_name}"
            )

    configured_contract = {
        "stage_a_header_sync_tolerance_ns": int(
            round(float(synchronization.get("tolerance_ms")) * 1.0e6)
        ),
        "stage_a_sync_queue_size": int(synchronization.get("queue_size")),
        "minimum_existence_probability_uint8": int(
            adapter.get("minimum_existence_probability_uint8")
        ),
        "maximum_capture_span_ns": int(
            round(float(motion.get("maximum_capture_span_s")) * NS_PER_SECOND)
        ),
        "stage_a_stamp_mode": str(motion.get("reference_time")),
        "motion_bucket_width_ns": int(
            round(float(motion.get("bucket_width_s")) * NS_PER_SECOND)
        ),
        "ego_maximum_side_gap_ns": int(
            round(float(motion.get("odom_maximum_side_gap_s")) * NS_PER_SECOND)
        ),
        "ego_rear_to_cg_x_m": float(motion.get("ego_rear_to_cg_x_m")),
        "range_image_rows": int(segmentation.get("max_rows")),
        "range_image_columns": int(segmentation.get("columns")),
        "range_image_minimum_azimuth_rad": float(
            segmentation.get("min_azimuth_rad")
        ),
        "range_image_maximum_azimuth_rad": float(
            segmentation.get("max_azimuth_rad")
        ),
        "range_image_wrap_azimuth": bool(
            segmentation.get("wrap_azimuth")
        ),
        "motion_compensation_enabled": bool(motion.get("enabled")),
    }
    expected_contract = dict(reconstruction)
    expected_contract["stage_a_stamp_mode"] = (
        "scan_end"
        if expected_contract.get("stage_a_stamp_mode") == "auto"
        else expected_contract.get("stage_a_stamp_mode")
    )
    for key, expected in expected_contract.items():
        if key not in configured_contract:
            raise ValueError(f"unknown Stage-A reconstruction field: {key}")
        actual = configured_contract[key]
        if isinstance(expected, float):
            matches = math.isclose(
                float(actual), expected, rel_tol=0.0, abs_tol=1.0e-12
            )
        else:
            matches = actual == expected
        if not matches:
            raise ValueError(
                "Stage-A reconstruction differs from runtime-bound config: "
                f"{key} CLI={expected!r} config={actual!r}"
            )
    frozen_expected = {
        "range_image_rows": 64,
        "range_image_columns": 1100,
        "range_image_minimum_azimuth_rad": -1.11,
        "range_image_maximum_azimuth_rad": 1.11,
        "range_image_wrap_azimuth": False,
        "motion_compensation_enabled": True,
    }
    for key, expected in frozen_expected.items():
        if configured_contract[key] != expected:
            raise ValueError(
                "runtime-bound Stage-A config is unsupported by authentic "
                f"reconstruction: {key}={configured_contract[key]!r}"
            )
    fixed_scalar_contract = {
        "output_frame": "base_link",
        "motion_compensation.ego_odometry_topic": (
            "/localization/global/odom"
        ),
        "motion_compensation.map_frame": "map",
        "motion_compensation.ego_child_frame": "cg",
    }
    configured_scalars = {
        "output_frame": parameters.get("output_frame"),
        "motion_compensation.ego_odometry_topic": motion.get(
            "ego_odometry_topic"
        ),
        "motion_compensation.map_frame": motion.get("map_frame"),
        "motion_compensation.ego_child_frame": motion.get(
            "ego_child_frame"
        ),
    }
    for key, expected in fixed_scalar_contract.items():
        if configured_scalars[key] != expected:
            raise ValueError(
                "runtime-bound Stage-A frame/topic config differs from "
                f"authentic reconstruction: {key}="
                f"{configured_scalars[key]!r}"
            )
    topic_by_sensor_name = {
        extrinsic.name: (topic, extrinsic)
        for topic, extrinsic in SENSORS.items()
    }
    for sensor_name, (topic, extrinsic) in topic_by_sensor_name.items():
        configured_sensor = _nested_mapping(sensors, sensor_name)
        expected_extrinsic = (
            extrinsic.x_m,
            extrinsic.y_m,
            extrinsic.z_m,
            0.0,
            0.0,
            extrinsic.yaw_rad,
        )
        actual_extrinsic = configured_sensor.get("extrinsic_xyz_rpy")
        if (
            configured_sensor.get("topic") != topic
            or configured_sensor.get("frame_id") != extrinsic.frame_id
            or configured_sensor.get("sensor_id") != extrinsic.sensor_id
            or not isinstance(actual_extrinsic, list)
            or len(actual_extrinsic) != len(expected_extrinsic)
            or any(
                not math.isclose(
                    float(actual), expected, rel_tol=0.0, abs_tol=1.0e-12
                )
                for actual, expected in zip(
                    actual_extrinsic, expected_extrinsic
                )
            )
        ):
            raise ValueError(
                "runtime-bound Stage-A sensor config differs from authentic "
                f"reconstruction: sensors.{sensor_name}"
            )
    return {
        "authoritative": True,
        "authority_scope": (
            "monitor-bound executed segmentation component binary and exact "
            "segmentation ROS parameter file; schema-3 v21 has no independent "
            "source-file manifest"
        ),
        "segmentation_config": config_identity,
        "segmentation_component": component_identity,
        "configured_reconstruction": configured_contract,
    }


def _validate_capture_stage_a_overrides(
    config_path: Path, overrides: Any
) -> dict[str, Any]:
    """Validate the runner's explicit Stage-A overrides.

    The currently supported overrides affect segmentation labels after
    the decoded-input/range-pixel boundary used by this visibility audit.
    They are nevertheless provenance-critical and are recorded explicitly.
    Any unknown override fails closed because it could alter reconstruction.
    """

    if not isinstance(overrides, Mapping):
        raise ValueError("capture report stage_a_parameter_overrides is invalid")
    allowed = {
        "segmentation.minimum_ground_pair_distance_m",
        "merge.vertical_ground_cleanup.enabled",
        "merge.vertical_ground_cleanup.maximum_ground_height_m",
    }
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(
            "capture report has unsupported Stage-A parameter overrides: "
            f"{unknown}"
        )
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parameters = _nested_mapping(
        document, "laguna_segmentation", "ros__parameters"
    )
    segmentation = _nested_mapping(parameters, "segmentation")
    merge = _nested_mapping(parameters, "merge")
    vertical_cleanup = _nested_mapping(merge, "vertical_ground_cleanup")
    base_ground_pair = segmentation.get("minimum_ground_pair_distance_m")
    base_cleanup = vertical_cleanup.get("enabled")
    base_cleanup_maximum_height = vertical_cleanup.get(
        "maximum_ground_height_m"
    )
    base_cleanup_minimum_elevated_points = vertical_cleanup.get(
        "minimum_elevated_cluster_points"
    )
    if not isinstance(base_ground_pair, (int, float)) or not math.isfinite(
        float(base_ground_pair)
    ):
        raise ValueError(
            "capture-bound segmentation config has invalid ground-pair "
            "distance"
        )
    if not isinstance(base_cleanup, bool):
        raise ValueError(
            "capture-bound segmentation config has invalid vertical cleanup"
        )
    if (
        not isinstance(base_cleanup_maximum_height, (int, float))
        or isinstance(base_cleanup_maximum_height, bool)
        or not math.isfinite(float(base_cleanup_maximum_height))
    ):
        raise ValueError(
            "capture-bound segmentation config has invalid vertical cleanup "
            "maximum height"
        )
    if (
        isinstance(base_cleanup_minimum_elevated_points, bool)
        or not isinstance(base_cleanup_minimum_elevated_points, int)
        or base_cleanup_minimum_elevated_points < 1
    ):
        raise ValueError(
            "capture-bound segmentation config has invalid vertical cleanup "
            "minimum elevated cluster points"
        )
    ground_pair = overrides.get(
        "segmentation.minimum_ground_pair_distance_m", base_ground_pair
    )
    cleanup = overrides.get(
        "merge.vertical_ground_cleanup.enabled", base_cleanup
    )
    cleanup_maximum_height = overrides.get(
        "merge.vertical_ground_cleanup.maximum_ground_height_m",
        base_cleanup_maximum_height,
    )
    if (
        not isinstance(ground_pair, (int, float))
        or isinstance(ground_pair, bool)
        or not math.isfinite(float(ground_pair))
        or float(ground_pair) < 0.0
    ):
        raise ValueError(
            "capture report ground-pair distance override is invalid"
        )
    if not isinstance(cleanup, bool):
        raise ValueError(
            "capture report vertical cleanup override must be boolean"
        )
    if (
        not isinstance(cleanup_maximum_height, (int, float))
        or isinstance(cleanup_maximum_height, bool)
        or not math.isfinite(float(cleanup_maximum_height))
    ):
        raise ValueError(
            "capture report vertical cleanup maximum-height override must "
            "be finite"
        )
    return {
        "raw_authentic_boundary_affected": False,
        "boundary_note": (
            "ground-pair and vertical-cleanup overrides act after the exact "
            "decoded adapter/range-pixel observability boundary"
        ),
        "effective_values": {
            "segmentation.minimum_ground_pair_distance_m": float(ground_pair),
            "merge.vertical_ground_cleanup.enabled": cleanup,
            "merge.vertical_ground_cleanup.maximum_ground_height_m": float(
                cleanup_maximum_height
            ),
            "merge.vertical_ground_cleanup.minimum_elevated_cluster_points": (
                base_cleanup_minimum_elevated_points
            ),
        },
        "explicit_overrides": dict(overrides),
    }


def read_stage_b_capture_authority(
    capture_report: Path,
    *,
    stage_b_bag: Path,
    decoded_bag: Path,
    raw_bag: Path,
    stage_a_reconstruction: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind a Stage-B bag's authentic visibility audit to its live capture."""

    path = capture_report.resolve(strict=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("capture report JSON root must be an object")
    expected_header = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "accepted": True,
    }
    for key, expected in expected_header.items():
        if payload.get(key) != expected:
            raise ValueError(
                f"capture report {key}={payload.get(key)!r}, expected "
                f"{expected!r}"
            )

    expected_paths = {
        "output_bag": stage_b_bag,
        "inputs.raw_bag": raw_bag,
        "inputs.decoded_bag": decoded_bag,
    }
    inputs = payload.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ValueError("capture report has no inputs object")
    observed_paths = {
        "output_bag": payload.get("output_bag"),
        "inputs.raw_bag": inputs.get("raw_bag"),
        "inputs.decoded_bag": inputs.get("decoded_bag"),
    }
    for label, expected_path in expected_paths.items():
        observed = observed_paths[label]
        if not isinstance(observed, str):
            raise ValueError(f"capture report has no {label} path")
        try:
            observed_resolved = Path(observed).resolve(strict=True)
            expected_resolved = expected_path.resolve(strict=True)
        except FileNotFoundError as error:
            raise ValueError(
                f"capture report {label} path is unavailable"
            ) from error
        if observed_resolved != expected_resolved:
            raise ValueError(f"capture report {label} differs from CLI")

    runtime = payload.get("runtime_binding")
    if not isinstance(runtime, Mapping):
        raise ValueError("capture report has no runtime_binding object")
    config_identity = _bound_capture_file_identity(
        runtime.get("segmentation_config"), label="segmentation config"
    )
    package = runtime.get("runtime_package")
    if not isinstance(package, Mapping):
        raise ValueError("capture report has no runtime_package binding")
    executables = package.get("executables")
    if not isinstance(executables, Mapping):
        raise ValueError("capture report has no executable bindings")
    executable_identity = _bound_capture_file_identity(
        executables.get("segmentation_node"),
        label="segmentation_node executable",
        invoked_path_required=True,
    )
    overrides = _validate_capture_stage_a_overrides(
        Path(config_identity["resolved_path"]),
        runtime.get("stage_a_parameter_overrides"),
    )

    # Reuse the exact schema-3 runtime/config reconstruction validator after
    # independently closing schema-1's path/size/SHA identities.
    pseudo_monitor = {
        "bindings": {
            "configs": {"segmentation": config_identity},
            "composed_shared_libraries": {
                "segmentation_component": executable_identity
            },
            "end_hashes": {
                "segmentation_config_sha256": config_identity["sha256"],
                "segmentation_component_sha256": executable_identity[
                    "sha256"
                ],
            },
        }
    }
    runtime_authority = _validate_stage_a_runtime_authority(
        pseudo_monitor, stage_a_reconstruction
    )
    runtime_authority["segmentation_executable"] = runtime_authority.pop(
        "segmentation_component"
    )
    runtime_authority.update(
        {
            "authority_scope": (
                "capture-bound standalone segmentation_node executable and "
                "exact segmentation ROS parameter file"
            ),
            "stage_a_parameter_overrides": overrides,
        }
    )
    return {
        "binding_kind": "accepted_stage_b_window_capture_report",
        "capture_report_path": str(path),
        "capture_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "schema_version": 1,
        "artifact_kind": payload["artifact_kind"],
        "execution_status": payload["execution_status"],
        "accepted": True,
        "output_bag": str(stage_b_bag.resolve(strict=True)),
        "raw_bag": str(raw_bag.resolve(strict=True)),
        "decoded_bag": str(decoded_bag.resolve(strict=True)),
        "stage_a_runtime_authority": runtime_authority,
    }


def read_full_monitor_stamps(
    monitor_json: Path,
    *,
    decoded_bag: Path | None = None,
    raw_bag: Path | None = None,
    require_authoritative_stage_a: bool = False,
    stage_a_reconstruction: Mapping[str, Any] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Read all Stage-B stamps from accepted bagless online evidence."""

    path = monitor_json.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("full monitor JSON root must be an object")
    if payload.get("schema_version") != 3:
        raise ValueError("full monitor must use schema_version=3")
    if payload.get("artifact_kind") != (
        "lidar_detection_full_live_online_evidence"
    ):
        raise ValueError("unexpected full monitor artifact_kind")
    classification = payload.get("completion_classification")
    if classification not in {"PASS", "SOURCE_LIMITED_COMPLETE"}:
        raise ValueError("full monitor is not an accepted completion class")
    if payload.get("accepted_complete_online_evidence") is not True:
        raise ValueError("full monitor is not accepted online evidence")
    if payload.get("result_bag_created") is not False:
        raise ValueError("full monitor stamp source must be bagless online evidence")
    if payload.get("monitor_contract_errors") != []:
        raise ValueError("full monitor contains contract errors")
    if classification == "PASS" and payload.get(
        "strict_complete_online_evidence"
    ) is not True:
        raise ValueError("PASS monitor is not strict-complete evidence")
    if classification == "SOURCE_LIMITED_COMPLETE" and payload.get(
        "source_limited_complete_online_evidence"
    ) is not True:
        raise ValueError(
            "source-limited monitor lacks accepted source-limited evidence"
        )

    compact = payload.get("compact_sequences")
    if not isinstance(compact, dict):
        raise ValueError("full monitor has no compact_sequences object")
    expected_fields = [
        "header_stamp_ns",
        "detections[measurement_stamp_ns,map_x_m,map_y_m,map_yaw_rad,"
        "base_x_m,base_y_m,base_yaw_rad,measurement_time_offset_s,"
        "cluster_label,point_count]",
    ]
    if compact.get("stage_b_frame_fields") != expected_fields:
        raise ValueError("full monitor Stage-B compact field contract changed")
    raw_frames = compact.get("stage_b_frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError("full monitor has no Stage-B frame sequence")
    stamps: list[int] = []
    previous: int | None = None
    for index, frame in enumerate(raw_frames):
        if (
            not isinstance(frame, list)
            or len(frame) != 2
            or not isinstance(frame[0], int)
            or not isinstance(frame[1], list)
        ):
            raise ValueError(f"invalid compact Stage-B frame {index}")
        stamp = int(frame[0])
        if previous is not None and stamp <= previous:
            raise ValueError("full monitor Stage-B stamps are not increasing")
        stamps.append(stamp)
        previous = stamp
    topic_report = payload.get("topics", {}).get(DETECTION_TOPIC)
    if not isinstance(topic_report, dict):
        raise ValueError("full monitor has no vehicle-detection topic report")
    if topic_report.get("count") != len(stamps):
        raise ValueError("compact Stage-B count differs from topic evidence")
    if topic_report.get("count_matches_expected") is not True:
        raise ValueError("full monitor Stage-B topic count is incomplete")
    expected_exact_frames = payload.get("expected_exact_frames")
    expected_source_frames = payload.get("expected_source_frames")
    if (
        not isinstance(expected_exact_frames, int)
        or expected_exact_frames != len(stamps)
    ):
        raise ValueError(
            "full monitor expected_exact_frames differs from Stage-B stamps"
        )
    if (
        not isinstance(expected_source_frames, int)
        or expected_source_frames < expected_exact_frames
    ):
        raise ValueError("full monitor expected_source_frames is invalid")
    source_frames_without_stage_b_stamp = (
        expected_source_frames - expected_exact_frames
    )
    if classification == "PASS" and source_frames_without_stage_b_stamp != 0:
        raise ValueError("strict PASS monitor has missing Stage-B source stamps")
    stamp_digest = hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()
    topic_stamps = topic_report.get("stamps")
    if (
        not isinstance(topic_stamps, dict)
        or topic_stamps.get("semantic_stamp_sha256") != stamp_digest
        or topic_stamps.get("unique_stamp_count") != len(stamps)
        or topic_stamps.get("reversed_transition_count") != 0
        or topic_stamps.get("duplicate_stamp_count") != 0
    ):
        raise ValueError("full monitor Stage-B semantic-stamp evidence differs")

    bindings = payload.get("bindings")
    if not isinstance(bindings, dict):
        raise ValueError("full monitor has no bindings object")
    inputs = bindings.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("full monitor has no input bindings")
    for name, expected_path in (
        ("decoded_bag", decoded_bag),
        ("raw_bag", raw_bag),
    ):
        if expected_path is None:
            continue
        bound = inputs.get(name)
        current = dataset_artifact_identity(expected_path)
        identity_fields = (
            "path",
            "identity_scope",
            "file_count",
            "total_size_bytes",
            "inventory_sha256",
            "files",
        )
        if not isinstance(bound, dict) or any(
            bound.get(field_name) != current[field_name]
            for field_name in identity_fields
        ):
            raise ValueError(f"full monitor {name} binding differs from CLI")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    end_hashes = bindings.get("end_hashes")
    runtime_monitor_sha256 = (
        end_hashes.get("monitor_sha256")
        if isinstance(end_hashes, dict)
        else None
    )
    if (
        not isinstance(runtime_monitor_sha256, str)
        or len(runtime_monitor_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in runtime_monitor_sha256
        )
    ):
        raise ValueError("full monitor has no valid runtime monitor hash binding")
    binding = {
        "binding_kind": "accepted_full_live_online_monitor",
        "monitor_path": str(path),
        "monitor_report_sha256": digest,
        "monitor_runtime_sha256": runtime_monitor_sha256,
        "artifact_kind": payload["artifact_kind"],
        "schema_version": payload["schema_version"],
        "completion_classification": classification,
        "accepted_complete_online_evidence": True,
        "result_bag_created": False,
        "stage_b_frames": len(stamps),
        "expected_exact_frames": expected_exact_frames,
        "expected_source_frames": expected_source_frames,
        "source_frames_without_stage_b_stamp": (
            source_frames_without_stage_b_stamp
        ),
        "section_v_source_denominator_complete": (
            source_frames_without_stage_b_stamp == 0
        ),
        "semantic_stamp_sha256": stamp_digest,
    }
    if require_authoritative_stage_a:
        if stage_a_reconstruction is None:
            raise ValueError(
                "authoritative Stage-A reconstruction contract is required"
            )
        binding["stage_a_runtime_authority"] = (
            _validate_stage_a_runtime_authority(
                payload, stage_a_reconstruction
            )
        )
    else:
        binding["stage_a_runtime_authority"] = {
            "authoritative": False,
            "reason": (
                "not requested; legacy schema-2 observability remains "
                "compatible without Stage-A runtime reconstruction"
            ),
        }
    return stamps, binding


def _ros_imports() -> tuple[Any, Any, Any]:
    """Load ROS lazily so pure-function tests need no bag access."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise RuntimeError(
            "ROS 2 Python modules are unavailable; source "
            "/opt/ros/jazzy/setup.bash and the matching race_common or "
            "perception-ws overlay"
        ) from error
    return rosbag2_py, deserialize_message, get_message


def read_truth_for_windows(
    raw_bag: Path,
    windows: Sequence[Sequence[int]],
    target_id: int,
) -> tuple[list[PoseSample], list[PoseSample]]:
    """Reuse the Stage A/B bounded truth reader for each disjoint window."""

    targets: list[PoseSample] = []
    egos: list[PoseSample] = []
    for window in windows:
        if not window:
            continue
        window_targets, window_egos = read_truth_samples(
            raw_bag,
            int(window[0]),
            int(window[-1]),
            target_id,
        )
        targets.extend(window_targets)
        egos.extend(window_egos)
    return _deduplicate(targets), _deduplicate(egos)


def read_decoded_observations(
    decoded_bag: Path,
    references: Sequence[ReferenceFrame],
    config: RoiConfig,
    *,
    sync_tolerance_ns: int,
    window_gap_ns: int,
    stage_a_header_sync_tolerance_ns: int = 1_000_000,
    stage_a_sync_queue_size: int = 64,
    minimum_existence_probability_uint8: int = 128,
    maximum_relative_time_ns: int = 125_000_000,
    maximum_capture_span_ns: int = 120_000_000,
    stage_a_stamp_mode: str = "scan_end",
    visibility_mode: str = LEGACY_RAW_VISIBILITY_MODE,
    target_samples: Sequence[PoseSample] = (),
    ego_samples: Sequence[PoseSample] = (),
    ego_rear_to_cg_x_m: float = 1.248,
    ego_maximum_side_gap_s: float = 0.020,
    target_maximum_side_gap_s: float = 0.25,
    motion_bucket_width_ns: int = 5_000_000,
) -> dict[int, dict[str, SensorRoiObservation]]:
    """Align raw clouds through Stage A's causal semantic-stamp contract.

    A deskewed Stage A/Stage B header is not a decoded cloud header.  It is the
    latest finite emitted-ray capture instant over one deterministically
    synchronized three-cloud set under Laguna's current ``scan_end`` contract.
    This function reconstructs that reference from decoded fields and then
    applies ``sync_tolerance_ns`` only to the selected semantic reference.
    """

    if sync_tolerance_ns < 0:
        raise ValueError("sync_tolerance_ns must be non-negative")
    if stage_a_header_sync_tolerance_ns < 0:
        raise ValueError(
            "stage_a_header_sync_tolerance_ns must be non-negative"
        )
    if stage_a_sync_queue_size < 1:
        raise ValueError("stage_a_sync_queue_size must be positive")
    if maximum_relative_time_ns <= 0:
        raise ValueError("maximum_relative_time_ns must be positive")
    if maximum_capture_span_ns <= 0:
        raise ValueError("maximum_capture_span_ns must be positive")
    if stage_a_stamp_mode not in {
        "auto",
        "scan_end",
        "deskew_midpoint",
        "front_header",
    }:
        raise ValueError("invalid stage_a_stamp_mode")
    if visibility_mode not in VISIBILITY_MODES:
        raise ValueError(f"visibility_mode must be one of {VISIBILITY_MODES}")
    if visibility_mode == STAGE_A_AUTHENTIC_VISIBILITY_MODE:
        if stage_a_stamp_mode not in {"auto", "scan_end"}:
            raise ValueError(
                "stage-a-authentic visibility only supports scan_end/auto"
            )
        if not target_samples or not ego_samples:
            raise ValueError(
                "stage-a-authentic visibility requires target and ego samples"
            )
        if motion_bucket_width_ns <= 0:
            raise ValueError("motion_bucket_width_ns must be positive")
        prepared_target_samples = prepare_pose_series(target_samples)
        prepared_ego_samples = prepare_pose_series(ego_samples)
    else:
        prepared_target_samples = None
        prepared_ego_samples = None
    resolved = {
        frame.stamp_ns: frame.target
        for frame in references
        if frame.target is not None
    }
    observations: dict[int, dict[str, SensorRoiObservation]] = {
        stamp: {} for stamp in resolved
    }
    if not resolved:
        return observations

    reader, topic_types, deserialize_message, get_message = _open_reader(
        decoded_bag
    )
    message_classes: dict[str, Any] = {}
    for topic in SENSORS:
        actual = topic_types.get(topic)
        if actual != POINTCLOUD_TYPE:
            raise RuntimeError(
                f"{topic} has type {actual!r}, expected {POINTCLOUD_TYPE!r}"
            )
        message_classes[topic] = get_message(actual)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(SENSORS)))

    windows = group_stamp_windows(list(resolved), window_gap_ns)
    for window in windows:
        # Bounded margins find every cloud capable of producing the requested
        # semantic stamps, including supported small negative ray offsets.
        seek_start_ns = max(
            0,
            window[0]
            - maximum_relative_time_ns
            - stage_a_header_sync_tolerance_ns
            - sync_tolerance_ns,
        )
        stop_ns = (
            window[-1]
            + maximum_relative_time_ns
            + stage_a_header_sync_tolerance_ns
            + sync_tolerance_ns
        )
        reader.seek(seek_start_ns)

        def decoded_messages() -> Iterable[DecodedCloudMessage]:
            while reader.has_next():
                topic, serialized, record_stamp_ns = reader.read_next()
                if int(record_stamp_ns) > stop_ns:
                    break
                if topic not in SENSORS:
                    continue
                cloud = deserialize_message(
                    serialized, message_classes[topic]
                )
                yield DecodedCloudMessage(
                    sensor_name=SENSORS[topic].name,
                    header_stamp_ns=ros_stamp_ns(cloud.header.stamp),
                    payload=(topic, cloud),
                )

        best_alignment: dict[int, tuple[Any, ...]] = {}
        synchronized_sets = iter_stage_a_synchronized_sets(
            decoded_messages(),
            header_sync_tolerance_ns=stage_a_header_sync_tolerance_ns,
            queue_size=stage_a_sync_queue_size,
        )
        for synchronized in synchronized_sets:
            timings = [
                _stage_a_cloud_timing(
                    message.payload[1],
                    minimum_existence_probability_uint8=(
                        minimum_existence_probability_uint8
                    ),
                )
                for message in synchronized
            ]
            (
                scan_end_reference_stamp_ns,
                minimum_capture_stamp_ns,
                maximum_capture_stamp_ns,
            ) = stage_a_semantic_reference_stamp(
                timings,
                reference_mode="scan_end",
                maximum_capture_span_ns=maximum_capture_span_ns,
            )
            (
                deskew_midpoint_reference_stamp_ns,
                _,
                _,
            ) = stage_a_semantic_reference_stamp(
                timings,
                reference_mode="deskew_midpoint",
                maximum_capture_span_ns=maximum_capture_span_ns,
            )
            alignment = match_stage_a_semantic_stamp(
                window,
                front_header_stamp_ns=synchronized[0].header_stamp_ns,
                scan_end_reference_stamp_ns=scan_end_reference_stamp_ns,
                deskew_midpoint_reference_stamp_ns=(
                    deskew_midpoint_reference_stamp_ns
                ),
                maximum_delta_ns=sync_tolerance_ns,
                stamp_mode=stage_a_stamp_mode,
            )
            if alignment is None:
                continue
            (
                requested_stamp,
                selected_reference_stamp_ns,
                timestamp_alignment_mode,
            ) = alignment
            alignment_key = (
                abs(selected_reference_stamp_ns - requested_stamp),
                selected_reference_stamp_ns,
                tuple(message.header_stamp_ns for message in synchronized),
            )
            previous_key = best_alignment.get(requested_stamp)
            if previous_key is not None and previous_key <= alignment_key:
                continue

            target = resolved[requested_stamp]
            assert target is not None
            selected: dict[str, SensorRoiObservation] = {}
            timing_by_header_and_sensor = {
                (message.sensor_name, message.header_stamp_ns): timing
                for message, timing in zip(synchronized, timings)
            }
            for message in synchronized:
                topic, cloud = message.payload
                extrinsic = SENSORS[topic]
                timing = timing_by_header_and_sensor[
                    (message.sensor_name, message.header_stamp_ns)
                ]
                xyz = _pointcloud_xyz(cloud, extrinsic.frame_id)
                observation = observe_sensor_points(
                    xyz,
                    extrinsic,
                    target,
                    config,
                    message_stamp_ns=message.header_stamp_ns,
                    requested_stamp_ns=requested_stamp,
                    scan_reference_stamp_ns=selected_reference_stamp_ns,
                    minimum_capture_stamp_ns=(
                        timing.minimum_capture_stamp_ns
                    ),
                    maximum_capture_stamp_ns=(
                        timing.maximum_capture_stamp_ns
                    ),
                    timestamp_alignment_mode=timestamp_alignment_mode,
                )
                if visibility_mode == STAGE_A_AUTHENTIC_VISIBILITY_MODE:
                    authentic = stage_a_authentic_points(
                        cloud,
                        expected_frame_id=extrinsic.frame_id,
                        minimum_existence_probability_uint8=(
                            minimum_existence_probability_uint8
                        ),
                    )
                    visibility = pointwise_visibility_in_target_rectangle(
                        authentic,
                        extrinsic,
                        scan_reference_stamp_ns=(
                            selected_reference_stamp_ns
                        ),
                        minimum_capture_stamp_ns=minimum_capture_stamp_ns,
                        maximum_capture_stamp_ns=maximum_capture_stamp_ns,
                        target_samples=prepared_target_samples,
                        ego_samples=prepared_ego_samples,
                        config=config,
                        ego_rear_to_cg_x_m=ego_rear_to_cg_x_m,
                        ego_maximum_side_gap_s=ego_maximum_side_gap_s,
                        target_maximum_side_gap_s=(
                            target_maximum_side_gap_s
                        ),
                        maximum_capture_span_ns=maximum_capture_span_ns,
                        motion_bucket_width_ns=motion_bucket_width_ns,
                    )
                    longitudinal = visibility.longitudinal_m
                    lateral = visibility.lateral_m
                    observation = replace(
                        observation,
                        input_points=authentic.input_points,
                        stage_a_adapter_accepted_points=(
                            authentic.adapter_accepted_points
                        ),
                        stage_a_range_image_retained_points=(
                            authentic.range_image_retained_points
                        ),
                        stage_a_rejected_non_finite_points=(
                            authentic.rejected_non_finite_points
                        ),
                        stage_a_rejected_zero_or_negative_depth_points=(
                            authentic.rejected_zero_or_negative_depth_points
                        ),
                        stage_a_rejected_existence_probability_points=(
                            authentic.rejected_existence_probability_points
                        ),
                        stage_a_rejected_ring_points=(
                            authentic.rejected_ring_points
                        ),
                        stage_a_rejected_azimuth_points=(
                            authentic.rejected_azimuth_points
                        ),
                        stage_a_range_image_collision_points=(
                            authentic.range_image_collision_points
                        ),
                        visibility_roi_points=(
                            int(len(longitudinal)) if visibility.valid else None
                        ),
                        visibility_longitudinal_sum_m=(
                            float(np.sum(longitudinal))
                            if visibility.valid
                            else None
                        ),
                        visibility_lateral_sum_m=(
                            float(np.sum(lateral))
                            if visibility.valid
                            else None
                        ),
                        visibility_longitudinal_squared_sum_m2=(
                            float(np.dot(longitudinal, longitudinal))
                            if visibility.valid
                            else None
                        ),
                        visibility_lateral_squared_sum_m2=(
                            float(np.dot(lateral, lateral))
                            if visibility.valid
                            else None
                        ),
                        visibility_cross_sum_m2=(
                            float(np.dot(longitudinal, lateral))
                            if visibility.valid
                            else None
                        ),
                        pointwise_ego_deskew_applied=visibility.valid,
                        pointwise_target_roi_applied=visibility.valid,
                        visibility_rejection_reason=(
                            visibility.rejection_reason
                        ),
                    )
                selected[message.sensor_name] = observation
            observations[requested_stamp] = selected
            best_alignment[requested_stamp] = alignment_key
    return observations


def _distribution(values: Sequence[int]) -> dict[str, float | int | None]:
    """Small JSON-safe point-count distribution."""

    if not values:
        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }
    numbers = [int(value) for value in values]
    return {
        "count": len(numbers),
        "minimum": min(numbers),
        "median": percentile(numbers, 0.5),
        "p95": percentile(numbers, 0.95),
        "maximum": max(numbers),
        "mean": sum(numbers) / len(numbers),
    }


def _float_distribution(
    values: Sequence[float],
) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }
    numbers = [float(value) for value in values]
    return {
        "count": len(numbers),
        "minimum": min(numbers),
        "median": percentile(numbers, 0.5),
        "p95": percentile(numbers, 0.95),
        "maximum": max(numbers),
        "mean": sum(numbers) / len(numbers),
    }


def _summarize_frames(
    frames: Sequence[FrameAudit],
    config: RoiConfig,
    *,
    include_visibility: bool = False,
) -> dict[str, Any]:
    """Summarize one bin or the full requested scan sequence."""

    reference = [frame for frame in frames if frame.reference_resolved]
    geometric = [frame for frame in reference if frame.geometric_fov]
    complete = [frame for frame in reference if frame.decoded_complete]
    raw = [
        frame
        for frame in complete
        if (
            frame.raw_roi_points is not None
            and frame.raw_roi_points >= config.minimum_raw_return_points
        )
    ]
    total_points = [
        int(frame.raw_roi_points)
        for frame in complete
        if frame.raw_roi_points is not None
    ]
    scan_reference_deltas = []
    front_header_offsets = []
    capture_spans = []
    alignment_modes: Counter[str] = Counter()
    for frame in complete:
        front = frame.sensors.get("front")
        if front is None:
            continue
        if front.timestamp_alignment_mode is not None:
            alignment_modes[front.timestamp_alignment_mode] += 1
        if front.scan_reference_delta_ns is not None:
            scan_reference_deltas.append(front.scan_reference_delta_ns)
        if front.scan_reference_stamp_ns is not None:
            front_header_offsets.append(
                front.scan_reference_stamp_ns - front.message_stamp_ns
            )
        capture_bounds = [
            (
                observation.minimum_capture_stamp_ns,
                observation.maximum_capture_stamp_ns,
            )
            for observation in frame.sensors.values()
            if (
                observation.minimum_capture_stamp_ns is not None
                and observation.maximum_capture_stamp_ns is not None
            )
        ]
        if capture_bounds:
            capture_spans.append(
                max(bound[1] for bound in capture_bounds)
                - min(bound[0] for bound in capture_bounds)
            )
    sensor_reports: dict[str, Any] = {}
    all_sensor_points = 0
    per_sensor_totals: dict[str, int] = {}
    for name in ("front", "left", "right"):
        observations = [
            frame.sensors[name] for frame in reference if name in frame.sensors
        ]
        counts = [observation.roi_points for observation in observations]
        total = sum(counts)
        all_sensor_points += total
        per_sensor_totals[name] = total
        sensor_reports[name] = {
            "aligned_clouds": len(observations),
            "aligned_cloud_rate_per_S_ref": (
                len(observations) / len(reference) if reference else None
            ),
            "frames_with_any_roi_return": sum(value > 0 for value in counts),
            "roi_points": total,
            "roi_points_per_aligned_cloud": _distribution(counts),
        }
    for name, report in sensor_reports.items():
        report["roi_point_contribution_fraction"] = (
            per_sensor_totals[name] / all_sensor_points
            if all_sensor_points
            else None
        )

    report = {
        "S_all": len(frames),
        "S_ref": len(reference),
        "S_geom": len(geometric),
        "S_decoded_complete": len(complete),
        "S_raw": len(raw),
        "geometric_rate_per_S_ref": (
            len(geometric) / len(reference) if reference else None
        ),
        "decoded_complete_rate_per_S_ref": (
            len(complete) / len(reference) if reference else None
        ),
        "raw_return_rate_per_S_ref": (
            len(raw) / len(reference) if reference else None
        ),
        "raw_return_rate_per_S_geom": (
            sum(frame in raw for frame in geometric) / len(geometric)
            if geometric
            else None
        ),
        "raw_roi_points_per_decoded_complete_scan": _distribution(
            total_points
        ),
        "timestamp_alignment": {
            "modes": dict(sorted(alignment_modes.items())),
            "scan_reference_delta_ns": _distribution(
                scan_reference_deltas
            ),
            "front_header_to_scan_reference_ns": _distribution(
                front_header_offsets
            ),
            "three_sensor_capture_span_ns": _distribution(capture_spans),
        },
        "sensor_contributions": sensor_reports,
    }
    if include_visibility:
        authentic_complete = [
            frame
            for frame in complete
            if frame.visibility_roi_points is not None
        ]
        visible = [
            frame
            for frame in authentic_complete
            if (
                int(frame.visibility_roi_points or 0)
                >= config.minimum_visibility_points
                and frame.visibility_transverse_rms_m is not None
                and frame.visibility_transverse_rms_m
                >= config.minimum_noncollinear_transverse_rms_m
            )
        ]
        point_counts = [
            int(frame.visibility_roi_points or 0)
            for frame in authentic_complete
        ]
        visible_stamps = {frame.stamp_ns for frame in visible}
        authentic_threshold_stamps = {
            frame.stamp_ns
            for frame in authentic_complete
            if int(frame.visibility_roi_points or 0)
            >= config.minimum_visibility_points
        }
        legacy_raw_stamps = {
            frame.stamp_ns
            for frame in authentic_complete
            if (
                frame.raw_roi_points is not None
                and frame.raw_roi_points >= config.minimum_raw_return_points
            )
        }
        authentic_stamps = {frame.stamp_ns for frame in authentic_complete}
        report["stage_a_authentic_visibility"] = {
            "S_authentic_complete": len(authentic_complete),
            "S_visible": len(visible),
            "visible_rate_per_S_ref": (
                len(visible) / len(reference) if reference else None
            ),
            "accepted_roi_points_per_authentic_scan": _distribution(
                point_counts
            ),
            "point_count_sensitivity": {
                str(minimum_points): sum(
                    count >= minimum_points for count in point_counts
                )
                for minimum_points in (1, 3, 5)
            },
            "legacy_raw_to_authentic_transition": {
                "denominator": "S_authentic_complete",
                "legacy_raw_threshold_points": (
                    config.minimum_raw_return_points
                ),
                "legacy_raw_true_authentic_true": len(
                    legacy_raw_stamps & authentic_threshold_stamps
                ),
                "legacy_raw_true_authentic_false": len(
                    legacy_raw_stamps - authentic_threshold_stamps
                ),
                "legacy_raw_false_authentic_true": len(
                    authentic_threshold_stamps - legacy_raw_stamps
                ),
                "legacy_raw_false_authentic_false": len(
                    authentic_stamps
                    - legacy_raw_stamps
                    - authentic_threshold_stamps
                ),
                "authentic_true_noncollinear_false": len(
                    authentic_threshold_stamps - visible_stamps
                ),
            },
            "minimum_visibility_points": config.minimum_visibility_points,
            "minimum_noncollinear_transverse_rms_m": (
                config.minimum_noncollinear_transverse_rms_m
            ),
            "transverse_rms_m": _float_distribution(
                [
                    float(frame.visibility_transverse_rms_m)
                    for frame in authentic_complete
                    if frame.visibility_transverse_rms_m is not None
                ]
            ),
        }
    return report


def build_report(
    references: Sequence[ReferenceFrame],
    observations: Mapping[int, Mapping[str, SensorRoiObservation]],
    config: RoiConfig,
    *,
    decoded_bag: str = "decoded",
    raw_bag: str = "raw",
    stamp_source: str = "explicit",
    sync_tolerance_ns: int = 2_000_000,
    window_gap_ns: int = 500_000_000,
    stage_a_header_sync_tolerance_ns: int = 1_000_000,
    stage_a_sync_queue_size: int = 64,
    minimum_existence_probability_uint8: int = 128,
    maximum_relative_time_ns: int = 125_000_000,
    maximum_capture_span_ns: int = 120_000_000,
    stage_a_stamp_mode: str = "scan_end",
    target_id: int = 10,
    target_max_side_gap_s: float = 0.25,
    ego_max_side_gap_s: float = 0.020,
    ego_rear_to_cg_x_m: float = 1.248,
    maximum_reference_range_m: float = 100.0,
    visibility_mode: str = LEGACY_RAW_VISIBILITY_MODE,
    motion_bucket_width_ns: int = 5_000_000,
) -> dict[str, Any]:
    """Build the JSON audit while preserving the Figure 11 denominator."""

    config.validate()
    frames = [
        FrameAudit(
            stamp_ns=reference.stamp_ns,
            target=reference.target,
            rejection_reason=reference.rejection_reason,
            geometric_fov=reference.geometric_fov,
            sensors=dict(observations.get(reference.stamp_ns, {})),
        )
        for reference in sorted(references, key=lambda item: item.stamp_ns)
    ]
    if visibility_mode not in VISIBILITY_MODES:
        raise ValueError(f"visibility_mode must be one of {VISIBILITY_MODES}")
    include_visibility = visibility_mode == STAGE_A_AUTHENTIC_VISIBILITY_MODE
    if include_visibility and stage_a_stamp_mode not in {"auto", "scan_end"}:
        raise ValueError(
            "stage-a-authentic visibility only supports scan_end/auto"
        )
    resolved_stage_a_stamp_mode = (
        "scan_end" if stage_a_stamp_mode == "auto" else stage_a_stamp_mode
    )
    roi_configuration = asdict(config)
    if not include_visibility:
        for field_name in (
            "visibility_longitudinal_padding_m",
            "visibility_lateral_padding_m",
            "minimum_visibility_points",
            "minimum_noncollinear_transverse_rms_m",
        ):
            roi_configuration.pop(field_name)
    aggregate = _summarize_frames(
        frames, config, include_visibility=include_visibility
    )
    rejection_counts = Counter(
        frame.rejection_reason
        for frame in frames
        if frame.rejection_reason is not None
    )
    bins: dict[str, Any] = {}
    for lower in range(-100, 100, 10):
        label = f"[{lower},{lower + 10})"
        entries = [
            frame
            for frame in frames
            if (
                frame.target is not None
                and lower <= frame.target.x < lower + 10
            )
        ]
        summary = _summarize_frames(
            entries, config, include_visibility=include_visibility
        )
        summary["figure_11_primary_denominator"] = "S_ref"
        summary["section_v_comparable_denominator"] = (
            summary["S_ref"] >= 100
        )
        bins[label] = summary

    frame_reports = []
    for frame in frames:
        target = (
            None
            if frame.target is None
            else {
                "x_m": frame.target.x,
                "y_m": frame.target.y,
                "yaw_rad": frame.target.yaw,
                "range_m": math.hypot(frame.target.x, frame.target.y),
                "signed_x_bin_m": signed_x_bin(frame.target.x),
            }
        )
        raw_points = frame.raw_roi_points
        raw_return = (
            frame.decoded_complete
            and raw_points is not None
            and raw_points >= config.minimum_raw_return_points
        )
        frame_report = {
                "stamp_ns": frame.stamp_ns,
                "S_all": True,
                "S_ref": frame.reference_resolved,
                "S_geom": bool(frame.geometric_fov)
                if frame.reference_resolved
                else False,
                "S_decoded_complete": frame.decoded_complete,
                "S_raw": bool(raw_return),
                "rejection_reason": frame.rejection_reason,
                "target": target,
                "raw_roi_points": raw_points,
                "missing_sensors": [
                    name
                    for name in frame.required_sensor_names
                    if name not in frame.sensors
                ],
                "sensors": {
                    name: {
                        key: value
                        for key, value in asdict(observation).items()
                        if (
                            include_visibility
                            or key
                            not in {
                                "input_points",
                                "stage_a_adapter_accepted_points",
                                "stage_a_range_image_retained_points",
                                "stage_a_rejected_non_finite_points",
                                "stage_a_rejected_zero_or_negative_depth_points",
                                "stage_a_rejected_existence_probability_points",
                                "stage_a_rejected_ring_points",
                                "stage_a_rejected_azimuth_points",
                                "stage_a_range_image_collision_points",
                                "visibility_roi_points",
                                *VISIBILITY_MOMENT_FIELDS,
                                "pointwise_ego_deskew_applied",
                                "pointwise_target_roi_applied",
                                "visibility_rejection_reason",
                            }
                        )
                    }
                    for name, observation in sorted(frame.sensors.items())
                },
            }
        if include_visibility:
            transverse_rms = frame.visibility_transverse_rms_m
            visibility_points = frame.visibility_roi_points
            frame_report.update(
                {
                    "S_authentic_complete": visibility_points is not None,
                    "S_visible": (
                        visibility_points is not None
                        and visibility_points >= config.minimum_visibility_points
                        and transverse_rms is not None
                        and transverse_rms
                        >= config.minimum_noncollinear_transverse_rms_m
                    ),
                    "stage_a_authentic_roi_points": visibility_points,
                    "noncollinear_transverse_rms_m": transverse_rms,
                }
            )
        frame_reports.append(frame_report)

    report = {
        "schema_version": 3 if include_visibility else 2,
        "audit": "Stage B raw three-LiDAR target observability",
        "accepted": None,
        "acceptance_gated": False,
        "methodology_alignment": {
            "input_dimensionality": (
                "3D decoded XYZ; target ROI is a 3D oriented prism"
            ),
            "stage_b_state": (
                "planar target {x,y,yaw}; signed-x/FOV analysis is 2D"
            ),
            "figure_11_primary_denominator": "S_ref",
            "sets": {
                "S_all": "all requested semantic cloud header stamps",
                "S_ref": (
                    "S_all with valid id=10 target and ego header-time "
                    "interpolation; no geometric-FOV or raw-return prefilter"
                ),
                "S_geom": (
                    "S_ref whose fixed vehicle rectangle intersects the "
                    "independent planar three-LiDAR union-FOV proxy"
                ),
                "S_decoded_complete": (
                    "S_ref with a front/left/right decoded triplet whose "
                    "selected source-defined Stage A publication reference "
                    "aligns to the requested semantic output stamp"
                ),
                "S_raw": (
                    "S_decoded_complete with at least the configured number "
                    "of raw XYZ returns in the target-oriented 3D ROI"
                ),
            },
        },
        "inputs": {
            "decoded_perception_ws_bag": decoded_bag,
            "raw_reference_bag": raw_bag,
            "stamp_source": stamp_source,
            "decoded_topics": list(SENSORS),
            "target_topic": "/perception/tracked_objects",
            "ego_topic": "/localization/global/odom",
            "target_id": target_id,
        },
        "configuration": {
            "roi": roi_configuration,
            # Backward-compatible name; this gates reconstructed semantic
            # references, not decoded cloud headers.
            "sync_tolerance_ns": sync_tolerance_ns,
            "semantic_reference_sync_tolerance_ns": sync_tolerance_ns,
            "window_gap_ns": window_gap_ns,
            "timestamp_alignment": {
                "contract": (
                    "Stage A first synchronizes decoded headers, derives the "
                    "physical capture interval from all finite adapter-emitted "
                    "ray timestamps before scene-dependent point filtering, "
                    "and publishes the global maximum capture instant under "
                    "Laguna's current scan_end configuration"
                ),
                "causal_input_contract": (
                    "finite emitted-ray timestamps define the capture interval "
                    "and the global three-LiDAR span is bounded; no fitted lag "
                    "or target truth participates in cloud association"
                ),
                "stage_a_header_sync_tolerance_ns": (
                    stage_a_header_sync_tolerance_ns
                ),
                "stage_a_sync_queue_size": stage_a_sync_queue_size,
                "minimum_existence_probability_uint8": (
                    minimum_existence_probability_uint8
                ),
                "audit_only_dataset_seek_relative_time_margin_ns": (
                    maximum_relative_time_ns
                ),
                "reference_interval_source": (
                    "ALL_FINITE_EMITTED_RAY_TIMESTAMPS_BEFORE_RETURN_FILTERING"
                ),
                "maximum_capture_span_ns": maximum_capture_span_ns,
                "stage_a_stamp_mode": stage_a_stamp_mode,
                "resolved_stage_a_stamp_mode": resolved_stage_a_stamp_mode,
                "supported_publication_contracts": {
                    "scan_end": (
                        "current Laguna deskewed output uses the global "
                        "finite emitted-ray maximum capture instant"
                    ),
                    "deskew_midpoint": (
                        "explicit legacy comparison using the global finite "
                        "emitted-ray capture midpoint"
                    ),
                    "front_header": (
                        "legacy no-deskew output preserves synchronized front "
                        "decoded header"
                    ),
                },
            },
            "target_max_side_gap_s": target_max_side_gap_s,
            "ego_max_side_gap_s": ego_max_side_gap_s,
            "ego_rear_to_cg_x_m": ego_rear_to_cg_x_m,
            "maximum_reference_range_m": maximum_reference_range_m,
            **(
                {
                    "stage_a_authentic_visibility": {
                        "mode": visibility_mode,
                        "motion_bucket_width_ns": motion_bucket_width_ns,
                        "deskew_reference": resolved_stage_a_stamp_mode,
                        "deskew_dimension": "planar_SE2",
                        "target_roi_time": "per_point_capture_time",
                        "range_image_rows": 64,
                        "range_image_columns": 1100,
                        "range_image_minimum_azimuth_rad": -1.11,
                        "range_image_maximum_azimuth_rad": 1.11,
                    }
                }
                if include_visibility
                else {}
            ),
            "race_common_extrinsics": {
                topic: asdict(extrinsic)
                for topic, extrinsic in SENSORS.items()
            },
        },
        "aggregate": aggregate,
        "reference_rejections": dict(sorted(rejection_counts.items())),
        "signed_x_bins_m": bins,
        "limitations": [
            (
                "The raw Laguna topics have no point-level vehicle semantics; "
                "an ROI return is an observability proxy, not proof that the "
                "return belongs to id=10."
            ),
            (
                "Target vertical pose is unavailable.  The configured "
                "base-frame Z interval suppresses most road returns but is "
                "still a fixed proxy."
            ),
            (
                "The fixed L/W prior comes from raw visual-mesh axis spans; "
                "it is not runtime collision geometry or surveyed body "
                "dimensions."
            ),
            (
                "Occlusion is measured only through observed ROI returns; "
                "S_geom is an independent idealized FOV proxy."
            ),
            (
                "The decoded topics are consumed as produced by "
                "perception-ws; this audit does not decode PCAP data."
            ),
        ],
        "frames": frame_reports,
    }
    if include_visibility:
        report["methodology_alignment"]["sets"].update(
            {
                "S_authentic_complete": (
                    "S_decoded_complete with exact Stage-A adapter/range-"
                    "pixel returns and complete pointwise ego/target pose "
                    "interpolation"
                ),
                "S_visible": (
                    "S_authentic_complete with at least three configured "
                    "Stage-A-authentic target-rectangle returns and "
                    "non-collinear target-local XY support"
                ),
            }
        )
        report["visibility_qualification"] = {
            "mode": STAGE_A_AUTHENTIC_VISIBILITY_MODE,
            "offline_evaluation_only": True,
            "online_detector_uses_ground_truth": False,
            "input_boundary": (
                "perception-ws decoded PointCloud2; Stage-A finite/depth/"
                "nonzero/existence>=threshold filter, Laguna ring/azimuth "
                "range-image pixel, largest-reflectance collision winner"
            ),
            "geometry": (
                "per-point planar ego deskew to scan_end and target-local "
                "oriented rectangle at each point capture time"
            ),
            "noncollinearity": (
                "minimum principal-axis RMS of combined target-local XY"
            ),
            "figure_11_denominator_unchanged": "S_ref",
            "conditional_denominator": "S_visible",
            "point_count_sensitivity": [1, 3, 5],
            "limitation": (
                "visibility deskew mirrors the planar component of Stage A; "
                "the runtime deskewer uses full SE3 odometry"
            ),
        }
    return report


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded_bag", type=Path)
    parser.add_argument("raw_bag", type=Path)
    parser.add_argument(
        "--result-manifest",
        type=Path,
        help=(
            "accepted canonical manifest for a Stage-B bag/explicit source; "
            "not used with --full-monitor-json"
        ),
    )
    parser.add_argument(
        "--capture-report",
        type=Path,
        help=(
            "accepted schema-1 stage_b_window_replay_capture_report; "
            "required with stage-a-authentic visibility and --stage-b-bag"
        ),
    )
    stamp_source = parser.add_mutually_exclusive_group(required=True)
    stamp_source.add_argument(
        "--stage-b-bag",
        type=Path,
        help=(
            "stream semantic header stamps from "
            f"{DETECTION_TOPIC} in this output bag"
        ),
    )
    stamp_source.add_argument(
        "--stamp-ns",
        type=int,
        action="append",
        help="audit this semantic cloud header stamp; may be repeated",
    )
    stamp_source.add_argument(
        "--full-monitor-json",
        type=Path,
        help=(
            "use every compact Stage-B stamp from accepted schema-3 "
            "bagless online monitor evidence"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-stamp-ns", type=int)
    parser.add_argument("--end-stamp-ns", type=int)
    parser.add_argument("--target-id", type=int, default=10)
    parser.add_argument(
        "--sync-tolerance-ms",
        type=float,
        default=2.0,
        help=(
            "maximum Stage A reconstructed scan-reference delta from the "
            "requested Stage B semantic stamp"
        ),
    )
    parser.add_argument(
        "--stage-a-header-sync-tolerance-ms",
        type=float,
        default=1.0,
        help="Stage A decoded-header synchronization tolerance",
    )
    parser.add_argument(
        "--stage-a-sync-queue-size",
        type=int,
        default=64,
        help="Stage A per-sensor decoded-header synchronization queue size",
    )
    parser.add_argument(
        "--minimum-existence-probability-uint8",
        type=int,
        default=128,
        help=(
            "Stage A perception-ws adapter point gate; finite emitted-ray "
            "capture-time extrema are independent of this threshold"
        ),
    )
    parser.add_argument(
        "--maximum-relative-time-ms",
        type=float,
        default=125.0,
        help=(
            "audit-only Laguna decoded-time seek margin; this is not a "
            "Stage A runtime point gate"
        ),
    )
    parser.add_argument(
        "--stage-a-maximum-capture-span-ms",
        type=float,
        default=120.0,
        help=(
            "Stage A runtime bound on the global finite emitted-ray capture "
            "span across the synchronized three-LiDAR set"
        ),
    )
    parser.add_argument(
        "--stage-a-stamp-mode",
        choices=("auto", "scan_end", "deskew_midpoint", "front_header"),
        default="scan_end",
        help=(
            "Stage A output-header contract; scan_end is current, auto "
            "deterministically resolves to scan_end, and deskew_midpoint/"
            "front_header are explicit legacy comparisons"
        ),
    )
    parser.add_argument(
        "--window-gap-s",
        type=float,
        default=0.5,
        help="seek a new decoded/raw window after a larger stamp gap",
    )
    parser.add_argument(
        "--target-max-side-gap-s", type=float, default=0.25
    )
    parser.add_argument("--ego-max-side-gap-s", type=float, default=0.020)
    parser.add_argument("--ego-rear-to-cg-x-m", type=float, default=1.248)
    parser.add_argument("--maximum-reference-range-m", type=float, default=100.0)
    parser.add_argument("--vehicle-length-m", type=float, default=4.8666334)
    parser.add_argument("--vehicle-width-m", type=float, default=2.0241857)
    parser.add_argument(
        "--roi-longitudinal-padding-m", type=float, default=0.5
    )
    parser.add_argument("--roi-lateral-padding-m", type=float, default=0.5)
    parser.add_argument("--roi-minimum-z-m", type=float, default=0.15)
    parser.add_argument("--roi-maximum-z-m", type=float, default=2.5)
    parser.add_argument(
        "--minimum-raw-return-points", type=int, default=1
    )
    parser.add_argument(
        "--visibility-mode",
        choices=VISIBILITY_MODES,
        default=LEGACY_RAW_VISIBILITY_MODE,
        help=(
            "legacy raw finite-XYZ ROI, or an explicit offline Stage-A "
            "authentic/point-time visibility qualification"
        ),
    )
    parser.add_argument(
        "--visibility-longitudinal-padding-m", type=float, default=0.0
    )
    parser.add_argument(
        "--visibility-lateral-padding-m", type=float, default=0.0
    )
    parser.add_argument(
        "--minimum-visibility-points", type=int, default=3
    )
    parser.add_argument(
        "--minimum-noncollinear-transverse-rms-m",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--motion-bucket-width-ms",
        type=float,
        default=5.0,
        help="Stage A nearest ego-motion transform bucket width",
    )
    return parser.parse_args()


def _validate_runtime_arguments(arguments: argparse.Namespace) -> None:
    if arguments.target_id < 0:
        raise ValueError("target_id must be non-negative")
    finite_positive = {
        "sync_tolerance_ms": arguments.sync_tolerance_ms,
        "stage_a_header_sync_tolerance_ms": (
            arguments.stage_a_header_sync_tolerance_ms
        ),
        "maximum_relative_time_ms": arguments.maximum_relative_time_ms,
        "stage_a_maximum_capture_span_ms": (
            arguments.stage_a_maximum_capture_span_ms
        ),
        "window_gap_s": arguments.window_gap_s,
        "target_max_side_gap_s": arguments.target_max_side_gap_s,
        "ego_max_side_gap_s": arguments.ego_max_side_gap_s,
        "maximum_reference_range_m": arguments.maximum_reference_range_m,
        "motion_bucket_width_ms": arguments.motion_bucket_width_ms,
    }
    for name, value in finite_positive.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if arguments.stage_a_sync_queue_size < 1:
        raise ValueError("stage_a_sync_queue_size must be positive")
    if (
        arguments.visibility_mode == STAGE_A_AUTHENTIC_VISIBILITY_MODE
        and arguments.stage_a_stamp_mode not in {"auto", "scan_end"}
    ):
        raise ValueError(
            "stage-a-authentic visibility only supports scan_end/auto"
        )
    if not 0 <= arguments.minimum_existence_probability_uint8 <= 255:
        raise ValueError(
            "minimum_existence_probability_uint8 must be in [0, 255]"
        )
    if (
        arguments.start_stamp_ns is not None
        and arguments.end_stamp_ns is not None
        and arguments.start_stamp_ns > arguments.end_stamp_ns
    ):
        raise ValueError("start_stamp_ns must not exceed end_stamp_ns")
    if arguments.full_monitor_json is not None:
        if arguments.result_manifest is not None:
            raise ValueError(
                "--full-monitor-json and --result-manifest are mutually "
                "exclusive"
            )
    elif arguments.result_manifest is None:
        raise ValueError(
            "--result-manifest is required unless --full-monitor-json is used"
        )
    if (
        arguments.visibility_mode == STAGE_A_AUTHENTIC_VISIBILITY_MODE
        and arguments.stage_b_bag is not None
        and arguments.capture_report is None
    ):
        raise ValueError(
            "--capture-report is required for stage-a-authentic visibility "
            "with --stage-b-bag"
        )
    if arguments.capture_report is not None and arguments.stage_b_bag is None:
        raise ValueError("--capture-report requires --stage-b-bag")


def _stage_a_reconstruction_from_arguments(
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    """Canonical CLI reconstruction contract for monitor/capture authority."""

    return {
        "stage_a_header_sync_tolerance_ns": int(
            round(arguments.stage_a_header_sync_tolerance_ms * 1.0e6)
        ),
        "stage_a_sync_queue_size": arguments.stage_a_sync_queue_size,
        "minimum_existence_probability_uint8": (
            arguments.minimum_existence_probability_uint8
        ),
        "maximum_capture_span_ns": int(
            round(arguments.stage_a_maximum_capture_span_ms * 1.0e6)
        ),
        "stage_a_stamp_mode": arguments.stage_a_stamp_mode,
        "motion_bucket_width_ns": int(
            round(arguments.motion_bucket_width_ms * 1.0e6)
        ),
        "ego_maximum_side_gap_ns": int(
            round(arguments.ego_max_side_gap_s * NS_PER_SECOND)
        ),
        "ego_rear_to_cg_x_m": arguments.ego_rear_to_cg_x_m,
    }


def _filter_explicit_stamps(
    stamps: Iterable[int],
    start_stamp_ns: int | None,
    end_stamp_ns: int | None,
) -> list[int]:
    selected = {
        int(stamp)
        for stamp in stamps
        if (
            (start_stamp_ns is None or stamp >= start_stamp_ns)
            and (end_stamp_ns is None or stamp <= end_stamp_ns)
        )
    }
    if not selected:
        raise ValueError("no explicit stamps remain after interval filtering")
    return sorted(selected)


def main() -> int:
    arguments = parse_arguments()
    try:
        _validate_runtime_arguments(arguments)
        roi_config = RoiConfig(
            vehicle_length_m=arguments.vehicle_length_m,
            vehicle_width_m=arguments.vehicle_width_m,
            longitudinal_padding_m=arguments.roi_longitudinal_padding_m,
            lateral_padding_m=arguments.roi_lateral_padding_m,
            minimum_z_m=arguments.roi_minimum_z_m,
            maximum_z_m=arguments.roi_maximum_z_m,
            minimum_raw_return_points=arguments.minimum_raw_return_points,
            visibility_longitudinal_padding_m=(
                arguments.visibility_longitudinal_padding_m
            ),
            visibility_lateral_padding_m=(
                arguments.visibility_lateral_padding_m
            ),
            minimum_visibility_points=arguments.minimum_visibility_points,
            minimum_noncollinear_transverse_rms_m=(
                arguments.minimum_noncollinear_transverse_rms_m
            ),
        )
        roi_config.validate()
        monitor_binding: dict[str, Any] | None = None
        capture_authority: dict[str, Any] | None = None
        if arguments.stage_b_bag is not None:
            if arguments.visibility_mode == STAGE_A_AUTHENTIC_VISIBILITY_MODE:
                assert arguments.capture_report is not None
                capture_authority = read_stage_b_capture_authority(
                    arguments.capture_report,
                    stage_b_bag=arguments.stage_b_bag,
                    decoded_bag=arguments.decoded_bag,
                    raw_bag=arguments.raw_bag,
                    stage_a_reconstruction=(
                        _stage_a_reconstruction_from_arguments(arguments)
                    ),
                )
            stamps = read_stage_b_stamps(
                arguments.stage_b_bag.resolve(),
                start_stamp_ns=arguments.start_stamp_ns,
                end_stamp_ns=arguments.end_stamp_ns,
            )
            stamp_source = str(arguments.stage_b_bag.resolve())
        elif arguments.full_monitor_json is not None:
            monitor_stamps, monitor_binding = read_full_monitor_stamps(
                arguments.full_monitor_json,
                decoded_bag=arguments.decoded_bag,
                raw_bag=arguments.raw_bag,
                require_authoritative_stage_a=(
                    arguments.visibility_mode
                    == STAGE_A_AUTHENTIC_VISIBILITY_MODE
                ),
                stage_a_reconstruction=(
                    _stage_a_reconstruction_from_arguments(arguments)
                ),
            )
            stamps = _filter_explicit_stamps(
                monitor_stamps,
                arguments.start_stamp_ns,
                arguments.end_stamp_ns,
            )
            if stamps != monitor_stamps:
                selected_digest = hashlib.sha256(
                    "".join(f"{stamp}\n" for stamp in stamps).encode()
                ).hexdigest()
                monitor_binding = {
                    **monitor_binding,
                    "source_stage_b_frames": len(monitor_stamps),
                    "selected_stage_b_frames": len(stamps),
                    "selected_semantic_stamp_sha256": (
                        selected_digest
                    ),
                    "selection_interval": {
                        "start_stamp_ns": arguments.start_stamp_ns,
                        "end_stamp_ns": arguments.end_stamp_ns,
                    },
                }
            stamp_source = str(arguments.full_monitor_json.resolve())
        else:
            assert arguments.stamp_ns is not None
            stamps = _filter_explicit_stamps(
                arguments.stamp_ns,
                arguments.start_stamp_ns,
                arguments.end_stamp_ns,
            )
            stamp_source = "explicit --stamp-ns"
        sync_tolerance_ns = int(round(arguments.sync_tolerance_ms * 1.0e6))
        stage_a_header_sync_tolerance_ns = int(
            round(arguments.stage_a_header_sync_tolerance_ms * 1.0e6)
        )
        maximum_relative_time_ns = int(
            round(arguments.maximum_relative_time_ms * 1.0e6)
        )
        maximum_capture_span_ns = int(
            round(arguments.stage_a_maximum_capture_span_ms * 1.0e6)
        )
        window_gap_ns = int(round(arguments.window_gap_s * NS_PER_SECOND))
        windows = group_stamp_windows(stamps, window_gap_ns)
        target_samples, ego_samples = read_truth_for_windows(
            arguments.raw_bag.resolve(), windows, arguments.target_id
        )
        references = build_reference_frames(
            stamps,
            target_samples,
            ego_samples,
            target_max_side_gap_s=arguments.target_max_side_gap_s,
            ego_max_side_gap_s=arguments.ego_max_side_gap_s,
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            vehicle_length_m=arguments.vehicle_length_m,
            vehicle_width_m=arguments.vehicle_width_m,
            maximum_reference_range_m=arguments.maximum_reference_range_m,
        )
        observations = read_decoded_observations(
            arguments.decoded_bag.resolve(),
            references,
            roi_config,
            sync_tolerance_ns=sync_tolerance_ns,
            window_gap_ns=window_gap_ns,
            stage_a_header_sync_tolerance_ns=(
                stage_a_header_sync_tolerance_ns
            ),
            stage_a_sync_queue_size=arguments.stage_a_sync_queue_size,
            minimum_existence_probability_uint8=(
                arguments.minimum_existence_probability_uint8
            ),
            maximum_relative_time_ns=maximum_relative_time_ns,
            maximum_capture_span_ns=maximum_capture_span_ns,
            stage_a_stamp_mode=arguments.stage_a_stamp_mode,
            visibility_mode=arguments.visibility_mode,
            target_samples=target_samples,
            ego_samples=ego_samples,
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            ego_maximum_side_gap_s=arguments.ego_max_side_gap_s,
            target_maximum_side_gap_s=arguments.target_max_side_gap_s,
            motion_bucket_width_ns=int(
                round(arguments.motion_bucket_width_ms * 1.0e6)
            ),
        )
        report = build_report(
            references,
            observations,
            roi_config,
            decoded_bag=str(arguments.decoded_bag.resolve()),
            raw_bag=str(arguments.raw_bag.resolve()),
            stamp_source=stamp_source,
            sync_tolerance_ns=sync_tolerance_ns,
            window_gap_ns=window_gap_ns,
            stage_a_header_sync_tolerance_ns=(
                stage_a_header_sync_tolerance_ns
            ),
            stage_a_sync_queue_size=arguments.stage_a_sync_queue_size,
            minimum_existence_probability_uint8=(
                arguments.minimum_existence_probability_uint8
            ),
            maximum_relative_time_ns=maximum_relative_time_ns,
            maximum_capture_span_ns=maximum_capture_span_ns,
            stage_a_stamp_mode=arguments.stage_a_stamp_mode,
            target_id=arguments.target_id,
            target_max_side_gap_s=arguments.target_max_side_gap_s,
            ego_max_side_gap_s=arguments.ego_max_side_gap_s,
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            maximum_reference_range_m=arguments.maximum_reference_range_m,
            visibility_mode=arguments.visibility_mode,
            motion_bucket_width_ns=int(
                round(arguments.motion_bucket_width_ms * 1.0e6)
            ),
        )
        if monitor_binding is not None:
            report["result_binding"] = monitor_binding
            source_deficit = int(
                monitor_binding["source_frames_without_stage_b_stamp"]
            )
            selection_is_full_monitor = len(stamps) == int(
                monitor_binding["stage_b_frames"]
            )
            report["source_availability"] = {
                "stamp_denominator": "stage_b_semantic_output_stamps",
                "selected_stage_b_stamps": len(stamps),
                "selection_is_full_monitor": selection_is_full_monitor,
                "full_monitor_expected_source_frames": int(
                    monitor_binding["expected_source_frames"]
                ),
                "full_monitor_stage_b_frames": int(
                    monitor_binding["stage_b_frames"]
                ),
                "full_monitor_source_frames_without_stage_b_stamp": (
                    source_deficit
                ),
                "strict_section_v_source_denominator_complete": (
                    source_deficit == 0
                ),
                "selected_source_deficit": (
                    source_deficit if selection_is_full_monitor else None
                ),
            }
            if source_deficit:
                report["limitations"].append(
                    "The accepted source-limited full monitor contains "
                    f"{source_deficit} decoded source frames without a "
                    "Stage-B semantic output stamp. S_all/S_ref and signed "
                    "bins enumerate emitted semantic stamps only; strict "
                    "Section-V source-complete acceptance must account for "
                    "those frames separately and must not treat this report "
                    "as a complete all-source denominator."
                )
        else:
            assert arguments.result_manifest is not None
            report["result_binding"] = load_canonical_result_binding(
                arguments.result_manifest,
                result_bag=arguments.stage_b_bag,
                semantic_stamps=[
                    int(frame["stamp_ns"]) for frame in report["frames"]
                ],
            )
            if capture_authority is not None:
                # Keep the canonical result-binding object byte-for-byte in
                # its historical shape so downstream manifest/stamp hashes
                # continue to match; runtime authority is an independent link.
                report["stage_a_capture_authority"] = capture_authority
    except Exception as error:
        print(f"Stage B raw observability audit failed: {error}", file=sys.stderr)
        return 1

    encoded = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
