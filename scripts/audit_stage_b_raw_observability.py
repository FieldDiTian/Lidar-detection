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
import itertools
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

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
    stage_a_sync_queue_size: int = 8,
    minimum_existence_probability_uint8: int = 128,
    maximum_relative_time_ns: int = 125_000_000,
    maximum_capture_span_ns: int = 120_000_000,
    stage_a_stamp_mode: str = "scan_end",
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
                selected[message.sensor_name] = observe_sensor_points(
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


def _summarize_frames(
    frames: Sequence[FrameAudit], config: RoiConfig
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

    return {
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
    stage_a_sync_queue_size: int = 8,
    minimum_existence_probability_uint8: int = 128,
    maximum_relative_time_ns: int = 125_000_000,
    maximum_capture_span_ns: int = 120_000_000,
    stage_a_stamp_mode: str = "scan_end",
    target_id: int = 10,
    target_max_side_gap_s: float = 0.25,
    ego_max_side_gap_s: float = 0.020,
    ego_rear_to_cg_x_m: float = 1.248,
    maximum_reference_range_m: float = 100.0,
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
    aggregate = _summarize_frames(frames, config)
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
        summary = _summarize_frames(entries, config)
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
        frame_reports.append(
            {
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
                    name: asdict(observation)
                    for name, observation in sorted(frame.sensors.items())
                },
            }
        )

    return {
        "schema_version": 2,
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
            "roi": asdict(config),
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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded_bag", type=Path)
    parser.add_argument("raw_bag", type=Path)
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="accepted canonical manifest for the Stage-B stamp source",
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
        default=8,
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
    }
    for name, value in finite_positive.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if arguments.stage_a_sync_queue_size < 1:
        raise ValueError("stage_a_sync_queue_size must be positive")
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
        )
        roi_config.validate()
        if arguments.stage_b_bag is not None:
            stamps = read_stage_b_stamps(
                arguments.stage_b_bag.resolve(),
                start_stamp_ns=arguments.start_stamp_ns,
                end_stamp_ns=arguments.end_stamp_ns,
            )
            stamp_source = str(arguments.stage_b_bag.resolve())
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
        )
        report["result_binding"] = load_canonical_result_binding(
            arguments.result_manifest,
            result_bag=arguments.stage_b_bag,
            semantic_stamps=[
                int(frame["stamp_ns"]) for frame in report["frames"]
            ],
        )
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
