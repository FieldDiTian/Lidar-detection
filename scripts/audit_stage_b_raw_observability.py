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
implemented here.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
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
) -> dict[int, dict[str, SensorRoiObservation]]:
    """Seek disjoint decoded windows and retain only scalar ROI summaries."""

    if sync_tolerance_ns < 0:
        raise ValueError("sync_tolerance_ns must be non-negative")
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
        reader.seek(max(0, window[0] - sync_tolerance_ns))
        stop_ns = window[-1] + sync_tolerance_ns
        while reader.has_next():
            topic, serialized, record_stamp_ns = reader.read_next()
            if int(record_stamp_ns) > stop_ns:
                break
            if topic not in SENSORS:
                continue
            cloud = deserialize_message(serialized, message_classes[topic])
            message_stamp_ns = ros_stamp_ns(cloud.header.stamp)
            requested_stamp = nearest_requested_stamp(
                window, message_stamp_ns, sync_tolerance_ns
            )
            if requested_stamp is None:
                continue
            target = resolved[requested_stamp]
            assert target is not None
            extrinsic = SENSORS[topic]
            xyz = _pointcloud_xyz(cloud, extrinsic.frame_id)
            candidate = observe_sensor_points(
                xyz,
                extrinsic,
                target,
                config,
                message_stamp_ns=message_stamp_ns,
                requested_stamp_ns=requested_stamp,
            )
            previous = observations[requested_stamp].get(extrinsic.name)
            if previous is None or (
                abs(candidate.stamp_delta_ns),
                candidate.message_stamp_ns,
            ) < (
                abs(previous.stamp_delta_ns),
                previous.message_stamp_ns,
            ):
                observations[requested_stamp][extrinsic.name] = candidate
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
        "schema_version": 1,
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
                    "S_ref with aligned front, left, and right decoded clouds"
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
            "sync_tolerance_ns": sync_tolerance_ns,
            "window_gap_ns": window_gap_ns,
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
        "--sync-tolerance-ms", type=float, default=2.0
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
        "window_gap_s": arguments.window_gap_s,
        "target_max_side_gap_s": arguments.target_max_side_gap_s,
        "ego_max_side_gap_s": arguments.ego_max_side_gap_s,
        "maximum_reference_range_m": arguments.maximum_reference_range_m,
    }
    for name, value in finite_positive.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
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
