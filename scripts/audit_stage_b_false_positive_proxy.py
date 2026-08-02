#!/usr/bin/env python3
"""Audit Stage-B target association without inventing semantic ground truth.

The paper's Section V uses synchronized EGO/opponent GNSS and assumes one
opponent on track with no other obstacles.  Laguna does not satisfy that
closed-world premise: ``/transponder/in`` can contain multiple racers and a
Tesla Cybertruck observation vehicle can be visible without an independent
pose topic.  The formal default is therefore open-world:

* every Stage-B detection is joined to its exact Stage-A ``cluster_label``;
* every ``/transponder/in`` message is checked one-to-one against its
  ``/perception/tracked_objects`` conversion, while id=10 alone defines the
  target footprint;
* clusters fully inside are target fragments, intersecting clusters are
  ambiguous, and clusters outside id=10 are unresolved unless the caller
  explicitly adopts the paper's closed-world premise;
* each scan contributes at most one target-detection event, while additional
  inside fragments are reported as over-segmentation; and
* a known untracked observation vehicle can be declared explicitly, ensuring
  outside candidates remain unresolved rather than semantic false positives.

An accepted report means only that the target-association audit was computed
from a complete, source-bound evidence chain.  It never means semantic ground
truth, Section V reproduction, or permission to commit Stage B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from build_stage_b_result_manifest import load_canonical_result_binding
from evaluate_stage_a_opponent_proxy import (
    Pose2,
    PoseSample,
    _cloud_points_from_message,
    _open_reader,
    _ros_imports,
    quaternion_yaw,
    ros_stamp_ns,
)
from evaluate_stage_b_pose import (
    Detection,
    DetectionFrame,
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
    TEMPORAL_CONTRACTS,
    _validated_scan_end_offset_s,
    detections_from_cloud,
    interpolate_with_side_gate,
    target_cg_in_base,
)


SCHEMA_VERSION = 2
ARTIFACT_KIND = "stage_b_false_positive_proxy_audit"

DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
CLUSTER_TOPIC = "/lidar_detection/clustered_non_ground_points"
TRANSPONDER_TOPIC = "/transponder/in"
TRACKED_OBJECTS_TOPIC = "/perception/tracked_objects"
EGO_ODOM_TOPIC = "/localization/global/odom"

TEAM_ODOMETRY_TOPICS = {
    8: "/transponder/odometry/caltech",
    2: "/transponder/odometry/purdue",
    10: "/transponder/odometry/iu",
    9: "/transponder/odometry/uv",
}
SOURCE_TRANSPONDER = 1

# A converter may have a small already-buffered tail when rosbag recording
# starts or stops.  The observed Jul-26 run2 boundary is seven arrays spanning
# 0.7 s before the first captured upstream sample.  Keep a little explicit
# margin without turning every array outside the upstream min/max stamps into
# an unbounded "recording boundary" exemption.  This is an evidence-integrity
# contract only; it is unrelated to the number of vehicles or detections.
MAXIMUM_RECORDING_BOUNDARY_ARRAYS = 10
MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S = 1.0

RESULT_TOPIC_TYPES = {
    DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
    CLUSTER_TOPIC: "sensor_msgs/msg/PointCloud2",
}
REFERENCE_TOPIC_TYPES = {
    TRANSPONDER_TOPIC: "transponder_msgs/msg/Transponder",
    TRACKED_OBJECTS_TOPIC: "race_msgs/msg/TrackedObjectArray",
    EGO_ODOM_TOPIC: "nav_msgs/msg/Odometry",
    **{
        topic: "sensor_msgs/msg/NavSatFix"
        for topic in TEAM_ODOMETRY_TOPICS.values()
    },
}

EXPECTED_FRAME_ID = "base_link"
EXPECTED_MAP_FRAME_ID = "map"
EXPECTED_EGO_CHILD_FRAME_ID = "cg"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RACE_COMMON_ROOT = Path("/home/roar/Documents/race_common")

SELF_SOURCE_ANCHORS = {
    "open_world_scope": '"verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT"',
    "capture_time_alignment": (
        '"ground_truth_alignment": "per_detection_capture_time"'
    ),
    "target_fragment_label": '"target_fragment"',
    "definite_fp_label": '"definite_false_positive"',
    "ambiguous_label": '"ambiguous"',
    "unresolved_label": '"unresolved"',
}

SOURCE_CONTRACTS: dict[str, dict[str, Any]] = {
    "stage_a_opponent_proxy": {
        "path": REPOSITORY_ROOT
        / "scripts/evaluate_stage_a_opponent_proxy.py",
        "expected_sha256": (
            "d5832054cb9c57d520458da78290bee8"
            "f072338aa5ec095b52e8a3cb28cbe09b"
        ),
        "anchors": {
            "cluster_decoder": "def _cloud_points_from_message(",
            "semantic_stamp": "def ros_stamp_ns(",
            "planar_pose": "class Pose2:",
        },
    },
    "stage_b_pose_evaluator": {
        "path": REPOSITORY_ROOT / "scripts/evaluate_stage_b_pose.py",
        "expected_sha256": (
            "0f5d5988b70dd6238b8ade70c0901289"
            "e78c0771e858180d0c5eb4327b53aad9"
        ),
        "anchors": {
            "detection_decoder": "def detections_from_cloud(",
            "side_gated_interpolation": "def interpolate_with_side_gate(",
            "ego_base_transform": "def target_cg_in_base(",
        },
    },
    "race_common_transponder_converter": {
        "path": (
            RACE_COMMON_ROOT
            / "src/external/interfaces/transponder_interface/src/"
            "cast_transponder_interface/src/"
            "cast_transponder_interface_node.cpp"
        ),
        "expected_sha256": (
            "a64d2e068e79d2bfb49af3c94b0e6ae"
            "173ad74c8c1bc6c60fe1e50493f858844"
        ),
        "anchors": {
            "clear_array": "tracked_objects_msg_.objects.clear();",
            "id_from_car_id": (
                "obj.header.id = static_cast<uint32_t>(car_id);"
            ),
            "source_transponder": (
                "TrackedObjectHeader::SOURCE_TRANSPONDER"
            ),
            "publish_array": (
                "tracked_objects_pub_->publish(tracked_objects_msg_);"
            ),
        },
    },
    "race_common_iac_transponder_launch": {
        "path": (
            RACE_COMMON_ROOT
            / "src/launch/iac_launch/launch/transponder_launch/"
            "transponders.launch.py"
        ),
        "expected_sha256": (
            "f0d3bedb1d74cf5613f50c971058e7ae"
            "e691efc610e0ec02c5c6a94bfae39dfa"
        ),
        "anchors": {
            "vehicle_10_to_iu": (
                "('vehicle_10', '/transponder/odometry/iu')"
            ),
            "tracked_output": (
                "('/transponder/perception/tracked_objects_out', "
                "'/perception/tracked_objects')"
            ),
        },
    },
    "race_common_transponder_params": {
        "path": (
            RACE_COMMON_ROOT
            / "src/launch/iac_launch/param/transponder_param/"
            "cast_transponder_interface.param.yaml"
        ),
        "expected_sha256": (
            "a141a79793b7261b980496d1626925012"
            "a45fb545b95ed4860b191a130700eaf"
        ),
        "anchors": {
            "all_iac_ids": "vehicle_numbers: [8, 2, 10, 9]",
            "map_frame": 'frame_id: "map"',
            "tracked_enabled": "publish_tracked_objects: true",
        },
    },
}


@dataclass(frozen=True)
class ClusterFrame:
    stamp_ns: int
    frame_id: str
    clusters_xy: Mapping[int, np.ndarray]


@dataclass(frozen=True)
class ResultCapture:
    detection_frames: tuple[DetectionFrame, ...]
    cluster_frames: tuple[ClusterFrame, ...]
    topic_types: Mapping[str, str]
    topic_counts: Mapping[str, int]
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT


@dataclass(frozen=True)
class TransponderObservation:
    stamp_ns: int
    car_id: int
    frame_id: str


@dataclass(frozen=True)
class TrackedObservation:
    stamp_ns: int
    object_id: int
    source: int
    frame_id: str
    pose: Pose2


@dataclass(frozen=True)
class TrackedArrayObservation:
    stamp_ns: int
    objects: tuple[TrackedObservation, ...]


@dataclass(frozen=True)
class EgoObservation:
    sample: PoseSample
    frame_id: str
    child_frame_id: str


@dataclass(frozen=True)
class ReferenceCapture:
    transponders: tuple[TransponderObservation, ...]
    tracked_arrays: tuple[TrackedArrayObservation, ...]
    ego_observations: tuple[EgoObservation, ...]
    topic_types: Mapping[str, str]
    topic_counts: Mapping[str, int]


@dataclass(frozen=True)
class ProxyConfig:
    target_id: int = 10
    expected_source: int = SOURCE_TRANSPONDER
    assume_single_opponent_no_other_on_track_obstacle: bool = False
    known_untracked_observation_vehicle_present: bool = False
    ego_rear_to_cg_x_m: float = 1.248
    # `target_cg_in_base()` already returns the target CG.  The default
    # footprint is centered on that reference; a non-zero value is retained
    # only as an explicit sensitivity override for references known to use a
    # different longitudinal origin.
    target_reference_to_footprint_center_x_m: float = 0.0
    vehicle_length_m: float = 4.8666334
    vehicle_width_m: float = 2.0241857
    longitudinal_inflation_m: float = 1.0
    lateral_inflation_m: float = 0.75
    sensitivity_inflation_delta_m: float = 0.5
    target_maximum_side_gap_s: float = 0.25
    measurement_target_maximum_side_gap_s: float = 0.40
    ego_maximum_side_gap_s: float = 0.020
    boundary_epsilon_m: float = 1.0e-6


@dataclass(frozen=True)
class Footprint:
    name: str
    length_m: float
    width_m: float
    longitudinal_inflation_m: float
    lateral_inflation_m: float
    reference_to_center_x_m: float

    @property
    def half_length_m(self) -> float:
        return 0.5 * self.length_m + self.longitudinal_inflation_m

    @property
    def half_width_m(self) -> float:
        return 0.5 * self.width_m + self.lateral_inflation_m


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_binding(
    path: Path,
    anchors: Mapping[str, str],
    expected_sha256: str | None,
) -> dict[str, Any]:
    payload = path.read_text(encoding="utf-8")
    actual_sha256 = sha256_file(path)
    anchor_checks = {
        name: token in payload for name, token in anchors.items()
    }
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": actual_sha256,
        "expected_sha256": expected_sha256,
        "sha256_matches_expected": (
            expected_sha256 is None or actual_sha256 == expected_sha256
        ),
        "anchor_checks": anchor_checks,
        "all_anchor_checks_passed": (
            bool(anchor_checks) and all(anchor_checks.values())
        ),
    }


def live_source_bindings() -> dict[str, dict[str, Any]]:
    bindings = {
        "audit_script": source_binding(
            Path(__file__).resolve(),
            SELF_SOURCE_ANCHORS,
            None,
        )
    }
    for name, contract in SOURCE_CONTRACTS.items():
        bindings[name] = source_binding(
            Path(contract["path"]),
            contract["anchors"],
            contract["expected_sha256"],
        )
    return bindings


def _artifact_files(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (path,)
    if not path.is_dir():
        raise OSError(f"artifact does not exist: {path}")
    files = tuple(
        sorted(
            (
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file()
                and (
                    candidate.suffix == ".mcap"
                    or candidate.name == "metadata.yaml"
                )
            ),
            key=lambda candidate: candidate.relative_to(path).as_posix(),
        )
    )
    if not files:
        raise OSError(f"bag artifact has no MCAP/metadata files: {path}")
    return files


def artifact_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    files = _artifact_files(resolved)
    entries = []
    for file_path in files:
        entries.append(
            {
                "path": str(file_path),
                "relative_path": (
                    file_path.name
                    if resolved.is_file()
                    else file_path.relative_to(resolved).as_posix()
                ),
                "size_bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
        )
    manifest = "".join(
        f"{item['relative_path']}\0{item['size_bytes']}\0"
        f"{item['sha256']}\n"
        for item in entries
    ).encode("utf-8")
    return {
        "path": str(resolved),
        "files": entries,
        "file_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "aggregate_sha256": hashlib.sha256(manifest).hexdigest(),
        "hash_kind": "full-file SHA-256 manifest",
    }


def _validate_temporal_contract(value: str) -> str:
    contract = str(value)
    if contract not in TEMPORAL_CONTRACTS:
        raise ValueError(
            f"unsupported Stage B temporal contract {contract!r}"
        )
    return contract


def _clusters_from_cloud(cloud: Any) -> Mapping[int, np.ndarray]:
    points = _cloud_points_from_message(cloud)
    finite = np.isfinite(points.x) & np.isfinite(points.y)
    if not bool(np.all(finite)):
        raise RuntimeError("cluster input contains non-finite XY")
    labels = np.asarray(points.label, dtype=np.int32)
    output: dict[int, np.ndarray] = {}
    for label in sorted(int(value) for value in np.unique(labels) if value >= 0):
        selected = labels == label
        xy = np.column_stack((points.x[selected], points.y[selected]))
        if xy.shape[0] == 0:
            raise RuntimeError(f"cluster label {label} has no points")
        output[label] = np.asarray(xy, dtype=np.float64)
    return output


def read_result_capture(
    bag: Path,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> ResultCapture:
    contract = _validate_temporal_contract(temporal_contract)
    reader, topic_types, deserialize_message, get_message = _open_reader(bag)
    classes: dict[str, Any] = {}
    for topic, expected_type in RESULT_TOPIC_TYPES.items():
        actual_type = topic_types.get(topic)
        if actual_type != expected_type:
            raise RuntimeError(
                f"{topic} has type {actual_type!r}, expected {expected_type!r}"
            )
        classes[topic] = get_message(expected_type)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(
        rosbag2_py.StorageFilter(topics=list(RESULT_TOPIC_TYPES))
    )
    detections: list[DetectionFrame] = []
    clusters: list[ClusterFrame] = []
    counts = Counter({topic: 0 for topic in RESULT_TOPIC_TYPES})
    try:
        while reader.has_next():
            topic, serialized, _ = reader.read_next()
            counts[topic] += 1
            message = deserialize_message(serialized, classes[topic])
            stamp_ns = ros_stamp_ns(message.header.stamp)
            if topic == DETECTION_TOPIC:
                detections.append(
                    DetectionFrame(
                        stamp_ns=stamp_ns,
                        frame_id=str(message.header.frame_id),
                        detections=detections_from_cloud(message, contract),
                    )
                )
            else:
                clusters.append(
                    ClusterFrame(
                        stamp_ns=stamp_ns,
                        frame_id=str(message.header.frame_id),
                        clusters_xy=_clusters_from_cloud(message),
                    )
                )
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize Stage-B result bag {bag}: {error}"
        ) from error
    return ResultCapture(
        detection_frames=tuple(detections),
        cluster_frames=tuple(clusters),
        topic_types={
            topic: topic_types[topic] for topic in RESULT_TOPIC_TYPES
        },
        topic_counts=dict(counts),
        temporal_contract=contract,
    )


def _finite_pose(position: Any, orientation: Any) -> Pose2:
    values = (
        float(position.x),
        float(position.y),
        float(orientation.x),
        float(orientation.y),
        float(orientation.z),
        float(orientation.w),
    )
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("reference pose contains non-finite values")
    yaw = quaternion_yaw(orientation)
    if not math.isfinite(yaw):
        raise RuntimeError("reference pose yaw is non-finite")
    return Pose2(values[0], values[1], yaw)


def read_reference_capture(
    bag: Path,
    result_start_ns: int,
    result_end_ns: int,
) -> ReferenceCapture:
    reader, topic_types, deserialize_message, get_message = _open_reader(bag)
    classes: dict[str, Any] = {}
    for topic, expected_type in REFERENCE_TOPIC_TYPES.items():
        actual_type = topic_types.get(topic)
        if actual_type != expected_type:
            raise RuntimeError(
                f"{topic} has type {actual_type!r}, expected {expected_type!r}"
            )
        classes[topic] = get_message(expected_type)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(
        rosbag2_py.StorageFilter(topics=list(REFERENCE_TOPIC_TYPES))
    )
    margin_ns = 2_000_000_000
    transponders: list[TransponderObservation] = []
    tracked_arrays: list[TrackedArrayObservation] = []
    ego_observations: list[EgoObservation] = []
    counts = Counter({topic: 0 for topic in REFERENCE_TOPIC_TYPES})
    try:
        while reader.has_next():
            topic, serialized, _ = reader.read_next()
            counts[topic] += 1
            if topic in TEAM_ODOMETRY_TOPICS.values():
                continue
            message = deserialize_message(serialized, classes[topic])
            if topic == TRANSPONDER_TOPIC:
                transponders.append(
                    TransponderObservation(
                        stamp_ns=ros_stamp_ns(message.header.stamp),
                        car_id=int(message.car_id),
                        frame_id=str(message.header.frame_id),
                    )
                )
                continue
            if topic == TRACKED_OBJECTS_TOPIC:
                array_stamp_ns = ros_stamp_ns(message.stamp)
                objects = []
                for tracked in message.objects:
                    objects.append(
                        TrackedObservation(
                            stamp_ns=ros_stamp_ns(tracked.header.stamp),
                            object_id=int(tracked.header.id),
                            source=int(tracked.header.source),
                            frame_id=str(tracked.header.frame_id),
                            pose=_finite_pose(
                                tracked.pose.position,
                                tracked.pose.orientation,
                            ),
                        )
                    )
                tracked_arrays.append(
                    TrackedArrayObservation(
                        stamp_ns=array_stamp_ns,
                        objects=tuple(objects),
                    )
                )
                continue

            stamp_ns = ros_stamp_ns(message.header.stamp)
            if (
                result_start_ns - margin_ns
                <= stamp_ns
                <= result_end_ns + margin_ns
            ):
                ego_observations.append(
                    EgoObservation(
                        sample=PoseSample(
                            stamp_ns=stamp_ns,
                            pose=_finite_pose(
                                message.pose.pose.position,
                                message.pose.pose.orientation,
                            ),
                        ),
                        frame_id=str(message.header.frame_id),
                        child_frame_id=str(message.child_frame_id),
                    )
                )
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize reference bag {bag}: {error}"
        ) from error
    return ReferenceCapture(
        transponders=tuple(transponders),
        tracked_arrays=tuple(tracked_arrays),
        ego_observations=tuple(ego_observations),
        topic_types={
            topic: topic_types[topic] for topic in REFERENCE_TOPIC_TYPES
        },
        topic_counts=dict(counts),
    )


def _validate_config(config: ProxyConfig) -> None:
    if config.target_id < 0:
        raise ValueError("target_id must be non-negative")
    if (
        config.assume_single_opponent_no_other_on_track_obstacle
        and config.known_untracked_observation_vehicle_present
    ):
        raise ValueError(
            "closed-world single-opponent premise conflicts with a known "
            "untracked observation vehicle"
        )
    for name, value in (
        ("ego_rear_to_cg_x_m", config.ego_rear_to_cg_x_m),
        (
            "target_reference_to_footprint_center_x_m",
            config.target_reference_to_footprint_center_x_m,
        ),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    for name, value in (
        ("vehicle_length_m", config.vehicle_length_m),
        ("vehicle_width_m", config.vehicle_width_m),
        (
            "sensitivity_inflation_delta_m",
            config.sensitivity_inflation_delta_m,
        ),
        (
            "target_maximum_side_gap_s",
            config.target_maximum_side_gap_s,
        ),
        (
            "measurement_target_maximum_side_gap_s",
            config.measurement_target_maximum_side_gap_s,
        ),
        (
            "ego_maximum_side_gap_s",
            config.ego_maximum_side_gap_s,
        ),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite")
    for name, value in (
        (
            "longitudinal_inflation_m",
            config.longitudinal_inflation_m,
        ),
        ("lateral_inflation_m", config.lateral_inflation_m),
        ("boundary_epsilon_m", config.boundary_epsilon_m),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be non-negative and finite")


def _add_failure(failures: list[str], condition: bool, code: str) -> None:
    if condition and code not in failures:
        failures.append(code)


def _counter_json(counter: Counter[Any]) -> dict[str, int]:
    return {
        str(key): int(counter[key])
        for key in sorted(counter, key=lambda value: str(value))
    }


def _signed_x_bin(value: float) -> str:
    if not -100.0 <= value < 100.0:
        return "out_of_range"
    lower = int(math.floor(value / 10.0) * 10)
    return f"[{lower},{lower + 10})"


def _cross(first: np.ndarray, second: np.ndarray, third: np.ndarray) -> float:
    return float(
        (second[0] - first[0]) * (third[1] - first[1])
        - (second[1] - first[1]) * (third[0] - first[0])
    )


def _convex_hull(points: np.ndarray) -> np.ndarray:
    unique = sorted({(float(point[0]), float(point[1])) for point in points})
    if len(unique) <= 1:
        return np.asarray(unique, dtype=np.float64).reshape((-1, 2))
    vectors = [np.asarray(point, dtype=np.float64) for point in unique]
    lower: list[np.ndarray] = []
    for point in vectors:
        while (
            len(lower) >= 2
            and _cross(lower[-2], lower[-1], point) <= 0.0
        ):
            lower.pop()
        lower.append(point)
    upper: list[np.ndarray] = []
    for point in reversed(vectors):
        while (
            len(upper) >= 2
            and _cross(upper[-2], upper[-1], point) <= 0.0
        ):
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _orientation(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    epsilon: float,
) -> int:
    value = _cross(first, second, third)
    if abs(value) <= epsilon:
        return 0
    return 1 if value > 0.0 else -1


def _on_segment(
    first: np.ndarray,
    point: np.ndarray,
    second: np.ndarray,
    epsilon: float,
) -> bool:
    return (
        min(first[0], second[0]) - epsilon
        <= point[0]
        <= max(first[0], second[0]) + epsilon
        and min(first[1], second[1]) - epsilon
        <= point[1]
        <= max(first[1], second[1]) + epsilon
    )


def _segments_intersect(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
    epsilon: float,
) -> bool:
    o1 = _orientation(first_start, first_end, second_start, epsilon)
    o2 = _orientation(first_start, first_end, second_end, epsilon)
    o3 = _orientation(second_start, second_end, first_start, epsilon)
    o4 = _orientation(second_start, second_end, first_end, epsilon)
    if o1 != o2 and o3 != o4:
        return True
    return (
        (o1 == 0 and _on_segment(first_start, second_start, first_end, epsilon))
        or (
            o2 == 0
            and _on_segment(first_start, second_end, first_end, epsilon)
        )
        or (
            o3 == 0
            and _on_segment(second_start, first_start, second_end, epsilon)
        )
        or (
            o4 == 0
            and _on_segment(second_start, first_end, second_end, epsilon)
        )
    )


def _point_in_convex_polygon(
    point: np.ndarray,
    polygon: np.ndarray,
    epsilon: float,
) -> bool:
    if len(polygon) == 0:
        return False
    if len(polygon) == 1:
        return bool(np.linalg.norm(point - polygon[0]) <= epsilon)
    if len(polygon) == 2:
        return (
            _orientation(polygon[0], polygon[1], point, epsilon) == 0
            and _on_segment(polygon[0], point, polygon[1], epsilon)
        )
    signs = {
        _orientation(
            polygon[index],
            polygon[(index + 1) % len(polygon)],
            point,
            epsilon,
        )
        for index in range(len(polygon))
    }
    signs.discard(0)
    return len(signs) <= 1


def classify_cluster(
    points_xy: np.ndarray,
    target_reference: Pose2,
    footprint: Footprint,
    epsilon_m: float,
    outside_classification: str = "definite_false_positive",
) -> dict[str, Any]:
    if outside_classification not in {
        "definite_false_positive",
        "unresolved",
    }:
        raise ValueError(
            "outside_classification must be definite_false_positive or "
            "unresolved"
        )
    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise ValueError("cluster points must be a non-empty Nx2 array")
    if not bool(np.all(np.isfinite(points))):
        raise ValueError("cluster points must be finite")
    cosine = math.cos(target_reference.yaw)
    sine = math.sin(target_reference.yaw)
    center_x = (
        target_reference.x
        + cosine * footprint.reference_to_center_x_m
    )
    center_y = (
        target_reference.y
        + sine * footprint.reference_to_center_x_m
    )
    dx = points[:, 0] - center_x
    dy = points[:, 1] - center_y
    local = np.column_stack(
        (
            cosine * dx + sine * dy,
            -sine * dx + cosine * dy,
        )
    )
    half_length = footprint.half_length_m
    half_width = footprint.half_width_m
    inside = (
        (np.abs(local[:, 0]) <= half_length + epsilon_m)
        & (np.abs(local[:, 1]) <= half_width + epsilon_m)
    )
    if bool(np.all(inside)):
        classification = "target_fragment"
        intersects = True
    elif bool(np.any(inside)):
        classification = "ambiguous"
        intersects = True
    else:
        minimum = np.min(local, axis=0)
        maximum = np.max(local, axis=0)
        aabb_disjoint = (
            maximum[0] < -half_length - epsilon_m
            or minimum[0] > half_length + epsilon_m
            or maximum[1] < -half_width - epsilon_m
            or minimum[1] > half_width + epsilon_m
        )
        intersects = False
        if not aabb_disjoint:
            hull = _convex_hull(local)
            rectangle = np.asarray(
                [
                    [-half_length, -half_width],
                    [half_length, -half_width],
                    [half_length, half_width],
                    [-half_length, half_width],
                ],
                dtype=np.float64,
            )
            if any(
                _point_in_convex_polygon(corner, hull, epsilon_m)
                for corner in rectangle
            ):
                intersects = True
            if not intersects and len(hull) >= 2:
                hull_edges = (
                    [(hull[0], hull[1])]
                    if len(hull) == 2
                    else [
                        (hull[index], hull[(index + 1) % len(hull)])
                        for index in range(len(hull))
                    ]
                )
                rectangle_edges = [
                    (
                        rectangle[index],
                        rectangle[(index + 1) % len(rectangle)],
                    )
                    for index in range(len(rectangle))
                ]
                intersects = any(
                    _segments_intersect(
                        first_start,
                        first_end,
                        second_start,
                        second_end,
                        epsilon_m,
                    )
                    for first_start, first_end in hull_edges
                    for second_start, second_end in rectangle_edges
                )
        classification = (
            "ambiguous" if intersects else outside_classification
        )
    return {
        "classification": classification,
        "point_count": int(points.shape[0]),
        "points_inside": int(np.count_nonzero(inside)),
        "convex_hull_intersects_footprint": bool(intersects),
        "target_local_extent": {
            "minimum_longitudinal_m": float(np.min(local[:, 0])),
            "maximum_longitudinal_m": float(np.max(local[:, 0])),
            "minimum_lateral_m": float(np.min(local[:, 1])),
            "maximum_lateral_m": float(np.max(local[:, 1])),
        },
    }


def _footprints(config: ProxyConfig) -> tuple[Footprint, ...]:
    delta = config.sensitivity_inflation_delta_m
    return (
        Footprint(
            "nominal",
            config.vehicle_length_m,
            config.vehicle_width_m,
            config.longitudinal_inflation_m,
            config.lateral_inflation_m,
            config.target_reference_to_footprint_center_x_m,
        ),
        Footprint(
            "tighter_inflation",
            config.vehicle_length_m,
            config.vehicle_width_m,
            max(0.0, config.longitudinal_inflation_m - delta),
            max(0.0, config.lateral_inflation_m - delta),
            config.target_reference_to_footprint_center_x_m,
        ),
        Footprint(
            "looser_inflation",
            config.vehicle_length_m,
            config.vehicle_width_m,
            config.longitudinal_inflation_m + delta,
            config.lateral_inflation_m + delta,
            config.target_reference_to_footprint_center_x_m,
        ),
        Footprint(
            "tracked_pose_as_center",
            config.vehicle_length_m,
            config.vehicle_width_m,
            config.longitudinal_inflation_m,
            config.lateral_inflation_m,
            0.0,
        ),
    )


def _source_checks(
    bindings: Mapping[str, Mapping[str, Any]],
    failures: list[str],
) -> dict[str, Any]:
    expected_names = {"audit_script", *SOURCE_CONTRACTS}
    _add_failure(
        failures,
        set(bindings) != expected_names,
        "source_binding_set_mismatch",
    )
    checks: dict[str, Any] = {}
    for name in sorted(expected_names):
        binding = bindings.get(name, {})
        if name == "audit_script":
            required_path = Path(__file__).resolve()
            required_expected_sha: str | None = None
            required_anchors = SELF_SOURCE_ANCHORS
        else:
            contract = SOURCE_CONTRACTS[name]
            required_path = Path(contract["path"]).resolve()
            required_expected_sha = str(contract["expected_sha256"]).lower()
            required_anchors = contract["anchors"]

        reported_path = Path(str(binding.get("path", "")))
        path_matches_contract = (
            reported_path.is_absolute()
            and reported_path.resolve() == required_path
        )
        live_file_exists = required_path.is_file()
        live_sha = sha256_file(required_path) if live_file_exists else None
        live_payload = (
            required_path.read_text(encoding="utf-8")
            if live_file_exists
            else ""
        )
        live_anchor_checks = {
            anchor_name: token in live_payload
            for anchor_name, token in required_anchors.items()
        }
        sha = str(binding.get("sha256", "")).lower()
        anchor_checks = binding.get("anchor_checks")
        reported_anchors_valid = (
            isinstance(anchor_checks, dict)
            and anchor_checks == live_anchor_checks
            and bool(live_anchor_checks)
            and all(live_anchor_checks.values())
        )
        expected_sha = binding.get("expected_sha256")
        expected_sha_matches_contract = (
            expected_sha is None
            if required_expected_sha is None
            else (
                isinstance(expected_sha, str)
                and expected_sha.lower() == required_expected_sha
            )
        )
        sha_matches_fixed_expected = (
            required_expected_sha is None
            or sha == required_expected_sha
        )
        sha_matches_live_file = live_sha is not None and sha == live_sha
        passed = (
            SHA256_RE.fullmatch(sha) is not None
            and path_matches_contract
            and live_file_exists
            and sha_matches_live_file
            and sha_matches_fixed_expected
            and expected_sha_matches_contract
            and binding.get("all_anchor_checks_passed") is True
            and reported_anchors_valid
            and binding.get("sha256_matches_expected") is True
        )
        checks[name] = {
            "sha256_valid": SHA256_RE.fullmatch(sha) is not None,
            "path_matches_contract": path_matches_contract,
            "live_file_exists": live_file_exists,
            "sha256_matches_live_file": sha_matches_live_file,
            "sha256_matches_fixed_expected": sha_matches_fixed_expected,
            "expected_sha256_matches_contract": (
                expected_sha_matches_contract
            ),
            "anchors_match_live_file": reported_anchors_valid,
            "passed": passed,
        }
        _add_failure(failures, not passed, f"source_binding:{name}")
    return checks


def _reference_integrity(
    reference: ReferenceCapture,
    config: ProxyConfig,
    failures: list[str],
) -> tuple[dict[str, Any], tuple[PoseSample, ...], tuple[PoseSample, ...]]:
    for topic, expected_type in REFERENCE_TOPIC_TYPES.items():
        _add_failure(
            failures,
            reference.topic_types.get(topic) != expected_type,
            f"reference_topic_type:{topic}",
        )
    _add_failure(
        failures,
        reference.topic_counts.get(TRANSPONDER_TOPIC, -1)
        != len(reference.transponders),
        "reference_transponder_topic_count_mismatch",
    )
    _add_failure(
        failures,
        reference.topic_counts.get(TRACKED_OBJECTS_TOPIC, -1)
        != len(reference.tracked_arrays),
        "reference_tracked_topic_count_mismatch",
    )
    _add_failure(
        failures,
        reference.topic_counts.get(EGO_ODOM_TOPIC, -1)
        < len(reference.ego_observations),
        "reference_ego_topic_count_incomplete",
    )
    transponder_ids = Counter(item.car_id for item in reference.transponders)
    transponder_frames = Counter(
        item.frame_id for item in reference.transponders
    )
    transponder_stamps = [item.stamp_ns for item in reference.transponders]
    tracked_array_stamps = [item.stamp_ns for item in reference.tracked_arrays]
    tracked_object_counts = Counter(
        len(item.objects) for item in reference.tracked_arrays
    )
    tracked_identity = Counter(
        (obj.object_id, obj.source, obj.frame_id)
        for array in reference.tracked_arrays
        for obj in array.objects
    )
    tracked_stamp_mismatches = sum(
        obj.stamp_ns != array.stamp_ns
        for array in reference.tracked_arrays
        for obj in array.objects
    )
    transponders_by_stamp = {
        item.stamp_ns: item for item in reference.transponders
    }
    tracked_by_stamp = {
        item.stamp_ns: item for item in reference.tracked_arrays
    }
    transponder_duplicates = (
        len(transponder_stamps) - len(set(transponder_stamps))
    )
    tracked_duplicates = (
        len(tracked_array_stamps) - len(set(tracked_array_stamps))
    )
    exact_stamp_multiset_match = (
        Counter(transponder_stamps) == Counter(tracked_array_stamps)
    )
    transponder_capture_minimum_ns = (
        min(transponder_stamps) if transponder_stamps else None
    )
    transponder_capture_maximum_ns = (
        max(transponder_stamps) if transponder_stamps else None
    )
    boundary_tracked_stamps: list[int] = []
    capture_interval_tracked_stamps: list[int] = []
    for stamp_ns in tracked_array_stamps:
        if (
            transponder_capture_minimum_ns is not None
            and transponder_capture_maximum_ns is not None
            and (
                stamp_ns < transponder_capture_minimum_ns
                or stamp_ns > transponder_capture_maximum_ns
            )
        ):
            boundary_tracked_stamps.append(stamp_ns)
        else:
            capture_interval_tracked_stamps.append(stamp_ns)
    capture_interval_stamp_multiset_match = (
        Counter(transponder_stamps)
        == Counter(capture_interval_tracked_stamps)
    )
    leading_boundary_gaps_s = [
        (transponder_capture_minimum_ns - stamp_ns) / 1.0e9
        for stamp_ns in boundary_tracked_stamps
        if (
            transponder_capture_minimum_ns is not None
            and stamp_ns < transponder_capture_minimum_ns
        )
    ]
    trailing_boundary_gaps_s = [
        (stamp_ns - transponder_capture_maximum_ns) / 1.0e9
        for stamp_ns in boundary_tracked_stamps
        if (
            transponder_capture_maximum_ns is not None
            and stamp_ns > transponder_capture_maximum_ns
        )
    ]
    maximum_leading_boundary_gap_s = (
        max(leading_boundary_gaps_s) if leading_boundary_gaps_s else 0.0
    )
    maximum_trailing_boundary_gap_s = (
        max(trailing_boundary_gaps_s) if trailing_boundary_gaps_s else 0.0
    )
    _add_failure(
        failures,
        not reference.transponders,
        "reference_no_transponder_messages",
    )
    _add_failure(
        failures,
        config.target_id not in transponder_ids,
        "reference_target_transponder_id_absent",
    )
    _add_failure(
        failures,
        transponder_frames
        != Counter({EXPECTED_MAP_FRAME_ID: len(reference.transponders)}),
        "reference_transponder_frame_mismatch",
    )
    _add_failure(
        failures,
        tracked_object_counts
        != Counter({1: len(reference.tracked_arrays)}),
        "reference_tracked_array_not_exactly_one_object",
    )
    one_to_one_mismatches: Counter[str] = Counter()
    if transponder_duplicates == 0 and tracked_duplicates == 0:
        # A converter can publish an already-buffered array immediately before
        # rosbag starts recording its upstream `/transponder/in` input.  Such
        # strictly leading/trailing arrays are a recording-boundary artifact,
        # not evidence that the captured conversion is inconsistent.  Every
        # upstream sample and every array inside the captured upstream time
        # interval must still join exactly one-to-one; interior orphans remain
        # fail-closed.  Boundary arrays also retain the converter's source,
        # frame, and semantic-stamp contract.
        for stamp_ns in sorted(set(transponders_by_stamp)):
            transponder = transponders_by_stamp.get(stamp_ns)
            tracked_array = tracked_by_stamp.get(stamp_ns)
            if tracked_array is None:
                one_to_one_mismatches["missing_tracked_array"] += 1
                continue
            if len(tracked_array.objects) != 1:
                one_to_one_mismatches["tracked_object_count"] += 1
                continue
            tracked = tracked_array.objects[0]
            if tracked.object_id != transponder.car_id:
                one_to_one_mismatches["car_id"] += 1
            if tracked.source != config.expected_source:
                one_to_one_mismatches["source"] += 1
            if tracked.frame_id != EXPECTED_MAP_FRAME_ID:
                one_to_one_mismatches["frame_id"] += 1
            if tracked.stamp_ns != stamp_ns:
                one_to_one_mismatches["semantic_stamp"] += 1
        for stamp_ns in sorted(set(tracked_by_stamp) - set(transponders_by_stamp)):
            tracked_array = tracked_by_stamp[stamp_ns]
            outside_capture_interval = (
                transponder_capture_minimum_ns is not None
                and transponder_capture_maximum_ns is not None
                and (
                    stamp_ns < transponder_capture_minimum_ns
                    or stamp_ns > transponder_capture_maximum_ns
                )
            )
            if not outside_capture_interval:
                one_to_one_mismatches["missing_transponder"] += 1
                continue
            if len(tracked_array.objects) != 1:
                one_to_one_mismatches["boundary_tracked_object_count"] += 1
                continue
            tracked = tracked_array.objects[0]
            if tracked.source != config.expected_source:
                one_to_one_mismatches["boundary_source"] += 1
            if tracked.frame_id != EXPECTED_MAP_FRAME_ID:
                one_to_one_mismatches["boundary_frame_id"] += 1
            if tracked.stamp_ns != stamp_ns:
                one_to_one_mismatches["boundary_semantic_stamp"] += 1
    _add_failure(
        failures,
        bool(one_to_one_mismatches),
        "reference_transponder_tracked_one_to_one_mismatch",
    )
    _add_failure(
        failures,
        tracked_stamp_mismatches != 0,
        "reference_tracked_array_object_stamp_mismatch",
    )
    _add_failure(
        failures,
        transponder_duplicates != 0,
        "reference_duplicate_transponder_stamps",
    )
    _add_failure(
        failures,
        tracked_duplicates != 0,
        "reference_duplicate_tracked_stamps",
    )
    _add_failure(
        failures,
        not capture_interval_stamp_multiset_match,
        "reference_transponder_tracked_stamp_mismatch",
    )
    _add_failure(
        failures,
        len(boundary_tracked_stamps) > MAXIMUM_RECORDING_BOUNDARY_ARRAYS,
        "reference_tracked_recording_boundary_count_exceeded",
    )
    _add_failure(
        failures,
        max(
            maximum_leading_boundary_gap_s,
            maximum_trailing_boundary_gap_s,
        )
        > MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S,
        "reference_tracked_recording_boundary_time_gap_exceeded",
    )

    target_team_topic = TEAM_ODOMETRY_TOPICS.get(config.target_id)
    _add_failure(
        failures,
        target_team_topic is None,
        "reference_target_id_has_no_team_topic_contract",
    )
    team_counts = {
        str(car_id): int(reference.topic_counts.get(topic, 0))
        for car_id, topic in TEAM_ODOMETRY_TOPICS.items()
    }
    if target_team_topic is not None:
        _add_failure(
            failures,
            reference.topic_counts.get(target_team_topic, 0) <= 0,
            "reference_target_team_odometry_empty",
        )
    other_team_nonzero = {
        str(car_id): int(reference.topic_counts.get(topic, 0))
        for car_id, topic in TEAM_ODOMETRY_TOPICS.items()
        if car_id != config.target_id
        and reference.topic_counts.get(topic, 0) != 0
    }

    ego_frames = Counter(
        (item.frame_id, item.child_frame_id)
        for item in reference.ego_observations
    )
    _add_failure(
        failures,
        not reference.ego_observations,
        "reference_no_ego_samples",
    )
    _add_failure(
        failures,
        any(
            key
            != (EXPECTED_MAP_FRAME_ID, EXPECTED_EGO_CHILD_FRAME_ID)
            for key in ego_frames
        ),
        "reference_ego_frame_contract_mismatch",
    )

    # Only exact upstream/converter joins are eligible as the target reference.
    # Recording-boundary arrays remain provenance diagnostics and can never add
    # unverified pose samples to the scoring reference.
    target_samples = tuple(
        PoseSample(obj.stamp_ns, obj.pose)
        for array in reference.tracked_arrays
        for obj in array.objects
        if (
            array.stamp_ns in transponders_by_stamp
            and transponders_by_stamp[array.stamp_ns].car_id
            == config.target_id
            and obj.object_id == config.target_id
            and obj.source == config.expected_source
            and obj.frame_id == EXPECTED_MAP_FRAME_ID
            and obj.stamp_ns == array.stamp_ns
        )
    )
    ego_samples = tuple(item.sample for item in reference.ego_observations)
    return (
        {
            "scene_label_policy": (
                "closed_world_single_opponent"
                if config.assume_single_opponent_no_other_on_track_obstacle
                else "open_world_unresolved_outside_target"
            ),
            "closed_world_assumption_explicitly_declared": (
                config.assume_single_opponent_no_other_on_track_obstacle
            ),
            "known_untracked_observation_vehicle_present": (
                config.known_untracked_observation_vehicle_present
            ),
            "physical_scene_independently_verified": False,
            "telemetry_is_not_exhaustive_semantic_truth": True,
            "topic_types": dict(sorted(reference.topic_types.items())),
            "topic_counts": dict(sorted(reference.topic_counts.items())),
            "transponder": {
                "messages": len(reference.transponders),
                "car_id_counts": _counter_json(transponder_ids),
                "frame_id_counts": _counter_json(transponder_frames),
                "duplicate_semantic_stamps": transponder_duplicates,
            },
            "tracked_objects": {
                "arrays": len(reference.tracked_arrays),
                "object_count_histogram": _counter_json(
                    tracked_object_counts
                ),
                "identity_counts": {
                    f"id={key[0]},source={key[1]},frame={key[2]}": value
                    for key, value in sorted(tracked_identity.items())
                },
                "duplicate_semantic_stamps": tracked_duplicates,
                "array_object_stamp_mismatches": (
                    tracked_stamp_mismatches
                ),
            },
            "transponder_tracked_exact_stamp_multiset_match": (
                exact_stamp_multiset_match
            ),
            "transponder_tracked_capture_interval_stamp_multiset_match": (
                capture_interval_stamp_multiset_match
            ),
            "tracked_recording_boundary_arrays": {
                "allowed_only_outside_transponder_capture_interval": True,
                "contract_enforced": True,
                "maximum_allowed_count": (
                    MAXIMUM_RECORDING_BOUNDARY_ARRAYS
                ),
                "maximum_allowed_time_gap_s": (
                    MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S
                ),
                "count": len(boundary_tracked_stamps),
                "leading_count": sum(
                    stamp_ns < transponder_capture_minimum_ns
                    for stamp_ns in boundary_tracked_stamps
                )
                if transponder_capture_minimum_ns is not None
                else 0,
                "trailing_count": sum(
                    stamp_ns > transponder_capture_maximum_ns
                    for stamp_ns in boundary_tracked_stamps
                )
                if transponder_capture_maximum_ns is not None
                else 0,
                "minimum_stamp_ns": (
                    min(boundary_tracked_stamps)
                    if boundary_tracked_stamps
                    else None
                ),
                "maximum_stamp_ns": (
                    max(boundary_tracked_stamps)
                    if boundary_tracked_stamps
                    else None
                ),
                "maximum_leading_gap_s": (
                    maximum_leading_boundary_gap_s
                ),
                "maximum_trailing_gap_s": (
                    maximum_trailing_boundary_gap_s
                ),
                "excluded_from_target_reference": True,
            },
            "transponder_tracked_one_to_one_match": (
                not one_to_one_mismatches
            ),
            "transponder_tracked_one_to_one_mismatch_counts": (
                _counter_json(one_to_one_mismatches)
            ),
            "team_odometry_counts_by_car_id": team_counts,
            "other_team_nonzero_counts": other_team_nonzero,
            "ego_frame_child_counts": {
                f"{key[0]}->{key[1]}": value
                for key, value in sorted(ego_frames.items())
            },
            "target_pose_samples": len(target_samples),
            "ego_pose_samples_in_result_window": len(ego_samples),
        },
        target_samples,
        ego_samples,
    )


def _detection_capture_stamp_ns(
    frame_stamp_ns: int,
    detection: Detection,
    temporal_contract: str,
) -> tuple[int, float]:
    contract = _validate_temporal_contract(temporal_contract)
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        offset_s = _validated_scan_end_offset_s(
            detection.measurement_time_offset_s
        )
    else:
        offset_s = float(detection.measurement_time_offset_s)
        if not math.isfinite(offset_s) or offset_s != 0.0:
            raise RuntimeError(
                "legacy-header detection has a non-zero or non-finite "
                "measurement_time_offset_s"
            )
    return (
        int(frame_stamp_ns) + int(round(offset_s * 1.0e9)),
        offset_s,
    )


def _result_integrity(
    result: ResultCapture,
    failures: list[str],
) -> tuple[
    dict[str, Any],
    dict[int, DetectionFrame],
    dict[int, ClusterFrame],
]:
    temporal_contract = _validate_temporal_contract(
        result.temporal_contract
    )
    capture_stamps: list[int] = []
    measurement_offsets_s: list[float] = []
    for frame in result.detection_frames:
        for detection in frame.detections:
            capture_stamp_ns, offset_s = _detection_capture_stamp_ns(
                frame.stamp_ns,
                detection,
                temporal_contract,
            )
            capture_stamps.append(capture_stamp_ns)
            measurement_offsets_s.append(offset_s)
    for topic, expected_type in RESULT_TOPIC_TYPES.items():
        _add_failure(
            failures,
            result.topic_types.get(topic) != expected_type,
            f"result_topic_type:{topic}",
        )
    detection_stamps = [
        frame.stamp_ns for frame in result.detection_frames
    ]
    cluster_stamps = [frame.stamp_ns for frame in result.cluster_frames]
    _add_failure(
        failures,
        result.topic_counts.get(DETECTION_TOPIC, -1)
        != len(result.detection_frames),
        "result_detection_topic_count_mismatch",
    )
    _add_failure(
        failures,
        result.topic_counts.get(CLUSTER_TOPIC, -1)
        != len(result.cluster_frames),
        "result_cluster_topic_count_mismatch",
    )
    detection_duplicates = len(detection_stamps) - len(set(detection_stamps))
    cluster_duplicates = len(cluster_stamps) - len(set(cluster_stamps))
    exact_stamp_join = Counter(detection_stamps) == Counter(cluster_stamps)
    _add_failure(
        failures,
        not result.detection_frames,
        "result_no_detection_frames",
    )
    _add_failure(
        failures,
        detection_duplicates != 0,
        "result_duplicate_detection_stamps",
    )
    _add_failure(
        failures,
        cluster_duplicates != 0,
        "result_duplicate_cluster_stamps",
    )
    _add_failure(
        failures,
        not exact_stamp_join,
        "result_detection_cluster_stamp_mismatch",
    )
    _add_failure(
        failures,
        any(
            frame.frame_id != EXPECTED_FRAME_ID
            for frame in result.detection_frames
        ),
        "result_detection_frame_mismatch",
    )
    _add_failure(
        failures,
        any(
            frame.frame_id != EXPECTED_FRAME_ID
            for frame in result.cluster_frames
        ),
        "result_cluster_frame_mismatch",
    )
    detections_by_stamp = {
        frame.stamp_ns: frame for frame in result.detection_frames
    }
    clusters_by_stamp = {
        frame.stamp_ns: frame for frame in result.cluster_frames
    }
    return (
        {
            "detection_frames": len(result.detection_frames),
            "cluster_frames": len(result.cluster_frames),
            "detection_duplicate_stamps": detection_duplicates,
            "cluster_duplicate_stamps": cluster_duplicates,
            "exact_stamp_multiset_join": exact_stamp_join,
            "temporal_contract": temporal_contract,
            "detection_point_step_bytes": (
                84
                if temporal_contract == SCAN_END_TEMPORAL_CONTRACT
                else 80
            ),
            "wire_schema_validation": "exact_explicit_contract",
            "measurement_time_offsets": {
                "detections": len(measurement_offsets_s),
                "minimum_s": (
                    min(measurement_offsets_s)
                    if measurement_offsets_s
                    else None
                ),
                "maximum_s": (
                    max(measurement_offsets_s)
                    if measurement_offsets_s
                    else None
                ),
                "capture_stamp_minimum_ns": (
                    min(capture_stamps) if capture_stamps else None
                ),
                "capture_stamp_maximum_ns": (
                    max(capture_stamps) if capture_stamps else None
                ),
            },
            "topic_types": dict(sorted(result.topic_types.items())),
            "topic_counts": dict(sorted(result.topic_counts.items())),
        },
        detections_by_stamp,
        clusters_by_stamp,
    )


def _variant_summary(
    footprint: Footprint,
    prepared_frames: Sequence[dict[str, Any]],
    all_output_frames: int,
    epsilon_m: float,
    outside_classification: str,
    unresolved_reason: str | None,
    retain_frames: bool,
) -> dict[str, Any]:
    classification_counts: Counter[str] = Counter()
    fp_bins: Counter[str] = Counter()
    fp_scan_bins: defaultdict[str, set[int]] = defaultdict(set)
    target_bins: Counter[str] = Counter()
    target_event_bins: Counter[str] = Counter()
    tp_events = 0
    scans_with_fp: set[int] = set()
    scans_with_ambiguous: set[int] = set()
    scans_with_unresolved: set[int] = set()
    scans_with_unresolved_reference: set[int] = set()
    oversegmentation_fragments = 0
    frame_reports = []
    for prepared in prepared_frames:
        stamp_ns = int(prepared["stamp_ns"])
        target = prepared.get("target")
        candidates = prepared["candidates"]
        frame_classifications = []
        if target is None:
            classification_counts["unresolved_reference"] += len(candidates)
            if candidates:
                scans_with_unresolved_reference.add(stamp_ns)
            reference_rejection_reason = prepared.get(
                "reference_rejection_reason"
            )
            for candidate in candidates:
                detection = candidate["detection"]
                frame_classifications.append(
                    {
                        "cluster_label": detection.cluster_label,
                        "detection_x_m": detection.x,
                        "detection_y_m": detection.y,
                        "detection_point_count": detection.point_count,
                        "measurement_time_offset_s": candidate[
                            "measurement_time_offset_s"
                        ],
                        "measurement_stamp_ns": candidate[
                            "measurement_stamp_ns"
                        ],
                        "point_count": int(
                            candidate["points_xy"].shape[0]
                        ),
                        "classification": "unresolved_reference",
                        "unresolved_reason": "reference_not_resolved",
                        "reference_rejection_reason": (
                            reference_rejection_reason
                        ),
                    }
                )
            if retain_frames:
                frame_reports.append(
                    {
                        "stamp_ns": stamp_ns,
                        "reference_resolved": False,
                        "reference_rejection_reason": (
                            reference_rejection_reason
                        ),
                        "target_detection_event": False,
                        "target_fragment_count": 0,
                        "oversegmentation_fragment_count": 0,
                        "definite_false_positive_count": 0,
                        "ambiguous_count": 0,
                        "unresolved_count": 0,
                        "unresolved_reference_count": len(candidates),
                        "classifications": frame_classifications,
                        "unresolved_candidates": len(candidates),
                    }
                )
            continue
        inside_count = 0
        target_bin = _signed_x_bin(target.x)
        target_bins[target_bin] += 1
        for candidate in candidates:
            detection = candidate["detection"]
            candidate_target = candidate.get("target")
            if candidate_target is None:
                classification_counts["unresolved_reference"] += 1
                scans_with_unresolved_reference.add(stamp_ns)
                if retain_frames:
                    frame_classifications.append(
                        {
                            "cluster_label": detection.cluster_label,
                            "detection_x_m": detection.x,
                            "detection_y_m": detection.y,
                            "detection_point_count": detection.point_count,
                            "measurement_time_offset_s": candidate[
                                "measurement_time_offset_s"
                            ],
                            "measurement_stamp_ns": candidate[
                                "measurement_stamp_ns"
                            ],
                            "point_count": int(
                                candidate["points_xy"].shape[0]
                            ),
                            "classification": "unresolved_reference",
                            "unresolved_reason": "reference_not_resolved",
                            "reference_rejection_reason": candidate.get(
                                "reference_rejection_reason"
                            ),
                        }
                    )
                continue
            classification = classify_cluster(
                candidate["points_xy"],
                candidate_target,
                footprint,
                epsilon_m,
                outside_classification,
            )
            label = str(classification["classification"])
            if label == "unresolved":
                classification["unresolved_reason"] = unresolved_reason
            classification_counts[label] += 1
            if label == "target_fragment":
                inside_count += 1
            elif label == "definite_false_positive":
                scans_with_fp.add(stamp_ns)
                bin_name = _signed_x_bin(candidate["detection"].x)
                fp_bins[bin_name] += 1
                fp_scan_bins[bin_name].add(stamp_ns)
            elif label == "unresolved":
                scans_with_unresolved.add(stamp_ns)
            else:
                scans_with_ambiguous.add(stamp_ns)
            if retain_frames:
                frame_classifications.append(
                    {
                        "cluster_label": detection.cluster_label,
                        "detection_x_m": detection.x,
                        "detection_y_m": detection.y,
                        "detection_point_count": detection.point_count,
                        "measurement_time_offset_s": candidate[
                            "measurement_time_offset_s"
                        ],
                        "measurement_stamp_ns": candidate[
                            "measurement_stamp_ns"
                        ],
                        "target_at_measurement": {
                            "x_m": candidate_target.x,
                            "y_m": candidate_target.y,
                            "yaw_rad": candidate_target.yaw,
                        },
                        **classification,
                    }
                )
        target_event = inside_count > 0
        tp_events += int(target_event)
        target_event_bins[target_bin] += int(target_event)
        oversegmentation_fragments += max(0, inside_count - 1)
        if retain_frames:
            reference_rejection_reasons = sorted(
                {
                    str(candidate["reference_rejection_reason"])
                    for candidate in candidates
                    if candidate.get("reference_rejection_reason") is not None
                }
            )
            frame_reports.append(
                {
                    "stamp_ns": stamp_ns,
                    "reference_resolved": not reference_rejection_reasons,
                    "reference_rejection_reason": (
                        reference_rejection_reasons[0]
                        if len(reference_rejection_reasons) == 1
                        else None
                    ),
                    "reference_rejection_reasons": (
                        reference_rejection_reasons
                    ),
                    "target": {
                        "x_m": target.x,
                        "y_m": target.y,
                        "yaw_rad": target.yaw,
                        "signed_x_bin_m": target_bin,
                    },
                    "target_at_header": {
                        "x_m": target.x,
                        "y_m": target.y,
                        "yaw_rad": target.yaw,
                        "signed_x_bin_m": target_bin,
                    },
                    "target_detection_event": target_event,
                    "target_fragment_count": inside_count,
                    "oversegmentation_fragment_count": max(
                        0, inside_count - 1
                    ),
                    "definite_false_positive_count": sum(
                        item["classification"]
                        == "definite_false_positive"
                        for item in frame_classifications
                    ),
                    "ambiguous_count": sum(
                        item["classification"] == "ambiguous"
                        for item in frame_classifications
                    ),
                    "unresolved_count": sum(
                        item["classification"] == "unresolved"
                        for item in frame_classifications
                    ),
                    "unresolved_reference_count": sum(
                        item["classification"] == "unresolved_reference"
                        for item in frame_classifications
                    ),
                    "classifications": frame_classifications,
                }
            )

    definite_fp = classification_counts["definite_false_positive"]
    ambiguous = classification_counts["ambiguous"]
    target_fragments = classification_counts["target_fragment"]
    unresolved = classification_counts["unresolved"]
    unresolved_reference = classification_counts["unresolved_reference"]
    semantic_fp_available = (
        outside_classification == "definite_false_positive"
    )
    return {
        "footprint": {
            "name": footprint.name,
            "vehicle_length_m": footprint.length_m,
            "vehicle_width_m": footprint.width_m,
            "longitudinal_inflation_m": (
                footprint.longitudinal_inflation_m
            ),
            "lateral_inflation_m": footprint.lateral_inflation_m,
            "reference_to_center_x_m": (
                footprint.reference_to_center_x_m
            ),
            "effective_length_m": 2.0 * footprint.half_length_m,
            "effective_width_m": 2.0 * footprint.half_width_m,
        },
        "classification_counts": {
            "target_fragments": target_fragments,
            "definite_false_positive": definite_fp,
            "ambiguous": ambiguous,
            "unresolved": unresolved,
            "unresolved_reference": unresolved_reference,
            "total": sum(classification_counts.values()),
        },
        "target_detection": {
            "events": tp_events,
            "event_rule": "at least one fully-inside target fragment",
            "at_most_one_event_per_output_frame": True,
            "oversegmentation_fragments": oversegmentation_fragments,
            "by_target_relative_x_bin_m": {
                bin_name: {
                    "eligible_frames": target_bins[bin_name],
                    "target_detection_events": target_event_bins[bin_name],
                    "event_rate": (
                        target_event_bins[bin_name] / target_bins[bin_name]
                        if target_bins[bin_name]
                        else None
                    ),
                }
                for bin_name in sorted(target_bins)
            },
        },
        "false_positive_proxy": {
            "semantic_false_positive_rate_available": semantic_fp_available,
            "unavailable_reason": (
                None
                if semantic_fp_available
                else "outside-id10 candidates are not exhaustively labeled"
            ),
            "definite_detection_count": (
                definite_fp if semantic_fp_available else None
            ),
            "normalization_denominator_all_output_frames": (
                all_output_frames
            ),
            "definite_detections_per_all_output_frame": (
                definite_fp / all_output_frames
                if semantic_fp_available and all_output_frames
                else None
            ),
            "scans_with_definite_false_positive": (
                len(scans_with_fp) if semantic_fp_available else None
            ),
            "scan_fraction_with_definite_false_positive": (
                len(scans_with_fp) / all_output_frames
                if semantic_fp_available and all_output_frames
                else None
            ),
            "ambiguous_detection_count": ambiguous,
            "scans_with_ambiguous": len(scans_with_ambiguous),
            "unresolved_detection_count": unresolved,
            "scans_with_unresolved": len(scans_with_unresolved),
            "unresolved_reason": unresolved_reason,
            "unresolved_reference_detection_count": unresolved_reference,
            "scans_with_unresolved_reference": len(
                scans_with_unresolved_reference
            ),
            "unresolved_reference_reason": "reference_not_resolved",
            "lower_bound_is_definite_only": (
                True if semantic_fp_available else None
            ),
            "upper_bound_definite_plus_ambiguous_per_frame": (
                (definite_fp + ambiguous) / all_output_frames
                if semantic_fp_available and all_output_frames
                else None
            ),
            "by_detection_relative_x_bin_m": {
                bin_name: {
                    "definite_false_positive_detections": fp_bins[bin_name],
                    "detections_per_all_output_frame": (
                        fp_bins[bin_name] / all_output_frames
                        if all_output_frames
                        else None
                    ),
                    "scans_with_definite_false_positive": len(
                        fp_scan_bins[bin_name]
                    ),
                    "scan_fraction": (
                        len(fp_scan_bins[bin_name]) / all_output_frames
                        if all_output_frames
                        else None
                    ),
                }
                for bin_name in sorted(fp_bins)
            },
        },
        "frames": frame_reports if retain_frames else None,
    }


def audit_false_positive_proxy(
    result: ResultCapture,
    reference: ReferenceCapture,
    config: ProxyConfig,
    source_bindings: Mapping[str, Mapping[str, Any]],
    *,
    result_identity: Mapping[str, Any] | None = None,
    reference_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_config(config)
    failures: list[str] = []
    closed_world = (
        config.assume_single_opponent_no_other_on_track_obstacle
    )
    outside_classification = (
        "definite_false_positive" if closed_world else "unresolved"
    )
    unresolved_reason = None
    if not closed_world:
        unresolved_reason = (
            "known_untracked_observation_vehicle_present"
            if config.known_untracked_observation_vehicle_present
            else "scene_not_exhaustively_labeled"
        )
    source_checks = _source_checks(source_bindings, failures)
    result_integrity, detections_by_stamp, clusters_by_stamp = (
        _result_integrity(result, failures)
    )
    reference_integrity, target_samples, ego_samples = _reference_integrity(
        reference, config, failures
    )

    target_samples = tuple(sorted(target_samples, key=lambda item: item.stamp_ns))
    ego_samples = tuple(sorted(ego_samples, key=lambda item: item.stamp_ns))
    prepared_frames = []
    join_failures: Counter[str] = Counter()
    reference_resolution_failures: Counter[str] = Counter()
    resolved_frames = 0
    resolved_detections = 0
    measurement_target_extended_gate_uses = 0
    total_candidates = 0
    for detection_frame in result.detection_frames:
        cluster_frame = clusters_by_stamp.get(detection_frame.stamp_ns)
        if cluster_frame is None:
            join_failures["missing_cluster_frame"] += 1
            prepared_frames.append(
                {
                    "stamp_ns": detection_frame.stamp_ns,
                    "target": None,
                    "candidates": [],
                }
            )
            continue
        labels = [
            detection.cluster_label
            for detection in detection_frame.detections
        ]
        if len(labels) != len(set(labels)):
            join_failures["duplicate_detection_cluster_label"] += 1
        candidate_inputs = []
        for detection in detection_frame.detections:
            points = cluster_frame.clusters_xy.get(detection.cluster_label)
            if points is None:
                join_failures["missing_cluster_label"] += 1
                continue
            if int(points.shape[0]) != detection.point_count:
                join_failures["point_count_mismatch"] += 1
                continue
            candidate_inputs.append(
                {"detection": detection, "points_xy": points}
            )
        total_candidates += len(detection_frame.detections)
        target_interp = interpolate_with_side_gate(
            target_samples,
            detection_frame.stamp_ns,
            config.target_maximum_side_gap_s,
        )
        ego_interp = interpolate_with_side_gate(
            ego_samples,
            detection_frame.stamp_ns,
            config.ego_maximum_side_gap_s,
        )
        target_reference = None
        reference_rejection_reason = None
        if target_interp.pose is None:
            reference_rejection_reason = f"target_{target_interp.reason}"
        elif ego_interp.pose is None:
            reference_rejection_reason = f"ego_{ego_interp.reason}"
        if reference_rejection_reason is not None:
            reference_resolution_failures[
                reference_rejection_reason
            ] += 1
        if target_interp.pose is not None and ego_interp.pose is not None:
            target_reference = target_cg_in_base(
                ego_interp.pose,
                target_interp.pose,
                config.ego_rear_to_cg_x_m,
            )
        candidates = []
        for candidate in candidate_inputs:
            detection = candidate["detection"]
            measurement_stamp_ns, measurement_time_offset_s = (
                _detection_capture_stamp_ns(
                    detection_frame.stamp_ns,
                    detection,
                    result.temporal_contract,
                )
            )
            candidate_target = None
            candidate_rejection_reason = reference_rejection_reason
            target_measurement_interp = target_interp
            if (
                candidate_rejection_reason is None
                and result.temporal_contract
                == SCAN_END_TEMPORAL_CONTRACT
            ):
                target_measurement_interp = interpolate_with_side_gate(
                    target_samples,
                    measurement_stamp_ns,
                    config.measurement_target_maximum_side_gap_s,
                )
                if target_measurement_interp.pose is None:
                    candidate_rejection_reason = (
                        "measurement_target_"
                        f"{target_measurement_interp.reason}"
                    )
                    reference_resolution_failures[
                        candidate_rejection_reason
                    ] += 1
                else:
                    before_gap_s = target_measurement_interp.before_gap_s
                    after_gap_s = target_measurement_interp.after_gap_s
                    measurement_target_extended_gate_uses += int(
                        before_gap_s is not None
                        and after_gap_s is not None
                        and (
                            before_gap_s
                            > config.target_maximum_side_gap_s
                            or after_gap_s
                            > config.target_maximum_side_gap_s
                        )
                    )
            if (
                candidate_rejection_reason is None
                and ego_interp.pose is not None
                and target_measurement_interp.pose is not None
            ):
                # Stage-A deskewed points and Stage-B detections are expressed
                # in the scan-header base frame.  Sample the moving target at
                # capture time, but retain ego(header) for that common frame.
                candidate_target = target_cg_in_base(
                    ego_interp.pose,
                    target_measurement_interp.pose,
                    config.ego_rear_to_cg_x_m,
                )
                resolved_detections += 1
            candidates.append(
                {
                    **candidate,
                    "target": candidate_target,
                    "measurement_time_offset_s": (
                        measurement_time_offset_s
                    ),
                    "measurement_stamp_ns": measurement_stamp_ns,
                    "reference_rejection_reason": (
                        candidate_rejection_reason
                    ),
                }
            )
        frame_reference_resolved = (
            reference_rejection_reason is None
            and all(
                candidate["reference_rejection_reason"] is None
                for candidate in candidates
            )
        )
        resolved_frames += int(frame_reference_resolved)
        prepared_frames.append(
            {
                "stamp_ns": detection_frame.stamp_ns,
                "target": target_reference,
                "candidates": candidates,
                "reference_rejection_reason": (
                    reference_rejection_reason
                ),
            }
        )

    for code, count in join_failures.items():
        _add_failure(failures, count > 0, f"frame_join:{code}")
    if closed_world:
        for code, count in reference_resolution_failures.items():
            _add_failure(
                failures,
                count > 0,
                f"reference_resolution:{code}",
            )
        _add_failure(
            failures,
            resolved_frames != len(result.detection_frames),
            "reference_not_resolved_for_every_output_frame",
        )

    footprints = _footprints(config)
    variants = {
        footprint.name: _variant_summary(
            footprint,
            prepared_frames,
            len(result.detection_frames),
            config.boundary_epsilon_m,
            outside_classification,
            unresolved_reason,
            retain_frames=footprint.name == "nominal",
        )
        for footprint in footprints
    }
    nominal = variants["nominal"]
    nominal_total = nominal["classification_counts"]["total"]
    _add_failure(
        failures,
        nominal_total != total_candidates,
        "classification_partition_not_complete",
    )
    if closed_world:
        _add_failure(
            failures,
            nominal["classification_counts"]["unresolved_reference"] != 0,
            "classification_has_unresolved_reference_candidates",
        )

    nominal_counts = nominal["classification_counts"]
    sensitivity = {}
    for name, report in variants.items():
        counts = report["classification_counts"]
        sensitivity[name] = {
            "footprint": report["footprint"],
            "classification_counts": counts,
            "delta_vs_nominal": {
                key: counts[key] - nominal_counts[key]
                for key in (
                    "target_fragments",
                    "definite_false_positive",
                    "ambiguous",
                    "unresolved",
                )
            },
            "definite_detections_per_all_output_frame": report[
                "false_positive_proxy"
            ]["definite_detections_per_all_output_frame"],
            "target_detection_events": report["target_detection"]["events"],
        }

    failures = sorted(failures)
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": not failures,
        "failures": failures,
        "verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
        "does_not_authorize_stage_b_commit": True,
        "does_not_establish_section_v_reproduction": True,
        "contract": {
            "paper_comparison": (
                "Figure-11-comparable conditional proxy, not exact "
                "paper-labeler reproduction"
            ),
            "reference": (
                "transponder-derived id=10 target-CG planar pose; not "
                "independent semantic ground truth"
            ),
            "assumption": (
                "closed-world single-opponent labeling is optional and "
                "never inferred from telemetry cardinality"
            ),
            "classification_partition": [
                "target_fragment",
                "definite_false_positive",
                "ambiguous",
                "unresolved",
                "unresolved_reference",
            ],
            "target_event_rule": (
                "at most one event per frame; additional fully-inside "
                "clusters are over-segmentation"
            ),
            "false_positive_denominator": "all Stage-B output frames",
            "recording_boundary_array_contract": {
                "purpose": "bounded converter-buffer recording artifact",
                "maximum_count": MAXIMUM_RECORDING_BOUNDARY_ARRAYS,
                "maximum_time_gap_s": (
                    MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S
                ),
                "vehicle_or_detection_count_prior": False,
            },
            "temporal_contract": result.temporal_contract,
            "frame_header_reference": (
                "scan_end"
                if result.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
                else "legacy_header_time"
            ),
            "ground_truth_alignment": "per_detection_capture_time",
            "capture_time_definition": (
                "header_stamp_plus_measurement_time_offset_s"
                if result.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
                else "header_stamp"
            ),
            "coordinate_frame_alignment": (
                "target(capture_time) expressed in ego(header) base frame"
            ),
            "online_classifier_changed": False,
            "minimum_return_gate_added": False,
            "height_gate_added": False,
            "pcd_distance_gate_added": False,
        },
        "configuration": {
            "target_id": config.target_id,
            "expected_source": config.expected_source,
            "assume_single_opponent_no_other_on_track_obstacle": (
                config.assume_single_opponent_no_other_on_track_obstacle
            ),
            "known_untracked_observation_vehicle_present": (
                config.known_untracked_observation_vehicle_present
            ),
            "outside_id10_classification": outside_classification,
            "unresolved_reason": unresolved_reason,
            "ego_rear_to_cg_x_m": config.ego_rear_to_cg_x_m,
            "target_reference_to_footprint_center_x_m": (
                config.target_reference_to_footprint_center_x_m
            ),
            "vehicle_length_m": config.vehicle_length_m,
            "vehicle_width_m": config.vehicle_width_m,
            "longitudinal_inflation_m": (
                config.longitudinal_inflation_m
            ),
            "lateral_inflation_m": config.lateral_inflation_m,
            "sensitivity_inflation_delta_m": (
                config.sensitivity_inflation_delta_m
            ),
            "target_maximum_side_gap_s": (
                config.target_maximum_side_gap_s
            ),
            "measurement_target_maximum_side_gap_s": (
                config.measurement_target_maximum_side_gap_s
            ),
            "ego_maximum_side_gap_s": (
                config.ego_maximum_side_gap_s
            ),
            "boundary_epsilon_m": config.boundary_epsilon_m,
            "planar_only": True,
        },
        "inputs": {
            "stage_b_result_bag": dict(result_identity or {}),
            "raw_reference_bag": dict(reference_identity or {}),
        },
        "source_binding": {
            "files": {
                name: dict(binding)
                for name, binding in sorted(source_bindings.items())
            },
            "checks": source_checks,
            "all_verified": all(
                item["passed"] for item in source_checks.values()
            ),
        },
        "result_integrity": {
            **result_integrity,
            "candidate_detections": total_candidates,
            "resolved_reference_detections": resolved_detections,
            "measurement_target_extended_gate_uses": (
                measurement_target_extended_gate_uses
            ),
            "resolved_reference_frames": resolved_frames,
            "reference_resolution_fraction": (
                resolved_frames / len(result.detection_frames)
                if result.detection_frames
                else None
            ),
            "join_failure_counts": _counter_json(join_failures),
            "reference_resolution_failure_counts": _counter_json(
                reference_resolution_failures
            ),
        },
        "reference_integrity": reference_integrity,
        "nominal": nominal,
        "sensitivity": sensitivity,
        "limitations": [
            (
                "Laguna can contain an untracked Tesla Cybertruck observation "
                "vehicle, so candidates outside id=10 remain unresolved in "
                "the open-world formal mode."
            ),
            (
                "The paper's single-opponent/no-other-obstacle premise is "
                "available only as an explicit closed-world sensitivity "
                "mode; telemetry cardinality never proves the physical scene."
            ),
            (
                "The synchronized transponder pose is not point-level "
                "semantic ground truth."
            ),
            (
                "Frames without a side-gated target/ego reference remain in "
                "S_all and every candidate on them is classified as "
                "unresolved_reference; this is not a semantic false-positive "
                "label."
            ),
            (
                "Under scan-end-offset-v1 each moving-target reference is "
                "sampled at that detection's capture time; ego remains at "
                "the scan header because the deskewed points are expressed "
                "in that common base frame."
            ),
            (
                "Intersecting clusters remain ambiguous and are excluded "
                "from the definite-FP lower bound."
            ),
            (
                "The paper does not fully specify its Section-V detection "
                "association implementation, so this is comparable, not "
                "claimed identical."
            ),
        ],
    }


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be non-negative and finite"
        )
    return parsed


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-result-bag", type=Path, required=True)
    parser.add_argument("--raw-reference-bag", type=Path, required=True)
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="accepted canonical manifest for --stage-b-result-bag",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--temporal-contract",
        choices=TEMPORAL_CONTRACTS,
        default=LEGACY_TEMPORAL_CONTRACT,
        help=(
            "legacy 80-byte header-time detections or strict 84-byte "
            "scan-end detections with per-detection capture-time offsets"
        ),
    )
    parser.add_argument("--target-id", type=int, default=10)
    parser.add_argument(
        "--assume-single-opponent-no-other-on-track-obstacle",
        action="store_true",
        help=(
            "explicitly adopt the paper's closed-world conditional premise; "
            "the formal default leaves outside-id10 candidates unresolved"
        ),
    )
    parser.add_argument(
        "--known-untracked-observation-vehicle-present",
        action="store_true",
        help=(
            "declare that an untracked observation vehicle such as the "
            "Laguna Tesla Cybertruck may be visible; outside-id10 candidates "
            "are labeled unresolved"
        ),
    )
    parser.add_argument(
        "--ego-rear-to-cg-x-m", type=float, default=1.248
    )
    parser.add_argument(
        "--target-reference-to-footprint-center-x-m",
        type=float,
        default=0.0,
        help=(
            "longitudinal offset from the resolved target CG to the proxy "
            "footprint center; default 0 because target_cg_in_base already "
            "returns target CG"
        ),
    )
    parser.add_argument(
        "--vehicle-length-m", type=_positive_float, default=4.8666334
    )
    parser.add_argument(
        "--vehicle-width-m", type=_positive_float, default=2.0241857
    )
    parser.add_argument(
        "--longitudinal-inflation-m",
        type=_non_negative_float,
        default=1.0,
    )
    parser.add_argument(
        "--lateral-inflation-m",
        type=_non_negative_float,
        default=0.75,
    )
    parser.add_argument(
        "--sensitivity-inflation-delta-m",
        type=_positive_float,
        default=0.5,
    )
    parser.add_argument(
        "--target-maximum-side-gap-s",
        type=_positive_float,
        default=0.25,
    )
    parser.add_argument(
        "--measurement-target-maximum-side-gap-s",
        type=_positive_float,
        default=0.40,
        help=(
            "per-side id=10 interpolation gate at each detection capture "
            "time under scan-end-offset-v1"
        ),
    )
    parser.add_argument(
        "--ego-maximum-side-gap-s",
        type=_positive_float,
        default=0.020,
    )
    parser.add_argument(
        "--boundary-epsilon-m",
        type=_non_negative_float,
        default=1.0e-6,
    )
    return parser


def _error_report(error: Exception) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": False,
        "failures": ["audit_input_error"],
        "error": str(error),
        "verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
        "does_not_authorize_stage_b_commit": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        config = ProxyConfig(
            target_id=arguments.target_id,
            assume_single_opponent_no_other_on_track_obstacle=(
                arguments.assume_single_opponent_no_other_on_track_obstacle
            ),
            known_untracked_observation_vehicle_present=(
                arguments.known_untracked_observation_vehicle_present
            ),
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            target_reference_to_footprint_center_x_m=(
                arguments.target_reference_to_footprint_center_x_m
            ),
            vehicle_length_m=arguments.vehicle_length_m,
            vehicle_width_m=arguments.vehicle_width_m,
            longitudinal_inflation_m=(
                arguments.longitudinal_inflation_m
            ),
            lateral_inflation_m=arguments.lateral_inflation_m,
            sensitivity_inflation_delta_m=(
                arguments.sensitivity_inflation_delta_m
            ),
            target_maximum_side_gap_s=(
                arguments.target_maximum_side_gap_s
            ),
            measurement_target_maximum_side_gap_s=(
                arguments.measurement_target_maximum_side_gap_s
            ),
            ego_maximum_side_gap_s=arguments.ego_maximum_side_gap_s,
            boundary_epsilon_m=arguments.boundary_epsilon_m,
        )
        result = read_result_capture(
            arguments.stage_b_result_bag,
            arguments.temporal_contract,
        )
        if not result.detection_frames:
            raise RuntimeError("Stage-B result bag has no output frames")
        reference_stamps = [
            frame.stamp_ns for frame in result.detection_frames
        ]
        reference_stamps.extend(
            _detection_capture_stamp_ns(
                frame.stamp_ns,
                detection,
                result.temporal_contract,
            )[0]
            for frame in result.detection_frames
            for detection in frame.detections
        )
        reference = read_reference_capture(
            arguments.raw_reference_bag,
            min(reference_stamps),
            max(reference_stamps),
        )
        report = audit_false_positive_proxy(
            result,
            reference,
            config,
            live_source_bindings(),
            result_identity=artifact_identity(
                arguments.stage_b_result_bag
            ),
            reference_identity=artifact_identity(
                arguments.raw_reference_bag
            ),
        )
        report["result_binding"] = load_canonical_result_binding(
            arguments.result_manifest,
            result_bag=arguments.stage_b_result_bag,
            semantic_stamps=[
                frame.stamp_ns for frame in result.detection_frames
            ],
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        report = _error_report(error)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output.resolve()),
                "accepted": report["accepted"],
                "failures": report["failures"],
                "verdict_scope": report.get("verdict_scope"),
            },
            sort_keys=True,
        )
    )
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
