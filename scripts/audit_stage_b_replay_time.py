#!/usr/bin/env python3
"""Fail-closed audit of Stage-B ROS-time slow and loop replay behavior.

The audit consumes two small, purpose-recorded ROS 2 bags:

* a slow replay proving that pending-cloud timeouts use ROS time rather than
  wall time; and
* a loop replay proving that every backward ``/clock`` jump starts one new
  temporal epoch, after which track paths are accepted again and processed
  outputs resume.

The bags are intentionally audited together.  The final slow-replay
diagnostic counters are the baseline for the loop replay, including the
backward jump at the boundary between the two recordings.  Every Stage-A
diagnostic must have a one-to-one Stage-B detection/latency/diagnostic output
bundle with the same semantic header stamp.

This audit is specific to the current lossless epoch-reset contract:
``pending_clouds_discarded_on_epoch_reset`` must remain zero and
``pending_clouds_finalized_on_epoch_reset`` must be present.  Older artifacts
that predate that field are rejected instead of being silently interpreted as
evidence for the new implementation.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = 1
ARTIFACT_KIND = "stage_b_replay_time_audit"

CLOCK_TOPIC = "/clock"
STAGE_A_DIAGNOSTICS_TOPIC = (
    "/lidar_detection/segmentation_diagnostics"
)
CLUSTER_INPUT_TOPIC = (
    "/lidar_detection/clustered_non_ground_points"
)
DETECTIONS_TOPIC = "/lidar_detection/vehicle_detections"
MARKERS_TOPIC = "/lidar_detection/vehicle_detection_markers"
MAP_POSES_TOPIC = (
    "/lidar_detection/vehicle_detection_map_poses"
)
LATENCY_TOPIC = "/lidar_detection/vehicle_detection_latency_ms"
TOTAL_LATENCY_TOPIC = (
    "/lidar_detection/vehicle_detection_total_latency_ms"
)
STAGE_B_DIAGNOSTICS_TOPIC = (
    "/lidar_detection/vehicle_detection_diagnostics"
)

REQUIRED_TOPIC_TYPES = {
    CLOCK_TOPIC: "rosgraph_msgs/msg/Clock",
    STAGE_A_DIAGNOSTICS_TOPIC: (
        "diagnostic_msgs/msg/DiagnosticArray"
    ),
    DETECTIONS_TOPIC: "sensor_msgs/msg/PointCloud2",
    LATENCY_TOPIC: "std_msgs/msg/Float64",
    TOTAL_LATENCY_TOPIC: "std_msgs/msg/Float64",
    STAGE_B_DIAGNOSTICS_TOPIC: (
        "diagnostic_msgs/msg/DiagnosticArray"
    ),
}

LOOP_ONLY_REQUIRED_TOPIC_TYPES = {
    CLUSTER_INPUT_TOPIC: "sensor_msgs/msg/PointCloud2",
    MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
    MAP_POSES_TOPIC: "geometry_msgs/msg/PoseArray",
}

RECOGNIZED_TOPIC_TYPES = {
    **REQUIRED_TOPIC_TYPES,
    **LOOP_ONLY_REQUIRED_TOPIC_TYPES,
}

STAGE_B_OUTPUT_SEQUENCE = (
    DETECTIONS_TOPIC,
    LATENCY_TOPIC,
    TOTAL_LATENCY_TOPIC,
    STAGE_B_DIAGNOSTICS_TOPIC,
)

STAGE_A_STATUS_NAME = "lidar_detection/point_cloud_segmentation"
STAGE_A_HARDWARE_ID = "laguna_av24_perception_ws_three_lidar"
STAGE_B_STATUS_NAME = "lidar_detection/vehicle_detection"
STAGE_B_HARDWARE_ID = "laguna_av24_three_lidar_2d"
EXPECTED_FRAME_ID = "base_link"

NONNEGATIVE_COUNTER_FIELDS = (
    "input_clouds",
    "output_frames",
    "processed_frames",
    "no_pose_frames",
    "frame_errors",
    "processing_errors",
    "odometry_frame_errors",
    "pending_cloud_depth",
    "maximum_pending_cloud_depth",
    "odometry_wait_timeouts",
    "pending_cloud_overflows",
    "ros_time_epoch_resets",
    "pending_clouds_discarded_on_epoch_reset",
    "pending_clouds_finalized_on_epoch_reset",
    "path_messages",
    "path_models_accepted",
    "path_models_rejected",
    "active_path_stamp_ns",
)

MONOTONIC_COUNTER_FIELDS = (
    "input_clouds",
    "output_frames",
    "processed_frames",
    "no_pose_frames",
    "frame_errors",
    "processing_errors",
    "odometry_frame_errors",
    "maximum_pending_cloud_depth",
    "odometry_wait_timeouts",
    "pending_cloud_overflows",
    "ros_time_epoch_resets",
    "pending_clouds_discarded_on_epoch_reset",
    "pending_clouds_finalized_on_epoch_reset",
    "path_messages",
    "path_models_accepted",
    "path_models_rejected",
)

ZERO_SAFETY_COUNTER_FIELDS = (
    "no_pose_frames",
    "frame_errors",
    "processing_errors",
    "odometry_frame_errors",
    "odometry_wait_timeouts",
    "pending_cloud_overflows",
    "pending_clouds_discarded_on_epoch_reset",
)

FLOAT_FIELDS = (
    "latency_ms",
    "odometry_wait_ms",
    "total_latency_ms",
)

SOURCE_NODE_ANCHORS = {
    "backward_only_epoch_classification": (
        "ReplayTimeObservation::kBackwardJump"
    ),
    "pending_cloud_finalization_counter": (
        "pending_clouds_finalized_on_epoch_reset"
    ),
    "discard_counter_is_exposed": (
        "pending_clouds_discarded_on_epoch_reset"
    ),
    "epoch_cleanup_is_published": "publish_epoch_reset_cleanup();",
    "timeout_clock_is_ros_time": (
        'add_value(status, "pending_timeout_clock", "ROS_TIME")'
    ),
}

EPOCH_GUARD_ANCHORS = {
    "strict_backward_comparison": (
        "const bool backward = ros_time_ns < *last_ros_time_ns_;"
    ),
    "large_forward_is_not_a_reset": (
        "return backward ? ReplayTimeObservation::kBackwardJump"
    ),
}

UNSIGNED_INTEGER_RE = re.compile(r"(?:0|[1-9][0-9]*)\Z")


class AuditInputError(RuntimeError):
    """Raised when a bag cannot be parsed into the required schema."""


@dataclass(frozen=True)
class ClockSample:
    record_time_ns: int
    ros_time_ns: int


@dataclass(frozen=True)
class HeaderSample:
    record_time_ns: int
    stamp_ns: int
    frame_id: str
    point_count: int | None = None


@dataclass(frozen=True)
class ScalarSample:
    record_time_ns: int
    value: float


@dataclass(frozen=True)
class MarkerArraySample:
    record_time_ns: int
    marker_count: int
    header_stamps_ns: tuple[int, ...]
    frame_ids: tuple[str, ...]
    actions: tuple[int, ...]

    @property
    def deleteall_only(self) -> bool:
        return self.marker_count == 1 and self.actions == (3,)

    @property
    def common_stamp_ns(self) -> int | None:
        unique = set(self.header_stamps_ns)
        return next(iter(unique)) if len(unique) == 1 else None


@dataclass(frozen=True)
class PoseArraySample:
    record_time_ns: int
    stamp_ns: int
    frame_id: str
    pose_count: int


@dataclass(frozen=True)
class DiagnosticSample:
    record_time_ns: int
    stamp_ns: int
    frame_id: str
    status_name: str
    hardware_id: str
    level: int
    message: str
    values: Mapping[str, str]


@dataclass(frozen=True)
class ReplayCapture:
    """Normalized, dependency-free representation of one replay bag."""

    path: str
    identity: Mapping[str, Any]
    topic_types: Mapping[str, str]
    topic_counts: Mapping[str, int]
    output_event_topics: tuple[str, ...]
    clocks: tuple[ClockSample, ...]
    stage_a_diagnostics: tuple[DiagnosticSample, ...]
    detections: tuple[HeaderSample, ...]
    latencies: tuple[ScalarSample, ...]
    total_latencies: tuple[ScalarSample, ...]
    stage_b_diagnostics: tuple[DiagnosticSample, ...]
    cluster_inputs: tuple[HeaderSample, ...] = ()
    marker_arrays: tuple[MarkerArraySample, ...] = ()
    map_pose_arrays: tuple[PoseArraySample, ...] = ()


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


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise AuditInputError(f"not a regular file: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def directory_identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_dir():
        raise AuditInputError(f"not a bag directory: {resolved}")
    files = sorted(
        (candidate for candidate in resolved.iterdir() if candidate.is_file()),
        key=lambda candidate: candidate.name,
    )
    if not files:
        raise AuditInputError(f"bag directory has no files: {resolved}")
    identities = []
    aggregate = hashlib.sha256()
    for candidate in files:
        identity = file_identity(candidate)
        relative = candidate.relative_to(resolved).as_posix()
        identity["relative_path"] = relative
        identities.append(identity)
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(identity["size_bytes"]).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(identity["sha256"].encode("ascii"))
        aggregate.update(b"\n")
    metadata_count = sum(
        item["relative_path"] == "metadata.yaml" for item in identities
    )
    mcap_count = sum(
        str(item["relative_path"]).endswith(".mcap")
        for item in identities
    )
    if metadata_count != 1:
        raise AuditInputError(
            f"expected exactly one metadata.yaml in {resolved}"
        )
    if mcap_count < 1:
        raise AuditInputError(f"no MCAP file in {resolved}")
    return {
        "path": str(resolved),
        "files": identities,
        "aggregate_sha256": aggregate.hexdigest(),
    }


def source_binding(path: Path, anchors: Mapping[str, str]) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    payload = resolved.read_bytes()
    text = payload.decode("utf-8")
    checks = {
        name: needle in text for name, needle in sorted(anchors.items())
    }
    return {
        "path": str(resolved),
        "size_bytes": len(payload),
        "sha256": sha256_bytes(payload),
        "anchor_checks": checks,
        "all_anchor_checks_passed": all(checks.values()),
    }


def stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _diagnostic_sample(
    message: Any, record_time_ns: int, topic: str
) -> DiagnosticSample:
    if len(message.status) != 1:
        raise AuditInputError(
            f"{topic} record {record_time_ns} has "
            f"{len(message.status)} statuses, expected exactly one"
        )
    status = message.status[0]
    values: dict[str, str] = {}
    for item in status.values:
        key = str(item.key)
        if key in values:
            raise AuditInputError(
                f"{topic} record {record_time_ns} has duplicate key {key!r}"
            )
        values[key] = str(item.value)
    level = status.level
    if isinstance(level, bytes):
        if len(level) != 1:
            raise AuditInputError(
                f"{topic} record {record_time_ns} has invalid level bytes"
            )
        level = level[0]
    return DiagnosticSample(
        record_time_ns=int(record_time_ns),
        stamp_ns=stamp_ns(message.header.stamp),
        frame_id=str(message.header.frame_id),
        status_name=str(status.name),
        hardware_id=str(status.hardware_id),
        level=int(level),
        message=str(status.message),
        values=values,
    )


def read_replay_bag(path: Path) -> ReplayCapture:
    """Deserialize the core topics and loop-only visualization evidence."""

    identity = directory_identity(path)
    resolved = Path(str(identity["path"]))
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise AuditInputError(
            "ROS 2 Python modules are unavailable; source Jazzy first"
        ) from error

    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(
            rosbag2_py.StorageOptions(
                uri=str(resolved), storage_id="mcap"
            ),
            rosbag2_py.ConverterOptions("", ""),
        )
    except Exception as error:
        raise AuditInputError(
            f"unable to open replay bag {resolved}: {error}"
        ) from error

    topic_types: dict[str, str] = {}
    for item in reader.get_all_topics_and_types():
        if item.name in topic_types:
            raise AuditInputError(
                f"duplicate topic metadata for {item.name!r}"
            )
        topic_types[str(item.name)] = str(item.type)

    message_classes: dict[str, Any] = {}
    for topic, expected_type in RECOGNIZED_TOPIC_TYPES.items():
        if topic_types.get(topic) == expected_type:
            message_classes[topic] = get_message(expected_type)

    counts: Counter[str] = Counter()
    output_events: list[str] = []
    clocks: list[ClockSample] = []
    stage_a: list[DiagnosticSample] = []
    cluster_inputs: list[HeaderSample] = []
    detections: list[HeaderSample] = []
    marker_arrays: list[MarkerArraySample] = []
    map_pose_arrays: list[PoseArraySample] = []
    latencies: list[ScalarSample] = []
    total_latencies: list[ScalarSample] = []
    stage_b: list[DiagnosticSample] = []

    while reader.has_next():
        try:
            topic, payload, record_time_ns = reader.read_next()
        except Exception as error:
            raise AuditInputError(
                f"unable to read replay bag {resolved}: {error}"
            ) from error
        topic = str(topic)
        record_time_ns = int(record_time_ns)
        counts[topic] += 1
        if topic not in message_classes:
            continue
        try:
            message = deserialize_message(payload, message_classes[topic])
        except Exception as error:
            raise AuditInputError(
                f"unable to deserialize {topic} at {record_time_ns}: {error}"
            ) from error

        if topic == CLOCK_TOPIC:
            clocks.append(
                ClockSample(
                    record_time_ns=record_time_ns,
                    ros_time_ns=stamp_ns(message.clock),
                )
            )
        elif topic == STAGE_A_DIAGNOSTICS_TOPIC:
            stage_a.append(
                _diagnostic_sample(message, record_time_ns, topic)
            )
        elif topic == CLUSTER_INPUT_TOPIC:
            cluster_inputs.append(
                HeaderSample(
                    record_time_ns=record_time_ns,
                    stamp_ns=stamp_ns(message.header.stamp),
                    frame_id=str(message.header.frame_id),
                    point_count=int(message.width) * int(message.height),
                )
            )
        elif topic == DETECTIONS_TOPIC:
            output_events.append(topic)
            detections.append(
                HeaderSample(
                    record_time_ns=record_time_ns,
                    stamp_ns=stamp_ns(message.header.stamp),
                    frame_id=str(message.header.frame_id),
                    point_count=int(message.width) * int(message.height),
                )
            )
        elif topic == MARKERS_TOPIC:
            marker_arrays.append(
                MarkerArraySample(
                    record_time_ns=record_time_ns,
                    marker_count=len(message.markers),
                    header_stamps_ns=tuple(
                        stamp_ns(marker.header.stamp)
                        for marker in message.markers
                    ),
                    frame_ids=tuple(
                        str(marker.header.frame_id)
                        for marker in message.markers
                    ),
                    actions=tuple(
                        int(marker.action)
                        for marker in message.markers
                    ),
                )
            )
        elif topic == MAP_POSES_TOPIC:
            map_pose_arrays.append(
                PoseArraySample(
                    record_time_ns=record_time_ns,
                    stamp_ns=stamp_ns(message.header.stamp),
                    frame_id=str(message.header.frame_id),
                    pose_count=len(message.poses),
                )
            )
        elif topic == LATENCY_TOPIC:
            output_events.append(topic)
            latencies.append(
                ScalarSample(record_time_ns, float(message.data))
            )
        elif topic == TOTAL_LATENCY_TOPIC:
            output_events.append(topic)
            total_latencies.append(
                ScalarSample(record_time_ns, float(message.data))
            )
        elif topic == STAGE_B_DIAGNOSTICS_TOPIC:
            output_events.append(topic)
            stage_b.append(
                _diagnostic_sample(message, record_time_ns, topic)
            )

    return ReplayCapture(
        path=str(resolved),
        identity=identity,
        topic_types=topic_types,
        topic_counts=dict(counts),
        output_event_topics=tuple(output_events),
        clocks=tuple(clocks),
        stage_a_diagnostics=tuple(stage_a),
        detections=tuple(detections),
        latencies=tuple(latencies),
        total_latencies=tuple(total_latencies),
        stage_b_diagnostics=tuple(stage_b),
        cluster_inputs=tuple(cluster_inputs),
        marker_arrays=tuple(marker_arrays),
        map_pose_arrays=tuple(map_pose_arrays),
    )


def _counter(
    diagnostic: DiagnosticSample,
    key: str,
    failures: FailureBook,
    context: str,
) -> int | None:
    value = diagnostic.values.get(key)
    if value is None:
        failures.add("missing_stage_b_field", f"{context} key={key}")
        return None
    if UNSIGNED_INTEGER_RE.fullmatch(value) is None:
        failures.add(
            "invalid_stage_b_counter",
            f"{context} key={key} value={value!r}",
        )
        return None
    return int(value)


def _stage_a_counter(
    diagnostic: DiagnosticSample,
    key: str,
    failures: FailureBook,
    context: str,
) -> int | None:
    value = diagnostic.values.get(key)
    if value is None:
        failures.add("missing_stage_a_field", f"{context} key={key}")
        return None
    if UNSIGNED_INTEGER_RE.fullmatch(value) is None:
        failures.add(
            "invalid_stage_a_counter",
            f"{context} key={key} value={value!r}",
        )
        return None
    return int(value)


def _finite_float(
    diagnostic: DiagnosticSample,
    key: str,
    failures: FailureBook,
    context: str,
) -> float | None:
    value = diagnostic.values.get(key)
    if value is None:
        failures.add("missing_stage_b_field", f"{context} key={key}")
        return None
    try:
        parsed = float(value)
    except ValueError:
        failures.add(
            "invalid_stage_b_float",
            f"{context} key={key} value={value!r}",
        )
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        failures.add(
            "invalid_stage_b_float",
            f"{context} key={key} value={value!r}",
        )
        return None
    return parsed


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(value)]
    if not finite:
        return {
            "n": 0,
            "minimum": None,
            "mean": None,
            "maximum": None,
        }
    return {
        "n": len(finite),
        "minimum": min(finite),
        "mean": sum(finite) / len(finite),
        "maximum": max(finite),
    }


def backward_jump_indices(
    clocks: Sequence[ClockSample],
) -> list[int]:
    return [
        index
        for index in range(1, len(clocks))
        if clocks[index].ros_time_ns < clocks[index - 1].ros_time_ns
    ]


def _clock_report(clocks: Sequence[ClockSample]) -> dict[str, Any]:
    jumps = backward_jump_indices(clocks)
    backward = [
        {
            "sample_index": index,
            "record_time_ns": clocks[index].record_time_ns,
            "previous_ros_time_ns": clocks[index - 1].ros_time_ns,
            "current_ros_time_ns": clocks[index].ros_time_ns,
            "jump_ns": (
                clocks[index].ros_time_ns
                - clocks[index - 1].ros_time_ns
            ),
        }
        for index in jumps
    ]
    if len(clocks) >= 2:
        record_elapsed_s = (
            clocks[-1].record_time_ns - clocks[0].record_time_ns
        ) / 1.0e9
        ros_elapsed_s = (
            clocks[-1].ros_time_ns - clocks[0].ros_time_ns
        ) / 1.0e9
    else:
        record_elapsed_s = None
        ros_elapsed_s = None
    ratio = None
    if (
        record_elapsed_s is not None
        and ros_elapsed_s is not None
        and ros_elapsed_s > 0.0
    ):
        ratio = record_elapsed_s / ros_elapsed_s
    return {
        "samples": len(clocks),
        "first_record_time_ns": (
            clocks[0].record_time_ns if clocks else None
        ),
        "last_record_time_ns": (
            clocks[-1].record_time_ns if clocks else None
        ),
        "first_ros_time_ns": clocks[0].ros_time_ns if clocks else None,
        "last_ros_time_ns": clocks[-1].ros_time_ns if clocks else None,
        "record_elapsed_s": record_elapsed_s,
        "net_ros_elapsed_s": ros_elapsed_s,
        "record_to_net_ros_elapsed_ratio": ratio,
        "internal_backward_jump_count": len(jumps),
        "internal_backward_jumps": backward,
    }


def _validate_topic_contract(
    capture: ReplayCapture,
    failures: FailureBook,
    label: str,
    required_types: Mapping[str, str] = REQUIRED_TOPIC_TYPES,
) -> None:
    normalized_counts = {
        CLOCK_TOPIC: len(capture.clocks),
        STAGE_A_DIAGNOSTICS_TOPIC: len(
            capture.stage_a_diagnostics
        ),
        CLUSTER_INPUT_TOPIC: len(capture.cluster_inputs),
        DETECTIONS_TOPIC: len(capture.detections),
        MARKERS_TOPIC: len(capture.marker_arrays),
        MAP_POSES_TOPIC: len(capture.map_pose_arrays),
        LATENCY_TOPIC: len(capture.latencies),
        TOTAL_LATENCY_TOPIC: len(capture.total_latencies),
        STAGE_B_DIAGNOSTICS_TOPIC: len(
            capture.stage_b_diagnostics
        ),
    }
    for topic, expected_type in required_types.items():
        actual_type = capture.topic_types.get(topic)
        if actual_type is None:
            failures.add(
                "missing_required_topic", f"{label} topic={topic}"
            )
        elif actual_type != expected_type:
            failures.add(
                "topic_type_mismatch",
                (
                    f"{label} topic={topic} actual={actual_type!r} "
                    f"expected={expected_type!r}"
                ),
            )
        if int(capture.topic_counts.get(topic, 0)) <= 0:
            failures.add(
                "empty_required_topic", f"{label} topic={topic}"
            )
        recorded_count = int(capture.topic_counts.get(topic, 0))
        parsed_count = normalized_counts[topic]
        if recorded_count != parsed_count:
            failures.add(
                "topic_message_parse_count_mismatch",
                (
                    f"{label} topic={topic} "
                    f"recorded={recorded_count} parsed={parsed_count}"
                ),
            )


def _validate_status_contract(
    diagnostic: DiagnosticSample,
    *,
    stage: str,
    failures: FailureBook,
    context: str,
) -> None:
    if diagnostic.frame_id != EXPECTED_FRAME_ID:
        failures.add(
            f"{stage}_diagnostic_frame",
            f"{context} value={diagnostic.frame_id!r}",
        )
    expected_name = (
        STAGE_A_STATUS_NAME if stage == "stage_a" else STAGE_B_STATUS_NAME
    )
    expected_hardware = (
        STAGE_A_HARDWARE_ID
        if stage == "stage_a"
        else STAGE_B_HARDWARE_ID
    )
    if diagnostic.status_name != expected_name:
        failures.add(
            f"{stage}_diagnostic_name",
            f"{context} value={diagnostic.status_name!r}",
        )
    if diagnostic.hardware_id != expected_hardware:
        failures.add(
            f"{stage}_diagnostic_hardware",
            f"{context} value={diagnostic.hardware_id!r}",
        )


def _validate_bundles(
    capture: ReplayCapture,
    failures: FailureBook,
    label: str,
) -> dict[str, Any]:
    frame_count = len(capture.stage_a_diagnostics)
    counts = {
        "stage_a_diagnostics": frame_count,
        "detections": len(capture.detections),
        "processing_latency_samples": len(capture.latencies),
        "total_latency_samples": len(capture.total_latencies),
        "stage_b_diagnostics": len(capture.stage_b_diagnostics),
    }
    if frame_count <= 0:
        failures.add("no_stage_a_frames", label)
    for name, count in counts.items():
        if count != frame_count:
            failures.add(
                "incomplete_frame_bundles",
                (
                    f"{label} {name}={count} "
                    f"stage_a_diagnostics={frame_count}"
                ),
            )

    expected_events = STAGE_B_OUTPUT_SEQUENCE * len(
        capture.stage_b_diagnostics
    )
    exact_output_publish_order = (
        capture.output_event_topics == expected_events
    )
    if not exact_output_publish_order:
        failures.add(
            "stage_b_output_publish_order",
            (
                f"{label} events={len(capture.output_event_topics)} "
                f"expected={len(expected_events)}"
            ),
        )

    shared_count = min(counts.values(), default=0)
    stage_a_stamps = [
        sample.stamp_ns
        for sample in capture.stage_a_diagnostics[:shared_count]
    ]
    detection_stamps = [
        sample.stamp_ns for sample in capture.detections[:shared_count]
    ]
    stage_b_stamps = [
        sample.stamp_ns
        for sample in capture.stage_b_diagnostics[:shared_count]
    ]
    header_sequences_match = (
        stage_a_stamps == detection_stamps == stage_b_stamps
        and shared_count == frame_count
        and all(count == frame_count for count in counts.values())
    )
    if not header_sequences_match:
        failures.add(
            "frame_bundle_header_stamp_mismatch",
            f"{label} shared_checked={shared_count}",
        )

    latency_matches = 0
    total_latency_matches = 0
    counter_matches = 0
    processed_output_bundles = 0
    wait_values: list[float] = []
    parsed_counters: dict[str, list[int | None]] = {
        key: [] for key in NONNEGATIVE_COUNTER_FIELDS
    }
    parsed_floats: dict[str, list[float | None]] = {
        key: [] for key in FLOAT_FIELDS
    }
    stage_a_processed_sets: list[int | None] = []

    for index, diagnostic in enumerate(capture.stage_a_diagnostics):
        context = f"{label} stage_a_index={index}"
        _validate_status_contract(
            diagnostic,
            stage="stage_a",
            failures=failures,
            context=context,
        )
        processed_sets = _stage_a_counter(
            diagnostic, "processed_sets", failures, context
        )
        stage_a_processed_sets.append(processed_sets)

    for index, diagnostic in enumerate(capture.stage_b_diagnostics):
        context = f"{label} stage_b_index={index}"
        _validate_status_contract(
            diagnostic,
            stage="stage_b",
            failures=failures,
            context=context,
        )
        for key in NONNEGATIVE_COUNTER_FIELDS:
            parsed_counters[key].append(
                _counter(diagnostic, key, failures, context)
            )
        for key in FLOAT_FIELDS:
            parsed_floats[key].append(
                _finite_float(diagnostic, key, failures, context)
            )
        if diagnostic.values.get("pending_timeout_clock") != "ROS_TIME":
            failures.add(
                "pending_timeout_clock_not_ros_time",
                (
                    f"{context} value="
                    f"{diagnostic.values.get('pending_timeout_clock')!r}"
                ),
            )
        if diagnostic.message == "processed":
            processed_output_bundles += 1

    for key in MONOTONIC_COUNTER_FIELDS:
        values = [
            value
            for value in parsed_counters[key]
            if value is not None
        ]
        for index, (previous, current) in enumerate(
            zip(values, values[1:]), start=1
        ):
            if current < previous:
                failures.add(
                    "stage_b_counter_decreased",
                    (
                        f"{label} key={key} index={index} "
                        f"previous={previous} current={current}"
                    ),
                )

    complete = min(
        len(capture.stage_a_diagnostics),
        len(capture.detections),
        len(capture.latencies),
        len(capture.total_latencies),
        len(capture.stage_b_diagnostics),
    )
    for index in range(complete):
        detection = capture.detections[index]
        if detection.frame_id != EXPECTED_FRAME_ID:
            failures.add(
                "detection_frame",
                (
                    f"{label} index={index} "
                    f"value={detection.frame_id!r}"
                ),
            )
        latency = capture.latencies[index].value
        total_latency = capture.total_latencies[index].value
        if not math.isfinite(latency) or latency < 0.0:
            failures.add(
                "invalid_latency_sample",
                f"{label} index={index} value={latency}",
            )
        if not math.isfinite(total_latency) or total_latency < 0.0:
            failures.add(
                "invalid_total_latency_sample",
                f"{label} index={index} value={total_latency}",
            )
        diagnostic_latency = parsed_floats["latency_ms"][index]
        diagnostic_total = parsed_floats["total_latency_ms"][index]
        if (
            diagnostic_latency is not None
            and math.isfinite(latency)
            and abs(diagnostic_latency - latency) <= 1.0e-9
        ):
            latency_matches += 1
        else:
            failures.add(
                "latency_topic_diagnostic_mismatch",
                (
                    f"{label} index={index} topic={latency} "
                    f"diagnostic={diagnostic_latency}"
                ),
            )
        if (
            diagnostic_total is not None
            and math.isfinite(total_latency)
            and abs(diagnostic_total - total_latency) <= 1.0e-9
        ):
            total_latency_matches += 1
        else:
            failures.add(
                "total_latency_topic_diagnostic_mismatch",
                (
                    f"{label} index={index} topic={total_latency} "
                    f"diagnostic={diagnostic_total}"
                ),
            )
        wait = parsed_floats["odometry_wait_ms"][index]
        if wait is not None:
            wait_values.append(wait)

        processed_sets = stage_a_processed_sets[index]
        input_clouds = parsed_counters["input_clouds"][index]
        output_frames = parsed_counters["output_frames"][index]
        if (
            processed_sets is not None
            and input_clouds == processed_sets
            and output_frames == processed_sets
        ):
            counter_matches += 1
        else:
            failures.add(
                "stage_a_stage_b_counter_mismatch",
                (
                    f"{label} index={index} "
                    f"processed_sets={processed_sets} "
                    f"input_clouds={input_clouds} "
                    f"output_frames={output_frames}"
                ),
            )

    for name, values in (
        ("stage_a_processed_sets", stage_a_processed_sets),
        ("stage_b_input_clouds", parsed_counters["input_clouds"]),
        ("stage_b_output_frames", parsed_counters["output_frames"]),
    ):
        complete_values = [value for value in values if value is not None]
        for index, (previous, current) in enumerate(
            zip(complete_values, complete_values[1:]), start=1
        ):
            if current != previous + 1:
                failures.add(
                    "frame_counter_not_contiguous",
                    (
                        f"{label} field={name} index={index} "
                        f"previous={previous} current={current}"
                    ),
                )

    return {
        "counts": counts,
        "complete_bundle_count": complete,
        "stage_b_output_publish_order": list(
            STAGE_B_OUTPUT_SEQUENCE
        ),
        "exact_stage_b_output_publish_order": (
            exact_output_publish_order
        ),
        "header_stamp_sequences_match": header_sequences_match,
        "latency_topic_matches_diagnostic": (
            latency_matches == complete
        ),
        "total_latency_topic_matches_diagnostic": (
            total_latency_matches == complete
        ),
        "stage_a_processed_sets_matches_stage_b_input_and_output": (
            counter_matches == complete
        ),
        "processed_output_bundles": processed_output_bundles,
        "odometry_wait_ms": _distribution(wait_values),
        "stage_a_processed_sets": stage_a_processed_sets,
        "stage_b_counters": parsed_counters,
        "stage_b_floats": parsed_floats,
    }


def _stamp_occurrences(
    samples: Sequence[HeaderSample],
) -> list[tuple[int, int]]:
    seen: Counter[int] = Counter()
    result = []
    for sample in samples:
        occurrence = seen[sample.stamp_ns]
        result.append((sample.stamp_ns, occurrence))
        seen[sample.stamp_ns] += 1
    return result


def _validate_loop_cluster_output_pairing(
    loop: ReplayCapture, failures: FailureBook
) -> dict[str, Any]:
    input_keys = _stamp_occurrences(loop.cluster_inputs)
    output_keys = _stamp_occurrences(loop.detections)
    frame_ids_valid = True
    for index, sample in enumerate(loop.cluster_inputs):
        if sample.frame_id != EXPECTED_FRAME_ID:
            frame_ids_valid = False
            failures.add(
                "loop_cluster_input_frame",
                f"index={index} value={sample.frame_id!r}",
            )
    exact_bijection = input_keys == output_keys and bool(input_keys)
    if not exact_bijection:
        input_counter = Counter(input_keys)
        output_counter = Counter(output_keys)
        failures.add(
            "loop_cluster_detection_not_bijective",
            (
                f"inputs={len(input_keys)} outputs={len(output_keys)} "
                f"missing_outputs={sum((input_counter - output_counter).values())} "
                f"unexpected_outputs={sum((output_counter - input_counter).values())}"
            ),
        )
    return {
        "key_contract": ["header_stamp_ns", "duplicate_occurrence_index"],
        "cluster_inputs": len(input_keys),
        "detection_outputs": len(output_keys),
        "exact_ordered_bijection": exact_bijection,
        "all_cluster_input_frames_base_link": frame_ids_valid,
    }


def _latest_clock_at_or_before(
    clocks: Sequence[ClockSample], record_time_ns: int
) -> ClockSample | None:
    record_times = [sample.record_time_ns for sample in clocks]
    index = bisect.bisect_right(record_times, record_time_ns) - 1
    return clocks[index] if index >= 0 else None


def _audit_loop_cleanup(
    slow: ReplayCapture,
    loop: ReplayCapture,
    *,
    boundary_backward: bool,
    internal_jump_indices: Sequence[int],
    failures: FailureBook,
) -> dict[str, Any]:
    reset_events: list[dict[str, Any]] = []
    if boundary_backward and slow.clocks and loop.clocks:
        reset_events.append(
            {
                "kind": "slow_to_loop_boundary",
                "record_time_ns": loop.clocks[0].record_time_ns,
                "previous_ros_time_ns": slow.clocks[-1].ros_time_ns,
                "current_ros_time_ns": loop.clocks[0].ros_time_ns,
            }
        )
    for index in internal_jump_indices:
        reset_events.append(
            {
                "kind": "loop_internal",
                "record_time_ns": loop.clocks[index].record_time_ns,
                "previous_ros_time_ns": loop.clocks[index - 1].ros_time_ns,
                "current_ros_time_ns": loop.clocks[index].ros_time_ns,
            }
        )

    reports = []
    for reset_index, reset in enumerate(reset_events):
        reset_record = int(reset["record_time_ns"])
        new_detection: HeaderSample | None = None
        for detection in loop.detections:
            if detection.record_time_ns <= reset_record:
                continue
            clock = _latest_clock_at_or_before(
                loop.clocks, detection.record_time_ns
            )
            if (
                clock is not None
                and detection.stamp_ns <= clock.ros_time_ns
            ):
                new_detection = detection
                break
        if new_detection is None:
            failures.add(
                "reset_has_no_new_epoch_detection",
                f"reset_index={reset_index} kind={reset['kind']}",
            )
            window_end = 2**63 - 1
        else:
            window_end = new_detection.record_time_ns

        marker_candidates = []
        for marker in loop.marker_arrays:
            if not (
                reset_record
                <= marker.record_time_ns
                < window_end
                and marker.deleteall_only
                and marker.common_stamp_ns is not None
                and marker.frame_ids == (EXPECTED_FRAME_ID,)
            ):
                continue
            clock = _latest_clock_at_or_before(
                loop.clocks, marker.record_time_ns
            )
            if (
                clock is not None
                and marker.common_stamp_ns <= clock.ros_time_ns
            ):
                marker_candidates.append(marker)

        cleanup_pairs = []
        for marker in marker_candidates:
            for poses in loop.map_pose_arrays:
                if (
                    marker.record_time_ns <= poses.record_time_ns < window_end
                    and poses.stamp_ns == marker.common_stamp_ns
                    and poses.frame_id == "map"
                    and poses.pose_count == 0
                ):
                    cleanup_pairs.append(
                        {
                            "stamp_ns": marker.common_stamp_ns,
                            "marker_record_time_ns": (
                                marker.record_time_ns
                            ),
                            "pose_array_record_time_ns": (
                                poses.record_time_ns
                            ),
                        }
                    )
        unique_pairs = {
            (
                item["stamp_ns"],
                item["marker_record_time_ns"],
                item["pose_array_record_time_ns"],
            )
            for item in cleanup_pairs
        }
        cleanup_passed = len(unique_pairs) == 1
        if not cleanup_passed:
            failures.add(
                "epoch_cleanup_pair_count",
                (
                    f"reset_index={reset_index} kind={reset['kind']} "
                    f"pairs={len(unique_pairs)}"
                ),
            )
        reports.append(
            {
                **reset,
                "first_new_epoch_detection_record_time_ns": (
                    new_detection.record_time_ns
                    if new_detection is not None
                    else None
                ),
                "first_new_epoch_detection_stamp_ns": (
                    new_detection.stamp_ns
                    if new_detection is not None
                    else None
                ),
                "cleanup_window_end_record_time_ns": (
                    window_end if new_detection is not None else None
                ),
                "deleteall_empty_pose_cleanup_pairs": [
                    {
                        "stamp_ns": item[0],
                        "marker_record_time_ns": item[1],
                        "pose_array_record_time_ns": item[2],
                    }
                    for item in sorted(unique_pairs)
                ],
                "exactly_one_cleanup_pair": cleanup_passed,
            }
        )

    return {
        "reset_events_expected": len(reset_events),
        "marker_arrays_recorded": len(loop.marker_arrays),
        "map_pose_arrays_recorded": len(loop.map_pose_arrays),
        "reset_events": reports,
        "all_resets_have_exactly_one_deleteall_empty_pose_pair": (
            bool(reports)
            and all(item["exactly_one_cleanup_pair"] for item in reports)
        ),
    }


def _all_zero(
    values: Sequence[int | None],
) -> bool:
    return bool(values) and all(value == 0 for value in values)


def _last_required(
    values: Sequence[int | None], name: str, failures: FailureBook
) -> int | None:
    if not values or values[-1] is None:
        failures.add("missing_counter_baseline", name)
        return None
    return values[-1]


def _validate_safety_counters(
    bundle: Mapping[str, Any],
    failures: FailureBook,
    label: str,
) -> dict[str, Any]:
    counters = bundle["stage_b_counters"]
    result = {}
    for key in ZERO_SAFETY_COUNTER_FIELDS:
        values = counters[key]
        passed = _all_zero(values)
        result[key] = {
            "all_zero": passed,
            "observed_values": sorted(
                {value for value in values if value is not None}
            ),
        }
        if not passed:
            failures.add(
                "unsafe_stage_b_counter",
                f"{label} key={key} values={result[key]['observed_values']}",
            )
    finalized_values = counters[
        "pending_clouds_finalized_on_epoch_reset"
    ]
    result["pending_clouds_finalized_on_epoch_reset"] = {
        "field_present_on_every_diagnostic": (
            bool(finalized_values)
            and all(value is not None for value in finalized_values)
        ),
        "initial": finalized_values[0] if finalized_values else None,
        "final": finalized_values[-1] if finalized_values else None,
    }
    if not result["pending_clouds_finalized_on_epoch_reset"][
        "field_present_on_every_diagnostic"
    ]:
        failures.add(
            "missing_finalized_epoch_counter",
            label,
        )
    return result


def audit_replay_time(
    slow: ReplayCapture,
    loop: ReplayCapture,
    *,
    source_node_binding: Mapping[str, Any],
    epoch_guard_binding: Mapping[str, Any],
    minimum_slow_odometry_wait_ms: float = 100.0,
    minimum_internal_backward_jumps: int = 3,
) -> dict[str, Any]:
    """Return a JSON-ready report; any ambiguity becomes a failure."""

    if (
        not math.isfinite(minimum_slow_odometry_wait_ms)
        or minimum_slow_odometry_wait_ms <= 0.0
    ):
        raise ValueError(
            "minimum_slow_odometry_wait_ms must be positive"
        )
    if minimum_internal_backward_jumps < 1:
        raise ValueError(
            "minimum_internal_backward_jumps must be at least one"
        )

    failures = FailureBook()
    if not bool(source_node_binding.get("all_anchor_checks_passed")):
        failures.add(
            "source_node_anchor_check",
            str(source_node_binding.get("anchor_checks")),
        )
    if not bool(epoch_guard_binding.get("all_anchor_checks_passed")):
        failures.add(
            "epoch_guard_anchor_check",
            str(epoch_guard_binding.get("anchor_checks")),
        )

    _validate_topic_contract(slow, failures, "slow")
    _validate_topic_contract(
        loop,
        failures,
        "loop",
        {
            **REQUIRED_TOPIC_TYPES,
            **LOOP_ONLY_REQUIRED_TOPIC_TYPES,
        },
    )
    slow_bundle = _validate_bundles(slow, failures, "slow")
    loop_bundle = _validate_bundles(loop, failures, "loop")
    loop_cluster_pairing = _validate_loop_cluster_output_pairing(
        loop, failures
    )
    slow_safety = _validate_safety_counters(
        slow_bundle, failures, "slow"
    )
    loop_safety = _validate_safety_counters(
        loop_bundle, failures, "loop"
    )

    slow_clock = _clock_report(slow.clocks)
    loop_clock = _clock_report(loop.clocks)
    if slow_clock["samples"] < 2:
        failures.add("insufficient_slow_clock_samples", "need at least 2")
    if slow_clock["internal_backward_jump_count"] != 0:
        failures.add(
            "slow_clock_moved_backward",
            (
                "count="
                f"{slow_clock['internal_backward_jump_count']}"
            ),
        )
    slow_ratio = slow_clock["record_to_net_ros_elapsed_ratio"]
    if slow_ratio is None or slow_ratio <= 1.0:
        failures.add(
            "slow_replay_not_slower_than_ros_time",
            f"ratio={slow_ratio}",
        )
    slow_max_wait = slow_bundle["odometry_wait_ms"]["maximum"]
    if (
        slow_max_wait is None
        or slow_max_wait <= minimum_slow_odometry_wait_ms
    ):
        failures.add(
            "slow_odometry_wait_not_exercised",
            (
                f"maximum_ms={slow_max_wait} "
                f"required_strictly_greater_than="
                f"{minimum_slow_odometry_wait_ms}"
            ),
        )
    if slow_bundle["processed_output_bundles"] <= 0:
        failures.add("slow_no_processed_outputs", "count=0")

    slow_counters = slow_bundle["stage_b_counters"]
    loop_counters = loop_bundle["stage_b_counters"]
    for key in (
        "ros_time_epoch_resets",
        "pending_clouds_discarded_on_epoch_reset",
        "pending_clouds_finalized_on_epoch_reset",
    ):
        if not _all_zero(slow_counters[key]):
            failures.add(
                "slow_temporal_counter_not_zero",
                (
                    f"key={key} values="
                    f"{sorted({value for value in slow_counters[key] if value is not None})}"
                ),
            )
    slow_pending_final = _last_required(
        slow_counters["pending_cloud_depth"],
        "slow pending_cloud_depth",
        failures,
    )
    if slow_pending_final != 0:
        failures.add(
            "slow_pending_depth_not_drained",
            f"final={slow_pending_final}",
        )
    loop_pending_final = _last_required(
        loop_counters["pending_cloud_depth"],
        "loop pending_cloud_depth",
        failures,
    )
    if loop_pending_final != 0:
        failures.add(
            "loop_pending_depth_not_drained",
            f"final={loop_pending_final}",
        )
    slow_reset_baseline = _last_required(
        slow_counters["ros_time_epoch_resets"],
        "slow ros_time_epoch_resets",
        failures,
    )
    slow_path_baseline = _last_required(
        slow_counters["path_models_accepted"],
        "slow path_models_accepted",
        failures,
    )
    slow_processed_baseline = _last_required(
        slow_counters["processed_frames"],
        "slow processed_frames",
        failures,
    )
    slow_input_baseline = _last_required(
        slow_counters["input_clouds"],
        "slow input_clouds",
        failures,
    )
    slow_output_baseline = _last_required(
        slow_counters["output_frames"],
        "slow output_frames",
        failures,
    )
    slow_stage_a_baseline = _last_required(
        slow_bundle["stage_a_processed_sets"],
        "slow Stage-A processed_sets",
        failures,
    )

    loop_internal_jumps = int(
        loop_clock["internal_backward_jump_count"]
    )
    if loop_internal_jumps < minimum_internal_backward_jumps:
        failures.add(
            "insufficient_loop_backward_jumps",
            (
                f"actual={loop_internal_jumps} "
                f"minimum={minimum_internal_backward_jumps}"
            ),
        )

    boundary_backward = False
    if slow.clocks and loop.clocks:
        boundary_backward = (
            loop.clocks[0].ros_time_ns < slow.clocks[-1].ros_time_ns
        )
    else:
        failures.add(
            "missing_boundary_clock_samples",
            "slow or loop clock is empty",
        )
    total_backward_since_slow = loop_internal_jumps + int(
        boundary_backward
    )

    loop_reset_values = loop_counters["ros_time_epoch_resets"]
    loop_first_reset = (
        loop_reset_values[0] if loop_reset_values else None
    )
    loop_final_reset = (
        loop_reset_values[-1] if loop_reset_values else None
    )
    reset_delta_from_slow = (
        loop_final_reset - slow_reset_baseline
        if loop_final_reset is not None
        and slow_reset_baseline is not None
        else None
    )
    loop_interval_reset_delta = (
        loop_final_reset - loop_first_reset
        if loop_final_reset is not None
        and loop_first_reset is not None
        else None
    )
    if loop_interval_reset_delta != loop_internal_jumps:
        failures.add(
            "loop_interval_epoch_reset_delta_mismatch",
            (
                f"loop_first={loop_first_reset} "
                f"loop_final={loop_final_reset} "
                f"delta={loop_interval_reset_delta} "
                f"internal_backward_jumps={loop_internal_jumps}"
            ),
        )
    if loop_interval_reset_delta is None or loop_interval_reset_delta < 1:
        failures.add(
            "loop_interval_has_no_epoch_reset",
            f"delta={loop_interval_reset_delta}",
        )
    slow_finalized_baseline = _last_required(
        slow_counters["pending_clouds_finalized_on_epoch_reset"],
        "slow pending_clouds_finalized_on_epoch_reset",
        failures,
    )
    loop_finalized_values = loop_counters[
        "pending_clouds_finalized_on_epoch_reset"
    ]
    loop_first_finalized = (
        loop_finalized_values[0] if loop_finalized_values else None
    )
    loop_final_finalized = (
        loop_finalized_values[-1] if loop_finalized_values else None
    )
    finalized_delta_from_slow = (
        loop_final_finalized - slow_finalized_baseline
        if loop_final_finalized is not None
        and slow_finalized_baseline is not None
        else None
    )
    internal_jump_indices = backward_jump_indices(loop.clocks)
    jump_record_times = [
        loop.clocks[index].record_time_ns
        for index in internal_jump_indices
    ]
    cleanup = _audit_loop_cleanup(
        slow,
        loop,
        boundary_backward=False,
        internal_jump_indices=internal_jump_indices,
        failures=failures,
    )
    epoch_diagnostics: list[list[tuple[int, DiagnosticSample]]] = [
        [] for _ in range(loop_internal_jumps + 1)
    ]
    for index, diagnostic in enumerate(loop.stage_b_diagnostics):
        epoch = bisect.bisect_right(
            jump_record_times, diagnostic.record_time_ns
        )
        epoch_diagnostics[epoch].append((index, diagnostic))

    epoch_reports: list[dict[str, Any]] = []
    previous_path: int | None = None
    previous_processed: int | None = None
    for epoch_index, indexed_diagnostics in enumerate(epoch_diagnostics):
        expected_reset = (
            loop_first_reset + epoch_index
            if loop_first_reset is not None
            else None
        )
        indices = [item[0] for item in indexed_diagnostics]
        resets = [
            loop_counters["ros_time_epoch_resets"][index]
            for index in indices
        ]
        paths = [
            loop_counters["path_models_accepted"][index]
            for index in indices
        ]
        processed = [
            loop_counters["processed_frames"][index]
            for index in indices
        ]
        active_paths = [
            loop_counters["active_path_stamp_ns"][index]
            for index in indices
        ]
        messages = [
            item[1].message for item in indexed_diagnostics
        ]
        complete_resets = [value for value in resets if value is not None]
        complete_paths = [value for value in paths if value is not None]
        complete_processed = [
            value for value in processed if value is not None
        ]
        if epoch_index == 0:
            previous_path = (
                complete_paths[0] if complete_paths else None
            )
            previous_processed = (
                complete_processed[0]
                if complete_processed
                else None
            )
        reset_contract = (
            bool(complete_resets)
            and len(complete_resets) == len(resets)
            and all(value == expected_reset for value in complete_resets)
        )
        if not reset_contract:
            failures.add(
                "epoch_diagnostic_reset_mismatch",
                (
                    f"epoch={epoch_index} expected={expected_reset} "
                    f"observed={sorted(set(complete_resets))}"
                ),
            )
        final_path = max(complete_paths) if complete_paths else None
        path_delta = (
            final_path - previous_path
            if final_path is not None and previous_path is not None
            else None
        )
        path_reaccepted = (
            final_path is not None
            and (
                final_path > 0
                if epoch_index == 0
                else path_delta is not None and path_delta > 0
            )
        )
        if not path_reaccepted:
            failures.add(
                "epoch_path_not_reaccepted",
                (
                    f"epoch={epoch_index} baseline={previous_path} "
                    f"final={final_path}"
                ),
            )
        final_processed = (
            max(complete_processed) if complete_processed else None
        )
        processed_delta = (
            final_processed - previous_processed
            if final_processed is not None
            and previous_processed is not None
            else None
        )
        processed_messages = sum(
            message == "processed" for message in messages
        )
        processed_outputs = (
            processed_messages > 0
            and (
                epoch_index == 0
                or (
                    processed_delta is not None
                    and processed_delta > 0
                )
            )
        )
        if not processed_outputs:
            failures.add(
                "epoch_has_no_processed_outputs",
                (
                    f"epoch={epoch_index} baseline={previous_processed} "
                    f"final={final_processed} "
                    f"processed_messages={processed_messages}"
                ),
            )
        active_path_after_reaccept = any(
            value is not None and value > 0 for value in active_paths
        )
        if not active_path_after_reaccept:
            failures.add(
                "epoch_has_no_active_path",
                f"epoch={epoch_index}",
            )
        if not indexed_diagnostics:
            failures.add("epoch_has_no_diagnostics", f"epoch={epoch_index}")

        epoch_reports.append(
            {
                "epoch_index": epoch_index,
                "diagnostic_frames": len(indexed_diagnostics),
                "expected_ros_time_epoch_resets": expected_reset,
                "observed_ros_time_epoch_resets": sorted(
                    set(complete_resets)
                ),
                "reset_contract_passed": reset_contract,
                "path_models_accepted_baseline": previous_path,
                "path_models_accepted_final": final_path,
                "path_models_accepted_delta": path_delta,
                "path_reaccepted": path_reaccepted,
                "path_gate_kind": (
                    "initial_epoch_has_accepted_path"
                    if epoch_index == 0
                    else "counter_increased_after_backward_reset"
                ),
                "processed_frames_baseline": previous_processed,
                "processed_frames_final": final_processed,
                "processed_frames_delta": processed_delta,
                "processed_diagnostic_outputs": processed_messages,
                "processed_outputs_present": processed_outputs,
                "first_active_path_stamp_ns": (
                    active_paths[0] if active_paths else None
                ),
                "active_path_after_reaccept": (
                    active_path_after_reaccept
                ),
            }
        )
        if final_path is not None:
            previous_path = final_path
        if final_processed is not None:
            previous_processed = final_processed

    cross_capture_checks: dict[str, Any] = {}
    loop_first_input = (
        loop_counters["input_clouds"][0]
        if loop_counters["input_clouds"]
        else None
    )
    loop_first_output = (
        loop_counters["output_frames"][0]
        if loop_counters["output_frames"]
        else None
    )
    loop_first_stage_a = (
        loop_bundle["stage_a_processed_sets"][0]
        if loop_bundle["stage_a_processed_sets"]
        else None
    )
    for name, baseline, first in (
        ("input_clouds", slow_input_baseline, loop_first_input),
        ("output_frames", slow_output_baseline, loop_first_output),
        (
            "stage_a_processed_sets",
            slow_stage_a_baseline,
            loop_first_stage_a,
        ),
    ):
        passed = (
            baseline is not None
            and first is not None
            and first == baseline + 1
        )
        cross_capture_checks[name] = {
            "slow_final": baseline,
            "loop_first": first,
            "contiguous": passed,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": not failures.counts,
        "failures": failures.as_list(),
        "requirements": {
            "minimum_slow_odometry_wait_ms_strictly_greater_than": (
                minimum_slow_odometry_wait_ms
            ),
            "minimum_loop_internal_backward_jumps": (
                minimum_internal_backward_jumps
            ),
            "pending_timeout_clock": "ROS_TIME",
            "lossless_epoch_reset": {
                "pending_clouds_discarded_on_epoch_reset": 0,
                "pending_clouds_finalized_on_epoch_reset_field_required": (
                    True
                ),
            },
            "large_forward_jump_behavior": (
                "not inferred from these bags; covered by "
                "ReplayEpochGuard GTest"
            ),
            "cross_bag_continuity": (
                "reported only; slow and loop may use independent node "
                "processes"
            ),
        },
        "source_binding": {
            "vehicle_detection_node": dict(source_node_binding),
            "replay_epoch_guard": dict(epoch_guard_binding),
        },
        "inputs": {
            "slow_replay": {
                "identity": dict(slow.identity),
                "topic_types": dict(sorted(slow.topic_types.items())),
                "topic_counts": dict(sorted(slow.topic_counts.items())),
            },
            "loop_replay": {
                "identity": dict(loop.identity),
                "topic_types": dict(sorted(loop.topic_types.items())),
                "topic_counts": dict(sorted(loop.topic_counts.items())),
            },
        },
        "slow_replay": {
            "frame_bundles": slow_bundle,
            "clock": slow_clock,
            "safety_counters": slow_safety,
            "processed_outputs_present": (
                slow_bundle["processed_output_bundles"] > 0
            ),
            "temporal_counters_all_zero": all(
                _all_zero(slow_counters[key])
                for key in (
                    "ros_time_epoch_resets",
                    "pending_clouds_discarded_on_epoch_reset",
                    "pending_clouds_finalized_on_epoch_reset",
                )
            ),
            "final_pending_cloud_depth": slow_pending_final,
            "odometry_wait_exercised": (
                slow_max_wait is not None
                and slow_max_wait > minimum_slow_odometry_wait_ms
            ),
            "ros_time_epoch_reset_baseline": slow_reset_baseline,
            "path_models_accepted_baseline": slow_path_baseline,
            "processed_frames_baseline": slow_processed_baseline,
        },
        "loop_replay": {
            "frame_bundles": loop_bundle,
            "cluster_input_detection_output_pairing": (
                loop_cluster_pairing
            ),
            "clock": {
                **loop_clock,
                "slow_to_loop_boundary_backward_jump": (
                    boundary_backward
                ),
                "backward_jumps_since_slow_baseline": (
                    total_backward_since_slow
                ),
            },
            "safety_counters": loop_safety,
            "final_pending_cloud_depth": loop_pending_final,
            "ros_time_epoch_resets": {
                "slow_baseline": slow_reset_baseline,
                "loop_first": loop_first_reset,
                "loop_final": loop_final_reset,
                "delta_from_slow_baseline": reset_delta_from_slow,
                "expected_delta_from_clock_backward_jumps": (
                    total_backward_since_slow
                ),
                "exactly_matches_clock_backward_jumps": (
                    reset_delta_from_slow
                    == total_backward_since_slow
                ),
                "cross_bag_comparison_is_acceptance_gated": False,
                "loop_interval_delta": loop_interval_reset_delta,
                "loop_interval_expected_internal_backward_jumps": (
                    loop_internal_jumps
                ),
                "loop_interval_exactly_matches_internal_jumps": (
                    loop_interval_reset_delta == loop_internal_jumps
                ),
            },
            "pending_clouds_finalized_on_epoch_reset": {
                "slow_baseline": slow_finalized_baseline,
                "loop_first": loop_first_finalized,
                "loop_final": loop_final_finalized,
                "delta_from_slow_baseline": (
                    finalized_delta_from_slow
                ),
                "required_to_be_positive": False,
                "field_present_and_monotonic": (
                    loop_safety[
                        "pending_clouds_finalized_on_epoch_reset"
                    ]["field_present_on_every_diagnostic"]
                    and all(
                        current >= previous
                        for previous, current in zip(
                            (
                                value
                                for value in loop_finalized_values
                                if value is not None
                            ),
                            (
                                value
                                for value in loop_finalized_values[1:]
                                if value is not None
                            ),
                        )
                    )
                ),
            },
            "foxglove_epoch_cleanup": cleanup,
            "epochs": epoch_reports,
            "all_epochs_reaccepted_path": (
                bool(epoch_reports)
                and all(item["path_reaccepted"] for item in epoch_reports)
            ),
            "all_epochs_have_processed_outputs": (
                bool(epoch_reports)
                and all(
                    item["processed_outputs_present"]
                    for item in epoch_reports
                )
            ),
        },
        "cross_capture_continuity": cross_capture_checks,
    }


def parse_arguments(arguments: Sequence[str]) -> argparse.Namespace:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slow-bag",
        type=Path,
        default=(
            repository
            / "stage_b_artifacts"
            / "stage_b_slow_replay_ros_time_v2"
        ),
    )
    parser.add_argument(
        "--loop-bag",
        type=Path,
        default=(
            repository
            / "stage_b_artifacts"
            / "stage_b_loop_replay_epoch_v1"
        ),
    )
    parser.add_argument(
        "--source-node",
        type=Path,
        default=repository / "src" / "vehicle_detection_node.cpp",
    )
    parser.add_argument(
        "--epoch-guard-header",
        type=Path,
        default=(
            repository
            / "include"
            / "lidar_detection"
            / "replay_epoch_guard.hpp"
        ),
    )
    parser.add_argument(
        "--minimum-slow-odometry-wait-ms",
        type=float,
        default=100.0,
    )
    parser.add_argument(
        "--minimum-internal-backward-jumps",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            repository
            / "stage_b_artifacts"
            / "stage_b_replay_time_audit.json"
        ),
    )
    return parser.parse_args(arguments)


def _input_error_report(error: Exception) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": False,
        "failures": [
            {
                "code": "audit_input_error",
                "count": 1,
                "examples": [str(error)],
            }
        ],
    }


def main(arguments: Sequence[str] | None = None) -> int:
    parsed = parse_arguments(
        sys.argv[1:] if arguments is None else arguments
    )
    try:
        source = source_binding(
            parsed.source_node, SOURCE_NODE_ANCHORS
        )
        guard = source_binding(
            parsed.epoch_guard_header, EPOCH_GUARD_ANCHORS
        )
        slow = read_replay_bag(parsed.slow_bag)
        loop = read_replay_bag(parsed.loop_bag)
        report = audit_replay_time(
            slow,
            loop,
            source_node_binding=source,
            epoch_guard_binding=guard,
            minimum_slow_odometry_wait_ms=(
                parsed.minimum_slow_odometry_wait_ms
            ),
            minimum_internal_backward_jumps=(
                parsed.minimum_internal_backward_jumps
            ),
        )
    except (AuditInputError, OSError, UnicodeError, ValueError) as error:
        report = _input_error_report(error)

    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    parsed.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "Stage-B replay-time audit: "
        f"accepted={str(bool(report['accepted'])).lower()} "
        f"failures={len(report.get('failures', []))} "
        f"output={parsed.output.resolve()}"
    )
    return 0 if bool(report["accepted"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
