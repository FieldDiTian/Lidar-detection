#!/usr/bin/env python3
"""Run causally aligned Laguna Stage-A/Stage-B[/Stage-C] replay windows.

The decoded LiDAR bag contains only the three PointCloud2 streams.  Vehicle
pose, track boundaries, and the sole `/clock` publisher come from the original
Laguna vehicle bag.  This runner deliberately reuses both existing bags and
the installed lidar_detection nodes; it does not decode or transform LiDAR
data.

For every requested window the raw player is first advanced to a verified
point just after the decoded window start and paused.  This pre-fills a causal
track model and bracketing odometry.  The recorder and a clock-less decoded
player are then made ready before both players resume.  Results are never
overwritten and the recorder is always stopped with SIGINT so MCAP metadata
and footers are finalized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Callable, Mapping, Sequence

import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from rosbag2_interfaces.srv import IsPaused, Pause, Resume, SetRate
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger


# The online nodes need one complete boundary update and an odometry history
# before the first decoded scan is released.  This is a relative replay
# adapter duration, not a dataset epoch or a raw/decoded bag offset.  The old
# Run-1-only implementation encoded the same lead indirectly as
# ``decoded_offset + 9.92`` against two absolute start-time constants.
RAW_PREFILL_S = 12.800412
PREFILL_CLOCK_HEADROOM_S = 0.125
# The decoded bag schedules each cloud at its scan-start stamp even though the
# cloud contains about 99.2 ms of relative point time. Keep the raw clock only
# far enough ahead to emulate a causal complete-scan arrival and provide the
# measured <=11.5 ms future odometry bracket, plus margin. The previous
# 0.498404 s prefill appeared in Foxglove as an artificial half-second lag.
# Together with the verified 12.800412 s raw/decoded lead, this yields the
# audited 31.0 s raw span for the 16 s ready window (27.0 s for a 12 s window).
RAW_POSTROLL_S = 2.199588
# The rosbag2 Resume service can become visible before its large reliable
# PointCloud2 publishers have completed DDS discovery with Stage A.  Starting
# at that instant loses the first volatile samples of a window.  Require the
# expected publisher/subscriber graph to remain complete for this wall-time
# interval while both players are paused.
DECODED_ENDPOINT_STABILITY_S = 2.5
# rosbag2 prefetches serialized messages into this bounded queue.  A three-
# LiDAR MCAP can contain unusually large PointCloud2 records, so the former
# 60-message default left too little scheduling headroom during long windows.
DEFAULT_DECODED_READ_AHEAD_QUEUE_SIZE = 1000
# A decoded player can finish after DDS has acknowledged its final reliable
# samples but before the component executor and Stage-A worker have drained
# their callback/processing queues.  Do not guess at that drain with a sleep:
# require diagnostic accounting to close and remain unchanged before SIGINT.
PIPELINE_CLOSURE_STABILITY_S = 1.0
PIPELINE_CLOSURE_TIMEOUT_S = 30.0
PIPELINE_CLOSURE_SPIN_S = 0.05
# The formal result contains the full clustered cloud in addition to compact
# diagnostics and tracks.  A 512 MiB rosbag2 cache fills about 45 s into this
# Laguna window; flushing it stalls the recorder callback and makes the MCAP
# receive timestamps show a false ~400 ms output outage even though an
# independent live subscriber remains continuous.  Keep a complete 60 s
# capture in memory and flush only after SIGINT so arrival-time audits measure
# the online publishers, not a mid-run recorder-cache rollover.
RECORDER_CACHE_SIZE_BYTES = 2 * 1024 * 1024 * 1024
MIN_OBVIOUS_PAIR_OVERLAP_FRACTION = 0.90
POINTCLOUD2_TYPE = "sensor_msgs/msg/PointCloud2"

RAW_TOPICS = (
    "/localization/global/odom",
    "/bmp/actual_path",
    "/bmp/left_boundary",
    "/bmp/right_boundary",
)
# These original-bag topics are required only by the independent review
# frontend.  They remain opt-in so the formal backend replay contract and A/B/C
# input graph stay unchanged.  No review topic is consumed by segmentation,
# detection, or tracking.
REVIEW_RAW_TOPICS = (
    "/perception/tracked_objects",
    "/tf",
    "/tf_static",
)
DECODED_TOPICS = (
    "/luminar_front/points",
    "/luminar_left/points",
    "/luminar_right/points",
)
RAW_TOPIC_TYPES = {
    "/localization/global/odom": "nav_msgs/msg/Odometry",
    "/bmp/actual_path": "nav_msgs/msg/Path",
    "/bmp/left_boundary": "nav_msgs/msg/Path",
    "/bmp/right_boundary": "nav_msgs/msg/Path",
}
OUTPUT_TOPICS = (
    "/lidar_detection/clustered_non_ground_points",
    "/lidar_detection/segmentation_diagnostics",
    "/lidar_detection/segmentation_latency_ms",
    "/lidar_detection/vehicle_detections",
    "/lidar_detection/vehicle_detection_markers",
    "/lidar_detection/ego_vehicle_markers",
    "/lidar_detection/vehicle_detection_map_poses",
    "/lidar_detection/vehicle_detection_diagnostics",
    "/lidar_detection/vehicle_detection_latency_ms",
    "/lidar_detection/vehicle_detection_total_latency_ms",
)
# A replay epoch reset deliberately publishes one empty cleanup sample on
# these visualization outputs before the next epoch is accepted.  Formal
# single-pass captures expect no resets; repeated-window replay audits can
# state the independently expected reset count explicitly.
EPOCH_CLEANUP_TOPICS = (
    "/lidar_detection/vehicle_detection_markers",
    "/lidar_detection/ego_vehicle_markers",
    "/lidar_detection/vehicle_detection_map_poses",
)
STAGE_C_OUTPUT_TOPICS = (
    "/lidar_detection/tracked_vehicles",
    "/lidar_detection/tracked_vehicles_all",
    "/lidar_detection/tracked_vehicle_poses",
    "/lidar_detection/tracked_vehicle_markers",
    "/lidar_detection/primary_track_speed_mps",
    "/lidar_detection/target_tracking_diagnostics",
    "/lidar_detection/target_tracking_latency_ms",
)
STAGE_A_DIAGNOSTIC_TOPIC = "/lidar_detection/segmentation_diagnostics"
STAGE_B_DIAGNOSTIC_TOPIC = "/lidar_detection/vehicle_detection_diagnostics"
STAGE_C_DIAGNOSTIC_TOPIC = "/lidar_detection/target_tracking_diagnostics"
STAGE_A_FINALIZE_SERVICE = "/laguna_segmentation/finalize_replay_window"
STAGE_B_FINALIZE_SERVICE = (
    "/laguna_vehicle_detection/finalize_replay_window"
)
VISUALIZATION_TOPICS = (
    "/lidar_detection/segmented_points",
    "/lidar_detection/non_ground_points",
    "/lidar_detection/cluster_markers",
)
REPORT_SCHEMA_VERSION = 1
REPORT_ARTIFACT_KIND = "stage_b_window_replay_capture_report"
STAGE_C_REPORT_ARTIFACT_KIND = "stage_abc_window_replay_capture_report"
PIPELINES = ("stage-b", "stage-c")
EXECUTION_MODES = ("standalone", "composed")
COMPONENT_PLUGINS = {
    "segmentation_component": "lidar_detection::LagunaSegmentationNode",
    "vehicle_detection_component": "lidar_detection::VehicleDetectionNode",
    "target_tracking_component": "lidar_detection::TargetTrackingNode",
}
GROUND_PAIR_DISTANCE_PARAMETER = (
    "segmentation.minimum_ground_pair_distance_m"
)
VERTICAL_GROUND_CLEANUP_ENABLED_PARAMETER = (
    "merge.vertical_ground_cleanup.enabled"
)
VERTICAL_GROUND_CLEANUP_MAXIMUM_HEIGHT_PARAMETER = (
    "merge.vertical_ground_cleanup.maximum_ground_height_m"
)


@dataclass(frozen=True)
class Window:
    """One decoded-LiDAR source window."""

    decoded_offset_s: float
    duration_s: float


@dataclass(frozen=True)
class BagTopicSummary:
    """Stable topic fields read from rosbag2/MCAP metadata."""

    message_type: str
    message_count: int
    serialization_format: str


@dataclass(frozen=True)
class BagSummary:
    """The metadata needed to pair and schedule one input bag."""

    uri: str
    storage_identifier: str
    start_ns: int
    duration_ns: int
    message_count: int
    topics: Mapping[str, BagTopicSummary]

    @property
    def end_ns(self) -> int:
        return self.start_ns + self.duration_ns


@dataclass(frozen=True)
class ResolvedWindow:
    """One replay window resolved against a validated raw/decoded pair."""

    decoded_offset_s: float
    duration_s: float
    raw_offset_s: float
    decoded_nominal_start_ns: int
    pause_clock_ns: int
    raw_duration_s: float
    expected_frames: int


@dataclass(frozen=True)
class ReplayPlan:
    """Fail-closed, metadata-derived timing contract for one replay."""

    raw: BagSummary
    decoded: BagSummary
    overlap_start_ns: int
    overlap_end_ns: int
    overlap_fraction: float
    decoded_frame_period_ns: float
    windows: tuple[ResolvedWindow, ...]

    @property
    def expected_frames(self) -> int:
        return sum(window.expected_frames for window in self.windows)


@dataclass(frozen=True)
class PipelineDiagnosticSnapshot:
    """One latest diagnostic sample used for deterministic tail closure."""

    header_stamp_ns: int
    values: Mapping[str, str]
    status_names: tuple[str, ...]
    status_levels: tuple[int, ...]
    status_messages: tuple[str, ...]
    generation: int = 0

    def document(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "header_stamp_ns": self.header_stamp_ns,
            "status_names": list(self.status_names),
            "status_levels": list(self.status_levels),
            "status_messages": list(self.status_messages),
            "values": dict(sorted(self.values.items())),
        }


@dataclass(frozen=True)
class StageAFinalizationResult:
    """One poll of the authoritative Stage A end-of-window service."""

    success: bool
    snapshot: Mapping[str, Any] | None
    error: str | None = None

    def document(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "snapshot": self.snapshot,
            "error": self.error,
        }


@dataclass(frozen=True)
class StageBFinalizationResult:
    """One poll of the authoritative Stage B end-of-window service."""

    success: bool
    snapshot: Mapping[str, Any] | None
    error: str | None = None

    def document(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "snapshot": self.snapshot,
            "error": self.error,
        }


@dataclass(frozen=True)
class PipelineDiagnosticBaseline:
    """Per-topic snapshots captured immediately before one window release."""

    snapshots: Mapping[str, PipelineDiagnosticSnapshot | None]
    stage_a_finalization: StageAFinalizationResult | None = None
    stage_b_finalization: StageBFinalizationResult | None = None

    def document(self) -> dict[str, Any]:
        return {
            "diagnostics": {
                topic: snapshot.document() if snapshot is not None else None
                for topic, snapshot in self.snapshots.items()
            },
            "stage_a_finalization": (
                self.stage_a_finalization.document()
                if self.stage_a_finalization is not None
                else None
            ),
            "stage_b_finalization": (
                self.stage_b_finalization.document()
                if self.stage_b_finalization is not None
                else None
            ),
        }


def parse_window(value: str) -> Window:
    """Parse OFFSET:DURATION; bag-relative range checks happen in preflight."""

    try:
        offset_text, duration_text = value.split(":", maxsplit=1)
        offset = float(offset_text)
        duration = float(duration_text)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "window must have the form OFFSET_SECONDS:DURATION_SECONDS"
        ) from error
    if not (offset >= 0.0 and duration > 0.0):
        raise argparse.ArgumentTypeError(
            "window offset must be non-negative and duration positive"
        )
    return Window(offset, duration)


def parse_non_negative_finite_float(value: str) -> float:
    """Parse one explicit finite, non-negative ROS double override."""

    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "value must be a finite, non-negative number"
        ) from error
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be a finite, non-negative number"
        )
    return parsed


def parse_finite_float(value: str) -> float:
    """Parse one explicit finite signed ROS double override."""

    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "value must be a finite number"
        ) from error
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be a finite number")
    return parsed


def parse_explicit_bool(value: str) -> bool:
    """Parse an explicit lowercase ROS boolean without truthy aliases."""

    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("value must be exactly 'true' or 'false'")


def parse_positive_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and strictly positive"
        )
    return parsed


def parse_non_negative_int(value: str) -> int:
    """Parse an explicit base-10 integer that is at least zero."""

    try:
        parsed = int(value, 10)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "value must be a non-negative integer"
        ) from error
    if str(parsed) != str(value).strip() or parsed < 0:
        raise argparse.ArgumentTypeError(
            "value must be a non-negative integer"
        )
    return parsed


def parse_positive_int(value: str) -> int:
    """Parse one canonical base-10 integer that is strictly positive."""

    try:
        parsed = int(value, 10)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "value must be a positive integer"
        ) from error
    if str(parsed) != str(value).strip() or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _validated_decoded_read_ahead_queue_size(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            "decoded read-ahead queue size must be a positive integer"
        )
    return value


def _bag_summary_from_metadata(uri: Path, metadata: object) -> BagSummary:
    """Normalize rosbag2 metadata into a small deterministic value object."""

    try:
        topics: dict[str, BagTopicSummary] = {}
        for item in getattr(metadata, "topics_with_message_count"):
            topic_metadata = getattr(item, "topic_metadata")
            name = str(getattr(topic_metadata, "name"))
            if name in topics:
                raise RuntimeError(f"duplicate topic metadata: {name}")
            topics[name] = BagTopicSummary(
                message_type=str(getattr(topic_metadata, "type")),
                message_count=int(getattr(item, "message_count")),
                serialization_format=str(
                    getattr(topic_metadata, "serialization_format", "")
                ),
            )
        summary = BagSummary(
            uri=str(uri.resolve()),
            storage_identifier=str(
                getattr(metadata, "storage_identifier")
            ),
            start_ns=int(getattr(metadata, "starting_time").nanoseconds),
            duration_ns=int(getattr(metadata, "duration").nanoseconds),
            message_count=int(getattr(metadata, "message_count")),
            topics=topics,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid rosbag metadata for {uri}: {error}") from error
    if summary.storage_identifier != "mcap":
        raise RuntimeError(
            f"input bag must use MCAP storage: {summary.uri} has "
            f"{summary.storage_identifier!r}"
        )
    if summary.duration_ns <= 0 or summary.message_count <= 0:
        raise RuntimeError(
            f"input bag metadata is empty or non-positive: {summary.uri}"
        )
    return summary


def _read_bag_summary(uri: Path) -> BagSummary:
    """Read one file-or-directory MCAP summary without streaming payloads."""

    resolved = uri.resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    try:
        import rosbag2_py
    except ImportError as error:
        raise RuntimeError("rosbag2_py is required to inspect replay inputs") from error
    try:
        metadata = rosbag2_py.Info().read_metadata(str(resolved), "mcap")
    except Exception as error:
        raise RuntimeError(
            f"failed to read finalized MCAP metadata from {resolved}: {error}"
        ) from error
    return _bag_summary_from_metadata(resolved, metadata)


def _require_topic_contract(
    summary: BagSummary,
    expected_types: Mapping[str, str],
    *,
    label: str,
) -> None:
    """Fail closed on a missing, empty, or type-drifted input topic."""

    missing = sorted(set(expected_types) - set(summary.topics))
    empty = sorted(
        topic
        for topic in expected_types
        if topic in summary.topics
        and summary.topics[topic].message_count <= 0
    )
    wrong_types = {
        topic: summary.topics[topic].message_type
        for topic, expected_type in expected_types.items()
        if topic in summary.topics
        and summary.topics[topic].message_type != expected_type
    }
    if missing or empty or wrong_types:
        raise RuntimeError(
            f"{label} topic contract failed: missing={missing}, "
            f"empty={empty}, wrong_types={wrong_types}"
        )


def _build_replay_plan(
    raw: BagSummary,
    decoded: BagSummary,
    windows: Sequence[Window],
) -> ReplayPlan:
    """Purely validate and resolve replay timing from two bag summaries."""

    _require_topic_contract(raw, RAW_TOPIC_TYPES, label="raw bag")
    decoded_types = {topic: POINTCLOUD2_TYPE for topic in DECODED_TOPICS}
    _require_topic_contract(decoded, decoded_types, label="decoded bag")
    unexpected_decoded_topics = sorted(
        set(decoded.topics) - set(DECODED_TOPICS)
    )
    if unexpected_decoded_topics:
        raise RuntimeError(
            "decoded bag must contain only the synchronized three-LiDAR "
            f"topics; unexpected={unexpected_decoded_topics}"
        )

    decoded_counts = tuple(
        decoded.topics[topic].message_count for topic in DECODED_TOPICS
    )
    if len(set(decoded_counts)) != 1:
        raise RuntimeError(
            "decoded three-LiDAR message counts differ: "
            + ", ".join(
                f"{topic}={count}"
                for topic, count in zip(DECODED_TOPICS, decoded_counts)
            )
        )
    decoded_count = decoded_counts[0]
    if decoded_count < 2:
        raise RuntimeError(
            "decoded bag needs at least two synchronized frames per LiDAR"
        )

    overlap_start_ns = max(raw.start_ns, decoded.start_ns)
    overlap_end_ns = min(raw.end_ns, decoded.end_ns)
    overlap_duration_ns = overlap_end_ns - overlap_start_ns
    if overlap_duration_ns <= 0:
        raise RuntimeError(
            "raw and decoded bags have no timestamp overlap: "
            f"raw=[{raw.start_ns},{raw.end_ns}], "
            f"decoded=[{decoded.start_ns},{decoded.end_ns}]"
        )
    shorter_duration_ns = min(raw.duration_ns, decoded.duration_ns)
    overlap_fraction = overlap_duration_ns / shorter_duration_ns
    if overlap_fraction < MIN_OBVIOUS_PAIR_OVERLAP_FRACTION:
        raise RuntimeError(
            "raw and decoded bags are obviously mismatched: "
            f"overlap_fraction={overlap_fraction:.6f} < "
            f"{MIN_OBVIOUS_PAIR_OVERLAP_FRACTION:.2f}"
        )

    decoded_frame_period_ns = decoded.duration_ns / (decoded_count - 1)
    if not decoded_frame_period_ns > 0.0:
        raise RuntimeError("decoded frame period is non-positive")
    if not windows:
        raise RuntimeError("at least one replay window is required")

    prefill_ns = round(RAW_PREFILL_S * 1.0e9)
    postroll_ns = round(RAW_POSTROLL_S * 1.0e9)
    headroom_ns = round(PREFILL_CLOCK_HEADROOM_S * 1.0e9)
    resolved_windows: list[ResolvedWindow] = []
    for index, window in enumerate(windows):
        decoded_offset_ns = round(window.decoded_offset_s * 1.0e9)
        duration_ns = round(window.duration_s * 1.0e9)
        decoded_start_ns = decoded.start_ns + decoded_offset_ns
        decoded_end_ns = decoded_start_ns + duration_ns
        if decoded_start_ns < decoded.start_ns or decoded_end_ns > decoded.end_ns:
            raise RuntimeError(
                f"window {index} extends beyond decoded bag: "
                f"window=[{decoded_start_ns},{decoded_end_ns}], "
                f"decoded=[{decoded.start_ns},{decoded.end_ns}]"
            )

        raw_start_ns = decoded_start_ns - prefill_ns
        raw_end_ns = decoded_end_ns + postroll_ns
        if raw_start_ns < raw.start_ns or raw_end_ns > raw.end_ns:
            raise RuntimeError(
                f"window {index} lacks raw prefill/postroll coverage: "
                f"required=[{raw_start_ns},{raw_end_ns}], "
                f"raw=[{raw.start_ns},{raw.end_ns}]"
            )
        expected_frames = round(duration_ns / decoded_frame_period_ns)
        if expected_frames <= 0:
            raise RuntimeError(
                f"window {index} contains no metadata-derived LiDAR frames"
            )
        resolved_windows.append(
            ResolvedWindow(
                decoded_offset_s=window.decoded_offset_s,
                duration_s=window.duration_s,
                raw_offset_s=(raw_start_ns - raw.start_ns) / 1.0e9,
                decoded_nominal_start_ns=decoded_start_ns,
                pause_clock_ns=decoded_start_ns + headroom_ns,
                raw_duration_s=(raw_end_ns - raw_start_ns) / 1.0e9,
                expected_frames=expected_frames,
            )
        )

    return ReplayPlan(
        raw=raw,
        decoded=decoded,
        overlap_start_ns=overlap_start_ns,
        overlap_end_ns=overlap_end_ns,
        overlap_fraction=overlap_fraction,
        decoded_frame_period_ns=decoded_frame_period_ns,
        windows=tuple(resolved_windows),
    )


def _prepare_replay_plan(
    raw_bag: Path,
    decoded_bag: Path,
    windows: Sequence[Window],
) -> ReplayPlan:
    """Inspect both MCAPs once, then apply the pure replay-plan checks."""

    return _build_replay_plan(
        _read_bag_summary(raw_bag),
        _read_bag_summary(decoded_bag),
        windows,
    )


def _wait_for_text(
    path: Path,
    needle: str,
    timeout_s: float,
    minimum_occurrences: int = 1,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            if text.count(needle) >= minimum_occurrences:
                return
        time.sleep(0.1)
    raise TimeoutError(
        f"timed out waiting for {needle!r} in {path}"
    )


def _text_count(path: Path, needle: str) -> int:
    if not path.exists():
        return 0
    return path.read_text(encoding="utf-8", errors="replace").count(needle)


class ManagedProcess:
    """Subprocess with a dedicated process group and persistent log."""

    def __init__(
        self,
        command: Sequence[str],
        log_path: Path,
        environment: dict[str, str],
    ) -> None:
        self.command = tuple(command)
        self.log_path = log_path
        self._log: IO[str] = log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            self.command,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=environment,
            text=True,
            start_new_session=True,
        )

    def poll(self) -> int | None:
        return self.process.poll()

    def wait(self, timeout_s: float) -> int:
        try:
            return self.process.wait(timeout=timeout_s)
        finally:
            if self.process.poll() is not None:
                self._log.close()

    def interrupt(self, timeout_s: float = 20.0) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=10.0)
        if not self._log.closed:
            self._log.close()


def _pipeline_diagnostic_qos() -> QoSProfile:
    """Keep only the latest tail evidence without backpressuring publishers."""

    # The controller intentionally does not spin while the rosbag players are
    # running.  A RELIABLE subscription can therefore fill its history and
    # backpressure the pipeline.  Closure needs only each topic's latest
    # snapshot after playback, so BEST_EFFORT KEEP_LAST(1) is sufficient.
    return QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
    )


def _diagnostic_level_value(value: object) -> int:
    """Normalize Jazzy's uint8 diagnostic level without accepting ambiguity."""

    # Depending on the active Python type-support path, a ROS uint8 field can
    # surface either as an integer-like scalar or as one raw byte.  ``int``
    # rejects the latter (for example ``b"\x01"``), even though it is the
    # canonical wire value for WARN.  Accept exactly one byte and otherwise
    # retain a strict uint8 range check.
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) != 1:
            raise ValueError(
                "diagnostic status level byte value must have length one"
            )
        return raw[0]
    if isinstance(value, bool):
        raise ValueError("diagnostic status level must not be boolean")
    parsed = int(value)
    if parsed < 0 or parsed > 255:
        raise ValueError("diagnostic status level is outside uint8 range")
    return parsed


class ReplayController(Node):
    """ROS graph controller for deterministic player pause/resume."""

    def __init__(self, pipeline: str = "stage-b") -> None:
        if pipeline not in PIPELINES:
            raise ValueError(f"unsupported pipeline: {pipeline}")
        super().__init__("stage_b_window_controller")
        clock_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.latest_clock_ns: int | None = None
        self.create_subscription(Clock, "/clock", self._on_clock, clock_qos)
        diagnostic_qos = _pipeline_diagnostic_qos()
        diagnostic_topics = [
            STAGE_A_DIAGNOSTIC_TOPIC,
            STAGE_B_DIAGNOSTIC_TOPIC,
        ]
        if pipeline == "stage-c":
            diagnostic_topics.append(STAGE_C_DIAGNOSTIC_TOPIC)
        self.pipeline_diagnostics: dict[
            str, PipelineDiagnosticSnapshot
        ] = {}
        self.pipeline_diagnostic_generations = {
            topic: 0 for topic in diagnostic_topics
        }
        self.latest_stage_a_finalization: StageAFinalizationResult | None = None
        self.latest_stage_b_finalization: StageBFinalizationResult | None = None
        self._stage_a_finalize_client = self.create_client(
            Trigger, STAGE_A_FINALIZE_SERVICE
        )
        self._stage_b_finalize_client = self.create_client(
            Trigger, STAGE_B_FINALIZE_SERVICE
        )
        self._diagnostic_subscriptions = [
            self.create_subscription(
                DiagnosticArray,
                topic,
                lambda message, diagnostic_topic=topic: (
                    self._on_pipeline_diagnostic(diagnostic_topic, message)
                ),
                diagnostic_qos,
            )
            for topic in diagnostic_topics
        ]

    def _on_clock(self, message: Clock) -> None:
        self.latest_clock_ns = (
            message.clock.sec * 1_000_000_000 + message.clock.nanosec
        )

    def _on_pipeline_diagnostic(
        self, topic: str, message: DiagnosticArray
    ) -> None:
        generation = self.pipeline_diagnostic_generations.get(topic, 0) + 1
        self.pipeline_diagnostic_generations[topic] = generation
        values: dict[str, str] = {}
        status_names = []
        status_levels = []
        status_messages = []
        for status in message.status:
            status_names.append(str(status.name))
            status_levels.append(_diagnostic_level_value(status.level))
            status_messages.append(str(status.message))
            for pair in status.values:
                values[str(pair.key)] = str(pair.value)
        self.pipeline_diagnostics[topic] = PipelineDiagnosticSnapshot(
            header_stamp_ns=(
                int(message.header.stamp.sec) * 1_000_000_000
                + int(message.header.stamp.nanosec)
            ),
            values=values,
            status_names=tuple(status_names),
            status_levels=tuple(status_levels),
            status_messages=tuple(status_messages),
            generation=generation,
        )

    def call(
        self,
        service_name: str,
        service_type: type,
        timeout_s: float = 30.0,
    ) -> object:
        client = self.create_client(service_type, service_name)
        deadline = time.monotonic() + timeout_s
        while not client.wait_for_service(timeout_sec=0.2):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"service unavailable: {service_name}")
        future = client.call_async(service_type.Request())
        remaining = max(0.1, deadline - time.monotonic())
        rclpy.spin_until_future_complete(self, future, timeout_sec=remaining)
        if not future.done() or future.exception() is not None:
            raise RuntimeError(f"service call failed: {service_name}")
        return future.result()

    def wait_for_clock(self, target_ns: int, timeout_s: float) -> int:
        deadline = time.monotonic() + timeout_s
        while (
            self.latest_clock_ns is None
            or self.latest_clock_ns < target_ns
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"/clock did not reach {target_ns}; "
                    f"latest={self.latest_clock_ns}"
                )
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.latest_clock_ns

    def wait_for_backward_clock(
        self, previous_ns: int, timeout_s: float
    ) -> int:
        """Wait until a newly started replay publishes an earlier epoch."""

        deadline = time.monotonic() + timeout_s
        while (
            self.latest_clock_ns is None
            or self.latest_clock_ns >= previous_ns
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "/clock did not enter the requested earlier replay epoch; "
                    f"previous={previous_ns}, latest={self.latest_clock_ns}"
                )
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.latest_clock_ns

    def clock_publishers(self) -> list[object]:
        return self.get_publishers_info_by_topic("/clock")

    def set_player_rate(
        self, service_name: str, rate: float, timeout_s: float = 30.0
    ) -> None:
        client = self.create_client(SetRate, service_name)
        deadline = time.monotonic() + timeout_s
        while not client.wait_for_service(timeout_sec=0.2):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"service unavailable: {service_name}")
        request = SetRate.Request()
        request.rate = rate
        future = client.call_async(request)
        remaining = max(0.1, deadline - time.monotonic())
        rclpy.spin_until_future_complete(self, future, timeout_sec=remaining)
        if not future.done() or future.exception() is not None:
            raise RuntimeError(f"service call failed: {service_name}")
        response = future.result()
        if not bool(getattr(response, "success", False)):
            raise RuntimeError(
                f"player rejected positive replay rate {rate}: {service_name}"
            )

    def poll_stage_a_finalization(
        self, timeout_s: float = 0.5
    ) -> StageAFinalizationResult:
        """Poll Stage A's idempotent EOF flush and exact counter snapshot."""

        if not self._stage_a_finalize_client.wait_for_service(timeout_sec=0.05):
            result = StageAFinalizationResult(
                success=False,
                snapshot=None,
                error="finalize service unavailable",
            )
            self.latest_stage_a_finalization = result
            return result
        future = self._stage_a_finalize_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_s)
        if not future.done():
            result = StageAFinalizationResult(
                success=False,
                snapshot=None,
                error="finalize service response timed out",
            )
            self.latest_stage_a_finalization = result
            return result
        exception = future.exception()
        if exception is not None:
            result = StageAFinalizationResult(
                success=False,
                snapshot=None,
                error=f"finalize service failed: {exception}",
            )
            self.latest_stage_a_finalization = result
            return result
        response = future.result()
        try:
            snapshot = json.loads(str(response.message))
        except (TypeError, ValueError) as error:
            result = StageAFinalizationResult(
                success=False,
                snapshot=None,
                error=f"finalize service returned invalid JSON: {error}",
            )
            self.latest_stage_a_finalization = result
            return result
        if not isinstance(snapshot, dict):
            result = StageAFinalizationResult(
                success=False,
                snapshot=None,
                error="finalize service JSON root is not an object",
            )
            self.latest_stage_a_finalization = result
            return result
        result = StageAFinalizationResult(
            success=bool(response.success),
            snapshot=snapshot,
        )
        self.latest_stage_a_finalization = result
        return result

    def poll_stage_b_finalization(
        self, timeout_s: float = 0.5
    ) -> StageBFinalizationResult:
        """Poll Stage B's idempotent pending-cloud drain snapshot."""

        if not self._stage_b_finalize_client.wait_for_service(timeout_sec=0.05):
            result = StageBFinalizationResult(
                success=False,
                snapshot=None,
                error="finalize service unavailable",
            )
            self.latest_stage_b_finalization = result
            return result
        future = self._stage_b_finalize_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_s)
        if not future.done():
            result = StageBFinalizationResult(
                success=False,
                snapshot=None,
                error="finalize service response timed out",
            )
            self.latest_stage_b_finalization = result
            return result
        exception = future.exception()
        if exception is not None:
            result = StageBFinalizationResult(
                success=False,
                snapshot=None,
                error=f"finalize service failed: {exception}",
            )
            self.latest_stage_b_finalization = result
            return result
        response = future.result()
        try:
            snapshot = json.loads(str(response.message))
        except (TypeError, ValueError) as error:
            result = StageBFinalizationResult(
                success=False,
                snapshot=None,
                error=f"finalize service returned invalid JSON: {error}",
            )
            self.latest_stage_b_finalization = result
            return result
        if not isinstance(snapshot, dict):
            result = StageBFinalizationResult(
                success=False,
                snapshot=None,
                error="finalize service JSON root is not an object",
            )
            self.latest_stage_b_finalization = result
            return result
        result = StageBFinalizationResult(
            success=bool(response.success),
            snapshot=snapshot,
        )
        self.latest_stage_b_finalization = result
        return result


def _pipeline_diagnostic_topics(pipeline: str) -> tuple[str, ...]:
    if pipeline not in PIPELINES:
        raise ValueError(f"unsupported pipeline: {pipeline}")
    topics = [STAGE_A_DIAGNOSTIC_TOPIC, STAGE_B_DIAGNOSTIC_TOPIC]
    if pipeline == "stage-c":
        topics.append(STAGE_C_DIAGNOSTIC_TOPIC)
    return tuple(topics)


def _capture_pipeline_diagnostic_baseline(
    controller: ReplayController,
    pipeline: str,
) -> PipelineDiagnosticBaseline:
    """Freeze latest counters/generations before releasing one replay window."""

    return PipelineDiagnosticBaseline(
        snapshots={
            topic: controller.pipeline_diagnostics.get(topic)
            for topic in _pipeline_diagnostic_topics(pipeline)
        },
        stage_a_finalization=getattr(
            controller, "latest_stage_a_finalization", None
        ),
        stage_b_finalization=getattr(
            controller, "latest_stage_b_finalization", None
        ),
    )


def _diagnostic_integer(
    snapshot: PipelineDiagnosticSnapshot,
    key: str,
    diagnostic_name: str,
    reasons: list[str],
) -> int | None:
    value = snapshot.values.get(key)
    if value is None:
        reasons.append(f"{diagnostic_name} diagnostic is missing {key!r}")
        return None
    try:
        return int(value)
    except ValueError:
        reasons.append(
            f"{diagnostic_name} diagnostic {key!r} is not an integer: "
            f"{value!r}"
        )
        return None


def _diagnostic_counter_deltas(
    diagnostic_name: str,
    current: PipelineDiagnosticSnapshot,
    baseline: PipelineDiagnosticSnapshot | None,
    keys: Sequence[str],
    reasons: list[str],
) -> dict[str, int | None]:
    deltas: dict[str, int | None] = {}
    for key in keys:
        current_value = _diagnostic_integer(
            current, key, diagnostic_name, reasons
        )
        if baseline is None:
            baseline_value = 0
        else:
            baseline_value = _diagnostic_integer(
                baseline, key, f"{diagnostic_name} baseline", reasons
            )
        if current_value is None or baseline_value is None:
            deltas[key] = None
            continue
        if current_value < baseline_value:
            reasons.append(
                f"{diagnostic_name} counter {key!r} decreased across window: "
                f"baseline={baseline_value}, current={current_value}"
            )
            deltas[key] = None
            continue
        deltas[key] = current_value - baseline_value
    return deltas


def _require_zero_deltas(
    diagnostic_name: str,
    deltas: Mapping[str, int | None],
    keys: Sequence[str],
    reasons: list[str],
) -> None:
    for key in keys:
        value = deltas.get(key)
        if value is not None and value != 0:
            reasons.append(
                f"{diagnostic_name} {key} delta must be zero, got {value}"
            )


def _reject_unattributed_diagnostic_levels(
    topic: str,
    snapshot: PipelineDiagnosticSnapshot,
    allowed_non_ok: set[tuple[str, int, str]],
    allowed_prefixes: tuple[tuple[str, int, str], ...],
    reasons: list[str],
) -> None:
    """Reject WARN/ERROR/STALE states not explained by allowed input limits."""

    if not snapshot.status_names:
        reasons.append(f"{topic} diagnostic contains no status entries")
        return
    if not (
        len(snapshot.status_names)
        == len(snapshot.status_levels)
        == len(snapshot.status_messages)
    ):
        reasons.append(f"{topic} diagnostic status metadata is inconsistent")
        return
    for name, level, message in zip(
        snapshot.status_names,
        snapshot.status_levels,
        snapshot.status_messages,
    ):
        if level == 0:
            continue
        if (name, level, message) in allowed_non_ok:
            continue
        if any(
            name == allowed_name
            and level == allowed_level
            and message.startswith(prefix)
            for allowed_name, allowed_level, prefix in allowed_prefixes
        ):
            continue
        reasons.append(
            f"{topic} has unattributed non-OK diagnostic: "
            f"name={name!r}, level={level}, message={message!r}"
        )


def _finalization_value(
    snapshot: Mapping[str, Any],
    path: Sequence[str],
    diagnostic_name: str,
    reasons: list[str],
) -> Any:
    value: Any = snapshot
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            reasons.append(
                f"{diagnostic_name} snapshot is missing "
                + ".".join(path)
            )
            return None
        value = value[key]
    return value


def _finalization_integer(
    snapshot: Mapping[str, Any],
    path: Sequence[str],
    diagnostic_name: str,
    reasons: list[str],
) -> int | None:
    value = _finalization_value(snapshot, path, diagnostic_name, reasons)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        reasons.append(
            f"{diagnostic_name} snapshot {'.'.join(path)} is not an integer: "
            f"{value!r}"
        )
        return None
    if value < 0:
        reasons.append(
            f"{diagnostic_name} snapshot {'.'.join(path)} is negative: {value}"
        )
        return None
    return value


def _stage_a_finalization_counters(
    finalization: StageAFinalizationResult,
    diagnostic_name: str,
    reasons: list[str],
) -> dict[str, int | None]:
    snapshot = finalization.snapshot
    if snapshot is None:
        reasons.append(
            f"{diagnostic_name} has no JSON snapshot: {finalization.error}"
        )
        return {}
    paths: dict[str, tuple[str, ...]] = {
        "synchronized_sets": ("synchronized_sets",),
        "processed_sets": ("processed_sets",),
        "published_output_sets": ("published_output_sets",),
        "processing_queue_drops": ("processing_queue", "drops"),
        "processing_errors": ("processing_errors",),
        "motion_compensation_dropped_sets": (
            "motion_compensation_dropped_sets",
        ),
        "odometry_wait_timeouts": ("odometry_wait_timeouts",),
        "receive_callbacks_started": ("receive_callbacks", "started"),
        "receive_callbacks_completed": ("receive_callbacks", "completed"),
        "eof_flush_events": ("eof_flush", "events"),
    }
    for sensor in ("front", "left", "right"):
        paths.update(
            {
                f"{sensor}.received_messages": ("received", sensor),
                f"{sensor}.frame_mismatches": ("frame_mismatches", sensor),
                f"{sensor}.sync_queue_overflow_drops": (
                    "sync_queue_overflow_drops",
                    sensor,
                ),
                f"{sensor}.sync_skew_drops": ("sync_skew_drops", sensor),
                f"{sensor}.eof_flushed_unmatched": (
                    "eof_flush",
                    "flushed_unmatched",
                    sensor,
                ),
            }
        )
    return {
        key: _finalization_integer(snapshot, path, diagnostic_name, reasons)
        for key, path in paths.items()
    }


def _stage_a_finalization_counter_deltas(
    current: StageAFinalizationResult,
    baseline: StageAFinalizationResult | None,
    reasons: list[str],
) -> dict[str, int | None]:
    current_values = _stage_a_finalization_counters(
        current, "Stage A finalizer", reasons
    )
    if baseline is None:
        baseline_values = {key: 0 for key in current_values}
    else:
        baseline_values = _stage_a_finalization_counters(
            baseline, "Stage A finalizer baseline", reasons
        )
    deltas: dict[str, int | None] = {}
    for key, current_value in current_values.items():
        baseline_value = baseline_values.get(key)
        if current_value is None or baseline_value is None:
            deltas[key] = None
            continue
        if current_value < baseline_value:
            reasons.append(
                f"Stage A finalizer counter {key!r} decreased across window: "
                f"baseline={baseline_value}, current={current_value}"
            )
            deltas[key] = None
            continue
        deltas[key] = current_value - baseline_value
    return deltas


def _stage_b_finalization_counter_deltas(
    current: StageBFinalizationResult,
    baseline: StageBFinalizationResult | None,
    reasons: list[str],
) -> dict[str, int | None]:
    paths = {
        "input_clouds": ("input_clouds",),
        "processed_frames": ("processed_frames",),
        "no_pose_frames": ("no_pose_frames",),
        "output_frames": ("output_frames",),
    }

    def values(
        result: StageBFinalizationResult,
        diagnostic_name: str,
    ) -> dict[str, int | None]:
        if result.snapshot is None:
            reasons.append(
                f"{diagnostic_name} has no JSON snapshot: {result.error}"
            )
            return {key: None for key in paths}
        return {
            key: _finalization_integer(
                result.snapshot, path, diagnostic_name, reasons
            )
            for key, path in paths.items()
        }

    current_values = values(current, "Stage B finalizer")
    baseline_values = (
        {key: 0 for key in paths}
        if baseline is None
        else values(baseline, "Stage B finalizer baseline")
    )
    deltas: dict[str, int | None] = {}
    for key in paths:
        current_value = current_values[key]
        baseline_value = baseline_values[key]
        if current_value is None or baseline_value is None:
            deltas[key] = None
        elif current_value < baseline_value:
            reasons.append(
                f"Stage B finalizer counter {key!r} decreased across window: "
                f"baseline={baseline_value}, current={current_value}"
            )
            deltas[key] = None
        else:
            deltas[key] = current_value - baseline_value
    return deltas


def _pipeline_closure_evaluation(
    controller: ReplayController,
    pipeline: str,
    expected_frames_lower_bound: int,
    baseline: PipelineDiagnosticBaseline,
    stage_a_finalization: StageAFinalizationResult,
    stage_b_finalization: StageBFinalizationResult,
) -> dict[str, Any]:
    """Evaluate one window's fresh A/B[/C] counter deltas and tail state."""

    if pipeline not in PIPELINES:
        raise ValueError(f"unsupported pipeline: {pipeline}")
    if (
        isinstance(expected_frames_lower_bound, bool)
        or not isinstance(expected_frames_lower_bound, int)
        or expected_frames_lower_bound <= 0
    ):
        raise ValueError("expected frame lower bound must be a positive integer")

    required_topics = _pipeline_diagnostic_topics(pipeline)
    if set(baseline.snapshots) != set(required_topics):
        raise ValueError("pipeline diagnostic baseline topics do not match pipeline")
    snapshots = controller.pipeline_diagnostics
    document = {
        topic: (
            snapshots[topic].document() if topic in snapshots else None
        )
        for topic in required_topics
    }
    # ``reasons`` block both completion paths. ``strict_reasons`` are fully
    # accounted input limitations: they forbid PASS, but may yield the
    # explicitly weaker SOURCE_LIMITED_COMPLETE classification.
    reasons = [
        f"no diagnostic received on {topic}"
        for topic in required_topics
        if topic not in snapshots
    ]
    strict_reasons: list[str] = []
    input_limited_details: dict[str, Any] = {
        "stage_a_sync_skew_drops_by_sensor": {},
        "stage_a_motion_compensation_dropped_sets": 0,
        "stage_a_odometry_wait_timeouts": 0,
        "stage_b_no_pose_frames": 0,
        "stage_b_odometry_wait_timeouts": 0,
        "stage_b_forced_without_pose": 0,
    }
    counter_deltas: dict[str, dict[str, int | None]] = {}
    for topic in required_topics:
        current = snapshots.get(topic)
        before = baseline.snapshots[topic]
        if current is None:
            continue
        baseline_generation = before.generation if before is not None else 0
        if current.generation <= baseline_generation:
            reasons.append(
                f"{topic} diagnostic generation did not advance: "
                f"baseline={baseline_generation}, current={current.generation}"
            )

    observed_synchronized_frames: int | None = None
    source_skew_drops_by_sensor: dict[str, int | None] = {}
    if not stage_a_finalization.success:
        reasons.append(
            "Stage A finalizer has not closed the replay window: "
            f"{stage_a_finalization.error}"
        )
    finalizer_snapshot = stage_a_finalization.snapshot
    stage_a_header_stamp_ns: int | None = None
    if finalizer_snapshot is not None:
        if finalizer_snapshot.get("schema_version") != 1:
            reasons.append(
                "Stage A finalizer schema_version must be 1, got "
                f"{finalizer_snapshot.get('schema_version')!r}"
            )
        if finalizer_snapshot.get("service") != STAGE_A_FINALIZE_SERVICE:
            reasons.append(
                "Stage A finalizer snapshot service identity is invalid: "
                f"{finalizer_snapshot.get('service')!r}"
            )
        if finalizer_snapshot.get("quiet") is not True:
            reasons.append("Stage A finalizer is not quiet")
        if finalizer_snapshot.get("closed") is not True:
            reasons.append("Stage A finalizer snapshot is not closed")
        output_stamp = _finalization_value(
            finalizer_snapshot,
            ("last_output_header_stamp_ns",),
            "Stage A finalizer",
            reasons,
        )
        if (
            isinstance(output_stamp, bool)
            or not isinstance(output_stamp, int)
            or output_stamp < 0
        ):
            reasons.append(
                "Stage A finalizer last_output_header_stamp_ns is not a "
                f"non-negative integer: {output_stamp!r}"
            )
        else:
            stage_a_header_stamp_ns = output_stamp

        stage_a_deltas = _stage_a_finalization_counter_deltas(
            stage_a_finalization,
            baseline.stage_a_finalization,
            reasons,
        )
        counter_deltas[STAGE_A_DIAGNOSTIC_TOPIC] = stage_a_deltas
        observed_synchronized_frames = stage_a_deltas.get("synchronized_sets")

        callbacks_active = _finalization_integer(
            finalizer_snapshot,
            ("receive_callbacks", "active"),
            "Stage A finalizer",
            reasons,
        )
        callbacks_started = _finalization_integer(
            finalizer_snapshot,
            ("receive_callbacks", "started"),
            "Stage A finalizer",
            reasons,
        )
        callbacks_completed = _finalization_integer(
            finalizer_snapshot,
            ("receive_callbacks", "completed"),
            "Stage A finalizer",
            reasons,
        )
        if callbacks_active is not None and callbacks_active != 0:
            reasons.append(
                f"Stage A receive callbacks are still active: {callbacks_active}"
            )
        if (
            callbacks_started is not None
            and callbacks_completed is not None
            and callbacks_started != callbacks_completed
        ):
            reasons.append(
                "Stage A receive callback accounting is open: "
                f"started={callbacks_started}, completed={callbacks_completed}"
            )

        for sensor in ("front", "left", "right"):
            received_delta = stage_a_deltas.get(
                f"{sensor}.received_messages"
            )
            overflow_delta = stage_a_deltas.get(
                f"{sensor}.sync_queue_overflow_drops"
            )
            skew_delta = stage_a_deltas.get(f"{sensor}.sync_skew_drops")
            source_skew_drops_by_sensor[sensor] = skew_delta
            if skew_delta is not None and skew_delta > 0:
                input_limited_details[
                    "stage_a_sync_skew_drops_by_sensor"
                ][sensor] = skew_delta
            if (
                received_delta is not None
                and received_delta < expected_frames_lower_bound
            ):
                reasons.append(
                    f"Stage A {sensor} received delta has not reached window "
                    f"lower bound {expected_frames_lower_bound}: "
                    f"{received_delta}"
                )
            if None not in (
                received_delta,
                observed_synchronized_frames,
                skew_delta,
                overflow_delta,
            ):
                assert received_delta is not None
                assert observed_synchronized_frames is not None
                assert skew_delta is not None
                assert overflow_delta is not None
                accounted = (
                    observed_synchronized_frames + skew_delta + overflow_delta
                )
                if received_delta != accounted:
                    reasons.append(
                        f"Stage A {sensor} input accounting is open: "
                        f"received_delta={received_delta}, "
                        f"synchronized_delta={observed_synchronized_frames}, "
                        f"skew_drop_delta={skew_delta}, "
                        f"overflow_drop_delta={overflow_delta}"
                    )

            depth = _finalization_integer(
                finalizer_snapshot,
                ("sync_queue_depths", sensor),
                "Stage A finalizer",
                reasons,
            )
            if depth is not None and depth != 0:
                reasons.append(
                    f"Stage A {sensor}.sync_queue_depth is not empty: {depth}"
                )

        processing_depth = _finalization_integer(
            finalizer_snapshot,
            ("processing_queue", "depth"),
            "Stage A finalizer",
            reasons,
        )
        processing_active = _finalization_integer(
            finalizer_snapshot,
            ("processing_queue", "active_sets"),
            "Stage A finalizer",
            reasons,
        )
        if processing_depth is not None and processing_depth != 0:
            reasons.append(
                "Stage A processing_queue_depth is not empty: "
                f"{processing_depth}"
            )
        if processing_active is not None and processing_active != 0:
            reasons.append(
                "Stage A processing_active_sets is not empty: "
                f"{processing_active}"
            )
        processed_delta = stage_a_deltas["processed_sets"]
        published_output_delta = stage_a_deltas["published_output_sets"]
        processing_drop_delta = stage_a_deltas["processing_queue_drops"]
        if None not in (observed_synchronized_frames, processed_delta):
            assert observed_synchronized_frames is not None
            assert processed_delta is not None
            if observed_synchronized_frames != processed_delta:
                reasons.append(
                    "Stage A processed accounting is not exact: "
                    f"synchronized_delta={observed_synchronized_frames}, "
                    f"processed_delta={processed_delta}"
                )
        if (
            observed_synchronized_frames is not None
            and published_output_delta is not None
            and observed_synchronized_frames != published_output_delta
        ):
            reasons.append(
                "Stage A published output accounting is not exact: "
                f"synchronized_delta={observed_synchronized_frames}, "
                f"published_output_delta={published_output_delta}"
            )

        forbidden_stage_a = [
            "processing_queue_drops",
            "processing_errors",
        ]
        forbidden_stage_a.extend(
            f"{sensor}.{suffix}"
            for sensor in ("front", "left", "right")
            for suffix in (
                "frame_mismatches",
                "sync_queue_overflow_drops",
            )
        )
        _require_zero_deltas(
            "Stage A", stage_a_deltas, forbidden_stage_a, reasons
        )
        motion_drop_delta = stage_a_deltas.get(
            "motion_compensation_dropped_sets"
        )
        stage_a_odom_timeout_delta = stage_a_deltas.get(
            "odometry_wait_timeouts"
        )
        if motion_drop_delta is not None and motion_drop_delta > 0:
            input_limited_details[
                "stage_a_motion_compensation_dropped_sets"
            ] = motion_drop_delta
        if (
            stage_a_odom_timeout_delta is not None
            and stage_a_odom_timeout_delta > 0
        ):
            input_limited_details["stage_a_odometry_wait_timeouts"] = (
                stage_a_odom_timeout_delta
            )
        if (
            motion_drop_delta is not None
            and stage_a_odom_timeout_delta is not None
            and motion_drop_delta != stage_a_odom_timeout_delta
        ):
            reasons.append(
                "Stage A odometry-limited accounting is not exact: "
                f"motion_drop_delta={motion_drop_delta}, "
                f"odometry_wait_timeout_delta={stage_a_odom_timeout_delta}"
            )

        skew_details = input_limited_details[
            "stage_a_sync_skew_drops_by_sensor"
        ]
        if skew_details:
            strict_reasons.append(
                "strict PASS requires zero Stage A sync skew drops; got "
                + json.dumps(skew_details, sort_keys=True)
            )
        if (
            motion_drop_delta is not None
            and stage_a_odom_timeout_delta is not None
            and motion_drop_delta > 0
            and motion_drop_delta == stage_a_odom_timeout_delta
        ):
            strict_reasons.append(
                "strict PASS requires zero Stage A "
                "motion_compensation_dropped_sets/odometry_wait_timeouts; "
                f"got {motion_drop_delta}"
            )

    stage_b_finalizer_deltas: dict[str, int | None] = {}
    stage_b_forced_without_pose: int | None = None
    if not stage_b_finalization.success:
        reasons.append(
            "Stage B finalizer has not closed the replay window: "
            f"{stage_b_finalization.error}"
        )
    stage_b_finalizer_snapshot = stage_b_finalization.snapshot
    if stage_b_finalizer_snapshot is None:
        reasons.append(
            "Stage B finalizer has no JSON snapshot: "
            f"{stage_b_finalization.error}"
        )
    else:
        if stage_b_finalizer_snapshot.get("schema_version") != 1:
            reasons.append(
                "Stage B finalizer schema_version must be 1, got "
                f"{stage_b_finalizer_snapshot.get('schema_version')!r}"
            )
        if stage_b_finalizer_snapshot.get("service") != STAGE_B_FINALIZE_SERVICE:
            reasons.append(
                "Stage B finalizer snapshot service identity is invalid: "
                f"{stage_b_finalizer_snapshot.get('service')!r}"
            )
        for flag in ("success", "quiet", "closed"):
            if stage_b_finalizer_snapshot.get(flag) is not True:
                reasons.append(f"Stage B finalizer snapshot {flag} is not true")
        pending_after = _finalization_integer(
            stage_b_finalizer_snapshot,
            ("pending_after",),
            "Stage B finalizer",
            reasons,
        )
        if pending_after is not None and pending_after != 0:
            reasons.append(
                f"Stage B finalizer pending_after is not zero: {pending_after}"
            )
        _finalization_integer(
            stage_b_finalizer_snapshot,
            ("pending_before",),
            "Stage B finalizer",
            reasons,
        )
        stage_b_forced_without_pose = _finalization_integer(
            stage_b_finalizer_snapshot,
            ("forced_without_pose",),
            "Stage B finalizer",
            reasons,
        )
        stage_b_finalizer_deltas = _stage_b_finalization_counter_deltas(
            stage_b_finalization,
            baseline.stage_b_finalization,
            reasons,
        )

    stage_b = snapshots.get(STAGE_B_DIAGNOSTIC_TOPIC)
    if stage_b is not None:
        stage_b_keys = (
            "input_clouds",
            "processed_frames",
            "output_frames",
            "no_pose_frames",
            "no_track_frames",
            "stale_track_frames",
            "ego_outside_track_frames",
            "frame_errors",
            "processing_errors",
            "odometry_frame_errors",
            "odometry_wait_timeouts",
            "pending_cloud_overflows",
            "pending_clouds_discarded_on_epoch_reset",
            "pending_clouds_finalized_on_epoch_reset",
        )
        stage_b_deltas = _diagnostic_counter_deltas(
            "Stage B",
            stage_b,
            baseline.snapshots[STAGE_B_DIAGNOSTIC_TOPIC],
            stage_b_keys,
            reasons,
        )
        counter_deltas[STAGE_B_DIAGNOSTIC_TOPIC] = stage_b_deltas
        for key in (
            "input_clouds",
            "processed_frames",
            "no_pose_frames",
            "output_frames",
        ):
            diagnostic_value = stage_b_deltas[key]
            finalizer_value = stage_b_finalizer_deltas.get(key)
            if (
                diagnostic_value is not None
                and finalizer_value is not None
                and diagnostic_value != finalizer_value
            ):
                reasons.append(
                    f"Stage B {key} diagnostic/finalizer delta mismatch: "
                    f"diagnostic={diagnostic_value}, "
                    f"finalizer={finalizer_value}"
                )
        for key in ("input_clouds", "output_frames"):
            value = stage_b_deltas[key]
            if (
                value is not None
                and observed_synchronized_frames is not None
                and value != observed_synchronized_frames
            ):
                reasons.append(
                    f"Stage B {key} delta {value} does not equal Stage A "
                    f"synchronized delta {observed_synchronized_frames}"
                )
        stage_b_input_delta = stage_b_deltas["input_clouds"]
        stage_b_processed_delta = stage_b_deltas["processed_frames"]
        stage_b_no_pose_delta = stage_b_deltas["no_pose_frames"]
        stage_b_odom_timeout_delta = stage_b_deltas[
            "odometry_wait_timeouts"
        ]
        if None not in (
            stage_b_input_delta,
            stage_b_processed_delta,
            stage_b_no_pose_delta,
        ):
            assert stage_b_input_delta is not None
            assert stage_b_processed_delta is not None
            assert stage_b_no_pose_delta is not None
            if stage_b_processed_delta + stage_b_no_pose_delta != (
                stage_b_input_delta
            ):
                reasons.append(
                    "Stage B processing accounting is not exact: "
                    f"processed_delta={stage_b_processed_delta}, "
                    f"no_pose_delta={stage_b_no_pose_delta}, "
                    f"input_delta={stage_b_input_delta}"
                )
            if stage_b_no_pose_delta > 0:
                input_limited_details["stage_b_no_pose_frames"] = (
                    stage_b_no_pose_delta
                )
        if (
            stage_b_odom_timeout_delta is not None
            and stage_b_odom_timeout_delta > 0
        ):
            input_limited_details["stage_b_odometry_wait_timeouts"] = (
                stage_b_odom_timeout_delta
            )
        if (
            stage_b_forced_without_pose is not None
            and stage_b_forced_without_pose > 0
        ):
            input_limited_details["stage_b_forced_without_pose"] = (
                stage_b_forced_without_pose
            )
        if None not in (
            stage_b_no_pose_delta,
            stage_b_odom_timeout_delta,
            stage_b_forced_without_pose,
        ):
            assert stage_b_no_pose_delta is not None
            assert stage_b_odom_timeout_delta is not None
            assert stage_b_forced_without_pose is not None
            accounted_no_pose = (
                stage_b_odom_timeout_delta + stage_b_forced_without_pose
            )
            if stage_b_no_pose_delta != accounted_no_pose:
                reasons.append(
                    "Stage B odometry-limited accounting is not exact: "
                    f"no_pose_delta={stage_b_no_pose_delta}, "
                    f"odometry_wait_timeout_delta={stage_b_odom_timeout_delta}, "
                    f"forced_without_pose={stage_b_forced_without_pose}"
                )
            elif stage_b_no_pose_delta > 0:
                strict_reasons.append(
                    "strict PASS requires zero Stage B no_pose/odometry "
                    f"limitations; got {stage_b_no_pose_delta}"
                )
        published_output_delta = (
            counter_deltas.get(STAGE_A_DIAGNOSTIC_TOPIC, {}).get(
                "published_output_sets"
            )
        )
        for key in ("input_clouds", "output_frames"):
            value = stage_b_deltas[key]
            if (
                value is not None
                and published_output_delta is not None
                and value != published_output_delta
            ):
                reasons.append(
                    f"Stage B {key} delta {value} does not equal Stage A "
                    f"published output delta {published_output_delta}"
                )
        pending = _diagnostic_integer(
            stage_b, "pending_cloud_depth", "Stage B", reasons
        )
        if pending is not None and pending != 0:
            reasons.append(f"Stage B pending_cloud_depth is not empty: {pending}")
        _require_zero_deltas(
            "Stage B",
            stage_b_deltas,
            (
                "frame_errors",
                "processing_errors",
                "no_track_frames",
                "stale_track_frames",
                "ego_outside_track_frames",
                "odometry_frame_errors",
                "pending_cloud_overflows",
                "pending_clouds_discarded_on_epoch_reset",
                "pending_clouds_finalized_on_epoch_reset",
            ),
            reasons,
        )

    if pipeline == "stage-c":
        stage_c = snapshots.get(STAGE_C_DIAGNOSTIC_TOPIC)
        if stage_c is not None:
            stage_c_keys = (
                "input_frames",
                "valid_frames",
                "output_frames",
                "adapter_errors",
                "processing_errors",
                "ui_selection_errors",
            )
            stage_c_deltas = _diagnostic_counter_deltas(
                "Stage C",
                stage_c,
                baseline.snapshots[STAGE_C_DIAGNOSTIC_TOPIC],
                stage_c_keys,
                reasons,
            )
            counter_deltas[STAGE_C_DIAGNOSTIC_TOPIC] = stage_c_deltas
            for key in ("input_frames", "valid_frames", "output_frames"):
                value = stage_c_deltas[key]
                if (
                    value is not None
                    and observed_synchronized_frames is not None
                    and value != observed_synchronized_frames
                ):
                    reasons.append(
                        f"Stage C {key} delta {value} does not equal Stage A "
                        f"synchronized delta {observed_synchronized_frames}"
                    )
            published_output_delta = (
                counter_deltas.get(STAGE_A_DIAGNOSTIC_TOPIC, {}).get(
                    "published_output_sets"
                )
            )
            for key in ("input_frames", "valid_frames", "output_frames"):
                value = stage_c_deltas[key]
                if (
                    value is not None
                    and published_output_delta is not None
                    and value != published_output_delta
                ):
                    reasons.append(
                        f"Stage C {key} delta {value} does not equal Stage A "
                        f"published output delta {published_output_delta}"
                    )
            _require_zero_deltas(
                "Stage C",
                stage_c_deltas,
                ("adapter_errors", "processing_errors", "ui_selection_errors"),
                reasons,
            )

    stage_a = snapshots.get(STAGE_A_DIAGNOSTIC_TOPIC)
    if stage_a is not None:
        stage_a_allowed: set[tuple[str, int, str]] = set()
        stage_a_prefixes: tuple[tuple[str, int, str], ...] = ()
        if input_limited_details["stage_a_sync_skew_drops_by_sensor"]:
            stage_a_allowed.add(
                (
                    "lidar_detection/point_cloud_segmentation",
                    1,
                    "three-LiDAR synchronization dropped input clouds",
                )
            )
        if (
            input_limited_details[
                "stage_a_motion_compensation_dropped_sets"
            ]
            > 0
        ):
            stage_a_prefixes = (
                (
                    "lidar_detection/point_cloud_segmentation",
                    2,
                    "motion compensation dropped synchronized set:",
                ),
            )
        _reject_unattributed_diagnostic_levels(
            STAGE_A_DIAGNOSTIC_TOPIC,
            stage_a,
            stage_a_allowed,
            stage_a_prefixes,
            reasons,
        )

    if stage_b is not None:
        stage_b_allowed: set[tuple[str, int, str]] = set()
        if input_limited_details["stage_b_no_pose_frames"] > 0:
            stage_b_allowed.add(
                (
                    "lidar_detection/vehicle_detection",
                    1,
                    "ego pose interpolation unavailable",
                )
            )
        _reject_unattributed_diagnostic_levels(
            STAGE_B_DIAGNOSTIC_TOPIC,
            stage_b,
            stage_b_allowed,
            (),
            reasons,
        )

    if pipeline == "stage-c":
        stage_c = snapshots.get(STAGE_C_DIAGNOSTIC_TOPIC)
        if stage_c is not None:
            _reject_unattributed_diagnostic_levels(
                STAGE_C_DIAGNOSTIC_TOPIC,
                stage_c,
                set(),
                (),
                reasons,
            )

    if stage_a_header_stamp_ns is not None:
        for downstream_topic in required_topics[1:]:
            downstream = snapshots.get(downstream_topic)
            if (
                downstream is not None
                and downstream.header_stamp_ns != stage_a_header_stamp_ns
            ):
                reasons.append(
                    f"{downstream_topic} header stamp "
                    f"{downstream.header_stamp_ns} does not equal Stage A "
                    f"{stage_a_header_stamp_ns}"
                )

    all_reasons = reasons + strict_reasons
    strict_closed = not all_reasons
    source_limited_complete = not reasons and bool(strict_reasons)
    classification = (
        "PASS"
        if strict_closed
        else (
            "SOURCE_LIMITED_COMPLETE"
            if source_limited_complete
            else "INCOMPLETE"
        )
    )
    source_audit_required = source_limited_complete
    return {
        "closed": strict_closed,
        "source_limited_complete": source_limited_complete,
        "completion_classification": classification,
        "pipeline": pipeline,
        "expected_frames_lower_bound": expected_frames_lower_bound,
        "observed_synchronized_frames": observed_synchronized_frames,
        "source_limited": source_limited_complete,
        "input_limited": bool(strict_reasons),
        "input_limited_details": input_limited_details,
        "source_attribution_verified": False,
        "source_audit_required": source_audit_required,
        "source_audit_status": (
            "EXTERNAL_RAW_MCAP_CORRELATION_REQUIRED"
            if source_audit_required
            else "NOT_REQUIRED"
        ),
        "source_skew_drops_by_sensor": source_skew_drops_by_sensor,
        "reasons": all_reasons,
        "blocking_reasons": reasons,
        "strict_reasons": strict_reasons,
        "baseline": baseline.document(),
        "counter_deltas": counter_deltas,
        "stage_a_finalization": stage_a_finalization.document(),
        "stage_b_finalization": stage_b_finalization.document(),
        "stage_b_finalizer_counter_deltas": stage_b_finalizer_deltas,
        "diagnostics": document,
    }


def _wait_for_pipeline_closure(
    controller: ReplayController,
    pipeline: str,
    expected_frames_lower_bound: int,
    baseline: PipelineDiagnosticBaseline,
    *,
    timeout_s: float = PIPELINE_CLOSURE_TIMEOUT_S,
    stability_s: float = PIPELINE_CLOSURE_STABILITY_S,
    monotonic: Callable[[], float] = time.monotonic,
    spin_once: Callable[..., None] = rclpy.spin_once,
    finalize_once: Callable[
        [ReplayController], StageAFinalizationResult
    ] | None = None,
    finalize_stage_b_once: Callable[
        [ReplayController], StageBFinalizationResult
    ] | None = None,
) -> dict[str, Any]:
    """Close Stage A, then Stage B, then verify fresh B/C diagnostics."""

    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("pipeline closure timeout must be finite and positive")
    if not math.isfinite(stability_s) or stability_s < 0.0:
        raise ValueError(
            "pipeline closure stability duration must be finite and non-negative"
        )
    deadline = monotonic() + timeout_s
    stable_since: float | None = None
    stable_signature: str | None = None
    last: dict[str, Any] | None = None
    while True:
        stage_a_finalization = (
            controller.poll_stage_a_finalization()
            if finalize_once is None
            else finalize_once(controller)
        )
        controller.latest_stage_a_finalization = stage_a_finalization
        stage_a_snapshot = stage_a_finalization.snapshot
        stage_a_closed = (
            stage_a_finalization.success
            and isinstance(stage_a_snapshot, Mapping)
            and stage_a_snapshot.get("quiet") is True
            and stage_a_snapshot.get("closed") is True
        )
        if stage_a_closed:
            stage_b_finalization = (
                controller.poll_stage_b_finalization()
                if finalize_stage_b_once is None
                else finalize_stage_b_once(controller)
            )
        else:
            stage_b_finalization = StageBFinalizationResult(
                success=False,
                snapshot=None,
                error="waiting for Stage A finalizer to close first",
            )
        controller.latest_stage_b_finalization = stage_b_finalization
        now = monotonic()
        last = _pipeline_closure_evaluation(
            controller,
            pipeline,
            expected_frames_lower_bound,
            baseline,
            stage_a_finalization,
            stage_b_finalization,
        )
        signature = json.dumps(
            {
                "diagnostics": last["diagnostics"],
                "stage_a_finalization": last["stage_a_finalization"],
                "stage_b_finalization": last["stage_b_finalization"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        if last["closed"] or last["source_limited_complete"]:
            if signature != stable_signature:
                stable_signature = signature
                stable_since = now
            elif (
                stable_since is not None
                and now - stable_since >= stability_s
            ):
                return last
        else:
            stable_signature = None
            stable_since = None

        if now >= deadline:
            raise TimeoutError(
                f"{pipeline} pipeline did not close within {timeout_s:.3f}s; "
                "last_snapshot="
                + json.dumps(last, sort_keys=True, separators=(",", ":"))
            )
        spin_once(
            controller,
            timeout_sec=min(
                PIPELINE_CLOSURE_SPIN_S,
                max(0.0, deadline - now),
            ),
        )


def _endpoint_fqn(endpoint: object) -> str:
    name = str(getattr(endpoint, "node_name", "")).strip("/")
    namespace = str(getattr(endpoint, "node_namespace", "/")).strip("/")
    parts = tuple(part for part in (namespace, name) if part)
    return "/" + "/".join(parts)


def _requires_backward_clock_observation(
    previous_clock_ns: int | None, pause_clock_ns: int
) -> bool:
    return (
        previous_clock_ns is not None
        and pause_clock_ns <= previous_clock_ns
    )


def _decoded_endpoints_ready(controller: ReplayController) -> bool:
    """Return true only when every replay publisher can see its consumer."""

    for topic in DECODED_TOPICS:
        publisher_nodes = {
            _endpoint_fqn(endpoint)
            for endpoint in controller.get_publishers_info_by_topic(topic)
        }
        subscription_nodes = {
            _endpoint_fqn(endpoint)
            for endpoint in controller.get_subscriptions_info_by_topic(topic)
        }
        if "/stage_b_lidar_player" not in publisher_nodes:
            return False
        if "/laguna_segmentation" not in subscription_nodes:
            return False
    return True


def _stage_c_endpoints_ready(controller: ReplayController) -> bool:
    """Require the complete A -> B -> C graph before releasing LiDAR."""

    required = (
        (
            "/lidar_detection/clustered_non_ground_points",
            "/laguna_segmentation",
            "/laguna_vehicle_detection",
        ),
        (
            "/lidar_detection/vehicle_detections",
            "/laguna_vehicle_detection",
            "/laguna_target_tracking",
        ),
    )
    for topic, publisher, subscriber in required:
        publisher_nodes = {
            _endpoint_fqn(endpoint)
            for endpoint in controller.get_publishers_info_by_topic(topic)
        }
        subscription_nodes = {
            _endpoint_fqn(endpoint)
            for endpoint in controller.get_subscriptions_info_by_topic(topic)
        }
        if publisher not in publisher_nodes or subscriber not in subscription_nodes:
            return False
    return True


def _pipeline_endpoints_ready(
    controller: ReplayController, pipeline: str
) -> bool:
    if not _decoded_endpoints_ready(controller):
        return False
    return pipeline == "stage-b" or _stage_c_endpoints_ready(controller)


def _wait_for_decoded_endpoints(
    controller: ReplayController,
    timeout_s: float,
    pipeline: str = "stage-b",
) -> None:
    """Wait for a stable pipeline graph before releasing volatile LiDAR."""

    deadline = time.monotonic() + timeout_s
    ready_since: float | None = None
    while time.monotonic() < deadline:
        if _pipeline_endpoints_ready(controller, pipeline):
            if ready_since is None:
                ready_since = time.monotonic()
            elif (
                time.monotonic() - ready_since
                >= DECODED_ENDPOINT_STABILITY_S
            ):
                return
        else:
            ready_since = None
        rclpy.spin_once(controller, timeout_sec=0.05)
    raise TimeoutError(
        f"{pipeline} DDS endpoints did not become stably matched"
    )


def _start_raw_player(
    window: ResolvedWindow,
    raw_bag: Path,
    log_path: Path,
    environment: dict[str, str],
    raw_topics: Sequence[str] = RAW_TOPICS,
    qos_path: Path | None = None,
) -> ManagedProcess:
    command = [
        "ros2",
        "bag",
        "play",
        "--input",
        str(raw_bag),
        "mcap",
        "--read-ahead-queue-size",
        "1000",
        "--rate",
        "1.0",
        "--start-offset",
        f"{window.raw_offset_s:.9f}",
        "--playback-duration",
        f"{window.raw_duration_s:.9f}",
        "--clock",
        "100",
        "--start-paused",
        "--disable-keyboard-controls",
    ]
    if qos_path is not None:
        command.extend(
            [
                "--qos-profile-overrides-path",
                str(qos_path),
            ]
        )
    command.extend(
        [
            "--topics",
            *raw_topics,
            "--remap",
            "__node:=stage_b_raw_player",
        ]
    )
    return ManagedProcess(command, log_path, environment)


def _start_decoded_player(
    window: ResolvedWindow,
    decoded_bag: Path,
    qos_path: Path,
    log_path: Path,
    environment: dict[str, str],
    replay_rate: float = 1.0,
    read_ahead_queue_size: int = DEFAULT_DECODED_READ_AHEAD_QUEUE_SIZE,
) -> ManagedProcess:
    read_ahead_queue_size = _validated_decoded_read_ahead_queue_size(
        read_ahead_queue_size
    )
    command = [
        "ros2",
        "bag",
        "play",
        "--input",
        str(decoded_bag),
        "mcap",
        "--read-ahead-queue-size",
        str(read_ahead_queue_size),
        "--rate",
        f"{replay_rate:.12g}",
        "--start-offset",
        f"{window.decoded_offset_s:.9f}",
        "--playback-duration",
        f"{window.duration_s:.9f}",
        "--start-paused",
        "--disable-keyboard-controls",
        "--qos-profile-overrides-path",
        str(qos_path),
        "--wait-for-all-acked",
        "10000",
        "--topics",
        *DECODED_TOPICS,
        "--remap",
        "__node:=stage_b_lidar_player",
    ]
    return ManagedProcess(command, log_path, environment)


def _start_recorder(
    output: Path,
    log_path: Path,
    environment: dict[str, str],
    output_topics: Sequence[str] = OUTPUT_TOPICS,
    visualization_topics: Sequence[str] = VISUALIZATION_TOPICS,
    node_name: str = "stage_b_formal_recorder",
) -> ManagedProcess:
    command = [
        "ros2",
        "bag",
        "record",
        "--storage",
        "mcap",
        "--storage-preset-profile",
        "zstd_fast",
        "--max-cache-size",
        str(RECORDER_CACHE_SIZE_BYTES),
        "--disable-keyboard-controls",
        "--node-name",
        node_name,
        "--output",
        str(output),
        "--topics",
        "/clock",
        *output_topics,
        *visualization_topics,
    ]
    return ManagedProcess(command, log_path, environment)


def _file_sha256(path: Path) -> str:
    """Return a full-file digest for one replay runtime dependency."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_file_provenance(
    path: Path | None, description: str
) -> dict[str, Any]:
    """Resolve and hash one optional ROS parameter-file override."""

    if path is None:
        return {
            "selection": "installed_launch_default",
            "original_path": None,
            "resolved_path": None,
            "size_bytes": None,
            "sha256": None,
            "hash_kind": None,
        }
    original_path = str(path)
    resolved_path = path.resolve(strict=True)
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"{description} is not a regular file: {resolved_path}"
        )
    return {
        "selection": "explicit_override",
        "original_path": original_path,
        "resolved_path": str(resolved_path),
        "size_bytes": resolved_path.stat().st_size,
        "sha256": _file_sha256(resolved_path),
        "hash_kind": "full-file SHA-256",
    }


def _segmentation_config_provenance(
    path: Path | None,
) -> dict[str, Any]:
    return _parameter_file_provenance(path, "segmentation config")


def _vehicle_detection_config_provenance(
    path: Path | None,
) -> dict[str, Any]:
    return _parameter_file_provenance(path, "vehicle detection config")


def _target_tracking_config_provenance(
    path: Path | None,
) -> dict[str, Any]:
    return _parameter_file_provenance(path, "target tracking config")


def _runtime_package_provenance(
    pipeline: str = "stage-b",
    execution_mode: str = "standalone",
) -> dict[str, Any]:
    """Bind a capture to every installed project binary used at runtime."""

    if pipeline not in PIPELINES:
        raise ValueError(f"unsupported pipeline: {pipeline}")
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"unsupported execution mode: {execution_mode}")
    if execution_mode == "composed" and pipeline != "stage-c":
        raise ValueError("composed execution requires --pipeline stage-c")
    completed = subprocess.run(
        ["ros2", "pkg", "prefix", "lidar_detection"],
        check=True,
        capture_output=True,
        text=True,
    )
    prefix_text = completed.stdout.strip()
    if not prefix_text:
        raise RuntimeError("ros2 pkg prefix lidar_detection returned no path")
    package_prefix = Path(prefix_text).resolve(strict=True)
    def identity(invoked_path: Path) -> dict[str, Any]:
        if not invoked_path.is_file():
            raise FileNotFoundError(
                f"installed lidar_detection runtime file is missing: "
                f"{invoked_path}"
            )
        resolved_path = invoked_path.resolve(strict=True)
        return {
            "invoked_path": str(invoked_path),
            "resolved_path": str(resolved_path),
            "size_bytes": resolved_path.stat().st_size,
            "sha256": _file_sha256(resolved_path),
            "hash_kind": "full-file SHA-256",
        }

    result = {
        "package": "lidar_detection",
        "package_prefix": str(package_prefix),
        "resolution_command": [
            "ros2",
            "pkg",
            "prefix",
            "lidar_detection",
        ],
    }
    if execution_mode == "standalone":
        executable_names = ["segmentation_node", "vehicle_detection_node"]
        if pipeline == "stage-c":
            executable_names.append("target_tracking_node")
        result["executables"] = {
            name: identity(
                package_prefix / "lib" / "lidar_detection" / name
            )
            for name in executable_names
        }
        return result

    component_registry_path = (
        package_prefix
        / "share"
        / "ament_index"
        / "resource_index"
        / "rclcpp_components"
        / "lidar_detection"
    )
    component_registry_identity = identity(component_registry_path)
    component_registry_text = component_registry_path.read_text(
        encoding="utf-8"
    )
    registry_mappings: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        component_registry_text.splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split(";", maxsplit=1)
        if len(fields) != 2 or not all(fields):
            raise RuntimeError(
                "invalid rclcpp_components registry entry at "
                f"{component_registry_path}:{line_number}"
            )
        plugin, relative_library = fields
        if plugin in registry_mappings:
            raise RuntimeError(
                f"duplicate component plugin in registry: {plugin}"
            )
        registry_mappings[plugin] = relative_library
    expected_mappings = {
        plugin: f"lib/lib{name}.so"
        for name, plugin in COMPONENT_PLUGINS.items()
    }
    if registry_mappings != expected_mappings:
        raise RuntimeError(
            "installed component registry does not match the expected "
            f"A/B/C plugins: expected={expected_mappings}, "
            f"actual={registry_mappings}"
        )
    components = {
        name: {
            **identity(package_prefix / registry_mappings[plugin]),
            "plugin": plugin,
            "registry_library": registry_mappings[plugin],
        }
        for name, plugin in COMPONENT_PLUGINS.items()
    }
    launch_path = (
        package_prefix
        / "share"
        / "lidar_detection"
        / "launch"
        / "laguna_tracking_composed.launch.py"
    )
    container_completed = subprocess.run(
        ["ros2", "pkg", "prefix", "rclcpp_components"],
        check=True,
        capture_output=True,
        text=True,
    )
    container_prefix_text = container_completed.stdout.strip()
    if not container_prefix_text:
        raise RuntimeError(
            "ros2 pkg prefix rclcpp_components returned no path"
        )
    container_prefix = Path(container_prefix_text).resolve(strict=True)
    container_path = (
        container_prefix
        / "lib"
        / "rclcpp_components"
        / "component_container_mt"
    )
    result.update(
        {
            "executables": {},
            "components": components,
            "component_registry": {
                **component_registry_identity,
                "format": "plugin;package-relative-library",
                "mappings": dict(sorted(registry_mappings.items())),
            },
            "launch_files": {
                "laguna_tracking_composed.launch.py": identity(launch_path)
            },
            "component_container": {
                "package": "rclcpp_components",
                "executable": "component_container_mt",
                "name": "laguna_detection_pipeline_mt",
                "package_prefix": str(container_prefix),
                "resolution_command": [
                    "ros2",
                    "pkg",
                    "prefix",
                    "rclcpp_components",
                ],
                "executable_identity": identity(container_path),
            },
        }
    )
    return result


def _stage_b_launch_command(
    segmentation_config: Mapping[str, Any],
    vehicle_detection_config: Mapping[str, Any] | None = None,
    minimum_ground_pair_distance_m_override: float | None = None,
    vertical_ground_cleanup_enabled_override: bool | None = None,
    vertical_ground_cleanup_maximum_height_m_override: float | None = None,
) -> tuple[str, ...]:
    """Build the exact integrated Stage-A/Stage-B launch invocation."""

    if vehicle_detection_config is None:
        vehicle_detection_config = _vehicle_detection_config_provenance(None)
    command = [
        "ros2",
        "launch",
        "lidar_detection",
        "laguna_detection.launch.py",
        "use_sim_time:=true",
    ]
    if segmentation_config["selection"] == "explicit_override":
        command.append(
            "stage_a_params_file:="
            + str(segmentation_config["resolved_path"])
        )
    if vehicle_detection_config["selection"] == "explicit_override":
        command.append(
            "stage_b_params_file:="
            + str(vehicle_detection_config["resolved_path"])
        )
    if minimum_ground_pair_distance_m_override is not None:
        command.append(
            "minimum_ground_pair_distance_m_override:="
            + repr(minimum_ground_pair_distance_m_override)
        )
    if vertical_ground_cleanup_enabled_override is not None:
        if not isinstance(vertical_ground_cleanup_enabled_override, bool):
            raise ValueError(
                "vertical ground cleanup enabled override must be boolean"
            )
        command.append(
            "vertical_ground_cleanup_enabled_override:="
            + (
                "true"
                if vertical_ground_cleanup_enabled_override
                else "false"
            )
        )
    if vertical_ground_cleanup_maximum_height_m_override is not None:
        if (
            isinstance(
                vertical_ground_cleanup_maximum_height_m_override, bool
            )
            or not isinstance(
                vertical_ground_cleanup_maximum_height_m_override,
                (int, float),
            )
            or not math.isfinite(
                vertical_ground_cleanup_maximum_height_m_override
            )
        ):
            raise ValueError(
                "vertical ground cleanup maximum-height override must be "
                "finite"
            )
        command.append(
            "vertical_ground_cleanup_maximum_height_m_override:="
            + repr(vertical_ground_cleanup_maximum_height_m_override)
        )
    return tuple(command)


def _pipeline_launch_command(
    pipeline: str,
    segmentation_config: Mapping[str, Any],
    vehicle_detection_config: Mapping[str, Any],
    target_tracking_config: Mapping[str, Any],
    execution_mode: str = "standalone",
    minimum_ground_pair_distance_m_override: float | None = None,
    vertical_ground_cleanup_enabled_override: bool | None = None,
    vertical_ground_cleanup_maximum_height_m_override: float | None = None,
) -> tuple[str, ...]:
    """Build the exact A/B or A/B/C launch invocation."""

    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"unsupported execution mode: {execution_mode}")
    if pipeline == "stage-b":
        if execution_mode != "standalone":
            raise ValueError("composed execution requires --pipeline stage-c")
        return _stage_b_launch_command(
            segmentation_config,
            vehicle_detection_config,
            minimum_ground_pair_distance_m_override,
            vertical_ground_cleanup_enabled_override,
            vertical_ground_cleanup_maximum_height_m_override,
        )
    if pipeline != "stage-c":
        raise ValueError(f"unsupported pipeline: {pipeline}")
    if minimum_ground_pair_distance_m_override is not None:
        raise ValueError(
            "minimum ground-pair distance override is available only for "
            "the standalone Stage-A/Stage-B replay"
        )
    if vertical_ground_cleanup_enabled_override is not None:
        raise ValueError(
            "vertical ground cleanup enabled override is available only for "
            "the standalone Stage-A/Stage-B replay"
        )
    if vertical_ground_cleanup_maximum_height_m_override is not None:
        raise ValueError(
            "vertical ground cleanup maximum-height override is available "
            "only for the standalone Stage-A/Stage-B replay"
        )
    command = [
        "ros2",
        "launch",
        "lidar_detection",
        (
            "laguna_tracking.launch.py"
            if execution_mode == "standalone"
            else "laguna_tracking_composed.launch.py"
        ),
        "use_sim_time:=true",
    ]
    for argument_name, provenance in (
        ("stage_a_params_file", segmentation_config),
        ("stage_b_params_file", vehicle_detection_config),
        ("stage_c_params_file", target_tracking_config),
    ):
        if provenance["selection"] == "explicit_override":
            command.append(
                f"{argument_name}:={provenance['resolved_path']}"
            )
    return tuple(command)


def _pipeline_output_topics(pipeline: str) -> tuple[str, ...]:
    if pipeline == "stage-b":
        return OUTPUT_TOPICS
    if pipeline == "stage-c":
        return OUTPUT_TOPICS + STAGE_C_OUTPUT_TOPICS
    raise ValueError(f"unsupported pipeline: {pipeline}")


def _window_provenance(
    window: Window | ResolvedWindow,
) -> dict[str, Any]:
    provenance = {
        "decoded_offset_s": window.decoded_offset_s,
        "duration_s": window.duration_s,
    }
    if isinstance(window, ResolvedWindow):
        provenance.update(
            {
                "raw_offset_s": window.raw_offset_s,
                "decoded_nominal_start_ns": window.decoded_nominal_start_ns,
                "pause_clock_ns": window.pause_clock_ns,
                "raw_duration_s": window.raw_duration_s,
                "expected_frames": window.expected_frames,
            }
        )
    return provenance


def _bag_summary_provenance(summary: BagSummary) -> dict[str, Any]:
    return {
        "uri": summary.uri,
        "storage_identifier": summary.storage_identifier,
        "start_ns": summary.start_ns,
        "duration_ns": summary.duration_ns,
        "end_ns": summary.end_ns,
        "message_count": summary.message_count,
        "topics": {
            topic: {
                "message_type": entry.message_type,
                "message_count": entry.message_count,
                "serialization_format": entry.serialization_format,
            }
            for topic, entry in sorted(summary.topics.items())
        },
    }


def _capture_report(
    arguments: argparse.Namespace,
    segmentation_config: Mapping[str, Any],
    vehicle_detection_config: Mapping[str, Any] | None = None,
    target_tracking_config: Mapping[str, Any] | None = None,
    runtime_package: Mapping[str, Any] | None = None,
    replay_plan: ReplayPlan | None = None,
) -> dict[str, Any]:
    pipeline = getattr(arguments, "pipeline", "stage-b")
    execution_mode = getattr(arguments, "execution_mode", "standalone")
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"unsupported execution mode: {execution_mode}")
    if execution_mode == "composed" and pipeline != "stage-c":
        raise ValueError("composed execution requires --pipeline stage-c")
    if vehicle_detection_config is None:
        vehicle_detection_config = _vehicle_detection_config_provenance(None)
    if target_tracking_config is None:
        target_tracking_config = _target_tracking_config_provenance(None)
    if runtime_package is None:
        runtime_package = _runtime_package_provenance(
            pipeline, execution_mode
        )
    repository = arguments.repository.resolve()
    visualization_topics = (
        VISUALIZATION_TOPICS
        if pipeline == "stage-b"
        and not bool(
            getattr(arguments, "exclude_stage_a_visualization", False)
        )
        else ()
    )
    raw_topics = list(RAW_TOPICS)
    if bool(getattr(arguments, "include_review_topics", False)):
        raw_topics.extend(REVIEW_RAW_TOPICS)
    minimum_ground_pair_distance_m_override = getattr(
        arguments, "minimum_ground_pair_distance_m_override", None
    )
    vertical_ground_cleanup_enabled_override = getattr(
        arguments, "vertical_ground_cleanup_enabled_override", None
    )
    vertical_ground_cleanup_maximum_height_m_override = getattr(
        arguments,
        "vertical_ground_cleanup_maximum_height_m_override",
        None,
    )
    decoded_read_ahead_queue_size = _validated_decoded_read_ahead_queue_size(
        getattr(
            arguments,
            "decoded_read_ahead_queue_size",
            DEFAULT_DECODED_READ_AHEAD_QUEUE_SIZE,
        )
    )
    stage_a_parameter_overrides = {}
    if minimum_ground_pair_distance_m_override is not None:
        stage_a_parameter_overrides[GROUND_PAIR_DISTANCE_PARAMETER] = (
            minimum_ground_pair_distance_m_override
        )
    if vertical_ground_cleanup_enabled_override is not None:
        if not isinstance(vertical_ground_cleanup_enabled_override, bool):
            raise ValueError(
                "vertical ground cleanup enabled override must be boolean"
            )
        stage_a_parameter_overrides[
            VERTICAL_GROUND_CLEANUP_ENABLED_PARAMETER
        ] = vertical_ground_cleanup_enabled_override
    if vertical_ground_cleanup_maximum_height_m_override is not None:
        if (
            isinstance(
                vertical_ground_cleanup_maximum_height_m_override, bool
            )
            or not isinstance(
                vertical_ground_cleanup_maximum_height_m_override,
                (int, float),
            )
            or not math.isfinite(
                vertical_ground_cleanup_maximum_height_m_override
            )
        ):
            raise ValueError(
                "vertical ground cleanup maximum-height override must be "
                "finite"
            )
        stage_a_parameter_overrides[
            VERTICAL_GROUND_CLEANUP_MAXIMUM_HEIGHT_PARAMETER
        ] = vertical_ground_cleanup_maximum_height_m_override
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "artifact_kind": (
            REPORT_ARTIFACT_KIND
            if pipeline == "stage-b"
            else STAGE_C_REPORT_ARTIFACT_KIND
        ),
        "pipeline": pipeline,
        "execution_mode": execution_mode,
        "execution_status": "NOT_RUN",
        "capture_completed": False,
        "accepted": False,
        "output_bag": str(arguments.output.resolve()),
        "inputs": {
            "raw_bag": str(arguments.raw_bag.resolve()),
            "decoded_bag": str(arguments.decoded_bag.resolve()),
            "reliable_qos": str(
                (
                    repository
                    / "config/laguna_replay_reliable_qos.yaml"
                ).resolve()
            ),
        },
        "runtime_binding": {
            "segmentation_config": dict(segmentation_config),
            "vehicle_detection_config": dict(vehicle_detection_config),
            "target_tracking_config": dict(target_tracking_config),
            "stage_a_parameter_overrides": stage_a_parameter_overrides,
            "decoded_read_ahead_queue_size": decoded_read_ahead_queue_size,
            "decoded_read_ahead_queue_contract": (
                "exact ros2 bag play --read-ahead-queue-size used by every "
                "clock-less decoded three-LiDAR player window"
            ),
            "runtime_package": dict(runtime_package),
            "launch_command": list(
                _pipeline_launch_command(
                    pipeline,
                    segmentation_config,
                    vehicle_detection_config,
                    target_tracking_config,
                    execution_mode,
                    minimum_ground_pair_distance_m_override,
                    vertical_ground_cleanup_enabled_override,
                    vertical_ground_cleanup_maximum_height_m_override,
                )
            ),
            "parameter_transport": (
                "laguna_tracking_composed.launch.py parameter files -> "
                "ComposableNode parameters for LagunaSegmentationNode, "
                "VehicleDetectionNode, and TargetTrackingNode"
                if execution_mode == "composed"
                else (
                    (
                        "laguna_detection.launch.py"
                        if pipeline == "stage-b"
                        else "laguna_tracking.launch.py"
                    )
                    + " stage_a_params_file -> "
                    "laguna_segmentation.launch.py params_file -> "
                    "segmentation_node --ros-args --params-file; "
                    + (
                        "laguna_detection.launch.py"
                        if pipeline == "stage-b"
                        else "laguna_tracking.launch.py"
                    )
                    + " stage_b_params_file -> vehicle_detection_node "
                    "--ros-args --params-file"
                    + (
                        ""
                        if pipeline == "stage-b"
                        else "; laguna_tracking.launch.py "
                        "stage_c_params_file -> target_tracking_node "
                        "--ros-args --params-file"
                    )
                )
            ),
            "inter_stage_transport": (
                "rclcpp_intra_process"
                if execution_mode == "composed"
                else "dds_inter_process"
            ),
            "inter_stage_transport_contract": (
                "Stage A, B, and C share component_container_mt with "
                "use_intra_process_comms=true; the A->B PointCloud2 and B->C "
                "PointCloud2 edges retain their original topic names, message "
                "schemas, QoS declarations, headers, and payload construction"
                if execution_mode == "composed"
                else "standalone nodes retain the original DDS process edges"
            ),
            "replay_clock_headroom_s": PREFILL_CLOCK_HEADROOM_S,
            "replay_clock_headroom_contract": (
                "decoded scan-start stamp + complete 99.2 ms scan + future "
                "odometry bracket; offline replay adapter only"
            ),
            "replayed_raw_topics": raw_topics,
            "review_topic_contract": (
                "optional tracked-object and TF topics are published only "
                "for the independent visualization frontend and have no "
                "subscriber edge into Stage A, B, or C"
            ),
            "decoded_endpoint_stability_s": DECODED_ENDPOINT_STABILITY_S,
            "decoded_endpoint_stability_contract": (
                "all three rosbag publishers and every required A/B"
                + ("/C" if pipeline == "stage-c" else "")
                + " publisher/subscriber edge remain visible while both "
                "players are paused before volatile PointCloud2 release"
            ),
            "pipeline_closure_stability_s": PIPELINE_CLOSURE_STABILITY_S,
            "pipeline_closure_timeout_s": PIPELINE_CLOSURE_TIMEOUT_S,
            "stage_a_finalize_service": STAGE_A_FINALIZE_SERVICE,
            "pipeline_closure_contract": (
                "each window requires fresh A/B"
                + ("/C" if pipeline == "stage-c" else "")
                + " diagnostic generations; the idempotent Stage A finalizer "
                "must report a quiet, flushed, drained JSON snapshot; its "
                "per-window input, skew, synchronization, and processing "
                "counters must close with no non-source drops/errors; "
                "downstream frame deltas must equal the observed synchronized "
                "delta and final header stamps must exactly match before "
                "normal SIGINT"
            ),
            "recorder_cache_size_bytes": RECORDER_CACHE_SIZE_BYTES,
            "recorder_cache_contract": (
                "large enough to avoid a mid-window rosbag2 cache flush; "
                "result MCAP receive-time gaps must represent the live "
                "publisher path rather than recorder I/O"
            ),
            "recorded_output_topics": list(
                _pipeline_output_topics(pipeline)
            ),
            "recorded_visualization_topics": list(visualization_topics),
            "stage_a_visualization_recording": (
                "excluded_by_explicit_cli"
                if pipeline == "stage-b" and not visualization_topics
                else (
                    "recorded"
                    if pipeline == "stage-b"
                    else "not_applicable_to_stage_c_capture"
                )
            ),
        },
        "windows": [
            _window_provenance(window)
            for window in (
                replay_plan.windows
                if replay_plan is not None
                else arguments.window
            )
        ],
    }
    if replay_plan is not None:
        report["inputs"]["timing_contract"] = {
            "source": "rosbag2 MCAP metadata",
            "raw": _bag_summary_provenance(replay_plan.raw),
            "decoded": _bag_summary_provenance(replay_plan.decoded),
            "overlap_start_ns": replay_plan.overlap_start_ns,
            "overlap_end_ns": replay_plan.overlap_end_ns,
            "overlap_fraction": replay_plan.overlap_fraction,
            "minimum_pair_overlap_fraction": (
                MIN_OBVIOUS_PAIR_OVERLAP_FRACTION
            ),
            "raw_prefill_s": RAW_PREFILL_S,
            "raw_postroll_s": RAW_POSTROLL_S,
            "decoded_frame_period_ns": replay_plan.decoded_frame_period_ns,
            "expected_frames": replay_plan.expected_frames,
        }
    return report


def _write_json_atomic(path: Path, document: Mapping[str, Any]) -> None:
    """Create one report atomically without overwriting prior evidence."""

    output = path.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(
        f".{output.name}.{os.getpid()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def _verify_result_counts(
    output: Path,
    observed_frames: int,
    output_topics: Sequence[str] = OUTPUT_TOPICS,
    expected_epoch_resets: int = 0,
) -> dict[str, int]:
    if (
        isinstance(expected_epoch_resets, bool)
        or not isinstance(expected_epoch_resets, int)
        or expected_epoch_resets < 0
    ):
        raise ValueError("expected epoch resets must be a non-negative integer")
    metadata_path = output / "metadata.yaml"
    if not metadata_path.is_file():
        raise RuntimeError(f"finalized metadata missing: {metadata_path}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    information = metadata["rosbag2_bagfile_information"]
    counts = {
        item["topic_metadata"]["name"]: int(item["message_count"])
        for item in information["topics_with_message_count"]
    }
    missing = [topic for topic in output_topics if topic not in counts]
    wrong = {
        topic: counts.get(topic)
        for topic in output_topics
        if counts.get(topic)
        != observed_frames
        + (
            expected_epoch_resets
            if topic in EPOCH_CLEANUP_TOPICS
            else 0
        )
    }
    if missing or wrong:
        raise RuntimeError(
            f"result topic accounting failed: missing={missing}, wrong={wrong}"
        )
    if counts.get("/clock", 0) <= 0:
        raise RuntimeError("result contains no /clock messages")
    return counts


def _confirm_decoded_player_resumed(
    controller: ReplayController,
    future: object,
    decoded_log: Path,
) -> None:
    """Accept a lost service reply only after observing the player state.

    Under replay load, rosbag2 can execute ``Resume`` but time out while
    returning the service response.  Treating that transport-level reply loss
    as a replay failure truncated an otherwise healthy window.  Prefer the
    service result, then query ``IsPaused`` through a fresh client.  The exact
    rosbag2 resume log is only a fallback when the state query itself is
    unavailable.
    """

    done = bool(getattr(future, "done")())
    exception = getattr(future, "exception")() if done else None
    if done and exception is None:
        return
    try:
        paused = controller.call(
            "/stage_b_lidar_player/is_paused", IsPaused, timeout_s=5.0
        )
    except Exception as state_error:
        try:
            _wait_for_text(decoded_log, "Resuming play.", 2.0)
        except Exception as log_error:
            raise RuntimeError("failed to resume decoded player") from log_error
        return
    if bool(getattr(paused, "paused", True)):
        raise RuntimeError("failed to resume decoded player") from exception


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        choices=PIPELINES,
        default="stage-b",
        help=(
            "stage-b preserves the sealed A/B runner; stage-c launches A/B/C "
            "directly from the same original raw + decoded bags"
        ),
    )
    parser.add_argument(
        "--execution-mode",
        choices=EXECUTION_MODES,
        default="standalone",
        help=(
            "standalone preserves the existing node processes; composed is "
            "an explicit Stage-C-only A/B/C component_container_mt path with "
            "intra-process communication"
        ),
    )
    parser.add_argument("--raw-bag", type=Path, required=True)
    parser.add_argument("--decoded-bag", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="result MCAP path; required unless --live-only is selected",
    )
    parser.add_argument(
        "--log-directory",
        type=Path,
        help=(
            "new directory for player and launch logs; required with "
            "--live-only and otherwise derived from --output"
        ),
    )
    parser.add_argument(
        "--window",
        type=parse_window,
        action="append",
        required=True,
        help="decoded OFFSET_SECONDS:DURATION_SECONDS; repeatable",
    )
    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--segmentation-config",
        type=Path,
        help=(
            "optional Stage-A parameter file; resolved and passed through "
            "laguna_detection.launch.py as stage_a_params_file"
        ),
    )
    parser.add_argument(
        "--minimum-ground-pair-distance-m-override",
        type=parse_non_negative_finite_float,
        help=(
            "optional standalone Stage-A/Stage-B audit override for "
            "segmentation.minimum_ground_pair_distance_m; the canonical "
            "Stage-A parameter file remains unchanged"
        ),
    )
    parser.add_argument(
        "--vertical-ground-cleanup-enabled-override",
        type=parse_explicit_bool,
        help=(
            "optional standalone Stage-A/Stage-B audit override for "
            "merge.vertical_ground_cleanup.enabled; must be exactly true or "
            "false and leaves the canonical Stage-A parameter file unchanged"
        ),
    )
    parser.add_argument(
        "--vertical-ground-cleanup-maximum-height-m-override",
        type=parse_finite_float,
        help=(
            "optional standalone Stage-A/Stage-B audit override for "
            "merge.vertical_ground_cleanup.maximum_ground_height_m; the "
            "signed height is expressed in base_link and leaves the "
            "canonical Stage-A parameter file unchanged"
        ),
    )
    parser.add_argument(
        "--stage-b-config",
        type=Path,
        help=(
            "optional Stage-B parameter file; resolved and passed through "
            "laguna_detection.launch.py as stage_b_params_file"
        ),
    )
    parser.add_argument(
        "--stage-c-config",
        type=Path,
        help=(
            "Stage-C parameter file; required and hashed when "
            "--pipeline stage-c"
        ),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        help=(
            "optional JSON capture report with the resolved Stage-A config "
            "path, SHA-256, exact launch command, and replay windows"
        ),
    )
    parser.add_argument("--ready-timeout-s", type=float, default=60.0)
    parser.add_argument(
        "--active-replay-rate",
        type=parse_positive_finite_float,
        default=1.0,
        help=(
            "rate used after the raw prefill pause for both players; raw "
            "prefill remains at 1x so slow ROS-time evidence is practical"
        ),
    )
    parser.add_argument(
        "--decoded-read-ahead-queue-size",
        type=parse_positive_int,
        default=DEFAULT_DECODED_READ_AHEAD_QUEUE_SIZE,
        help=(
            "serialized-message prefetch queue passed to each decoded rosbag2 "
            "player; larger queues reduce giant-MCAP scheduling starvation"
        ),
    )
    parser.add_argument(
        "--decoded-head-start-wall-s",
        type=parse_non_negative_finite_float,
        default=0.0,
        help=(
            "audit-only wall-time lead for the clock-less decoded player "
            "after causal raw prefill; zero preserves formal replay ordering"
        ),
    )
    parser.add_argument(
        "--expected-epoch-resets",
        type=parse_non_negative_int,
        default=0,
        help=(
            "audit-only number of expected replay epoch resets; each reset "
            "adds one cleanup sample on the three vehicle visualization "
            "topics, while zero preserves formal topic accounting"
        ),
    )
    parser.add_argument(
        "--live-only",
        action="store_true",
        help=(
            "run the original raw and decoded bags through online A/B/C "
            "without starting ros2 bag record or creating a result MCAP"
        ),
    )
    parser.add_argument(
        "--include-review-topics",
        action="store_true",
        help=(
            "also replay original /perception/tracked_objects, /tf, and "
            "/tf_static for a separate live visualization frontend; these "
            "topics never enter Stage A/B/C"
        ),
    )
    parser.add_argument(
        "--exclude-stage-a-visualization",
        action="store_true",
        help=(
            "do not subscribe the result recorder to segmented_points, "
            "non_ground_points, or cluster_markers; the Stage-A compact "
            "cluster cloud, all A/B/C algorithm outputs, and diagnostics "
            "remain recorded"
        ),
    )
    return parser


def run(
    arguments: argparse.Namespace,
    *,
    segmentation_config: Mapping[str, Any] | None = None,
    vehicle_detection_config: Mapping[str, Any] | None = None,
    target_tracking_config: Mapping[str, Any] | None = None,
    replay_plan: ReplayPlan | None = None,
) -> dict[str, int]:
    pipeline = getattr(arguments, "pipeline", "stage-b")
    execution_mode = getattr(arguments, "execution_mode", "standalone")
    if pipeline not in PIPELINES:
        raise ValueError(f"unsupported pipeline: {pipeline}")
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"unsupported execution mode: {execution_mode}")
    if execution_mode == "composed" and pipeline != "stage-c":
        raise ValueError("composed execution requires --pipeline stage-c")
    repository = arguments.repository.resolve()
    live_only = bool(getattr(arguments, "live_only", False))
    output_argument = getattr(arguments, "output", None)
    log_directory_argument = getattr(arguments, "log_directory", None)
    if live_only:
        if output_argument is not None:
            raise ValueError("--output must be omitted with --live-only")
        if log_directory_argument is None:
            raise ValueError("--log-directory is required with --live-only")
        output: Path | None = None
        log_directory = log_directory_argument.resolve()
    else:
        if output_argument is None:
            raise ValueError("--output is required unless --live-only is used")
        if log_directory_argument is not None:
            raise ValueError(
                "--log-directory is only valid together with --live-only"
            )
        output = output_argument.resolve()
        log_directory = output.parent / f"{output.name}_run_logs"
    raw_bag = arguments.raw_bag.resolve()
    decoded_bag = arguments.decoded_bag.resolve()
    active_replay_rate = float(
        getattr(arguments, "active_replay_rate", 1.0)
    )
    if not math.isfinite(active_replay_rate) or active_replay_rate <= 0.0:
        raise ValueError("active replay rate must be finite and positive")
    decoded_read_ahead_queue_size = _validated_decoded_read_ahead_queue_size(
        getattr(
            arguments,
            "decoded_read_ahead_queue_size",
            DEFAULT_DECODED_READ_AHEAD_QUEUE_SIZE,
        )
    )
    decoded_head_start_wall_s = float(
        getattr(arguments, "decoded_head_start_wall_s", 0.0)
    )
    if (
        not math.isfinite(decoded_head_start_wall_s)
        or decoded_head_start_wall_s < 0.0
    ):
        raise ValueError(
            "decoded head-start wall duration must be finite and non-negative"
        )
    expected_epoch_resets = getattr(arguments, "expected_epoch_resets", 0)
    if (
        isinstance(expected_epoch_resets, bool)
        or not isinstance(expected_epoch_resets, int)
        or expected_epoch_resets < 0
    ):
        raise ValueError("expected epoch resets must be a non-negative integer")
    if expected_epoch_resets > 0 and pipeline != "stage-b":
        raise ValueError("expected epoch resets are available only for stage-b")
    qos_path = repository / "config/laguna_replay_reliable_qos.yaml"
    if segmentation_config is None:
        segmentation_config = _segmentation_config_provenance(
            getattr(arguments, "segmentation_config", None)
        )
    if vehicle_detection_config is None:
        vehicle_detection_config = _vehicle_detection_config_provenance(
            getattr(arguments, "stage_b_config", None)
        )
    if target_tracking_config is None:
        target_tracking_config = _target_tracking_config_provenance(
            getattr(arguments, "stage_c_config", None)
        )
    output_topics = _pipeline_output_topics(pipeline)
    raw_topics = RAW_TOPICS
    if bool(getattr(arguments, "include_review_topics", False)):
        raw_topics = RAW_TOPICS + REVIEW_RAW_TOPICS
    visualization_topics = (
        VISUALIZATION_TOPICS
        if pipeline == "stage-b"
        and not bool(
            getattr(arguments, "exclude_stage_a_visualization", False)
        )
        else ()
    )
    recorder_node_name = (
        "stage_b_formal_recorder"
        if pipeline == "stage-b"
        else "stage_abc_formal_recorder"
    )
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite result: {output}")
    if log_directory.exists():
        raise FileExistsError(
            f"refusing to overwrite logs: {log_directory}"
        )
    for source in (raw_bag, decoded_bag, qos_path):
        if not source.exists():
            raise FileNotFoundError(source)
    if "ROS_DOMAIN_ID" not in os.environ:
        raise RuntimeError("set an isolated ROS_DOMAIN_ID explicitly")
    if replay_plan is None:
        replay_plan = _prepare_replay_plan(
            raw_bag, decoded_bag, arguments.window
        )
    elif (
        replay_plan.raw.uri != str(raw_bag)
        or replay_plan.decoded.uri != str(decoded_bag)
    ):
        raise RuntimeError(
            "replay plan input paths do not match --raw-bag/--decoded-bag"
        )

    log_directory.parent.mkdir(parents=True, exist_ok=True)
    log_directory.mkdir(parents=False)
    environment = dict(os.environ)
    children: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    launch: ManagedProcess | None = None

    rclpy.init(args=[])
    controller = ReplayController(pipeline)
    try:
        critical_names = {
            "/stage_b_raw_player",
            "/stage_b_lidar_player",
            "/laguna_segmentation",
            "/laguna_vehicle_detection",
        }
        if not live_only:
            critical_names.add(f"/{recorder_node_name}")
        if pipeline == "stage-c":
            critical_names.add("/laguna_target_tracking")
        if execution_mode == "composed":
            critical_names.add("/laguna_detection_pipeline_mt")
        existing = {
            f"{namespace.rstrip('/')}/{name}".replace("//", "/")
            for name, namespace in controller.get_node_names_and_namespaces()
        }
        conflicts = sorted(existing & critical_names)
        if conflicts:
            raise RuntimeError(f"critical ROS nodes already exist: {conflicts}")

        launch_log = log_directory / "launch.log"
        launch = ManagedProcess(
            _pipeline_launch_command(
                pipeline,
                segmentation_config,
                vehicle_detection_config,
                target_tracking_config,
                execution_mode,
                getattr(
                    arguments,
                    "minimum_ground_pair_distance_m_override",
                    None,
                ),
                getattr(
                    arguments,
                    "vertical_ground_cleanup_enabled_override",
                    None,
                ),
                getattr(
                    arguments,
                    "vertical_ground_cleanup_maximum_height_m_override",
                    None,
                ),
            ),
            launch_log,
            environment,
        )
        children.append(launch)
        ready_texts = ["Stage B 2D detector ready"]
        if pipeline == "stage-c":
            ready_texts.append("Stage C ready:")
        for ready_text in ready_texts:
            _wait_for_text(
                launch_log,
                ready_text,
                arguments.ready_timeout_s,
            )

        recorder_log = log_directory / "record.log"
        metadata_frame_lower_bound = 0
        observed_frames = 0
        source_limited_windows: list[dict[str, Any]] = []
        window_closure_summaries: list[dict[str, Any]] = []
        for index, window in enumerate(replay_plan.windows):
            accepted_before = _text_count(
                launch_log, "Accepted paired track model stamp"
            )
            raw = _start_raw_player(
                window,
                raw_bag,
                log_directory / f"raw_{index:02d}.log",
                environment,
                raw_topics,
                (
                    qos_path
                    if bool(
                        getattr(arguments, "include_review_topics", False)
                    )
                    else None
                ),
            )
            children.append(raw)
            clock_before_resume = controller.latest_clock_ns
            controller.call(
                "/stage_b_raw_player/resume", Resume, timeout_s=30.0
            )
            if _requires_backward_clock_observation(
                clock_before_resume, window.pause_clock_ns
            ):
                assert clock_before_resume is not None
                controller.wait_for_backward_clock(
                    clock_before_resume,
                    timeout_s=max(45.0, window.raw_duration_s + 15.0),
                )
            controller.wait_for_clock(
                window.pause_clock_ns,
                timeout_s=max(45.0, window.raw_duration_s + 15.0),
            )
            controller.call("/stage_b_raw_player/pause", Pause)
            paused = controller.call(
                "/stage_b_raw_player/is_paused", IsPaused
            )
            if not bool(getattr(paused, "paused", False)):
                raise RuntimeError("raw player did not enter paused state")
            # Keep the formal 1x path byte-for-byte compatible with rosbag2
            # versions that do not expose SetRate.  The service is an
            # audit-only dependency when a non-default replay rate is
            # explicitly requested.
            if active_replay_rate != 1.0:
                controller.set_player_rate(
                    "/stage_b_raw_player/set_rate", active_replay_rate
                )
            _wait_for_text(
                launch_log,
                "Accepted paired track model stamp",
                10.0,
                minimum_occurrences=accepted_before + 1,
            )

            if recorder is None and not live_only:
                assert output is not None
                recorder = _start_recorder(
                    output,
                    recorder_log,
                    environment,
                    output_topics=output_topics,
                    visualization_topics=visualization_topics,
                    node_name=recorder_node_name,
                )
                children.append(recorder)
                _wait_for_text(
                    recorder_log,
                    "All requested topics are subscribed",
                    30.0,
                )

            decoded = _start_decoded_player(
                window,
                decoded_bag,
                qos_path,
                log_directory / f"decoded_{index:02d}.log",
                environment,
                replay_rate=active_replay_rate,
                read_ahead_queue_size=decoded_read_ahead_queue_size,
            )
            children.append(decoded)
            # Waiting for its resume service proves that the clock-less decoded
            # player is fully initialized before the causal raw clock moves.
            decoded_resume = controller.create_client(
                Resume, "/stage_b_lidar_player/resume"
            )
            if not decoded_resume.wait_for_service(timeout_sec=30.0):
                raise TimeoutError("decoded player resume service unavailable")
            _wait_for_decoded_endpoints(
                controller, timeout_s=30.0, pipeline=pipeline
            )

            publishers = controller.clock_publishers()
            if len(publishers) != 1:
                raise RuntimeError(
                    f"/clock must have exactly one publisher, got "
                    f"{len(publishers)}"
                )
            # Snapshot cumulative authoritative counters before releasing the
            # new LiDAR epoch. An early finalizer poll is intentionally
            # side-effect free when its one-second quiet condition is unmet.
            controller.latest_stage_a_finalization = (
                controller.poll_stage_a_finalization()
            )
            controller.latest_stage_b_finalization = (
                controller.poll_stage_b_finalization()
            )
            diagnostic_baseline = _capture_pipeline_diagnostic_baseline(
                controller, pipeline
            )
            if decoded_head_start_wall_s > 0.0:
                future = decoded_resume.call_async(Resume.Request())
                rclpy.spin_until_future_complete(
                    controller, future, timeout_sec=5.0
                )
                _confirm_decoded_player_resumed(
                    controller, future, decoded.log_path
                )
                time.sleep(decoded_head_start_wall_s)
                controller.call("/stage_b_raw_player/resume", Resume)
            else:
                # Preserve the formal replay release ordering exactly.
                controller.call("/stage_b_raw_player/resume", Resume)
                future = decoded_resume.call_async(Resume.Request())
                rclpy.spin_until_future_complete(
                    controller, future, timeout_sec=5.0
                )
                _confirm_decoded_player_resumed(
                    controller, future, decoded.log_path
                )

            active_timeout_scale = 1.0 / min(active_replay_rate, 1.0)
            decoded_code = decoded.wait(
                window.duration_s * active_timeout_scale + 60.0
            )
            raw_code = raw.wait(
                window.raw_duration_s * active_timeout_scale + 60.0
            )
            if decoded_code != 0 or raw_code != 0:
                raise RuntimeError(
                    f"player failed: raw={raw_code}, decoded={decoded_code}"
                )
            closure = _wait_for_pipeline_closure(
                controller,
                pipeline,
                window.expected_frames,
                diagnostic_baseline,
            )
            observed_window_frames = closure["observed_synchronized_frames"]
            if not isinstance(observed_window_frames, int):
                raise RuntimeError(
                    "closed pipeline returned no observed synchronized count"
                )
            metadata_frame_lower_bound += window.expected_frames
            observed_frames += observed_window_frames
            window_summary = {
                "window_index": index,
                "metadata_frame_lower_bound": window.expected_frames,
                "observed_synchronized_frames": observed_window_frames,
                "strict_closed": closure["closed"],
                "source_limited_complete": closure[
                    "source_limited_complete"
                ],
                "completion_classification": closure[
                    "completion_classification"
                ],
                "source_limited": closure["source_limited"],
                "input_limited_details": closure[
                    "input_limited_details"
                ],
                "source_attribution_verified": closure[
                    "source_attribution_verified"
                ],
                "source_audit_required": closure[
                    "source_audit_required"
                ],
                "source_audit_status": closure["source_audit_status"],
                "source_skew_drops_by_sensor": closure[
                    "source_skew_drops_by_sensor"
                ],
            }
            window_closure_summaries.append(window_summary)
            if closure["source_limited"]:
                source_limited_windows.append(window_summary)

        setattr(
            arguments,
            "pipeline_window_closures",
            window_closure_summaries,
        )
        completion_classification = (
            "SOURCE_LIMITED_COMPLETE"
            if source_limited_windows
            else "PASS"
        )
        setattr(
            arguments,
            "pipeline_completion_classification",
            completion_classification,
        )

        if live_only:
            launch.interrupt()
            return {
                "metadata_frame_lower_bound": metadata_frame_lower_bound,
                "observed_semantic_frames": observed_frames,
                "completion_classification": completion_classification,
                "strict_accepted": not source_limited_windows,
                "source_limited_complete": bool(source_limited_windows),
                "source_limited": bool(source_limited_windows),
                "source_attribution_verified": False,
                "source_audit_required": bool(source_limited_windows),
                "source_audit_status": (
                    "EXTERNAL_RAW_MCAP_CORRELATION_REQUIRED"
                    if source_limited_windows
                    else "NOT_REQUIRED"
                ),
                "source_limited_windows": source_limited_windows,
                "window_closures": window_closure_summaries,
            }
        if recorder is None or output is None:
            raise RuntimeError("no recorder was started")
        recorder.interrupt()
        launch.interrupt()
        counts = _verify_result_counts(
            output,
            observed_frames,
            output_topics,
            expected_epoch_resets,
        )
        return counts
    finally:
        for child in reversed(children):
            child.interrupt()
        controller.destroy_node()
        rclpy.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    report: dict[str, Any] | None = None
    try:
        if arguments.live_only and arguments.output_report is not None:
            raise ValueError(
                "--output-report is unavailable with --live-only because "
                "no result MCAP is captured"
            )
        if not arguments.live_only and arguments.output is None:
            raise ValueError(
                "--output is required unless --live-only is selected"
            )
        if (
            arguments.output_report is not None
            and arguments.output_report.resolve().exists()
        ):
            raise FileExistsError(
                "refusing to overwrite report: "
                f"{arguments.output_report.resolve()}"
            )
        segmentation_config = _segmentation_config_provenance(
            arguments.segmentation_config
        )
        if (
            arguments.pipeline == "stage-c"
            and arguments.segmentation_config is None
        ):
            raise ValueError(
                "--segmentation-config is required for a Stage C capture so "
                "the exact Stage A parameters can be hashed"
            )
        if arguments.stage_b_config is None:
            raise ValueError(
                "--stage-b-config is required for an accepted capture so the "
                "exact detector parameters can be hashed"
            )
        if (
            arguments.minimum_ground_pair_distance_m_override is not None
            and arguments.segmentation_config is None
        ):
            raise ValueError(
                "--segmentation-config is required with "
                "--minimum-ground-pair-distance-m-override so the canonical "
                "Stage-A parameters can be hashed"
            )
        if (
            arguments.vertical_ground_cleanup_enabled_override is not None
            and arguments.segmentation_config is None
        ):
            raise ValueError(
                "--segmentation-config is required with "
                "--vertical-ground-cleanup-enabled-override so the canonical "
                "Stage-A parameters can be hashed"
            )
        if (
            arguments.vertical_ground_cleanup_maximum_height_m_override
            is not None
            and arguments.segmentation_config is None
        ):
            raise ValueError(
                "--segmentation-config is required with "
                "--vertical-ground-cleanup-maximum-height-m-override so "
                "the canonical Stage-A parameters can be hashed"
            )
        if (
            arguments.minimum_ground_pair_distance_m_override is not None
            and (
                arguments.pipeline != "stage-b"
                or arguments.execution_mode != "standalone"
            )
        ):
            raise ValueError(
                "--minimum-ground-pair-distance-m-override is available "
                "only with --pipeline stage-b --execution-mode standalone"
            )
        if (
            arguments.vertical_ground_cleanup_enabled_override is not None
            and (
                arguments.pipeline != "stage-b"
                or arguments.execution_mode != "standalone"
            )
        ):
            raise ValueError(
                "--vertical-ground-cleanup-enabled-override is available "
                "only with --pipeline stage-b --execution-mode standalone"
            )
        if (
            arguments.vertical_ground_cleanup_maximum_height_m_override
            is not None
            and (
                arguments.pipeline != "stage-b"
                or arguments.execution_mode != "standalone"
            )
        ):
            raise ValueError(
                "--vertical-ground-cleanup-maximum-height-m-override is "
                "available only with --pipeline stage-b "
                "--execution-mode standalone"
            )
        vehicle_detection_config = _vehicle_detection_config_provenance(
            arguments.stage_b_config
        )
        if arguments.pipeline == "stage-c" and arguments.stage_c_config is None:
            raise ValueError(
                "--stage-c-config is required for a Stage C capture so the "
                "exact tracker parameters can be hashed"
            )
        target_tracking_config = _target_tracking_config_provenance(
            arguments.stage_c_config
        )
        replay_plan = _prepare_replay_plan(
            arguments.raw_bag,
            arguments.decoded_bag,
            arguments.window,
        )
        runtime_package = (
            _runtime_package_provenance()
            if (
                arguments.pipeline == "stage-b"
                and arguments.execution_mode == "standalone"
            )
            else _runtime_package_provenance(
                arguments.pipeline, arguments.execution_mode
            )
        )
        if not arguments.live_only:
            report = _capture_report(
                arguments,
                segmentation_config,
                vehicle_detection_config,
                target_tracking_config,
                runtime_package,
                replay_plan,
            )
        counts = run(
            arguments,
            segmentation_config=segmentation_config,
            vehicle_detection_config=vehicle_detection_config,
            target_tracking_config=target_tracking_config,
            replay_plan=replay_plan,
        )
    except Exception as error:
        if arguments.output_report is not None:
            if report is None:
                report = {
                    "schema_version": REPORT_SCHEMA_VERSION,
                    "artifact_kind": (
                        REPORT_ARTIFACT_KIND
                        if arguments.pipeline == "stage-b"
                        else STAGE_C_REPORT_ARTIFACT_KIND
                    ),
                    "pipeline": arguments.pipeline,
                    "execution_mode": arguments.execution_mode,
                    "execution_status": "PREFLIGHT_FAILED",
                    "capture_completed": False,
                    "accepted": False,
                    "output_bag": (
                        str(arguments.output.resolve())
                        if arguments.output is not None
                        else None
                    ),
                    "segmentation_config_original_path": (
                        str(arguments.segmentation_config)
                        if arguments.segmentation_config is not None
                        else None
                    ),
                    "vehicle_detection_config_original_path": (
                        str(arguments.stage_b_config)
                        if arguments.stage_b_config is not None
                        else None
                    ),
                    "target_tracking_config_original_path": (
                        str(arguments.stage_c_config)
                        if arguments.stage_c_config is not None
                        else None
                    ),
                }
            else:
                report["execution_status"] = "CAPTURE_FAILED"
            report["failure"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            try:
                _write_json_atomic(arguments.output_report, report)
            except FileExistsError:
                pass
        print(
            f"{arguments.pipeline} replay failed: {error}",
            file=sys.stderr,
        )
        return 1
    if arguments.live_only:
        print(
            yaml.safe_dump(
                {
                    "completed": True,
                    "mode": "live_only",
                    "result_bag_created": False,
                    "metadata_frame_lower_bound": counts[
                        "metadata_frame_lower_bound"
                    ],
                    "observed_semantic_frames": counts[
                        "observed_semantic_frames"
                    ],
                    "completion_classification": counts[
                        "completion_classification"
                    ],
                    "strict_accepted": counts["strict_accepted"],
                    "source_limited_complete": counts[
                        "source_limited_complete"
                    ],
                    "source_limited": counts["source_limited"],
                    "source_attribution_verified": counts[
                        "source_attribution_verified"
                    ],
                    "source_audit_required": counts[
                        "source_audit_required"
                    ],
                    "source_audit_status": counts[
                        "source_audit_status"
                    ],
                    "source_limited_windows": counts[
                        "source_limited_windows"
                    ],
                    "window_closures": counts["window_closures"],
                    "log_directory": str(
                        arguments.log_directory.resolve()
                    ),
                },
                sort_keys=True,
            )
        )
        return 0
    if report is not None:
        completion_classification = getattr(
            arguments, "pipeline_completion_classification", "PASS"
        )
        successful_capture = {
            "execution_status": "CAPTURE_COMPLETE",
            "capture_completed": True,
            "accepted": completion_classification == "PASS",
            "completion_classification": completion_classification,
            "source_limited_complete": (
                completion_classification == "SOURCE_LIMITED_COMPLETE"
            ),
            "source_attribution_verified": False,
            "source_audit_required": (
                completion_classification == "SOURCE_LIMITED_COMPLETE"
            ),
            "source_audit_status": (
                "EXTERNAL_RAW_MCAP_CORRELATION_REQUIRED"
                if completion_classification == "SOURCE_LIMITED_COMPLETE"
                else "NOT_REQUIRED"
            ),
            "topic_counts": dict(sorted(counts.items())),
            "window_closures": getattr(
                arguments, "pipeline_window_closures", []
            ),
        }
        if arguments.pipeline == "stage-c":
            successful_capture.update(
                {
                    "acceptance_scope": "capture_accounting_only",
                    "stage_c_accepted": False,
                }
            )
        report.update(successful_capture)
        if arguments.output_report is not None:
            _write_json_atomic(arguments.output_report, report)
    print(
        yaml.safe_dump(
            {
                "accepted": getattr(
                    arguments,
                    "pipeline_completion_classification",
                    "PASS",
                )
                == "PASS",
                "completion_classification": getattr(
                    arguments,
                    "pipeline_completion_classification",
                    "PASS",
                ),
                "topic_counts": counts,
                "window_closures": getattr(
                    arguments, "pipeline_window_closures", []
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
