#!/usr/bin/env python3
"""Run causally aligned Laguna Stage-A/Stage-B replay windows.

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
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Mapping, Sequence

import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from rosbag2_interfaces.srv import IsPaused, Pause, Resume
from rosgraph_msgs.msg import Clock


RAW_START_NS = 1_785_083_352_701_183_774
DECODED_START_NS = 1_785_083_375_421_596_000
RAW_OFFSET_DELTA_S = 9.92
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

RAW_TOPICS = (
    "/localization/global/odom",
    "/bmp/actual_path",
    "/bmp/left_boundary",
    "/bmp/right_boundary",
)
DECODED_TOPICS = (
    "/luminar_front/points",
    "/luminar_left/points",
    "/luminar_right/points",
)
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
VISUALIZATION_TOPICS = (
    "/lidar_detection/segmented_points",
    "/lidar_detection/non_ground_points",
    "/lidar_detection/cluster_markers",
)
REPORT_SCHEMA_VERSION = 1
REPORT_ARTIFACT_KIND = "stage_b_window_replay_capture_report"


@dataclass(frozen=True)
class Window:
    """One decoded-LiDAR source window."""

    decoded_offset_s: float
    duration_s: float

    @property
    def raw_offset_s(self) -> float:
        return self.decoded_offset_s + RAW_OFFSET_DELTA_S

    @property
    def decoded_nominal_start_ns(self) -> int:
        return DECODED_START_NS + round(self.decoded_offset_s * 1.0e9)

    @property
    def pause_clock_ns(self) -> int:
        return self.decoded_nominal_start_ns + round(
            PREFILL_CLOCK_HEADROOM_S * 1.0e9
        )

    @property
    def raw_duration_s(self) -> float:
        raw_absolute_start_s = (
            RAW_START_NS / 1.0e9 + self.raw_offset_s
        )
        decoded_absolute_start_s = self.decoded_nominal_start_ns / 1.0e9
        raw_lead_s = decoded_absolute_start_s - raw_absolute_start_s
        return raw_lead_s + self.duration_s + RAW_POSTROLL_S


def parse_window(value: str) -> Window:
    """Parse OFFSET:DURATION and reject unsafe/non-positive values."""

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
    decoded_end_ns = DECODED_START_NS + round((offset + duration) * 1.0e9)
    if decoded_end_ns > 1_785_085_022_701_953_143:
        raise argparse.ArgumentTypeError("window extends beyond decoded bag")
    return Window(offset, duration)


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


class ReplayController(Node):
    """ROS graph controller for deterministic player pause/resume."""

    def __init__(self) -> None:
        super().__init__("stage_b_window_controller")
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.latest_clock_ns: int | None = None
        self.create_subscription(Clock, "/clock", self._on_clock, qos)

    def _on_clock(self, message: Clock) -> None:
        self.latest_clock_ns = (
            message.clock.sec * 1_000_000_000 + message.clock.nanosec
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

    def clock_publishers(self) -> list[object]:
        return self.get_publishers_info_by_topic("/clock")


def _endpoint_fqn(endpoint: object) -> str:
    name = str(getattr(endpoint, "node_name", "")).strip("/")
    namespace = str(getattr(endpoint, "node_namespace", "/")).strip("/")
    parts = tuple(part for part in (namespace, name) if part)
    return "/" + "/".join(parts)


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


def _wait_for_decoded_endpoints(
    controller: ReplayController, timeout_s: float
) -> None:
    """Wait for a stable DDS graph before releasing volatile LiDAR samples."""

    deadline = time.monotonic() + timeout_s
    ready_since: float | None = None
    while time.monotonic() < deadline:
        if _decoded_endpoints_ready(controller):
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
        "decoded LiDAR DDS endpoints did not become stably matched"
    )


def _start_raw_player(
    window: Window,
    raw_bag: Path,
    log_path: Path,
    environment: dict[str, str],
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
        "--topics",
        *RAW_TOPICS,
        "--remap",
        "__node:=stage_b_raw_player",
    ]
    return ManagedProcess(command, log_path, environment)


def _start_decoded_player(
    window: Window,
    decoded_bag: Path,
    qos_path: Path,
    log_path: Path,
    environment: dict[str, str],
) -> ManagedProcess:
    command = [
        "ros2",
        "bag",
        "play",
        "--input",
        str(decoded_bag),
        "mcap",
        "--read-ahead-queue-size",
        "60",
        "--rate",
        "1.0",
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
        "536870912",
        "--disable-keyboard-controls",
        "--node-name",
        "stage_b_formal_recorder",
        "--output",
        str(output),
        "--topics",
        "/clock",
        *OUTPUT_TOPICS,
        *VISUALIZATION_TOPICS,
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


def _runtime_package_provenance() -> dict[str, Any]:
    """Bind a capture to the installed executables resolved by this shell."""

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
    executables: dict[str, Any] = {}
    for name in ("segmentation_node", "vehicle_detection_node"):
        invoked_path = package_prefix / "lib" / "lidar_detection" / name
        if not invoked_path.is_file():
            raise FileNotFoundError(
                f"installed lidar_detection executable is missing: "
                f"{invoked_path}"
            )
        resolved_path = invoked_path.resolve(strict=True)
        executables[name] = {
            "invoked_path": str(invoked_path),
            "resolved_path": str(resolved_path),
            "size_bytes": resolved_path.stat().st_size,
            "sha256": _file_sha256(resolved_path),
            "hash_kind": "full-file SHA-256",
        }
    return {
        "package": "lidar_detection",
        "package_prefix": str(package_prefix),
        "resolution_command": [
            "ros2",
            "pkg",
            "prefix",
            "lidar_detection",
        ],
        "executables": executables,
    }


def _stage_b_launch_command(
    segmentation_config: Mapping[str, Any],
    vehicle_detection_config: Mapping[str, Any] | None = None,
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
    return tuple(command)


def _window_provenance(window: Window) -> dict[str, Any]:
    return {
        "decoded_offset_s": window.decoded_offset_s,
        "duration_s": window.duration_s,
        "raw_offset_s": window.raw_offset_s,
        "decoded_nominal_start_ns": window.decoded_nominal_start_ns,
        "pause_clock_ns": window.pause_clock_ns,
        "raw_duration_s": window.raw_duration_s,
    }


def _capture_report(
    arguments: argparse.Namespace,
    segmentation_config: Mapping[str, Any],
    vehicle_detection_config: Mapping[str, Any] | None = None,
    runtime_package: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if vehicle_detection_config is None:
        vehicle_detection_config = _vehicle_detection_config_provenance(None)
    if runtime_package is None:
        runtime_package = _runtime_package_provenance()
    repository = arguments.repository.resolve()
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "artifact_kind": REPORT_ARTIFACT_KIND,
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
            "runtime_package": dict(runtime_package),
            "launch_command": list(
                _stage_b_launch_command(
                    segmentation_config, vehicle_detection_config
                )
            ),
            "parameter_transport": (
                "laguna_detection.launch.py stage_a_params_file -> "
                "laguna_segmentation.launch.py params_file -> "
                "segmentation_node --ros-args --params-file; "
                "laguna_detection.launch.py stage_b_params_file -> "
                "vehicle_detection_node --ros-args --params-file"
            ),
            "replay_clock_headroom_s": PREFILL_CLOCK_HEADROOM_S,
            "replay_clock_headroom_contract": (
                "decoded scan-start stamp + complete 99.2 ms scan + future "
                "odometry bracket; offline replay adapter only"
            ),
            "decoded_endpoint_stability_s": DECODED_ENDPOINT_STABILITY_S,
            "decoded_endpoint_stability_contract": (
                "all three rosbag publishers and Stage A subscriptions remain "
                "visible while both players are paused before volatile "
                "PointCloud2 release"
            ),
            "recorded_visualization_topics": list(VISUALIZATION_TOPICS),
        },
        "windows": [
            _window_provenance(window) for window in arguments.window
        ],
    }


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
    output: Path, expected_frames: int
) -> dict[str, int]:
    metadata_path = output / "metadata.yaml"
    if not metadata_path.is_file():
        raise RuntimeError(f"finalized metadata missing: {metadata_path}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    information = metadata["rosbag2_bagfile_information"]
    counts = {
        item["topic_metadata"]["name"]: int(item["message_count"])
        for item in information["topics_with_message_count"]
    }
    missing = [topic for topic in OUTPUT_TOPICS if topic not in counts]
    wrong = {
        topic: counts.get(topic)
        for topic in OUTPUT_TOPICS
        if counts.get(topic) != expected_frames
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
    parser.add_argument("--raw-bag", type=Path, required=True)
    parser.add_argument("--decoded-bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        "--stage-b-config",
        type=Path,
        help=(
            "optional Stage-B parameter file; resolved and passed through "
            "laguna_detection.launch.py as stage_b_params_file"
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
    return parser


def run(
    arguments: argparse.Namespace,
    *,
    segmentation_config: Mapping[str, Any] | None = None,
    vehicle_detection_config: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    repository = arguments.repository.resolve()
    output = arguments.output.resolve()
    raw_bag = arguments.raw_bag.resolve()
    decoded_bag = arguments.decoded_bag.resolve()
    qos_path = repository / "config/laguna_replay_reliable_qos.yaml"
    if segmentation_config is None:
        segmentation_config = _segmentation_config_provenance(
            getattr(arguments, "segmentation_config", None)
        )
    if vehicle_detection_config is None:
        vehicle_detection_config = _vehicle_detection_config_provenance(
            getattr(arguments, "stage_b_config", None)
        )
    if output.exists():
        raise FileExistsError(f"refusing to overwrite result: {output}")
    log_directory = output.parent / f"{output.name}_run_logs"
    if log_directory.exists():
        raise FileExistsError(
            f"refusing to overwrite logs: {log_directory}"
        )
    for source in (raw_bag, decoded_bag, qos_path):
        if not source.exists():
            raise FileNotFoundError(source)
    if "ROS_DOMAIN_ID" not in os.environ:
        raise RuntimeError("set an isolated ROS_DOMAIN_ID explicitly")

    output.parent.mkdir(parents=True, exist_ok=True)
    log_directory.mkdir(parents=False)
    environment = dict(os.environ)
    children: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    launch: ManagedProcess | None = None

    rclpy.init(args=[])
    controller = ReplayController()
    try:
        critical_names = {
            "/stage_b_raw_player",
            "/stage_b_lidar_player",
            "/stage_b_formal_recorder",
            "/laguna_segmentation",
            "/laguna_vehicle_detection",
        }
        existing = {
            f"{namespace.rstrip('/')}/{name}".replace("//", "/")
            for name, namespace in controller.get_node_names_and_namespaces()
        }
        conflicts = sorted(existing & critical_names)
        if conflicts:
            raise RuntimeError(f"critical ROS nodes already exist: {conflicts}")

        launch_log = log_directory / "launch.log"
        launch = ManagedProcess(
            _stage_b_launch_command(
                segmentation_config, vehicle_detection_config
            ),
            launch_log,
            environment,
        )
        children.append(launch)
        _wait_for_text(
            launch_log,
            "Stage B 2D detector ready",
            arguments.ready_timeout_s,
        )

        recorder_log = log_directory / "record.log"
        expected_frames = 0
        for index, window in enumerate(arguments.window):
            accepted_before = _text_count(
                launch_log, "Accepted paired track model stamp"
            )
            raw = _start_raw_player(
                window,
                raw_bag,
                log_directory / f"raw_{index:02d}.log",
                environment,
            )
            children.append(raw)
            controller.call(
                "/stage_b_raw_player/resume", Resume, timeout_s=30.0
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
            _wait_for_text(
                launch_log,
                "Accepted paired track model stamp",
                10.0,
                minimum_occurrences=accepted_before + 1,
            )

            if recorder is None:
                recorder = _start_recorder(
                    output, recorder_log, environment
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
            )
            children.append(decoded)
            # Waiting for its resume service proves that the clock-less decoded
            # player is fully initialized before the causal raw clock moves.
            decoded_resume = controller.create_client(
                Resume, "/stage_b_lidar_player/resume"
            )
            if not decoded_resume.wait_for_service(timeout_sec=30.0):
                raise TimeoutError("decoded player resume service unavailable")
            _wait_for_decoded_endpoints(controller, timeout_s=30.0)

            publishers = controller.clock_publishers()
            if len(publishers) != 1:
                raise RuntimeError(
                    f"/clock must have exactly one publisher, got "
                    f"{len(publishers)}"
                )
            controller.call("/stage_b_raw_player/resume", Resume)
            future = decoded_resume.call_async(Resume.Request())
            rclpy.spin_until_future_complete(
                controller, future, timeout_sec=5.0
            )
            _confirm_decoded_player_resumed(
                controller, future, decoded.log_path
            )

            decoded_code = decoded.wait(window.duration_s + 60.0)
            raw_code = raw.wait(window.raw_duration_s + 60.0)
            if decoded_code != 0 or raw_code != 0:
                raise RuntimeError(
                    f"player failed: raw={raw_code}, decoded={decoded_code}"
                )
            expected_frames += round(window.duration_s * 10.0)

        if recorder is None:
            raise RuntimeError("no recorder was started")
        time.sleep(1.0)
        recorder.interrupt()
        launch.interrupt()
        counts = _verify_result_counts(output, expected_frames)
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
        if arguments.stage_b_config is None:
            raise ValueError(
                "--stage-b-config is required for an accepted capture so the "
                "exact detector parameters can be hashed"
            )
        vehicle_detection_config = _vehicle_detection_config_provenance(
            arguments.stage_b_config
        )
        runtime_package = _runtime_package_provenance()
        report = _capture_report(
            arguments,
            segmentation_config,
            vehicle_detection_config,
            runtime_package,
        )
        counts = run(
            arguments,
            segmentation_config=segmentation_config,
            vehicle_detection_config=vehicle_detection_config,
        )
    except Exception as error:
        if arguments.output_report is not None:
            if report is None:
                report = {
                    "schema_version": REPORT_SCHEMA_VERSION,
                    "artifact_kind": REPORT_ARTIFACT_KIND,
                    "execution_status": "PREFLIGHT_FAILED",
                    "capture_completed": False,
                    "accepted": False,
                    "output_bag": str(arguments.output.resolve()),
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
        print(f"Stage B replay failed: {error}", file=sys.stderr)
        return 1
    if report is not None:
        report.update(
            {
                "execution_status": "CAPTURE_COMPLETE",
                "capture_completed": True,
                "accepted": True,
                "topic_counts": dict(sorted(counts.items())),
            }
        )
        if arguments.output_report is not None:
            _write_json_atomic(arguments.output_report, report)
    print(yaml.safe_dump({"accepted": True, "topic_counts": counts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
