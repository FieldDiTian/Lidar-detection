#!/usr/bin/env python3
"""Build and audit a self-contained Laguna A/B/C Foxglove replay bag.

The accepted Stage-C bag intentionally contains only the synchronous tracking
contract.  This visualization-only builder preserves those serialized
messages and their receive timeline, joins already-accepted Stage-B
diagnostics/map poses by the exact sensor-header stamp, and adds:

* planar Stage-B rectangles in ``map``;
* two byte-preserved low-latency topics from a separate real tracker replay;
* an explicitly offline, transponder-derived id=10 reference overlay; and
* the three race-stack ``/bmp`` paths at every accepted window boundary.

Reference data never enters a detector or tracker.  Unmatched Stage-C tracks
remain open-world unresolved objects.  This script does not read LiDAR PCAP,
decode LiDAR, change tracker output, or select a semantic primary track.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Iterable, Mapping, Sequence


EXPECTED_FRAMES = 600
EXPECTED_WINDOWS = 5
FRAMES_PER_WINDOW = 120
MAP_FRAME = "map"
DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
TRACKED_CLOUD_TOPIC = "/lidar_detection/tracked_vehicles"
TRACKED_MARKERS_TOPIC = "/lidar_detection/tracked_vehicle_markers"
ALL_TRACKS_TOPIC = "/lidar_detection/tracked_vehicles_all"
LOW_LATENCY_CLOUD_TOPIC = (
    "/lidar_detection/tracked_vehicles_low_latency"
)
LOW_LATENCY_MARKERS_TOPIC = (
    "/lidar_detection/tracked_vehicle_low_latency_markers"
)
LOW_LATENCY_COPY_TOPICS = (
    LOW_LATENCY_CLOUD_TOPIC,
    LOW_LATENCY_MARKERS_TOPIC,
)
UI_CAPTURE_TOPIC_TYPES = {
    "/clock": "rosgraph_msgs/msg/Clock",
    DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
    TRACKED_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
    ALL_TRACKS_TOPIC: "sensor_msgs/msg/PointCloud2",
    "/lidar_detection/tracked_vehicle_poses":
        "geometry_msgs/msg/PoseArray",
    TRACKED_MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
    "/lidar_detection/primary_track_speed_mps": "std_msgs/msg/Float64",
    "/lidar_detection/target_tracking_diagnostics":
        "diagnostic_msgs/msg/DiagnosticArray",
    "/lidar_detection/target_tracking_latency_ms":
        "std_msgs/msg/Float64",
    "/lidar_detection/segmentation_latency_ms": "std_msgs/msg/Float64",
    "/lidar_detection/vehicle_detection_latency_ms":
        "std_msgs/msg/Float64",
    "/lidar_detection/vehicle_detection_total_latency_ms":
        "std_msgs/msg/Float64",
    LOW_LATENCY_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
    LOW_LATENCY_MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
}
DETECTION_MARKERS_TOPIC = (
    "/lidar_detection/visualization/detection_markers_map"
)
REFERENCE_MARKERS_TOPIC = "/reference/id10_markers"
PATH_TOPICS = (
    "/bmp/actual_path",
    "/bmp/left_boundary",
    "/bmp/right_boundary",
)

STAGE_C_COPY_TOPICS = (
    "/clock",
    DETECTION_TOPIC,
    TRACKED_CLOUD_TOPIC,
    ALL_TRACKS_TOPIC,
    "/lidar_detection/tracked_vehicle_poses",
    TRACKED_MARKERS_TOPIC,
    "/lidar_detection/segmentation_latency_ms",
    "/lidar_detection/vehicle_detection_latency_ms",
    "/lidar_detection/vehicle_detection_total_latency_ms",
    "/lidar_detection/target_tracking_diagnostics",
    "/lidar_detection/target_tracking_latency_ms",
)
STAGE_B_JOIN_TOPICS = (
    "/lidar_detection/segmentation_diagnostics",
    "/lidar_detection/vehicle_detection_diagnostics",
    "/lidar_detection/vehicle_detection_map_poses",
)

GENERATED_TOPIC_TYPES = {
    DETECTION_MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
    REFERENCE_MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
    **{topic: "nav_msgs/msg/Path" for topic in PATH_TOPICS},
}

REQUIRED_DETECTION_FIELDS = (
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
)
REQUIRED_TRACKED_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("track_epoch", 12, 6, 1),
    ("track_id", 16, 6, 1),
    ("speed_mps", 20, 7, 1),
)
REQUIRED_TRACK_STATE_FIELDS = (
    *REQUIRED_TRACKED_FIELDS,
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
SPEED_LABEL_PATTERN = re.compile(
    r"E(?P<epoch>\d+):ID(?P<track_id>\d+)"
    r"\s+(?P<speed>[+-]?\d+\.\d) m/s"
    r"\s+(?P<speed_kmh>[+-]?\d+\.\d) km/h"
)
LOW_LATENCY_STATE_PATTERN = re.compile(
    r"(?P<lifecycle>TENTATIVE|CONFIRMED)"
    r"\s+E(?P<epoch>\d+):ID(?P<track_id>\d+)"
    r"\s+speed=(?P<speed>[+-]?\d+\.\d) m/s"
    r"\s+course=(?P<course>[+-]?\d+\.\d) deg"
)


class ContractError(RuntimeError):
    """A fail-closed input, output, or visualization contract failure."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON root is not an object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic_new(path: Path, value: Mapping[str, Any]) -> None:
    """Atomically create a JSON report and refuse every overwrite."""

    resolved = path.resolve()
    if resolved.exists():
        raise FileExistsError(f"refusing to overwrite {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(
        f".{resolved.name}.{os.getpid()}.tmp"
    )
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, resolved)
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _bag_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved.is_file():
        files = (resolved,)
        root = resolved.parent
    elif resolved.is_dir():
        files = tuple(
            sorted(
                (
                    item
                    for item in resolved.iterdir()
                    if item.is_file()
                    and (item.name == "metadata.yaml" or item.suffix == ".mcap")
                ),
                key=lambda item: item.name,
            )
        )
        root = resolved
    else:
        raise ContractError(f"bag path does not exist: {resolved}")
    if not files or not any(item.suffix == ".mcap" for item in files):
        raise ContractError(f"bag has no MCAP file: {resolved}")
    records = [
        {
            "path": item.relative_to(root).as_posix(),
            "size_bytes": item.stat().st_size,
            "sha256": _sha256_file(item),
        }
        for item in files
    ]
    canonical = json.dumps(
        records, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "path": str(resolved),
        "files": records,
        "total_size_bytes": sum(record["size_bytes"] for record in records),
        "aggregate_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _metadata_count_summary(output_bag: Path) -> dict[str, Any]:
    import rosbag2_py

    metadata = rosbag2_py.MetadataIo().read_metadata(
        str(output_bag.resolve())
    )
    return {
        "message_count": int(metadata.message_count),
        "topic_message_count": sum(
            int(topic.message_count)
            for topic in metadata.topics_with_message_count
        ),
        "file_message_count": sum(
            int(file_info.message_count) for file_info in metadata.files
        ),
        "file_count": len(metadata.files),
        "relative_file_paths": list(metadata.relative_file_paths),
    }


def normalize_single_file_metadata_count(
    output_bag: Path,
) -> dict[str, Any]:
    """Repair and verify the Jazzy rosbag2_py single-file count defect.

    Jazzy's ``SequentialWriter`` currently writes the correct top-level and
    per-topic message counts, but doubles ``files[0].message_count``.  Refuse
    every other shape or mismatch, repair only that exact known defect, and
    verify the serialized metadata again before accepting the demo artifact.
    """
    import rosbag2_py

    metadata_io = rosbag2_py.MetadataIo()
    resolved = output_bag.resolve()
    metadata = metadata_io.read_metadata(str(resolved))
    if len(metadata.files) != 1 or len(metadata.relative_file_paths) != 1:
        raise ContractError(
            "Foxglove output metadata is not an exact single-file bag"
        )
    file_info = metadata.files[0]
    if file_info.path != metadata.relative_file_paths[0]:
        raise ContractError(
            "Foxglove output metadata file path is internally inconsistent"
        )
    expected = int(metadata.message_count)
    topic_total = sum(
        int(topic.message_count)
        for topic in metadata.topics_with_message_count
    )
    if expected <= 0 or topic_total != expected:
        raise ContractError(
            "Foxglove output metadata top-level/topic counts disagree"
        )
    before = int(file_info.message_count)
    if before == expected:
        repair_applied = False
    elif before == 2 * expected:
        repair_applied = True
        metadata.files[0].message_count = expected
        metadata_io.write_metadata(str(resolved), metadata)
    else:
        raise ContractError(
            "Foxglove output metadata file count is neither correct nor "
            "the known rosbag2_py doubled value"
        )

    summary = _metadata_count_summary(resolved)
    if not (
        summary["file_count"] == 1
        and summary["message_count"] == expected
        and summary["topic_message_count"] == expected
        and summary["file_message_count"] == expected
    ):
        raise ContractError(
            "Foxglove output metadata count normalization did not persist"
        )
    return {
        "repair_applied": repair_applied,
        "file_message_count_before": before,
        "file_message_count_after": summary["file_message_count"],
        **summary,
    }


def _stamp_ns(header: Any) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(
        header.stamp.nanosec
    )


def _assign_stamp(header: Any, stamp_ns: int) -> None:
    header.stamp.sec = int(stamp_ns // 1_000_000_000)
    header.stamp.nanosec = int(stamp_ns % 1_000_000_000)


def _yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def _rectangle_corners(
    x: float,
    y: float,
    yaw: float,
    length: float,
    width: float,
) -> tuple[tuple[float, float], ...]:
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    half_length = 0.5 * length
    half_width = 0.5 * width
    local = (
        (half_length, half_width),
        (half_length, -half_width),
        (-half_length, -half_width),
        (-half_length, half_width),
        (half_length, half_width),
    )
    return tuple(
        (
            x + cosine * local_x - sine * local_y,
            y + sine * local_x + cosine * local_y,
        )
        for local_x, local_y in local
    )


def _point_field_schema(message: Any) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(
        (
            str(field.name),
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    )


def decode_detection_records(message: Any) -> list[dict[str, Any]]:
    """Decode only the accepted Stage-B wire fields needed by Foxglove."""
    schema = _point_field_schema(message)
    if schema[: len(REQUIRED_DETECTION_FIELDS)] != REQUIRED_DETECTION_FIELDS:
        raise ContractError("vehicle detection PointCloud2 schema mismatch")
    if message.header.frame_id != "base_link":
        raise ContractError("vehicle detection cloud is not in base_link")
    if bool(message.is_bigendian):
        raise ContractError("big-endian detection cloud is unsupported")
    if int(message.height) != 1 or int(message.point_step) != 80:
        raise ContractError("vehicle detection cloud is not exact 80-byte 1D")
    if int(message.row_step) != int(message.width) * 80:
        raise ContractError("vehicle detection row_step mismatch")
    if len(message.data) != int(message.row_step):
        raise ContractError("vehicle detection data size mismatch")

    output: list[dict[str, Any]] = []
    raw = bytes(message.data)
    for index in range(int(message.width)):
        offset = index * 80
        record = {
            "length": float(struct.unpack_from("<f", raw, offset + 16)[0]),
            "width": float(struct.unpack_from("<f", raw, offset + 20)[0]),
            "map_x": float(struct.unpack_from("<f", raw, offset + 24)[0]),
            "map_y": float(struct.unpack_from("<f", raw, offset + 28)[0]),
            "map_yaw": float(struct.unpack_from("<f", raw, offset + 32)[0]),
            "heading_source": int(
                struct.unpack_from("<I", raw, offset + 36)[0]
            ),
            "cluster_label": int(
                struct.unpack_from("<i", raw, offset + 40)[0]
            ),
        }
        if not all(
            math.isfinite(float(record[name]))
            for name in ("length", "width", "map_x", "map_y", "map_yaw")
        ):
            raise ContractError("non-finite map-frame detection record")
        if record["length"] <= 0.0 or record["width"] <= 0.0:
            raise ContractError("non-positive vehicle rectangle dimension")
        output.append(record)
    return output


def decode_confirmed_track_records(
    message: Any,
) -> dict[tuple[int, int], dict[str, float]]:
    """Decode the confirmed-track fields that must be visualized."""
    schema = _point_field_schema(message)
    if schema[: len(REQUIRED_TRACKED_FIELDS)] != REQUIRED_TRACKED_FIELDS:
        raise ContractError("confirmed-track PointCloud2 schema mismatch")
    if message.header.frame_id != MAP_FRAME:
        raise ContractError("confirmed-track cloud is not in map")
    if bool(message.is_bigendian):
        raise ContractError("big-endian confirmed-track cloud is unsupported")
    if int(message.height) != 1 or int(message.point_step) != 176:
        raise ContractError(
            "confirmed-track cloud is not exact 176-byte 1D"
        )
    if int(message.row_step) != int(message.width) * 176:
        raise ContractError("confirmed-track cloud row_step mismatch")
    if len(message.data) != int(message.row_step):
        raise ContractError("confirmed-track cloud data size mismatch")

    records: dict[tuple[int, int], dict[str, float]] = {}
    for index in range(int(message.width)):
        offset = index * 176
        x, y = struct.unpack_from("<ff", message.data, offset)
        epoch, track_id = struct.unpack_from("<II", message.data, offset + 12)
        speed_mps = struct.unpack_from("<f", message.data, offset + 20)[0]
        if not all(math.isfinite(value) for value in (x, y, speed_mps)):
            raise ContractError("confirmed-track cloud contains non-finite data")
        key = (int(epoch), int(track_id))
        if key in records:
            raise ContractError(f"duplicate confirmed-track key {key}")
        records[key] = {
            "x": float(x),
            "y": float(y),
            "speed_mps": float(speed_mps),
        }
    return records


def decode_track_state_records(
    message: Any,
    *,
    require_current_association: bool,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Decode the complete Stage-C point record used by the UI audit."""
    schema = _point_field_schema(message)
    if schema != REQUIRED_TRACK_STATE_FIELDS:
        raise ContractError("track-state PointCloud2 schema mismatch")
    if message.header.frame_id != MAP_FRAME:
        raise ContractError("track-state cloud is not in map")
    if bool(message.is_bigendian):
        raise ContractError("big-endian track-state cloud is unsupported")
    if int(message.height) != 1 or int(message.point_step) != 176:
        raise ContractError("track-state cloud is not exact 176-byte 1D")
    if int(message.row_step) != int(message.width) * 176:
        raise ContractError("track-state cloud row_step mismatch")
    if len(message.data) != int(message.row_step):
        raise ContractError("track-state cloud data size mismatch")

    records: dict[tuple[int, int], dict[str, Any]] = {}
    raw = bytes(message.data)
    for index in range(int(message.width)):
        offset = index * 176
        x, y, z = struct.unpack_from("<fff", raw, offset)
        epoch, track_id = struct.unpack_from("<II", raw, offset + 12)
        speed_mps, course_rad, yaw_rate_radps = struct.unpack_from(
            "<fff", raw, offset + 20
        )
        (
            lifecycle,
            age_iterations,
            total_hits,
            hits_in_window,
            history_size,
            consecutive_misses,
            associated,
            kinematics_initialized,
        ) = struct.unpack_from("<IIIIIIII", raw, offset + 32)
        source_index = struct.unpack_from("<i", raw, offset + 64)[0]
        innovation_squared = struct.unpack_from("<f", raw, offset + 68)[0]
        position_covariance_trace = struct.unpack_from(
            "<f", raw, offset + 172
        )[0]
        finite_values = (
            x,
            y,
            z,
            speed_mps,
            course_rad,
            yaw_rate_radps,
            innovation_squared,
            position_covariance_trace,
        )
        if not all(math.isfinite(value) for value in finite_values):
            raise ContractError("track-state cloud contains non-finite data")
        if z != 0.0 or lifecycle not in (0, 1):
            raise ContractError("track-state planar/lifecycle contract differs")
        if associated not in (0, 1) or kinematics_initialized not in (0, 1):
            raise ContractError("track-state boolean encoding differs")
        if require_current_association and (
            associated != 1
            or consecutive_misses != 0
            or source_index < 0
        ):
            raise ContractError(
                "low-latency track is not a current-frame association"
            )
        key = (int(epoch), int(track_id))
        if key in records:
            raise ContractError(f"duplicate track-state key {key}")
        records[key] = {
            "x": float(x),
            "y": float(y),
            "speed_mps": float(speed_mps),
            "course_rad": float(course_rad),
            "yaw_rate_radps": float(yaw_rate_radps),
            "lifecycle": int(lifecycle),
            "age_iterations": int(age_iterations),
            "total_hits": int(total_hits),
            "hits_in_window": int(hits_in_window),
            "history_size": int(history_size),
            "consecutive_misses": int(consecutive_misses),
            "associated": bool(associated),
            "kinematics_initialized": bool(kinematics_initialized),
            "source_index": int(source_index),
            "raw_point": raw[offset:offset + 176],
        }
    return records


def low_latency_visualization_failures(
    tracks: Mapping[tuple[int, int], Mapping[str, Any]],
    message: Any,
) -> list[str]:
    """Verify every fresh track's ring, optional arrow, and state label."""
    from visualization_msgs.msg import Marker

    if not message.markers:
        return ["empty low-latency MarkerArray"]
    clear = message.markers[0]
    stamp_ns = _stamp_ns(clear.header)
    if clear.action != Marker.DELETEALL or clear.header.frame_id != MAP_FRAME:
        return ["low-latency markers lack map DELETEALL"]
    namespaces = {
        "stage_c_low_latency_position_ring": {},
        "stage_c_low_latency_velocity": {},
        "stage_c_low_latency_state_label": {},
    }
    failures: list[str] = []
    for marker in message.markers[1:]:
        if marker.ns not in namespaces:
            failures.append(
                f"unexpected low-latency namespace {marker.ns!r}"
            )
            continue
        if (
            marker.action != Marker.ADD
            or marker.header.frame_id != MAP_FRAME
            or _stamp_ns(marker.header) != stamp_ns
        ):
            failures.append(f"{marker.ns}:{marker.id}:bad action/frame/stamp")
            continue
        marker_id = int(marker.id)
        if marker_id in namespaces[marker.ns]:
            failures.append(f"{marker.ns}:{marker_id}:duplicate")
            continue
        namespaces[marker.ns][marker_id] = marker

    expected_by_marker_id: dict[int, tuple[tuple[int, int], Mapping[str, Any]]] = {}
    for key, track in tracks.items():
        marker_id = key[1] % 2_147_483_647
        if marker_id in expected_by_marker_id:
            failures.append(f"{key}:marker-id collision")
        expected_by_marker_id[marker_id] = (key, track)
    expected_ids = set(expected_by_marker_id)
    for namespace in (
        "stage_c_low_latency_position_ring",
        "stage_c_low_latency_state_label",
    ):
        if set(namespaces[namespace]) != expected_ids:
            failures.append(f"{namespace}:track IDs disagree")

    velocity_ids = set(namespaces["stage_c_low_latency_velocity"])
    expected_velocity_ids = {
        marker_id
        for marker_id, (_, track) in expected_by_marker_id.items()
        if bool(track["kinematics_initialized"])
    }
    if velocity_ids != expected_velocity_ids:
        failures.append(
            "low-latency velocity IDs do not match initialized tracks"
        )

    for marker_id, (key, track) in expected_by_marker_id.items():
        ring = namespaces["stage_c_low_latency_position_ring"].get(marker_id)
        label = namespaces["stage_c_low_latency_state_label"].get(marker_id)
        if ring is None or label is None:
            continue
        if ring.type != Marker.LINE_STRIP or len(ring.points) != 33:
            failures.append(f"{key}:position ring geometry differs")
        else:
            for point in ring.points:
                radius = math.hypot(
                    float(point.x) - float(track["x"]),
                    float(point.y) - float(track["y"]),
                )
                if abs(radius - 1.0) > 0.001:
                    failures.append(f"{key}:position ring center/radius differs")
                    break
        if label.type != Marker.TEXT_VIEW_FACING or math.hypot(
            float(label.pose.position.x) - float(track["x"]),
            float(label.pose.position.y) - float(track["y"]),
        ) > 0.001:
            failures.append(f"{key}:state label position differs")

        if not bool(track["kinematics_initialized"]):
            if int(track["lifecycle"]) != 0:
                failures.append(
                    f"{key}:confirmed track cannot have pending kinematics"
                )
            if label.text != "TENTATIVE speed=pending":
                failures.append(f"{key}:pending state label differs")
            continue
        match = LOW_LATENCY_STATE_PATTERN.fullmatch(label.text)
        if match is None:
            failures.append(f"{key}:initialized state label is malformed")
        else:
            expected_lifecycle = (
                "CONFIRMED" if int(track["lifecycle"]) == 1 else "TENTATIVE"
            )
            if (
                match.group("lifecycle") != expected_lifecycle
                or int(match.group("epoch")) != key[0]
                or int(match.group("track_id")) != key[1]
                or abs(
                    float(match.group("speed")) - float(track["speed_mps"])
                )
                > 0.051
                or abs(
                    float(match.group("course"))
                    - math.degrees(float(track["course_rad"]))
                )
                > 0.051
            ):
                failures.append(f"{key}:initialized state label differs")
        velocity = namespaces["stage_c_low_latency_velocity"].get(marker_id)
        if velocity is None:
            continue
        if velocity.type != Marker.ARROW or len(velocity.points) != 2:
            failures.append(f"{key}:velocity arrow geometry differs")
            continue
        start, finish = velocity.points
        if math.hypot(
            float(start.x) - float(track["x"]),
            float(start.y) - float(track["y"]),
        ) > 0.001:
            failures.append(f"{key}:velocity arrow origin differs")
            continue
        observed_dx = float(finish.x) - float(start.x)
        observed_dy = float(finish.y) - float(start.y)
        expected_length = min(float(track["speed_mps"]) * 0.5, 20.0)
        expected_dx = expected_length * math.cos(float(track["course_rad"]))
        expected_dy = expected_length * math.sin(float(track["course_rad"]))
        if math.hypot(
            observed_dx - expected_dx, observed_dy - expected_dy
        ) > 0.001:
            failures.append(f"{key}:velocity arrow vector differs")
    return failures


def decode_confirmed_marker_records(
    message: Any,
) -> dict[tuple[int, int], dict[str, float]]:
    """Require a ring, velocity arrow, and numeric speed label per track."""
    from visualization_msgs.msg import Marker

    if not message.markers:
        raise ContractError("confirmed-track MarkerArray is empty")
    clear = message.markers[0]
    stamp_ns = _stamp_ns(clear.header)
    if clear.action != Marker.DELETEALL or clear.header.frame_id != MAP_FRAME:
        raise ContractError("confirmed-track markers lack map DELETEALL")

    expected_namespaces = (
        "stage_c_position_ring",
        "stage_c_velocity",
        "stage_c_speed_label",
    )
    by_namespace: dict[str, dict[int, Any]] = {
        namespace: {} for namespace in expected_namespaces
    }
    for marker in message.markers[1:]:
        if marker.ns not in by_namespace:
            raise ContractError(
                f"unexpected confirmed-track marker namespace {marker.ns!r}"
            )
        if (
            marker.action != Marker.ADD
            or marker.header.frame_id != MAP_FRAME
            or _stamp_ns(marker.header) != stamp_ns
        ):
            raise ContractError(
                "confirmed-track marker has bad action/frame/stamp"
            )
        if marker.id in by_namespace[marker.ns]:
            raise ContractError(
                f"duplicate marker id {marker.id} in {marker.ns}"
            )
        by_namespace[marker.ns][int(marker.id)] = marker
    identifier_sets = [
        set(by_namespace[namespace]) for namespace in expected_namespaces
    ]
    if not all(ids == identifier_sets[0] for ids in identifier_sets[1:]):
        raise ContractError(
            "confirmed-track ring/velocity/speed-label IDs disagree"
        )

    records: dict[tuple[int, int], dict[str, float]] = {}
    for marker_id, label in by_namespace["stage_c_speed_label"].items():
        match = SPEED_LABEL_PATTERN.fullmatch(label.text)
        if match is None:
            raise ContractError(
                f"confirmed-track speed label is malformed: {label.text!r}"
            )
        epoch = int(match.group("epoch"))
        track_id = int(match.group("track_id"))
        if marker_id != track_id % 2_147_483_647:
            raise ContractError("confirmed-track label ID does not match text")
        key = (epoch, track_id)
        if key in records:
            raise ContractError(f"duplicate confirmed-track label key {key}")
        records[key] = {
            "x": float(label.pose.position.x),
            "y": float(label.pose.position.y),
            "speed_mps": float(match.group("speed")),
            "speed_kmh": float(match.group("speed_kmh")),
        }
    return records


def confirmed_visualization_failures(
    track_records: Mapping[tuple[int, int], Mapping[str, float]],
    marker_records: Mapping[tuple[int, int], Mapping[str, float]],
) -> list[str]:
    """Compare every confirmed state with its displayed position and speed."""
    failures: list[str] = []
    if set(track_records) != set(marker_records):
        failures.append("confirmed-track and marker composite IDs disagree")
        return failures
    for key, track in track_records.items():
        marker = marker_records[key]
        if math.hypot(
            float(marker["x"]) - float(track["x"]),
            float(marker["y"]) - float(track["y"]),
        ) > 0.001:
            failures.append(f"{key}: speed label position differs from track")
        speed_mps = float(track["speed_mps"])
        if abs(float(marker["speed_mps"]) - speed_mps) > 0.051:
            failures.append(f"{key}: m/s label differs from track")
        if abs(float(marker["speed_kmh"]) - speed_mps * 3.6) > 0.051:
            failures.append(f"{key}: km/h label differs from track")
    return failures


def _new_marker(
    *,
    frame_id: str,
    stamp_ns: int,
    namespace: str,
    marker_id: int,
    marker_type: int,
    action: int,
) -> Any:
    from visualization_msgs.msg import Marker

    marker = Marker()
    marker.header.frame_id = frame_id
    _assign_stamp(marker.header, stamp_ns)
    marker.ns = namespace
    marker.id = marker_id
    marker.type = marker_type
    marker.action = action
    marker.pose.orientation.w = 1.0
    marker.lifetime.nanosec = 250_000_000
    return marker


def _clear_marker(stamp_ns: int) -> Any:
    from visualization_msgs.msg import Marker

    clear = _new_marker(
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        namespace="",
        marker_id=0,
        marker_type=Marker.LINE_STRIP,
        action=Marker.DELETEALL,
    )
    clear.lifetime.nanosec = 0
    return clear


def _add_rectangle_points(marker: Any, record: Mapping[str, Any]) -> None:
    from geometry_msgs.msg import Point

    for x, y in _rectangle_corners(
        float(record["map_x"]),
        float(record["map_y"]),
        float(record["map_yaw"]),
        float(record["length"]),
        float(record["width"]),
    ):
        point = Point()
        point.x = x
        point.y = y
        point.z = 0.05
        marker.points.append(point)


def make_detection_markers(message: Any) -> Any:
    """Create planar map-frame boxes without changing Stage-B semantics."""
    from visualization_msgs.msg import Marker, MarkerArray

    stamp_ns = _stamp_ns(message.header)
    array = MarkerArray()
    array.markers.append(_clear_marker(stamp_ns))
    for index, record in enumerate(decode_detection_records(message)):
        reference_heading = int(record["heading_source"]) == 0
        box = _new_marker(
            frame_id=MAP_FRAME,
            stamp_ns=stamp_ns,
            namespace="stage_b_detection_map_box",
            marker_id=index,
            marker_type=Marker.LINE_STRIP,
            action=Marker.ADD,
        )
        box.scale.x = 0.18
        box.color.r = 0.10 if reference_heading else 1.0
        box.color.g = 0.90 if reference_heading else 0.35
        box.color.b = 0.20
        box.color.a = 1.0
        _add_rectangle_points(box, record)
        array.markers.append(box)

        heading = _new_marker(
            frame_id=MAP_FRAME,
            stamp_ns=stamp_ns,
            namespace="stage_b_detection_body_heading",
            marker_id=index,
            marker_type=Marker.ARROW,
            action=Marker.ADD,
        )
        heading.pose.position.x = float(record["map_x"])
        heading.pose.position.y = float(record["map_y"])
        heading.pose.position.z = 0.08
        qx, qy, qz, qw = _yaw_quaternion(float(record["map_yaw"]))
        heading.pose.orientation.x = qx
        heading.pose.orientation.y = qy
        heading.pose.orientation.z = qz
        heading.pose.orientation.w = qw
        heading.scale.x = 0.5 * float(record["length"])
        heading.scale.y = 0.20
        heading.scale.z = 0.20
        heading.color = box.color
        array.markers.append(heading)

        label = _new_marker(
            frame_id=MAP_FRAME,
            stamp_ns=stamp_ns,
            namespace="stage_b_detection_label",
            marker_id=index,
            marker_type=Marker.TEXT_VIEW_FACING,
            action=Marker.ADD,
        )
        label.pose.position.x = float(record["map_x"])
        label.pose.position.y = float(record["map_y"])
        label.pose.position.z = 0.72
        label.scale.z = 0.45
        label.color = box.color
        source = "YAW=TRACK" if reference_heading else "YAW=VAR"
        label.text = (
            f"DET {index} | {source} | cluster "
            f"{int(record['cluster_label'])}"
        )
        array.markers.append(label)
    return array


def make_reference_markers(
    stamp_ns: int,
    frame_report: Mapping[str, Any],
    *,
    vehicle_length_m: float,
    vehicle_width_m: float,
) -> Any:
    """Render id10 only as an explicit offline evaluation reference."""
    from visualization_msgs.msg import Marker, MarkerArray

    array = MarkerArray()
    array.markers.append(_clear_marker(stamp_ns))
    target = frame_report.get("target")
    if not isinstance(target, Mapping):
        return array
    required = ("map_x_m", "map_y_m", "map_yaw_rad")
    if any(key not in target for key in required):
        raise ContractError("resolved Stage-B reference lacks map pose")
    record = {
        "map_x": float(target["map_x_m"]),
        "map_y": float(target["map_y_m"]),
        "map_yaw": float(target["map_yaw_rad"]),
        "length": float(vehicle_length_m),
        "width": float(vehicle_width_m),
    }
    if not all(math.isfinite(float(value)) for value in record.values()):
        raise ContractError("id10 reference contains non-finite map pose")

    box = _new_marker(
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        namespace="reference_id10_transponder_box",
        marker_id=10,
        marker_type=Marker.LINE_STRIP,
        action=Marker.ADD,
    )
    box.scale.x = 0.24
    box.color.r = 1.0
    box.color.g = 0.90
    box.color.b = 0.05
    box.color.a = 1.0
    _add_rectangle_points(box, record)
    array.markers.append(box)

    heading = _new_marker(
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        namespace="reference_id10_body_heading",
        marker_id=10,
        marker_type=Marker.ARROW,
        action=Marker.ADD,
    )
    heading.pose.position.x = record["map_x"]
    heading.pose.position.y = record["map_y"]
    heading.pose.position.z = 0.10
    qx, qy, qz, qw = _yaw_quaternion(record["map_yaw"])
    heading.pose.orientation.x = qx
    heading.pose.orientation.y = qy
    heading.pose.orientation.z = qz
    heading.pose.orientation.w = qw
    heading.scale.x = 0.5 * vehicle_length_m
    heading.scale.y = 0.22
    heading.scale.z = 0.22
    heading.color = box.color
    array.markers.append(heading)

    label = _new_marker(
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        namespace="reference_id10_label",
        marker_id=10,
        marker_type=Marker.TEXT_VIEW_FACING,
        action=Marker.ADD,
    )
    label.pose.position.x = record["map_x"]
    label.pose.position.y = record["map_y"]
    label.pose.position.z = 1.0
    label.scale.z = 0.55
    label.color = box.color
    label.text = "REF id10 | transponder-derived | offline only"
    array.markers.append(label)
    return array


def choose_nearest_path_stamp(
    target_ns: int, available_stamps: Iterable[int]
) -> int:
    stamps = tuple(int(value) for value in available_stamps)
    if not stamps:
        raise ContractError("no complete /bmp path triplet is available")
    return min(stamps, key=lambda value: (abs(value - target_ns), value))


def _open_reader(path: Path, topics: Sequence[str] | None = None) -> Any:
    import rosbag2_py

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path.resolve()), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    if topics is not None:
        reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    return reader


def _topic_types(reader: Any) -> dict[str, str]:
    return {
        str(item.name): str(item.type)
        for item in reader.get_all_topics_and_types()
    }


def _require_topic_types(
    observed: Mapping[str, str],
    required: Mapping[str, str],
    *,
    label: str,
) -> None:
    failures = [
        f"{topic}={observed.get(topic)!r}, expected {message_type!r}"
        for topic, message_type in required.items()
        if observed.get(topic) != message_type
    ]
    if failures:
        raise ContractError(f"{label} topic contract mismatch: {failures}")


def _serialized_topic_sequences(
    bag: Path,
    topics: Sequence[str],
) -> tuple[dict[str, list[bytes]], dict[str, str]]:
    reader = _open_reader(bag, topics)
    types = _topic_types(reader)
    output = {topic: [] for topic in topics}
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        output[topic].append(bytes(serialized))
    return output, types


def _serialized_sequence_sha256(messages: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for message in messages:
        digest.update(len(message).to_bytes(8, byteorder="little"))
        digest.update(message)
    return digest.hexdigest()


def _integer_sequence_sha256(values: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, byteorder="little", signed=True))
    return digest.hexdigest()


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ContractError("cannot summarize an empty latency sequence")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(probability)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _latency_summary_ms(offsets_ns: Sequence[int]) -> dict[str, Any]:
    if any(int(value) < 0 for value in offsets_ns):
        raise ContractError("UI output predates its detection input")
    values_ms = [int(value) / 1_000_000.0 for value in offsets_ns]
    return {
        "count": len(values_ms),
        "median_ms": _percentile(values_ms, 0.5),
        "p95_ms": _percentile(values_ms, 0.95),
        "maximum_ms": max(values_ms),
        "offset_sequence_sha256": _integer_sequence_sha256(offsets_ns),
    }


def _read_stage_b_join(
    bag: Path,
) -> tuple[dict[str, dict[int, bytes]], dict[str, str]]:
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = _open_reader(bag, STAGE_B_JOIN_TOPICS)
    types = _topic_types(reader)
    expected = {
        "/lidar_detection/segmentation_diagnostics":
            "diagnostic_msgs/msg/DiagnosticArray",
        "/lidar_detection/vehicle_detection_diagnostics":
            "diagnostic_msgs/msg/DiagnosticArray",
        "/lidar_detection/vehicle_detection_map_poses":
            "geometry_msgs/msg/PoseArray",
    }
    _require_topic_types(types, expected, label="Stage-B join bag")
    classes = {topic: get_message(types[topic]) for topic in expected}
    output: dict[str, dict[int, bytes]] = {
        topic: {} for topic in STAGE_B_JOIN_TOPICS
    }
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, classes[topic])
        stamp = _stamp_ns(message.header)
        if stamp in output[topic]:
            raise ContractError(f"duplicate Stage-B join stamp {topic}:{stamp}")
        output[topic][stamp] = bytes(serialized)
    if any(len(output[topic]) != EXPECTED_FRAMES for topic in output):
        raise ContractError("Stage-B join topics are not 600-frame complete")
    return output, expected


def _read_low_latency_join(
    *,
    formal_bag: Path,
    ui_bag: Path,
    expected_stamps: Sequence[int],
) -> tuple[
    dict[str, dict[int, tuple[bytes, int]]],
    dict[str, str],
    dict[str, Any],
]:
    """Audit a real UI replay and return only its two serialized UI topics."""
    import rosbag2_py
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from visualization_msgs.msg import MarkerArray

    comparison_topics = (
        DETECTION_TOPIC,
        TRACKED_CLOUD_TOPIC,
        ALL_TRACKS_TOPIC,
        "/lidar_detection/tracked_vehicle_poses",
        "/lidar_detection/segmentation_latency_ms",
        "/lidar_detection/vehicle_detection_latency_ms",
        "/lidar_detection/vehicle_detection_total_latency_ms",
    )
    formal_sequences, formal_types = _serialized_topic_sequences(
        formal_bag, comparison_topics
    )
    ui_sequences, ui_types = _serialized_topic_sequences(
        ui_bag, comparison_topics
    )
    expected_comparison_types = {
        DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
        TRACKED_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
        ALL_TRACKS_TOPIC: "sensor_msgs/msg/PointCloud2",
        "/lidar_detection/tracked_vehicle_poses":
            "geometry_msgs/msg/PoseArray",
        "/lidar_detection/segmentation_latency_ms": "std_msgs/msg/Float64",
        "/lidar_detection/vehicle_detection_latency_ms":
            "std_msgs/msg/Float64",
        "/lidar_detection/vehicle_detection_total_latency_ms":
            "std_msgs/msg/Float64",
    }
    _require_topic_types(
        formal_types,
        expected_comparison_types,
        label="accepted Stage-C formal comparison",
    )
    _require_topic_types(
        ui_types,
        expected_comparison_types,
        label="Stage-C low-latency UI comparison",
    )
    comparison_hashes: dict[str, str] = {}
    for topic in comparison_topics:
        formal_messages = formal_sequences[topic]
        ui_messages = ui_sequences[topic]
        if (
            len(formal_messages) != EXPECTED_FRAMES
            or len(ui_messages) != EXPECTED_FRAMES
            or formal_messages != ui_messages
        ):
            raise ContractError(
                f"UI replay deterministic payload differs on {topic}"
            )
        comparison_hashes[topic] = _serialized_sequence_sha256(
            formal_messages
        )

    required_ui_types = {
        LOW_LATENCY_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
        LOW_LATENCY_MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
        "/lidar_detection/target_tracking_diagnostics":
            "diagnostic_msgs/msg/DiagnosticArray",
    }
    reader = _open_reader(ui_bag)
    observed_ui_types = _topic_types(reader)
    _require_topic_types(
        observed_ui_types,
        required_ui_types,
        label="Stage-C low-latency UI bag",
    )
    truth_topics = {
        "/transponder/in",
        "/perception/tracked_objects",
    }.intersection(observed_ui_types)
    if truth_topics:
        raise ContractError(
            f"online truth topics present in UI capture: {sorted(truth_topics)}"
        )
    reader.set_filter(
        rosbag2_py.StorageFilter(
            topics=[
                DETECTION_TOPIC,
                ALL_TRACKS_TOPIC,
                LOW_LATENCY_CLOUD_TOPIC,
                LOW_LATENCY_MARKERS_TOPIC,
                "/lidar_detection/target_tracking_diagnostics",
            ]
        )
    )

    all_tracks_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, Any]]
    ] = {}
    detection_receive_by_stamp: dict[int, int] = {}
    low_clouds: dict[
        int,
        tuple[bytes, dict[tuple[int, int], dict[str, Any]], int],
    ] = {}
    low_markers: dict[int, tuple[bytes, Any, int]] = {}
    diagnostic_values_by_stamp: dict[int, dict[str, str]] = {}
    while reader.has_next():
        topic, serialized, receive_ns = reader.read_next()
        if topic == DETECTION_TOPIC:
            message = deserialize_message(serialized, PointCloud2)
            stamp = _stamp_ns(message.header)
            if stamp in detection_receive_by_stamp:
                raise ContractError(
                    f"duplicate UI detection receive stamp {stamp}"
                )
            detection_receive_by_stamp[stamp] = int(receive_ns)
            continue
        if topic in (ALL_TRACKS_TOPIC, LOW_LATENCY_CLOUD_TOPIC):
            message = deserialize_message(serialized, PointCloud2)
            stamp = _stamp_ns(message.header)
            records = decode_track_state_records(
                message,
                require_current_association=(
                    topic == LOW_LATENCY_CLOUD_TOPIC
                ),
            )
            if topic == ALL_TRACKS_TOPIC:
                if stamp in all_tracks_by_stamp:
                    raise ContractError(
                        f"duplicate UI all-track stamp {stamp}"
                    )
                all_tracks_by_stamp[stamp] = records
            else:
                if stamp in low_clouds:
                    raise ContractError(
                        f"duplicate UI low-latency cloud stamp {stamp}"
                    )
                low_clouds[stamp] = (
                    bytes(serialized),
                    records,
                    int(receive_ns),
                )
            continue
        if topic == LOW_LATENCY_MARKERS_TOPIC:
            message = deserialize_message(serialized, MarkerArray)
            if not message.markers:
                raise ContractError("empty UI low-latency MarkerArray")
            stamp = _stamp_ns(message.markers[0].header)
            if stamp in low_markers:
                raise ContractError(
                    f"duplicate UI low-latency marker stamp {stamp}"
                )
            low_markers[stamp] = (
                bytes(serialized),
                message,
                int(receive_ns),
            )
            continue
        message = deserialize_message(serialized, DiagnosticArray)
        stamp = _stamp_ns(message.header)
        statuses = [
            status
            for status in message.status
            if str(status.name) == "lidar_detection/target_tracking"
        ]
        if len(statuses) != 1 or stamp in diagnostic_values_by_stamp:
            raise ContractError(
                f"UI target-tracking diagnostics differ at {stamp}"
            )
        diagnostic_values_by_stamp[stamp] = {
            str(item.key): str(item.value) for item in statuses[0].values
        }

    expected_stamp_list = [int(value) for value in expected_stamps]
    for label, observed in (
        ("detections", detection_receive_by_stamp),
        ("all tracks", all_tracks_by_stamp),
        ("low-latency clouds", low_clouds),
        ("low-latency markers", low_markers),
        ("target-tracking diagnostics", diagnostic_values_by_stamp),
    ):
        if list(observed) != expected_stamp_list:
            raise ContractError(f"UI {label} stamp sequence differs")

    low_join = {topic: {} for topic in LOW_LATENCY_COPY_TOPICS}
    pending_instances = 0
    initialized_instances = 0
    tentative_instances = 0
    confirmed_instances = 0
    marker_failures: list[str] = []
    cloud_offsets_ns: list[int] = []
    marker_offsets_ns: list[int] = []
    low_serialized_sequences: dict[str, list[bytes]] = {
        topic: [] for topic in LOW_LATENCY_COPY_TOPICS
    }
    for stamp in expected_stamp_list:
        all_records = all_tracks_by_stamp[stamp]
        low_serialized, low_records, low_receive_ns = low_clouds[stamp]
        expected_low_records = {
            key: record
            for key, record in all_records.items()
            if bool(record["associated"])
        }
        if set(low_records) != set(expected_low_records):
            raise ContractError(
                f"UI low-latency track IDs differ at {stamp}"
            )
        for key, record in low_records.items():
            if record["raw_point"] != expected_low_records[key]["raw_point"]:
                raise ContractError(
                    f"UI low-latency track payload differs at {stamp}:{key}"
                )
            if bool(record["kinematics_initialized"]):
                initialized_instances += 1
            else:
                pending_instances += 1
            if int(record["lifecycle"]) == 1:
                confirmed_instances += 1
            else:
                tentative_instances += 1
        marker_serialized, marker_message, marker_receive_ns = low_markers[
            stamp
        ]
        marker_failures.extend(
            f"{stamp}:{failure}"
            for failure in low_latency_visualization_failures(
                low_records, marker_message
            )
        )
        values = diagnostic_values_by_stamp[stamp]
        required_values = {
            "adapter_errors": "0",
            "processing_errors": "0",
            "low_latency_ui_only": "true",
            "low_latency_truth_assisted": "false",
            "low_latency_fresh": "associated-current-frame",
            "low_latency_tracks_topic": LOW_LATENCY_CLOUD_TOPIC,
            "low_latency_markers_topic": LOW_LATENCY_MARKERS_TOPIC,
        }
        if any(
            values.get(key) != expected
            for key, expected in required_values.items()
        ):
            raise ContractError(
                f"UI low-latency diagnostic contract differs at {stamp}"
            )
        if int(values.get("low_latency_output_tracks", "-1")) != len(
            low_records
        ):
            raise ContractError(
                f"UI low-latency diagnostic count differs at {stamp}"
            )
        detection_receive_ns = detection_receive_by_stamp[stamp]
        cloud_offset_ns = int(low_receive_ns) - detection_receive_ns
        marker_offset_ns = int(marker_receive_ns) - detection_receive_ns
        if (
            cloud_offset_ns < 0
            or marker_offset_ns < 0
            or cloud_offset_ns > 100_000_000
            or marker_offset_ns > 100_000_000
        ):
            raise ContractError(
                f"UI low-latency receive offset is invalid at {stamp}: "
                f"cloud={cloud_offset_ns}, markers={marker_offset_ns}"
            )
        cloud_offsets_ns.append(cloud_offset_ns)
        marker_offsets_ns.append(marker_offset_ns)
        low_serialized_sequences[LOW_LATENCY_CLOUD_TOPIC].append(
            low_serialized
        )
        low_serialized_sequences[LOW_LATENCY_MARKERS_TOPIC].append(
            marker_serialized
        )
        low_join[LOW_LATENCY_CLOUD_TOPIC][stamp] = (
            low_serialized,
            cloud_offset_ns,
        )
        low_join[LOW_LATENCY_MARKERS_TOPIC][stamp] = (
            marker_serialized,
            marker_offset_ns,
        )

    if marker_failures:
        raise ContractError(
            f"UI low-latency marker audit failed: {marker_failures[:20]}"
        )
    if pending_instances <= 0 or initialized_instances <= 0:
        raise ContractError(
            "UI capture does not exercise both pending and initialized states"
        )
    return (
        low_join,
        {
            LOW_LATENCY_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
            LOW_LATENCY_MARKERS_TOPIC:
                "visualization_msgs/msg/MarkerArray",
        },
        {
            "bag": _bag_identity(ui_bag),
            "frames": EXPECTED_FRAMES,
            "semantic_stamps_equal_formal": True,
            "canonical_deterministic_payloads_equal_formal": True,
            "comparison_topic_sequence_sha256": dict(
                sorted(comparison_hashes.items())
            ),
            "low_latency_topic_sequence_sha256": {
                topic: _serialized_sequence_sha256(messages)
                for topic, messages in sorted(
                    low_serialized_sequences.items()
                )
            },
            "receive_delay_from_detection": {
                LOW_LATENCY_CLOUD_TOPIC:
                    _latency_summary_ms(cloud_offsets_ns),
                LOW_LATENCY_MARKERS_TOPIC:
                    _latency_summary_ms(marker_offsets_ns),
            },
            "fresh_track_instances": (
                pending_instances + initialized_instances
            ),
            "pending_speed_instances": pending_instances,
            "initialized_speed_instances": initialized_instances,
            "tentative_instances": tentative_instances,
            "confirmed_instances": confirmed_instances,
            "coasting_instances": 0,
            "marker_errors": [],
            "diagnostic_contract_frames": EXPECTED_FRAMES,
            "online_truth_topics_absent": True,
        },
    )


def _validate_file_record(
    value: Any,
    *,
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} file record is not an object")
    path = Path(str(value.get("path", ""))).resolve()
    if not path.is_file():
        raise ContractError(f"{label} file is missing: {path}")
    observed = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }
    expected = {
        "path": str(Path(str(value.get("path", ""))).resolve()),
        "size_bytes": int(value.get("size_bytes", -1)),
        "sha256": str(value.get("sha256", "")),
    }
    if observed != expected:
        raise ContractError(
            f"{label} file identity differs: {observed} != {expected}"
        )
    return observed


def _validate_ui_capture_manifest(
    *,
    manifest_path: Path,
    ui_bag: Path,
    stage_b_identity: Mapping[str, Any],
    stage_c_identity: Mapping[str, Any],
    stage_b_acceptance: Mapping[str, Any],
    stage_c_acceptance: Mapping[str, Any],
    low_latency_capture_audit: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    declared_digest = manifest.get("manifest_sha256")
    unsigned_manifest = dict(manifest)
    unsigned_manifest.pop("manifest_sha256", None)
    observed_digest = _canonical_json_sha256(unsigned_manifest)
    if (
        not isinstance(declared_digest, str)
        or declared_digest != observed_digest
        or manifest.get("manifest_sha256_kind")
        != "canonical_json_without_manifest_sha256"
    ):
        raise ContractError("UI capture manifest digest differs")
    exact_top_level = {
        "schema_version": 1,
        "artifact_kind": "foxglove_ui_source_capture_manifest",
        "evidence_scope": "FOXGLOVE_VISUALIZATION_ONLY",
        "formal_acceptance_eligible": False,
        "stage_c_metrics_changed": False,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_completed": True,
    }
    if any(
        manifest.get(key) != expected
        for key, expected in exact_top_level.items()
    ):
        raise ContractError("UI capture manifest top-level contract differs")

    expected_b_binding = {
        "aggregate_sha256": stage_b_identity.get("aggregate_sha256"),
        "semantic_stamp_sha256": (
            stage_b_acceptance.get("sealed_replay", {})
            .get("result_bag", {})
            .get("semantic_stamp_sha256")
        ),
    }
    if manifest.get("input", {}).get(
        "stage_b_result_binding"
    ) != expected_b_binding:
        raise ContractError("UI capture Stage-B binding differs")
    capture_input = manifest.get("input", {})
    if (
        capture_input.get("frames") != EXPECTED_FRAMES
        or capture_input.get("windows") != EXPECTED_WINDOWS
        or capture_input.get("frames_per_window") != FRAMES_PER_WINDOW
        or capture_input.get("formal_stage_c_bag")
        != stage_c_identity
    ):
        raise ContractError("UI capture input window/formal binding differs")

    if manifest.get("output_bag_identity") != _bag_identity(ui_bag):
        raise ContractError("UI capture output bag identity differs")
    if (
        str(
            Path(
                str(
                    manifest.get("output_bag_identity", {}).get(
                        "path", ""
                    )
                )
            ).resolve()
        )
        != str(ui_bag.resolve())
    ):
        raise ContractError("UI capture manifest points at another bag")

    accepted_source = stage_c_acceptance.get("source_identity", {})
    runtime = manifest.get("runtime_binding", {})
    expected_runtime = {
        "binary_sha256": accepted_source.get("binary_sha256"),
        "config_sha256": accepted_source.get("config_sha256"),
        "source_manifest_sha256": accepted_source.get(
            "source_manifest_sha256"
        ),
        "compiled_source_manifest_sha256": accepted_source.get(
            "compiled_source_manifest_sha256"
        ),
        "source_file_count": accepted_source.get("source_file_count"),
        "compiled_source_file_count": accepted_source.get(
            "compiled_source_file_count"
        ),
        "tested_source_manifest_sha256": accepted_source.get(
            "tested_source_manifest_sha256"
        ),
    }
    observed_runtime = {
        "binary_sha256": runtime.get("binary", {}).get("sha256"),
        "config_sha256": runtime.get("config", {}).get("sha256"),
        "source_manifest_sha256": runtime.get(
            "source_manifest_sha256"
        ),
        "compiled_source_manifest_sha256": runtime.get(
            "compiled_source_manifest_sha256"
        ),
        "source_file_count": runtime.get("source_file_count"),
        "compiled_source_file_count": runtime.get(
            "compiled_source_file_count"
        ),
        "tested_source_manifest_sha256": runtime.get(
            "tested_source_manifest_sha256"
        ),
    }
    if (
        observed_runtime != expected_runtime
        or runtime.get("source_matches_stage_c_acceptance") is not True
        or runtime.get(
            "binary_config_match_stage_c_acceptance"
        )
        is not True
    ):
        raise ContractError("UI capture frozen runtime binding differs")
    binary_record = _validate_file_record(
        runtime.get("binary"), label="UI capture tracker binary"
    )
    config_record = _validate_file_record(
        runtime.get("config"), label="UI capture tracker config"
    )
    tracker_command = runtime.get("tracker_command")
    if (
        not isinstance(tracker_command, list)
        or tracker_command
        != [
            binary_record["path"],
            "--ros-args",
            "--params-file",
            config_record["path"],
            "-p",
            "use_sim_time:=true",
        ]
    ):
        raise ContractError("UI capture tracker command binding differs")

    replay = manifest.get("replay_contract", {})
    if (
        replay.get("online_truth_used") is not False
        or replay.get("recorded_topic_types")
        != dict(sorted(UI_CAPTURE_TOPIC_TYPES.items()))
        or replay.get("input_topics")
        != [
            "/clock",
            DETECTION_TOPIC,
            "/lidar_detection/segmentation_latency_ms",
            "/lidar_detection/vehicle_detection_latency_ms",
            "/lidar_detection/vehicle_detection_total_latency_ms",
        ]
    ):
        raise ContractError("UI capture replay/truth contract differs")

    sequences, observed_types = _serialized_topic_sequences(
        ui_bag, tuple(sorted(UI_CAPTURE_TOPIC_TYPES))
    )
    if observed_types != UI_CAPTURE_TOPIC_TYPES:
        raise ContractError("UI capture live topic/type set differs")
    observed_counts = {
        topic: len(messages)
        for topic, messages in sorted(sequences.items())
    }
    expected_counts = {
        topic: (13948 if topic == "/clock" else EXPECTED_FRAMES)
        for topic in UI_CAPTURE_TOPIC_TYPES
    }
    observed_hashes = {
        topic: _serialized_sequence_sha256(messages)
        for topic, messages in sorted(sequences.items())
    }
    capture_audit = manifest.get("capture_audit", {})
    if (
        capture_audit.get("accepted") is not True
        or capture_audit.get("topic_types")
        != dict(sorted(UI_CAPTURE_TOPIC_TYPES.items()))
        or capture_audit.get("topic_counts")
        != dict(sorted(expected_counts.items()))
        or observed_counts != dict(sorted(expected_counts.items()))
        or capture_audit.get("reader_message_count")
        != sum(expected_counts.values())
        or capture_audit.get(
            "topic_serialized_sequence_sha256"
        )
        != observed_hashes
        or capture_audit.get("metadata_counts")
        != _metadata_count_summary(ui_bag)
        or capture_audit.get("truth_topics_absent")
        != ["/transponder/in", "/perception/tracked_objects"]
    ):
        raise ContractError("UI capture exact content audit differs")
    expected_semantic_digest = expected_b_binding[
        "semantic_stamp_sha256"
    ]
    if (
        capture_audit.get("semantic_stamp_sha256")
        != expected_semantic_digest
        or capture_audit.get("semantic_stamps_equal_stage_b") is not True
        or capture_audit.get("diagnostics_contract")
        != {
            "adapter_errors": 0,
            "expected_forward_gap_resets": 4,
            "processing_errors": 0,
        }
    ):
        raise ContractError("UI capture semantic/diagnostic audit differs")

    manifest_low = capture_audit.get("low_latency", {})
    exact_low_keys = (
        "frames",
        "semantic_stamps_equal_formal",
        "canonical_deterministic_payloads_equal_formal",
        "comparison_topic_sequence_sha256",
        "low_latency_topic_sequence_sha256",
        "receive_delay_from_detection",
        "fresh_track_instances",
        "pending_speed_instances",
        "initialized_speed_instances",
        "tentative_instances",
        "confirmed_instances",
        "coasting_instances",
        "marker_errors",
        "diagnostic_contract_frames",
        "online_truth_topics_absent",
    )
    if {
        key: manifest_low.get(key) for key in exact_low_keys
    } != {
        key: low_latency_capture_audit.get(key)
        for key in exact_low_keys
    }:
        raise ContractError("UI capture low-latency audit differs")

    error_scan = manifest.get("error_scan", {})
    if (
        error_scan.get("accepted") is not True
        or error_scan.get("blocking_findings") != []
    ):
        raise ContractError("UI capture runtime error scan is not clean")
    processes = manifest.get("processes")
    if (
        not isinstance(processes, Mapping)
        or set(processes) != {"tracker", "recorder", "player"}
    ):
        raise ContractError("UI capture process set differs")
    for name, process in processes.items():
        if (
            not isinstance(process, Mapping)
            or process.get("return_code") not in (-2, 0, 130)
            or not isinstance(process.get("command"), list)
            or not process.get("command")
        ):
            raise ContractError(f"UI capture {name} process differs")
        _validate_file_record(
            process.get("log"), label=f"UI capture {name} log"
        )
    provenance = manifest.get("provenance", {})
    if re.fullmatch(r"[0-9a-f]{40}", str(provenance.get("git_head"))) is None:
        raise ContractError("UI capture Git provenance is malformed")
    _validate_file_record(
        provenance.get("runner"), label="UI capture runner"
    )
    return {
        "path": str(manifest_path.resolve()),
        "file_sha256": _sha256_file(manifest_path),
        "manifest_sha256": declared_digest,
        "artifact_kind": manifest["artifact_kind"],
        "evidence_scope": manifest["evidence_scope"],
        "formal_acceptance_eligible": False,
        "capture_completed": True,
        "git_head": provenance.get("git_head"),
        "ros_domain_id": provenance.get("ros_domain_id"),
        "output_bag_identity": manifest["output_bag_identity"],
        "runtime_binding": observed_runtime,
        "topic_counts": dict(sorted(observed_counts.items())),
        "topic_serialized_sequence_sha256": observed_hashes,
        "receive_delay_from_detection": manifest_low[
            "receive_delay_from_detection"
        ],
        "fresh_track_instances": manifest_low[
            "fresh_track_instances"
        ],
        "pending_speed_instances": manifest_low[
            "pending_speed_instances"
        ],
        "initialized_speed_instances": manifest_low[
            "initialized_speed_instances"
        ],
        "coasting_instances": manifest_low["coasting_instances"],
        "process_logs_verified": True,
        "blocking_runtime_errors": 0,
    }


def _read_path_triplets(
    raw_bag: Path,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    from nav_msgs.msg import Path as PathMessage
    from rclpy.serialization import deserialize_message

    reader = _open_reader(raw_bag, PATH_TOPICS)
    types = _topic_types(reader)
    _require_topic_types(
        types,
        {topic: "nav_msgs/msg/Path" for topic in PATH_TOPICS},
        label="raw Laguna path bag",
    )
    by_stamp: dict[int, dict[str, Any]] = defaultdict(dict)
    serialized_by_topic: dict[str, list[bytes]] = {
        topic: [] for topic in PATH_TOPICS
    }
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, PathMessage)
        stamp = _stamp_ns(message.header)
        if topic in by_stamp[stamp]:
            raise ContractError(f"duplicate raw Path at {stamp}:{topic}")
        if message.header.frame_id != MAP_FRAME:
            raise ContractError(f"raw Path is not in map: {topic}")
        if not message.poses:
            raise ContractError(f"raw Path is empty: {topic}:{stamp}")
        for index, pose in enumerate(message.poses):
            values = (
                float(pose.pose.position.x),
                float(pose.pose.position.y),
                float(pose.pose.position.z),
                float(pose.pose.orientation.x),
                float(pose.pose.orientation.y),
                float(pose.pose.orientation.z),
                float(pose.pose.orientation.w),
            )
            if pose.header.frame_id != MAP_FRAME or not all(
                math.isfinite(value) for value in values
            ):
                raise ContractError(
                    f"raw Path geometry differs: {topic}:{stamp}:{index}"
                )
        by_stamp[stamp][topic] = message
        serialized_by_topic[topic].append(bytes(serialized))
    complete = {
        stamp: messages
        for stamp, messages in by_stamp.items()
        if set(messages) == set(PATH_TOPICS)
    }
    if not complete:
        raise ContractError("raw Laguna bag has no complete path triplet")
    return (
        complete,
        {
            "bag_path": str(raw_bag.resolve()),
            "complete_triplets": len(complete),
            "source_topic_message_counts": {
                topic: len(messages)
                for topic, messages in sorted(serialized_by_topic.items())
            },
            "source_topic_sequence_sha256": {
                topic: _serialized_sequence_sha256(messages)
                for topic, messages in sorted(serialized_by_topic.items())
            },
            "geometry_validation": "NONEMPTY_FINITE_MAP_FRAME",
        },
    )


def _retime_path(message: Any, stamp_ns: int) -> Any:
    output = deepcopy(message)
    _assign_stamp(output.header, stamp_ns)
    output.header.frame_id = MAP_FRAME
    for pose in output.poses:
        _assign_stamp(pose.header, stamp_ns)
        pose.header.frame_id = MAP_FRAME
    return output


def _validate_inputs(
    *,
    stage_b_bag: Path,
    stage_c_bag: Path,
    stage_b_acceptance: Mapping[str, Any],
    stage_c_acceptance: Mapping[str, Any],
    stage_b_evaluation: Mapping[str, Any],
    stage_b_evaluation_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], list[Mapping[str, Any]]]:
    # Stage B's accepted canonical manifest predates the Stage-C capture
    # format and intentionally uses its own full-file manifest encoding.
    # Reuse that already-tested implementation instead of silently treating
    # the two aggregate formats as interchangeable.
    from build_stage_b_result_manifest import directory_identity

    if stage_b_acceptance.get("engineering_verdict") != "PASS":
        raise ContractError("Stage-B compact acceptance is not PASS")
    if stage_c_acceptance.get("engineering_verdict") != "PASS":
        raise ContractError("Stage-C compact acceptance is not PASS")
    if not bool(stage_c_acceptance.get("commit_allowed")):
        raise ContractError("Stage-C compact acceptance does not allow commit")
    stage_b_identity = directory_identity(stage_b_bag.resolve())
    stage_c_identity = _bag_identity(stage_c_bag)
    sealed_b = stage_b_acceptance.get("sealed_replay", {})
    formal_c = stage_c_acceptance.get("formal_replay", {})
    if (
        sealed_b.get("frames") != EXPECTED_FRAMES
        or sealed_b.get("windows") != EXPECTED_WINDOWS
        or sealed_b.get("frames_per_window") != FRAMES_PER_WINDOW
        or formal_c.get("frames") != EXPECTED_FRAMES
        or formal_c.get("windows") != EXPECTED_WINDOWS
        or formal_c.get("frames_per_window") != FRAMES_PER_WINDOW
    ):
        raise ContractError(
            "accepted Stage-B/Stage-C sealed600 window contract differs"
        )
    expected_b = (
        sealed_b.get("result_bag", {}).get("aggregate_sha256")
    )
    expected_c = formal_c.get("aggregate_sha256")
    if stage_b_identity["aggregate_sha256"] != expected_b:
        raise ContractError("live Stage-B bag identity differs from acceptance")
    if stage_c_identity["aggregate_sha256"] != expected_c:
        raise ContractError("live Stage-C bag identity differs from acceptance")
    expected_evaluation_sha256 = (
        stage_b_acceptance.get("evidence", {})
        .get("pose_evaluation_sha256")
    )
    if (
        not isinstance(expected_evaluation_sha256, str)
        or stage_b_evaluation_sha256 != expected_evaluation_sha256
    ):
        raise ContractError(
            "Stage-B evaluation file differs from accepted pose evidence"
        )
    if (
        stage_b_evaluation.get("result_binding", {}).get("aggregate_sha256")
        != expected_b
    ):
        raise ContractError("Stage-B evaluation is not bound to Stage-B bag")
    frames = stage_b_evaluation.get("frames")
    if not isinstance(frames, list) or len(frames) != EXPECTED_FRAMES:
        raise ContractError("Stage-B evaluation does not contain 600 frames")
    stamps = [int(frame.get("stamp_ns", -1)) for frame in frames]
    if stamps != sorted(stamps):
        raise ContractError("Stage-B evaluation stamps are not ordered")
    target_reference = (
        stage_b_acceptance.get("inputs", {}).get("target_reference", {})
    )
    expected_reference = {
        "source_topic": "/transponder/in",
        "converted_topic": "/perception/tracked_objects",
        "car_id": 10,
        "known_untracked_observation_vehicle": "Tesla Cybertruck",
        "scene_model": "open_world",
    }
    if any(
        target_reference.get(key) != value
        for key, value in expected_reference.items()
    ):
        raise ContractError(
            "Stage-B acceptance reference/open-world contract changed"
        )
    evaluation_reference = stage_b_evaluation.get("reference", {})
    if (
        evaluation_reference.get("target_topic")
        != "/perception/tracked_objects"
        or "id=10"
        not in str(evaluation_reference.get("description", ""))
        or stage_b_evaluation.get("independent_ground_truth") is not False
        or stage_b_evaluation.get("id10_excluded_candidate_proxy", {}).get(
            "semantic_false_positive_ground_truth"
        )
        is not False
    ):
        raise ContractError(
            "Stage-B evaluation is not the id10 open-world proxy contract"
        )
    return stage_b_identity, stage_c_identity, frames


def _layout_required_topics(layout: Mapping[str, Any]) -> set[str]:
    configs = layout.get("configById")
    if not isinstance(configs, Mapping):
        raise ContractError("Foxglove layout has no configById object")
    required: set[str] = set()
    for config in configs.values():
        if not isinstance(config, Mapping):
            continue
        topics = config.get("topics")
        if isinstance(topics, Mapping):
            required.update(
                str(topic)
                for topic, topic_config in topics.items()
                if isinstance(topic_config, Mapping)
                and bool(topic_config.get("visible"))
            )
        paths = config.get("paths")
        if isinstance(paths, list):
            for item in paths:
                if not isinstance(item, Mapping) or not item.get("enabled"):
                    continue
                value = str(item.get("value", ""))
                if value.startswith("/"):
                    required.add(value.split(".", 1)[0])
        diagnostic_topic = config.get("topicToRender")
        if isinstance(diagnostic_topic, str) and diagnostic_topic.startswith(
            "/"
        ):
            required.add(diagnostic_topic)
    return required


def _audit_output(
    output_bag: Path,
    *,
    expected_types: Mapping[str, str],
    expected_counts: Mapping[str, int],
    expected_detection_stamps: Sequence[int],
    expected_low_latency_sequence_sha256: Mapping[str, str],
    expected_low_latency_receive_delay: Mapping[str, Mapping[str, Any]],
    layout: Mapping[str, Any],
) -> dict[str, Any]:
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from visualization_msgs.msg import Marker, MarkerArray

    reader = _open_reader(output_bag)
    observed_types = _topic_types(reader)
    _require_topic_types(
        observed_types, expected_types, label="Foxglove output bag"
    )
    counts: Counter[str] = Counter()
    detection_marker_stamps: list[int] = []
    reference_marker_stamps: list[int] = []
    reference_resolved_frames = 0
    detection_heading_labels: Counter[str] = Counter()
    marker_failures: list[str] = []
    confirmed_tracks_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, float]]
    ] = {}
    confirmed_markers_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, float]]
    ] = {}
    confirmed_visualization_errors: list[str] = []
    all_tracks_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, Any]]
    ] = {}
    low_tracks_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, Any]]
    ] = {}
    low_markers_by_stamp: dict[int, Any] = {}
    low_latency_errors: list[str] = []
    detection_receive_by_stamp: dict[int, int] = {}
    low_receive_by_topic: dict[str, dict[int, int]] = {
        topic: {} for topic in LOW_LATENCY_COPY_TOPICS
    }
    low_serialized_sequences: dict[str, list[bytes]] = {
        topic: [] for topic in LOW_LATENCY_COPY_TOPICS
    }
    while reader.has_next():
        topic, serialized, receive_ns = reader.read_next()
        counts[topic] += 1
        if topic == DETECTION_TOPIC:
            message = deserialize_message(serialized, PointCloud2)
            stamp = _stamp_ns(message.header)
            if stamp in detection_receive_by_stamp:
                low_latency_errors.append(
                    f"{stamp}:{topic}:duplicate receive stamp"
                )
            else:
                detection_receive_by_stamp[stamp] = int(receive_ns)
            continue
        if topic in (ALL_TRACKS_TOPIC, LOW_LATENCY_CLOUD_TOPIC):
            message = deserialize_message(serialized, PointCloud2)
            stamp = _stamp_ns(message.header)
            target = (
                all_tracks_by_stamp
                if topic == ALL_TRACKS_TOPIC
                else low_tracks_by_stamp
            )
            if stamp in target:
                low_latency_errors.append(f"{stamp}:{topic}:duplicate")
                continue
            try:
                target[stamp] = decode_track_state_records(
                    message,
                    require_current_association=(
                        topic == LOW_LATENCY_CLOUD_TOPIC
                    ),
                )
            except ContractError as error:
                low_latency_errors.append(f"{stamp}:{topic}:{error}")
            if topic == LOW_LATENCY_CLOUD_TOPIC:
                low_receive_by_topic[topic][stamp] = int(receive_ns)
                low_serialized_sequences[topic].append(bytes(serialized))
            continue
        if topic == LOW_LATENCY_MARKERS_TOPIC:
            message = deserialize_message(serialized, MarkerArray)
            stamp = (
                _stamp_ns(message.markers[0].header)
                if message.markers
                else -1
            )
            if stamp in low_markers_by_stamp:
                low_latency_errors.append(f"{stamp}:{topic}:duplicate")
            else:
                low_markers_by_stamp[stamp] = message
                low_receive_by_topic[topic][stamp] = int(receive_ns)
                low_serialized_sequences[topic].append(bytes(serialized))
            continue
        if topic == TRACKED_CLOUD_TOPIC:
            message = deserialize_message(serialized, PointCloud2)
            stamp = _stamp_ns(message.header)
            if stamp in confirmed_tracks_by_stamp:
                confirmed_visualization_errors.append(
                    f"{stamp}:duplicate confirmed-track cloud"
                )
                continue
            try:
                confirmed_tracks_by_stamp[stamp] = (
                    decode_confirmed_track_records(message)
                )
            except ContractError as error:
                confirmed_visualization_errors.append(f"{stamp}:{error}")
            continue
        if topic == TRACKED_MARKERS_TOPIC:
            message = deserialize_message(serialized, MarkerArray)
            stamp = (
                _stamp_ns(message.markers[0].header)
                if message.markers
                else -1
            )
            if stamp in confirmed_markers_by_stamp:
                confirmed_visualization_errors.append(
                    f"{stamp}:duplicate confirmed-track markers"
                )
                continue
            try:
                confirmed_markers_by_stamp[stamp] = (
                    decode_confirmed_marker_records(message)
                )
            except ContractError as error:
                confirmed_visualization_errors.append(f"{stamp}:{error}")
            continue
        if topic not in (DETECTION_MARKERS_TOPIC, REFERENCE_MARKERS_TOPIC):
            continue
        message = deserialize_message(serialized, MarkerArray)
        if not message.markers:
            marker_failures.append(f"{topic}:empty MarkerArray")
            continue
        clear = message.markers[0]
        stamp = _stamp_ns(clear.header)
        if (
            clear.action != Marker.DELETEALL
            or clear.header.frame_id != MAP_FRAME
        ):
            marker_failures.append(f"{topic}:{stamp}:bad cleanup")
        for marker in message.markers[1:]:
            if marker.header.frame_id != MAP_FRAME:
                marker_failures.append(f"{topic}:{stamp}:non-map marker")
        if topic == DETECTION_MARKERS_TOPIC:
            detection_marker_stamps.append(stamp)
            for marker in message.markers:
                if marker.type != Marker.TEXT_VIEW_FACING:
                    continue
                if "YAW=TRACK" in marker.text:
                    detection_heading_labels["YAW=TRACK"] += 1
                elif "YAW=VAR" in marker.text:
                    detection_heading_labels["YAW=VAR"] += 1
        else:
            reference_marker_stamps.append(stamp)
            labels = [
                marker.text
                for marker in message.markers
                if marker.type == Marker.TEXT_VIEW_FACING
            ]
            if labels and labels != [
                "REF id10 | transponder-derived | offline only"
            ]:
                marker_failures.append(f"{topic}:{stamp}:reference label")
            if labels:
                reference_resolved_frames += 1
    for stamp in expected_detection_stamps:
        tracks = confirmed_tracks_by_stamp.get(int(stamp))
        markers = confirmed_markers_by_stamp.get(int(stamp))
        if tracks is None or markers is None:
            continue
        confirmed_visualization_errors.extend(
            f"{stamp}:{failure}"
            for failure in confirmed_visualization_failures(tracks, markers)
        )
        all_records = all_tracks_by_stamp.get(int(stamp))
        low_records = low_tracks_by_stamp.get(int(stamp))
        low_marker_message = low_markers_by_stamp.get(int(stamp))
        if (
            all_records is None
            or low_records is None
            or low_marker_message is None
        ):
            continue
        expected_low = {
            key: record
            for key, record in all_records.items()
            if bool(record["associated"])
        }
        if set(low_records) != set(expected_low):
            low_latency_errors.append(
                f"{stamp}:fresh/all-track composite IDs disagree"
            )
        else:
            for key, record in low_records.items():
                if record["raw_point"] != expected_low[key]["raw_point"]:
                    low_latency_errors.append(
                        f"{stamp}:{key}:fresh/all-track payload differs"
                    )
        low_latency_errors.extend(
            f"{stamp}:{failure}"
            for failure in low_latency_visualization_failures(
                low_records, low_marker_message
            )
        )
    metadata_counts = _metadata_count_summary(output_bag)
    reader_message_count = sum(counts.values())
    expected_stamps = list(expected_detection_stamps)
    confirmed_instances = sum(
        len(records) for records in confirmed_tracks_by_stamp.values()
    )
    low_latency_instances = sum(
        len(records) for records in low_tracks_by_stamp.values()
    )
    low_latency_pending_instances = sum(
        not bool(record["kinematics_initialized"])
        for records in low_tracks_by_stamp.values()
        for record in records.values()
    )
    observed_low_latency_sequence_sha256 = {
        topic: _serialized_sequence_sha256(messages)
        for topic, messages in sorted(low_serialized_sequences.items())
    }
    observed_low_latency_receive_delay: dict[str, dict[str, Any]] = {}
    if list(detection_receive_by_stamp) == expected_stamps:
        for topic in LOW_LATENCY_COPY_TOPICS:
            receive_by_stamp = low_receive_by_topic[topic]
            if list(receive_by_stamp) != expected_stamps:
                continue
            offsets_ns = [
                receive_by_stamp[stamp]
                - detection_receive_by_stamp[stamp]
                for stamp in expected_stamps
            ]
            observed_low_latency_receive_delay[topic] = (
                _latency_summary_ms(offsets_ns)
            )
    checks = {
        "topic_set_exact": (
            set(observed_types) == set(expected_types)
        ),
        "topic_counts_exact": (
            dict(sorted(counts.items()))
            == {
                topic: int(count)
                for topic, count in sorted(expected_counts.items())
            }
        ),
        "detection_markers_one_per_input": (
            detection_marker_stamps == expected_stamps
        ),
        "reference_markers_one_per_input": (
            reference_marker_stamps == expected_stamps
        ),
        "paths_once_per_window": all(
            counts[topic] == EXPECTED_WINDOWS for topic in PATH_TOPICS
        ),
        "stage_b_join_complete": all(
            counts[topic] == EXPECTED_FRAMES
            for topic in STAGE_B_JOIN_TOPICS
        ),
        "marker_contract_clean": not marker_failures,
        "confirmed_track_clouds_one_per_input": (
            list(confirmed_tracks_by_stamp) == expected_stamps
        ),
        "confirmed_track_markers_one_per_input": (
            list(confirmed_markers_by_stamp) == expected_stamps
        ),
        "all_confirmed_tracks_have_position_velocity_speed_markers": (
            confirmed_instances > 0 and not confirmed_visualization_errors
        ),
        "low_latency_clouds_one_per_input": (
            list(low_tracks_by_stamp) == expected_stamps
        ),
        "low_latency_markers_one_per_input": (
            list(low_markers_by_stamp) == expected_stamps
        ),
        "all_low_latency_tracks_are_fresh_and_visualized": (
            low_latency_instances > 0
            and low_latency_pending_instances > 0
            and not low_latency_errors
        ),
        "low_latency_serialized_bytes_preserved": (
            observed_low_latency_sequence_sha256
            == dict(expected_low_latency_sequence_sha256)
        ),
        "low_latency_receive_offsets_preserved": all(
            observed_low_latency_receive_delay.get(topic, {}).get(
                "offset_sequence_sha256"
            )
            == expected_low_latency_receive_delay.get(topic, {}).get(
                "offset_sequence_sha256"
            )
            for topic in LOW_LATENCY_COPY_TOPICS
        ),
        "layout_visible_topics_present": (
            _layout_required_topics(layout) <= set(observed_types)
        ),
        "online_truth_topics_absent": not {
            "/transponder/in",
            "/perception/tracked_objects",
        }.intersection(observed_types),
        "no_reference_to_tracker_topic": all(
            not topic.startswith("/lidar_detection/vehicle_detections")
            or topic == DETECTION_TOPIC
            for topic in observed_types
        ),
        "metadata_message_counts_consistent": (
            metadata_counts["file_count"] == 1
            and metadata_counts["message_count"] == reader_message_count
            and metadata_counts["topic_message_count"]
            == reader_message_count
            and metadata_counts["file_message_count"]
            == reader_message_count
        ),
    }
    failures = [name for name, passed in checks.items() if not passed]
    if marker_failures:
        failures.extend(marker_failures[:20])
    if confirmed_visualization_errors:
        failures.extend(confirmed_visualization_errors[:20])
    if low_latency_errors:
        failures.extend(low_latency_errors[:20])
    return {
        "accepted": not failures,
        "checks": checks,
        "failures": failures,
        "topic_counts": dict(sorted(counts.items())),
        "topic_types": dict(sorted(observed_types.items())),
        "metadata_counts": metadata_counts,
        "reader_message_count": reader_message_count,
        "confirmed_visualization": {
            "instances": confirmed_instances,
            "errors": confirmed_visualization_errors[:20],
            "required_namespaces": [
                "stage_c_position_ring",
                "stage_c_velocity",
                "stage_c_speed_label",
            ],
            "speed_units": ["m/s", "km/h"],
        },
        "detection_visualization": {
            "heading_labels": dict(sorted(detection_heading_labels.items())),
            "legacy_ambiguous_REF": 0,
        },
        "reference_visualization": {
            "resolved_frames": reference_resolved_frames,
            "clear_only_frames": (
                len(reference_marker_stamps) - reference_resolved_frames
            ),
        },
        "low_latency_visualization": {
            "instances": low_latency_instances,
            "pending_speed_instances": low_latency_pending_instances,
            "errors": low_latency_errors[:20],
            "required_namespaces": [
                "stage_c_low_latency_position_ring",
                "stage_c_low_latency_velocity",
                "stage_c_low_latency_state_label",
            ],
            "freshness": "associated-current-frame",
            "coasting_instances": 0,
            "serialized_sequence_sha256":
                observed_low_latency_sequence_sha256,
            "receive_delay_from_detection":
                observed_low_latency_receive_delay,
        },
        "required_layout_topics": sorted(_layout_required_topics(layout)),
    }


def build_demo_bag(
    *,
    stage_b_bag: Path,
    stage_c_bag: Path,
    stage_c_ui_bag: Path,
    stage_c_ui_capture_path: Path,
    raw_bag: Path,
    stage_b_acceptance_path: Path,
    stage_c_acceptance_path: Path,
    stage_b_evaluation_path: Path,
    layout_path: Path,
    output_bag: Path,
) -> dict[str, Any]:
    import rosbag2_py
    from rclpy.serialization import (
        deserialize_message,
        serialize_message,
    )
    from sensor_msgs.msg import PointCloud2

    if output_bag.exists():
        raise FileExistsError(f"output bag already exists: {output_bag}")
    stage_b_acceptance = _load_json(stage_b_acceptance_path)
    stage_c_acceptance = _load_json(stage_c_acceptance_path)
    stage_b_evaluation = _load_json(stage_b_evaluation_path)
    stage_b_evaluation_sha256 = _sha256_file(stage_b_evaluation_path)
    layout = _load_json(layout_path)
    stage_b_identity, stage_c_identity, frame_reports = _validate_inputs(
        stage_b_bag=stage_b_bag,
        stage_c_bag=stage_c_bag,
        stage_b_acceptance=stage_b_acceptance,
        stage_c_acceptance=stage_c_acceptance,
        stage_b_evaluation=stage_b_evaluation,
        stage_b_evaluation_sha256=stage_b_evaluation_sha256,
    )
    vehicle_length_m = float(
        stage_b_acceptance["wire_contract"]["vehicle_length_m"]
    )
    vehicle_width_m = float(
        stage_b_acceptance["wire_contract"]["vehicle_width_m"]
    )
    stage_b_join, stage_b_join_types = _read_stage_b_join(stage_b_bag)
    path_triplets, path_source_audit = _read_path_triplets(raw_bag)
    expected_stamps = [
        int(frame_report["stamp_ns"]) for frame_report in frame_reports
    ]
    (
        low_latency_join,
        low_latency_types,
        low_latency_capture_audit,
    ) = _read_low_latency_join(
        formal_bag=stage_c_bag,
        ui_bag=stage_c_ui_bag,
        expected_stamps=expected_stamps,
    )
    ui_capture_manifest_evidence = _validate_ui_capture_manifest(
        manifest_path=stage_c_ui_capture_path,
        ui_bag=stage_c_ui_bag,
        stage_b_identity=stage_b_identity,
        stage_c_identity=stage_c_identity,
        stage_b_acceptance=stage_b_acceptance,
        stage_c_acceptance=stage_c_acceptance,
        low_latency_capture_audit=low_latency_capture_audit,
    )

    reader = _open_reader(stage_c_bag, STAGE_C_COPY_TOPICS)
    stage_c_types = _topic_types(reader)
    expected_stage_c_types = {
        "/clock": "rosgraph_msgs/msg/Clock",
        DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
        TRACKED_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
        ALL_TRACKS_TOPIC: "sensor_msgs/msg/PointCloud2",
        "/lidar_detection/tracked_vehicle_poses":
            "geometry_msgs/msg/PoseArray",
        TRACKED_MARKERS_TOPIC: "visualization_msgs/msg/MarkerArray",
        "/lidar_detection/segmentation_latency_ms": "std_msgs/msg/Float64",
        "/lidar_detection/vehicle_detection_latency_ms":
            "std_msgs/msg/Float64",
        "/lidar_detection/vehicle_detection_total_latency_ms":
            "std_msgs/msg/Float64",
        "/lidar_detection/target_tracking_diagnostics":
            "diagnostic_msgs/msg/DiagnosticArray",
        "/lidar_detection/target_tracking_latency_ms":
            "std_msgs/msg/Float64",
    }
    _require_topic_types(
        stage_c_types, expected_stage_c_types, label="Stage-C formal bag"
    )

    output_bag.parent.mkdir(parents=True, exist_ok=True)
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(
            uri=str(output_bag.resolve()), storage_id="mcap"
        ),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    output_types = {
        **expected_stage_c_types,
        **stage_b_join_types,
        **low_latency_types,
        **GENERATED_TOPIC_TYPES,
    }
    for topic, message_type in sorted(output_types.items()):
        writer.create_topic(
            rosbag2_py.TopicMetadata(0, topic, message_type, "cdr")
        )

    detection_stamps: list[int] = []
    copied_counts: Counter[str] = Counter()
    copied_low_latency_counts: Counter[str] = Counter()
    detection_ordinal = 0
    selected_path_sources: list[dict[str, int]] = []
    while reader.has_next():
        topic, serialized, receive_ns = reader.read_next()
        writer.write(topic, serialized, receive_ns)
        copied_counts[topic] += 1
        if topic != DETECTION_TOPIC:
            continue
        if detection_ordinal >= EXPECTED_FRAMES:
            raise ContractError("Stage-C formal bag has more than 600 frames")
        cloud = deserialize_message(serialized, PointCloud2)
        stamp = _stamp_ns(cloud.header)
        expected_stamp = int(frame_reports[detection_ordinal]["stamp_ns"])
        if stamp != expected_stamp:
            raise ContractError(
                f"Stage-C/Stage-B semantic stamp mismatch at "
                f"{detection_ordinal}: {stamp} != {expected_stamp}"
            )
        detection_stamps.append(stamp)

        for join_topic in STAGE_B_JOIN_TOPICS:
            joined = stage_b_join[join_topic].get(stamp)
            if joined is None:
                raise ContractError(
                    f"missing Stage-B join message {join_topic}:{stamp}"
                )
            writer.write(join_topic, joined, receive_ns)
        for low_latency_topic in LOW_LATENCY_COPY_TOPICS:
            joined = low_latency_join[low_latency_topic].get(stamp)
            if joined is None:
                raise ContractError(
                    "missing Stage-C low-latency join message "
                    f"{low_latency_topic}:{stamp}"
                )
            serialized_low, receive_offset_ns = joined
            writer.write(
                low_latency_topic,
                serialized_low,
                int(receive_ns) + int(receive_offset_ns),
            )
            copied_low_latency_counts[low_latency_topic] += 1

        detection_markers = make_detection_markers(cloud)
        writer.write(
            DETECTION_MARKERS_TOPIC,
            serialize_message(detection_markers),
            receive_ns,
        )
        reference_markers = make_reference_markers(
            stamp,
            frame_reports[detection_ordinal],
            vehicle_length_m=vehicle_length_m,
            vehicle_width_m=vehicle_width_m,
        )
        writer.write(
            REFERENCE_MARKERS_TOPIC,
            serialize_message(reference_markers),
            receive_ns,
        )

        if detection_ordinal % FRAMES_PER_WINDOW == 0:
            path_stamp = choose_nearest_path_stamp(stamp, path_triplets)
            selected_path_sources.append(
                {
                    "target_detection_stamp_ns": stamp,
                    "source_path_stamp_ns": path_stamp,
                }
            )
            for path_topic in PATH_TOPICS:
                path_message = _retime_path(
                    path_triplets[path_stamp][path_topic], stamp
                )
                writer.write(
                    path_topic,
                    serialize_message(path_message),
                    receive_ns,
                )
        detection_ordinal += 1

    if detection_ordinal != EXPECTED_FRAMES:
        raise ContractError(
            f"Stage-C formal detection frames {detection_ordinal} != 600"
        )
    del writer
    metadata_normalization = normalize_single_file_metadata_count(output_bag)

    expected_output_counts = {
        **{topic: int(count) for topic, count in copied_counts.items()},
        **{topic: EXPECTED_FRAMES for topic in STAGE_B_JOIN_TOPICS},
        **{topic: EXPECTED_FRAMES for topic in LOW_LATENCY_COPY_TOPICS},
        DETECTION_MARKERS_TOPIC: EXPECTED_FRAMES,
        REFERENCE_MARKERS_TOPIC: EXPECTED_FRAMES,
        **{topic: EXPECTED_WINDOWS for topic in PATH_TOPICS},
    }
    audit = _audit_output(
        output_bag,
        expected_types=output_types,
        expected_counts=expected_output_counts,
        expected_detection_stamps=detection_stamps,
        expected_low_latency_sequence_sha256=(
            low_latency_capture_audit[
                "low_latency_topic_sequence_sha256"
            ]
        ),
        expected_low_latency_receive_delay=(
            low_latency_capture_audit[
                "receive_delay_from_detection"
            ]
        ),
        layout=layout,
    )
    output_identity = _bag_identity(output_bag)
    report = {
        "schema_version": 1,
        "artifact_kind": "laguna_foxglove_abc_demo_bag",
        "evidence_scope": "FOXGLOVE_VISUALIZATION_ONLY",
        "formal_acceptance_eligible": False,
        "stage_c_metrics_changed": False,
        "accepted": bool(audit["accepted"]),
        "failures": list(audit["failures"]),
        "input_evidence": {
            "stage_b_bag": stage_b_identity,
            "stage_c_bag": stage_c_identity,
            "stage_c_ui_capture": ui_capture_manifest_evidence,
            "stage_c_ui_content": low_latency_capture_audit,
            "stage_b_acceptance_sha256": _sha256_file(
                stage_b_acceptance_path
            ),
            "stage_c_acceptance_sha256": _sha256_file(
                stage_c_acceptance_path
            ),
            "stage_b_evaluation_sha256": stage_b_evaluation_sha256,
            "raw_path_bag": str(raw_bag.resolve()),
            "raw_path_topics_only": list(PATH_TOPICS),
            "raw_path_evidence": {
                **path_source_audit,
                "selected_triplets": selected_path_sources,
                "selected_triplets_sha256":
                    _canonical_json_sha256(selected_path_sources),
            },
        },
        "layout": {
            "path": str(layout_path.resolve()),
            "sha256": _sha256_file(layout_path),
            "fixed_frame": layout.get("globalVariables", {}).get(
                "fixed_frame"
            ),
        },
        "reference_contract": {
            "source": (
                "Stage-B offline id10 transponder-derived evaluation proxy"
            ),
            "online_tracker_input": False,
            "primary_selection": False,
            "semantic_false_positive_inference": False,
            "unmatched_tracks": "OPEN_WORLD_UNRESOLVED",
            "possible_uninstrumented_vehicle":
                "POSSIBLE_NOT_SEMANTICALLY_CONFIRMED",
        },
        "output_bag": output_identity,
        "metadata_normalization": metadata_normalization,
        "copied_stage_c_counts": dict(sorted(copied_counts.items())),
        "copied_low_latency_counts": dict(
            sorted(copied_low_latency_counts.items())
        ),
        "audit": audit,
    }
    if not report["accepted"]:
        raise ContractError(f"output audit failed: {report['failures']}")
    return report


def argument_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    if not (repository / "package.xml").is_file():
        try:
            from ament_index_python.packages import (
                get_package_share_directory,
            )

            repository = Path(
                get_package_share_directory("lidar_detection")
            )
        except (ImportError, LookupError) as error:
            raise RuntimeError(
                "cannot locate lidar_detection source or package share"
            ) from error
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-bag", type=Path, required=True)
    parser.add_argument("--stage-c-bag", type=Path, required=True)
    parser.add_argument("--stage-c-ui-bag", type=Path, required=True)
    parser.add_argument(
        "--stage-c-ui-capture",
        type=Path,
        required=True,
        help=(
            "completed truth-free UI capture manifest bound to "
            "--stage-c-ui-bag"
        ),
    )
    parser.add_argument("--raw-bag", type=Path, required=True)
    parser.add_argument(
        "--stage-b-acceptance",
        type=Path,
        default=repository / "docs/stage_b_acceptance.json",
    )
    parser.add_argument(
        "--stage-c-acceptance",
        type=Path,
        default=repository / "docs/stage_c_acceptance.json",
    )
    parser.add_argument(
        "--stage-b-evaluation",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--layout",
        type=Path,
        default=(
            repository
            / "config/foxglove/laguna_lidar_detection_abc.json"
        ),
    )
    parser.add_argument("--output-bag", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        if arguments.output_report.exists():
            raise FileExistsError(
                f"refusing to overwrite {arguments.output_report.resolve()}"
            )
        report = build_demo_bag(
            stage_b_bag=arguments.stage_b_bag,
            stage_c_bag=arguments.stage_c_bag,
            stage_c_ui_bag=arguments.stage_c_ui_bag,
            stage_c_ui_capture_path=arguments.stage_c_ui_capture,
            raw_bag=arguments.raw_bag,
            stage_b_acceptance_path=arguments.stage_b_acceptance,
            stage_c_acceptance_path=arguments.stage_c_acceptance,
            stage_b_evaluation_path=arguments.stage_b_evaluation,
            layout_path=arguments.layout,
            output_bag=arguments.output_bag,
        )
        _write_json_atomic_new(arguments.output_report, report)
    except (
        ContractError,
        FileExistsError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        print(f"Foxglove demo build failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "accepted": report["accepted"],
                "output_bag": report["output_bag"]["path"],
                "aggregate_sha256": report["output_bag"][
                    "aggregate_sha256"
                ],
                "report": str(arguments.output_report.resolve()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
