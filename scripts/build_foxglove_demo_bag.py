#!/usr/bin/env python3
"""Build and audit a self-contained Laguna A/B/C Foxglove replay bag.

The accepted Stage-C bag intentionally contains only the synchronous tracking
contract.  This visualization-only builder preserves those serialized
messages and their receive timeline, joins already-accepted Stage-B
diagnostics/map poses by the exact sensor-header stamp, and adds:

* planar Stage-B rectangles in ``map``;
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
from pathlib import Path
import re
import struct
import sys
from typing import Any, Iterable, Mapping, Sequence


EXPECTED_FRAMES = 960
EXPECTED_WINDOWS = 8
FRAMES_PER_WINDOW = 120
MAP_FRAME = "map"
DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
TRACKED_CLOUD_TOPIC = "/lidar_detection/tracked_vehicles"
TRACKED_MARKERS_TOPIC = "/lidar_detection/tracked_vehicle_markers"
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
    "/lidar_detection/tracked_vehicles_all",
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
SPEED_LABEL_PATTERN = re.compile(
    r"E(?P<epoch>\d+):ID(?P<track_id>\d+)"
    r"\s+(?P<speed>[+-]?\d+\.\d) m/s"
    r"\s+(?P<speed_kmh>[+-]?\d+\.\d) km/h"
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
        raise ContractError("Stage-B join topics are not 960-frame complete")
    return output, expected


def _read_path_triplets(raw_bag: Path) -> dict[int, dict[str, Any]]:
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
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, PathMessage)
        stamp = _stamp_ns(message.header)
        if topic in by_stamp[stamp]:
            raise ContractError(f"duplicate raw Path at {stamp}:{topic}")
        if message.header.frame_id != MAP_FRAME:
            raise ContractError(f"raw Path is not in map: {topic}")
        by_stamp[stamp][topic] = message
    complete = {
        stamp: messages
        for stamp, messages in by_stamp.items()
        if set(messages) == set(PATH_TOPICS)
    }
    if not complete:
        raise ContractError("raw Laguna bag has no complete path triplet")
    return complete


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
    expected_b = (
        stage_b_acceptance.get("formal_replay", {})
        .get("result_bag", {})
        .get("aggregate_sha256")
    )
    expected_c = (
        stage_c_acceptance.get("formal_replay", {})
        .get("aggregate_sha256")
    )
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
        raise ContractError("Stage-B evaluation does not contain 960 frames")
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
    expected_detection_stamps: Sequence[int],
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
    marker_failures: list[str] = []
    confirmed_tracks_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, float]]
    ] = {}
    confirmed_markers_by_stamp: dict[
        int, dict[tuple[int, int], dict[str, float]]
    ] = {}
    confirmed_visualization_errors: list[str] = []
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        counts[topic] += 1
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
    for stamp in expected_detection_stamps:
        tracks = confirmed_tracks_by_stamp.get(int(stamp))
        markers = confirmed_markers_by_stamp.get(int(stamp))
        if tracks is None or markers is None:
            continue
        confirmed_visualization_errors.extend(
            f"{stamp}:{failure}"
            for failure in confirmed_visualization_failures(tracks, markers)
        )
    metadata_counts = _metadata_count_summary(output_bag)
    reader_message_count = sum(counts.values())
    expected_stamps = list(expected_detection_stamps)
    confirmed_instances = sum(
        len(records) for records in confirmed_tracks_by_stamp.values()
    )
    checks = {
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
        "required_layout_topics": sorted(_layout_required_topics(layout)),
    }


def build_demo_bag(
    *,
    stage_b_bag: Path,
    stage_c_bag: Path,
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
    from rosidl_runtime_py.utilities import get_message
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
    path_triplets = _read_path_triplets(raw_bag)

    reader = _open_reader(stage_c_bag, STAGE_C_COPY_TOPICS)
    stage_c_types = _topic_types(reader)
    expected_stage_c_types = {
        "/clock": "rosgraph_msgs/msg/Clock",
        DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
        TRACKED_CLOUD_TOPIC: "sensor_msgs/msg/PointCloud2",
        "/lidar_detection/tracked_vehicles_all": "sensor_msgs/msg/PointCloud2",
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
        **GENERATED_TOPIC_TYPES,
    }
    for topic, message_type in sorted(output_types.items()):
        writer.create_topic(
            rosbag2_py.TopicMetadata(0, topic, message_type, "cdr")
        )

    detection_stamps: list[int] = []
    copied_counts: Counter[str] = Counter()
    detection_ordinal = 0
    while reader.has_next():
        topic, serialized, receive_ns = reader.read_next()
        writer.write(topic, serialized, receive_ns)
        copied_counts[topic] += 1
        if topic != DETECTION_TOPIC:
            continue
        if detection_ordinal >= EXPECTED_FRAMES:
            raise ContractError("Stage-C formal bag has more than 960 frames")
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
            f"Stage-C formal detection frames {detection_ordinal} != 960"
        )
    del writer
    metadata_normalization = normalize_single_file_metadata_count(output_bag)

    audit = _audit_output(
        output_bag,
        expected_types=output_types,
        expected_detection_stamps=detection_stamps,
        layout=layout,
    )
    output_identity = _bag_identity(output_bag)
    report = {
        "schema_version": 1,
        "artifact_kind": "laguna_foxglove_abc_demo_bag",
        "accepted": bool(audit["accepted"]),
        "failures": list(audit["failures"]),
        "input_evidence": {
            "stage_b_bag": stage_b_identity,
            "stage_c_bag": stage_c_identity,
            "stage_b_acceptance_sha256": _sha256_file(
                stage_b_acceptance_path
            ),
            "stage_c_acceptance_sha256": _sha256_file(
                stage_c_acceptance_path
            ),
            "stage_b_evaluation_sha256": stage_b_evaluation_sha256,
            "raw_path_bag": str(raw_bag.resolve()),
            "raw_path_topics_only": list(PATH_TOPICS),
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
        report = build_demo_bag(
            stage_b_bag=arguments.stage_b_bag,
            stage_c_bag=arguments.stage_c_bag,
            raw_bag=arguments.raw_bag,
            stage_b_acceptance_path=arguments.stage_b_acceptance,
            stage_c_acceptance_path=arguments.stage_c_acceptance,
            stage_b_evaluation_path=arguments.stage_b_evaluation,
            layout_path=arguments.layout,
            output_bag=arguments.output_bag,
        )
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
    arguments.output_report.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
