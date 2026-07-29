#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))

from build_foxglove_demo_bag import (  # noqa: E402
    ContractError,
    _layout_required_topics,
    _metadata_count_summary,
    _rectangle_corners,
    choose_nearest_path_stamp,
    confirmed_visualization_failures,
    decode_confirmed_marker_records,
    decode_confirmed_track_records,
    decode_detection_records,
    make_detection_markers,
    make_reference_markers,
    normalize_single_file_metadata_count,
)


def detection_cloud(
    *,
    map_x: float = 10.0,
    map_y: float = -4.0,
    map_yaw: float = 0.0,
    length: float = 4.8666334,
    width: float = 2.0241857,
    heading_source: int = 0,
    cluster_label: int = 42,
):
    from sensor_msgs.msg import PointCloud2, PointField

    fields = (
        ("x", 0, PointField.FLOAT32),
        ("y", 4, PointField.FLOAT32),
        ("z", 8, PointField.FLOAT32),
        ("yaw", 12, PointField.FLOAT32),
        ("length", 16, PointField.FLOAT32),
        ("width", 20, PointField.FLOAT32),
        ("map_x", 24, PointField.FLOAT32),
        ("map_y", 28, PointField.FLOAT32),
        ("map_yaw", 32, PointField.FLOAT32),
        ("heading_source", 36, PointField.UINT32),
        ("cluster_label", 40, PointField.INT32),
    )
    message = PointCloud2()
    message.header.frame_id = "base_link"
    message.header.stamp.sec = 123
    message.header.stamp.nanosec = 456
    message.height = 1
    message.width = 1
    message.fields = [
        PointField(name=name, offset=offset, datatype=datatype, count=1)
        for name, offset, datatype in fields
    ]
    message.is_bigendian = False
    message.point_step = 80
    message.row_step = 80
    message.is_dense = True
    data = bytearray(80)
    struct.pack_into("<f", data, 16, length)
    struct.pack_into("<f", data, 20, width)
    struct.pack_into("<f", data, 24, map_x)
    struct.pack_into("<f", data, 28, map_y)
    struct.pack_into("<f", data, 32, map_yaw)
    struct.pack_into("<I", data, 36, heading_source)
    struct.pack_into("<i", data, 40, cluster_label)
    message.data = bytes(data)
    return message


def confirmed_cloud(*, epoch=2, track_id=7, speed_mps=14.25):
    from sensor_msgs.msg import PointCloud2, PointField

    message = PointCloud2()
    message.header.frame_id = "map"
    message.header.stamp.sec = 123
    message.header.stamp.nanosec = 456
    message.height = 1
    message.width = 1
    message.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(
            name="track_epoch",
            offset=12,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="track_id",
            offset=16,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="speed_mps",
            offset=20,
            datatype=PointField.FLOAT32,
            count=1,
        ),
    ]
    message.is_bigendian = False
    message.point_step = 176
    message.row_step = 176
    message.is_dense = True
    data = bytearray(176)
    struct.pack_into("<ff", data, 0, 10.0, -4.0)
    struct.pack_into("<II", data, 12, epoch, track_id)
    struct.pack_into("<f", data, 20, speed_mps)
    message.data = bytes(data)
    return message


def confirmed_markers(*, epoch=2, track_id=7, speed_mps=14.25):
    from visualization_msgs.msg import Marker, MarkerArray

    output = MarkerArray()
    clear = Marker()
    clear.header.frame_id = "map"
    clear.header.stamp.sec = 123
    clear.header.stamp.nanosec = 456
    clear.action = Marker.DELETEALL
    output.markers.append(clear)
    for namespace, marker_type in (
        ("stage_c_position_ring", Marker.LINE_STRIP),
        ("stage_c_velocity", Marker.ARROW),
        ("stage_c_speed_label", Marker.TEXT_VIEW_FACING),
    ):
        marker = Marker()
        marker.header = clear.header
        marker.ns = namespace
        marker.id = track_id
        marker.type = marker_type
        marker.action = Marker.ADD
        marker.pose.position.x = 10.0
        marker.pose.position.y = -4.0
        if namespace == "stage_c_speed_label":
            marker.text = (
                f"E{epoch}:ID{track_id}  {speed_mps:.1f} m/s  "
                f"{speed_mps * 3.6:.1f} km/h"
            )
        output.markers.append(marker)
    return output


def test_rectangle_geometry_is_planar_and_closed():
    corners = _rectangle_corners(10.0, -4.0, 0.0, 4.0, 2.0)
    assert corners == (
        (12.0, -3.0),
        (12.0, -5.0),
        (8.0, -5.0),
        (8.0, -3.0),
        (12.0, -3.0),
    )
    rotated = _rectangle_corners(0.0, 0.0, math.pi / 2.0, 4.0, 2.0)
    assert rotated[0] == pytest.approx((-1.0, 2.0))
    assert rotated[-1] == pytest.approx(rotated[0])


def test_exact_stage_b_fields_decode_and_bad_frame_fails_closed():
    message = detection_cloud()
    assert decode_detection_records(message) == [
        {
            "length": pytest.approx(4.8666334),
            "width": pytest.approx(2.0241857),
            "map_x": 10.0,
            "map_y": -4.0,
            "map_yaw": 0.0,
            "heading_source": 0,
            "cluster_label": 42,
        }
    ]
    message.header.frame_id = "map"
    with pytest.raises(ContractError, match="base_link"):
        decode_detection_records(message)


def test_detection_markers_use_map_rectangle_heading_and_label():
    from visualization_msgs.msg import Marker

    output = make_detection_markers(detection_cloud())
    assert [marker.action for marker in output.markers] == [
        Marker.DELETEALL,
        Marker.ADD,
        Marker.ADD,
        Marker.ADD,
    ]
    assert {marker.header.frame_id for marker in output.markers} == {"map"}
    assert output.markers[1].type == Marker.LINE_STRIP
    assert len(output.markers[1].points) == 5
    assert output.markers[2].type == Marker.ARROW
    assert output.markers[3].type == Marker.TEXT_VIEW_FACING
    assert output.markers[3].text == "DET 0 | YAW=TRACK | cluster 42"
    assert "Cybertruck" not in output.markers[3].text


def test_unresolved_reference_clears_and_resolved_reference_is_explicit():
    from visualization_msgs.msg import Marker

    unresolved = make_reference_markers(
        123,
        {"target": None},
        vehicle_length_m=4.8,
        vehicle_width_m=2.0,
    )
    assert len(unresolved.markers) == 1
    assert unresolved.markers[0].action == Marker.DELETEALL

    resolved = make_reference_markers(
        123,
        {
            "target": {
                "map_x_m": 1.0,
                "map_y_m": 2.0,
                "map_yaw_rad": 0.5,
            }
        },
        vehicle_length_m=4.8,
        vehicle_width_m=2.0,
    )
    labels = [
        marker.text
        for marker in resolved.markers
        if marker.type == Marker.TEXT_VIEW_FACING
    ]
    assert labels == ["REF id10 | transponder-derived | offline only"]
    assert all(marker.header.frame_id == "map" for marker in resolved.markers)


def test_every_confirmed_track_requires_position_velocity_and_speed_label():
    tracks = decode_confirmed_track_records(confirmed_cloud())
    markers = decode_confirmed_marker_records(confirmed_markers())
    assert tracks[(2, 7)]["speed_mps"] == pytest.approx(14.25)
    assert markers[(2, 7)]["speed_mps"] == pytest.approx(14.2)
    assert markers[(2, 7)]["speed_kmh"] == pytest.approx(51.3)
    assert confirmed_visualization_failures(tracks, markers) == []

    bad_speed = dict(markers)
    bad_speed[(2, 7)] = {**markers[(2, 7)], "speed_mps": 12.0}
    assert confirmed_visualization_failures(tracks, bad_speed) == [
        "(2, 7): m/s label differs from track"
    ]

    missing_velocity = confirmed_markers()
    missing_velocity.markers = [
        marker
        for marker in missing_velocity.markers
        if marker.ns != "stage_c_velocity"
    ]
    with pytest.raises(ContractError, match="IDs disagree"):
        decode_confirmed_marker_records(missing_velocity)


def test_nearest_path_stamp_is_deterministic_and_empty_is_rejected():
    assert choose_nearest_path_stamp(20, (10, 30, 50)) == 10
    assert choose_nearest_path_stamp(31, (10, 30, 50)) == 30
    with pytest.raises(ContractError, match="no complete"):
        choose_nearest_path_stamp(20, ())


def test_committed_layout_requires_all_demo_topics_and_open_world_policy():
    layout_path = (
        REPOSITORY
        / "config/foxglove/laguna_lidar_detection_abc.json"
    )
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    required = _layout_required_topics(layout)
    assert {
        "/bmp/actual_path",
        "/bmp/left_boundary",
        "/bmp/right_boundary",
        "/lidar_detection/visualization/detection_markers_map",
        "/lidar_detection/tracked_vehicle_markers",
        "/reference/id10_markers",
        "/lidar_detection/tracked_vehicle_poses",
        "/lidar_detection/segmentation_latency_ms",
        "/lidar_detection/vehicle_detection_latency_ms",
        "/lidar_detection/vehicle_detection_total_latency_ms",
        "/lidar_detection/target_tracking_latency_ms",
        "/lidar_detection/segmentation_diagnostics",
        "/lidar_detection/vehicle_detection_diagnostics",
        "/lidar_detection/target_tracking_diagnostics",
    } <= required
    assert layout["globalVariables"]["fixed_frame"] == "map"
    assert "reference only" in layout["globalVariables"][
        "reference_policy"
    ]
    assert "unresolved" in layout["globalVariables"]["open_world_policy"]
    assert "epoch-local tracker ID" in layout["globalVariables"][
        "track_id_policy"
    ]
    marker_config = layout["configById"]["3D!laguna_abc"]["topics"][
        "/lidar_detection/tracked_vehicle_markers"
    ]
    assert marker_config["namespaces"]["stage_c_position_ring"]["visible"]
    assert marker_config["namespaces"]["stage_c_velocity"]["visible"]
    assert marker_config["namespaces"]["stage_c_speed_label"]["visible"]


def test_demo_entrypoints_are_installed_safe_and_local_only():
    builder = REPOSITORY / "scripts/build_foxglove_demo_bag.py"
    launch_source = (
        REPOSITORY / "launch/laguna_foxglove_demo.launch.py"
    ).read_text(encoding="utf-8")
    package_xml = (REPOSITORY / "package.xml").read_text(encoding="utf-8")

    assert os.access(builder, os.X_OK)
    assert 'default_value="127.0.0.1"' in launch_source
    assert 'default_value="0.1"' in launch_source
    assert 'default_value="true"' in launch_source
    assert 'default_value="10000"' in launch_source
    assert "bag is required" in launch_source
    assert "--read-ahead-queue-size" in launch_source
    assert "<exec_depend>foxglove_bridge</exec_depend>" in package_xml
    assert "<exec_depend>ros2bag</exec_depend>" in package_xml


def test_rosbag2py_single_file_metadata_count_is_normalized(tmp_path):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String

    output_bag = tmp_path / "single_file"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(
            uri=str(output_bag), storage_id="mcap"
        ),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    writer.create_topic(
        rosbag2_py.TopicMetadata(0, "/sample", "std_msgs/msg/String", "cdr")
    )
    for ordinal in range(3):
        message = String(data=str(ordinal))
        writer.write(
            "/sample",
            serialize_message(message),
            1_000_000_000 + ordinal,
        )
    del writer

    result = normalize_single_file_metadata_count(output_bag)
    assert result["file_message_count_before"] in (3, 6)
    assert result["file_message_count_after"] == 3
    assert _metadata_count_summary(output_bag) == {
        "message_count": 3,
        "topic_message_count": 3,
        "file_message_count": 3,
        "file_count": 1,
        "relative_file_paths": ["single_file_0.mcap"],
    }


def test_unknown_metadata_file_count_mismatch_fails_closed(tmp_path):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String

    output_bag = tmp_path / "bad_count"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(
            uri=str(output_bag), storage_id="mcap"
        ),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    writer.create_topic(
        rosbag2_py.TopicMetadata(0, "/sample", "std_msgs/msg/String", "cdr")
    )
    writer.write("/sample", serialize_message(String(data="one")), 1)
    del writer

    metadata_io = rosbag2_py.MetadataIo()
    metadata = metadata_io.read_metadata(str(output_bag))
    metadata.files[0].message_count = 3
    metadata_io.write_metadata(str(output_bag), metadata)
    with pytest.raises(ContractError, match="neither correct nor"):
        normalize_single_file_metadata_count(output_bag)
