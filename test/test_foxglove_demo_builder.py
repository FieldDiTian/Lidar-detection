#!/usr/bin/env python3

from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import struct
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))

import build_foxglove_demo_bag as foxglove_builder  # noqa: E402

from build_foxglove_demo_bag import (  # noqa: E402,I100,I101
    ContractError,
    EXPECTED_FRAMES,
    EXPECTED_WINDOWS,
    LOW_LATENCY_CLOUD_TOPIC,
    LOW_LATENCY_MARKERS_TOPIC,
    _latency_summary_ms,
    _layout_required_topics,
    _metadata_count_summary,
    _rectangle_corners,
    choose_nearest_path_stamp,
    confirmed_visualization_failures,
    decode_confirmed_marker_records,
    decode_confirmed_track_records,
    decode_detection_records,
    decode_track_state_records,
    low_latency_visualization_failures,
    make_detection_markers,
    make_reference_markers,
    normalize_single_file_metadata_count,
)


class FakeSerializedSequence:
    def __init__(self, count: int, digest: str):
        self.count = count
        self.digest = digest

    def __len__(self):
        return self.count


def ui_capture_manifest_fixture(tmp_path, monkeypatch):
    ui_bag = tmp_path / "ui_bag"
    manifest_path = tmp_path / "ui_manifest.json"
    stage_b_identity = {"aggregate_sha256": "b" * 64}
    stage_c_identity = {
        "path": "/formal",
        "aggregate_sha256": "c" * 64,
    }
    stage_b_acceptance = {
        "sealed_replay": {
            "result_bag": {
                "semantic_stamp_sha256": "s" * 64,
            }
        }
    }
    source = {
        "binary_sha256": "1" * 64,
        "config_sha256": "2" * 64,
        "source_manifest_sha256": "3" * 64,
        "compiled_source_manifest_sha256": "4" * 64,
        "source_file_count": 52,
        "compiled_source_file_count": 29,
        "tested_source_manifest_sha256": "5" * 64,
    }
    stage_c_acceptance = {"source_identity": source}
    delay = {
        LOW_LATENCY_CLOUD_TOPIC: {
            "count": EXPECTED_FRAMES,
            "median_ms": 0.2,
            "p95_ms": 0.4,
            "maximum_ms": 0.5,
            "offset_sequence_sha256": "6" * 64,
        },
        LOW_LATENCY_MARKERS_TOPIC: {
            "count": EXPECTED_FRAMES,
            "median_ms": 0.3,
            "p95_ms": 0.5,
            "maximum_ms": 0.7,
            "offset_sequence_sha256": "7" * 64,
        },
    }
    low_audit = {
        "frames": EXPECTED_FRAMES,
        "semantic_stamps_equal_formal": True,
        "canonical_deterministic_payloads_equal_formal": True,
        "comparison_topic_sequence_sha256": {"formal": "8" * 64},
        "low_latency_topic_sequence_sha256": {
            LOW_LATENCY_CLOUD_TOPIC: "9" * 64,
            LOW_LATENCY_MARKERS_TOPIC: "a" * 64,
        },
        "receive_delay_from_detection": delay,
        "fresh_track_instances": 10,
        "pending_speed_instances": 3,
        "initialized_speed_instances": 7,
        "tentative_instances": 4,
        "confirmed_instances": 6,
        "coasting_instances": 0,
        "marker_errors": [],
        "diagnostic_contract_frames": EXPECTED_FRAMES,
        "online_truth_topics_absent": True,
    }
    expected_counts = {
        topic: (13948 if topic == "/clock" else EXPECTED_FRAMES)
        for topic in foxglove_builder.UI_CAPTURE_TOPIC_TYPES
    }
    sequences = {
        topic: FakeSerializedSequence(count, f"{index:064x}")
        for index, (topic, count) in enumerate(
            sorted(expected_counts.items()), start=1
        )
    }
    sequence_hashes = {
        topic: sequence.digest
        for topic, sequence in sorted(sequences.items())
    }
    metadata = {
        "message_count": sum(expected_counts.values()),
        "topic_message_count": sum(expected_counts.values()),
        "file_message_count": sum(expected_counts.values()),
        "file_count": 1,
        "relative_file_paths": ["ui_0.mcap"],
    }
    output_identity = {
        "path": str(ui_bag.resolve()),
        "aggregate_sha256": "d" * 64,
    }
    binary = {
        "path": "/bin/true",
        "size_bytes": 1,
        "sha256": source["binary_sha256"],
    }
    config = {
        "path": "/tmp/laguna_target_tracking.yaml",
        "size_bytes": 1,
        "sha256": source["config_sha256"],
    }
    file_record = {
        "path": "/tmp/runtime.log",
        "size_bytes": 1,
        "sha256": "e" * 64,
    }
    manifest = {
        "schema_version": 1,
        "artifact_kind": "foxglove_ui_source_capture_manifest",
        "evidence_scope": "FOXGLOVE_VISUALIZATION_ONLY",
        "formal_acceptance_eligible": False,
        "stage_c_metrics_changed": False,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_completed": True,
        "manifest_sha256_kind":
            "canonical_json_without_manifest_sha256",
        "input": {
            "stage_b_result_binding": {
                "aggregate_sha256": stage_b_identity[
                    "aggregate_sha256"
                ],
                "semantic_stamp_sha256": "s" * 64,
            },
            "frames": EXPECTED_FRAMES,
            "windows": EXPECTED_WINDOWS,
            "frames_per_window": 120,
            "formal_stage_c_bag": stage_c_identity,
        },
        "output_bag_identity": deepcopy(output_identity),
        "runtime_binding": {
            "binary": binary,
            "config": config,
            "source_manifest_sha256": source[
                "source_manifest_sha256"
            ],
            "compiled_source_manifest_sha256": source[
                "compiled_source_manifest_sha256"
            ],
            "source_file_count": 52,
            "compiled_source_file_count": 29,
            "tested_source_manifest_sha256": source[
                "tested_source_manifest_sha256"
            ],
            "source_matches_stage_c_acceptance": True,
            "binary_config_match_stage_c_acceptance": True,
            "tracker_command": [
                binary["path"],
                "--ros-args",
                "--params-file",
                config["path"],
                "-p",
                "use_sim_time:=true",
            ],
        },
        "replay_contract": {
            "online_truth_used": False,
            "recorded_topic_types": dict(
                sorted(
                    foxglove_builder.UI_CAPTURE_TOPIC_TYPES.items()
                )
            ),
            "input_topics": [
                "/clock",
                "/lidar_detection/vehicle_detections",
                "/lidar_detection/segmentation_latency_ms",
                "/lidar_detection/vehicle_detection_latency_ms",
                "/lidar_detection/vehicle_detection_total_latency_ms",
            ],
        },
        "capture_audit": {
            "accepted": True,
            "topic_types": dict(
                sorted(
                    foxglove_builder.UI_CAPTURE_TOPIC_TYPES.items()
                )
            ),
            "topic_counts": dict(sorted(expected_counts.items())),
            "reader_message_count": sum(expected_counts.values()),
            "topic_serialized_sequence_sha256": sequence_hashes,
            "metadata_counts": metadata,
            "truth_topics_absent": [
                "/transponder/in",
                "/perception/tracked_objects",
            ],
            "semantic_stamp_sha256": "s" * 64,
            "semantic_stamps_equal_stage_b": True,
            "diagnostics_contract": {
                "adapter_errors": 0,
                "expected_forward_gap_resets": 4,
                "processing_errors": 0,
            },
            "low_latency": deepcopy(low_audit),
        },
        "error_scan": {
            "accepted": True,
            "blocking_findings": [],
        },
        "processes": {
            name: {
                "return_code": 0,
                "command": [name],
                "log": file_record,
            }
            for name in ("tracker", "recorder", "player")
        },
        "provenance": {
            "git_head": "f" * 40,
            "ros_domain_id": "179",
            "runner": file_record,
        },
    }

    def resign():
        unsigned = dict(manifest)
        unsigned.pop("manifest_sha256", None)
        manifest["manifest_sha256"] = (
            foxglove_builder._canonical_json_sha256(unsigned)
        )

    resign()
    monkeypatch.setattr(
        foxglove_builder, "_load_json", lambda _path: manifest
    )
    monkeypatch.setattr(
        foxglove_builder, "_bag_identity", lambda _path: output_identity
    )
    monkeypatch.setattr(
        foxglove_builder,
        "_serialized_topic_sequences",
        lambda _bag, _topics: (
            sequences,
            foxglove_builder.UI_CAPTURE_TOPIC_TYPES,
        ),
    )
    monkeypatch.setattr(
        foxglove_builder,
        "_serialized_sequence_sha256",
        lambda sequence: sequence.digest,
    )
    monkeypatch.setattr(
        foxglove_builder,
        "_metadata_count_summary",
        lambda _bag: metadata,
    )
    monkeypatch.setattr(
        foxglove_builder,
        "_validate_file_record",
        lambda value, label: dict(value),
    )
    monkeypatch.setattr(
        foxglove_builder, "_sha256_file", lambda _path: "0" * 64
    )
    arguments = {
        "manifest_path": manifest_path,
        "ui_bag": ui_bag,
        "stage_b_identity": stage_b_identity,
        "stage_c_identity": stage_c_identity,
        "stage_b_acceptance": stage_b_acceptance,
        "stage_c_acceptance": stage_c_acceptance,
        "low_latency_capture_audit": low_audit,
    }
    return manifest, resign, arguments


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


def confirmed_cloud(
    *,
    epoch=2,
    track_id=7,
    speed_mps=14.25,
    course_rad=0.25,
    lifecycle=1,
    age_iterations=10,
    consecutive_misses=0,
    associated=1,
    kinematics_initialized=1,
):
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
        PointField(
            name="course_rad",
            offset=24,
            datatype=PointField.FLOAT32,
            count=1,
        ),
        PointField(
            name="yaw_rate_radps",
            offset=28,
            datatype=PointField.FLOAT32,
            count=1,
        ),
        PointField(
            name="lifecycle",
            offset=32,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="age_iterations",
            offset=36,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="total_hits",
            offset=40,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="hits_in_window",
            offset=44,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="history_size",
            offset=48,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="consecutive_misses",
            offset=52,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="associated",
            offset=56,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="kinematics_initialized",
            offset=60,
            datatype=PointField.UINT32,
            count=1,
        ),
        PointField(
            name="source_index",
            offset=64,
            datatype=PointField.INT32,
            count=1,
        ),
        PointField(
            name="innovation_squared",
            offset=68,
            datatype=PointField.FLOAT32,
            count=1,
        ),
        PointField(
            name="covariance",
            offset=72,
            datatype=PointField.FLOAT32,
            count=25,
        ),
        PointField(
            name="position_covariance_trace",
            offset=172,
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
    struct.pack_into("<fff", data, 20, speed_mps, course_rad, 0.02)
    struct.pack_into(
        "<IIIIIIII",
        data,
        32,
        lifecycle,
        age_iterations,
        age_iterations,
        min(age_iterations, 20),
        min(age_iterations, 20),
        consecutive_misses,
        associated,
        kinematics_initialized,
    )
    struct.pack_into("<i", data, 64, 3 if associated else -1)
    struct.pack_into("<f", data, 68, 0.5)
    struct.pack_into("<25f", data, 72, *([0.1] * 25))
    struct.pack_into("<f", data, 172, 0.2)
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


def low_latency_markers(
    *,
    epoch=2,
    track_id=7,
    speed_mps=14.25,
    course_rad=0.25,
    lifecycle=1,
    kinematics_initialized=1,
):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    output = MarkerArray()
    clear = Marker()
    clear.header.frame_id = "map"
    clear.header.stamp.sec = 123
    clear.header.stamp.nanosec = 456
    clear.action = Marker.DELETEALL
    output.markers.append(clear)

    ring = Marker()
    ring.header = clear.header
    ring.ns = "stage_c_low_latency_position_ring"
    ring.id = track_id
    ring.type = Marker.LINE_STRIP
    ring.action = Marker.ADD
    ring.points = [
        Point(
            x=10.0 + math.cos(2.0 * math.pi * index / 32.0),
            y=-4.0 + math.sin(2.0 * math.pi * index / 32.0),
        )
        for index in range(33)
    ]
    output.markers.append(ring)

    if kinematics_initialized:
        velocity = Marker()
        velocity.header = clear.header
        velocity.ns = "stage_c_low_latency_velocity"
        velocity.id = track_id
        velocity.type = Marker.ARROW
        velocity.action = Marker.ADD
        length = min(speed_mps * 0.5, 20.0)
        velocity.points = [
            Point(x=10.0, y=-4.0, z=0.08),
            Point(
                x=10.0 + length * math.cos(course_rad),
                y=-4.0 + length * math.sin(course_rad),
                z=0.08,
            ),
        ]
        output.markers.append(velocity)

    label = Marker()
    label.header = clear.header
    label.ns = "stage_c_low_latency_state_label"
    label.id = track_id
    label.type = Marker.TEXT_VIEW_FACING
    label.action = Marker.ADD
    label.pose.position.x = 10.0
    label.pose.position.y = -4.0
    if not kinematics_initialized:
        label.text = "TENTATIVE speed=pending"
    else:
        state = "CONFIRMED" if lifecycle == 1 else "TENTATIVE"
        label.text = (
            f"{state} E{epoch}:ID{track_id} speed={speed_mps:.1f} m/s "
            f"course={math.degrees(course_rad):.1f} deg"
        )
    output.markers.append(label)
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


def test_low_latency_cloud_requires_current_frame_association():
    records = decode_track_state_records(
        confirmed_cloud(),
        require_current_association=True,
    )
    assert records[(2, 7)]["associated"]
    assert records[(2, 7)]["consecutive_misses"] == 0
    assert len(records[(2, 7)]["raw_point"]) == 176

    with pytest.raises(ContractError, match="current-frame association"):
        decode_track_state_records(
            confirmed_cloud(
                associated=0,
                consecutive_misses=1,
            ),
            require_current_association=True,
        )


def test_pending_low_latency_position_has_no_invented_velocity():
    records = decode_track_state_records(
        confirmed_cloud(
            lifecycle=0,
            age_iterations=1,
            speed_mps=0.0,
            course_rad=0.0,
            kinematics_initialized=0,
        ),
        require_current_association=True,
    )
    markers = low_latency_markers(
        lifecycle=0,
        speed_mps=0.0,
        course_rad=0.0,
        kinematics_initialized=0,
    )
    assert low_latency_visualization_failures(records, markers) == []

    invented = low_latency_markers(
        lifecycle=0,
        speed_mps=0.0,
        course_rad=0.0,
        kinematics_initialized=1,
    )
    assert "velocity IDs" in " ".join(
        low_latency_visualization_failures(records, invented)
    )

    impossible_records = decode_track_state_records(
        confirmed_cloud(
            lifecycle=1,
            age_iterations=6,
            speed_mps=0.0,
            course_rad=0.0,
            kinematics_initialized=0,
        ),
        require_current_association=True,
    )
    assert "confirmed track cannot have pending kinematics" in " ".join(
        low_latency_visualization_failures(
            impossible_records,
            low_latency_markers(
                lifecycle=0,
                speed_mps=0.0,
                course_rad=0.0,
                kinematics_initialized=0,
            ),
        )
    )


@pytest.mark.parametrize("lifecycle", [0, 1])
def test_initialized_low_latency_state_matches_position_speed_and_course(
    lifecycle,
):
    records = decode_track_state_records(
        confirmed_cloud(lifecycle=lifecycle),
        require_current_association=True,
    )
    markers = low_latency_markers(lifecycle=lifecycle)
    assert low_latency_visualization_failures(records, markers) == []

    markers.markers[-1].text = markers.markers[-1].text.replace(
        "speed=14.2", "speed=12.0"
    )
    assert any(
        "state label differs" in failure
        for failure in low_latency_visualization_failures(records, markers)
    )


def test_nearest_path_stamp_is_deterministic_and_empty_is_rejected():
    assert choose_nearest_path_stamp(20, (10, 30, 50)) == 10
    assert choose_nearest_path_stamp(31, (10, 30, 50)) == 30
    with pytest.raises(ContractError, match="no complete"):
        choose_nearest_path_stamp(20, ())


def test_receive_delay_summary_binds_every_exact_offset():
    summary = _latency_summary_ms([100_000, 200_000, 300_000, 400_000])
    assert summary["count"] == 4
    assert summary["median_ms"] == pytest.approx(0.25)
    assert summary["p95_ms"] == pytest.approx(0.385)
    assert summary["maximum_ms"] == pytest.approx(0.4)
    assert len(summary["offset_sequence_sha256"]) == 64
    assert (
        summary["offset_sequence_sha256"]
        != _latency_summary_ms(
            [100_000, 200_000, 300_000, 400_001]
        )["offset_sequence_sha256"]
    )
    with pytest.raises(ContractError, match="predates"):
        _latency_summary_ms([-1])


def test_committed_layout_requires_all_demo_topics_and_open_world_policy():
    layout_path = (
        REPOSITORY
        / "config/foxglove/laguna_lidar_detection_abc.json"
    )
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    required = _layout_required_topics(layout)
    assert EXPECTED_FRAMES == 600
    assert EXPECTED_WINDOWS == 5
    assert {
        "/bmp/actual_path",
        "/bmp/left_boundary",
        "/bmp/right_boundary",
        "/lidar_detection/visualization/detection_markers_map",
        LOW_LATENCY_MARKERS_TOPIC,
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
    assert "current frame" in layout["globalVariables"][
        "low_latency_policy"
    ]
    assert "speed=pending" in layout["globalVariables"][
        "pending_speed_policy"
    ]
    topics = layout["configById"]["3D!laguna_abc"]["topics"]
    assert LOW_LATENCY_CLOUD_TOPIC in topics
    low_latency_config = topics[LOW_LATENCY_MARKERS_TOPIC]
    assert low_latency_config["visible"]
    for namespace in (
        "stage_c_low_latency_position_ring",
        "stage_c_low_latency_velocity",
        "stage_c_low_latency_state_label",
    ):
        assert low_latency_config["namespaces"][namespace]["visible"]
    marker_config = topics[
        "/lidar_detection/tracked_vehicle_markers"
    ]
    assert not marker_config["visible"]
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
    assert "--stage-c-ui-bag" in builder.read_text(encoding="utf-8")
    assert "--stage-c-ui-capture" in builder.read_text(encoding="utf-8")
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


def test_ui_capture_manifest_binding_accepts_exact_fixture(
    tmp_path, monkeypatch
):
    _, _, arguments = ui_capture_manifest_fixture(tmp_path, monkeypatch)
    evidence = foxglove_builder._validate_ui_capture_manifest(**arguments)
    assert evidence["capture_completed"] is True
    assert evidence["formal_acceptance_eligible"] is False
    assert evidence["coasting_instances"] == 0
    assert evidence["blocking_runtime_errors"] == 0


def test_ui_capture_manifest_rejects_unsigned_tamper(
    tmp_path, monkeypatch
):
    manifest, _, arguments = ui_capture_manifest_fixture(
        tmp_path, monkeypatch
    )
    manifest["capture_completed"] = False
    with pytest.raises(ContractError, match="manifest digest"):
        foxglove_builder._validate_ui_capture_manifest(**arguments)


def test_ui_capture_manifest_rejects_resigned_bag_tamper(
    tmp_path, monkeypatch
):
    manifest, resign, arguments = ui_capture_manifest_fixture(
        tmp_path, monkeypatch
    )
    manifest["output_bag_identity"]["aggregate_sha256"] = "0" * 64
    resign()
    with pytest.raises(ContractError, match="output bag identity"):
        foxglove_builder._validate_ui_capture_manifest(**arguments)


def test_ui_capture_manifest_rejects_resigned_offset_tamper(
    tmp_path, monkeypatch
):
    manifest, resign, arguments = ui_capture_manifest_fixture(
        tmp_path, monkeypatch
    )
    manifest["capture_audit"]["low_latency"][
        "receive_delay_from_detection"
    ][LOW_LATENCY_CLOUD_TOPIC]["offset_sequence_sha256"] = "0" * 64
    resign()
    with pytest.raises(ContractError, match="low-latency audit"):
        foxglove_builder._validate_ui_capture_manifest(**arguments)


def test_ui_capture_manifest_rejects_resigned_payload_hash_tamper(
    tmp_path, monkeypatch
):
    manifest, resign, arguments = ui_capture_manifest_fixture(
        tmp_path, monkeypatch
    )
    manifest["capture_audit"]["topic_serialized_sequence_sha256"][
        LOW_LATENCY_MARKERS_TOPIC
    ] = "0" * 64
    resign()
    with pytest.raises(ContractError, match="exact content audit"):
        foxglove_builder._validate_ui_capture_manifest(**arguments)


def test_report_write_is_atomic_and_refuses_overwrite(tmp_path):
    report = tmp_path / "report.json"
    foxglove_builder._write_json_atomic_new(
        report,
        {"accepted": True, "messages": EXPECTED_FRAMES},
    )
    assert json.loads(report.read_text(encoding="utf-8")) == {
        "accepted": True,
        "messages": EXPECTED_FRAMES,
    }
    assert list(tmp_path.glob(".*.tmp")) == []
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        foxglove_builder._write_json_atomic_new(
            report,
            {"accepted": False},
        )
