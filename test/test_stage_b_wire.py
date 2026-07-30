from __future__ import annotations

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_wire import (
    DETECTION_POINT_STEP,
    LEGACY_DETECTION_FIELDS,
    LEGACY_DETECTION_POINT_STEP,
    LEGACY_TEMPORAL_CONTRACT,
    MARKER_ADD,
    MARKER_ARROW,
    MARKER_CUBE,
    MARKER_DELETEALL,
    MARKER_LINE_STRIP,
    SCAN_END_DETECTION_FIELDS,
    SCAN_END_DETECTION_POINT_STEP,
    SCAN_END_TEMPORAL_CONTRACT,
    WireAuditState,
    WireConfig,
    build_report,
    finalize_cross_topic_checks,
    parse_arguments,
    validate_detection_cloud,
    validate_map_pose_array,
    validate_marker_array,
)


def namespace(**values):
    return SimpleNamespace(**values)


def header(stamp_ns: int = 1_000_000_002, frame_id: str = "base_link"):
    return namespace(
        stamp=namespace(
            sec=stamp_ns // 1_000_000_000,
            nanosec=stamp_ns % 1_000_000_000,
        ),
        frame_id=frame_id,
    )


def detection_cloud(
    *,
    stamp_ns: int = 1_000_000_002,
    z: float = 0.0,
    length: float = 4.8666334,
    width: float = 2.0241857,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
    measurement_time_offset_s: float = -0.05,
):
    if temporal_contract == SCAN_END_TEMPORAL_CONTRACT:
        point_step = SCAN_END_DETECTION_POINT_STEP
        detection_fields = SCAN_END_DETECTION_FIELDS
    else:
        point_step = LEGACY_DETECTION_POINT_STEP
        detection_fields = LEGACY_DETECTION_FIELDS
    data = bytearray(point_step)
    values = {
        "x": 10.0,
        "y": -2.0,
        "z": z,
        "yaw": 0.2,
        "length": length,
        "width": width,
        "map_x": 100.0,
        "map_y": 200.0,
        "map_yaw": 0.5,
        "heading_source": 0,
        "cluster_label": 7,
        "point_count": 30,
        "reference_inliers": 25,
        "variance_inliers": 20,
        "variance_score": -0.1,
        "observed_length": 3.0,
        "observed_width": 1.5,
        "map_support_distance": 0.1,
        "track_lateral": 0.2,
        "track_half_width": 6.0,
        "measurement_time_offset_s": measurement_time_offset_s,
    }
    for name, offset, datatype, _ in detection_fields:
        if datatype == 7:
            struct.pack_into("<f", data, offset, float(values[name]))
        elif datatype == 6:
            struct.pack_into("<I", data, offset, int(values[name]))
        else:
            struct.pack_into("<i", data, offset, int(values[name]))
    fields = [
        namespace(
            name=name,
            offset=offset,
            datatype=datatype,
            count=count,
        )
        for name, offset, datatype, count in detection_fields
    ]
    return namespace(
        header=header(stamp_ns),
        height=1,
        width=1,
        fields=fields,
        is_bigendian=False,
        point_step=point_step,
        row_step=point_step,
        data=data,
        is_dense=True,
    )


def pose(x: float = 0.0, y: float = 0.0, z: float = 0.0):
    return namespace(
        position=namespace(x=x, y=y, z=z),
        orientation=namespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )


def marker(
    *,
    action: int,
    marker_type: int,
    stamp_ns: int = 1_000_000_002,
    marker_id: int = 0,
    ns: str = "",
    marker_pose=None,
    points=None,
    scale_x: float = 0.0,
):
    return namespace(
        header=header(stamp_ns),
        action=action,
        type=marker_type,
        id=marker_id,
        ns=ns,
        pose=marker_pose or pose(),
        points=list(points or []),
        scale=namespace(x=scale_x, y=0.15, z=0.15),
    )


def valid_marker_array(stamp_ns: int = 1_000_000_002):
    length = 4.8666334
    width = 2.0241857
    half_length = 0.5 * length
    half_width = 0.5 * width
    corners = [
        namespace(x=half_length, y=half_width, z=0.0),
        namespace(x=half_length, y=-half_width, z=0.0),
        namespace(x=-half_length, y=-half_width, z=0.0),
        namespace(x=-half_length, y=half_width, z=0.0),
        namespace(x=half_length, y=half_width, z=0.0),
    ]
    return namespace(
        markers=[
            marker(
                action=MARKER_DELETEALL,
                marker_type=MARKER_ARROW,
                stamp_ns=stamp_ns,
            ),
            marker(
                action=MARKER_ADD,
                marker_type=MARKER_LINE_STRIP,
                stamp_ns=stamp_ns,
                ns="stage_b_fixed_2d_box",
                points=corners,
            ),
            marker(
                action=MARKER_ADD,
                marker_type=MARKER_ARROW,
                stamp_ns=stamp_ns,
                ns="stage_b_heading",
                scale_x=0.5 * length,
            ),
        ]
    )


def map_pose_array(
    *,
    stamp_ns: int = 1_000_000_002,
    frame_id: str = "map",
    z: float = 0.0,
    qx: float = 0.0,
    qy: float = 0.0,
    qz: float = 0.0,
    qw: float = 1.0,
):
    value = pose(100.0, 200.0, z)
    value.orientation = namespace(x=qx, y=qy, z=qz, w=qw)
    return namespace(
        header=header(stamp_ns, frame_id),
        poses=[value],
    )


def test_valid_planar_wire_and_marker_pair_is_accepted() -> None:
    config = WireConfig(expected_frames=1)
    state = WireAuditState()
    validate_detection_cloud(
        detection_cloud(), config, state, sequence=0
    )
    validate_marker_array(
        valid_marker_array(), config, state, sequence=0
    )
    validate_map_pose_array(
        map_pose_array(), config, state, sequence=0
    )
    finalize_cross_topic_checks(config, state)
    report = build_report(config, state)

    assert report["accepted"] is True
    assert report["temporal_contract"]["name"] == LEGACY_TEMPORAL_CONTRACT
    assert report["expected"]["detection_point_step"] == DETECTION_POINT_STEP
    assert report["topics"]["detections"]["frames"] == 1
    assert report["topics"]["detections"]["points"] == 1
    assert report["topics"]["detections"]["maximum_absolute_z_m"] == 0.0
    assert report["topics"]["markers"]["deleteall"] == 1
    assert report["topics"]["markers"]["line_strip_add"] == 1
    assert report["topics"]["markers"]["arrow_add"] == 1
    assert report["topics"]["markers"]["cube_any_action"] == 0
    assert report["topics"]["map_poses"]["frames"] == 1
    assert report["topics"]["map_poses"]["poses"] == 1
    assert report["topics"]["map_poses"]["maximum_absolute_z_m"] == 0.0
    assert report["topics"]["map_poses"]["maximum_absolute_qx_qy"] == 0.0
    assert (
        report["topics"]["map_poses"][
            "maximum_quaternion_norm_error"
        ]
        == 0.0
    )
    assert report["cross_topic"]["shared_unique_header_stamps"] == 1
    assert (
        report["cross_topic"][
            "detection_map_pose_shared_unique_header_stamps"
        ]
        == 1
    )


def test_detection_value_checks_reject_nonplanar_or_variable_box() -> None:
    config = WireConfig(expected_frames=1)
    state = WireAuditState()
    validate_detection_cloud(
        detection_cloud(z=0.25, length=5.0, width=2.5),
        config,
        state,
        sequence=0,
    )
    codes = set(state.failures.counts)
    assert {
        "detection_nonzero_z",
        "detection_nonfixed_length",
        "detection_nonfixed_width",
    }.issubset(codes)


def test_detection_schema_checks_reject_wrong_frame_and_point_step() -> None:
    config = WireConfig(expected_frames=1)
    cloud = detection_cloud()
    cloud.header.frame_id = "map"
    cloud.point_step = 76
    state = WireAuditState()
    validate_detection_cloud(cloud, config, state, sequence=0)
    codes = set(state.failures.counts)
    assert "detection_frame_id" in codes
    assert "detection_point_step" in codes


def test_scan_end_wire_is_accepted_only_when_explicitly_selected() -> None:
    config = WireConfig(
        expected_frames=1,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    state = WireAuditState()
    validate_detection_cloud(
        detection_cloud(
            temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
            measurement_time_offset_s=-0.05,
        ),
        config,
        state,
        sequence=0,
    )
    validate_marker_array(valid_marker_array(), config, state, sequence=0)
    validate_map_pose_array(map_pose_array(), config, state, sequence=0)
    finalize_cross_topic_checks(config, state)
    report = build_report(config, state)

    assert report["accepted"] is True
    assert (
        report["temporal_contract"]["name"]
        == SCAN_END_TEMPORAL_CONTRACT
    )
    assert (
        report["expected"]["detection_point_step"]
        == SCAN_END_DETECTION_POINT_STEP
    )
    assert report["expected"]["detection_fields"][-1] == {
        "name": "measurement_time_offset_s",
        "offset": 80,
        "datatype": 7,
        "count": 1,
    }
    observed = report["topics"]["detections"][
        "measurement_time_offset_s"
    ]
    assert observed["minimum"] == pytest.approx(-0.05)
    assert observed["maximum"] == pytest.approx(-0.05)


@pytest.mark.parametrize(
    ("configured_contract", "cloud_contract"),
    (
        (LEGACY_TEMPORAL_CONTRACT, SCAN_END_TEMPORAL_CONTRACT),
        (SCAN_END_TEMPORAL_CONTRACT, LEGACY_TEMPORAL_CONTRACT),
    ),
)
def test_detection_wire_contract_is_not_inferred_from_point_step(
    configured_contract: str,
    cloud_contract: str,
) -> None:
    config = WireConfig(
        expected_frames=1,
        temporal_contract=configured_contract,
    )
    state = WireAuditState()
    validate_detection_cloud(
        detection_cloud(temporal_contract=cloud_contract),
        config,
        state,
        sequence=0,
    )

    assert {
        "detection_point_step",
        "detection_field_schema",
    }.issubset(state.failures.counts)


@pytest.mark.parametrize(
    ("measurement_time_offset_s", "failure_code"),
    (
        (
            float("nan"),
            "detection_measurement_time_offset_non_finite",
        ),
        (1.0e-6, "detection_measurement_time_offset_future"),
        (-0.13, "detection_measurement_time_offset_too_old"),
    ),
)
def test_scan_end_measurement_time_offset_is_strict(
    measurement_time_offset_s: float,
    failure_code: str,
) -> None:
    config = WireConfig(
        expected_frames=1,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    state = WireAuditState()
    validate_detection_cloud(
        detection_cloud(
            temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
            measurement_time_offset_s=measurement_time_offset_s,
        ),
        config,
        state,
        sequence=0,
    )
    assert failure_code in state.failures.counts


def test_scan_end_measurement_time_field_offset_is_exact() -> None:
    cloud = detection_cloud(
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT
    )
    cloud.fields[-1].offset = 79
    config = WireConfig(
        expected_frames=1,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    state = WireAuditState()
    validate_detection_cloud(cloud, config, state, sequence=0)

    assert "detection_field_schema" in state.failures.counts


def test_wire_cli_defaults_to_legacy_and_accepts_explicit_scan_end() -> None:
    required = ["bag", "--result-manifest", "manifest.json"]
    legacy = parse_arguments(required)
    scan_end = parse_arguments(
        [*required, "--temporal-contract", SCAN_END_TEMPORAL_CONTRACT]
    )

    assert legacy.temporal_contract == LEGACY_TEMPORAL_CONTRACT
    assert scan_end.temporal_contract == SCAN_END_TEMPORAL_CONTRACT


def test_marker_checks_reject_cube_and_nonplanar_geometry() -> None:
    config = WireConfig(expected_frames=1)
    array = valid_marker_array()
    array.markers[1].type = MARKER_CUBE
    array.markers[2].pose.position.z = 0.1
    state = WireAuditState()
    validate_marker_array(array, config, state, sequence=0)
    codes = set(state.failures.counts)
    assert "marker_cube_present" in codes
    assert "marker_unsupported_type" in codes
    assert "marker_nonzero_pose_z" in codes


def test_map_pose_checks_reject_wrong_frame_and_nonplanar_pose() -> None:
    config = WireConfig(expected_frames=1)
    state = WireAuditState()
    validate_map_pose_array(
        map_pose_array(
            frame_id="base_link",
            z=0.25,
            qx=0.1,
            qy=-0.2,
            qz=0.0,
            qw=0.5,
        ),
        config,
        state,
        sequence=0,
    )
    codes = set(state.failures.counts)
    assert {
        "map_pose_frame_id",
        "map_pose_nonzero_z",
        "map_pose_nonplanar_orientation",
        "map_pose_nonunit_quaternion",
    }.issubset(codes)
