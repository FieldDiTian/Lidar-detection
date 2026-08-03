from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_raw_observability import (
    DecodedCloudMessage,
    LEGACY_RAW_VISIBILITY_MODE,
    ReferenceFrame,
    RoiConfig,
    SENSORS,
    STAGE_A_AUTHENTIC_VISIBILITY_MODE,
    SensorRoiObservation,
    StageAAuthenticPoints,
    StageACloudTiming,
    _nearest_motion_bucket_stamps,
    _validate_capture_stage_a_overrides,
    _validate_runtime_arguments,
    _stage_a_cloud_timing,
    build_report,
    dataset_artifact_identity,
    group_stamp_windows,
    iter_stage_a_synchronized_sets,
    match_stage_a_semantic_stamp,
    nearest_requested_stamp,
    observe_sensor_points,
    parse_arguments,
    pointwise_visibility_in_target_rectangle,
    prepare_pose_series,
    read_full_monitor_stamps,
    read_stage_b_capture_authority,
    stage_a_authentic_points,
    stage_a_semantic_reference_stamp,
    target_roi_mask,
    transform_sensor_xyz_to_base,
    interpolate_pose_arrays_with_side_gate,
)
from evaluate_stage_a_opponent_proxy import Pose2, PoseSample


def observation(points: int, stamp_ns: int = 1) -> SensorRoiObservation:
    return SensorRoiObservation(
        message_stamp_ns=stamp_ns,
        stamp_delta_ns=0,
        finite_xyz_points=100,
        roi_points=points,
    )


def fake_perception_cloud(
    rows: list[dict[str, float | int]],
    *,
    header_stamp_ns: int = 1_000_000_000,
):
    offsets = {
        "timestamp": 0,
        "x": 8,
        "y": 12,
        "z": 16,
        "reflectance": 20,
        "return_index": 24,
        "last_return_index": 25,
        "sensor_id": 26,
        "azimuth": 32,
        "elevation": 36,
        "depth": 40,
        "line_index": 44,
        "frame_index": 46,
        "detector_site_id": 47,
        "scan_checkpoint": 48,
        "existence_probability_percent": 49,
        "data_qualifier": 50,
        "blockage_level": 51,
    }
    datatypes = {
        "timestamp": 8,
        "x": 7,
        "y": 7,
        "z": 7,
        "reflectance": 7,
        "return_index": 2,
        "last_return_index": 2,
        "sensor_id": 2,
        "azimuth": 7,
        "elevation": 7,
        "depth": 7,
        "line_index": 4,
        "frame_index": 2,
        "detector_site_id": 2,
        "scan_checkpoint": 2,
        "existence_probability_percent": 2,
        "data_qualifier": 2,
        "blockage_level": 2,
    }
    names = list(offsets)
    formats = {2: "u1", 4: "<u2", 7: "<f4", 8: "<f8"}
    array = np.zeros(
        len(rows),
        dtype=np.dtype(
            {
                "names": names,
                "formats": [formats[datatypes[name]] for name in names],
                "offsets": [offsets[name] for name in names],
                "itemsize": 56,
            }
        ),
    )
    for index, values in enumerate(rows):
        defaults = {
            "timestamp": 0.0,
            "x": 1.0,
            "y": 1.0,
            "z": 1.0,
            "reflectance": 1.0,
            "return_index": 0,
            "last_return_index": 0,
            "sensor_id": 0,
            "azimuth": 0.0,
            "elevation": 0.0,
            "depth": 1.0,
            "line_index": 0,
            "frame_index": 0,
            "detector_site_id": 0,
            "scan_checkpoint": 0,
            "existence_probability_percent": 255,
            "data_qualifier": 0,
            "blockage_level": 0,
        }
        defaults.update(values)
        for name, value in defaults.items():
            array[name][index] = value
    seconds, nanoseconds = divmod(header_stamp_ns, 1_000_000_000)
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds),
            frame_id="luminar_front",
        ),
        fields=[
            SimpleNamespace(
                name=name,
                offset=offsets[name],
                datatype=datatypes[name],
                count=1,
            )
            for name in names
        ],
        width=len(rows),
        height=1,
        point_step=56,
        row_step=56 * len(rows),
        is_bigendian=False,
        is_dense=True,
        data=array.tobytes(),
    )


def test_stamp_windows_seek_only_across_contiguous_replay_regions() -> None:
    stamps = [
        1_000_000_000,
        1_100_000_000,
        10_000_000_000,
        10_100_000_000,
        1_100_000_000,
    ]
    assert group_stamp_windows(stamps, 500_000_000) == [
        (1_000_000_000, 1_100_000_000),
        (10_000_000_000, 10_100_000_000),
    ]


def test_nearest_stamp_is_tolerant_and_deterministic_on_a_tie() -> None:
    stamps = [100, 200]
    assert nearest_requested_stamp(stamps, 151, 50) == 200
    assert nearest_requested_stamp(stamps, 150, 50) == 100
    assert nearest_requested_stamp(stamps, 151, 49) == 200
    assert nearest_requested_stamp(stamps, 151, 48) is None


def test_stage_a_header_synchronizer_matches_cpp_selection_and_reuses_nothing():
    messages = [
        DecodedCloudMessage("front", 100, "f0"),
        DecodedCloudMessage("front", 200, "f1"),
        DecodedCloudMessage("left", 101, "l0"),
        DecodedCloudMessage("left", 199, "l1"),
        DecodedCloudMessage("right", 102, "r0"),
        DecodedCloudMessage("right", 200, "r1"),
    ]
    synchronized = list(
        iter_stage_a_synchronized_sets(
            messages, header_sync_tolerance_ns=3, queue_size=8
        )
    )
    assert [
        tuple(message.payload for message in group)
        for group in synchronized
    ] == [("f0", "l0", "r0"), ("f1", "l1", "r1")]


def test_stage_a_semantic_stamp_distinguishes_scan_end_from_midpoint() -> None:
    timings = [
        StageACloudTiming(100, 2, 110, 210),
        StageACloudTiming(101, 2, 109, 209),
        StageACloudTiming(102, 2, 111, 214),
    ]
    assert stage_a_semantic_reference_stamp(timings) == (214, 109, 214)
    assert stage_a_semantic_reference_stamp(
        timings, reference_mode="deskew_midpoint"
    ) == (161, 109, 214)


def test_stage_a_semantic_stamp_enforces_runtime_capture_span_bound() -> None:
    at_boundary = [StageACloudTiming(100, 1, 100, 220)]
    assert stage_a_semantic_reference_stamp(
        at_boundary, maximum_capture_span_ns=120
    ) == (220, 100, 220)

    beyond_boundary = [StageACloudTiming(100, 1, 100, 221)]
    with pytest.raises(RuntimeError, match="capture span exceeds"):
        stage_a_semantic_reference_stamp(
            beyond_boundary, maximum_capture_span_ns=120
        )


def test_stamp_contract_auto_resolves_only_to_current_scan_end() -> None:
    assert match_stage_a_semantic_stamp(
        [100, 150, 214],
        front_header_stamp_ns=100,
        scan_end_reference_stamp_ns=214,
        deskew_midpoint_reference_stamp_ns=150,
        maximum_delta_ns=1,
        stamp_mode="auto",
    ) == (214, 214, "scan_end")
    assert match_stage_a_semantic_stamp(
        [100, 150],
        front_header_stamp_ns=100,
        scan_end_reference_stamp_ns=214,
        deskew_midpoint_reference_stamp_ns=150,
        maximum_delta_ns=1,
        stamp_mode="auto",
    ) is None


@pytest.mark.parametrize(
    ("stamp_mode", "expected"),
    [
        ("scan_end", (214, 214, "scan_end")),
        ("deskew_midpoint", (150, 150, "deskew_midpoint")),
        ("front_header", (100, 100, "front_header")),
    ],
)
def test_explicit_stamp_contracts_remain_available_for_comparison(
    stamp_mode: str,
    expected: tuple[int, int, str],
) -> None:
    assert match_stage_a_semantic_stamp(
        [100, 150, 214],
        front_header_stamp_ns=100,
        scan_end_reference_stamp_ns=214,
        deskew_midpoint_reference_stamp_ns=150,
        maximum_delta_ns=1,
        stamp_mode=stamp_mode,
    ) == expected


def test_stage_a_timing_uses_all_finite_emitted_rays_for_capture_extrema() -> None:
    cloud = fake_perception_cloud(
        [
            {"timestamp": -0.001, "x": math.nan},
            {"timestamp": 0.010},
            {"timestamp": 0.099},
            {
                "timestamp": 0.119,
                "existence_probability_percent": 127,
            },
            {"timestamp": 0.118, "depth": 0.0},
            {"timestamp": math.nan},
        ]
    )
    timing = _stage_a_cloud_timing(
        cloud,
        minimum_existence_probability_uint8=128,
    )
    assert timing.accepted_points == 2
    assert timing.minimum_capture_stamp_ns == 999_000_000
    assert timing.maximum_capture_stamp_ns == 1_119_000_000


def test_stage_a_timing_keeps_bounds_when_no_return_is_adapter_accepted() -> None:
    cloud = fake_perception_cloud(
        [
            {"timestamp": 0.010, "depth": 0.0},
            {
                "timestamp": 0.099,
                "existence_probability_percent": 0,
            },
            {"timestamp": math.nan},
        ]
    )
    timing = _stage_a_cloud_timing(
        cloud,
        minimum_existence_probability_uint8=128,
    )
    assert timing.accepted_points == 0
    assert timing.minimum_capture_stamp_ns == 1_010_000_000
    assert timing.maximum_capture_stamp_ns == 1_099_000_000
    assert stage_a_semantic_reference_stamp([timing]) == (
        1_099_000_000,
        1_010_000_000,
        1_099_000_000,
    )


def test_cli_defaults_to_scan_end_and_accepts_comparison_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_arguments = [
        "audit_stage_b_raw_observability.py",
        "decoded",
        "raw",
        "--result-manifest",
        "manifest.json",
        "--stamp-ns",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", base_arguments)
    defaults = parse_arguments()
    assert defaults.stage_a_stamp_mode == "scan_end"
    assert defaults.stage_a_maximum_capture_span_ms == 120.0
    assert defaults.stage_a_sync_queue_size == 64
    assert defaults.visibility_mode == LEGACY_RAW_VISIBILITY_MODE

    for mode in ("auto", "scan_end", "deskew_midpoint", "front_header"):
        monkeypatch.setattr(
            sys, "argv", [*base_arguments, "--stage-a-stamp-mode", mode]
        )
        assert parse_arguments().stage_a_stamp_mode == mode


def test_authentic_stage_b_bag_requires_capture_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = [
        "audit_stage_b_raw_observability.py",
        "decoded",
        "raw",
        "--result-manifest",
        "manifest.json",
        "--stage-b-bag",
        "result",
        "--visibility-mode",
        STAGE_A_AUTHENTIC_VISIBILITY_MODE,
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(ValueError, match="--capture-report is required"):
        _validate_runtime_arguments(parse_arguments())

    monkeypatch.setattr(
        sys,
        "argv",
        arguments[:-2],
    )
    legacy = parse_arguments()
    assert legacy.visibility_mode == LEGACY_RAW_VISIBILITY_MODE
    _validate_runtime_arguments(legacy)


def test_race_common_extrinsic_and_rotated_target_roi_are_3d() -> None:
    front = SENSORS["/luminar_front/points"]
    sensor_xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    base_xyz = transform_sensor_xyz_to_base(sensor_xyz, front)
    np.testing.assert_allclose(
        base_xyz,
        [
            [2.222, 0.005, 0.448],
            [3.222, 0.005, 0.948],
        ],
    )

    target = Pose2(10.0, 20.0, math.pi / 2.0)
    config = RoiConfig(
        vehicle_length_m=4.0,
        vehicle_width_m=2.0,
        longitudinal_padding_m=0.0,
        lateral_padding_m=0.0,
        minimum_z_m=0.2,
        maximum_z_m=2.0,
    )
    points = np.asarray(
        [
            [10.0, 21.9, 1.0],  # longitudinal +1.9
            [10.9, 20.0, 1.0],  # lateral -0.9
            [11.1, 20.0, 1.0],  # outside width
            [10.0, 20.0, 0.1],  # below the 3D ROI
            [math.nan, 20.0, 1.0],
        ]
    )
    assert target_roi_mask(points, target, config).tolist() == [
        True,
        True,
        False,
        False,
        False,
    ]


def test_sensor_observation_counts_only_finite_target_roi_returns() -> None:
    front = SENSORS["/luminar_front/points"]
    config = RoiConfig(
        vehicle_length_m=4.0,
        vehicle_width_m=2.0,
        longitudinal_padding_m=0.0,
        lateral_padding_m=0.0,
        minimum_z_m=0.2,
        maximum_z_m=2.0,
    )
    # After the front transform these are centred around x=2.222, y=0.005.
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.9, 0.9, 0.0],
            [2.1, 0.0, 0.0],
            [math.nan, 0.0, 0.0],
        ]
    )
    result = observe_sensor_points(
        points,
        front,
        Pose2(2.222, 0.005, 0.0),
        config,
        message_stamp_ns=1_001,
        requested_stamp_ns=1_000,
    )
    assert result.finite_xyz_points == 3
    assert result.roi_points == 2
    assert result.stamp_delta_ns == 1


def test_figure11_denominator_is_S_ref_not_fov_or_raw_return() -> None:
    config = RoiConfig(minimum_raw_return_points=1)
    references = [
        # S_ref, but deliberately neither S_geom nor S_raw.
        ReferenceFrame(
            1,
            Pose2(-80.0, 0.0, 0.0),
            None,
            False,
        ),
        # S_ref and S_geom, complete decoded input, one raw return.
        ReferenceFrame(
            2,
            Pose2(-75.0, 2.0, 0.0),
            None,
            True,
        ),
        # S_all only: unresolved reference.
        ReferenceFrame(3, None, "target_unbracketed", None),
    ]
    observations = {
        1: {
            "front": observation(0),
            "left": observation(0),
            # right intentionally missing, so this cannot enter S_raw.
        },
        2: {
            "front": observation(0),
            "left": observation(1),
            "right": observation(0),
        },
    }

    report = build_report(references, observations, config)
    aggregate = report["aggregate"]
    assert aggregate["S_all"] == 3
    assert aggregate["S_ref"] == 2
    assert aggregate["S_geom"] == 1
    assert aggregate["S_decoded_complete"] == 1
    assert aggregate["S_raw"] == 1
    assert aggregate["raw_return_rate_per_S_ref"] == 0.5

    figure11 = report["signed_x_bins_m"]["[-80,-70)"]
    assert figure11["figure_11_primary_denominator"] == "S_ref"
    assert figure11["S_ref"] == 2
    assert figure11["S_geom"] == 1
    assert figure11["S_raw"] == 1
    assert figure11["raw_return_rate_per_S_ref"] == 0.5


def test_sensor_contributions_sum_raw_roi_points_without_semantic_claim() -> None:
    config = RoiConfig(minimum_raw_return_points=2)
    references = [
        ReferenceFrame(1, Pose2(25.0, 0.0, 0.0), None, True),
        ReferenceFrame(2, Pose2(25.0, 0.0, 0.0), None, True),
    ]
    observations = {
        1: {
            "front": observation(3),
            "left": observation(1),
            "right": observation(0),
        },
        2: {
            "front": observation(0),
            "left": observation(0),
            "right": observation(0),
        },
    }
    report = build_report(references, observations, config)
    aggregate = report["aggregate"]
    assert aggregate["S_raw"] == 1
    sensors = aggregate["sensor_contributions"]
    assert sensors["front"]["roi_points"] == 3
    assert sensors["left"]["roi_points"] == 1
    assert sensors["right"]["roi_points"] == 0
    assert sensors["front"]["roi_point_contribution_fraction"] == 0.75
    assert sensors["left"]["roi_point_contribution_fraction"] == 0.25
    assert sensors["right"]["roi_point_contribution_fraction"] == 0.0
    assert not report["acceptance_gated"]
    assert any(
        "no point-level vehicle semantics" in item
        for item in report["limitations"]
    )


def test_stage_a_authentic_view_filters_and_keeps_intensity_winner() -> None:
    cloud = fake_perception_cloud(
        [
            {"x": 1.0, "reflectance": 1.0, "line_index": 1},
            {"x": 2.0, "reflectance": 5.0, "line_index": 1},
            {
                "x": 3.0,
                "azimuth": 0.1,
                "line_index": 1,
                "reflectance": 2.0,
            },
            {"x": 4.0, "existence_probability_percent": 127},
            {"x": 5.0, "depth": 0.0},
            {"x": math.nan},
            {"x": 7.0, "azimuth": 1.2},
        ]
    )
    points = stage_a_authentic_points(
        cloud,
        expected_frame_id="luminar_front",
        minimum_existence_probability_uint8=128,
    )
    assert points.input_points == 7
    assert points.adapter_accepted_points == 4
    assert points.rejected_non_finite_points == 1
    assert points.rejected_zero_or_negative_depth_points == 1
    assert points.rejected_existence_probability_points == 1
    assert points.rejected_ring_points == 0
    assert points.rejected_azimuth_points == 1
    assert points.range_image_collision_points == 1
    assert points.range_image_retained_points == 2
    assert points.xyz_sensor[:, 0].tolist() == pytest.approx([2.0, 3.0])


def test_stage_a_authentic_rejects_cloud_when_finite_layer_exceeds_rows() -> None:
    cloud = fake_perception_cloud(
        [
            {"x": 1.0, "line_index": 1},
            # C++ retains finite elevation metadata even for a no-return ray.
            {"depth": 0.0, "line_index": 64, "elevation": 0.2},
        ]
    )
    with pytest.raises(RuntimeError, match="metadata exceeds"):
        stage_a_authentic_points(
            cloud,
            expected_frame_id="luminar_front",
            maximum_rows=64,
        )


def test_vector_pose_interpolation_uses_independent_side_gates() -> None:
    samples = [
        PoseSample(0, Pose2(0.0, 0.0, math.radians(179.0))),
        PoseSample(40_000_000, Pose2(4.0, 0.0, math.radians(-179.0))),
    ]
    accepted = interpolate_pose_arrays_with_side_gate(
        samples, np.asarray([20_000_000]), 0.020
    )
    assert accepted.valid.tolist() == [True]
    assert accepted.x[0] == pytest.approx(2.0)
    assert abs(accepted.yaw[0]) == pytest.approx(math.pi)
    rejected = interpolate_pose_arrays_with_side_gate(
        samples, np.asarray([19_000_000]), 0.020
    )
    assert rejected.valid.tolist() == [False]

    prepared = prepare_pose_series(
        [
            samples[1],
            samples[0],
            PoseSample(40_000_000, Pose2(8.0, 0.0, 0.0)),
        ]
    )
    assert prepared.stamps_ns.tolist() == [0, 40_000_000]
    reused = interpolate_pose_arrays_with_side_gate(
        prepared, np.asarray([20_000_000]), 0.020
    )
    assert reused.valid.tolist() == [True]
    assert reused.x[0] == pytest.approx(4.0)


def test_pointwise_visibility_applies_ego_deskew_and_target_capture_pose() -> None:
    accepted = StageAAuthenticPoints(
        header_stamp_ns=1_000_000_000,
        xyz_sensor=np.asarray(
            [[9.0, 0.0, 1.0], [10.0, 0.0, 1.0], [8.0, 0.5, 1.0]]
        ),
        relative_time_s=np.asarray([0.0, 0.01, 0.02]),
        adapter_relative_time_s=np.asarray([0.0, 0.01, 0.02]),
        input_points=3,
        adapter_accepted_points=3,
        range_image_retained_points=3,
        rejected_non_finite_points=0,
        rejected_zero_or_negative_depth_points=0,
        rejected_existence_probability_points=0,
        rejected_ring_points=0,
        rejected_azimuth_points=0,
        range_image_collision_points=0,
    )
    identity_sensor = type(SENSORS["/luminar_front/points"])(
        "test", 0, "test", 0.0, 0.0, 0.0, 0.0
    )
    ego = [
        PoseSample(1_000_000_000, Pose2(0.0, 0.0, 0.0)),
        PoseSample(1_010_000_000, Pose2(1.0, 0.0, 0.0)),
        PoseSample(1_020_000_000, Pose2(2.0, 0.0, 0.0)),
    ]
    target = [
        PoseSample(stamp, Pose2(10.0, 0.0, 0.0))
        for stamp in (1_000_000_000, 1_010_000_000, 1_020_000_000)
    ]
    result = pointwise_visibility_in_target_rectangle(
        accepted,
        identity_sensor,
        scan_reference_stamp_ns=1_020_000_000,
        minimum_capture_stamp_ns=1_000_000_000,
        maximum_capture_stamp_ns=1_020_000_000,
        target_samples=target,
        ego_samples=ego,
        config=RoiConfig(
            vehicle_length_m=4.0,
            vehicle_width_m=2.0,
            longitudinal_padding_m=0.0,
            lateral_padding_m=0.0,
        ),
        ego_rear_to_cg_x_m=0.0,
    )
    assert result.valid
    assert result.longitudinal_m.tolist() == pytest.approx([-1.0, 1.0, 0.0])
    assert result.lateral_m.tolist() == pytest.approx([0.0, 0.0, 0.5])


def test_motion_buckets_clamp_to_global_capture_interval() -> None:
    captures = np.asarray([1_000_000_000, 1_004_000_000], dtype=np.int64)
    buckets = _nearest_motion_bucket_stamps(
        captures,
        1_004_000_000,
        5_000_000,
        1_000_000_000,
        1_004_000_000,
    )
    assert buckets.tolist() == [1_000_000_000, 1_004_000_000]


def test_pointwise_visibility_checks_raw_capture_pose_before_buckets() -> None:
    accepted = StageAAuthenticPoints(
        header_stamp_ns=1_000_000_000,
        xyz_sensor=np.asarray([[1.0, 0.0, 1.0]]),
        relative_time_s=np.asarray([0.002]),
        adapter_relative_time_s=np.asarray([0.002]),
        input_points=1,
        adapter_accepted_points=1,
        range_image_retained_points=1,
        rejected_non_finite_points=0,
        rejected_zero_or_negative_depth_points=0,
        rejected_existence_probability_points=0,
        rejected_ring_points=0,
        rejected_azimuth_points=0,
        range_image_collision_points=0,
    )
    sensor = type(SENSORS["/luminar_front/points"])(
        "test", 0, "test", 0.0, 0.0, 0.0, 0.0
    )
    ego = [
        PoseSample(1_000_000_000, Pose2(0.0, 0.0, 0.0)),
        PoseSample(1_005_000_000, Pose2(0.0, 0.0, 0.0)),
    ]
    target = [
        PoseSample(1_002_000_000, Pose2(1.0, 0.0, 0.0)),
    ]
    result = pointwise_visibility_in_target_rectangle(
        accepted,
        sensor,
        scan_reference_stamp_ns=1_005_000_000,
        minimum_capture_stamp_ns=1_000_000_000,
        maximum_capture_stamp_ns=1_005_000_000,
        target_samples=target,
        ego_samples=ego,
        config=RoiConfig(),
        ego_rear_to_cg_x_m=0.0,
        ego_maximum_side_gap_s=0.001,
    )
    assert not result.valid
    assert result.rejection_reason == "ego_capture_pose_unresolved"


def visibility_observation(
    points: list[tuple[float, float]],
) -> SensorRoiObservation:
    longitudinal = np.asarray([point[0] for point in points])
    lateral = np.asarray([point[1] for point in points])
    return SensorRoiObservation(
        message_stamp_ns=1,
        stamp_delta_ns=0,
        finite_xyz_points=len(points),
        roi_points=len(points),
        input_points=len(points),
        stage_a_adapter_accepted_points=len(points),
        stage_a_range_image_retained_points=len(points),
        stage_a_rejected_non_finite_points=0,
        stage_a_rejected_zero_or_negative_depth_points=0,
        stage_a_rejected_existence_probability_points=0,
        stage_a_rejected_ring_points=0,
        stage_a_rejected_azimuth_points=0,
        stage_a_range_image_collision_points=0,
        visibility_roi_points=len(points),
        visibility_longitudinal_sum_m=float(np.sum(longitudinal)),
        visibility_lateral_sum_m=float(np.sum(lateral)),
        visibility_longitudinal_squared_sum_m2=float(
            np.dot(longitudinal, longitudinal)
        ),
        visibility_lateral_squared_sum_m2=float(np.dot(lateral, lateral)),
        visibility_cross_sum_m2=float(np.dot(longitudinal, lateral)),
        pointwise_ego_deskew_applied=True,
        pointwise_target_roi_applied=True,
    )


def test_visibility_report_requires_three_noncollinear_authentic_points() -> None:
    references = [ReferenceFrame(1, Pose2(10.0, 0.0, 0.0), None, True)]
    observations = {
        1: {
            "front": visibility_observation([(-1.0, 0.0), (1.0, 0.0)]),
            "left": visibility_observation([(0.0, 0.5)]),
            "right": visibility_observation([]),
        }
    }
    report = build_report(
        references,
        observations,
        RoiConfig(minimum_visibility_points=3),
        visibility_mode=STAGE_A_AUTHENTIC_VISIBILITY_MODE,
        stage_a_stamp_mode="auto",
    )
    visibility = report["aggregate"]["stage_a_authentic_visibility"]
    assert report["schema_version"] == 3
    assert report["configuration"]["timestamp_alignment"][
        "resolved_stage_a_stamp_mode"
    ] == "scan_end"
    assert report["configuration"]["stage_a_authentic_visibility"][
        "deskew_reference"
    ] == "scan_end"
    assert visibility["S_visible"] == 1
    assert visibility["point_count_sensitivity"] == {"1": 1, "3": 1, "5": 0}
    transition = visibility["legacy_raw_to_authentic_transition"]
    assert transition["legacy_raw_true_authentic_true"] == 1
    assert transition["authentic_true_noncollinear_false"] == 0
    assert report["frames"][0]["S_visible"] is True
    assert report["methodology_alignment"]["sets"]["S_ref"].startswith(
        "S_all with valid"
    )

    collinear = {
        1: {
            "front": visibility_observation([(-1.0, 0.0), (0.0, 0.0)]),
            "left": visibility_observation([(1.0, 0.0)]),
            "right": visibility_observation([]),
        }
    }
    failed = build_report(
        references,
        collinear,
        RoiConfig(minimum_visibility_points=3),
        visibility_mode=STAGE_A_AUTHENTIC_VISIBILITY_MODE,
    )
    failed_visibility = failed["aggregate"]["stage_a_authentic_visibility"]
    assert failed_visibility["S_visible"] == 0
    assert failed_visibility["legacy_raw_to_authentic_transition"][
        "authentic_true_noncollinear_false"
    ] == 1

    with pytest.raises(ValueError, match="only supports scan_end/auto"):
        build_report(
            references,
            observations,
            RoiConfig(minimum_visibility_points=3),
            visibility_mode=STAGE_A_AUTHENTIC_VISIBILITY_MODE,
            stage_a_stamp_mode="deskew_midpoint",
        )


def test_legacy_report_does_not_gain_visibility_schema() -> None:
    report = build_report(
        [ReferenceFrame(1, Pose2(1.0, 0.0, 0.0), None, True)],
        {
            1: {
                "front": observation(1),
                "left": observation(0),
                "right": observation(0),
            }
        },
        RoiConfig(),
    )
    assert report["schema_version"] == 2
    assert "visibility_qualification" not in report
    assert "minimum_visibility_points" not in report["configuration"]["roi"]
    assert "input_points" not in report["frames"][0]["sensors"]["front"]


def test_full_monitor_stamp_source_binds_bagless_online_evidence(
    tmp_path: Path,
) -> None:
    decoded = tmp_path / "decoded"
    raw = tmp_path / "raw.mcap"
    decoded.mkdir()
    (decoded / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
    raw.touch()
    segmentation_config = tmp_path / "laguna_segmentation.yaml"
    segmentation_config.write_text(
        """laguna_segmentation:
  ros__parameters:
    output_frame: base_link
    synchronization: {tolerance_ms: 1.0, queue_size: 64}
    motion_compensation:
      enabled: true
      ego_odometry_topic: /localization/global/odom
      map_frame: map
      ego_child_frame: cg
      maximum_capture_span_s: 0.120
      reference_time: scan_end
      bucket_width_s: 0.005
      odom_maximum_side_gap_s: 0.020
      ego_rear_to_cg_x_m: 1.248
    input_adapter: {minimum_existence_probability_uint8: 128}
    sensors:
      front:
        topic: /luminar_front/points
        frame_id: luminar_front
        sensor_id: 0
        extrinsic_xyz_rpy: [2.222, 0.005, 0.448, 0.0, 0.0, 0.0]
      left:
        topic: /luminar_left/points
        frame_id: luminar_left
        sensor_id: 1
        extrinsic_xyz_rpy: [1.564, 0.149, 0.535, 0.0, 0.0, 1.9634954084936207]
      right:
        topic: /luminar_right/points
        frame_id: luminar_right
        sensor_id: 2
        extrinsic_xyz_rpy: [1.574, -0.153, 0.535, 0.0, 0.0, -1.9634954084936207]
    segmentation:
      max_rows: 64
      columns: 1100
      min_azimuth_rad: -1.11
      max_azimuth_rad: 1.11
      wrap_azimuth: false
""",
        encoding="utf-8",
    )
    segmentation_component = tmp_path / "libsegmentation_component.so"
    segmentation_component.write_bytes(b"segmentation component")

    def runtime_file_identity(path: Path) -> dict[str, object]:
        stat = path.stat()
        return {
            "resolved_path": str(path.resolve()),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
        }

    config_identity = runtime_file_identity(segmentation_config)
    component_identity = runtime_file_identity(segmentation_component)
    monitor = {
        "schema_version": 3,
        "artifact_kind": "lidar_detection_full_live_online_evidence",
        "completion_classification": "PASS",
        "accepted_complete_online_evidence": True,
        "strict_complete_online_evidence": True,
        "source_limited_complete_online_evidence": False,
        "result_bag_created": False,
        "monitor_contract_errors": [],
        "expected_exact_frames": 2,
        "expected_source_frames": 2,
        "compact_sequences": {
            "stage_b_frame_fields": [
                "header_stamp_ns",
                "detections[measurement_stamp_ns,map_x_m,map_y_m,"
                "map_yaw_rad,base_x_m,base_y_m,base_yaw_rad,"
                "measurement_time_offset_s,cluster_label,point_count]",
            ],
            "stage_b_frames": [[100, []], [200, []]],
        },
        "topics": {
            "/lidar_detection/vehicle_detections": {
                "count": 2,
                "count_matches_expected": True,
                "stamps": {
                    "semantic_stamp_sha256": __import__("hashlib")
                    .sha256(b"100\n200\n")
                    .hexdigest(),
                    "unique_stamp_count": 2,
                    "reversed_transition_count": 0,
                    "duplicate_stamp_count": 0,
                },
            }
        },
        "bindings": {
            "inputs": {
                "decoded_bag": dataset_artifact_identity(decoded),
                "raw_bag": dataset_artifact_identity(raw),
            },
            "configs": {"segmentation": config_identity},
            "composed_shared_libraries": {
                "segmentation_component": component_identity
            },
            "end_hashes": {
                "monitor_sha256": "a" * 64,
                "segmentation_config_sha256": config_identity["sha256"],
                "segmentation_component_sha256": component_identity["sha256"],
            },
        },
    }
    path = tmp_path / "monitor.json"
    path.write_text(__import__("json").dumps(monitor), encoding="utf-8")
    stamps, binding = read_full_monitor_stamps(
        path, decoded_bag=decoded, raw_bag=raw
    )
    assert stamps == [100, 200]
    assert binding["binding_kind"] == "accepted_full_live_online_monitor"
    assert binding["monitor_runtime_sha256"] == "a" * 64
    assert binding["result_bag_created"] is False
    assert binding["source_frames_without_stage_b_stamp"] == 0
    assert binding["section_v_source_denominator_complete"] is True
    assert binding["stage_a_runtime_authority"]["authoritative"] is False

    _, authoritative = read_full_monitor_stamps(
        path,
        decoded_bag=decoded,
        raw_bag=raw,
        require_authoritative_stage_a=True,
        stage_a_reconstruction={
            "stage_a_header_sync_tolerance_ns": 1_000_000,
            "stage_a_sync_queue_size": 64,
            "minimum_existence_probability_uint8": 128,
            "maximum_capture_span_ns": 120_000_000,
            "stage_a_stamp_mode": "auto",
            "motion_bucket_width_ns": 5_000_000,
            "ego_maximum_side_gap_ns": 20_000_000,
            "ego_rear_to_cg_x_m": 1.248,
        },
    )
    authority = authoritative["stage_a_runtime_authority"]
    assert authority["authoritative"] is True
    assert authority["segmentation_config"]["sha256"] == config_identity[
        "sha256"
    ]
    assert authority["segmentation_component"]["sha256"] == (
        component_identity["sha256"]
    )
    with pytest.raises(ValueError, match="sync_queue_size"):
        read_full_monitor_stamps(
            path,
            decoded_bag=decoded,
            raw_bag=raw,
            require_authoritative_stage_a=True,
            stage_a_reconstruction={
                "stage_a_sync_queue_size": 8,
            },
        )
    saved_configs = monitor["bindings"].pop("configs")
    path.write_text(__import__("json").dumps(monitor), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime config bindings"):
        read_full_monitor_stamps(
            path,
            decoded_bag=decoded,
            raw_bag=raw,
            require_authoritative_stage_a=True,
            stage_a_reconstruction={"stage_a_sync_queue_size": 64},
        )
    monitor["bindings"]["configs"] = saved_configs

    monitor.update(
        {
            "completion_classification": "SOURCE_LIMITED_COMPLETE",
            "strict_complete_online_evidence": False,
            "source_limited_complete_online_evidence": True,
            "expected_source_frames": 3,
        }
    )
    path.write_text(__import__("json").dumps(monitor), encoding="utf-8")
    _, limited = read_full_monitor_stamps(
        path, decoded_bag=decoded, raw_bag=raw
    )
    assert limited["source_frames_without_stage_b_stamp"] == 1
    assert limited["section_v_source_denominator_complete"] is False

    # SOURCE_LIMITED_COMPLETE may be attributed to a closed odometry/motion
    # drop even when the Stage-B stamp denominator itself has no deficit.
    monitor["expected_source_frames"] = 2
    path.write_text(__import__("json").dumps(monitor), encoding="utf-8")
    _, limited_without_deficit = read_full_monitor_stamps(
        path, decoded_bag=decoded, raw_bag=raw
    )
    assert limited_without_deficit["source_frames_without_stage_b_stamp"] == 0
    assert limited_without_deficit[
        "section_v_source_denominator_complete"
    ] is True

    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="raw_bag binding differs"):
        read_full_monitor_stamps(path, decoded_bag=decoded, raw_bag=raw)


def test_stage_b_capture_authority_binds_runtime_and_fails_closed(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.mcap"
    decoded = tmp_path / "decoded"
    output = tmp_path / "stage_b_output"
    wrong_output = tmp_path / "other_output"
    for directory in (decoded, output, wrong_output):
        directory.mkdir()
    raw.touch()

    config = tmp_path / "laguna_segmentation.yaml"
    config.write_text(
        (ROOT / "config/laguna_segmentation.yaml").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    executable = tmp_path / "build" / "segmentation_node"
    executable.parent.mkdir()
    executable.write_bytes(b"synthetic segmentation executable")
    invoked = tmp_path / "install" / "segmentation_node"
    invoked.parent.mkdir()
    invoked.symlink_to(executable)

    def bound_file(path: Path, **extra: object) -> dict[str, object]:
        resolved = path.resolve(strict=True)
        return {
            "resolved_path": str(resolved),
            "size_bytes": resolved.stat().st_size,
            "sha256": __import__("hashlib")
            .sha256(resolved.read_bytes())
            .hexdigest(),
            "hash_kind": "full-file SHA-256",
            **extra,
        }

    capture = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "accepted": True,
        "output_bag": str(output.resolve()),
        "inputs": {
            "raw_bag": str(raw.resolve()),
            "decoded_bag": str(decoded.resolve()),
        },
        "runtime_binding": {
            "segmentation_config": bound_file(config),
            "stage_a_parameter_overrides": {
                "merge.vertical_ground_cleanup.enabled": False,
                "merge.vertical_ground_cleanup.maximum_ground_height_m": 0.35,
            },
            "runtime_package": {
                "executables": {
                    "segmentation_node": bound_file(
                        executable, invoked_path=str(invoked)
                    )
                }
            },
        },
    }
    report_path = tmp_path / "capture.json"
    report_path.write_text(
        __import__("json").dumps(capture), encoding="utf-8"
    )
    reconstruction = {
        "stage_a_header_sync_tolerance_ns": 1_000_000,
        "stage_a_sync_queue_size": 64,
        "minimum_existence_probability_uint8": 128,
        "maximum_capture_span_ns": 120_000_000,
        "stage_a_stamp_mode": "auto",
        "motion_bucket_width_ns": 5_000_000,
        "ego_maximum_side_gap_ns": 20_000_000,
        "ego_rear_to_cg_x_m": 1.248,
    }

    authority = read_stage_b_capture_authority(
        report_path,
        stage_b_bag=output,
        decoded_bag=decoded,
        raw_bag=raw,
        stage_a_reconstruction=reconstruction,
    )
    assert authority["binding_kind"] == (
        "accepted_stage_b_window_capture_report"
    )
    runtime = authority["stage_a_runtime_authority"]
    assert runtime["authoritative"] is True
    assert runtime["segmentation_executable"]["sha256"] == (
        capture["runtime_binding"]["runtime_package"]["executables"][
            "segmentation_node"
        ]["sha256"]
    )
    overrides = runtime["stage_a_parameter_overrides"]
    assert overrides["raw_authentic_boundary_affected"] is False
    assert overrides["effective_values"][
        "merge.vertical_ground_cleanup.enabled"
    ] is False
    assert overrides["effective_values"][
        "merge.vertical_ground_cleanup.maximum_ground_height_m"
    ] == pytest.approx(0.35)
    assert overrides["effective_values"][
        "merge.vertical_ground_cleanup.minimum_elevated_cluster_points"
    ] == 3

    with pytest.raises(ValueError, match="output_bag differs from CLI"):
        read_stage_b_capture_authority(
            report_path,
            stage_b_bag=wrong_output,
            decoded_bag=decoded,
            raw_bag=raw,
            stage_a_reconstruction=reconstruction,
        )

    mismatched = dict(reconstruction)
    mismatched["stage_a_sync_queue_size"] = 8
    with pytest.raises(ValueError, match="sync_queue_size"):
        read_stage_b_capture_authority(
            report_path,
            stage_b_bag=output,
            decoded_bag=decoded,
            raw_bag=raw,
            stage_a_reconstruction=mismatched,
        )

    config.write_text(
        config.read_text(encoding="utf-8") + "\n# post-capture drift\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="config.*identity has changed"):
        read_stage_b_capture_authority(
            report_path,
            stage_b_bag=output,
            decoded_bag=decoded,
            raw_bag=raw,
            stage_a_reconstruction=reconstruction,
        )


def test_stage_a_override_authority_validates_maximum_ground_height(
    tmp_path: Path,
) -> None:
    config = tmp_path / "laguna_segmentation.yaml"
    config.write_text(
        (ROOT / "config/laguna_segmentation.yaml").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    parameter = "merge.vertical_ground_cleanup.maximum_ground_height_m"

    base = _validate_capture_stage_a_overrides(config, {})
    assert base["effective_values"][parameter] == pytest.approx(0.40)
    explicit = _validate_capture_stage_a_overrides(
        config, {parameter: -0.25}
    )
    assert explicit["effective_values"][parameter] == pytest.approx(-0.25)

    for invalid in (True, float("nan"), float("inf"), "0.4"):
        with pytest.raises(ValueError, match="maximum-height.*finite"):
            _validate_capture_stage_a_overrides(
                config, {parameter: invalid}
            )
    with pytest.raises(ValueError, match="unsupported Stage-A"):
        _validate_capture_stage_a_overrides(config, {"unknown": 1})
    with pytest.raises(ValueError, match="unsupported Stage-A"):
        _validate_capture_stage_a_overrides(
            config,
            {
                "merge.vertical_ground_cleanup."
                "minimum_elevated_cluster_points": 2
            },
        )


@pytest.mark.parametrize("invalid", ("0", "-1", "true"))
def test_stage_a_override_authority_rejects_invalid_minimum_elevated_points(
    tmp_path: Path, invalid: str
) -> None:
    config = tmp_path / "laguna_segmentation.yaml"
    text = (ROOT / "config/laguna_segmentation.yaml").read_text(
        encoding="utf-8"
    )
    config.write_text(
        text.replace(
            "minimum_elevated_cluster_points: 3",
            f"minimum_elevated_cluster_points: {invalid}",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="minimum elevated cluster points"):
        _validate_capture_stage_a_overrides(config, {})
