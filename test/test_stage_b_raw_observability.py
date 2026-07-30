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
    ReferenceFrame,
    RoiConfig,
    SENSORS,
    SensorRoiObservation,
    StageACloudTiming,
    _stage_a_cloud_timing,
    build_report,
    group_stamp_windows,
    iter_stage_a_synchronized_sets,
    match_stage_a_semantic_stamp,
    nearest_requested_stamp,
    observe_sensor_points,
    parse_arguments,
    stage_a_semantic_reference_stamp,
    target_roi_mask,
    transform_sensor_xyz_to_base,
)
from evaluate_stage_a_opponent_proxy import Pose2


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
        "azimuth": 32,
        "elevation": 36,
        "depth": 40,
        "existence_probability_percent": 49,
    }
    datatypes = {
        "timestamp": 8,
        "x": 7,
        "y": 7,
        "z": 7,
        "reflectance": 7,
        "azimuth": 7,
        "elevation": 7,
        "depth": 7,
        "existence_probability_percent": 2,
    }
    names = list(offsets)
    array = np.zeros(
        len(rows),
        dtype=np.dtype(
            {
                "names": names,
                "formats": ["<f8"] + ["<f4"] * 7 + ["u1"],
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
            "azimuth": 0.0,
            "elevation": 0.0,
            "depth": 1.0,
            "existence_probability_percent": 255,
        }
        defaults.update(values)
        for name, value in defaults.items():
            array[name][index] = value
    seconds, nanoseconds = divmod(header_stamp_ns, 1_000_000_000)
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds)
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

    for mode in ("auto", "scan_end", "deskew_midpoint", "front_header"):
        monkeypatch.setattr(
            sys, "argv", [*base_arguments, "--stage-a-stamp-mode", mode]
        )
        assert parse_arguments().stage_a_stamp_mode == mode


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
