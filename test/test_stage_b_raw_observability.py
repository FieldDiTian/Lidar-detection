from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_raw_observability import (
    ReferenceFrame,
    RoiConfig,
    SENSORS,
    SensorRoiObservation,
    build_report,
    group_stamp_windows,
    nearest_requested_stamp,
    observe_sensor_points,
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
