from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_motion_distortion import (
    PoseSeries,
    evaluate_motion_frames,
    measured_scan_span,
    scan_period_report,
    split_scan_windows,
)
from evaluate_stage_a_opponent_proxy import Pose2, PoseSample


def test_windows_and_periods_never_bridge_replay_discontinuity() -> None:
    stamps = [
        0,
        100_000_000,
        200_000_000,
        10_000_000_000,
        10_100_000_000,
    ]
    windows = split_scan_windows(stamps, 0.2)
    assert [window.stamps_ns for window in windows] == [
        (0, 100_000_000, 200_000_000),
        (10_000_000_000, 10_100_000_000),
    ]

    timing = scan_period_report(windows, 99_000_000)
    assert timing["window_count"] == 2
    assert timing["within_window_header_period_s"]["n"] == 3
    assert timing["within_window_header_period_s"]["median"] == pytest.approx(
        0.1
    )
    assert timing["inter_window_discontinuity_s"]["values"] == [9.8]


def test_scan_span_comes_from_complete_decoded_point_timestamps() -> None:
    audit = {
        "bag": {
            "samples": {
                "/front": [
                    {"point_time_span_s": 0.079},
                    {"point_time_span_s": 0.098},
                    {"point_time_span_s": 0.100},
                ],
                "/left": [{"point_time_span_s": 0.099}],
            }
        }
    }
    result = measured_scan_span(audit, 0.095)
    assert result["selected_scan_acquisition_span_s"] == pytest.approx(0.099)
    assert result["selected_scan_acquisition_span_ns"] == 99_000_000
    assert result["complete_samples"]["n"] == 3
    assert result["excluded_partial_samples"]["n"] == 1


def test_pose_interpolation_rejects_each_side_gap_without_extrapolation() -> None:
    series = PoseSeries(
        [
            PoseSample(-300_000_000, Pose2(-0.3, 0.0, 0.0)),
            PoseSample(300_000_000, Pose2(0.3, 0.0, 0.0)),
        ]
    )
    interpolation = series.interpolate(0, 0.25)
    assert interpolation.pose is None
    assert interpolation.reason == "side_gap"
    assert interpolation.before_gap_s == pytest.approx(0.3)
    assert interpolation.after_gap_s == pytest.approx(0.3)

    before = series.interpolate(-400_000_000, 0.25)
    assert before.pose is None
    assert before.reason == "unbracketed_before"
    assert before.before_gap_s is None
    assert before.after_gap_s == pytest.approx(0.1)


def test_motion_separates_map_relative_speed_from_ego_apparent_motion() -> None:
    stamps = [0]
    windows = split_scan_windows(stamps, 0.2)
    duration_ns = 100_000_000
    # Both CGs are stationary in map, but the EGO turns 0.1 rad during the
    # scan. The paper-relative translational velocity is zero while the target
    # moves substantially in the rotating EGO coordinate representation.
    target = [
        PoseSample(0, Pose2(10.0, 0.0, 0.0)),
        PoseSample(duration_ns, Pose2(10.0, 0.0, 0.0)),
    ]
    ego = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(duration_ns, Pose2(0.0, 0.0, 0.1)),
    ]
    frames, summary = evaluate_motion_frames(
        stamps,
        windows,
        target,
        ego,
        duration_ns,
        target_max_side_gap_s=0.25,
        ego_max_side_gap_s=0.25,
        ego_rear_to_cg_x_m=1.248,
    )
    measurement = frames[0]["measurements"]
    assert measurement is not None
    assert measurement["map_relative_velocity_mps"]["magnitude"] == 0.0
    expected_distortion = math.hypot(
        10.0 * math.cos(0.1) - 10.0,
        -10.0 * math.sin(0.1),
    )
    assert measurement[
        "target_cg_ego_fixed_planar_distortion_m"
    ]["magnitude"] == pytest.approx(expected_distortion)
    assert measurement[
        "ego_fixed_apparent_velocity_mps"
    ]["magnitude"] == pytest.approx(expected_distortion / 0.1)
    assert summary["reference_resolved_scans"] == 1


def test_unresolved_endpoint_is_excluded_and_gaps_remain_auditable() -> None:
    stamps = [0]
    windows = split_scan_windows(stamps, 0.2)
    target = [
        PoseSample(-300_000_000, Pose2(0.0, 0.0, 0.0)),
        PoseSample(300_000_000, Pose2(1.0, 0.0, 0.0)),
    ]
    ego = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(100_000_000, Pose2(0.0, 0.0, 0.0)),
    ]
    frames, summary = evaluate_motion_frames(
        stamps,
        windows,
        target,
        ego,
        100_000_000,
        target_max_side_gap_s=0.25,
        ego_max_side_gap_s=0.25,
        ego_rear_to_cg_x_m=1.248,
    )
    assert frames[0]["measurements"] is None
    assert "target_start_side_gap" in frames[0]["rejection_reasons"]
    assert summary["reference_resolved_scans"] == 0
    assert summary["map_relative_speed_mps"]["n"] == 0
    target_start = summary["interpolation"]["target_start"]
    assert target_start["unresolved_reasons"] == {"side_gap": 1}
    assert target_start["before_gap_s"]["maximum"] == pytest.approx(0.3)
