from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_motion_distortion import (
    FINITE_EMITTED_RAY_INTERVAL_SOURCE,
    LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT,
    PoseSeries,
    SCAN_END_TEMPORAL_CONTRACT,
    ScanCaptureInterval,
    ego_deskew_diagnostic_evidence,
    evaluate_motion_frames,
    measured_scan_span,
    parse_arguments,
    raw_observability_capture_intervals,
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


def test_cli_requires_raw_observability_evidence() -> None:
    base = [
        "evaluation.json",
        "reference.mcap",
        "assumption.json",
        "--result-manifest",
        "manifest.json",
    ]
    with pytest.raises(SystemExit):
        parse_arguments(base)
    with pytest.raises(SystemExit):
        parse_arguments(
            [
                *base,
                "--raw-observability",
                "raw_observability.json",
            ]
        )
    parsed = parse_arguments(
        [
            *base,
            "--raw-observability",
            "raw_observability.json",
            "--temporal-contract",
            SCAN_END_TEMPORAL_CONTRACT,
        ]
    )
    assert parsed.raw_observability == Path(
        "raw_observability.json"
    )
    assert parsed.temporal_contract == SCAN_END_TEMPORAL_CONTRACT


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
    stamp = 50_000_000
    stamps = [stamp]
    windows = split_scan_windows(stamps, 0.2)
    duration_ns = 100_000_000
    intervals = {
        stamp: ScanCaptureInterval(
            semantic_stamp_ns=stamp,
            minimum_capture_stamp_ns=0,
            maximum_capture_stamp_ns=duration_ns,
            sensors=("front", "left", "right"),
        )
    }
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
        intervals,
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
    counterfactual = measurement[
        "pre_deskew_ego_fixed_target_cg_displacement_counterfactual_m"
    ]
    assert counterfactual["magnitude"] == pytest.approx(expected_distortion)
    assert counterfactual["status"] == "PRE_DESKEW_COUNTERFACTUAL"
    assert measurement[
        "pre_deskew_ego_fixed_apparent_velocity_counterfactual_mps"
    ]["magnitude"] == pytest.approx(expected_distortion / 0.1)
    residual = measurement[
        "deskewed_ego_frame_uncompensated_target_motion_residual_m"
    ]
    assert residual["magnitude"] == 0.0
    assert (
        residual["status"]
        == "POST_EGO_DESKEW_UNCOMPENSATED_TARGET_MOTION_RESIDUAL"
    )
    assert frames[0]["capture_interval"]["semantic_stamp_delta_ns"] == 0
    assert frames[0]["deskew"] == {
        "applied": True,
        "scope": "ego_motion_only",
        "target_motion_compensated": False,
    }
    assert summary["reference_resolved_scans"] == 1


def test_unresolved_S_ref_endpoint_fails_closed() -> None:
    stamp = 50_000_000
    stamps = [stamp]
    windows = split_scan_windows(stamps, 0.2)
    intervals = {
        stamp: ScanCaptureInterval(
            semantic_stamp_ns=stamp,
            minimum_capture_stamp_ns=0,
            maximum_capture_stamp_ns=100_000_000,
            sensors=("front", "left", "right"),
        )
    }
    target = [
        PoseSample(-400_000_000, Pose2(0.0, 0.0, 0.0)),
        PoseSample(400_000_000, Pose2(1.0, 0.0, 0.0)),
    ]
    ego = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(100_000_000, Pose2(0.0, 0.0, 0.0)),
    ]
    with pytest.raises(
        ValueError, match="S_ref frame .* unresolved capture endpoint"
    ):
        evaluate_motion_frames(
            stamps,
            windows,
            target,
            ego,
            intervals,
            target_max_side_gap_s=0.25,
            ego_max_side_gap_s=0.25,
            ego_rear_to_cg_x_m=1.248,
        )


def _binding() -> dict[str, str]:
    return {
        "aggregate_sha256": "a" * 64,
        "semantic_stamp_sha256": "b" * 64,
    }


def _raw_sensor(
    stamp: int,
    minimum: int,
    maximum: int,
    temporal_contract: str,
) -> dict[str, object]:
    return {
        "minimum_capture_stamp_ns": minimum,
        "maximum_capture_stamp_ns": maximum,
        "scan_reference_stamp_ns": stamp,
        "scan_reference_delta_ns": 0,
        "timestamp_alignment_mode": temporal_contract,
        "finite_xyz_points": 100,
        # Scene-dependent ROI count must not define capture bounds.
        "roi_points": 0,
    }


def _raw_interval_reports(
    temporal_contract: str = (
        LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT
    ),
):
    binding = _binding()
    reference_stamp = (
        200 if temporal_contract == SCAN_END_TEMPORAL_CONTRACT else 100
    )
    non_reference_stamp = 300
    evaluation = {
        "result_binding": dict(binding),
        "frames": [
            {"stamp_ns": reference_stamp, "reference_resolved": True},
            {
                "stamp_ns": non_reference_stamp,
                "reference_resolved": False,
            },
        ],
    }
    raw = {
        "result_binding": dict(binding),
        "configuration": {
            "timestamp_alignment": {
                "stage_a_stamp_mode": temporal_contract,
                "reference_interval_source": (
                    FINITE_EMITTED_RAY_INTERVAL_SOURCE
                ),
                "maximum_capture_span_ns": 250,
            }
        },
        "aggregate": {
            "S_all": 2,
            "S_ref": 1,
            "timestamp_alignment": {
                "modes": {temporal_contract: 1},
                "three_sensor_capture_span_ns": {
                    "count": 1,
                    "minimum": 200,
                    "maximum": 200,
                },
            },
        },
        "frames": [
            {
                "stamp_ns": reference_stamp,
                "S_ref": True,
                "S_decoded_complete": True,
                "sensors": {
                    # Global minimum and maximum deliberately come from
                    # different sensors and every ROI is empty.
                    "front": _raw_sensor(
                        reference_stamp, 1, 200, temporal_contract
                    ),
                    "left": _raw_sensor(
                        reference_stamp, 0, 199, temporal_contract
                    ),
                    "right": _raw_sensor(
                        reference_stamp, 2, 198, temporal_contract
                    ),
                },
            },
            {
                "stamp_ns": non_reference_stamp,
                "S_ref": False,
                "S_decoded_complete": False,
                "sensors": {},
            },
        ],
    }
    return evaluation, raw


def test_raw_observability_binds_exact_S_ref_capture_interval() -> None:
    evaluation, raw = _raw_interval_reports()
    intervals, evidence = raw_observability_capture_intervals(
        evaluation, raw, LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT
    )

    assert intervals[300] is None
    interval = intervals[100]
    assert interval is not None
    assert interval.minimum_capture_stamp_ns == 0
    assert interval.maximum_capture_stamp_ns == 200
    assert interval.midpoint_ns == 100
    assert evidence["S_ref_count"] == 1
    assert evidence["non_S_ref_count"] == 1
    assert evidence["semantic_reference_delta_ns"] == 0
    assert evidence["timestamp_alignment_mode"] == (
        LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT
    )
    assert evidence["all_S_ref_semantic_stamps_are_integer_midpoints"]


def test_scan_end_uses_global_finite_emitted_ray_capture_bounds() -> None:
    evaluation, raw = _raw_interval_reports(SCAN_END_TEMPORAL_CONTRACT)
    intervals, evidence = raw_observability_capture_intervals(
        evaluation, raw, SCAN_END_TEMPORAL_CONTRACT
    )

    interval = intervals[200]
    assert interval is not None
    assert interval.minimum_capture_stamp_ns == 0
    assert interval.maximum_capture_stamp_ns == 200
    assert interval.midpoint_ns == 100
    assert interval.expected_semantic_stamp_ns == 200
    assert interval.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    assert evidence["capture_interval_source"] == (
        FINITE_EMITTED_RAY_INTERVAL_SOURCE
    )
    assert evidence["semantic_reference_rule"] == (
        "global_finite_emitted_ray_maximum"
    )
    assert evidence["all_S_ref_semantic_stamps_are_global_maximum"]
    assert not evidence["all_S_ref_semantic_stamps_are_integer_midpoints"]


@pytest.mark.parametrize(
    ("mutation", "match"),
    (
        (
            lambda raw: raw["frames"][0]["sensors"]["front"].update(
                timestamp_alignment_mode="front_header"
            ),
            "does not use explicit deskew_midpoint contract",
        ),
        (
            lambda raw: raw["frames"][0]["sensors"]["left"].update(
                scan_reference_delta_ns=1
            ),
            "non-zero semantic reference delta",
        ),
        (
            lambda raw: raw["frames"][0]["sensors"]["front"].update(
                maximum_capture_stamp_ns=202
            ),
            "not the integer midpoint",
        ),
        (
            lambda raw: raw["result_binding"].update(
                semantic_stamp_sha256="0" * 64
            ),
            "result_binding differs",
        ),
    ),
)
def test_raw_observability_interval_contract_fails_closed(
    mutation, match
) -> None:
    evaluation, raw = _raw_interval_reports()
    mutation(raw)
    with pytest.raises(ValueError, match=match):
        raw_observability_capture_intervals(
            evaluation,
            raw,
            LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT,
        )


def test_scan_end_contract_fails_closed_on_midpoint_or_inferred_mode() -> None:
    evaluation, raw = _raw_interval_reports(SCAN_END_TEMPORAL_CONTRACT)
    raw["frames"][0]["sensors"]["front"][
        "maximum_capture_stamp_ns"
    ] = 202
    with pytest.raises(ValueError, match="global maximum capture stamp"):
        raw_observability_capture_intervals(
            evaluation, raw, SCAN_END_TEMPORAL_CONTRACT
        )

    evaluation, raw = _raw_interval_reports(SCAN_END_TEMPORAL_CONTRACT)
    raw["configuration"]["timestamp_alignment"][
        "stage_a_stamp_mode"
    ] = LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT
    with pytest.raises(ValueError, match="differs from explicit"):
        raw_observability_capture_intervals(
            evaluation, raw, SCAN_END_TEMPORAL_CONTRACT
        )


def test_motion_frame_preserves_scan_end_semantic_reference() -> None:
    stamp = 100_000_000
    windows = split_scan_windows([stamp], 0.2)
    interval = ScanCaptureInterval(
        semantic_stamp_ns=stamp,
        minimum_capture_stamp_ns=0,
        maximum_capture_stamp_ns=stamp,
        sensors=("front", "left", "right"),
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    target = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(stamp, Pose2(1.0, 0.0, 0.0)),
    ]
    ego = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(stamp, Pose2(0.0, 0.0, 0.0)),
    ]
    frames, _ = evaluate_motion_frames(
        [stamp],
        windows,
        target,
        ego,
        {stamp: interval},
        target_max_side_gap_s=0.25,
        ego_max_side_gap_s=0.25,
        ego_rear_to_cg_x_m=1.248,
    )
    capture = frames[0]["capture_interval"]
    assert capture["timestamp_alignment_mode"] == SCAN_END_TEMPORAL_CONTRACT
    assert capture["semantic_stamp_delta_ns"] == 0
    assert capture["semantic_to_integer_midpoint_delta_ns"] == 50_000_000


def test_non_S_ref_is_retained_without_motion_distribution() -> None:
    stamps = [50, 200]
    windows = split_scan_windows(stamps, 0.2)
    intervals = {
        50: ScanCaptureInterval(
            semantic_stamp_ns=50,
            minimum_capture_stamp_ns=0,
            maximum_capture_stamp_ns=100,
            sensors=("front", "left", "right"),
        ),
        200: None,
    }
    target = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(100, Pose2(1.0, 0.0, 0.0)),
    ]
    ego = [
        PoseSample(0, Pose2(0.0, 0.0, 0.0)),
        PoseSample(100, Pose2(0.0, 0.0, 0.0)),
    ]

    frames, summary = evaluate_motion_frames(
        stamps,
        windows,
        target,
        ego,
        intervals,
        target_max_side_gap_s=0.25,
        ego_max_side_gap_s=0.25,
        ego_rear_to_cg_x_m=1.248,
    )

    assert frames[1]["capture_interval"] is None
    assert frames[1]["interpolation"] is None
    assert frames[1]["measurements"] is None
    assert not frames[1]["motion_distribution_member"]
    assert summary["scan_count"] == 2
    assert summary["S_ref_scans"] == 1
    assert summary["non_S_ref_scans"] == 1
    assert summary[
        "deskewed_ego_frame_uncompensated_target_motion_residual_m"
    ]["n"] == 1


def _deskew_evaluation(applied_sets: str = "4"):
    return {
        "diagnostics": {
            "samples": 4,
            "segmentation_samples": 4,
            "segmentation_final": {
                "message": "three-LiDAR set segmented and deskewed",
                "values": {
                    "motion_compensation_enabled": "true",
                    "motion_compensation_applied": "true",
                    "motion_compensation_applied_sets": applied_sets,
                    "motion_compensation_dropped_sets": "0",
                    "motion_compensation_drop": "false",
                    "motion_compensation_failure": "none",
                    "processed_sets": "4",
                    "synchronized_sets": "4",
                },
            },
        }
    }


def test_evaluation_diagnostics_prove_all_set_ego_deskew() -> None:
    evidence = ego_deskew_diagnostic_evidence(
        _deskew_evaluation(), 4
    )
    assert evidence["deskew_applied"] is True
    assert evidence["scope"] == "ego_motion_only"
    assert evidence["target_motion_compensated"] is False
    assert evidence["ego_deskew_applied_sets"] == 4
    assert evidence["ego_deskew_dropped_sets"] == 0


def test_evaluation_diagnostics_reject_partial_ego_deskew() -> None:
    with pytest.raises(ValueError, match="does not cover S_all"):
        ego_deskew_diagnostic_evidence(
            _deskew_evaluation(applied_sets="3"), 4
        )
