from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_gt_correspondence as audit
from evaluate_stage_a_opponent_proxy import Pose2, PoseSample


def sample(stamp_s: float, x: float, y: float = 0.0, yaw: float = 0.0):
    return PoseSample(
        stamp_ns=int(round(stamp_s * 1.0e9)),
        pose=Pose2(x=x, y=y, yaw=yaw),
    )


def stationary_ego(stamps_s):
    return [sample(stamp_s, 0.0) for stamp_s in stamps_s]


def test_cli_defaults_match_offline_correspondence_contract():
    arguments = audit.argument_parser().parse_args(["information.mcap"])
    config = audit._config_from_arguments(arguments)

    assert arguments.target_id == 10
    assert config.maximum_range_m == pytest.approx(100.0)
    assert config.maximum_absolute_lateral_m == pytest.approx(15.0)
    assert config.x_deadband_m == pytest.approx(5.0)
    assert config.minimum_persistence_s == pytest.approx(1.0)
    normalized_help = " ".join(
        audit.argument_parser().format_help().split()
    )
    assert "Offline-only" in normalized_help
    assert "GT never enters the online perception path" in normalized_help


def test_semantic_stamp_interpolation_and_zero_anchor_offset():
    config = audit.CorrespondenceConfig()
    egos = [sample(0.0, 0.0), sample(0.2, 2.0)]
    # At the target semantic stamp ego x is 1.0, hence target x is 10.0.
    targets = [sample(0.1, 11.0)]
    observation = audit.build_observations(targets, egos, config)[0]

    assert observation.raw_classification == audit.FRONT
    assert observation.x_m == pytest.approx(10.0)
    assert observation.ego_bracket_gap_s == pytest.approx(0.2)

    # A non-zero shared CG/rear-axle correction would move this opposite-yaw
    # target outside the 5 m deadband.  The audit must explicitly use zero.
    opposite_yaw = [sample(0.0, 4.0, yaw=math.pi)]
    zero_offset = audit.build_observations(
        opposite_yaw, stationary_ego([0.0]), config
    )[0]
    assert zero_offset.x_m == pytest.approx(4.0)
    assert zero_offset.raw_classification == audit.AMBIGUOUS
    assert zero_offset.reason == "inside_x_deadband"


def test_spatial_gates_and_deadband_are_fail_closed():
    stamps = [0.0, 0.1, 0.2, 0.3, 0.4]
    targets = [
        sample(0.0, 6.0),
        sample(0.1, -6.0),
        sample(0.2, 5.0),
        sample(0.3, 101.0),
        sample(0.4, 20.0, y=16.0),
    ]
    observations = audit.build_observations(
        targets,
        stationary_ego(stamps),
        audit.CorrespondenceConfig(),
    )

    assert [item.raw_classification for item in observations] == [
        audit.FRONT,
        audit.REAR,
        audit.AMBIGUOUS,
        audit.AMBIGUOUS,
        audit.AMBIGUOUS,
    ]
    assert [item.reason for item in observations] == [
        "front",
        "rear",
        "inside_x_deadband",
        "outside_range",
        "outside_lateral_window",
    ]


def test_persistence_reclassifies_short_runs_and_reports_intervals():
    stamps = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0]
    xs = [10.0, 10.0, 10.0, 10.0, 0.0, -10.0, -10.0, -10.0, -10.0, -10.0]
    targets = [sample(stamp_s, x) for stamp_s, x in zip(stamps, xs)]
    report = audit.build_correspondence_report(
        targets,
        stationary_ego(stamps),
        audit.CorrespondenceConfig(continuity_gap_s=0.75),
        target_id=42,
        information_mcap="synthetic.mcap",
    )

    assert report["raw_sample_counts_before_persistence"] == {
        "front": 4,
        "rear": 5,
        "ambiguous": 1,
    }
    assert report["sample_counts"] == {
        "front": 4,
        "rear": 3,
        "ambiguous": 3,
    }
    assert report["scores"] == pytest.approx(
        {"front": 0.4, "rear": 0.3, "ambiguous": 0.3}
    )
    assert report["persistence"] == {
        "short_directional_run_count": 1,
        "reclassified_sample_count": 2,
    }
    intervals = report["continuous_intervals"]
    assert [item["classification"] for item in intervals] == [
        "front",
        "ambiguous",
        "rear",
    ]
    assert intervals[0]["duration_s"] == pytest.approx(1.5)
    assert intervals[1]["persistence_reason_counts"] == {
        "below_minimum_persistence": 2
    }
    assert intervals[2]["duration_s"] == pytest.approx(1.0)

    assert report["scope"]["offline_only"] is True
    assert (
        report["scope"][
            "ground_truth_enters_online_detection_or_tracking"
        ]
        is False
    )
    assert report["configuration"]["pose_anchor_offset_x_m"] == 0.0
    assert report["semantic_time_contract"][
        "mcap_log_time_used_for_pose_alignment"
    ] is False
    json.dumps(report, allow_nan=False)


def test_continuity_gap_splits_same_direction_into_distinct_intervals():
    stamps = [0.0, 0.5, 1.0, 3.0, 3.5, 4.0]
    report = audit.build_correspondence_report(
        [sample(stamp_s, 10.0) for stamp_s in stamps],
        stationary_ego(stamps),
        audit.CorrespondenceConfig(continuity_gap_s=0.75),
    )

    assert report["scores"] == pytest.approx(
        {"front": 1.0, "rear": 0.0, "ambiguous": 0.0}
    )
    assert report["interval_counts"] == {
        "front": 2,
        "rear": 0,
        "ambiguous": 0,
    }
    assert [
        interval["start_offset_s"]
        for interval in report["continuous_intervals"]
    ] == pytest.approx([0.0, 3.0])


def test_unaligned_target_samples_are_ambiguous():
    report = audit.build_correspondence_report(
        [sample(0.0, 10.0), sample(1.0, 10.0)],
        [],
        audit.CorrespondenceConfig(),
    )

    assert report["scores"] == pytest.approx(
        {"front": 0.0, "rear": 0.0, "ambiguous": 1.0}
    )
    assert report["alignment"] == {
        "aligned_samples": 0,
        "unaligned_samples": 2,
        "aligned_fraction": 0.0,
    }
    assert report["observation_reason_counts"] == {"ego_no_samples": 2}


def test_mcap_loader_forwards_target_id_and_filters_semantic_bounds(
    monkeypatch,
):
    calls = []

    def fake_read(path, start_ns, end_ns, target_id):
        calls.append((path, start_ns, end_ns, target_id))
        targets = [sample(0.05, 10.0), sample(0.15, 10.0), sample(0.25, 10.0)]
        egos = stationary_ego([0.05, 0.15, 0.25])
        return targets, egos

    monkeypatch.setattr(audit, "read_truth_samples", fake_read)
    report = audit.audit_information_mcap(
        Path("information.mcap"),
        audit.CorrespondenceConfig(),
        target_id=37,
        start_stamp_ns=100_000_000,
        end_stamp_ns=200_000_000,
    )

    assert calls == [
        (
            Path("information.mcap").resolve(),
            100_000_000,
            200_000_000,
            37,
        )
    ]
    assert report["input"]["target_id"] == 37
    assert report["reference_samples"]["target"] == 1
    assert report["reference_samples"]["first_target_stamp_ns"] == 150_000_000
    # One target sample cannot satisfy one second of persistence.
    assert report["scores"]["ambiguous"] == pytest.approx(1.0)
