import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    REPOSITORY_ROOT
    / "scripts"
    / "evaluate_stage_a_opponent_proxy.py"
)
SPEC = importlib.util.spec_from_file_location(
    "stage_a_opponent_proxy", SCRIPT_PATH
)
assert SPEC is not None
assert SPEC.loader is not None
proxy = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = proxy
SPEC.loader.exec_module(proxy)


def cloud(x, y, z, labels):
    return proxy.CloudPoints(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        z=np.asarray(z, dtype=np.float64),
        label=np.asarray(labels, dtype=np.int32),
    )


def permissive_thresholds(**updates):
    base = proxy.ProxyThresholds(
        truth_max_bracket_gap_s=0.25,
        minimum_usable_frames=1,
        minimum_truth_alignment_fraction=0.0,
        minimum_roi_points=1,
        minimum_non_ground_roi_points=1,
        significant_cluster_minimum_points=1,
        significant_cluster_minimum_share=0.0,
        minimum_median_non_ground_coverage=0.0,
        maximum_p90_significant_clusters=100.0,
        maximum_dominant_extent_x_m=8.0,
        maximum_dominant_extent_y_m=4.0,
        maximum_dominant_outside_fraction=0.10,
        maximum_probable_mix_frames=0,
    )
    return replace(base, **updates)


def test_cli_defaults_require_100_roi_points_and_use_reference_wording():
    arguments = proxy.argument_parser().parse_args(
        ["stage_a.mcap", "raw.mcap"]
    )
    config = proxy._config_from_arguments(arguments)
    assert config.thresholds.minimum_roi_points == 100
    help_text = proxy.argument_parser().format_help()
    assert "--reference-max-bracket-gap-s" in help_text
    assert "--minimum-reference-alignment-fraction" in help_text
    assert "--maximum-p90-significant-vehicle-clusters" in help_text
    assert "dominant share is advisory" in help_text


def test_target_relative_transform_uses_av24_cg_offset_and_rotation():
    straight = proxy.target_pose_in_base(
        proxy.Pose2(x=1.248, y=0.0, yaw=0.0),
        proxy.Pose2(x=11.248, y=2.0, yaw=0.0),
    )
    assert straight.x == pytest.approx(10.0)
    assert straight.y == pytest.approx(2.0)
    assert straight.yaw == pytest.approx(0.0)

    # With ego yaw +90 degrees, base X maps to map Y and base Y to -map X.
    rotated = proxy.target_pose_in_base(
        proxy.Pose2(x=0.0, y=1.248, yaw=math.pi / 2.0),
        proxy.Pose2(x=-3.248, y=10.0, yaw=math.pi),
    )
    assert rotated.x == pytest.approx(10.0)
    assert rotated.y == pytest.approx(2.0)
    assert rotated.yaw == pytest.approx(math.pi / 2.0)


def test_interpolation_uses_shortest_yaw_arc():
    samples = [
        proxy.PoseSample(
            stamp_ns=0,
            pose=proxy.Pose2(0.0, 0.0, math.radians(170.0)),
        ),
        proxy.PoseSample(
            stamp_ns=200_000_000,
            pose=proxy.Pose2(2.0, 4.0, math.radians(-170.0)),
        ),
    ]
    result = proxy.interpolate_pose(samples, 100_000_000, 0.25)
    assert result.reason is None
    assert result.bracket_gap_s == pytest.approx(0.2)
    assert result.pose is not None
    assert result.pose.x == pytest.approx(1.0)
    assert result.pose.y == pytest.approx(2.0)
    assert abs(abs(result.pose.yaw) - math.pi) < 1.0e-12


def test_truth_gap_is_rejected_without_extrapolation():
    samples = [
        proxy.PoseSample(0, proxy.Pose2(0.0, 0.0, 0.0)),
        proxy.PoseSample(
            300_000_000, proxy.Pose2(1.0, 0.0, 0.0)
        ),
    ]
    gap = proxy.interpolate_pose(samples, 150_000_000, 0.25)
    assert gap.pose is None
    assert gap.reason == "bracket_gap"
    assert gap.bracket_gap_s == pytest.approx(0.3)

    outside = proxy.interpolate_pose(samples, -1, 0.25)
    assert outside.pose is None
    assert outside.reason == "unbracketed"


def test_cluster_metrics_report_coverage_fragmentation_and_dominance():
    points = cloud(
        x=[0.0] * 12,
        y=[0.0] * 12,
        z=[0.5] * 12,
        labels=[5] * 8 + [6] * 2 + [-1] * 2,
    )
    metrics = proxy.evaluate_cluster_proxy(
        points,
        proxy.TargetInBase(0.0, 0.0, 0.0),
        proxy.VehiclePrism(),
        permissive_thresholds(
            significant_cluster_minimum_points=2,
            significant_cluster_minimum_share=0.05,
        ),
    )
    assert metrics["usable"] is True
    assert metrics["roi_points"] == 12
    assert metrics["non_ground_roi_points"] == 10
    assert metrics["non_ground_coverage"] == pytest.approx(10.0 / 12.0)
    assert metrics["significant_vehicle_cluster_count"] == 2
    assert metrics["dominant_label"] == 5
    assert metrics["dominant_share"] == pytest.approx(0.8)
    assert metrics["dominant_cluster_extent_x_m"] == pytest.approx(0.0)
    assert metrics["dominant_cluster_extent_y_m"] == pytest.approx(0.0)
    assert (
        metrics[
            "dominant_cluster_outside_inflated_prism_fraction"
        ]
        == pytest.approx(0.0)
    )
    assert metrics["probable_mix"] is False


def test_evidence_insufficient_frame_is_not_judged_for_mix():
    # The far continuation has the same label, but only 99 returns support
    # the opponent ROI.  The default evidence rule rejects the frame before
    # probable-mix metrics are formed.
    points = cloud(
        x=[0.0] * 99 + [20.0, 25.0, 30.0],
        y=[0.0] * 102,
        z=[0.5] * 102,
        labels=[7] * 102,
    )
    metrics = proxy.evaluate_cluster_proxy(
        points,
        proxy.TargetInBase(0.0, 0.0, 0.0),
        proxy.VehiclePrism(),
        proxy.ProxyThresholds(),
    )
    assert metrics["roi_points"] == 99
    assert metrics["usable"] is False
    assert metrics["unusable_reason"] == "insufficient_roi_points"
    assert metrics["probable_mix"] is False
    assert metrics["probable_mix_reasons"] == []


def test_dominant_share_is_advisory_and_over_segmentation_can_pass():
    points = cloud(
        x=[0.0] * 100,
        y=[0.0] * 100,
        z=[0.5] * 100,
        labels=[7] * 60 + [8] * 40,
    )
    frame = proxy.CloudFrame(
        stamp_ns=100_000_000,
        frame_id="base_link",
        points=points,
    )
    target_references = [
        proxy.PoseSample(0, proxy.Pose2(0.0, 0.0, 0.0)),
        proxy.PoseSample(
            200_000_000, proxy.Pose2(0.0, 0.0, 0.0)
        ),
    ]
    ego_references = [
        proxy.PoseSample(0, proxy.Pose2(1.248, 0.0, 0.0)),
        proxy.PoseSample(
            200_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        ),
    ]
    report = proxy.build_proxy_report(
        [frame],
        target_references,
        ego_references,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )
    assert report["aggregate"]["dominant_share"]["median"] == pytest.approx(
        0.6
    )
    assert (
        report["aggregate"]["dominant_share"]["acceptance_role"]
        == "advisory_only"
    )
    assert (
        report["aggregate"]["significant_vehicle_cluster_count"]["p90"]
        == pytest.approx(2.0)
    )
    assert report["acceptance"]["passed"] is True
    assert report["verdict"] == "PASS"
    assert "median_dominant_share" not in report["acceptance"]["checks"]
    assert "p10_dominant_share" not in report["acceptance"]["checks"]
    assert (
        report["methodology"]["acceptance_semantics"][
            "over_segmentation_allowed"
        ]
        is True
    )
    assert "truth_max_bracket_gap_s" not in (
        report["configuration"]["thresholds"]
    )
    assert "minimum_truth_alignment_fraction" not in (
        report["configuration"]["thresholds"]
    )
    assert (
        report["configuration"]["thresholds"][
            "maximum_p90_significant_vehicle_clusters"
        ]
        == pytest.approx(100.0)
    )


def test_probable_mix_hard_fails_report():
    # Twenty label-7 points overlap the target prism, but the same label
    # continues far into the surrounding scene.
    points = cloud(
        x=[0.0] * 20 + [20.0, 25.0, 30.0],
        y=[0.0] * 23,
        z=[0.5] * 23,
        labels=[7] * 23,
    )
    thresholds = permissive_thresholds()
    metrics = proxy.evaluate_cluster_proxy(
        points,
        proxy.TargetInBase(0.0, 0.0, 0.0),
        proxy.VehiclePrism(),
        thresholds,
    )
    assert metrics["probable_mix"] is True
    assert "dominant_extent_x" in metrics["probable_mix_reasons"]
    assert "dominant_outside_fraction" in metrics["probable_mix_reasons"]

    frame = proxy.CloudFrame(
        stamp_ns=100_000_000,
        frame_id="base_link",
        points=points,
    )
    target_references = [
        proxy.PoseSample(0, proxy.Pose2(0.0, 0.0, 0.0)),
        proxy.PoseSample(
            200_000_000, proxy.Pose2(0.0, 0.0, 0.0)
        ),
    ]
    ego_references = [
        proxy.PoseSample(0, proxy.Pose2(1.248, 0.0, 0.0)),
        proxy.PoseSample(
            200_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        ),
    ]
    report = proxy.build_proxy_report(
        [frame],
        target_references,
        ego_references,
        proxy.EvaluationConfig(thresholds=thresholds),
    )
    assert report["aggregate"]["probable_mix_frames"] == 1
    assert report["acceptance"]["passed"] is False
    assert report["verdict"] == "FAIL"
    assert (
        report["acceptance"]["checks"]["probable_mix_frames"]["passed"]
        is False
    )
    assert (
        report["acceptance"]["checks"][
            "maximum_dominant_extent_x_m"
        ]["passed"]
        is False
    )
    assert (
        report["acceptance"]["checks"][
            "maximum_dominant_outside_fraction"
        ]["passed"]
        is False
    )


def test_report_counts_truth_gap_rejection_and_fails_closed():
    frame = proxy.CloudFrame(
        stamp_ns=150_000_000,
        frame_id="base_link",
        points=cloud([0.0], [0.0], [0.5], [1]),
    )
    sparse_target = [
        proxy.PoseSample(0, proxy.Pose2(0.0, 0.0, 0.0)),
        proxy.PoseSample(
            300_000_000, proxy.Pose2(1.0, 0.0, 0.0)
        ),
    ]
    dense_ego = [
        proxy.PoseSample(
            100_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        ),
        proxy.PoseSample(
            200_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        ),
    ]
    report = proxy.build_proxy_report(
        [frame],
        sparse_target,
        dense_ego,
        proxy.EvaluationConfig(
            thresholds=permissive_thresholds(
                minimum_truth_alignment_fraction=1.0
            )
        ),
    )
    assert report["aggregate"]["reference_aligned_frames"] == 0
    assert report["aggregate"]["usable_frames"] == 0
    assert report["aggregate"]["rejection_counts"] == {
        "target_bracket_gap": 1
    }
    assert report["frames"][0]["rejection_reason"] == (
        "target_bracket_gap"
    )
    assert report["verdict"] == "FAIL"
