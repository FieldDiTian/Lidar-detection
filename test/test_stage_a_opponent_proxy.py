import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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


def cloud(x, y, z, labels, relative_time_s=None):
    if relative_time_s is None:
        relative_time_s = np.zeros(len(x), dtype=np.float64)
    return proxy.CloudPoints(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        z=np.asarray(z, dtype=np.float64),
        label=np.asarray(labels, dtype=np.int32),
        relative_time_s=np.asarray(relative_time_s, dtype=np.float64),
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
    assert config.maximum_capture_span_s == pytest.approx(0.120)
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


def point_field(name, offset, datatype, count=1):
    return SimpleNamespace(
        name=name,
        offset=offset,
        datatype=datatype,
        count=count,
    )


def segmented_cloud_message(relative_times):
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "label", "timestamp"],
            "formats": ["<f4", "<f4", "<f4", "<i4", "<f8"],
            "offsets": [0, 4, 8, 12, 16],
            "itemsize": 24,
        }
    )
    values = np.zeros(len(relative_times), dtype=dtype)
    values["x"] = np.arange(len(relative_times), dtype=np.float32)
    values["y"] = 2.0
    values["z"] = 0.5
    values["label"] = 7
    values["timestamp"] = np.asarray(relative_times, dtype=np.float64)
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="base_link"),
        fields=[
            point_field("x", 0, 7),
            point_field("y", 4, 7),
            point_field("z", 8, 7),
            point_field("label", 12, 5),
            point_field("timestamp", 16, 8),
        ],
        width=len(relative_times),
        height=1,
        point_step=24,
        row_step=24 * len(relative_times),
        data=values.tobytes(),
        is_bigendian=False,
    )


def test_cloud_decoder_requires_and_reads_float64_timestamp():
    message = segmented_cloud_message([-0.1, 0.0])
    points = proxy._cloud_points_from_message(message)
    assert points.relative_time_s.tolist() == pytest.approx([-0.1, 0.0])
    assert points.label.tolist() == [7, 7]

    missing = SimpleNamespace(
        **{
            **vars(message),
            "fields": [
                field
                for field in message.fields
                if field.name != "timestamp"
            ],
        }
    )
    with pytest.raises(RuntimeError, match="missing fields.*timestamp"):
        proxy._cloud_points_from_message(
            missing, require_float64_timestamp=True
        )
    geometry_only = proxy._cloud_points_from_message(missing)
    assert geometry_only.relative_time_s.tolist() == [0.0, 0.0]

    wrong_type = SimpleNamespace(
        **{
            **vars(message),
            "fields": [
                point_field(field.name, field.offset, 7)
                if field.name == "timestamp"
                else field
                for field in message.fields
            ],
        }
    )
    with pytest.raises(RuntimeError, match="timestamp must be scalar FLOAT64"):
        proxy._cloud_points_from_message(
            wrong_type, require_float64_timestamp=True
        )


def test_zero_relative_times_preserve_static_proxy_metrics_and_version_schema():
    points = cloud(
        x=[0.0] * 12,
        y=[0.0] * 12,
        z=[0.5] * 12,
        labels=[5] * 8 + [6] * 2 + [-1] * 2,
    )
    thresholds = permissive_thresholds(
        significant_cluster_minimum_points=2,
        significant_cluster_minimum_share=0.05,
    )
    static_target = proxy.TargetInBase(0.0, 0.0, 0.0)
    expected = proxy.evaluate_cluster_proxy(
        points,
        static_target,
        proxy.VehiclePrism(),
        thresholds,
    )
    frame = proxy.CloudFrame(
        stamp_ns=100_000_000,
        frame_id="base_link",
        points=points,
    )
    target_references = [
        proxy.PoseSample(
            100_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    ego_references = [
        proxy.PoseSample(
            100_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    report = proxy.build_proxy_report(
        [frame],
        target_references,
        ego_references,
        proxy.EvaluationConfig(thresholds=thresholds),
    )
    assert report["frames"][0]["metrics"] == expected
    assert report["schema_version"] == 2
    assert report["methodology"]["target_reference_usage"] == (
        "offline_evaluation_only_never_runtime_perception_input"
    )
    assert report["aggregate"]["point_time_alignment"][
        "target_reference_aligned_points"
    ] == len(points.x)


def test_capture_time_target_motion_removes_scan_end_false_mix():
    # At 30 m/s, returns captured 100 ms before scan end trail the target's
    # scan-end pose by 3 m. A single scan-end target pose therefore places
    # half the same-label vehicle points outside the inflated rear bound.
    points = cloud(
        x=[0.0] * 10 + [3.0] * 10,
        y=[0.0] * 20,
        z=[0.5] * 20,
        labels=[7] * 20,
        relative_time_s=[-0.1] * 10 + [0.0] * 10,
    )
    thresholds = permissive_thresholds()
    scan_end_target = proxy.TargetInBase(3.0, 0.0, 0.0)
    stale_metrics = proxy.evaluate_cluster_proxy(
        points,
        scan_end_target,
        proxy.VehiclePrism(),
        thresholds,
    )
    assert stale_metrics["probable_mix"] is True
    assert stale_metrics[
        "dominant_cluster_outside_inflated_prism_fraction"
    ] == pytest.approx(0.5)

    frame = proxy.CloudFrame(1_000_000_000, "base_link", points)
    target_references = [
        proxy.PoseSample(
            900_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        ),
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(4.248, 0.0, 0.0)
        ),
    ]
    ego_references = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    report = proxy.build_proxy_report(
        [frame],
        target_references,
        ego_references,
        proxy.EvaluationConfig(thresholds=thresholds),
    )
    corrected = report["frames"][0]["metrics"]
    assert corrected["probable_mix"] is False
    assert corrected["dominant_cluster_extent_x_m"] == pytest.approx(0.0)
    assert corrected[
        "dominant_cluster_outside_inflated_prism_fraction"
    ] == pytest.approx(0.0)
    assert report["aggregate"]["probable_mix_frames"] == 0
    assert report["verdict"] == "PASS"


def test_unbracketed_and_excessive_gap_points_are_not_proxy_evidence():
    points = cloud(
        x=[0.0] * 5 + [20.0] * 10,
        y=[0.0] * 15,
        z=[0.5] * 15,
        labels=[7] * 15,
        relative_time_s=[-0.1] * 5 + [-0.05] * 5 + [-0.12] * 5,
    )
    frame = proxy.CloudFrame(1_000_000_000, "base_link", points)
    target_references = [
        proxy.PoseSample(
            900_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        ),
        proxy.PoseSample(
            1_300_000_000, proxy.Pose2(5.248, 0.0, 0.0)
        ),
    ]
    ego_references = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    report = proxy.build_proxy_report(
        [frame],
        target_references,
        ego_references,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )
    frame_report = report["frames"][0]
    alignment = frame_report["point_time_alignment"]
    assert alignment["target_reference_aligned_points"] == 5
    assert alignment["target_bracket_gap_points"] == 5
    assert alignment["target_unbracketed_points"] == 5
    assert alignment["target_reference_rejected_points"] == 10
    assert frame_report["target_in_base"] is None
    assert frame_report["metrics"] is None
    assert frame_report["rejection_reason"] == (
        "incomplete_target_point_alignment"
    )
    assert report["aggregate"]["reference_aligned_frames"] == 0
    assert report["verdict"] == "FAIL"


def test_bad_point_timestamps_fail_closed_with_explicit_counts():
    points = cloud(
        x=[0.0, 0.0, 0.0],
        y=[0.0, 0.0, 0.0],
        z=[0.5, 0.5, 0.5],
        labels=[7, 7, 7],
        relative_time_s=[math.nan, 0.01, -0.121],
    )
    frame = proxy.CloudFrame(1_000_000_000, "base_link", points)
    references = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    report = proxy.build_proxy_report(
        [frame],
        references,
        references,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )
    frame_report = report["frames"][0]
    alignment = frame_report["point_time_alignment"]
    assert alignment["valid_relative_time_points"] == 0
    assert alignment["invalid_relative_time_points"] == 3
    assert alignment["non_finite_relative_time_points"] == 1
    assert alignment["future_relative_time_points"] == 1
    assert alignment["too_old_relative_time_points"] == 1
    assert alignment["timestamp_overflow_points"] == 0
    assert alignment["target_reference_aligned_points"] == 0
    assert frame_report["metrics"] is None
    assert frame_report["rejection_reason"] == "no_valid_point_timestamps"
    assert report["aggregate"]["reference_aligned_frames"] == 0
    assert report["aggregate"]["rejection_counts"] == {
        "no_valid_point_timestamps": 1
    }
    assert report["acceptance"]["checks"][
        "invalid_point_timestamps"
    ]["passed"] is False
    assert report["verdict"] == "FAIL"


def test_capture_span_boundary_and_partial_bad_time_fail_closed():
    captures = proxy.reconstruct_capture_stamps(
        1_000_000_000,
        np.asarray([-0.120, -0.120000001, 0.0]),
        maximum_capture_span_s=0.120,
    )
    assert captures.valid.tolist() == [True, False, True]
    assert captures.counts["too_old_relative_time_points"] == 1
    assert captures.counts["minimum_relative_time_s"] == pytest.approx(
        -0.120000001
    )
    arithmetic_overflow = proxy.reconstruct_capture_stamps(
        0,
        np.asarray([-0.1]),
        maximum_capture_span_s=0.120,
    )
    assert arithmetic_overflow.valid.tolist() == [False]
    assert arithmetic_overflow.counts["timestamp_overflow_points"] == 1
    half_nanosecond = proxy.reconstruct_capture_stamps(
        1,
        np.asarray([-0.5e-9]),
        maximum_capture_span_s=0.120,
    )
    assert half_nanosecond.valid.tolist() == [True]
    assert half_nanosecond.stamp_ns.tolist() == [0]

    # The far same-label point must not disappear from mix scoring while the
    # remaining valid point allows the frame to pass. Any bad time rejects the
    # complete frame before ROI or dominant-label metrics are formed.
    points = cloud(
        x=[0.0, 20.0],
        y=[0.0, 0.0],
        z=[0.5, 0.5],
        labels=[7, 7],
        relative_time_s=[0.0, math.nan],
    )
    frame = proxy.CloudFrame(1_000_000_000, "base_link", points)
    references = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    report = proxy.build_proxy_report(
        [frame],
        references,
        references,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )
    frame_report = report["frames"][0]
    assert frame_report["point_time_alignment"][
        "target_reference_aligned_points"
    ] == 1
    assert frame_report["metrics"] is None
    assert frame_report["rejection_reason"] == "invalid_point_timestamps"
    assert report["acceptance"]["checks"][
        "invalid_point_timestamps"
    ]["passed"] is False
    assert report["verdict"] == "FAIL"


def test_nonfinite_pose_references_reject_without_poisoning_json_report():
    frame = proxy.CloudFrame(
        1_000_000_000,
        "base_link",
        cloud([0.0], [0.0], [0.5], [7]),
    )
    finite = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]
    invalid = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(math.nan, 0.0, 0.0)
        )
    ]

    bad_ego = proxy.build_proxy_report(
        [frame],
        finite,
        invalid,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )
    assert bad_ego["frames"][0]["rejection_reason"] == "ego_invalid_pose"
    json.dumps(bad_ego, allow_nan=False)

    bad_target = proxy.build_proxy_report(
        [frame],
        invalid,
        finite,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )
    assert bad_target["frames"][0]["rejection_reason"] == (
        "target_point_reference_unavailable"
    )
    assert bad_target["frames"][0]["point_time_alignment"][
        "target_invalid_pose_points"
    ] == 1
    assert bad_target["frames"][0]["target_in_base"] is None
    json.dumps(bad_target, allow_nan=False)


@pytest.mark.parametrize(
    ("axis", "invalid_value"),
    [
        ("x", math.nan),
        ("x", math.inf),
        ("y", -math.inf),
        ("z", math.nan),
    ],
)
def test_nonfinite_xyz_rejects_complete_frame_and_fails_report(
    axis, invalid_value
):
    coordinates = {
        "x": [0.0, 0.0],
        "y": [0.0, 0.0],
        "z": [0.5, 0.5],
    }
    coordinates[axis][1] = invalid_value
    points = cloud(
        coordinates["x"],
        coordinates["y"],
        coordinates["z"],
        [7, 7],
    )
    frame = proxy.CloudFrame(1_000_000_000, "base_link", points)
    references = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]

    report = proxy.build_proxy_report(
        [frame],
        references,
        references,
        proxy.EvaluationConfig(thresholds=permissive_thresholds()),
    )

    assert report["frames"][0]["metrics"] is None
    assert report["frames"][0]["rejection_reason"] == (
        "invalid_point_geometry"
    )
    assert report["frames"][0]["geometry"] == {
        "total_points": 2,
        "finite_xyz_points": 1,
        "non_finite_xyz_points": 1,
    }
    assert report["aggregate"]["geometry"] == report["frames"][0][
        "geometry"
    ]
    assert report["acceptance"]["checks"]["invalid_point_geometry"] == {
        "actual": 1,
        "operator": "<=",
        "threshold": 0,
        "passed": False,
    }
    assert report["verdict"] == "FAIL"
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="finite XYZ"):
        proxy.evaluate_cluster_proxy(
            points,
            proxy.TargetInBase(0.0, 0.0, 0.0),
            proxy.VehiclePrism(),
            permissive_thresholds(),
        )


def test_duplicate_stage_a_header_stamps_are_rejected():
    points = cloud([0.0], [0.0], [0.5], [7])
    frames = [
        proxy.CloudFrame(1_000_000_000, "base_link", points),
        proxy.CloudFrame(1_000_000_000, "base_link", points),
    ]
    references = [
        proxy.PoseSample(
            1_000_000_000, proxy.Pose2(1.248, 0.0, 0.0)
        )
    ]

    with pytest.raises(ValueError, match="duplicate Stage A header stamp"):
        proxy.build_proxy_report(
            frames,
            references,
            references,
            proxy.EvaluationConfig(thresholds=permissive_thresholds()),
        )


def test_reference_frames_and_quaternions_fail_closed():
    proxy._require_frame_id("map", "map", "target reference")
    with pytest.raises(RuntimeError, match="target reference.*frame_id=map"):
        proxy._require_frame_id("odom", "map", "target reference")
    with pytest.raises(RuntimeError, match="ego reference child.*frame_id=cg"):
        proxy._require_frame_id("base_link", "cg", "ego reference child")

    scale = 1.0005
    valid = SimpleNamespace(
        x=0.0,
        y=0.0,
        z=math.sin(math.pi / 4.0) * scale,
        w=math.cos(math.pi / 4.0) * scale,
    )
    assert proxy.quaternion_yaw(valid) == pytest.approx(math.pi / 2.0)

    invalid_quaternions = [
        SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0),
        SimpleNamespace(x=math.nan, y=0.0, z=0.0, w=1.0),
        SimpleNamespace(x=0.0, y=0.0, z=0.0, w=2.0),
    ]
    for quaternion in invalid_quaternions:
        with pytest.raises(ValueError, match="quaternion"):
            proxy.quaternion_yaw(quaternion)
