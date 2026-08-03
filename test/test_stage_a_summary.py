import importlib.util
import sys
from pathlib import Path

import pytest
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "summarize_stage_a_replay.py"
SPEC = importlib.util.spec_from_file_location("stage_a_summary", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
stage_a_summary = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stage_a_summary
SPEC.loader.exec_module(stage_a_summary)


def make_metadata(topic_counts):
    topic_types = {
        stage_a_summary.DIAGNOSTICS_TOPIC:
            "diagnostic_msgs/msg/DiagnosticArray",
        stage_a_summary.LATENCY_TOPIC: "std_msgs/msg/Float64",
    }
    return stage_a_summary.BagMetadata(
        path=Path("/tmp/finalized_acceptance_bag"),
        storage_identifier="mcap",
        duration_s=10.0,
        total_message_count=sum(topic_counts.values()),
        topic_counts=topic_counts,
        topic_types=topic_types,
    )


def make_diagnostic(
    *,
    received=100,
    synchronized=99,
    processed=99,
    queue_drops=0,
    processing_errors=0,
    max_skew_ms=0.2,
    level=0,
):
    sensor_values = {}
    for sensor in ("front", "left", "right"):
        sensor_values.update(
            {
                f"{sensor}.input_points": "1013",
                f"{sensor}.valid_points": "1000",
                f"{sensor}.zero_or_negative_depth": "2",
                f"{sensor}.non_finite_points": "1",
                (
                    f"{sensor}."
                    "rejected_existence_probability_points"
                ): "10",
                f"{sensor}.clustered_points": "399",
                f"{sensor}.ground_points": "600",
                f"{sensor}.pixel_collisions": "1",
                f"{sensor}.discarded_collision_points": "1",
                f"{sensor}.raw_slope_samples": "1000",
                (
                    f"{sensor}."
                    "observed_ground_pairs_below_minimum_distance"
                ): "1",
                (
                    f"{sensor}."
                    "ground_guard_zero_support_observed_pixels"
                ): "0",
                f"{sensor}.smoothed_slope_samples": "1000",
                f"{sensor}.ngrir_repaired_observed_pixels": "10",
                (
                    f"{sensor}."
                    "ngrir_observed_recovery_range_rejected_pixels"
                ): "2",
                (
                    f"{sensor}."
                    "ngrir_observed_recovery_no_same_label_support_pixels"
                ): "1",
                (
                    f"{sensor}."
                    "ngrir_observed_recovery_distance_rejected_pixels"
                ): "3",
                f"{sensor}.ngrir_recovered_observed_pixels": "4",
                f"{sensor}.ngrir_observed_recovery_hash_voxels": "50",
                (
                    f"{sensor}."
                    "ngrir_observed_recovery_exact_distance_checks"
                ): "12",
            }
        )
    return stage_a_summary.DiagnosticObservation(
        timestamp_ns=123,
        level=level,
        message="three-LiDAR set segmented",
        values={
            "input_existence_probability_policy": (
                stage_a_summary.INPUT_EXISTENCE_PROBABILITY_POLICY
            ),
            "minimum_existence_probability_uint8": "128",
            "pixel_collision_policy": (
                stage_a_summary.PIXEL_COLLISION_POLICY
            ),
            "column_hole_fill_policy": (
                stage_a_summary.COLUMN_HOLE_FILL_POLICY
            ),
            "ground_pair_observability_policy": (
                stage_a_summary.GROUND_PAIR_OBSERVABILITY_POLICY
            ),
            "minimum_ground_pair_distance_m": "0.005000",
            "ngrir_observed_recovery_policy": (
                stage_a_summary.NGRIR_OBSERVED_RECOVERY_POLICY
            ),
            "ngrir_observed_recovery_enabled": "true",
            "ngrir_observed_recovery_max_range_delta_m": "5.000000",
            (
                "ngrir_observed_recovery_"
                "max_same_label_3d_distance_m"
            ): "1.000000",
            "front.received_messages": str(received),
            "left.received_messages": str(received),
            "right.received_messages": str(received),
            "synchronized_sets": str(synchronized),
            "processed_sets": str(processed),
            "processing_queue_drops": str(queue_drops),
            "processing_errors": str(processing_errors),
            "maximum_processing_queue_depth": "2",
            "maximum_sync_skew_ms": str(max_skew_ms),
            "merged_vertical_ground_cleanup_policy": (
                stage_a_summary.VERTICAL_GROUND_CLEANUP_POLICY
            ),
            "merged_vertical_ground_cleanup_enabled": "true",
            "merged_minimum_vertical_span_m": "0.030000",
            "merged_maximum_ground_height_m": "0.400000",
            "merged_minimum_elevated_cluster_points": "3",
            "merged_clusters": "8",
            "merged_vertical_ground_cleanup_candidate_clusters": "10",
            "merged_vertical_ground_cleanup_reclassified_clusters": "2",
            "merged_vertical_ground_cleanup_reclassified_points": "24",
            "merged_ngrir_recovered_input_points": "12",
            (
                "merged_vertical_ground_cleanup_"
                "retained_ngrir_recovered_points"
            ): "10",
            (
                "merged_vertical_ground_cleanup_"
                "reclassified_ngrir_recovered_points"
            ): "2",
            **sensor_values,
        },
    )


def passing_topic_counts():
    return {
        stage_a_summary.DIAGNOSTICS_TOPIC: 99,
        stage_a_summary.LATENCY_TOPIC: 99,
        "/lidar_detection/segmented_points": 20,
        "/lidar_detection/non_ground_points": 20,
        "/lidar_detection/cluster_markers": 20,
    }


def test_load_metadata_extracts_counts_and_types(tmp_path):
    document = {
        "rosbag2_bagfile_information": {
            "storage_identifier": "mcap",
            "duration": {"nanoseconds": 10_000_000_000},
            "message_count": 3,
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": stage_a_summary.LATENCY_TOPIC,
                        "type": "std_msgs/msg/Float64",
                    },
                    "message_count": 3,
                }
            ],
        }
    }
    (tmp_path / "metadata.yaml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )

    metadata = stage_a_summary.load_metadata(tmp_path)

    assert metadata.storage_identifier == "mcap"
    assert metadata.duration_s == pytest.approx(10.0)
    assert metadata.topic_counts == {stage_a_summary.LATENCY_TOPIC: 3}
    assert metadata.topic_types == {
        stage_a_summary.LATENCY_TOPIC: "std_msgs/msg/Float64"
    }


def test_percentile_uses_linear_interpolation():
    assert stage_a_summary.percentile([], 0.95) is None
    assert stage_a_summary.percentile([7.0], 0.95) == 7.0
    assert stage_a_summary.percentile([0.0, 10.0], 0.95) == pytest.approx(9.5)


def test_jazzy_uint8_diagnostic_level_is_normalized():
    assert stage_a_summary._diagnostic_level(b"\x00") == 0
    assert stage_a_summary._diagnostic_level(b"\x02") == 2
    with pytest.raises(RuntimeError):
        stage_a_summary._diagnostic_level(b"")


def test_performance_and_data_flow_acceptance_is_not_quality_claim():
    metadata = make_metadata(passing_topic_counts())
    observations = stage_a_summary.BagObservations(
        latencies_ms=[20.0 + index / 10.0 for index in range(99)],
        diagnostics=[make_diagnostic()],
    )

    summary = stage_a_summary.build_summary(
        metadata, observations, stage_a_summary.Thresholds()
    )

    assert summary["accepted"] is True
    assert summary["schema_version"] == stage_a_summary.REPORT_SCHEMA_VERSION
    assert summary["failures"] == []
    assert summary["data_flow"]["sync_rate"] == pytest.approx(0.99)
    assert summary["data_flow"]["processing_rate"] == pytest.approx(1.0)
    assert summary["algorithm_latency"]["p95_ms"] < 100.0
    assert summary["input_adapter"]["all_verified"] is True
    assert (
        summary["input_adapter"]["minimum_existence_probability_uint8"]
        == 128
    )
    assert (
        summary["input_adapter"][
            "rejected_existence_probability_points_total"
        ]
        == 30
    )
    assert "not parameters published by the paper" in (
        summary["input_adapter"]["scope"]
    )
    assert summary["paper_semantics"]["all_verified"] is True
    assert summary["paper_semantics"]["pixel_collisions_total"] == 3
    recovery = summary["ngrir_observed_recovery"]
    assert recovery["all_verified"] is True
    assert recovery["policy_verified_frames"] == 1
    assert recovery["sensor_accounting_verified_frames"] == 1
    assert recovery["merge_accounting_verified_frames"] == 1
    assert recovery["recovered_observed_pixels_total"] == 12
    assert recovery["hash_voxels_total"] == 150
    assert recovery["hash_voxels_maximum"] == 50
    assert recovery["exact_distance_checks_total"] == 36
    assert recovery["exact_distance_checks_maximum"] == 12
    assert recovery["merged_recovered_input_points_total"] == 12
    assert recovery["cleanup_retained_recovered_points_total"] == 10
    assert recovery["cleanup_reclassified_recovered_points_total"] == 2
    assert recovery["activated"] is True
    assert (
        summary["checks"]["laguna_ngrir_observed_recovery"]["passed"]
        is True
    )
    assert summary["vertical_ground_cleanup"]["all_verified"] is True
    assert (
        summary["vertical_ground_cleanup"]["policy_verified_frames"]
        == 1
    )
    assert (
        summary["vertical_ground_cleanup"]["accounting_verified_frames"]
        == 1
    )
    assert (
        summary["vertical_ground_cleanup"]["candidate_clusters_total"]
        == 10
    )
    assert (
        summary["vertical_ground_cleanup"]["output_clusters_total"]
        == 8
    )
    assert (
        summary["vertical_ground_cleanup"]["reclassified_clusters_total"]
        == 2
    )
    assert summary["vertical_ground_cleanup"]["activated"] is True
    assert (
        summary["vertical_ground_cleanup"][
            "minimum_elevated_cluster_points"
        ]
        == 3
    )
    assert (
        summary["checks"]["laguna_vertical_ground_cleanup"]["passed"]
        is True
    )
    assert (
        summary["paper_semantics"][
            "ground_guard_zero_support_observed_pixels_total"
        ]
        == 0
    )
    assert (
        summary["acceptance_scope"][
            "perception_quality_ground_truth_evaluated"
        ]
        is False
    )


@pytest.mark.parametrize("threshold", ("127", "129"))
def test_input_adapter_threshold_is_fail_closed_at_uint8_boundary(threshold):
    diagnostic = make_diagnostic()
    diagnostic.values["minimum_existence_probability_uint8"] = threshold
    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["input_adapter"]["policy_verified_frames"] == 0
    assert summary["checks"]["decoded_sdk_input_adapter"]["passed"] is False
    assert summary["paper_semantics"]["all_verified"] is True


def test_input_adapter_missing_counter_fails_closed():
    diagnostic = make_diagnostic()
    del diagnostic.values["left.non_finite_points"]
    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["input_adapter"]["accounting_verified_frames"] == 0
    assert any(
        "left input-adapter accounting mismatch" in failure
        for failure in summary["input_adapter"]["failures"]
    )
    assert summary["paper_semantics"]["all_verified"] is True


def test_input_adapter_point_accounting_mismatch_fails_closed():
    diagnostic = make_diagnostic()
    diagnostic.values["right.input_points"] = "1012"
    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["input_adapter"]["accounting_verified_frames"] == 0
    assert summary["checks"]["decoded_sdk_input_adapter"]["passed"] is False
    assert summary["paper_semantics"]["all_verified"] is True


def test_input_adapter_must_reject_at_least_one_sdk_return():
    diagnostic = make_diagnostic()
    for sensor in ("front", "left", "right"):
        diagnostic.values[
            f"{sensor}.rejected_existence_probability_points"
        ] = "0"
        diagnostic.values[f"{sensor}.input_points"] = "1003"
    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["input_adapter"]["accounting_verified_frames"] == 1
    assert summary["input_adapter"]["rejection_activated"] is False
    assert summary["paper_semantics"]["all_verified"] is True


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ngrir_observed_recovery_policy", None),
        ("ngrir_observed_recovery_policy", "different_policy"),
        ("ngrir_observed_recovery_enabled", "false"),
        ("ngrir_observed_recovery_max_range_delta_m", "1.999"),
        (
            "ngrir_observed_recovery_max_same_label_3d_distance_m",
            "0.501",
        ),
    ],
)
def test_ngrir_observed_recovery_policy_fails_closed(key, value):
    diagnostic = make_diagnostic()
    if value is None:
        del diagnostic.values[key]
    else:
        diagnostic.values[key] = value

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    recovery = summary["ngrir_observed_recovery"]
    assert summary["accepted"] is False
    assert recovery["policy_verified_frames"] == 0
    assert recovery["sensor_accounting_verified_frames"] == 1
    assert recovery["merge_accounting_verified_frames"] == 1
    assert recovery["all_verified"] is False
    assert (
        summary["checks"]["laguna_ngrir_observed_recovery"]["passed"]
        is False
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("left.ngrir_repaired_observed_pixels", None),
        ("right.ngrir_repaired_observed_pixels", "11"),
        ("front.ngrir_observed_recovery_hash_voxels", "-1"),
        ("left.ngrir_observed_recovery_exact_distance_checks", None),
    ],
)
def test_ngrir_observed_recovery_sensor_accounting_fails_closed(key, value):
    diagnostic = make_diagnostic()
    if value is None:
        del diagnostic.values[key]
    else:
        diagnostic.values[key] = value

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    recovery = summary["ngrir_observed_recovery"]
    assert summary["accepted"] is False
    assert recovery["policy_verified_frames"] == 1
    assert recovery["sensor_accounting_verified_frames"] == 0
    assert recovery["merge_accounting_verified_frames"] == 0
    assert recovery["all_verified"] is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("merged_ngrir_recovered_input_points", None),
        ("merged_ngrir_recovered_input_points", "13"),
        (
            "merged_vertical_ground_cleanup_"
            "retained_ngrir_recovered_points",
            "9",
        ),
        (
            "merged_vertical_ground_cleanup_"
            "reclassified_ngrir_recovered_points",
            "-1",
        ),
    ],
)
def test_ngrir_observed_recovery_merge_accounting_fails_closed(key, value):
    diagnostic = make_diagnostic()
    if value is None:
        del diagnostic.values[key]
    else:
        diagnostic.values[key] = value

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    recovery = summary["ngrir_observed_recovery"]
    assert summary["accepted"] is False
    assert recovery["sensor_accounting_verified_frames"] == 1
    assert recovery["merge_accounting_verified_frames"] == 0
    assert recovery["all_verified"] is False


def test_ngrir_observed_recovery_must_activate_without_count_cap():
    diagnostic = make_diagnostic()
    for sensor in ("front", "left", "right"):
        diagnostic.values[f"{sensor}.ngrir_repaired_observed_pixels"] = "10"
        diagnostic.values[
            f"{sensor}.ngrir_observed_recovery_range_rejected_pixels"
        ] = "10"
        diagnostic.values[
            f"{sensor}.ngrir_observed_recovery_no_same_label_support_pixels"
        ] = "0"
        diagnostic.values[
            f"{sensor}.ngrir_observed_recovery_distance_rejected_pixels"
        ] = "0"
        diagnostic.values[
            f"{sensor}.ngrir_recovered_observed_pixels"
        ] = "0"
    diagnostic.values["merged_ngrir_recovered_input_points"] = "0"
    diagnostic.values[
        "merged_vertical_ground_cleanup_retained_ngrir_recovered_points"
    ] = "0"
    diagnostic.values[
        "merged_vertical_ground_cleanup_reclassified_ngrir_recovered_points"
    ] = "0"

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    recovery = summary["ngrir_observed_recovery"]
    assert summary["accepted"] is False
    assert recovery["policy_verified_frames"] == 1
    assert recovery["sensor_accounting_verified_frames"] == 1
    assert recovery["merge_accounting_verified_frames"] == 1
    assert recovery["recovered_observed_pixels_total"] == 0
    assert recovery["activated"] is False
    assert recovery["all_verified"] is False


@pytest.mark.parametrize(
    "failure_kind",
    (
        "missing",
        "disabled",
        "span_threshold",
        "height_threshold",
        "minimum_points",
        "accounting",
    ),
)
def test_vertical_ground_cleanup_contract_fails_closed(failure_kind):
    diagnostic = make_diagnostic()
    if failure_kind == "missing":
        del diagnostic.values["merged_vertical_ground_cleanup_policy"]
    elif failure_kind == "disabled":
        diagnostic.values["merged_vertical_ground_cleanup_policy"] = (
            "disabled"
        )
        diagnostic.values["merged_vertical_ground_cleanup_enabled"] = "false"
    elif failure_kind == "span_threshold":
        diagnostic.values["merged_minimum_vertical_span_m"] = "0.049"
    elif failure_kind == "height_threshold":
        diagnostic.values["merged_maximum_ground_height_m"] = "0.399"
    elif failure_kind == "minimum_points":
        diagnostic.values["merged_minimum_elevated_cluster_points"] = "2"
    else:
        diagnostic.values[
            "merged_vertical_ground_cleanup_candidate_clusters"
        ] = "11"

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["vertical_ground_cleanup"]["all_verified"] is False
    assert (
        summary["checks"]["laguna_vertical_ground_cleanup"]["passed"]
        is False
    )
    if failure_kind == "accounting":
        assert (
            summary["vertical_ground_cleanup"][
                "accounting_verified_frames"
            ]
            == 0
        )
    else:
        assert (
            summary["vertical_ground_cleanup"]["policy_verified_frames"]
            == 0
        )


def test_vertical_ground_cleanup_must_activate_without_count_cap():
    diagnostic = make_diagnostic()
    diagnostic.values["merged_clusters"] = "10"
    diagnostic.values[
        "merged_vertical_ground_cleanup_reclassified_clusters"
    ] = "0"
    diagnostic.values[
        "merged_vertical_ground_cleanup_reclassified_points"
    ] = "0"

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        stage_a_summary.BagObservations(
            latencies_ms=[25.0] * 99,
            diagnostics=[diagnostic],
        ),
        stage_a_summary.Thresholds(),
    )

    cleanup = summary["vertical_ground_cleanup"]
    assert summary["accepted"] is False
    assert cleanup["policy_verified_frames"] == 1
    assert cleanup["accounting_verified_frames"] == 1
    assert cleanup["reclassified_clusters_total"] == 0
    assert cleanup["activated"] is False
    assert cleanup["all_verified"] is False
    assert (
        summary["checks"]["laguna_vertical_ground_cleanup"]["passed"]
        is False
    )


def test_candidate_adapter_parameters_are_explicit_threshold_inputs():
    diagnostic = make_diagnostic()
    diagnostic.values["merged_minimum_vertical_span_m"] = "0.040000"
    diagnostic.values["merged_maximum_ground_height_m"] = "0.350000"
    diagnostic.values["merged_minimum_elevated_cluster_points"] = "4"
    diagnostic.values[
        "ngrir_observed_recovery_max_range_delta_m"
    ] = "4.000000"
    diagnostic.values[
        "ngrir_observed_recovery_max_same_label_3d_distance_m"
    ] = "0.750000"
    thresholds = stage_a_summary.Thresholds(
        expected_minimum_vertical_span_m=0.04,
        expected_maximum_ground_height_m=0.35,
        expected_minimum_elevated_cluster_points=4,
        expected_ngrir_observed_recovery_max_range_delta_m=4.0,
        expected_ngrir_observed_recovery_max_same_label_3d_distance_m=0.75,
    )

    cleanup = stage_a_summary._vertical_ground_cleanup(
        [diagnostic], thresholds
    )
    recovery = stage_a_summary._ngrir_observed_recovery(
        [diagnostic], thresholds
    )

    assert cleanup["all_verified"] is True
    assert cleanup["minimum_vertical_span_m"] == 0.04
    assert cleanup["maximum_ground_height_m"] == 0.35
    assert cleanup["minimum_elevated_cluster_points"] == 4
    assert recovery["all_verified"] is True
    assert recovery["max_range_delta_m"] == 4.0
    assert recovery["max_same_label_3d_distance_m"] == 0.75


def test_rejects_latency_loss_queue_drop_and_output_loss():
    counts = passing_topic_counts()
    counts["/lidar_detection/non_ground_points"] = 0
    observations = stage_a_summary.BagObservations(
        latencies_ms=[20.0] * 90 + [150.0] * 9,
        diagnostics=[
            make_diagnostic(
                received=100,
                synchronized=80,
                processed=70,
                queue_drops=2,
                processing_errors=1,
                max_skew_ms=1.2,
                level=2,
            )
        ],
    )

    summary = stage_a_summary.build_summary(
        make_metadata(counts),
        observations,
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    failed_checks = {
        name for name, result in summary["checks"].items()
        if not result["passed"]
    }
    assert {
        "sync_rate",
        "processing_rate",
        "recorded_non_ground_points",
        "processing_queue_drops",
        "processing_errors",
        "algorithm_latency_p95_ms",
        "maximum_sync_skew_ms",
        "error_diagnostic_messages",
    }.issubset(failed_checks)


def test_missing_complete_diagnostic_fails_closed():
    observations = stage_a_summary.BagObservations(
        latencies_ms=[25.0] * 99,
        diagnostics=[
            stage_a_summary.DiagnosticObservation(
                timestamp_ns=123,
                level=2,
                message="decoder failure",
                values={"processing_errors": "1"},
            )
        ],
    )

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        observations,
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["topic_counts"]["node_input_counters"] == {
        "front": None,
        "left": None,
        "right": None,
    }
    assert not summary["checks"]["front_input_messages"]["passed"]


def test_strict_paper_policy_or_collision_accounting_mismatch_fails_closed():
    wrong_policy = make_diagnostic()
    wrong_policy.values["pixel_collision_policy"] = "retain_every_return"
    wrong_accounting = make_diagnostic()
    wrong_accounting.values["front.discarded_collision_points"] = "0"
    observations = stage_a_summary.BagObservations(
        latencies_ms=[25.0] * 99,
        diagnostics=[wrong_policy, wrong_accounting],
    )

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        observations,
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert summary["checks"]["strict_paper_semantics"]["passed"] is False
    assert summary["paper_semantics"]["all_verified"] is False


def test_ground_pair_guard_fraction_and_zero_support_fail_closed():
    unsafe = make_diagnostic()
    unsafe.values[
        "front.observed_ground_pairs_below_minimum_distance"
    ] = "50"
    unsafe.values[
        "front.ground_guard_zero_support_observed_pixels"
    ] = "1"
    observations = stage_a_summary.BagObservations(
        latencies_ms=[25.0] * 99,
        diagnostics=[unsafe],
    )

    summary = stage_a_summary.build_summary(
        make_metadata(passing_topic_counts()),
        observations,
        stage_a_summary.Thresholds(),
    )

    assert summary["accepted"] is False
    assert (
        summary["checks"][
            "observed_ground_pair_guard_maximum_fraction"
        ]["passed"]
        is False
    )
    assert (
        summary["checks"][
            "ground_guard_zero_support_observed_pixels"
        ]["passed"]
        is False
    )


def test_threshold_zero_baseline_can_be_requested_explicitly():
    arguments = stage_a_summary.create_argument_parser().parse_args(
        [
            "/tmp/example",
            "--expected-minimum-ground-pair-distance-m",
            "0",
        ]
    )

    assert arguments.expected_minimum_ground_pair_distance_m == 0.0


@pytest.mark.parametrize("value", ("nan", "inf", "-inf"))
def test_maximum_ground_height_cli_rejects_nonfinite(value):
    with pytest.raises(SystemExit):
        stage_a_summary.create_argument_parser().parse_args(
            [
                "/tmp/example",
                "--expected-maximum-ground-height-m",
                value,
            ]
        )


@pytest.mark.parametrize("value", ("0", "-1"))
def test_minimum_elevated_cluster_points_cli_rejects_nonpositive(value):
    with pytest.raises(SystemExit):
        stage_a_summary.create_argument_parser().parse_args(
            [
                "/tmp/example",
                "--expected-minimum-elevated-cluster-points",
                value,
            ]
        )


def test_main_returns_two_for_threshold_rejection(monkeypatch, capsys):
    rejected = {
        "accepted": False,
        "failures": ["deliberate test rejection"],
    }
    monkeypatch.setattr(
        stage_a_summary,
        "summarize_bag",
        lambda _bag, _thresholds: rejected,
    )

    assert stage_a_summary.main(["/tmp/example"]) == 2
    assert '"accepted": false' in capsys.readouterr().out


def test_main_returns_one_for_invalid_bag(monkeypatch, capsys):
    def fail(_bag, _thresholds):
        raise ValueError("metadata missing")

    monkeypatch.setattr(stage_a_summary, "summarize_bag", fail)

    assert stage_a_summary.main(["/tmp/missing"]) == 1
    assert "metadata missing" in capsys.readouterr().err
