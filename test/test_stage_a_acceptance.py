from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "assess_stage_a_acceptance.py"
SPEC = importlib.util.spec_from_file_location("stage_a_acceptance", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
stage_a_acceptance = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stage_a_acceptance
SPEC.loader.exec_module(stage_a_acceptance)


def vertical_cleanup_report(frames: int) -> dict:
    candidate_clusters = frames * 10
    reclassified_clusters = frames * 2
    return {
        "all_verified": True,
        "policy": stage_a_acceptance.VERTICAL_GROUND_CLEANUP_POLICY,
        "enabled": True,
        "minimum_vertical_span_m": 0.05,
        "diagnostic_frames": frames,
        "policy_verified_frames": frames,
        "accounting_verified_frames": frames,
        "candidate_clusters_total": candidate_clusters,
        "output_clusters_total": (
            candidate_clusters - reclassified_clusters
        ),
        "reclassified_clusters_total": reclassified_clusters,
        "reclassified_points_total": reclassified_clusters * 12,
        "activated": True,
        "failures": [],
    }


def replay_report() -> dict:
    return {
        "schema_version": 3,
        "accepted": True,
        "vertical_ground_cleanup": vertical_cleanup_report(100),
        "input_adapter": {
            "all_verified": True,
            "input_existence_probability_policy": (
                "sdk_existence_probability_minimum_uint8"
            ),
            "minimum_existence_probability_uint8": 128,
            "diagnostic_frames": 100,
            "policy_verified_frames": 100,
            "accounting_verified_frames": 100,
            "rejected_existence_probability_points_total": 3000,
            "rejection_activated": True,
        },
        "paper_semantics": {
            "all_verified": True,
            "pixel_collision_policy": (
                "highest_reflectance_unique_return"
            ),
            "column_hole_fill_policy": (
                "nearest_same_column_non_empty_arithmetic_mean"
            ),
            "ground_pair_observability_policy": (
                "minimum_3d_connecting_vector_distance"
            ),
            "minimum_ground_pair_distance_m": 0.005,
            "diagnostic_frames": 100,
            "observability_verified_frames": 100,
            "observed_ground_pairs_below_minimum_distance_total": 9000,
            "observed_ground_pair_guard_fraction_p95": 0.003,
            "observed_ground_pair_guard_fraction_maximum": 0.005,
            "ground_guard_zero_support_observed_pixels_total": 0,
        },
        "acceptance_scope": {
            "perception_quality_ground_truth_evaluated": False
        },
    }


def broad_replay_report(source: str = "/tmp/broad") -> dict:
    return {
        "schema_version": 3,
        "accepted": True,
        "source_bag": {
            "path": source,
            "storage_identifier": "mcap",
        },
        "data_flow": {
            "diagnostic_observations_deserialized": 500,
            "processed_sets": 500,
            "processing_errors": 0,
            "processing_queue_drops": 0,
            "error_diagnostic_messages": 0,
        },
        "topic_counts": {
            "all_recorded_topics": {
                "/lidar_detection/clustered_non_ground_points": 500,
                "/lidar_detection/segmentation_diagnostics": 500,
            }
        },
        "vertical_ground_cleanup": vertical_cleanup_report(500),
        "input_adapter": {
            "all_verified": True,
            "input_existence_probability_policy": (
                "sdk_existence_probability_minimum_uint8"
            ),
            "minimum_existence_probability_uint8": 128,
            "diagnostic_frames": 500,
            "policy_verified_frames": 500,
            "accounting_verified_frames": 500,
            "rejected_existence_probability_points_total": 15000,
            "rejection_activated": True,
        },
        "paper_semantics": {
            "accounting_verified_frames": 500,
            "diagnostic_frames": 500,
            "observability_verified_frames": 500,
            "ground_pair_observability_policy": (
                "minimum_3d_connecting_vector_distance"
            ),
            "minimum_ground_pair_distance_m": 0.005,
            "observed_ground_pairs_below_minimum_distance_total": 190000,
            "observed_ground_pair_guard_fraction_p95": 0.0097,
            "observed_ground_pair_guard_fraction_maximum": 0.0171,
            "ground_guard_zero_support_observed_pixels_total": 0,
        },
        "failures": [],
    }


def ground_pair_report() -> dict:
    baseline_hash = "a" * 64
    return {
        "schema_version": 2,
        "artifact_kind": "stage_a_ground_pair_observability_ab",
        "accepted": True,
        "paired_frames": 40,
        "first_stamp_ns": 100,
        "last_stamp_ns": 4000,
        "thresholds": {
            "minimum_frames": 40,
            "baseline_distance_m": 0.0,
            "guarded_distance_m": 0.005,
            "maximum_guard_p95_fraction": 0.01,
            "maximum_guard_fraction": 0.02,
            "maximum_changed_xyz_p95_fraction": 0.01,
            "maximum_changed_xyz_fraction": 0.02,
            "maximum_zero_support_pixels": 0,
        },
        "metrics": {
            "guard_fraction_p95": 0.003,
            "guard_fraction_maximum": 0.006,
            "changed_xyz_fraction_p95": 0.004,
            "changed_xyz_fraction_maximum": 0.007,
            "zero_support_pixels": 0,
            "per_sensor": {
                "front": {
                    "observed_guarded_pairs": 10,
                    "zero_support_pixels": 0,
                },
                "left": {
                    "observed_guarded_pairs": 5,
                    "zero_support_pixels": 0,
                },
                "right": {
                    "observed_guarded_pairs": 20,
                    "zero_support_pixels": 0,
                },
            },
        },
        "cloud_data_sequence_sha256": {
            "baseline": baseline_hash,
            "guarded": "b" * 64,
        },
        "zero_threshold_compatibility": {
            "accepted": True,
            "paired_frames": 40,
            "same_semantic_stamp_cohort": True,
            "bit_for_bit_cloud_data_identical": True,
            "mismatched_cloud_stamps": [],
            "cloud_data_sequence_sha256": {
                "reference": baseline_hash,
                "current": baseline_hash,
            },
            "failures": [],
        },
        "checks": {
            "zero_threshold_bit_for_bit_compatibility": True,
            "same_semantic_stamp_cohort": True,
            "minimum_paired_frames": True,
            "guard_p95_fraction": True,
            "guard_maximum_fraction": True,
            "changed_xyz_p95_fraction": True,
            "changed_xyz_maximum_fraction": True,
            "zero_support_pixels": True,
            "diagnostic_contract": True,
        },
        "failures": [],
    }


def normal_report(
    *,
    coverage: float = 0.93,
    tpr: float = 0.78,
    ppv: float = 0.92,
    f1: float = 0.84,
    source: str = "/tmp/broad",
    variant: str | None = None,
) -> dict:
    return {
        "source_bag": {
            "evaluated_messages": 100,
            "path": source,
        },
        "parameters": {
            "variant": variant if variant is not None else f"f1-{f1:.6f}"
        },
        "method": {
            "is_human_labelled_ground_truth": False,
            "uses_prediction_to_construct_reference": False,
            "ignored_prediction_fields": ["label"],
        },
        "aggregate": {
            "overall": {
                "coverage": coverage,
                "tpr": tpr,
                "ppv": ppv,
                "f1": f1,
            },
            "by_sensor": {
                "0": {"f1": 0.86},
                "1": {"f1": 0.82},
                "2": {"f1": 0.81},
            },
        },
    }


def opponent_report() -> dict:
    hard_checks = {
        name: {"passed": True}
        for name in (
            "reference_alignment_fraction",
            "usable_frames",
            "median_non_ground_coverage",
            "p90_significant_vehicle_clusters",
            "maximum_dominant_extent_x_m",
            "maximum_dominant_extent_y_m",
            "maximum_dominant_outside_fraction",
            "probable_mix_frames",
        )
    }
    return {
        "proxy_not_point_ground_truth": True,
        "inputs": {
            "stage_a_bag": "/tmp/broad",
        },
        "acceptance": {"passed": True, "checks": hard_checks},
        "aggregate": {
            "total_stage_a_frames": 100,
            "usable_frames": 51,
        },
        "configuration": {
            "thresholds": {
                "minimum_roi_points": 100,
                "maximum_probable_mix_frames": 0,
            }
        },
    }


def accepted_report(
    *,
    ground_pair: dict | None = None,
    replay: dict | None = None,
    broad_replay: dict | None = None,
    **normal_overrides,
) -> dict:
    primary = normal_report(**normal_overrides)
    return stage_a_acceptance.assess(
        {
            "stage_a_passed": True,
            # A missing/bad Stage B map must not contaminate the Stage A gate.
            "map": {"failures": ["not relevant to Stage A"]},
        },
        replay if replay is not None else replay_report(),
        (
            broad_replay
            if broad_replay is not None
            else broad_replay_report()
        ),
        primary,
        [
            normal_report(f1=0.84),
            normal_report(f1=0.85),
            normal_report(f1=0.838),
            normal_report(f1=0.842),
            normal_report(f1=0.846),
        ],
        opponent_report(),
        ground_pair if ground_pair is not None else ground_pair_report(),
    )


def test_all_independent_evidence_passes_without_stage_b_map():
    report = accepted_report()

    assert report["accepted"] is True
    assert report["failures"] == []
    assert report["evidence_scope"]["human_labelled_ground_truth_available"] is False
    assert report["checks"]["stage_a_input_contract"]["passed"] is True
    assert report["checks"]["normal_sensor_count"]["actual"] == 3
    assert (
        report["checks"][
            "ground_pair_zero_threshold_bit_for_bit_cloud_data"
        ]["passed"]
        is True
    )
    assert (
        report["checks"]["ground_pair_guard_p95_fraction"]["passed"]
        is True
    )


def test_missing_or_weak_normal_metric_fails_closed():
    report = accepted_report(ppv=0.89)

    assert report["accepted"] is False
    assert report["checks"]["normal_non_ground_ppv"]["passed"] is False
    assert any("normal_non_ground_ppv" in failure for failure in report["failures"])


def _replace_nested(report: dict, path: tuple[str, ...], value) -> None:
    cursor = report
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (("schema_version",), 1, "ground_pair_audit_schema"),
        (("artifact_kind",), "wrong", "ground_pair_audit_kind"),
        (("accepted",), False, "ground_pair_audit_accepted"),
        (("paired_frames",), 39, "ground_pair_audit_paired_frames"),
        (
            ("checks", "same_semantic_stamp_cohort"),
            False,
            "ground_pair_same_semantic_stamp_cohort",
        ),
        (
            ("thresholds", "baseline_distance_m"),
            0.001,
            "ground_pair_baseline_distance_m",
        ),
        (
            ("thresholds", "guarded_distance_m"),
            0.01,
            "ground_pair_guarded_distance_m",
        ),
        (
            ("thresholds", "maximum_guard_p95_fraction"),
            0.02,
            "ground_pair_audit_guard_p95_gate",
        ),
        (
            ("metrics", "guard_fraction_p95"),
            0.0101,
            "ground_pair_guard_p95_fraction",
        ),
        (
            ("metrics", "guard_fraction_maximum"),
            0.0201,
            "ground_pair_guard_maximum_fraction",
        ),
        (
            ("metrics", "changed_xyz_fraction_p95"),
            0.0101,
            "ground_pair_changed_xyz_p95_fraction",
        ),
        (
            ("metrics", "changed_xyz_fraction_maximum"),
            0.0201,
            "ground_pair_changed_xyz_maximum_fraction",
        ),
        (
            ("metrics", "zero_support_pixels"),
            1,
            "ground_pair_zero_support_pixels",
        ),
        (
            (
                "zero_threshold_compatibility",
                "bit_for_bit_cloud_data_identical",
            ),
            False,
            "ground_pair_zero_threshold_bit_for_bit_cloud_data",
        ),
        (
            (
                "zero_threshold_compatibility",
                "cloud_data_sequence_sha256",
                "current",
            ),
            "c" * 64,
            "ground_pair_zero_threshold_sequence_hashes_identical",
        ),
        (
            ("cloud_data_sequence_sha256", "baseline"),
            "not-a-digest",
            "ground_pair_cloud_hashes_well_formed",
        ),
    ],
)
def test_ground_pair_audit_contract_fails_closed(path, value, failed_check):
    audit = ground_pair_report()
    _replace_nested(audit, path, value)

    report = accepted_report(ground_pair=audit)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_replay_must_prove_the_same_ground_pair_policy_and_scope():
    replay = replay_report()
    replay["paper_semantics"]["minimum_ground_pair_distance_m"] = 0.01
    replay["paper_semantics"][
        "observed_ground_pair_guard_fraction_p95"
    ] = 0.011

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert report["checks"]["replay_ground_pair_distance_m"]["passed"] is False
    assert (
        report["checks"]["replay_ground_pair_guard_p95_fraction"]["passed"]
        is False
    )


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (
            ("schema_version",),
            2,
            "replay_schema_with_strict_paper_semantics",
        ),
        (
            ("input_adapter", "minimum_existence_probability_uint8"),
            127,
            "replay_input_adapter_threshold_uint8",
        ),
        (
            ("input_adapter", "minimum_existence_probability_uint8"),
            129,
            "replay_input_adapter_threshold_uint8",
        ),
        (
            ("input_adapter", "policy_verified_frames"),
            99,
            "replay_input_adapter_policy_covers_all_diagnostics",
        ),
        (
            ("input_adapter", "accounting_verified_frames"),
            99,
            "replay_input_adapter_accounting_covers_all_diagnostics",
        ),
        (
            (
                "input_adapter",
                "rejected_existence_probability_points_total",
            ),
            0,
            "replay_input_adapter_rejected_points",
        ),
        (
            ("input_adapter", "rejection_activated"),
            False,
            "replay_input_adapter_rejection_activated",
        ),
    ],
)
def test_formal_replay_input_adapter_contract_fails_closed(
    path,
    value,
    failed_check,
):
    replay = replay_report()
    _replace_nested(replay, path, value)

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_formal_replay_missing_input_adapter_field_fails_closed():
    replay = replay_report()
    del replay["input_adapter"]["input_existence_probability_policy"]

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert report["checks"]["replay_input_adapter_policy"]["passed"] is False


def test_formal_input_adapter_must_cover_paper_diagnostic_cohort():
    replay = replay_report()
    replay["input_adapter"]["diagnostic_frames"] = 99
    replay["input_adapter"]["policy_verified_frames"] = 99
    replay["input_adapter"]["accounting_verified_frames"] = 99

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert (
        report["checks"][
            "replay_input_adapter_covers_paper_diagnostic_cohort"
        ]["passed"]
        is False
    )


@pytest.mark.parametrize("report_kind", ("replay", "broad"))
@pytest.mark.parametrize(
    ("failure_kind", "failed_suffix"),
    (
        ("missing", "verified"),
        ("disabled", "enabled"),
        ("threshold", "minimum_span_m"),
        ("accounting", "accounting_frames"),
        ("cluster_accounting", "cluster_accounting"),
        ("no_trigger", "reclassified_clusters"),
    ),
)
def test_vertical_ground_cleanup_reports_fail_closed(
    report_kind,
    failure_kind,
    failed_suffix,
):
    is_broad = report_kind == "broad"
    evidence = broad_replay_report() if is_broad else replay_report()
    cleanup = evidence["vertical_ground_cleanup"]
    if failure_kind == "missing":
        del evidence["vertical_ground_cleanup"]
    elif failure_kind == "disabled":
        cleanup["enabled"] = False
    elif failure_kind == "threshold":
        cleanup["minimum_vertical_span_m"] = 0.049
    elif failure_kind == "accounting":
        cleanup["accounting_verified_frames"] -= 1
    elif failure_kind == "cluster_accounting":
        cleanup["candidate_clusters_total"] += 1
    else:
        cleanup["candidate_clusters_total"] = cleanup[
            "output_clusters_total"
        ]
        cleanup["reclassified_clusters_total"] = 0
        cleanup["reclassified_points_total"] = 0
        cleanup["activated"] = False

    report = accepted_report(
        broad_replay=evidence if is_broad else None,
        replay=evidence if not is_broad else None,
    )
    prefix = (
        "broad_replay_vertical_ground_cleanup"
        if is_broad
        else "replay_vertical_ground_cleanup"
    )

    assert report["accepted"] is False
    assert report["checks"][f"{prefix}_{failed_suffix}"]["passed"] is False


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (("accepted",), False, "broad_replay_accepted"),
        (
            ("paper_semantics", "diagnostic_frames"),
            499,
            "broad_replay_diagnostic_frames",
        ),
        (
            ("data_flow", "processed_sets"),
            499,
            "broad_replay_processed_sets",
        ),
        (
            ("paper_semantics", "minimum_ground_pair_distance_m"),
            0.01,
            "broad_replay_ground_pair_distance_m",
        ),
        (
            (
                "paper_semantics",
                "observed_ground_pair_guard_fraction_p95",
            ),
            0.0101,
            "broad_replay_ground_pair_guard_p95_fraction",
        ),
        (
            (
                "paper_semantics",
                "observed_ground_pair_guard_fraction_maximum",
            ),
            0.0201,
            "broad_replay_ground_pair_guard_maximum_fraction",
        ),
        (
            (
                "paper_semantics",
                "ground_guard_zero_support_observed_pixels_total",
            ),
            1,
            "broad_replay_ground_pair_zero_support_pixels",
        ),
        (
            ("data_flow", "processing_errors"),
            1,
            "broad_replay_processing_errors",
        ),
        (
            ("data_flow", "processing_queue_drops"),
            1,
            "broad_replay_processing_queue_drops",
        ),
        (
            ("schema_version",),
            2,
            "broad_replay_schema",
        ),
        (
            ("input_adapter", "minimum_existence_probability_uint8"),
            127,
            "broad_replay_input_adapter_threshold_uint8",
        ),
        (
            ("input_adapter", "policy_verified_frames"),
            499,
            "broad_replay_input_adapter_policy_frames",
        ),
        (
            ("input_adapter", "accounting_verified_frames"),
            499,
            "broad_replay_input_adapter_accounting_frames",
        ),
        (
            (
                "input_adapter",
                "rejected_existence_probability_points_total",
            ),
            0,
            "broad_replay_input_adapter_rejected_points",
        ),
    ],
)
def test_broad_replay_ground_pair_scope_fails_closed(
    path,
    value,
    failed_check,
):
    broad = broad_replay_report()
    _replace_nested(broad, path, value)

    report = accepted_report(broad_replay=broad)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_broad_replay_missing_input_adapter_field_fails_closed():
    broad = broad_replay_report()
    del broad["input_adapter"]["accounting_verified_frames"]

    report = accepted_report(broad_replay=broad)

    assert report["accepted"] is False
    assert (
        report["checks"]["broad_replay_input_adapter_accounting_frames"][
            "passed"
        ]
        is False
    )


def test_quality_proxies_must_match_the_broad_replay_source():
    report = accepted_report(
        broad_replay=broad_replay_report("/tmp/a-different-broad-bag")
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["normal_primary_matches_broad_replay_source"][
            "passed"
        ]
        is False
    )
    assert (
        report["checks"]["opponent_matches_broad_replay_source"]["passed"]
        is False
    )


def test_proxy_must_not_be_presented_as_human_ground_truth():
    primary = normal_report()
    primary["method"]["is_human_labelled_ground_truth"] = True
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        primary,
        [normal_report() for _ in range(5)],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["normal_reference_not_human_ground_truth"]["passed"]
        is False
    )


def test_sensitivity_instability_is_rejected():
    reports = [normal_report(f1=value) for value in (0.81, 0.82, 0.83, 0.84, 0.85)]
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        reports,
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["sensitivity_f1_span"]["passed"] is False


def test_opponent_evidence_must_use_at_least_one_hundred_roi_points():
    opponent = opponent_report()
    opponent["configuration"]["thresholds"]["minimum_roi_points"] = 20
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        [normal_report() for _ in range(5)],
        opponent,
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["opponent_minimum_roi_points"]["passed"] is False


def test_sensitivity_reports_must_have_unique_parameters_and_same_bag():
    duplicates = [
        normal_report(variant="same"),
        normal_report(variant="same"),
        normal_report(variant="same"),
        normal_report(variant="same"),
        normal_report(variant="same", source="/tmp/different"),
    ]
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        duplicates,
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["normal_sensitivity_unique_parameter_sets"]["passed"]
        is False
    )
    assert (
        report["checks"]["normal_sensitivity_same_source_bag"]["passed"]
        is False
    )


def test_opponent_report_must_expose_every_hard_check():
    opponent = opponent_report()
    del opponent["acceptance"]["checks"]["maximum_dominant_extent_x_m"]
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        [
            normal_report(variant=f"variant-{index}")
            for index in range(5)
        ],
        opponent,
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["opponent_required_hard_checks_present"]["passed"]
        is False
    )


def test_old_replay_without_strict_paper_semantics_cannot_be_reused():
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        {
            "schema_version": 1,
            "accepted": True,
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        broad_replay_report(),
        normal_report(),
        [
            normal_report(variant=f"variant-{index}")
            for index in range(5)
        ],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["replay_schema_with_strict_paper_semantics"][
            "passed"
        ]
        is False
    )
    assert report["checks"]["strict_paper_semantics_verified"]["passed"] is False


def test_cli_requires_and_hashes_ground_pair_evidence(tmp_path, capsys):
    parser = stage_a_acceptance.argument_parser()
    required_destinations = {
        action.dest
        for action in parser._actions
        if action.required
    }
    assert {"broad_replay", "ground_pair_audit"} <= required_destinations

    reports = {
        "assumptions": {"stage_a_passed": True},
        "replay": replay_report(),
        "broad-replay": broad_replay_report(),
        "normal-primary": normal_report(variant="primary"),
        "opponent": opponent_report(),
        "ground-pair-audit": ground_pair_report(),
    }
    paths = {}
    for name, report in reports.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        paths[name] = path

    sensitivity_paths = []
    for index, f1 in enumerate((0.84, 0.85, 0.838, 0.842, 0.846)):
        path = tmp_path / f"sensitivity-{index}.json"
        path.write_text(
            json.dumps(normal_report(f1=f1, variant=f"variant-{index}"))
            + "\n",
            encoding="utf-8",
        )
        sensitivity_paths.append(path)

    output = tmp_path / "acceptance.json"
    arguments = [
        "--assumptions",
        str(paths["assumptions"]),
        "--replay",
        str(paths["replay"]),
        "--broad-replay",
        str(paths["broad-replay"]),
        "--normal-primary",
        str(paths["normal-primary"]),
        "--opponent",
        str(paths["opponent"]),
        "--ground-pair-audit",
        str(paths["ground-pair-audit"]),
        "--output",
        str(output),
    ]
    for path in sensitivity_paths:
        arguments.extend(["--normal-sensitivity", str(path)])

    assert stage_a_acceptance.main(arguments) == 0
    capsys.readouterr()
    combined = json.loads(output.read_text(encoding="utf-8"))
    for name in ("broad-replay", "ground-pair-audit"):
        evidence_input = next(
            item
            for item in combined["inputs"]
            if item["path"] == str(paths[name].resolve())
        )
        assert evidence_input["sha256"] == hashlib.sha256(
            paths[name].read_bytes()
        ).hexdigest()
