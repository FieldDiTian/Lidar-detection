from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "assess_stage_a_acceptance.py"
SPEC = importlib.util.spec_from_file_location("stage_a_acceptance", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
stage_a_acceptance = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stage_a_acceptance
SPEC.loader.exec_module(stage_a_acceptance)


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


def accepted_report(**normal_overrides) -> dict:
    primary = normal_report(**normal_overrides)
    return stage_a_acceptance.assess(
        {
            "stage_a_passed": True,
            # A missing/bad Stage B map must not contaminate the Stage A gate.
            "map": {"failures": ["not relevant to Stage A"]},
        },
        {
            "schema_version": 2,
            "accepted": True,
            "paper_semantics": {
                "all_verified": True,
                "pixel_collision_policy": (
                    "highest_reflectance_unique_return"
                ),
                "column_hole_fill_policy": (
                    "nearest_same_column_non_empty_arithmetic_mean"
                ),
            },
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        primary,
        [
            normal_report(f1=0.84),
            normal_report(f1=0.85),
            normal_report(f1=0.838),
            normal_report(f1=0.842),
            normal_report(f1=0.846),
        ],
        opponent_report(),
    )


def test_all_independent_evidence_passes_without_stage_b_map():
    report = accepted_report()

    assert report["accepted"] is True
    assert report["failures"] == []
    assert report["evidence_scope"]["human_labelled_ground_truth_available"] is False
    assert report["checks"]["stage_a_input_contract"]["passed"] is True
    assert report["checks"]["normal_sensor_count"]["actual"] == 3


def test_missing_or_weak_normal_metric_fails_closed():
    report = accepted_report(ppv=0.89)

    assert report["accepted"] is False
    assert report["checks"]["normal_non_ground_ppv"]["passed"] is False
    assert any("normal_non_ground_ppv" in failure for failure in report["failures"])


def test_proxy_must_not_be_presented_as_human_ground_truth():
    primary = normal_report()
    primary["method"]["is_human_labelled_ground_truth"] = True
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        {
            "schema_version": 2,
            "accepted": True,
            "paper_semantics": {
                "all_verified": True,
                "pixel_collision_policy": (
                    "highest_reflectance_unique_return"
                ),
                "column_hole_fill_policy": (
                    "nearest_same_column_non_empty_arithmetic_mean"
                ),
            },
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        primary,
        [normal_report() for _ in range(5)],
        opponent_report(),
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
        {
            "schema_version": 2,
            "accepted": True,
            "paper_semantics": {
                "all_verified": True,
                "pixel_collision_policy": (
                    "highest_reflectance_unique_return"
                ),
                "column_hole_fill_policy": (
                    "nearest_same_column_non_empty_arithmetic_mean"
                ),
            },
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        normal_report(),
        reports,
        opponent_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["sensitivity_f1_span"]["passed"] is False


def test_opponent_evidence_must_use_at_least_one_hundred_roi_points():
    opponent = opponent_report()
    opponent["configuration"]["thresholds"]["minimum_roi_points"] = 20
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        {
            "schema_version": 2,
            "accepted": True,
            "paper_semantics": {
                "all_verified": True,
                "pixel_collision_policy": (
                    "highest_reflectance_unique_return"
                ),
                "column_hole_fill_policy": (
                    "nearest_same_column_non_empty_arithmetic_mean"
                ),
            },
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        normal_report(),
        [normal_report() for _ in range(5)],
        opponent,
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
        {
            "schema_version": 2,
            "accepted": True,
            "paper_semantics": {
                "all_verified": True,
                "pixel_collision_policy": (
                    "highest_reflectance_unique_return"
                ),
                "column_hole_fill_policy": (
                    "nearest_same_column_non_empty_arithmetic_mean"
                ),
            },
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        normal_report(),
        duplicates,
        opponent_report(),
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
        {
            "schema_version": 2,
            "accepted": True,
            "paper_semantics": {
                "all_verified": True,
                "pixel_collision_policy": (
                    "highest_reflectance_unique_return"
                ),
                "column_hole_fill_policy": (
                    "nearest_same_column_non_empty_arithmetic_mean"
                ),
            },
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        normal_report(),
        [
            normal_report(variant=f"variant-{index}")
            for index in range(5)
        ],
        opponent,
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
        normal_report(),
        [
            normal_report(variant=f"variant-{index}")
            for index in range(5)
        ],
        opponent_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["replay_schema_with_strict_paper_semantics"][
            "passed"
        ]
        is False
    )
    assert report["checks"]["strict_paper_semantics_verified"]["passed"] is False
