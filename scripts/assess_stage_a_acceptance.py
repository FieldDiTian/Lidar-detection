#!/usr/bin/env python3
"""Combine the independent Stage A acceptance evidence.

This script deliberately keeps three different claims separate:

* the Laguna input/extrinsic contract;
* real-replay data flow and latency;
* two automated quality proxies.

Neither quality proxy is manually labelled ground truth.  Exit status 0 means
that every frozen engineering gate below passed, 2 means that assessment
completed with one or more rejected gates, and 1 means an input/report error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class Thresholds:
    """Frozen Laguna Stage A engineering gates.

    The paper does not publish the normal/PCA/KNN thresholds needed to
    reproduce its reference labels.  These values therefore establish a
    conservative, explicit Laguna adaptation; they are not claimed as paper
    metrics or human-ground-truth accuracy.
    """

    minimum_normal_frames: int = 20
    minimum_normal_coverage: float = 0.90
    minimum_non_ground_tpr: float = 0.75
    minimum_non_ground_ppv: float = 0.90
    minimum_non_ground_f1: float = 0.80
    minimum_sensor_non_ground_f1: float = 0.80
    minimum_sensitivity_reports: int = 5
    maximum_sensitivity_f1_span: float = 0.03
    minimum_opponent_frames: int = 50
    minimum_opponent_usable_frames: int = 10
    minimum_opponent_roi_points: int = 100


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_report(path: Path) -> dict[str, Any]:
    """Load one JSON object report from ``path``."""

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON report {path}: {error}") from error
    if not isinstance(report, dict):
        raise ValueError(f"JSON report {path} must contain an object")
    return report


def _stage_a_assumption_verdict(report: dict[str, Any]) -> bool:
    if isinstance(report.get("stage_a_passed"), bool):
        return bool(report["stage_a_passed"])
    stage_a = report.get("stage_a")
    if isinstance(stage_a, dict) and isinstance(stage_a.get("passed"), bool):
        return bool(stage_a["passed"])
    # Backward compatibility with schema 1, where the map was incorrectly
    # included in the global verdict.  New reports must expose stage_a_passed.
    return bool(report.get("passed"))


def _normal_metrics(report: dict[str, Any]) -> tuple[dict[str, Any], int]:
    aggregate = report.get("aggregate")
    if not isinstance(aggregate, dict):
        return {}, 0
    overall = aggregate.get("overall")
    source_bag = report.get("source_bag")
    if not isinstance(overall, dict) or not isinstance(source_bag, dict):
        return {}, 0
    frames = source_bag.get("evaluated_messages")
    return overall, int(frames) if isinstance(frames, int) else 0


def _minimum_sensor_f1(report: dict[str, Any]) -> tuple[float | None, int]:
    by_sensor = report.get("aggregate", {}).get("by_sensor", {})
    if not isinstance(by_sensor, dict):
        return None, 0
    values = []
    for metrics in by_sensor.values():
        if isinstance(metrics, dict):
            value = _finite_number(metrics.get("f1"))
            if value is not None:
                values.append(value)
    return (min(values), len(values)) if values else (None, 0)


def assess(
    assumptions: dict[str, Any],
    replay: dict[str, Any],
    normal_primary: dict[str, Any],
    normal_sensitivity: Sequence[dict[str, Any]],
    opponent: dict[str, Any],
    thresholds: Thresholds = Thresholds(),
) -> dict[str, Any]:
    """Build one fail-closed Stage A verdict from precomputed reports."""
    checks: dict[str, dict[str, Any]] = {}

    def exact(name: str, actual: Any, expected: Any) -> None:
        checks[name] = {
            "actual": actual,
            "operator": "==",
            "threshold": expected,
            "passed": actual == expected,
        }

    def at_least(name: str, actual: Any, threshold: float) -> None:
        numeric = _finite_number(actual)
        checks[name] = {
            "actual": actual,
            "operator": ">=",
            "threshold": threshold,
            "passed": numeric is not None and numeric >= threshold,
        }

    def at_most(name: str, actual: Any, threshold: float) -> None:
        numeric = _finite_number(actual)
        checks[name] = {
            "actual": actual,
            "operator": "<=",
            "threshold": threshold,
            "passed": numeric is not None and numeric <= threshold,
        }

    exact(
        "stage_a_input_contract",
        _stage_a_assumption_verdict(assumptions),
        True,
    )
    exact("real_replay_performance_and_data_flow", replay.get("accepted"), True)
    exact("replay_schema_with_strict_paper_semantics", replay.get("schema_version"), 2)
    exact(
        "strict_paper_semantics_verified",
        replay.get("paper_semantics", {}).get("all_verified"),
        True,
    )
    exact(
        "unique_highest_reflectance_collision_policy",
        replay.get("paper_semantics", {}).get("pixel_collision_policy"),
        "highest_reflectance_unique_return",
    )
    exact(
        "same_column_arithmetic_mean_hole_policy",
        replay.get("paper_semantics", {}).get("column_hole_fill_policy"),
        "nearest_same_column_non_empty_arithmetic_mean",
    )
    exact(
        "replay_does_not_claim_quality_ground_truth",
        replay.get("acceptance_scope", {}).get(
            "perception_quality_ground_truth_evaluated"
        ),
        False,
    )

    method = normal_primary.get("method", {})
    exact(
        "normal_reference_not_human_ground_truth",
        method.get("is_human_labelled_ground_truth")
        if isinstance(method, dict)
        else None,
        False,
    )
    exact(
        "normal_reference_independent_of_prediction",
        method.get("uses_prediction_to_construct_reference")
        if isinstance(method, dict)
        else None,
        False,
    )
    ignored = method.get("ignored_prediction_fields", []) if isinstance(
        method, dict
    ) else []
    exact("normal_reference_ignores_cluster_label", "label" in ignored, True)

    overall, normal_frames = _normal_metrics(normal_primary)
    sensor_f1, sensor_count = _minimum_sensor_f1(normal_primary)
    at_least(
        "normal_evaluated_frames",
        normal_frames,
        thresholds.minimum_normal_frames,
    )
    at_least(
        "normal_reference_coverage",
        overall.get("coverage"),
        thresholds.minimum_normal_coverage,
    )
    at_least(
        "normal_non_ground_tpr",
        overall.get("tpr"),
        thresholds.minimum_non_ground_tpr,
    )
    at_least(
        "normal_non_ground_ppv",
        overall.get("ppv"),
        thresholds.minimum_non_ground_ppv,
    )
    at_least(
        "normal_non_ground_f1",
        overall.get("f1"),
        thresholds.minimum_non_ground_f1,
    )
    exact("normal_sensor_count", sensor_count, 3)
    at_least(
        "normal_minimum_sensor_f1",
        sensor_f1,
        thresholds.minimum_sensor_non_ground_f1,
    )

    at_least(
        "normal_sensitivity_report_count",
        len(normal_sensitivity),
        thresholds.minimum_sensitivity_reports,
    )
    sensitivity_f1: list[float] = []
    sensitivity_frames: list[int] = []
    sensitivity_sources: list[Any] = []
    sensitivity_parameter_sets: list[str] = []
    sensitivity_worst: dict[str, float | None] = {
        "coverage": None,
        "tpr": None,
        "ppv": None,
        "f1": None,
        "sensor_f1": None,
    }
    for report in normal_sensitivity:
        metrics, frames = _normal_metrics(report)
        sensitivity_frames.append(frames)
        source_bag = report.get("source_bag", {})
        sensitivity_sources.append(
            source_bag.get("path") if isinstance(source_bag, dict) else None
        )
        parameters = report.get("parameters")
        if isinstance(parameters, dict):
            sensitivity_parameter_sets.append(
                json.dumps(parameters, sort_keys=True, separators=(",", ":"))
            )
        minimum_sensor, _ = _minimum_sensor_f1(report)
        for key in ("coverage", "tpr", "ppv", "f1"):
            value = _finite_number(metrics.get(key))
            if value is not None:
                current = sensitivity_worst[key]
                sensitivity_worst[key] = (
                    value if current is None else min(current, value)
                )
        if minimum_sensor is not None:
            current = sensitivity_worst["sensor_f1"]
            sensitivity_worst["sensor_f1"] = (
                minimum_sensor
                if current is None
                else min(current, minimum_sensor)
            )
        f1 = _finite_number(metrics.get("f1"))
        if f1 is not None:
            sensitivity_f1.append(f1)

    primary_source = normal_primary.get("source_bag", {})
    primary_source_path = (
        primary_source.get("path") if isinstance(primary_source, dict) else None
    )
    exact(
        "normal_sensitivity_same_source_bag",
        bool(normal_sensitivity)
        and primary_source_path is not None
        and all(path == primary_source_path for path in sensitivity_sources),
        True,
    )
    exact(
        "normal_sensitivity_unique_parameter_sets",
        len(set(sensitivity_parameter_sets)),
        len(normal_sensitivity),
    )
    at_least(
        "normal_sensitivity_minimum_frames",
        min(sensitivity_frames) if sensitivity_frames else None,
        thresholds.minimum_normal_frames,
    )
    at_least(
        "sensitivity_worst_coverage",
        sensitivity_worst["coverage"],
        thresholds.minimum_normal_coverage,
    )
    at_least(
        "sensitivity_worst_tpr",
        sensitivity_worst["tpr"],
        thresholds.minimum_non_ground_tpr,
    )
    at_least(
        "sensitivity_worst_ppv",
        sensitivity_worst["ppv"],
        thresholds.minimum_non_ground_ppv,
    )
    at_least(
        "sensitivity_worst_f1",
        sensitivity_worst["f1"],
        thresholds.minimum_non_ground_f1,
    )
    at_least(
        "sensitivity_worst_sensor_f1",
        sensitivity_worst["sensor_f1"],
        thresholds.minimum_sensor_non_ground_f1,
    )
    f1_span = (
        max(sensitivity_f1) - min(sensitivity_f1)
        if len(sensitivity_f1) == len(normal_sensitivity)
        and sensitivity_f1
        else None
    )
    at_most(
        "sensitivity_f1_span",
        f1_span,
        thresholds.maximum_sensitivity_f1_span,
    )

    exact(
        "opponent_pose_proxy_not_point_ground_truth",
        opponent.get("proxy_not_point_ground_truth"),
        True,
    )
    exact(
        "opponent_paper_aligned_acceptance",
        opponent.get("acceptance", {}).get("passed"),
        True,
    )
    opponent_acceptance = opponent.get("acceptance", {})
    opponent_checks = (
        opponent_acceptance.get("checks", {})
        if isinstance(opponent_acceptance, dict)
        else {}
    )
    required_opponent_checks = {
        "reference_alignment_fraction",
        "usable_frames",
        "median_non_ground_coverage",
        "p90_significant_vehicle_clusters",
        "maximum_dominant_extent_x_m",
        "maximum_dominant_extent_y_m",
        "maximum_dominant_outside_fraction",
        "probable_mix_frames",
    }
    exact(
        "opponent_required_hard_checks_present",
        sorted(
            name
            for name in required_opponent_checks
            if isinstance(opponent_checks.get(name), dict)
            and opponent_checks[name].get("passed") is True
        ),
        sorted(required_opponent_checks),
    )
    opponent_aggregate = opponent.get("aggregate", {})
    opponent_thresholds = opponent.get("configuration", {}).get(
        "thresholds", {}
    )
    at_least(
        "opponent_total_stage_a_frames",
        opponent_aggregate.get("total_stage_a_frames"),
        thresholds.minimum_opponent_frames,
    )
    at_least(
        "opponent_usable_frames",
        opponent_aggregate.get("usable_frames"),
        thresholds.minimum_opponent_usable_frames,
    )
    at_least(
        "opponent_minimum_roi_points",
        opponent_thresholds.get("minimum_roi_points"),
        thresholds.minimum_opponent_roi_points,
    )
    exact(
        "opponent_maximum_probable_mix_frames",
        opponent_thresholds.get("maximum_probable_mix_frames"),
        0,
    )

    failures = [
        (
            f"{name}: expected {check['operator']} {check['threshold']}, "
            f"observed {check['actual']}"
        )
        for name, check in checks.items()
        if not check["passed"]
    ]
    return {
        "schema_version": 2,
        "stage": "A - Point Cloud Segmentation",
        "accepted": not failures,
        "evidence_scope": {
            "human_labelled_ground_truth_available": False,
            "normal_knn_is_automated_geometric_proxy": True,
            "opponent_pose_is_transponder_derived_proxy": True,
            "map_required_for_stage_a": False,
        },
        "thresholds": asdict(thresholds),
        "checks": checks,
        "normal_sensitivity_summary": {
            "worst_metrics": sensitivity_worst,
            "f1_minimum": min(sensitivity_f1) if sensitivity_f1 else None,
            "f1_maximum": max(sensitivity_f1) if sensitivity_f1 else None,
            "f1_span": f1_span,
        },
        "failures": failures,
    }


def argument_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Combine fail-closed Stage A Laguna acceptance reports."
    )
    parser.add_argument("--assumptions", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--normal-primary", type=Path, required=True)
    parser.add_argument(
        "--normal-sensitivity",
        type=Path,
        action="append",
        default=[],
        help="repeat for every frozen normal/PCA/KNN sensitivity report",
    )
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser


def _report_paths(arguments: argparse.Namespace) -> Iterable[Path]:
    yield arguments.assumptions
    yield arguments.replay
    yield arguments.normal_primary
    yield from arguments.normal_sensitivity
    yield arguments.opponent


def main(argv: Sequence[str] | None = None) -> int:
    """Run the combined assessment and return its documented exit code."""

    arguments = argument_parser().parse_args(argv)
    try:
        paths = list(_report_paths(arguments))
        loaded = {path: load_report(path) for path in paths}
        result = assess(
            loaded[arguments.assumptions],
            loaded[arguments.replay],
            loaded[arguments.normal_primary],
            [loaded[path] for path in arguments.normal_sensitivity],
            loaded[arguments.opponent],
        )
        result["inputs"] = [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in paths
        ]
        rendered = json.dumps(result, indent=2, sort_keys=True)
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if result["accepted"] else 2
    except (OSError, TypeError, ValueError) as error:
        print(f"Stage A acceptance error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
