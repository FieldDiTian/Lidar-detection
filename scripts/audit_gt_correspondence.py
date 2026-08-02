#!/usr/bin/env python3
"""Audit target/ego correspondence from an information MCAP offline.

This tool is deliberately outside the online perception path.  It reads the
transponder-derived target reference and ego odometry only after recording;
ground truth is never consumed by vehicle detection or tracking.  The report
answers a narrow correspondence question: at each target semantic timestamp,
is the selected target in front of or behind the ego vehicle?

The existing Stage-A reference reader and coordinate transform are reused so
topic selection, source/id filtering, quaternion handling, and map-to-ego
conventions remain consistent with the project evaluators.  Both reference
poses are treated as their recorded anchors (CG offset is explicitly zero).

Classification is fail-closed.  A sample is ambiguous when ego interpolation
fails, the target lies outside the configured range/lateral audit window, or
the longitudinal separation is inside the deadband.  Front/rear runs shorter
than the configured persistence are also reclassified as ambiguous.  Scores
are fractions of target semantic samples after that persistence filter.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from evaluate_stage_a_opponent_proxy import (
    EGO_ODOM_TOPIC,
    SOURCE_TRANSPONDER,
    TARGET_TOPIC,
    PoseSample,
    _deduplicate_samples,
    interpolate_pose,
    read_truth_samples,
    target_pose_in_base,
)


FRONT = "front"
REAR = "rear"
AMBIGUOUS = "ambiguous"
CLASSIFICATIONS = (FRONT, REAR, AMBIGUOUS)

# ``read_truth_samples`` adds a two-second read margin.  Keep the default end
# below signed int64 maximum even though Python integers themselves do not
# overflow.
FULL_READ_END_NS = (1 << 63) - 1 - 2_000_000_000


@dataclass(frozen=True)
class CorrespondenceConfig:
    """Offline correspondence thresholds."""

    maximum_range_m: float = 100.0
    maximum_absolute_lateral_m: float = 15.0
    x_deadband_m: float = 5.0
    minimum_persistence_s: float = 1.0
    continuity_gap_s: float = 0.5
    reference_max_bracket_gap_s: float = 0.25

    def __post_init__(self) -> None:
        positive = {
            "maximum_range_m": self.maximum_range_m,
            "maximum_absolute_lateral_m": (
                self.maximum_absolute_lateral_m
            ),
            "x_deadband_m": self.x_deadband_m,
            "minimum_persistence_s": self.minimum_persistence_s,
            "continuity_gap_s": self.continuity_gap_s,
            "reference_max_bracket_gap_s": (
                self.reference_max_bracket_gap_s
            ),
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class Observation:
    """One target semantic stamp before the persistence filter."""

    stamp_ns: int
    raw_classification: str
    reason: str
    x_m: float | None
    y_m: float | None
    range_m: float | None
    ego_bracket_gap_s: float | None


@dataclass(frozen=True)
class ClassifiedObservation:
    """One observation after the persistence filter."""

    observation: Observation
    classification: str
    persistence_reason: str | None


def _interpolate_ordered_pose(
    ordered: Sequence[PoseSample],
    stamps: Sequence[int],
    stamp_ns: int,
    maximum_bracket_gap_s: float,
) -> Any:
    """Reuse Stage-A interpolation without repeatedly sorting all samples."""

    if len(ordered) != len(stamps):
        raise ValueError("ordered samples and stamps differ in length")
    if not ordered:
        return interpolate_pose([], stamp_ns, maximum_bracket_gap_s)

    index = bisect.bisect_left(stamps, int(stamp_ns))
    if index < len(ordered) and ordered[index].stamp_ns == stamp_ns:
        local = ordered[index : index + 1]
    elif index == 0:
        local = ordered[:1]
    elif index == len(ordered):
        local = ordered[-1:]
    else:
        local = ordered[index - 1 : index + 1]
    return interpolate_pose(local, stamp_ns, maximum_bracket_gap_s)


def build_observations(
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    config: CorrespondenceConfig,
) -> list[Observation]:
    """Align ego pose at every target semantic stamp and classify geometry."""

    targets = _deduplicate_samples(target_samples)
    egos = _deduplicate_samples(ego_samples)
    ego_stamps = [sample.stamp_ns for sample in egos]
    observations: list[Observation] = []

    for target in targets:
        ego_interpolation = _interpolate_ordered_pose(
            egos,
            ego_stamps,
            target.stamp_ns,
            config.reference_max_bracket_gap_s,
        )
        if ego_interpolation.pose is None:
            observations.append(
                Observation(
                    stamp_ns=target.stamp_ns,
                    raw_classification=AMBIGUOUS,
                    reason=f"ego_{ego_interpolation.reason}",
                    x_m=None,
                    y_m=None,
                    range_m=None,
                    ego_bracket_gap_s=(
                        ego_interpolation.bracket_gap_s
                    ),
                )
            )
            continue

        # This is an anchor-to-anchor ordering audit.  Deliberately do not use
        # the Stage-A vehicle-prism CG/rear-axle correction here.
        relative = target_pose_in_base(
            ego_interpolation.pose,
            target.pose,
            cg_offset_x_m=0.0,
        )
        target_range = math.hypot(relative.x, relative.y)
        finite = all(
            math.isfinite(value)
            for value in (relative.x, relative.y, target_range)
        )
        if not finite:
            classification = AMBIGUOUS
            reason = "non_finite_relative_pose"
        elif target_range > config.maximum_range_m:
            classification = AMBIGUOUS
            reason = "outside_range"
        elif abs(relative.y) > config.maximum_absolute_lateral_m:
            classification = AMBIGUOUS
            reason = "outside_lateral_window"
        elif relative.x > config.x_deadband_m:
            classification = FRONT
            reason = FRONT
        elif relative.x < -config.x_deadband_m:
            classification = REAR
            reason = REAR
        else:
            classification = AMBIGUOUS
            reason = "inside_x_deadband"

        observations.append(
            Observation(
                stamp_ns=target.stamp_ns,
                raw_classification=classification,
                reason=reason,
                x_m=relative.x if finite else None,
                y_m=relative.y if finite else None,
                range_m=target_range if finite else None,
                ego_bracket_gap_s=ego_interpolation.bracket_gap_s,
            )
        )

    return observations


def _split_runs(
    items: Sequence[Any],
    label_getter: Any,
    stamp_getter: Any,
    continuity_gap_s: float,
) -> list[list[Any]]:
    """Split label runs and never bridge a reference-data time gap."""

    if not items:
        return []
    maximum_gap_ns = int(round(continuity_gap_s * 1.0e9))
    runs: list[list[Any]] = [[items[0]]]
    for item in items[1:]:
        previous = runs[-1][-1]
        gap_ns = int(stamp_getter(item)) - int(stamp_getter(previous))
        if (
            label_getter(item) != label_getter(previous)
            or gap_ns < 0
            or gap_ns > maximum_gap_ns
        ):
            runs.append([item])
        else:
            runs[-1].append(item)
    return runs


def apply_persistence(
    observations: Sequence[Observation],
    config: CorrespondenceConfig,
) -> tuple[list[ClassifiedObservation], dict[str, int]]:
    """Require continuous front/rear evidence for the configured duration."""

    ordered = sorted(observations, key=lambda item: item.stamp_ns)
    raw_runs = _split_runs(
        ordered,
        lambda item: item.raw_classification,
        lambda item: item.stamp_ns,
        config.continuity_gap_s,
    )
    minimum_ns = int(round(config.minimum_persistence_s * 1.0e9))
    labeled: list[ClassifiedObservation] = []
    short_run_count = 0
    reclassified_sample_count = 0

    for run in raw_runs:
        raw_label = run[0].raw_classification
        duration_ns = run[-1].stamp_ns - run[0].stamp_ns
        short_directional_run = (
            raw_label in (FRONT, REAR) and duration_ns < minimum_ns
        )
        if short_directional_run:
            short_run_count += 1
            reclassified_sample_count += len(run)
        final_label = AMBIGUOUS if short_directional_run else raw_label
        persistence_reason = (
            "below_minimum_persistence"
            if short_directional_run
            else None
        )
        labeled.extend(
            ClassifiedObservation(
                observation=item,
                classification=final_label,
                persistence_reason=persistence_reason,
            )
            for item in run
        )

    return labeled, {
        "short_directional_run_count": short_run_count,
        "reclassified_sample_count": reclassified_sample_count,
    }


def _complete_counts(values: Sequence[str]) -> dict[str, int]:
    counts = Counter(values)
    return {label: int(counts[label]) for label in CLASSIFICATIONS}


def _scores(counts: dict[str, int]) -> dict[str, float]:
    denominator = sum(counts.values())
    if denominator <= 0:
        raise ValueError("cannot score an empty correspondence audit")
    return {
        label: counts[label] / denominator for label in CLASSIFICATIONS
    }


def _interval_report(
    run: Sequence[ClassifiedObservation],
    audit_start_ns: int,
) -> dict[str, Any]:
    first = run[0]
    last = run[-1]
    observations = [item.observation for item in run]
    raw_counts = _complete_counts(
        [item.raw_classification for item in observations]
    )
    reasons = Counter(item.reason for item in observations)
    persistence_reasons = Counter(
        item.persistence_reason
        for item in run
        if item.persistence_reason is not None
    )
    classification = first.classification
    role = {
        FRONT: "ego_follows_target",
        REAR: "target_follows_ego",
        AMBIGUOUS: "undetermined",
    }[classification]
    return {
        "classification": classification,
        "role": role,
        "start_stamp_ns": int(first.observation.stamp_ns),
        "end_stamp_ns": int(last.observation.stamp_ns),
        "start_offset_s": (
            first.observation.stamp_ns - audit_start_ns
        )
        / 1.0e9,
        "end_offset_s": (
            last.observation.stamp_ns - audit_start_ns
        )
        / 1.0e9,
        "duration_s": (
            last.observation.stamp_ns - first.observation.stamp_ns
        )
        / 1.0e9,
        "sample_count": len(run),
        "aligned_sample_count": sum(
            item.x_m is not None for item in observations
        ),
        "raw_classification_counts": raw_counts,
        "reason_counts": dict(sorted(reasons.items())),
        "persistence_reason_counts": dict(
            sorted(persistence_reasons.items())
        ),
    }


def build_correspondence_report(
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    config: CorrespondenceConfig,
    *,
    target_id: int = 10,
    information_mcap: str = "",
) -> dict[str, Any]:
    """Build a JSON-compatible correspondence report from pose samples."""

    if target_id < 0:
        raise ValueError("target_id must be non-negative")
    targets = _deduplicate_samples(target_samples)
    egos = _deduplicate_samples(ego_samples)
    if not targets:
        raise RuntimeError("no target semantic samples to audit")

    observations = build_observations(targets, egos, config)
    classified, persistence = apply_persistence(observations, config)
    final_counts = _complete_counts(
        [item.classification for item in classified]
    )
    raw_counts = _complete_counts(
        [item.raw_classification for item in observations]
    )
    final_runs = _split_runs(
        classified,
        lambda item: item.classification,
        lambda item: item.observation.stamp_ns,
        config.continuity_gap_s,
    )
    intervals = [
        _interval_report(run, targets[0].stamp_ns) for run in final_runs
    ]
    aligned_count = sum(item.x_m is not None for item in observations)
    reason_counts = Counter(item.reason for item in observations)

    return {
        "schema_version": 1,
        "audit_type": "offline_gt_correspondence",
        "scope": {
            "offline_only": True,
            "ground_truth_enters_online_detection_or_tracking": False,
            "statement": (
                "Transponder-derived GT is read only from a recorded "
                "information MCAP for offline audit; it is not an online "
                "detector or tracker input."
            ),
        },
        "input": {
            "information_mcap": information_mcap,
            "target_topic": TARGET_TOPIC,
            "ego_topic": EGO_ODOM_TOPIC,
            "target_source": SOURCE_TRANSPONDER,
            "target_id": int(target_id),
        },
        "configuration": {
            **asdict(config),
            "pose_anchor_offset_x_m": 0.0,
        },
        "semantic_time_contract": {
            "alignment_stamp": "message_header_stamp",
            "mcap_log_time_used_for_pose_alignment": False,
            "ego_interpolation": (
                "linear_xy_shortest_arc_yaw_no_extrapolation"
            ),
        },
        "classification_semantics": {
            FRONT: (
                "selected target is ahead of ego; ego follows target"
            ),
            REAR: (
                "selected target is behind ego; target follows ego"
            ),
            AMBIGUOUS: (
                "unaligned, outside audit window, inside x deadband, "
                "or below persistence"
            ),
        },
        "score_basis": (
            "fraction_of_target_semantic_samples_after_persistence"
        ),
        "scores": _scores(final_counts),
        "sample_counts": final_counts,
        "raw_scores_before_persistence": _scores(raw_counts),
        "raw_sample_counts_before_persistence": raw_counts,
        "reference_samples": {
            "target": len(targets),
            "ego_odom": len(egos),
            "first_target_stamp_ns": int(targets[0].stamp_ns),
            "last_target_stamp_ns": int(targets[-1].stamp_ns),
        },
        "alignment": {
            "aligned_samples": aligned_count,
            "unaligned_samples": len(observations) - aligned_count,
            "aligned_fraction": aligned_count / len(observations),
        },
        "observation_reason_counts": dict(sorted(reason_counts.items())),
        "persistence": persistence,
        "interval_counts": _complete_counts(
            [interval["classification"] for interval in intervals]
        ),
        "continuous_intervals": intervals,
    }


def audit_information_mcap(
    information_mcap: Path,
    config: CorrespondenceConfig,
    *,
    target_id: int = 10,
    start_stamp_ns: int | None = None,
    end_stamp_ns: int | None = None,
) -> dict[str, Any]:
    """Read an information MCAP and build the offline report."""

    if target_id < 0:
        raise ValueError("target_id must be non-negative")
    if start_stamp_ns is not None and start_stamp_ns < 0:
        raise ValueError("start_stamp_ns must be non-negative")
    if end_stamp_ns is not None and end_stamp_ns < 0:
        raise ValueError("end_stamp_ns must be non-negative")
    if (
        start_stamp_ns is not None
        and end_stamp_ns is not None
        and start_stamp_ns > end_stamp_ns
    ):
        raise ValueError("start_stamp_ns must not exceed end_stamp_ns")

    resolved = information_mcap.resolve()
    read_start_ns = 0 if start_stamp_ns is None else start_stamp_ns
    read_end_ns = (
        FULL_READ_END_NS if end_stamp_ns is None else end_stamp_ns
    )
    target_samples, ego_samples = read_truth_samples(
        resolved,
        read_start_ns,
        read_end_ns,
        target_id,
    )
    target_samples = [
        sample
        for sample in target_samples
        if (start_stamp_ns is None or sample.stamp_ns >= start_stamp_ns)
        and (end_stamp_ns is None or sample.stamp_ns <= end_stamp_ns)
    ]
    report = build_correspondence_report(
        target_samples,
        ego_samples,
        config,
        target_id=target_id,
        information_mcap=str(resolved),
    )
    report["input"]["requested_semantic_start_stamp_ns"] = start_stamp_ns
    report["input"]["requested_semantic_end_stamp_ns"] = end_stamp_ns
    return report


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline-only target/ego correspondence audit from an "
            "information MCAP. GT never enters the online perception path."
        )
    )
    parser.add_argument("information_mcap", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--target-id", type=_non_negative_int, default=10)
    parser.add_argument(
        "--maximum-range-m", type=_positive_float, default=100.0
    )
    parser.add_argument(
        "--maximum-absolute-lateral-m",
        type=_positive_float,
        default=15.0,
    )
    parser.add_argument(
        "--x-deadband-m", type=_positive_float, default=5.0
    )
    parser.add_argument(
        "--minimum-persistence-s", type=_positive_float, default=1.0
    )
    parser.add_argument(
        "--continuity-gap-s",
        type=_positive_float,
        default=0.5,
        help="maximum semantic-stamp gap inside one continuous interval",
    )
    parser.add_argument(
        "--reference-max-bracket-gap-s",
        type=_positive_float,
        default=0.25,
        help="maximum ego interpolation bracket; extrapolation is forbidden",
    )
    parser.add_argument("--start-stamp-ns", type=_non_negative_int)
    parser.add_argument("--end-stamp-ns", type=_non_negative_int)
    return parser


def _config_from_arguments(
    arguments: argparse.Namespace,
) -> CorrespondenceConfig:
    return CorrespondenceConfig(
        maximum_range_m=arguments.maximum_range_m,
        maximum_absolute_lateral_m=(
            arguments.maximum_absolute_lateral_m
        ),
        x_deadband_m=arguments.x_deadband_m,
        minimum_persistence_s=arguments.minimum_persistence_s,
        continuity_gap_s=arguments.continuity_gap_s,
        reference_max_bracket_gap_s=(
            arguments.reference_max_bracket_gap_s
        ),
    )


def _emit_json(document: dict[str, Any], output_path: Path | None) -> None:
    serialized = json.dumps(
        document,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    print(serialized)
    if output_path is not None:
        output_path = output_path.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        report = audit_information_mcap(
            arguments.information_mcap,
            _config_from_arguments(arguments),
            target_id=arguments.target_id,
            start_stamp_ns=arguments.start_stamp_ns,
            end_stamp_ns=arguments.end_stamp_ns,
        )
        _emit_json(report, arguments.json_out)
        return 0
    except Exception as error:
        error_report = {
            "schema_version": 1,
            "audit_type": "offline_gt_correspondence",
            "verdict": "ERROR",
            "scope": {
                "offline_only": True,
                "ground_truth_enters_online_detection_or_tracking": False,
            },
            "error": f"{type(error).__name__}: {error}",
            "input": {
                "information_mcap": str(arguments.information_mcap),
                "target_id": int(arguments.target_id),
            },
        }
        _emit_json(error_report, arguments.json_out)
        return 1


if __name__ == "__main__":
    sys.exit(main())
