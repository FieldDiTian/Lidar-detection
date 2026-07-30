#!/usr/bin/env python3
"""Audit Laguna Stage-B/Stage-C output against the known scene envelope.

This is an offline, advisory audit.  The supplied Laguna capture is known to
contain at most two non-ego vehicles: transponder id=10 and an uninstrumented
Tesla Cybertruck.  That fact is useful for finding duplicate hypotheses in a
recorded result, but it is *not* a valid online detector/tracker constraint.
This script never filters, caps, rewrites, or republishes algorithm output.

Only id=10 has a position reference.  Every output outside the id=10 gate is
therefore called ``open_world_unresolved``.  In particular, the Cybertruck has
no ground truth and is never labelled a false positive.

Stage B reuses ``evaluate_stage_b_pose.read_detection_bag()``.  Stage C reuses
``evaluate_stage_c_tracking.read_track_bag()``.  Both modes join the artifact
to the corresponding evaluator JSON by semantic header stamp.  Stage C also
uses the original raw Laguna bag solely to express map-frame tracks relative
to ego for the front/rear diagnostic; the GT never enters A/B/C.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIRECTORY))


SCHEMA_VERSION = 1
ARTIFACT_KIND = "laguna_scene_consistency_audit"
STAGE_B = "stage_b"
STAGE_C = "stage_c"
DEFAULT_GATE_M = 5.0
DEFAULT_NEAR_LONGITUDINAL_M = 40.0
DEFAULT_SIDE_DEADBAND_M = 2.5
DEFAULT_SCENE_EXTERNAL_VEHICLES = 2


class AuditError(RuntimeError):
    """Fail-closed input or semantic-join error."""


@dataclass(frozen=True)
class OutputTarget:
    """One algorithm output in ego-relative coordinates when available."""

    x_relative_m: float | None
    y_relative_m: float | None
    map_x_m: float | None = None
    map_y_m: float | None = None
    uid: str | None = None


@dataclass(frozen=True)
class SceneFrame:
    """All canonical algorithm targets at one semantic stamp."""

    stamp_ns: int
    targets: tuple[OutputTarget, ...]


@dataclass(frozen=True)
class ReferenceFrame:
    """Offline id=10 association facts for one algorithm frame."""

    stamp_ns: int
    resolved: bool
    target_x_relative_m: float | None
    target_y_relative_m: float | None
    gate_target_count: int | None
    matched: bool
    matched_distance_m: float | None
    matched_uid: str | None
    evaluator_gate_target_count: int | None = None
    evaluator_matched: bool | None = None


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AuditError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise AuditError(f"JSON root must be an object: {path}")
    return value


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise AuditError(f"{label} must be finite")
    return number


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }
    return {
        "count": len(finite),
        "minimum": min(finite),
        "median": statistics.median(finite),
        "p95": _percentile(finite, 0.95),
        "maximum": max(finite),
        "mean": statistics.fmean(finite),
    }


def _counter_json(counter: Counter[int]) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter)}


def _longest_run(values: Sequence[bool], wanted: bool) -> int:
    longest = 0
    current = 0
    for value in values:
        if bool(value) == wanted:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _frame_segments(stamps_ns: Sequence[int]) -> tuple[list[range], dict[str, Any]]:
    if not stamps_ns:
        raise AuditError("scene audit requires at least one frame")
    if len(set(stamps_ns)) != len(stamps_ns):
        raise AuditError("artifact contains duplicate semantic stamps")
    if list(stamps_ns) != sorted(stamps_ns):
        raise AuditError("artifact semantic stamps are not increasing")
    deltas_s = [
        (second - first) / 1.0e9
        for first, second in zip(stamps_ns, stamps_ns[1:])
    ]
    non_positive = sum(delta <= 0.0 for delta in deltas_s)
    positive = [delta for delta in deltas_s if delta > 0.0]
    nominal_s = statistics.median(positive) if positive else None
    if nominal_s is None:
        split_threshold_s = None
        split_indices: list[int] = []
        cadence_gap_indices: list[int] = []
    else:
        split_threshold_s = max(3.0 * nominal_s, nominal_s + 1.0e-6)
        split_indices = [
            index + 1
            for index, delta in enumerate(deltas_s)
            if delta > split_threshold_s
        ]
        cadence_gap_indices = [
            index
            for index, delta in enumerate(deltas_s)
            if delta > 1.5 * nominal_s
        ]
    bounds = [0, *split_indices, len(stamps_ns)]
    segments = [
        range(start, end)
        for start, end in zip(bounds, bounds[1:])
        if end > start
    ]
    return segments, {
        "frame_count": len(stamps_ns),
        "first_stamp_ns": int(stamps_ns[0]),
        "last_stamp_ns": int(stamps_ns[-1]),
        "interval_s": _distribution(deltas_s),
        "nominal_interval_s": nominal_s,
        "non_positive_intervals": non_positive,
        "cadence_gap_count": len(cadence_gap_indices),
        "cadence_gap_after_ordinals": cadence_gap_indices,
        "segment_split_threshold_s": split_threshold_s,
        "segments": [
            {
                "first_ordinal": int(segment.start),
                "last_ordinal": int(segment.stop - 1),
                "frames": len(segment),
            }
            for segment in segments
        ],
    }


def _validate_join(
    frames: Sequence[SceneFrame], references: Sequence[ReferenceFrame]
) -> None:
    if len(frames) != len(references):
        raise AuditError(
            "artifact/evaluator frame counts differ: "
            f"{len(frames)}/{len(references)}"
        )
    for ordinal, (frame, reference) in enumerate(zip(frames, references)):
        if frame.stamp_ns != reference.stamp_ns:
            raise AuditError(
                f"artifact/evaluator stamps differ at ordinal {ordinal}: "
                f"{frame.stamp_ns}/{reference.stamp_ns}"
            )


def normalize_stage_b_records(
    detection_frames: Sequence[Any],
    evaluation: Mapping[str, Any],
    *,
    association_gate_m: float = DEFAULT_GATE_M,
) -> tuple[list[SceneFrame], list[ReferenceFrame]]:
    """Join already-decoded Stage-B records to evaluator frame facts."""

    evaluation_frames = evaluation.get("frames")
    if not isinstance(evaluation_frames, list):
        raise AuditError("Stage-B evaluator JSON has no frames array")
    if len(detection_frames) != len(evaluation_frames):
        raise AuditError(
            "Stage-B artifact/evaluator frame counts differ: "
            f"{len(detection_frames)}/{len(evaluation_frames)}"
        )
    frames: list[SceneFrame] = []
    references: list[ReferenceFrame] = []
    for ordinal, (source, evaluated) in enumerate(
        zip(detection_frames, evaluation_frames)
    ):
        if not isinstance(evaluated, Mapping):
            raise AuditError(f"Stage-B frames[{ordinal}] is not an object")
        stamp_ns = int(source.stamp_ns)
        if int(evaluated.get("stamp_ns", -1)) != stamp_ns:
            raise AuditError(f"Stage-B stamp mismatch at ordinal {ordinal}")
        detections = tuple(source.detections)
        if int(evaluated.get("detection_count", -1)) != len(detections):
            raise AuditError(
                f"Stage-B detection count mismatch at ordinal {ordinal}"
            )
        targets = tuple(
            OutputTarget(
                x_relative_m=_finite(item.x, "Stage-B detection.x"),
                y_relative_m=_finite(item.y, "Stage-B detection.y"),
                map_x_m=_finite(item.map_x, "Stage-B detection.map_x"),
                map_y_m=_finite(item.map_y, "Stage-B detection.map_y"),
                uid=None,
            )
            for item in detections
        )
        frames.append(SceneFrame(stamp_ns=stamp_ns, targets=targets))

        resolved = bool(evaluated.get("reference_resolved"))
        target = evaluated.get("target")
        target_x: float | None = None
        target_y: float | None = None
        gate_count: int | None = None
        nearest: float | None = None
        matched = False
        if resolved:
            if not isinstance(target, Mapping):
                raise AuditError(
                    f"Stage-B resolved reference missing at ordinal {ordinal}"
                )
            target_x = _finite(target.get("x_m"), "Stage-B target.x_m")
            target_y = _finite(target.get("y_m"), "Stage-B target.y_m")
            distances = [
                math.hypot(
                    float(item.x_relative_m) - target_x,
                    float(item.y_relative_m) - target_y,
                )
                for item in targets
            ]
            gate_count = sum(
                distance <= association_gate_m for distance in distances
            )
            nearest = min(distances) if distances else None
            matched = nearest is not None and nearest <= association_gate_m
        association = evaluated.get("association")
        evaluator_gate: int | None = None
        evaluator_matched: bool | None = None
        if isinstance(association, Mapping):
            evaluator_gate_value = association.get("target_family_count")
            if evaluator_gate_value is not None:
                evaluator_gate = int(evaluator_gate_value)
            evaluator_matched = bool(association.get("matched"))
        references.append(
            ReferenceFrame(
                stamp_ns=stamp_ns,
                resolved=resolved,
                target_x_relative_m=target_x,
                target_y_relative_m=target_y,
                gate_target_count=gate_count,
                matched=matched,
                matched_distance_m=nearest if matched else None,
                matched_uid=None,
                evaluator_gate_target_count=evaluator_gate,
                evaluator_matched=evaluator_matched,
            )
        )
    _validate_join(frames, references)
    return frames, references


def _interpolated_reference_poses(
    stamps_ns: Sequence[int],
    target_samples: Sequence[Any],
    ego_samples: Sequence[Any],
    *,
    target_maximum_side_gap_s: float,
    ego_maximum_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
) -> list[tuple[Any | None, Any | None]]:
    from evaluate_stage_b_pose import (
        _deduplicate,
        _interpolate_ordered_with_side_gate,
        target_cg_in_base,
    )

    targets = _deduplicate(target_samples)
    egos = _deduplicate(ego_samples)
    target_stamps = [sample.stamp_ns for sample in targets]
    ego_stamps = [sample.stamp_ns for sample in egos]
    output: list[tuple[Any | None, Any | None]] = []
    for stamp_ns in stamps_ns:
        target = _interpolate_ordered_with_side_gate(
            targets,
            target_stamps,
            stamp_ns,
            target_maximum_side_gap_s,
        )
        ego = _interpolate_ordered_with_side_gate(
            egos,
            ego_stamps,
            stamp_ns,
            ego_maximum_side_gap_s,
        )
        relative = None
        if target.pose is not None and ego.pose is not None:
            relative = target_cg_in_base(
                ego.pose, target.pose, ego_rear_to_cg_x_m
            )
        output.append((ego.pose, relative))
    return output


def normalize_stage_c_records(
    capture: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    target_samples: Sequence[Any],
    ego_samples: Sequence[Any],
    *,
    association_gate_m: float = DEFAULT_GATE_M,
    target_maximum_side_gap_s: float = 0.25,
    ego_maximum_side_gap_s: float = 0.020,
    ego_rear_to_cg_x_m: float = 1.248,
) -> tuple[list[SceneFrame], list[ReferenceFrame]]:
    """Join normalized confirmed Stage-C tracks to raw id=10/ego references."""

    capture_frames = capture.get("frames")
    evaluation_frames = evaluation.get("frames")
    if not isinstance(capture_frames, list):
        raise AuditError("Stage-C normalized capture has no frames array")
    if not isinstance(evaluation_frames, list):
        raise AuditError("Stage-C evaluator JSON has no frames array")
    if len(capture_frames) != len(evaluation_frames):
        raise AuditError(
            "Stage-C artifact/evaluator frame counts differ: "
            f"{len(capture_frames)}/{len(evaluation_frames)}"
        )
    stamps = [int(frame["stamp_ns"]) for frame in capture_frames]
    aligned = _interpolated_reference_poses(
        stamps,
        target_samples,
        ego_samples,
        target_maximum_side_gap_s=target_maximum_side_gap_s,
        ego_maximum_side_gap_s=ego_maximum_side_gap_s,
        ego_rear_to_cg_x_m=ego_rear_to_cg_x_m,
    )
    frames: list[SceneFrame] = []
    references: list[ReferenceFrame] = []
    for ordinal, (captured, evaluated, aligned_pose) in enumerate(
        zip(capture_frames, evaluation_frames, aligned)
    ):
        if not isinstance(captured, Mapping) or not isinstance(
            evaluated, Mapping
        ):
            raise AuditError(f"Stage-C frame {ordinal} is not an object")
        stamp_ns = int(captured["stamp_ns"])
        if int(evaluated.get("stamp_ns", -1)) != stamp_ns:
            raise AuditError(f"Stage-C stamp mismatch at ordinal {ordinal}")
        tracks = captured.get("tracks")
        if not isinstance(tracks, list):
            raise AuditError(f"Stage-C tracks missing at ordinal {ordinal}")
        if int(evaluated.get("confirmed_tracks", -1)) != len(tracks):
            raise AuditError(
                f"Stage-C confirmed count mismatch at ordinal {ordinal}"
            )
        ego_pose, target_relative = aligned_pose
        targets: list[OutputTarget] = []
        for track in tracks:
            if not isinstance(track, Mapping):
                raise AuditError(
                    f"Stage-C track at ordinal {ordinal} is not an object"
                )
            map_x = _finite(track.get("map_x_m"), "Stage-C track.map_x_m")
            map_y = _finite(track.get("map_y_m"), "Stage-C track.map_y_m")
            x_relative: float | None = None
            y_relative: float | None = None
            if ego_pose is not None:
                cosine = math.cos(float(ego_pose.yaw))
                sine = math.sin(float(ego_pose.yaw))
                dx = map_x - float(ego_pose.x)
                dy = map_y - float(ego_pose.y)
                x_relative = (
                    cosine * dx + sine * dy + ego_rear_to_cg_x_m
                )
                y_relative = -sine * dx + cosine * dy
            targets.append(
                OutputTarget(
                    x_relative_m=x_relative,
                    y_relative_m=y_relative,
                    map_x_m=map_x,
                    map_y_m=map_y,
                    uid=str(track.get("track_uid")),
                )
            )
        frames.append(SceneFrame(stamp_ns=stamp_ns, targets=tuple(targets)))

        resolved = target_relative is not None
        target_x = float(target_relative.x) if resolved else None
        target_y = float(target_relative.y) if resolved else None
        distances: list[tuple[float, str | None]] = []
        if resolved:
            distances = [
                (
                    math.hypot(
                        float(target.x_relative_m) - float(target_x),
                        float(target.y_relative_m) - float(target_y),
                    ),
                    target.uid,
                )
                for target in targets
                if target.x_relative_m is not None
                and target.y_relative_m is not None
            ]
        gate = [
            item for item in distances if item[0] <= association_gate_m
        ]
        nearest = min((item[0] for item in distances), default=None)
        evaluator_matched = bool(evaluated.get("S_track"))
        matched_uid_value = evaluated.get("matched_track_uid")
        matched_uid = (
            str(matched_uid_value)
            if matched_uid_value is not None
            else None
        )
        matched_distance_value = evaluated.get("matched_distance_m")
        matched_distance = (
            _finite(
                matched_distance_value,
                "Stage-C evaluator matched_distance_m",
            )
            if matched_distance_value is not None
            else None
        )
        references.append(
            ReferenceFrame(
                stamp_ns=stamp_ns,
                resolved=resolved,
                target_x_relative_m=target_x,
                target_y_relative_m=target_y,
                gate_target_count=len(gate) if resolved else None,
                matched=bool(gate),
                matched_distance_m=(
                    matched_distance
                    if evaluator_matched
                    else (nearest if bool(gate) else None)
                ),
                matched_uid=matched_uid,
                evaluator_gate_target_count=int(
                    evaluated.get("target_gate_track_count", 0)
                ),
                evaluator_matched=evaluator_matched,
            )
        )
    _validate_join(frames, references)
    return frames, references


def _count_continuity(
    counts: Sequence[int], segments: Sequence[range]
) -> dict[str, Any]:
    changes: list[int] = []
    longest_zero = 0
    for segment in segments:
        values = [counts[index] for index in segment]
        changes.extend(
            abs(second - first)
            for first, second in zip(values, values[1:])
        )
        longest_zero = max(
            longest_zero,
            _longest_run([value == 0 for value in values], True),
        )
    return {
        "adjacent_pairs_within_segments": len(changes),
        "frames_with_count_change": sum(change > 0 for change in changes),
        "frames_with_count_jump_gt_1": sum(change > 1 for change in changes),
        "absolute_count_change": _distribution(changes),
        "zero_target_frames": sum(count == 0 for count in counts),
        "longest_zero_target_run_frames": longest_zero,
    }


def _reference_continuity(
    stage: str,
    references: Sequence[ReferenceFrame],
    segments: Sequence[range],
) -> dict[str, Any]:
    longest_match = 0
    longest_miss = 0
    match_state_changes = 0
    matched_uid_changes_consecutive = 0
    recoveries_after_gap = 0
    for segment in segments:
        current_match_run = 0
        current_miss_run = 0
        previous_match: bool | None = None
        previous_uid: str | None = None
        had_gap = False
        for index in segment:
            reference = references[index]
            if not reference.resolved:
                current_match_run = 0
                current_miss_run = 0
                previous_match = None
                previous_uid = None
                had_gap = False
                continue
            if previous_match is not None:
                match_state_changes += int(
                    previous_match != reference.matched
                )
            previous_match = reference.matched
            if not reference.matched:
                current_match_run = 0
                current_miss_run += 1
                longest_miss = max(longest_miss, current_miss_run)
                if previous_uid is not None:
                    had_gap = True
                continue
            current_miss_run = 0
            current_match_run += 1
            longest_match = max(longest_match, current_match_run)
            if (
                previous_uid is not None
                and not had_gap
                and reference.matched_uid is not None
                and reference.matched_uid != previous_uid
            ):
                matched_uid_changes_consecutive += 1
            if previous_uid is not None and had_gap:
                recoveries_after_gap += 1
            if reference.matched_uid is not None:
                previous_uid = reference.matched_uid
            had_gap = False
    report = {
        "longest_id10_matched_run_frames": longest_match,
        "longest_id10_unmatched_run_frames": longest_miss,
        "id10_match_state_changes": match_state_changes,
        "consecutive_matched_uid_changes": matched_uid_changes_consecutive,
        "matched_recoveries_after_gap": recoveries_after_gap,
    }
    if stage == STAGE_B:
        report["identity_limitation"] = (
            "Stage B has no persistent output ID; only matched/unmatched "
            "continuity is observable"
        )
    else:
        report["identity_basis"] = (
            "Stage C composite track_epoch:track_id from the canonical "
            "confirmed-track output"
        )
    return report


def audit_scene_consistency(
    stage: str,
    frames: Sequence[SceneFrame],
    references: Sequence[ReferenceFrame],
    *,
    scene_external_vehicle_count: int = DEFAULT_SCENE_EXTERNAL_VEHICLES,
    near_longitudinal_m: float = DEFAULT_NEAR_LONGITUDINAL_M,
    side_deadband_m: float = DEFAULT_SIDE_DEADBAND_M,
    association_gate_m: float = DEFAULT_GATE_M,
) -> dict[str, Any]:
    """Aggregate scene diagnostics without creating an acceptance cap."""

    if stage not in (STAGE_B, STAGE_C):
        raise AuditError(f"unsupported stage: {stage}")
    if scene_external_vehicle_count <= 0:
        raise AuditError("scene_external_vehicle_count must be positive")
    for name, value in (
        ("near_longitudinal_m", near_longitudinal_m),
        ("side_deadband_m", side_deadband_m),
        ("association_gate_m", association_gate_m),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise AuditError(f"{name} must be finite and positive")
    _validate_join(frames, references)
    stamps = [frame.stamp_ns for frame in frames]
    segments, timing = _frame_segments(stamps)
    counts = [len(frame.targets) for frame in frames]
    count_histogram = Counter(counts)
    over_limit = [
        max(0, count - scene_external_vehicle_count) for count in counts
    ]

    side_eligible = 0
    front_counts: Counter[int] = Counter()
    rear_counts: Counter[int] = Counter()
    overlap_counts: Counter[int] = Counter()
    multiple_front = 0
    multiple_rear = 0
    multiple_either = 0
    front_excess = 0
    rear_excess = 0
    for frame in frames:
        relative_x = [target.x_relative_m for target in frame.targets]
        if any(value is None for value in relative_x):
            continue
        side_eligible += 1
        front = sum(float(value) > side_deadband_m for value in relative_x)
        rear = sum(float(value) < -side_deadband_m for value in relative_x)
        overlap = len(relative_x) - front - rear
        front_counts[front] += 1
        rear_counts[rear] += 1
        overlap_counts[overlap] += 1
        multiple_front += int(front > 1)
        multiple_rear += int(rear > 1)
        multiple_either += int(front > 1 or rear > 1)
        front_excess += max(0, front - 1)
        rear_excess += max(0, rear - 1)

    resolved = [reference for reference in references if reference.resolved]
    matched = [reference for reference in resolved if reference.matched]
    near = [
        reference
        for reference in resolved
        if reference.target_x_relative_m is not None
        and abs(reference.target_x_relative_m) <= near_longitudinal_m
    ]
    near_matched = [reference for reference in near if reference.matched]
    family_counts = Counter(
        int(reference.gate_target_count)
        for reference in resolved
        if reference.gate_target_count is not None
    )
    multiple_family = sum(
        int(reference.gate_target_count or 0) > 1
        for reference in resolved
    )
    family_excess = sum(
        max(0, int(reference.gate_target_count or 0) - 1)
        for reference in resolved
    )
    evaluator_gate_mismatches = sum(
        reference.resolved
        and reference.gate_target_count is not None
        and reference.evaluator_gate_target_count is not None
        and reference.gate_target_count
        != reference.evaluator_gate_target_count
        for reference in references
    )
    evaluator_match_mismatches = sum(
        reference.evaluator_matched is not None
        and reference.matched != reference.evaluator_matched
        for reference in references
    )

    outside_gate_unresolved = 0
    unresolved_reference = 0
    frames_with_outside_gate = 0
    for frame, reference in zip(frames, references):
        if not reference.resolved or reference.gate_target_count is None:
            unresolved_reference += len(frame.targets)
            continue
        outside = max(0, len(frame.targets) - reference.gate_target_count)
        outside_gate_unresolved += outside
        frames_with_outside_gate += int(outside > 0)

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "audit_status": "COMPUTED",
        "stage": stage,
        "scope": {
            "usage": "offline_validation_and_tuning_only",
            "online_algorithm_input": False,
            "online_target_cap_applied": False,
            "algorithm_output_modified": False,
            "scene_external_vehicle_count": scene_external_vehicle_count,
            "scene_prior": (
                "this Laguna capture has at most id10 plus one Cybertruck; "
                "the two are not expected simultaneously on the same "
                "front/rear side"
            ),
            "generalization_guard": (
                "real races may contain multiple vehicles ahead, behind, or "
                "beside ego; these counts must never become an online cap"
            ),
        },
        "timing": timing,
        "target_count": {
            "histogram": _counter_json(count_histogram),
            "total_target_instances": sum(counts),
            "mean_per_frame": statistics.fmean(counts),
            "maximum_per_frame": max(counts),
            "frames_over_scene_prior": sum(value > 0 for value in over_limit),
            "rate_over_scene_prior": (
                sum(value > 0 for value in over_limit) / len(frames)
            ),
            "excess_instances_over_scene_prior": sum(over_limit),
            "interpretation": (
                "advisory duplicate/scene-inconsistency signal, not a "
                "semantic false-positive count and not an acceptance cap"
            ),
        },
        "id10_reference": {
            "association_gate_m": association_gate_m,
            "reference_resolved_frames": len(resolved),
            "reference_unavailable_frames": len(frames) - len(resolved),
            "matched_frames": len(matched),
            "match_rate_of_resolved": (
                len(matched) / len(resolved) if resolved else None
            ),
            "matched_distance_m": _distribution(
                [
                    float(reference.matched_distance_m)
                    for reference in matched
                    if reference.matched_distance_m is not None
                ]
            ),
            "near_definition": (
                f"absolute id10 longitudinal x <= {near_longitudinal_m:g} m"
            ),
            "near_resolved_frames": len(near),
            "near_matched_frames": len(near_matched),
            "near_match_rate": (
                len(near_matched) / len(near) if near else None
            ),
            "gate_multiplicity_histogram": _counter_json(family_counts),
            "frames_with_multiple_gate_hypotheses": multiple_family,
            "extra_gate_hypotheses": family_excess,
            "artifact_evaluator_gate_count_mismatches": (
                evaluator_gate_mismatches
            ),
            "artifact_evaluator_match_mismatches": (
                evaluator_match_mismatches
            ),
        },
        "front_rear_scene_diagnostic": {
            "longitudinal_side_deadband_m": side_deadband_m,
            "eligible_frames": side_eligible,
            "front_count_histogram": _counter_json(front_counts),
            "rear_count_histogram": _counter_json(rear_counts),
            "overlap_or_side_count_histogram": _counter_json(overlap_counts),
            "frames_with_multiple_front_targets": multiple_front,
            "frames_with_multiple_rear_targets": multiple_rear,
            "frames_with_multiple_targets_on_either_longitudinal_side": (
                multiple_either
            ),
            "front_excess_instances_beyond_one": front_excess,
            "rear_excess_instances_beyond_one": rear_excess,
            "interpretation": (
                "capture-specific inconsistency signal only; multiple racers "
                "on one side are valid in general racing"
            ),
        },
        "continuity": {
            "target_count": _count_continuity(counts, segments),
            "id10": _reference_continuity(stage, references, segments),
            "window_boundaries_excluded_from_adjacent_continuity": True,
        },
        "open_world_unresolved": {
            "outside_id10_gate_instances": outside_gate_unresolved,
            "frames_with_outside_id10_gate_targets": frames_with_outside_gate,
            "instances_when_id10_reference_unavailable": unresolved_reference,
            "semantic_false_positive_rate_available": False,
            "cybertruck_ground_truth_available": False,
            "terminology": "OPEN_WORLD_UNRESOLVED",
            "reason": (
                "id10 is the only labelled external vehicle; the Cybertruck "
                "has no GT, so outside-gate outputs cannot be called false "
                "positives"
            ),
        },
    }


def read_stage_b_inputs(
    artifact: Path,
    evaluation_path: Path,
    *,
    association_gate_m: float,
) -> tuple[list[SceneFrame], list[ReferenceFrame], dict[str, Any]]:
    from evaluate_stage_b_pose import read_detection_bag
    from evaluate_stage_c_tracking import stage_b_temporal_contract_name

    evaluation = _load_json(evaluation_path.resolve())
    temporal_contract = stage_b_temporal_contract_name(evaluation)
    frames, _, _, _, _ = read_detection_bag(
        artifact.resolve(), temporal_contract
    )
    normalized = normalize_stage_b_records(
        frames, evaluation, association_gate_m=association_gate_m
    )
    return *normalized, evaluation


def read_stage_c_inputs(
    artifact: Path,
    evaluation_path: Path,
    reference_bag: Path,
    *,
    association_gate_m: float,
    target_maximum_side_gap_s: float,
    ego_maximum_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
) -> tuple[list[SceneFrame], list[ReferenceFrame], dict[str, Any]]:
    from evaluate_stage_a_opponent_proxy import read_truth_samples
    from evaluate_stage_c_tracking import (
        DEFAULT_ALL_TRACKS_TOPIC,
        DEFAULT_TRACK_LATENCY_TOPIC,
        DEFAULT_TRACK_TOPIC,
        read_track_bag,
    )

    capture = read_track_bag(
        artifact.resolve(),
        track_topic=DEFAULT_TRACK_TOPIC,
        all_tracks_topic=DEFAULT_ALL_TRACKS_TOPIC,
        tracking_latency_topic=DEFAULT_TRACK_LATENCY_TOPIC,
    )
    evaluation = _load_json(evaluation_path.resolve())
    capture_frames = capture.get("frames")
    if not isinstance(capture_frames, list) or not capture_frames:
        raise AuditError("Stage-C artifact has no normalized frames")
    target_samples, ego_samples = read_truth_samples(
        reference_bag.resolve(),
        int(capture_frames[0]["stamp_ns"]),
        int(capture_frames[-1]["stamp_ns"]),
        target_id=10,
    )
    normalized = normalize_stage_c_records(
        capture,
        evaluation,
        target_samples,
        ego_samples,
        association_gate_m=association_gate_m,
        target_maximum_side_gap_s=target_maximum_side_gap_s,
        ego_maximum_side_gap_s=ego_maximum_side_gap_s,
        ego_rear_to_cg_x_m=ego_rear_to_cg_x_m,
    )
    return *normalized, evaluation


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(STAGE_B, STAGE_C))
    parser.add_argument("artifact", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument(
        "--reference-bag",
        type=Path,
        help=(
            "original raw Laguna bag; required for Stage C ego-relative "
            "front/rear and independent id10 gate recomputation"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--association-gate-m", type=float, default=5.0)
    parser.add_argument("--near-longitudinal-m", type=float, default=40.0)
    parser.add_argument("--side-deadband-m", type=float, default=2.5)
    parser.add_argument(
        "--scene-external-vehicle-count", type=int, default=2
    )
    parser.add_argument(
        "--target-maximum-side-gap-s", type=float, default=0.25
    )
    parser.add_argument(
        "--ego-maximum-side-gap-s", type=float, default=0.020
    )
    parser.add_argument("--ego-rear-to-cg-x-m", type=float, default=1.248)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        for path in (arguments.artifact, arguments.evaluation):
            if not path.exists():
                raise FileNotFoundError(path)
        if arguments.stage == STAGE_B:
            frames, references, evaluation = read_stage_b_inputs(
                arguments.artifact,
                arguments.evaluation,
                association_gate_m=arguments.association_gate_m,
            )
        else:
            if arguments.reference_bag is None:
                raise AuditError("--reference-bag is required for stage_c")
            if not arguments.reference_bag.exists():
                raise FileNotFoundError(arguments.reference_bag)
            frames, references, evaluation = read_stage_c_inputs(
                arguments.artifact,
                arguments.evaluation,
                arguments.reference_bag,
                association_gate_m=arguments.association_gate_m,
                target_maximum_side_gap_s=(
                    arguments.target_maximum_side_gap_s
                ),
                ego_maximum_side_gap_s=arguments.ego_maximum_side_gap_s,
                ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            )
        report = audit_scene_consistency(
            arguments.stage,
            frames,
            references,
            scene_external_vehicle_count=(
                arguments.scene_external_vehicle_count
            ),
            near_longitudinal_m=arguments.near_longitudinal_m,
            side_deadband_m=arguments.side_deadband_m,
            association_gate_m=arguments.association_gate_m,
        )
        report["inputs"] = {
            "artifact": str(arguments.artifact.resolve()),
            "evaluation": str(arguments.evaluation.resolve()),
            "reference_bag": (
                str(arguments.reference_bag.resolve())
                if arguments.reference_bag is not None
                else None
            ),
            "evaluator_artifact_kind": evaluation.get("artifact_kind"),
            "evaluator_verdict": (
                evaluation.get("verdict")
                if "verdict" in evaluation
                else evaluation.get("evidence_status")
            ),
        }
    except Exception as error:
        print(f"Laguna scene-consistency audit failed: {error}", file=sys.stderr)
        return 1

    encoded = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
