#!/usr/bin/env python3
"""Audit an additional fixed-footprint NMS on post-final Stage-B output.

This is an offline sensitivity tool.  It consumes the detections already
published by Stage B and never decodes LiDAR or changes the online detector.
The existing id=10 reference in the Stage-B evaluation is used only to report
whether an offline NMS variant preserves known-target coverage.  It is not an
online feature and is not exhaustive false-positive ground truth (the
Cybertruck, for example, has no transponder truth).

The unmodified post-final output is the baseline.  Each requested threshold
then applies the repository's deterministic greedy oriented-IoU NMS with the
same fixed planar vehicle footprint and evidence ordering as Stage B.  This is
a second sensitivity pass over the already-published survivor set.  It cannot
recover detections removed by either online NMS pass and is not a pre-NMS or
online-threshold counterfactual.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from build_stage_b_result_manifest import (
    load_canonical_result_binding,
    sha256_file,
)
from evaluate_stage_b_center_calibration import (
    DEFAULT_LENGTH_M,
    DEFAULT_WIDTH_M,
    deterministic_nms_indices,
)
from evaluate_stage_b_pose import (
    SCAN_END_TEMPORAL_CONTRACT,
    DetectionFrame,
    read_detection_bag,
)


DEFAULT_THRESHOLDS = (0.10, 0.05, 0.02, 0.01, 0.001)
DEFAULT_ASSOCIATION_GATE_M = 5.0
DISTANCE_REPRODUCTION_TOLERANCE_M = 1.0e-5
REPORT_SCHEMA_VERSION = 3
SELECTION_WITNESS_SCHEMA_VERSION = 1
ONLINE_NMS_THRESHOLD_FIELD = "duplicate_oriented_iou_threshold"
FINAL_POSE_NMS_ENABLED_FIELD = (
    "final_pose_duplicate_suppression_enabled"
)
BASELINE_DEFINITION = (
    "already-published post-final Stage-B survivor set without this "
    "additional offline NMS reapplication; not a pre-NMS baseline"
)
CANDIDATE_INDEX_CONTRACT = (
    "zero-based index in the published post-final detection array"
)
KNOWN_TARGET_INDEX_CONTRACT = (
    "indices whose frozen evaluation distance_m is <= 5.0; null when "
    "the reference is unresolved"
)
BASELINE_SELECTION_CONTRACT = "all published post-final candidate indices"
THRESHOLD_SELECTION_CONTRACT = (
    "one threshold/retained_indices row per canonical threshold in exact "
    "threshold_order"
)


@dataclass(frozen=True)
class FrameReference:
    """Frozen per-detection id=10 distances for one output frame.

    ``distances_m`` is ``None`` when the evaluation could not resolve the
    reference for that frame.  An empty tuple is a resolved frame containing
    zero detections.
    """

    stamp_ns: int
    distances_m: tuple[float, ...] | None

    @property
    def reference_resolved(self) -> bool:
        return self.distances_m is not None


def normalize_thresholds(
    additional: Sequence[float] = (),
) -> tuple[float, ...]:
    """Return the required scan thresholds plus valid caller additions."""

    values = (*DEFAULT_THRESHOLDS, *additional)
    normalized: set[float] = set()
    for value in values:
        threshold = float(value)
        if (
            not math.isfinite(threshold)
            or threshold <= 0.0
            or threshold > 1.0
        ):
            raise ValueError("NMS thresholds must be finite and in (0, 1]")
        normalized.add(threshold)
    return tuple(sorted(normalized, reverse=True))


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.resolve(strict=True).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} root must be an object")
    return payload


def load_frame_references(
    frames: Sequence[DetectionFrame],
    evaluation: Mapping[str, Any],
    *,
    distance_tolerance_m: float = DISTANCE_REPRODUCTION_TOLERANCE_M,
) -> dict[int, FrameReference]:
    """Validate and bind frozen evaluation references to bag detections."""

    if (
        not math.isfinite(distance_tolerance_m)
        or distance_tolerance_m < 0.0
    ):
        raise ValueError("distance tolerance must be finite and non-negative")
    temporal_contract = evaluation.get("temporal_contract")
    if (
        not isinstance(temporal_contract, Mapping)
        or temporal_contract.get("name") != SCAN_END_TEMPORAL_CONTRACT
    ):
        raise ValueError(
            "evaluation must use the scan-end-offset-v1 temporal contract"
        )
    reports = evaluation.get("frames")
    if not isinstance(reports, list):
        raise ValueError("evaluation frames must be a list")

    frames_by_stamp: dict[int, DetectionFrame] = {}
    for frame in frames:
        stamp = int(frame.stamp_ns)
        if stamp in frames_by_stamp:
            raise ValueError(f"duplicate detection frame stamp {stamp}")
        frames_by_stamp[stamp] = frame

    reports_by_stamp: dict[int, Mapping[str, Any]] = {}
    for report in reports:
        if not isinstance(report, Mapping):
            raise ValueError("evaluation frame entries must be objects")
        try:
            stamp = int(report["stamp_ns"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("evaluation frame has invalid stamp_ns") from error
        if stamp in reports_by_stamp:
            raise ValueError(f"duplicate evaluation frame stamp {stamp}")
        reports_by_stamp[stamp] = report

    if set(frames_by_stamp) != set(reports_by_stamp):
        missing = sorted(set(frames_by_stamp) - set(reports_by_stamp))
        extra = sorted(set(reports_by_stamp) - set(frames_by_stamp))
        raise ValueError(
            "evaluation and result bag frame stamps differ: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    output: dict[int, FrameReference] = {}
    for stamp, frame in frames_by_stamp.items():
        report = reports_by_stamp[stamp]
        detection_count = report.get("detection_count")
        if detection_count != len(frame.detections):
            raise ValueError(
                f"frame {stamp} detection count differs from evaluation: "
                f"{len(frame.detections)} != {detection_count!r}"
            )
        references = report.get("detection_references")
        if not isinstance(references, list):
            raise ValueError(
                f"frame {stamp} detection_references must be a list"
            )
        if report.get("reference_resolved") is not True:
            if references:
                raise ValueError(
                    f"unresolved frame {stamp} contains detection references"
                )
            output[stamp] = FrameReference(stamp, None)
            continue
        if len(references) != len(frame.detections):
            raise ValueError(
                f"resolved frame {stamp} reference count differs from "
                "detection count"
            )

        distances: list[float] = []
        for index, (detection, reference) in enumerate(
            zip(frame.detections, references)
        ):
            if not isinstance(reference, Mapping):
                raise ValueError(
                    f"frame {stamp} reference {index} must be an object"
                )
            if reference.get("detection_index") != index:
                raise ValueError(
                    f"frame {stamp} reference index contract is broken at "
                    f"{index}"
                )
            target = reference.get("target_at_measurement")
            if not isinstance(target, Mapping):
                raise ValueError(
                    f"frame {stamp} reference {index} has no target pose"
                )
            try:
                target_x = float(target["x_m"])
                target_y = float(target["y_m"])
                recorded_distance = float(reference["distance_m"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"frame {stamp} reference {index} is malformed"
                ) from error
            if not all(
                math.isfinite(value)
                for value in (target_x, target_y, recorded_distance)
            ) or recorded_distance < 0.0:
                raise ValueError(
                    f"frame {stamp} reference {index} is not finite"
                )
            reproduced = math.hypot(
                float(detection.x) - target_x,
                float(detection.y) - target_y,
            )
            if abs(reproduced - recorded_distance) > distance_tolerance_m:
                raise ValueError(
                    f"frame {stamp} reference {index} distance does not "
                    "reproduce the bound detection"
                )
            distances.append(recorded_distance)
        output[stamp] = FrameReference(stamp, tuple(distances))
    return output


def _diagnostic_boolean(value: Any, field: str) -> bool:
    if not isinstance(value, str):
        raise ValueError(f"diagnostic {field} must be a string boolean")
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"diagnostic {field} must be true or false")


def extract_input_online_nms(
    frames: Sequence[DetectionFrame],
    diagnostics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail closed on the online-NMS contract carried by every frame."""

    if not frames:
        raise ValueError("online NMS audit requires detection frames")
    if len(diagnostics) != len(frames):
        raise ValueError(
            "Stage-B diagnostic count must equal detection frame count: "
            f"{len(diagnostics)} != {len(frames)}"
        )

    threshold_values: list[float] = []
    final_enabled_raw: list[Any | None] = []
    for index, (frame, diagnostic) in enumerate(zip(frames, diagnostics)):
        if not isinstance(diagnostic, Mapping):
            raise ValueError(
                f"Stage-B diagnostic {index} must be an object"
            )
        try:
            diagnostic_stamp_ns = int(diagnostic["header_stamp_ns"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Stage-B diagnostic {index} has invalid header_stamp_ns"
            ) from error
        if diagnostic_stamp_ns != int(frame.stamp_ns):
            raise ValueError(
                "Stage-B diagnostic header stamps differ from detection "
                f"frames at index {index}: {diagnostic_stamp_ns} != "
                f"{frame.stamp_ns}"
            )
        values = diagnostic.get("values")
        if not isinstance(values, Mapping):
            raise ValueError(
                f"Stage-B diagnostic {index} values must be an object"
            )
        if ONLINE_NMS_THRESHOLD_FIELD not in values:
            raise ValueError(
                f"Stage-B diagnostic {index} is missing "
                f"{ONLINE_NMS_THRESHOLD_FIELD}"
            )
        try:
            threshold = float(values[ONLINE_NMS_THRESHOLD_FIELD])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Stage-B diagnostic {index} has invalid "
                f"{ONLINE_NMS_THRESHOLD_FIELD}"
            ) from error
        if (
            not math.isfinite(threshold)
            or threshold <= 0.0
            or threshold > 1.0
        ):
            raise ValueError(
                f"Stage-B diagnostic {index} has out-of-range "
                f"{ONLINE_NMS_THRESHOLD_FIELD}"
            )
        threshold_values.append(threshold)
        final_enabled_raw.append(values.get(FINAL_POSE_NMS_ENABLED_FIELD))

    unique_thresholds = sorted(set(threshold_values))
    if len(unique_thresholds) != 1:
        raise ValueError(
            "Stage-B diagnostics contain inconsistent online NMS "
            f"thresholds: {unique_thresholds}"
        )

    final_present = sum(value is not None for value in final_enabled_raw)
    if final_present not in (0, len(final_enabled_raw)):
        raise ValueError(
            "Stage-B diagnostics contain a partially available "
            f"{FINAL_POSE_NMS_ENABLED_FIELD} field"
        )
    final_enabled: bool | None = None
    if final_present:
        unique_final_enabled = {
            _diagnostic_boolean(value, FINAL_POSE_NMS_ENABLED_FIELD)
            for value in final_enabled_raw
        }
        if len(unique_final_enabled) != 1:
            raise ValueError(
                "Stage-B diagnostics contain inconsistent "
                f"{FINAL_POSE_NMS_ENABLED_FIELD} values"
            )
        final_enabled = unique_final_enabled.pop()
        if not final_enabled:
            raise ValueError(
                f"Stage-B diagnostic {FINAL_POSE_NMS_ENABLED_FIELD} "
                "must be true when the field is available"
            )

    return {
        "diagnostic_samples": len(diagnostics),
        "detection_frames": len(frames),
        "all_diagnostic_header_stamps_match_detection_frames": True,
        "duplicate_oriented_iou_threshold": unique_thresholds[0],
        "final_pose_duplicate_suppression_enabled_available": bool(
            final_present
        ),
        "final_pose_duplicate_suppression_enabled": final_enabled,
    }


def _canonical_threshold_order(
    values: Sequence[Any], label: str
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(
        values, (list, tuple)
    ):
        raise ValueError(f"{label} must be an array")
    converted: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label}[{index}] must be numeric")
        threshold = float(value)
        if (
            not math.isfinite(threshold)
            or threshold <= 0.0
            or threshold > 1.0
        ):
            raise ValueError(f"{label}[{index}] is outside (0, 1]")
        converted.append(threshold)
    canonical = normalize_thresholds(converted)
    if tuple(converted) != canonical:
        raise ValueError(
            f"{label} must be unique and in canonical descending order"
        )
    return canonical


def _witness_indices(
    value: Any, candidate_count: int, label: str
) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    indices: list[int] = []
    for position, index in enumerate(value):
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"{label}[{position}] must be an integer")
        if index < 0 or index >= candidate_count:
            raise ValueError(f"{label}[{position}] is out of range")
        indices.append(index)
    if indices != sorted(set(indices)):
        raise ValueError(f"{label} must contain unique ascending indices")
    return tuple(indices)


def recompute_nms_sensitivity_from_witness(
    witness: Mapping[str, Any],
    canonical_thresholds: Sequence[Any],
) -> dict[str, Any]:
    """Independently recompute every NMS summary from schema-3 witness data."""

    thresholds = _canonical_threshold_order(
        canonical_thresholds, "configuration.thresholds"
    )
    if witness.get("schema_version") != SELECTION_WITNESS_SCHEMA_VERSION:
        raise ValueError("selection_witness schema_version must be 1")
    if witness.get("candidate_index_contract") != CANDIDATE_INDEX_CONTRACT:
        raise ValueError("selection_witness candidate index contract differs")
    if witness.get("known_target_index_contract") != (
        KNOWN_TARGET_INDEX_CONTRACT
    ):
        raise ValueError("selection_witness known-target contract differs")
    if witness.get("baseline_selection_contract") != (
        BASELINE_SELECTION_CONTRACT
    ):
        raise ValueError("selection_witness baseline contract differs")
    if witness.get("threshold_selection_contract") != (
        THRESHOLD_SELECTION_CONTRACT
    ):
        raise ValueError("selection_witness threshold contract differs")
    witness_thresholds = _canonical_threshold_order(
        witness.get("threshold_order"),
        "selection_witness.threshold_order",
    )
    if witness_thresholds != thresholds:
        raise ValueError(
            "selection_witness threshold_order differs from configuration"
        )

    frames_value = witness.get("frames")
    if not isinstance(frames_value, list) or not frames_value:
        raise ValueError("selection_witness.frames must be a non-empty array")
    frame_count = witness.get("frame_count")
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count != len(frames_value)
    ):
        raise ValueError("selection_witness frame_count differs from frames")
    if witness.get("frames_sorted_by_stamp") is not True:
        raise ValueError("selection_witness must declare sorted frame stamps")

    records: list[dict[str, Any]] = []
    previous_stamp: int | None = None
    for frame_index, frame_value in enumerate(frames_value):
        if not isinstance(frame_value, Mapping):
            raise ValueError(
                f"selection_witness.frames[{frame_index}] must be an object"
            )
        stamp = frame_value.get("stamp_ns")
        if isinstance(stamp, bool) or not isinstance(stamp, int):
            raise ValueError(
                f"selection_witness.frames[{frame_index}].stamp_ns is invalid"
            )
        if previous_stamp is not None and stamp <= previous_stamp:
            raise ValueError(
                "selection_witness frame stamps must be strictly increasing"
            )
        previous_stamp = stamp
        candidate_count = frame_value.get("candidate_count")
        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or candidate_count < 0
        ):
            raise ValueError(
                f"selection_witness frame {stamp} candidate_count is invalid"
            )
        resolved = frame_value.get("reference_resolved")
        if not isinstance(resolved, bool):
            raise ValueError(
                f"selection_witness frame {stamp} reference_resolved "
                "must be boolean"
            )
        known_value = frame_value.get("known_target_5m_candidate_indices")
        if resolved:
            known = _witness_indices(
                known_value,
                candidate_count,
                f"selection_witness frame {stamp} known-target indices",
            )
        else:
            if known_value is not None:
                raise ValueError(
                    f"selection_witness unresolved frame {stamp} must have "
                    "null known-target indices"
                )
            known = None
        baseline_retained = _witness_indices(
            frame_value.get("baseline_retained_indices"),
            candidate_count,
            f"selection_witness frame {stamp} baseline indices",
        )
        if baseline_retained != tuple(range(candidate_count)):
            raise ValueError(
                f"selection_witness frame {stamp} baseline must retain all "
                "published post-final candidates"
            )

        selections_value = frame_value.get("threshold_selections")
        if not isinstance(selections_value, list) or len(
            selections_value
        ) != len(thresholds):
            raise ValueError(
                f"selection_witness frame {stamp} threshold selection count "
                "differs from canonical order"
            )
        selections: list[tuple[int, ...]] = []
        for threshold_index, (selection_value, expected_threshold) in enumerate(
            zip(selections_value, thresholds, strict=True)
        ):
            if not isinstance(selection_value, Mapping):
                raise ValueError(
                    f"selection_witness frame {stamp} threshold row "
                    f"{threshold_index} must be an object"
                )
            observed_threshold = selection_value.get("threshold")
            if (
                isinstance(observed_threshold, bool)
                or not isinstance(observed_threshold, (int, float))
                or not math.isfinite(float(observed_threshold))
                or float(observed_threshold) != expected_threshold
            ):
                raise ValueError(
                    f"selection_witness frame {stamp} threshold row "
                    f"{threshold_index} differs from canonical order"
                )
            selections.append(
                _witness_indices(
                    selection_value.get("retained_indices"),
                    candidate_count,
                    (
                        f"selection_witness frame {stamp} threshold "
                        f"{expected_threshold} retained indices"
                    ),
                )
            )
        records.append(
            {
                "stamp_ns": stamp,
                "candidate_count": candidate_count,
                "reference_resolved": resolved,
                "known_target_indices": known,
                "baseline_retained_indices": baseline_retained,
                "threshold_retained_indices": tuple(selections),
            }
        )

    def selection_metrics(
        threshold_index: int | None,
    ) -> tuple[dict[str, Any], set[int]]:
        total_candidates = sum(
            int(record["candidate_count"]) for record in records
        )
        total_retained = 0
        reference_frames = 0
        matched_stamps: set[int] = set()
        hypotheses = 0
        multiple_frames = 0
        multiplicity: dict[int, int] = {}
        for record in records:
            retained = (
                record["baseline_retained_indices"]
                if threshold_index is None
                else record["threshold_retained_indices"][threshold_index]
            )
            total_retained += len(retained)
            if not record["reference_resolved"]:
                continue
            reference_frames += 1
            known = set(record["known_target_indices"])
            family_count = sum(index in known for index in retained)
            hypotheses += family_count
            multiple_frames += int(family_count > 1)
            multiplicity[family_count] = (
                multiplicity.get(family_count, 0) + 1
            )
            if family_count:
                matched_stamps.add(int(record["stamp_ns"]))
        metrics = {
            "total_candidates": total_candidates,
            "retained_candidates": total_retained,
            "suppressed_candidates": total_candidates - total_retained,
            "reference_resolved_frames": reference_frames,
            "known_target_5m_matched_frames": len(matched_stamps),
            "known_target_5m_recall": (
                len(matched_stamps) / reference_frames
                if reference_frames
                else None
            ),
            "target_family_hypotheses": hypotheses,
            "target_family_multiple_frames": multiple_frames,
            "target_family_fragmentation_proxy_count": (
                hypotheses - len(matched_stamps)
            ),
            "target_family_multiplicity_histogram": {
                str(count): frames_with_count
                for count, frames_with_count in sorted(multiplicity.items())
            },
        }
        return metrics, matched_stamps

    baseline, baseline_matched = selection_metrics(None)
    baseline["definition"] = BASELINE_DEFINITION
    scans: list[dict[str, Any]] = []
    for threshold_index, threshold in enumerate(thresholds):
        metrics, matched = selection_metrics(threshold_index)
        lost = sorted(baseline_matched - matched)
        gained = sorted(matched - baseline_matched)
        metrics.update(
            {
                "threshold": threshold,
                "lost_matched_frames_vs_baseline": len(lost),
                "lost_any_matched_frame_vs_baseline": bool(lost),
                "lost_matched_frame_stamps_ns": lost,
                "gained_matched_frames_vs_baseline": len(gained),
                "gained_matched_frame_stamps_ns": gained,
            }
        )
        scans.append(metrics)
    return {
        "baseline_post_final": baseline,
        "threshold_scans": scans,
    }


def analyze_nms_sensitivity(
    frames: Sequence[DetectionFrame],
    references: Mapping[int, FrameReference],
    thresholds: Sequence[float],
    *,
    length_m: float = DEFAULT_LENGTH_M,
    width_m: float = DEFAULT_WIDTH_M,
    association_gate_m: float = DEFAULT_ASSOCIATION_GATE_M,
) -> dict[str, Any]:
    """Evaluate deterministic post-final NMS variants against one baseline."""

    if not frames:
        raise ValueError("at least one detection frame is required")
    if (
        not math.isfinite(length_m)
        or not math.isfinite(width_m)
        or length_m <= 0.0
        or width_m <= 0.0
    ):
        raise ValueError("fixed vehicle footprint dimensions must be positive")
    if (
        not math.isfinite(association_gate_m)
        or association_gate_m != DEFAULT_ASSOCIATION_GATE_M
    ):
        raise ValueError(
            "known-target sensitivity is fixed to the bound 5 m "
            "Stage-B association gate"
        )
    normalized = normalize_thresholds(thresholds)
    ordered_frames = sorted(frames, key=lambda frame: int(frame.stamp_ns))
    stamps = [int(frame.stamp_ns) for frame in ordered_frames]
    if len(stamps) != len(set(stamps)):
        raise ValueError("detection frame stamps must be unique")
    if set(references) != set(stamps):
        raise ValueError("reference frame set differs from detection frames")
    retained_by_threshold = [
        {
            int(frame.stamp_ns): tuple(
                deterministic_nms_indices(
                    frame.detections,
                    length_m,
                    width_m,
                    threshold,
                )
            )
            for frame in ordered_frames
        }
        for threshold in normalized
    ]

    witness_frames: list[dict[str, Any]] = []
    for frame in ordered_frames:
        stamp = int(frame.stamp_ns)
        reference = references[stamp]
        if int(reference.stamp_ns) != stamp:
            raise ValueError(f"frame {stamp} reference stamp differs")
        distances = reference.distances_m
        if distances is not None:
            if len(distances) != len(frame.detections):
                raise ValueError(f"frame {stamp} reference length is invalid")
            if any(
                not math.isfinite(float(distance)) or float(distance) < 0.0
                for distance in distances
            ):
                raise ValueError(f"frame {stamp} reference distance is invalid")
            known_target_indices: list[int] | None = [
                index
                for index, distance in enumerate(distances)
                if distance <= association_gate_m
            ]
        else:
            known_target_indices = None
        candidate_count = len(frame.detections)
        witness_frames.append(
            {
                "stamp_ns": stamp,
                "candidate_count": candidate_count,
                "reference_resolved": reference.reference_resolved,
                "known_target_5m_candidate_indices": known_target_indices,
                "baseline_retained_indices": list(range(candidate_count)),
                "threshold_selections": [
                    {
                        "threshold": threshold,
                        "retained_indices": list(
                            retained_by_threshold[threshold_index][stamp]
                        ),
                    }
                    for threshold_index, threshold in enumerate(normalized)
                ],
            }
        )
    witness = {
        "schema_version": SELECTION_WITNESS_SCHEMA_VERSION,
        "frame_count": len(witness_frames),
        "frames_sorted_by_stamp": True,
        "candidate_index_contract": CANDIDATE_INDEX_CONTRACT,
        "known_target_index_contract": KNOWN_TARGET_INDEX_CONTRACT,
        "baseline_selection_contract": BASELINE_SELECTION_CONTRACT,
        "threshold_selection_contract": THRESHOLD_SELECTION_CONTRACT,
        "threshold_order": list(normalized),
        "frames": witness_frames,
    }
    return {
        "selection_witness": witness,
        **recompute_nms_sensitivity_from_witness(witness, normalized),
    }


def validate_report_witness(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject a schema-3 report whose summaries contradict its witness."""

    if report.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(
            f"NMS sensitivity schema_version must be {REPORT_SCHEMA_VERSION}"
        )
    if report.get("artifact_kind") != (
        "stage_b_post_final_fixed_footprint_nms_sensitivity"
    ):
        raise ValueError("NMS sensitivity artifact_kind differs")
    configuration = report.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError("NMS sensitivity configuration must be an object")
    witness = report.get("selection_witness")
    if not isinstance(witness, Mapping):
        raise ValueError("NMS sensitivity selection_witness must be an object")
    recomputed = recompute_nms_sensitivity_from_witness(
        witness, configuration.get("thresholds")
    )
    for field in ("baseline_post_final", "threshold_scans"):
        if report.get(field) != recomputed[field]:
            raise ValueError(f"{field} differs from selection_witness")
    return recomputed


def build_report(
    frames: Sequence[DetectionFrame],
    evaluation: Mapping[str, Any],
    diagnostics: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float],
    *,
    length_m: float = DEFAULT_LENGTH_M,
    width_m: float = DEFAULT_WIDTH_M,
    association_gate_m: float = DEFAULT_ASSOCIATION_GATE_M,
) -> dict[str, Any]:
    references = load_frame_references(frames, evaluation)
    input_online_nms = extract_input_online_nms(frames, diagnostics)
    analysis = analyze_nms_sensitivity(
        frames,
        references,
        thresholds,
        length_m=length_m,
        width_m=width_m,
        association_gate_m=association_gate_m,
    )
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "artifact_kind": (
            "stage_b_post_final_fixed_footprint_nms_sensitivity"
        ),
        "online_not_gt": True,
        "scope": {
            "offline_only": True,
            "online_runtime_changed": False,
            "input_stage": "published_post_final_stage_b_detections",
            "sensitivity_population": (
                "already-published post-final survivor set"
            ),
            "second_nms_pass_over_published_survivors": True,
            "pre_nms_threshold_sweep": False,
            "online_threshold_counterfactual": False,
            "can_recover_online_suppressed_candidates": False,
            "counterfactual_limitation": (
                "threshold rows apply only to detections that survived the "
                "input bag's online postprocessing; they cannot recover "
                "candidates removed by either online NMS pass or predict "
                "the greedy retained set at a different online threshold"
            ),
            "online_nms_uses_ground_truth": False,
            "ground_truth_usage": (
                "frozen id=10 reference is used only for offline 5 m "
                "coverage evaluation after each deterministic NMS variant"
            ),
            "known_target_is_exhaustive_semantic_ground_truth": False,
            "unmatched_semantic_false_positive_rate_available": False,
        },
        "configuration": {
            "temporal_contract": SCAN_END_TEMPORAL_CONTRACT,
            "fixed_footprint_length_m": length_m,
            "fixed_footprint_width_m": width_m,
            "known_target_association_gate_m": association_gate_m,
            "thresholds": list(normalize_thresholds(thresholds)),
            "nms_implementation": (
                "evaluate_stage_b_center_calibration."
                "deterministic_nms_indices"
            ),
        },
        "input_online_nms": input_online_nms,
        **analysis,
    }
    validate_report_witness(report)
    return report


def write_report_exclusive(path: Path, report: Mapping[str, Any]) -> Path:
    """Serialize *report* without ever replacing an existing artifact."""

    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        report, indent=2, sort_keys=True, allow_nan=False
    )
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(rendered + "\n")
    return destination


def _threshold_argument(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "threshold must be a number"
        ) from error
    if (
        not math.isfinite(threshold)
        or threshold <= 0.0
        or threshold > 1.0
    ):
        raise argparse.ArgumentTypeError(
            "threshold must be finite and in (0, 1]"
        )
    return threshold


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bag",
        type=Path,
        required=True,
        help="Existing Stage-B post-final output bag directory",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        required=True,
        help="Bound Stage-B pose evaluation with frozen id=10 references",
    )
    parser.add_argument(
        "--manifest",
        "--result-manifest",
        dest="manifest",
        type=Path,
        required=True,
        help="Accepted canonical result manifest for bag and evaluation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON artifact path; an existing path is never overwritten",
    )
    parser.add_argument(
        "--threshold",
        action="append",
        type=_threshold_argument,
        default=[],
        help=(
            "Additional oriented-IoU threshold (repeatable); required "
            "0.10/0.05/0.02/0.01/0.001 scans are always included"
        ),
    )
    parser.add_argument(
        "--vehicle-length-m",
        type=float,
        default=DEFAULT_LENGTH_M,
    )
    parser.add_argument(
        "--vehicle-width-m",
        type=float,
        default=DEFAULT_WIDTH_M,
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        if arguments.output.expanduser().exists():
            raise FileExistsError(
                f"refusing to overwrite existing output: {arguments.output}"
            )
        evaluation_path = arguments.evaluation.resolve(strict=True)
        manifest_path = arguments.manifest.resolve(strict=True)
        bag_path = arguments.bag.resolve(strict=True)
        evaluation = _load_json_object(evaluation_path, "evaluation")
        (
            frames,
            latencies,
            total_latencies,
            diagnostics,
            segmentation_diagnostics,
        ) = read_detection_bag(bag_path, SCAN_END_TEMPORAL_CONTRACT)
        report = build_report(
            frames,
            evaluation,
            diagnostics,
            arguments.threshold,
            length_m=arguments.vehicle_length_m,
            width_m=arguments.vehicle_width_m,
        )
        report["inputs"] = {
            "bag": str(bag_path),
            "evaluation": str(evaluation_path),
            "evaluation_sha256": sha256_file(evaluation_path),
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "detection_frames": len(frames),
            "stage_b_latency_samples": len(latencies),
            "stage_b_total_latency_samples": len(total_latencies),
            "stage_b_diagnostic_samples": len(diagnostics),
            "stage_a_diagnostic_samples": len(segmentation_diagnostics),
        }
        report["result_binding"] = load_canonical_result_binding(
            manifest_path,
            result_bag=bag_path,
            semantic_stamps=[int(frame.stamp_ns) for frame in frames],
            upstream_reports=(("evaluation", evaluation),),
        )
        destination = write_report_exclusive(arguments.output, report)
        print(
            json.dumps(
                {
                    "output": str(destination),
                    "result_binding": report["result_binding"],
                    "thresholds": report["configuration"]["thresholds"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
