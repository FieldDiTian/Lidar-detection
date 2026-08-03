#!/usr/bin/env python3
"""Report paper-aligned Section V metrics for one continuous live replay.

The live monitor already contains compact, read-only samples of the id=10
transponder reference and the Stage B/C outputs.  This evaluator joins those
samples with EGO ``/localization/global/odom`` from the original information
MCAP.  Neither reference stream is published or made available to A/B/C; it is
used only after replay for geometric association and scoring.

This script intentionally does not emit a Section V pass/fail verdict.  The
paper publishes probability curves and signed error distributions, while the
repository's numerical acceptance checks are project gates.  Empty distance
cohorts are therefore ``NOT_OBSERVABLE`` rather than successful.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from evaluate_stage_a_opponent_proxy import (
    EGO_CHILD_FRAME_ID,
    EGO_ODOM_TOPIC,
    MAP_FRAME_ID,
    _open_reader,
    _ros_imports,
    quaternion_yaw,
    ros_stamp_ns,
)
from evaluate_stage_b_pose import (
    Pose2,
    PoseSample,
    _deduplicate,
    _distribution,
    _interpolate_ordered_with_side_gate,
    target_cg_in_base,
    wilson_interval,
)


GT_SAMPLE_FIELDS = (
    "stamp_ns",
    "map_x_m",
    "map_y_m",
    "map_yaw_rad",
    "body_speed_mps",
)
STAGE_B_FRAME_FIELDS = (
    "header_stamp_ns",
    "detections[measurement_stamp_ns,map_x_m,map_y_m,map_yaw_rad,"
    "base_x_m,base_y_m,base_yaw_rad,measurement_time_offset_s,"
    "cluster_label,point_count]",
)
STAGE_C_FRAME_FIELDS = (
    "header_stamp_ns",
    "tracks[track_epoch,track_id,map_x_m,map_y_m,speed_mps,course_rad,"
    "yaw_rate_radps,lifecycle_code,associated,kinematics_initialized,"
    "source_index,consecutive_misses,age_iterations,total_hits]",
)


class ContractError(RuntimeError):
    """Raised when compact evidence does not match the frozen wire contract."""


def _finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _require_record(value: Any, length: int, label: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ContractError(f"{label} must contain exactly {length} fields")
    return value


def _validate_field_contract(
    compact: Mapping[str, Any], key: str, expected: Sequence[str]
) -> None:
    actual = compact.get(key)
    if not isinstance(actual, list) or tuple(actual) != tuple(expected):
        raise ContractError(
            f"compact_sequences.{key} differs from the expected contract"
        )


def _normalize_target_samples(
    raw_samples: Any,
) -> tuple[list[PoseSample], list[PoseSample]]:
    if not isinstance(raw_samples, list):
        raise ContractError("compact_sequences.gt_samples must be a list")
    by_stamp: dict[int, tuple[float, float, float, float]] = {}
    for index, raw in enumerate(raw_samples):
        sample = _require_record(raw, 5, f"gt_samples[{index}]")
        stamp_ns = int(sample[0])
        if stamp_ns < 0:
            raise ContractError("GT stamps must be non-negative")
        values = tuple(
            _finite(sample[position], f"gt_samples[{index}][{position}]")
            for position in range(1, 5)
        )
        previous = by_stamp.get(stamp_ns)
        if previous is not None and previous != values:
            raise ContractError(f"conflicting GT samples share stamp {stamp_ns}")
        by_stamp[stamp_ns] = values
    if not by_stamp:
        raise ContractError("compact_sequences contains no GT samples")

    poses: list[PoseSample] = []
    # Reuse the exact Stage-B pose interpolator for the scalar speed channel by
    # storing speed in Pose2.x.  The two zero channels are never consumed.
    speeds: list[PoseSample] = []
    for stamp_ns in sorted(by_stamp):
        x, y, yaw, speed = by_stamp[stamp_ns]
        poses.append(PoseSample(stamp_ns, Pose2(x=x, y=y, yaw=yaw)))
        speeds.append(PoseSample(stamp_ns, Pose2(x=speed, y=0.0, yaw=0.0)))
    return poses, speeds


def _normalize_stage_b_frames(raw_frames: Any) -> list[list[Any]]:
    if not isinstance(raw_frames, list):
        raise ContractError("compact_sequences.stage_b_frames must be a list")
    output: list[list[Any]] = []
    previous_stamp = -1
    for frame_index, raw_frame in enumerate(raw_frames):
        frame = _require_record(raw_frame, 2, f"stage_b_frames[{frame_index}]")
        header_ns = int(frame[0])
        if header_ns <= previous_stamp:
            raise ContractError("Stage B header stamps must be strictly increasing")
        previous_stamp = header_ns
        if not isinstance(frame[1], list):
            raise ContractError("Stage B detections must be a list")
        detections: list[list[Any]] = []
        for detection_index, raw_detection in enumerate(frame[1]):
            label = f"stage_b_frames[{frame_index}].detections[{detection_index}]"
            detection = _require_record(raw_detection, 10, label)
            measurement_ns = int(detection[0])
            if measurement_ns < 0:
                raise ContractError(f"{label} has a negative measurement stamp")
            numeric = [
                _finite(detection[position], f"{label}[{position}]")
                for position in range(1, 8)
            ]
            expected_measurement_ns = header_ns + int(
                round(numeric[6] * 1.0e9)
            )
            if abs(measurement_ns - expected_measurement_ns) > 1:
                raise ContractError(
                    f"{label} measurement stamp differs from header plus offset"
                )
            detections.append(
                [
                    measurement_ns,
                    *numeric,
                    int(detection[8]),
                    int(detection[9]),
                ]
            )
        output.append([header_ns, detections])
    if not output:
        raise ContractError("compact_sequences contains no Stage B frames")
    return output


def _normalize_stage_c_frames(raw_frames: Any) -> list[list[Any]]:
    if not isinstance(raw_frames, list):
        raise ContractError(
            "compact_sequences.stage_c_confirmed_frames must be a list"
        )
    output: list[list[Any]] = []
    previous_stamp = -1
    for frame_index, raw_frame in enumerate(raw_frames):
        frame = _require_record(raw_frame, 2, f"stage_c_frames[{frame_index}]")
        header_ns = int(frame[0])
        if header_ns <= previous_stamp:
            raise ContractError("Stage C header stamps must be strictly increasing")
        previous_stamp = header_ns
        if not isinstance(frame[1], list):
            raise ContractError("Stage C tracks must be a list")
        tracks: list[list[Any]] = []
        identities: set[tuple[int, int]] = set()
        for track_index, raw_track in enumerate(frame[1]):
            label = f"stage_c_frames[{frame_index}].tracks[{track_index}]"
            track = _require_record(raw_track, 14, label)
            epoch = int(track[0])
            track_id = int(track[1])
            identity = (epoch, track_id)
            if track_id <= 0 or identity in identities:
                raise ContractError(f"{label} has an invalid/duplicate identity")
            identities.add(identity)
            numeric = [
                _finite(track[position], f"{label}[{position}]")
                for position in range(2, 7)
            ]
            lifecycle = int(track[7])
            associated = int(track[8])
            kinematics_initialized = int(track[9])
            if lifecycle != 1:
                raise ContractError(
                    "stage_c_confirmed_frames contains a non-confirmed track"
                )
            if associated not in (0, 1) or kinematics_initialized != 1:
                raise ContractError(f"{label} has an invalid confirmed state")
            tracks.append(
                [
                    epoch,
                    track_id,
                    *numeric,
                    lifecycle,
                    associated,
                    kinematics_initialized,
                    int(track[10]),
                    int(track[11]),
                    int(track[12]),
                    int(track[13]),
                ]
            )
        output.append([header_ns, tracks])
    return output


def _prepare_compact_sequences(
    compact: Mapping[str, Any],
) -> tuple[list[list[Any]], list[list[Any]], list[PoseSample], list[PoseSample]]:
    _validate_field_contract(compact, "gt_sample_fields", GT_SAMPLE_FIELDS)
    _validate_field_contract(
        compact, "stage_b_frame_fields", STAGE_B_FRAME_FIELDS
    )
    _validate_field_contract(
        compact, "stage_c_frame_fields", STAGE_C_FRAME_FIELDS
    )
    stage_b_frames = _normalize_stage_b_frames(compact.get("stage_b_frames"))
    stage_c_frames = _normalize_stage_c_frames(
        compact.get("stage_c_confirmed_frames")
    )
    if [frame[0] for frame in stage_c_frames] != [
        frame[0] for frame in stage_b_frames
    ]:
        raise ContractError(
            "Stage B and confirmed Stage C frame stamps are not identical"
        )
    target_poses, target_speeds = _normalize_target_samples(
        compact.get("gt_samples")
    )
    return stage_b_frames, stage_c_frames, target_poses, target_speeds


def read_ego_odom_samples(
    raw_bag: Path,
    start_ns: int,
    end_ns: int,
    *,
    margin_s: float = 2.0,
) -> list[PoseSample]:
    """Read only EGO odometry from the original information MCAP."""

    if end_ns < start_ns:
        raise ValueError("end_ns must not precede start_ns")
    if not math.isfinite(margin_s) or margin_s < 0.0:
        raise ValueError("margin_s must be finite and non-negative")
    reader, topic_types, deserialize_message, get_message = _open_reader(
        raw_bag
    )
    expected_type = "nav_msgs/msg/Odometry"
    actual_type = topic_types.get(EGO_ODOM_TOPIC)
    if actual_type != expected_type:
        raise ContractError(
            f"{EGO_ODOM_TOPIC} has type {actual_type!r}, expected "
            f"{expected_type}"
        )
    try:
        message_class = get_message(expected_type)
    except Exception as error:
        raise RuntimeError(
            f"cannot load {expected_type}; source the ROS 2 environment"
        ) from error

    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(rosbag2_py.StorageFilter(topics=[EGO_ODOM_TOPIC]))
    margin_ns = int(round(margin_s * 1.0e9))
    reader.seek(max(0, int(start_ns) - margin_ns))
    samples: list[PoseSample] = []
    try:
        while reader.has_next():
            topic, serialized, bag_stamp_ns = reader.read_next()
            if int(bag_stamp_ns) > int(end_ns) + margin_ns:
                break
            if topic != EGO_ODOM_TOPIC:
                continue
            message = deserialize_message(serialized, message_class)
            if str(message.header.frame_id) != MAP_FRAME_ID:
                raise ContractError("ego odometry parent frame must be map")
            if str(message.child_frame_id) != EGO_CHILD_FRAME_ID:
                raise ContractError("ego odometry child frame must be cg")
            stamp_ns = ros_stamp_ns(message.header.stamp)
            x = _finite(message.pose.pose.position.x, "ego map_x")
            y = _finite(message.pose.pose.position.y, "ego map_y")
            yaw = _finite(
                quaternion_yaw(message.pose.pose.orientation), "ego map_yaw"
            )
            samples.append(PoseSample(stamp_ns, Pose2(x=x, y=y, yaw=yaw)))
    except ContractError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize {EGO_ODOM_TOPIC} from {raw_bag}: {error}"
        ) from error
    ordered = _deduplicate(samples)
    if not ordered:
        raise ContractError(
            f"{raw_bag} contains no {EGO_ODOM_TOPIC} samples near replay"
        )
    return ordered


def _wilson_json(successes: int, total: int) -> list[float | None]:
    if total <= 0:
        return [None, None]
    lower, upper = wilson_interval(successes, total)
    return [lower, upper]


def _probability(successes: int, total: int) -> float | None:
    return successes / total if total else None


def _rotate_map_error_to_local(
    dx: float, dy: float, ego_yaw: float
) -> tuple[float, float]:
    cosine = math.cos(ego_yaw)
    sine = math.sin(ego_yaw)
    return cosine * dx + sine * dy, -sine * dx + cosine * dy


def _signed_error_report(
    map_x: Sequence[float],
    map_y: Sequence[float],
    local_x: Sequence[float],
    local_y: Sequence[float],
) -> dict[str, Any]:
    map_count = len(map_x)
    local_count = len(local_x)
    if len(map_y) != map_count or len(local_y) != local_count:
        raise ContractError("Figure 12 position error axis channels differ")
    return {
        "status": "OBSERVED" if map_count else "NOT_OBSERVABLE",
        "samples": map_count,
        "map_samples": map_count,
        "local_samples": local_count,
        "local_reference_status": (
            "OBSERVED" if local_count else "NOT_OBSERVABLE"
        ),
        "signed_map_position_error_m": {
            "x": _distribution(map_x),
            "y": _distribution(map_y),
        },
        "signed_local_position_error_m": {
            "x": _distribution(local_x),
            "y": _distribution(local_y),
        },
    }


def evaluate_compact_sequences(
    compact: Mapping[str, Any],
    ego_samples: Sequence[PoseSample],
    *,
    association_gate_m: float = 5.0,
    target_maximum_side_gap_s: float = 0.25,
    measurement_target_maximum_side_gap_s: float = 0.40,
    ego_maximum_side_gap_s: float = 0.020,
    ego_rear_to_cg_x_m: float = 1.248,
) -> dict[str, Any]:
    """Evaluate continuous compact output using offline references only."""

    for name, value in (
        ("association_gate_m", association_gate_m),
        ("target_maximum_side_gap_s", target_maximum_side_gap_s),
        (
            "measurement_target_maximum_side_gap_s",
            measurement_target_maximum_side_gap_s,
        ),
        ("ego_maximum_side_gap_s", ego_maximum_side_gap_s),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(ego_rear_to_cg_x_m):
        raise ValueError("ego_rear_to_cg_x_m must be finite")

    (
        stage_b_frames,
        stage_c_frames,
        target_poses,
        target_speeds,
    ) = _prepare_compact_sequences(compact)
    ordered_ego = _deduplicate(ego_samples)
    if not ordered_ego:
        raise ContractError("ego odometry sample sequence is empty")
    for sample in ordered_ego:
        if sample.stamp_ns < 0 or not all(
            math.isfinite(value)
            for value in (sample.pose.x, sample.pose.y, sample.pose.yaw)
        ):
            raise ContractError("ego odometry samples must be finite")

    target_stamps = [sample.stamp_ns for sample in target_poses]
    speed_stamps = [sample.stamp_ns for sample in target_speeds]
    ego_stamps = [sample.stamp_ns for sample in ordered_ego]
    bins: dict[str, dict[str, Any]] = {
        f"[{lower},{lower + 10})": {
            "denominator": "S_ref",
            "S_ref": 0,
            "stage_b_detected": 0,
            "stage_c_confirmed": 0,
        }
        for lower in range(-100, 100, 10)
    }

    rejection_reasons: Counter[str] = Counter()
    s_ref = 0
    s_meas = 0
    s_track = 0
    s_pair = 0
    binned_s_ref = 0
    previous_track_uid: tuple[int, int] | None = None

    all_b_map_x: list[float] = []
    all_b_map_y: list[float] = []
    all_b_local_x: list[float] = []
    all_b_local_y: list[float] = []
    all_c_map_x: list[float] = []
    all_c_map_y: list[float] = []
    all_c_local_x: list[float] = []
    all_c_local_y: list[float] = []
    paired_b_map_x: list[float] = []
    paired_b_map_y: list[float] = []
    paired_b_local_x: list[float] = []
    paired_b_local_y: list[float] = []
    paired_c_map_x: list[float] = []
    paired_c_map_y: list[float] = []
    paired_c_local_x: list[float] = []
    paired_c_local_y: list[float] = []
    speed_signed: list[float] = []
    forward_75_to_85 = {"S_ref": 0, "stage_b_detected": 0, "stage_c_confirmed": 0}

    for stage_b_frame, stage_c_frame in zip(stage_b_frames, stage_c_frames):
        header_ns = int(stage_b_frame[0])
        target_at_header = _interpolate_ordered_with_side_gate(
            target_poses,
            target_stamps,
            header_ns,
            target_maximum_side_gap_s,
        )
        ego_at_header = _interpolate_ordered_with_side_gate(
            ordered_ego,
            ego_stamps,
            header_ns,
            ego_maximum_side_gap_s,
        )
        if target_at_header.pose is None:
            rejection_reasons[f"target_{target_at_header.reason}"] += 1
            continue
        if ego_at_header.pose is None:
            rejection_reasons[f"ego_{ego_at_header.reason}"] += 1
            continue
        target_speed = _interpolate_ordered_with_side_gate(
            target_speeds,
            speed_stamps,
            header_ns,
            target_maximum_side_gap_s,
        )
        if target_speed.pose is None:
            rejection_reasons[f"speed_{target_speed.reason}"] += 1
            continue

        s_ref += 1
        target_map = target_at_header.pose
        ego_map = ego_at_header.pose
        target_local = target_cg_in_base(
            ego_map, target_map, ego_rear_to_cg_x_m
        )
        bin_label: str | None = None
        if -100.0 <= target_local.x < 100.0:
            lower = int(math.floor(target_local.x / 10.0) * 10)
            bin_label = f"[{lower},{lower + 10})"
            bins[bin_label]["S_ref"] += 1
            binned_s_ref += 1

        detection_match: tuple[list[Any], Pose2, Pose2] | None = None
        detection_candidates: list[
            tuple[float, int, list[Any], Pose2, Pose2]
        ] = []
        for detection_index, detection in enumerate(stage_b_frame[1]):
            measurement_ns = int(detection[0])
            measurement_target = _interpolate_ordered_with_side_gate(
                target_poses,
                target_stamps,
                measurement_ns,
                measurement_target_maximum_side_gap_s,
            )
            if measurement_target.pose is None:
                continue
            # Stage A deskews every point into the common scan-end/header
            # base frame.  The moving target is sampled at measurement time,
            # but using ego(t_measurement) here would express truth in a
            # different frame from detection.base_x/base_y.
            measurement_target_local = target_cg_in_base(
                ego_map,
                measurement_target.pose,
                ego_rear_to_cg_x_m,
            )
            distance = math.hypot(
                float(detection[1]) - measurement_target.pose.x,
                float(detection[2]) - measurement_target.pose.y,
            )
            if distance <= association_gate_m:
                detection_candidates.append(
                    (
                        distance,
                        detection_index,
                        detection,
                        measurement_target.pose,
                        measurement_target_local,
                    )
                )
        if detection_candidates:
            _, _, detection, reference_map, reference_local = min(
                detection_candidates, key=lambda candidate: candidate[:2]
            )
            detection_match = (detection, reference_map, reference_local)
            s_meas += 1
            b_dx = float(detection[1]) - reference_map.x
            b_dy = float(detection[2]) - reference_map.y
            all_b_map_x.append(b_dx)
            all_b_map_y.append(b_dy)
            b_local_x = float(detection[4]) - reference_local.x
            b_local_y = float(detection[5]) - reference_local.y
            all_b_local_x.append(b_local_x)
            all_b_local_y.append(b_local_y)
            if bin_label is not None:
                bins[bin_label]["stage_b_detected"] += 1

        track_candidates: list[
            tuple[float, int, int, list[Any]]
        ] = []
        for track in stage_c_frame[1]:
            distance = math.hypot(
                float(track[2]) - target_map.x,
                float(track[3]) - target_map.y,
            )
            if distance <= association_gate_m:
                track_candidates.append(
                    (distance, int(track[0]), int(track[1]), track)
                )
        track_match: list[Any] | None = None
        if track_candidates:
            retained = next(
                (
                    candidate
                    for candidate in track_candidates
                    if (candidate[1], candidate[2]) == previous_track_uid
                ),
                None,
            )
            selected = retained or min(
                track_candidates, key=lambda candidate: candidate[:3]
            )
            track_match = selected[3]
            previous_track_uid = (selected[1], selected[2])
            s_track += 1
            c_dx = float(track_match[2]) - target_map.x
            c_dy = float(track_match[3]) - target_map.y
            c_local_x, c_local_y = _rotate_map_error_to_local(
                c_dx, c_dy, ego_map.yaw
            )
            all_c_map_x.append(c_dx)
            all_c_map_y.append(c_dy)
            all_c_local_x.append(c_local_x)
            all_c_local_y.append(c_local_y)
            speed_signed.append(
                float(track_match[4]) - float(target_speed.pose.x)
            )
            if bin_label is not None:
                bins[bin_label]["stage_c_confirmed"] += 1

        if detection_match is not None and track_match is not None:
            s_pair += 1
            detection, reference_map, reference_local = detection_match
            paired_b_map_x.append(float(detection[1]) - reference_map.x)
            paired_b_map_y.append(float(detection[2]) - reference_map.y)
            paired_b_local_x.append(
                float(detection[4]) - reference_local.x
            )
            paired_b_local_y.append(
                float(detection[5]) - reference_local.y
            )
            paired_dx = float(track_match[2]) - target_map.x
            paired_dy = float(track_match[3]) - target_map.y
            paired_local_x, paired_local_y = _rotate_map_error_to_local(
                paired_dx, paired_dy, ego_map.yaw
            )
            paired_c_map_x.append(paired_dx)
            paired_c_map_y.append(paired_dy)
            paired_c_local_x.append(paired_local_x)
            paired_c_local_y.append(paired_local_y)

        if 75.0 <= target_local.x <= 85.0:
            forward_75_to_85["S_ref"] += 1
            forward_75_to_85["stage_b_detected"] += int(
                detection_match is not None
            )
            forward_75_to_85["stage_c_confirmed"] += int(
                track_match is not None
            )

    for value in bins.values():
        eligible = int(value["S_ref"])
        detected = int(value["stage_b_detected"])
        tracked = int(value["stage_c_confirmed"])
        value.update(
            {
                "status": "OBSERVED" if eligible else "NOT_OBSERVABLE",
                "stage_b_detection_probability": _probability(
                    detected, eligible
                ),
                "stage_b_detection_wilson_95": _wilson_json(
                    detected, eligible
                ),
                "stage_c_confirmed_tracking_probability": _probability(
                    tracked, eligible
                ),
                "stage_c_tracking_wilson_95": _wilson_json(
                    tracked, eligible
                ),
            }
        )

    reach_ref = int(forward_75_to_85["S_ref"])
    forward_75_to_85.update(
        {
            "status": "OBSERVED" if reach_ref else "NOT_OBSERVABLE",
            "stage_b_detection_probability": _probability(
                int(forward_75_to_85["stage_b_detected"]), reach_ref
            ),
            "stage_b_detection_wilson_95": _wilson_json(
                int(forward_75_to_85["stage_b_detected"]), reach_ref
            ),
            "stage_c_confirmed_tracking_probability": _probability(
                int(forward_75_to_85["stage_c_confirmed"]), reach_ref
            ),
            "stage_c_tracking_wilson_95": _wilson_json(
                int(forward_75_to_85["stage_c_confirmed"]), reach_ref
            ),
        }
    )

    paired_stage_b = _signed_error_report(
        paired_b_map_x,
        paired_b_map_y,
        paired_b_local_x,
        paired_b_local_y,
    )
    paired_stage_c = _signed_error_report(
        paired_c_map_x,
        paired_c_map_y,
        paired_c_local_x,
        paired_c_local_y,
    )
    speed_status = "OBSERVED" if speed_signed else "NOT_OBSERVABLE"
    figure_status = (
        "NOT_OBSERVABLE"
        if not paired_b_map_x and not paired_c_map_x and not speed_signed
        else "DESCRIPTIVE_METRICS_REPORTED"
    )
    paper_status = (
        "DESCRIPTIVE_METRICS_REPORTED" if s_ref else "NOT_OBSERVABLE"
    )

    return {
        "schema_version": 1,
        "artifact_kind": "full_continuous_section_v_offline_evaluation",
        "scope": {
            "replay": "one complete continuous online A->B->C replay",
            "ground_truth_usage": "offline_evaluation_only",
            "ground_truth_used_online": False,
            "algorithm_input_topics": [],
            "target_reference": (
                "compact_sequences.gt_samples, SOURCE_TRANSPONDER id=10"
            ),
            "ego_reference": (
                f"original information MCAP {EGO_ODOM_TOPIC}"
            ),
            "open_world_limit": (
                "id=10 is not exhaustive scene truth; unmatched outputs are "
                "not semantic false positives"
            ),
        },
        "classification": {
            "project_gate": {
                "metric_family": "PROJECT_GATE",
                "status": "NOT_EVALUATED",
                "passed": None,
                "reason": (
                    "project engineering acceptance remains in the staged "
                    "A/B/C assessors and is not inferred from paper plots"
                ),
            },
            "paper_section_v": {
                "metric_family": "PAPER_SECTION_V_DESCRIPTIVE_METRIC",
                "status": paper_status,
                "hard_pass_claimed": False,
                "reason": (
                    "Section V provides probability/error distributions, not "
                    "a Laguna-wide numerical pass gate"
                ),
            },
        },
        "parameters": {
            "association_gate_m": association_gate_m,
            "target_maximum_side_gap_s": target_maximum_side_gap_s,
            "measurement_target_maximum_side_gap_s": (
                measurement_target_maximum_side_gap_s
            ),
            "ego_maximum_side_gap_s": ego_maximum_side_gap_s,
            "ego_rear_to_cg_x_m": ego_rear_to_cg_x_m,
            "signed_longitudinal_bin_width_m": 10,
            "signed_longitudinal_domain_m": "[-100,100)",
        },
        "scan_sets": {
            "S_all": len(stage_b_frames),
            "S_ref": s_ref,
            "S_meas": s_meas,
            "S_track": s_track,
            "S_pair": s_pair,
            "definitions": {
                "S_ref": (
                    "header stamp has independently bracketed id=10 pose, "
                    "direct speed, and ego odometry; no result-side gate"
                ),
                "S_meas": "S_ref with a Stage B target-family match <= gate",
                "S_track": (
                    "S_ref with a confirmed Stage C track match <= gate"
                ),
                "S_pair": "S_meas intersection S_track at one header stamp",
            },
        },
        "reference_coverage": {
            "status": "OBSERVED" if s_ref else "NOT_OBSERVABLE",
            "S_all": len(stage_b_frames),
            "S_ref": s_ref,
            "S_ref_fraction": _probability(s_ref, len(stage_b_frames)),
            "binned_S_ref": binned_s_ref,
            "outside_signed_longitudinal_domain_S_ref": s_ref - binned_s_ref,
            "unresolved_by_reason": dict(sorted(rejection_reasons.items())),
            "stage_b_local_reference": {
                "coordinate_frame": "scan_end_header_base_link",
                "target_sample_time": "measurement_stamp",
                "ego_sample_time": "header_stamp",
                "matched_map_samples": s_meas,
                "matched_local_samples": s_meas,
            },
        },
        "figure_11": {
            "metric_kind": "PAPER_SECTION_V_DESCRIPTIVE_METRIC",
            "denominator": "S_ref",
            "signed_longitudinal_x_bins_m": bins,
            "forward_75_to_85_m": {
                **forward_75_to_85,
                "hard_pass_claimed": False,
                "claim_limit": (
                    "recording-specific observability only; empty coverage is "
                    "NOT_OBSERVABLE"
                ),
            },
        },
        "figure_12": {
            "metric_kind": "PAPER_SECTION_V_DESCRIPTIVE_METRIC",
            "status": figure_status,
            "hard_pass_claimed": False,
            "distribution_contract": (
                "signed axes retain sign; central 95 percent is q2_5..q97_5"
            ),
            "position_selection": "S_pair only for like-for-like comparison",
            "stage_b_detection": paired_stage_b,
            "stage_c_confirmed_tracking": paired_stage_c,
            "stage_c_speed": {
                "status": speed_status,
                "selection": "S_track with aligned direct body-speed reference",
                "samples": len(speed_signed),
                "signed_error_mps": _distribution(speed_signed),
                "absolute_error_mps": _distribution(
                    [abs(value) for value in speed_signed]
                ),
            },
            "all_matched_advisory": {
                "stage_b_detection": _signed_error_report(
                    all_b_map_x,
                    all_b_map_y,
                    all_b_local_x,
                    all_b_local_y,
                ),
                "stage_c_confirmed_tracking": _signed_error_report(
                    all_c_map_x,
                    all_c_map_y,
                    all_c_local_x,
                    all_c_local_y,
                ),
            },
        },
    }


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _stat_inventory(path: Path) -> dict[str, Any]:
    """Recreate the monitor's path/size/mtime inventory without bag reads."""

    resolved = path.resolve(strict=True)
    if resolved.is_file():
        files = [resolved]
        root = resolved.parent
    elif resolved.is_dir():
        files = sorted(value for value in resolved.rglob("*") if value.is_file())
        root = resolved
    else:
        raise ContractError(f"raw bag is not a file or directory: {resolved}")
    records = [
        {
            "relative_path": (
                value.name
                if resolved.is_file()
                else str(value.relative_to(root))
            ),
            "size_bytes": int(value.stat().st_size),
            "mtime_ns": int(value.stat().st_mtime_ns),
        }
        for value in files
    ]
    if not records:
        raise ContractError(f"raw bag contains no files: {resolved}")
    canonical = json.dumps(
        records, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "path": str(resolved),
        "identity_scope": "resolved path plus recursive file size/mtime inventory",
        "file_count": len(records),
        "total_size_bytes": sum(record["size_bytes"] for record in records),
        "inventory_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": records,
    }


def _validate_monitor_and_raw_binding(
    monitor: Mapping[str, Any], raw_bag: Path
) -> dict[str, Any]:
    if monitor.get("schema_version") != 3:
        raise ContractError("full monitor schema_version must be 3")
    if (
        monitor.get("artifact_kind")
        != "lidar_detection_full_live_online_evidence"
    ):
        raise ContractError("input is not a full live online evidence monitor")
    if monitor.get("accepted_complete_online_evidence") is not True:
        raise ContractError("full monitor is not accepted complete online evidence")
    classification = monitor.get("completion_classification")
    if classification == "PASS":
        if monitor.get("strict_complete_online_evidence") is not True:
            raise ContractError("PASS monitor lacks strict-complete evidence")
    elif classification == "SOURCE_LIMITED_COMPLETE":
        if monitor.get("source_limited_complete_online_evidence") is not True:
            raise ContractError(
                "source-limited monitor lacks source-limited-complete evidence"
            )
    else:
        raise ContractError(
            "monitor completion must be PASS or SOURCE_LIMITED_COMPLETE"
        )
    if monitor.get("result_bag_created") is not False:
        raise ContractError("full monitor must bind a live-only run without result bag")
    if monitor.get("monitor_contract_errors") != []:
        raise ContractError("full monitor contains contract errors")

    bindings = _require_mapping(monitor.get("bindings"), "monitor.bindings")
    if bindings.get("raw_bag_inventory_unchanged") is not True:
        raise ContractError("monitor did not prove raw bag inventory stability")
    inputs = _require_mapping(bindings.get("inputs"), "monitor.bindings.inputs")
    recorded_raw = _require_mapping(
        inputs.get("raw_bag"), "monitor.bindings.inputs.raw_bag"
    )
    current_raw = _stat_inventory(raw_bag)
    if recorded_raw.get("path") != current_raw["path"]:
        raise ContractError(
            "supplied raw bag resolved path differs from monitor binding"
        )
    for key in (
        "identity_scope",
        "file_count",
        "total_size_bytes",
        "inventory_sha256",
        "files",
    ):
        if recorded_raw.get(key) != current_raw[key]:
            raise ContractError(f"raw bag recorded {key} differs from current state")

    repository_start = _require_mapping(
        bindings.get("repository_start"), "monitor.bindings.repository_start"
    )
    repository_end = _require_mapping(
        bindings.get("repository_end"), "monitor.bindings.repository_end"
    )
    start_head = str(repository_start.get("head", ""))
    end_head = str(repository_end.get("head", ""))
    if (
        len(start_head) != 40
        or any(value not in "0123456789abcdef" for value in start_head)
        or start_head != end_head
    ):
        raise ContractError("monitor repository HEAD is invalid or changed")
    if repository_start.get("path") != repository_end.get("path"):
        raise ContractError("monitor repository path changed during replay")
    return {
        "monitor_schema_version": 3,
        "monitor_artifact_kind": monitor["artifact_kind"],
        "monitor_completion_classification": classification,
        "monitor_accepted_complete_online_evidence": True,
        "raw_bag": current_raw,
        "monitor_repository": {
            "path": repository_end.get("path"),
            "head": end_head,
            "start_worktree_clean": repository_start.get("worktree_clean"),
            "end_worktree_clean": repository_end.get("worktree_clean"),
        },
    }


def evaluate_files(
    monitor_path: Path,
    raw_bag: Path,
    **parameters: Any,
) -> dict[str, Any]:
    resolved_monitor = monitor_path.resolve(strict=True)
    monitor_bytes = resolved_monitor.read_bytes()
    monitor_identity = {
        "path": str(resolved_monitor),
        "size_bytes": len(monitor_bytes),
        "sha256": hashlib.sha256(monitor_bytes).hexdigest(),
    }
    evaluator_path = Path(__file__).resolve(strict=True)
    evaluator_bytes = evaluator_path.read_bytes()
    evaluator_identity = {
        "path": str(evaluator_path),
        "size_bytes": len(evaluator_bytes),
        "sha256": hashlib.sha256(evaluator_bytes).hexdigest(),
    }
    monitor = json.loads(monitor_bytes)
    del monitor_bytes
    if not isinstance(monitor, Mapping):
        raise ContractError("full monitor JSON root must be an object")
    evidence_binding = _validate_monitor_and_raw_binding(monitor, raw_bag)
    compact = monitor.get("compact_sequences")
    if not isinstance(compact, Mapping):
        raise ContractError("full monitor JSON has no compact_sequences object")
    stage_b_frames = compact.get("stage_b_frames")
    if not isinstance(stage_b_frames, list) or not stage_b_frames:
        raise ContractError("compact_sequences has no Stage B frames")
    first_frame = _require_record(stage_b_frames[0], 2, "first Stage B frame")
    last_frame = _require_record(stage_b_frames[-1], 2, "last Stage B frame")
    ego_samples = read_ego_odom_samples(
        raw_bag,
        int(first_frame[0]),
        int(last_frame[0]),
    )
    report = evaluate_compact_sequences(compact, ego_samples, **parameters)
    report["inputs"] = {
        "full_monitor_json": str(monitor_path.resolve()),
        "raw_information_mcap": str(raw_bag.resolve()),
        "raw_topic_read": EGO_ODOM_TOPIC,
        "monitor_compact_sequences_only": True,
    }
    report["evidence_binding"] = {
        **evidence_binding,
        "full_monitor_json": monitor_identity,
        "evaluator": evaluator_identity,
    }
    return report


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor", type=Path, required=True)
    parser.add_argument("--raw-bag", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--association-gate-m", type=float, default=5.0)
    parser.add_argument(
        "--target-maximum-side-gap-s", type=float, default=0.25
    )
    parser.add_argument(
        "--measurement-target-maximum-side-gap-s",
        type=float,
        default=0.40,
    )
    parser.add_argument("--ego-maximum-side-gap-s", type=float, default=0.020)
    parser.add_argument("--ego-rear-to-cg-x-m", type=float, default=1.248)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        report = evaluate_files(
            arguments.monitor,
            arguments.raw_bag,
            association_gate_m=arguments.association_gate_m,
            target_maximum_side_gap_s=(
                arguments.target_maximum_side_gap_s
            ),
            measurement_target_maximum_side_gap_s=(
                arguments.measurement_target_maximum_side_gap_s
            ),
            ego_maximum_side_gap_s=arguments.ego_maximum_side_gap_s,
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
        )
        serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if arguments.output is None:
            sys.stdout.write(serialized)
        else:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            with arguments.output.open("w", encoding="utf-8") as stream:
                stream.write(serialized)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
