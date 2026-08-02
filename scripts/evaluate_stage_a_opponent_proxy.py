#!/usr/bin/env python3
"""Evaluate Stage A clusters against an opponent-pose-aligned proxy.

This evaluator deliberately does *not* call the transponder-derived opponent
pose point-level ground truth.  The raw Laguna recording only provides the
opponent CG pose and heading, not semantic membership for individual LiDAR
returns.  The metrics below therefore answer a narrower, reproducible
question:

*Do non-ground labels inside a fixed opponent-aligned prism retain enough
vehicle evidence without a cluster visibly extending into the surrounding
scene?*

Consistent with the Figure 10 discussion, over-segmentation is allowed:
several significant clusters may cover one vehicle because the downstream
detection stage can merge them.  ``dominant_share`` is therefore reported
only as an advisory diagnostic and is never an acceptance gate.  Frames with
fewer than 100 ROI points by default are evidence-insufficient and are not
judged for probable cluster mixing.

The Stage A output cloud is deskewed to ``base_link`` at its scan-end header
stamp, while its FLOAT64 ``timestamp`` field preserves every point's capture
time relative to that header.  The opponent pose is therefore interpolated at
each point capture time and expressed in the common scan-end ego frame.  A
point whose timestamp is invalid, unbracketed, or covered only by an excessive
reference bracket is excluded from all ROI and cluster evidence rather than
falling back to the scan-end opponent pose.

The raw bag's
``/localization/global/odom`` reports ``map -> cg`` while AV24 has
``base_link -> cg = [1.248, 0, 0.077]`` and ``base_link`` coincident with the
rear axle.  ``race_common``'s ``cast_transponder_interface`` likewise creates
the transponder position directly from the opponent
``VehicleKinematicState.pose``.  This script therefore shifts both vehicles'
CG poses rearward by the planar 1.248 m offset, interpolates ego at the scan-end
header and the target at each point's semantic capture stamp, and rejects
interpolation brackets wider than 0.25 s by default.

Exit codes:

* 0: all configured proxy gates pass;
* 2: evaluation completed but one or more acceptance gates failed;
* 1: input, ROS environment, or deserialization error.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


SEGMENTED_TOPIC = "/lidar_detection/segmented_points"
TARGET_TOPIC = "/perception/tracked_objects"
EGO_ODOM_TOPIC = "/localization/global/odom"
SOURCE_TRANSPONDER = 1
REPORT_SCHEMA_VERSION = 2
MAP_FRAME_ID = "map"
EGO_CHILD_FRAME_ID = "cg"
QUATERNION_NORM_TOLERANCE = 1.0e-3


@dataclass(frozen=True)
class Pose2:
    """A planar pose."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class PoseSample:
    """A semantic-timestamped planar pose."""

    stamp_ns: int
    pose: Pose2


@dataclass(frozen=True)
class InterpolationResult:
    """Pose interpolation result, including the bracket quality."""

    pose: Pose2 | None
    bracket_gap_s: float | None
    reason: str | None


@dataclass(frozen=True)
class TargetInBase:
    """Opponent rear-axle pose expressed in ego ``base_link``."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class CloudPoints:
    """The Stage A fields required by the proxy."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    label: np.ndarray
    relative_time_s: np.ndarray

    def __post_init__(self) -> None:
        lengths = {
            len(self.x),
            len(self.y),
            len(self.z),
            len(self.label),
            len(self.relative_time_s),
        }
        if len(lengths) != 1:
            raise ValueError(
                "x/y/z/label/relative_time_s arrays must have equal lengths"
            )


@dataclass(frozen=True)
class PointwiseTargetInBase:
    """Per-point opponent poses in the common scan-end ego frame."""

    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        lengths = {len(self.x), len(self.y), len(self.yaw), len(self.valid)}
        if len(lengths) != 1:
            raise ValueError(
                "pointwise target x/y/yaw/valid arrays must have equal lengths"
            )


@dataclass(frozen=True)
class CaptureStamps:
    """Validated point capture stamps reconstructed from a scan-end header."""

    stamp_ns: np.ndarray
    valid: np.ndarray
    counts: dict[str, Any]


@dataclass(frozen=True)
class CloudFrame:
    """One Stage A segmented cloud keyed by its source header stamp."""

    stamp_ns: int
    frame_id: str
    points: CloudPoints


@dataclass(frozen=True)
class VehiclePrism:
    """Fixed rear-axle-aligned proxy volume.

    These deliberately inflated dimensions tolerate unknown body overhang,
    imperfect timestamp interpolation, and banking.  They must not be
    presented as the exact physical vehicle dimensions.
    """

    longitudinal_min_m: float = -1.0
    longitudinal_max_m: float = 5.5
    half_width_m: float = 1.5
    minimum_z_m: float = -0.3
    maximum_z_m: float = 3.0
    inflation_longitudinal_m: float = 1.0
    inflation_lateral_m: float = 1.0
    inflation_vertical_m: float = 0.7


@dataclass(frozen=True)
class ProxyThresholds:
    """Fail-closed, Figure-10-aligned proxy acceptance defaults."""

    truth_max_bracket_gap_s: float = 0.25
    minimum_usable_frames: int = 10
    minimum_truth_alignment_fraction: float = 0.50
    minimum_roi_points: int = 100
    minimum_non_ground_roi_points: int = 10
    significant_cluster_minimum_points: int = 5
    significant_cluster_minimum_share: float = 0.05
    minimum_median_non_ground_coverage: float = 0.50
    maximum_p90_significant_clusters: float = 3.0
    maximum_dominant_extent_x_m: float = 8.0
    maximum_dominant_extent_y_m: float = 4.0
    maximum_dominant_outside_fraction: float = 0.10
    maximum_probable_mix_frames: int = 0


@dataclass(frozen=True)
class EvaluationConfig:
    """Coordinate and acceptance configuration."""

    target_id: int = 10
    cg_offset_x_m: float = 1.248
    maximum_capture_span_s: float = 0.120
    prism: VehiclePrism = field(default_factory=VehiclePrism)
    thresholds: ProxyThresholds = field(default_factory=ProxyThresholds)


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""

    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_yaw(quaternion: Any) -> float:
    """Extract yaw from a finite, nonzero, near-unit ROS quaternion."""

    x = float(quaternion.x)
    y = float(quaternion.y)
    z = float(quaternion.z)
    w = float(quaternion.w)
    components = (x, y, z, w)
    if not all(math.isfinite(component) for component in components):
        raise ValueError("quaternion components must be finite")
    norm = math.sqrt(sum(component * component for component in components))
    if norm <= 0.0:
        raise ValueError("quaternion norm must be nonzero")
    if abs(norm - 1.0) > QUATERNION_NORM_TOLERANCE:
        raise ValueError(
            "quaternion must be near unit norm: "
            f"observed {norm:.17g}"
        )
    x /= norm
    y /= norm
    z /= norm
    w /= norm
    return math.atan2(
        2.0
        * (
            w * z
            + x * y
        ),
        1.0
        - 2.0
        * (
            y * y
            + z * z
        ),
    )


def ros_stamp_ns(stamp: Any) -> int:
    """Convert a ROS ``builtin_interfaces/Time``-compatible object."""

    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _require_frame_id(value: Any, expected: str, context: str) -> None:
    actual = str(value)
    if actual != expected:
        raise RuntimeError(
            f"{context} must use frame_id={expected}, got {actual!r}"
        )


def _pose_is_finite(pose: Pose2) -> bool:
    return (
        math.isfinite(pose.x)
        and math.isfinite(pose.y)
        and math.isfinite(pose.yaw)
    )


def _deduplicate_samples(samples: Sequence[PoseSample]) -> list[PoseSample]:
    """Sort samples and keep the final value for duplicate semantic stamps."""

    by_stamp = {int(sample.stamp_ns): sample for sample in samples}
    return [by_stamp[stamp] for stamp in sorted(by_stamp)]


def interpolate_pose(
    samples: Sequence[PoseSample],
    stamp_ns: int,
    maximum_bracket_gap_s: float,
) -> InterpolationResult:
    """Linearly interpolate XY and shortest-arc yaw at ``stamp_ns``.

    A pose is returned only when the requested time is an exact sample or is
    bracketed by two samples no farther apart than
    ``maximum_bracket_gap_s``.  Extrapolation is never allowed.
    """

    if maximum_bracket_gap_s <= 0.0:
        raise ValueError("maximum_bracket_gap_s must be positive")
    if not samples:
        return InterpolationResult(None, None, "no_samples")

    ordered = _deduplicate_samples(samples)
    stamps = [sample.stamp_ns for sample in ordered]
    index = bisect.bisect_left(stamps, int(stamp_ns))
    if index < len(ordered) and ordered[index].stamp_ns == stamp_ns:
        if not _pose_is_finite(ordered[index].pose):
            return InterpolationResult(None, 0.0, "invalid_pose")
        return InterpolationResult(ordered[index].pose, 0.0, None)
    if index == 0 or index == len(ordered):
        return InterpolationResult(None, None, "unbracketed")

    before = ordered[index - 1]
    after = ordered[index]
    gap_ns = after.stamp_ns - before.stamp_ns
    if gap_ns <= 0:
        return InterpolationResult(None, None, "non_positive_bracket")
    gap_s = gap_ns / 1.0e9
    if gap_s > maximum_bracket_gap_s:
        return InterpolationResult(None, gap_s, "bracket_gap")
    if not _pose_is_finite(before.pose) or not _pose_is_finite(after.pose):
        return InterpolationResult(None, gap_s, "invalid_pose")

    fraction = (stamp_ns - before.stamp_ns) / gap_ns
    yaw_delta = wrap_angle(after.pose.yaw - before.pose.yaw)
    pose = Pose2(
        x=before.pose.x + fraction * (after.pose.x - before.pose.x),
        y=before.pose.y + fraction * (after.pose.y - before.pose.y),
        yaw=wrap_angle(before.pose.yaw + fraction * yaw_delta),
    )
    return InterpolationResult(pose, gap_s, None)


def target_pose_in_base(
    ego_map_to_cg: Pose2,
    target_map_to_cg: Pose2,
    cg_offset_x_m: float = 1.248,
) -> TargetInBase:
    """Transform both CG poses into target rear axle in ego ``base_link``.

    AV24's base origin is the rear axle and the ``cg`` origin is
    ``cg_offset_x_m`` forward along body X.  The transponder converter derives
    its position directly from the opponent VehicleKinematicState pose, so
    applying the offset only to the ego introduces a systematic error.
    """

    ego_cosine = math.cos(ego_map_to_cg.yaw)
    ego_sine = math.sin(ego_map_to_cg.yaw)
    base_map_x = ego_map_to_cg.x - ego_cosine * cg_offset_x_m
    base_map_y = ego_map_to_cg.y - ego_sine * cg_offset_x_m

    target_cosine = math.cos(target_map_to_cg.yaw)
    target_sine = math.sin(target_map_to_cg.yaw)
    target_rear_map_x = (
        target_map_to_cg.x - target_cosine * cg_offset_x_m
    )
    target_rear_map_y = (
        target_map_to_cg.y - target_sine * cg_offset_x_m
    )
    delta_x = target_rear_map_x - base_map_x
    delta_y = target_rear_map_y - base_map_y
    return TargetInBase(
        x=ego_cosine * delta_x + ego_sine * delta_y,
        y=-ego_sine * delta_x + ego_cosine * delta_y,
        yaw=wrap_angle(target_map_to_cg.yaw - ego_map_to_cg.yaw),
    )


def reconstruct_capture_stamps(
    frame_stamp_ns: int,
    relative_time_s: np.ndarray,
    maximum_capture_span_s: float = 0.120,
) -> CaptureStamps:
    """Reconstruct capture stamps without accepting future/overflow times.

    Stage A's scan-end contract requires every relative point time to be
    finite and non-positive.  Invalid values are represented by a false mask;
    their placeholder stamp is never consumed by reference interpolation.
    """

    if not 0 <= int(frame_stamp_ns) <= np.iinfo(np.int64).max:
        raise ValueError("frame_stamp_ns must fit non-negative int64")
    if (
        not math.isfinite(maximum_capture_span_s)
        or maximum_capture_span_s <= 0.0
    ):
        raise ValueError("maximum_capture_span_s must be finite and positive")
    relative = np.asarray(relative_time_s, dtype=np.float64)
    stamps = np.zeros(len(relative), dtype=np.int64)
    finite = np.isfinite(relative)
    future = finite & (relative > 0.0)
    too_old = finite & (relative < -maximum_capture_span_s)

    maximum_seconds = np.iinfo(np.int64).max / 1.0e9
    convertible = (
        finite
        & ~future
        & ~too_old
        & (np.abs(relative) <= maximum_seconds)
    )
    offsets = np.zeros(len(relative), dtype=np.int64)
    if np.any(convertible):
        scaled = (
            relative[convertible].astype(np.longdouble)
            * np.longdouble(1.0e9)
        )
        # Match the C++ deskewer's std::round (half away from zero), not
        # numpy.rint's ties-to-even rule.
        rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
        offsets[convertible] = rounded.astype(np.int64)

    arithmetic_valid = convertible & (
        offsets >= -int(frame_stamp_ns)
    )
    stamps[arithmetic_valid] = (
        np.int64(frame_stamp_ns) + offsets[arithmetic_valid]
    )
    overflow = finite & ~future & ~too_old & ~arithmetic_valid
    invalid = ~arithmetic_valid
    return CaptureStamps(
        stamp_ns=stamps,
        valid=arithmetic_valid,
        counts={
            "total_points": int(len(relative)),
            "valid_relative_time_points": int(
                np.count_nonzero(arithmetic_valid)
            ),
            "invalid_relative_time_points": int(np.count_nonzero(invalid)),
            "non_finite_relative_time_points": int(
                np.count_nonzero(~finite)
            ),
            "future_relative_time_points": int(np.count_nonzero(future)),
            "too_old_relative_time_points": int(
                np.count_nonzero(too_old)
            ),
            "timestamp_overflow_points": int(np.count_nonzero(overflow)),
            "minimum_relative_time_s": (
                float(np.min(relative[finite])) if np.any(finite) else None
            ),
            "maximum_relative_time_s": (
                float(np.max(relative[finite])) if np.any(finite) else None
            ),
        },
    )


def align_target_to_capture_times(
    captures: CaptureStamps,
    target_samples: Sequence[PoseSample],
    ego_at_scan_end: Pose2,
    maximum_bracket_gap_s: float,
    cg_offset_x_m: float,
) -> tuple[PointwiseTargetInBase, dict[str, Any]]:
    """Interpolate target pose at each valid point capture stamp.

    The target poses are expressed in one common ego ``base_link`` frame: the
    ego pose is fixed at the Stage A scan-end header stamp because Stage A has
    already deskewed every point to that frame.  Target extrapolation is never
    allowed. Alignment marks only affected points invalid; the report builder
    then rejects any incomplete frame before proxy scoring.
    """

    if maximum_bracket_gap_s <= 0.0:
        raise ValueError("maximum_bracket_gap_s must be positive")
    if not _pose_is_finite(ego_at_scan_end):
        raise ValueError("ego_at_scan_end must be finite")
    if not math.isfinite(cg_offset_x_m):
        raise ValueError("cg_offset_x_m must be finite")
    point_count = len(captures.stamp_ns)
    output_x = np.full(point_count, np.nan, dtype=np.float64)
    output_y = np.full(point_count, np.nan, dtype=np.float64)
    output_yaw = np.full(point_count, np.nan, dtype=np.float64)
    aligned = np.zeros(point_count, dtype=bool)
    counts: Counter[str] = Counter()
    maximum_accepted_gap_s: float | None = None
    maximum_bracket_gap_ns = int(
        math.floor(maximum_bracket_gap_s * 1.0e9 + 0.5)
    )

    candidate_indices = np.flatnonzero(captures.valid)
    ordered = _deduplicate_samples(target_samples)
    if not ordered:
        counts["target_no_samples_points"] = len(candidate_indices)
    elif len(candidate_indices) > 0:
        sample_stamps = np.asarray(
            [sample.stamp_ns for sample in ordered], dtype=np.int64
        )
        sample_x = np.asarray(
            [sample.pose.x for sample in ordered], dtype=np.float64
        )
        sample_y = np.asarray(
            [sample.pose.y for sample in ordered], dtype=np.float64
        )
        sample_yaw = np.asarray(
            [sample.pose.yaw for sample in ordered], dtype=np.float64
        )
        query = captures.stamp_ns[candidate_indices]
        insertion = np.searchsorted(sample_stamps, query, side="left")

        target_x = np.full(len(query), np.nan, dtype=np.float64)
        target_y = np.full(len(query), np.nan, dtype=np.float64)
        target_yaw = np.full(len(query), np.nan, dtype=np.float64)
        query_aligned = np.zeros(len(query), dtype=bool)

        within_samples = insertion < len(sample_stamps)
        exact = np.zeros(len(query), dtype=bool)
        exact[within_samples] = (
            sample_stamps[insertion[within_samples]]
            == query[within_samples]
        )
        if np.any(exact):
            exact_sample_indices = insertion[exact]
            exact_finite = (
                np.isfinite(sample_x[exact_sample_indices])
                & np.isfinite(sample_y[exact_sample_indices])
                & np.isfinite(sample_yaw[exact_sample_indices])
            )
            exact_query_indices = np.flatnonzero(exact)
            accepted_exact = exact_query_indices[exact_finite]
            rejected_exact = exact_query_indices[~exact_finite]
            target_x[accepted_exact] = sample_x[
                insertion[accepted_exact]
            ]
            target_y[accepted_exact] = sample_y[
                insertion[accepted_exact]
            ]
            target_yaw[accepted_exact] = sample_yaw[
                insertion[accepted_exact]
            ]
            query_aligned[accepted_exact] = True
            if len(accepted_exact) > 0:
                maximum_accepted_gap_s = 0.0
            counts["target_invalid_pose_points"] += len(rejected_exact)

        bracketed = (
            ~exact
            & (insertion > 0)
            & (insertion < len(sample_stamps))
        )
        bracket_query_indices = np.flatnonzero(bracketed)
        if len(bracket_query_indices) > 0:
            before_indices = insertion[bracket_query_indices] - 1
            after_indices = insertion[bracket_query_indices]
            gaps_ns = (
                sample_stamps[after_indices]
                - sample_stamps[before_indices]
            )
            positive_gap = gaps_ns > 0
            within_gap = positive_gap & (
                gaps_ns <= maximum_bracket_gap_ns
            )
            finite_endpoints = (
                np.isfinite(sample_x[before_indices])
                & np.isfinite(sample_y[before_indices])
                & np.isfinite(sample_yaw[before_indices])
                & np.isfinite(sample_x[after_indices])
                & np.isfinite(sample_y[after_indices])
                & np.isfinite(sample_yaw[after_indices])
            )
            accepted = within_gap & finite_endpoints
            accepted_query_indices = bracket_query_indices[accepted]
            if len(accepted_query_indices) > 0:
                accepted_before = before_indices[accepted]
                accepted_after = after_indices[accepted]
                accepted_gaps = gaps_ns[accepted]
                fraction = (
                    query[accepted_query_indices]
                    - sample_stamps[accepted_before]
                ) / accepted_gaps
                yaw_delta = np.arctan2(
                    np.sin(
                        sample_yaw[accepted_after]
                        - sample_yaw[accepted_before]
                    ),
                    np.cos(
                        sample_yaw[accepted_after]
                        - sample_yaw[accepted_before]
                    ),
                )
                target_x[accepted_query_indices] = (
                    sample_x[accepted_before]
                    + fraction
                    * (sample_x[accepted_after] - sample_x[accepted_before])
                )
                target_y[accepted_query_indices] = (
                    sample_y[accepted_before]
                    + fraction
                    * (sample_y[accepted_after] - sample_y[accepted_before])
                )
                target_yaw[accepted_query_indices] = np.arctan2(
                    np.sin(
                        sample_yaw[accepted_before] + fraction * yaw_delta
                    ),
                    np.cos(
                        sample_yaw[accepted_before] + fraction * yaw_delta
                    ),
                )
                query_aligned[accepted_query_indices] = True
                maximum_accepted_gap_s = max(
                    maximum_accepted_gap_s or 0.0,
                    float(np.max(accepted_gaps)) / 1.0e9,
                )
            counts["target_non_positive_bracket_points"] += int(
                np.count_nonzero(~positive_gap)
            )
            counts["target_bracket_gap_points"] += int(
                np.count_nonzero(positive_gap & ~within_gap)
            )
            counts["target_invalid_pose_points"] += int(
                np.count_nonzero(within_gap & ~finite_endpoints)
            )
        counts["target_unbracketed_points"] += int(
            np.count_nonzero(~exact & ~bracketed)
        )
        accepted_target_x = target_x[query_aligned]
        accepted_target_y = target_y[query_aligned]
        accepted_target_yaw = target_yaw[query_aligned]
        target_cosine = np.cos(accepted_target_yaw)
        target_sine = np.sin(accepted_target_yaw)
        target_rear_map_x = (
            accepted_target_x - target_cosine * cg_offset_x_m
        )
        target_rear_map_y = (
            accepted_target_y - target_sine * cg_offset_x_m
        )

        ego_cosine = math.cos(ego_at_scan_end.yaw)
        ego_sine = math.sin(ego_at_scan_end.yaw)
        base_map_x = ego_at_scan_end.x - ego_cosine * cg_offset_x_m
        base_map_y = ego_at_scan_end.y - ego_sine * cg_offset_x_m
        delta_x = target_rear_map_x - base_map_x
        delta_y = target_rear_map_y - base_map_y
        accepted_output_indices = candidate_indices[query_aligned]
        output_x[accepted_output_indices] = (
            ego_cosine * delta_x + ego_sine * delta_y
        )
        output_y[accepted_output_indices] = (
            -ego_sine * delta_x + ego_cosine * delta_y
        )
        output_yaw[accepted_output_indices] = np.arctan2(
            np.sin(accepted_target_yaw - ego_at_scan_end.yaw),
            np.cos(accepted_target_yaw - ego_at_scan_end.yaw),
        )
        aligned[accepted_output_indices] = True
    aligned_points = int(np.count_nonzero(aligned))
    valid_timestamp_points = int(np.count_nonzero(captures.valid))
    stats: dict[str, Any] = dict(captures.counts)
    stats.update(
        {
            "target_reference_aligned_points": aligned_points,
            "target_reference_rejected_points": (
                valid_timestamp_points - aligned_points
            ),
            "target_reference_alignment_fraction_all_points": (
                aligned_points / len(aligned) if len(aligned) else 0.0
            ),
            "target_reference_alignment_fraction_valid_timestamps": (
                aligned_points / valid_timestamp_points
                if valid_timestamp_points
                else 0.0
            ),
            "maximum_accepted_target_bracket_gap_s": (
                maximum_accepted_gap_s
            ),
        }
    )
    for reason in (
        "target_no_samples_points",
        "target_unbracketed_points",
        "target_bracket_gap_points",
        "target_non_positive_bracket_points",
        "target_invalid_pose_points",
    ):
        stats[reason] = int(counts[reason])
    return (
        PointwiseTargetInBase(
            x=output_x,
            y=output_y,
            yaw=output_yaw,
            valid=aligned,
        ),
        stats,
    )


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile."""

    if not values:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def geometry_stats(points: CloudPoints) -> dict[str, int]:
    """Count finite XYZ tuples without silently dropping corrupt geometry."""

    finite_xyz = (
        np.isfinite(points.x)
        & np.isfinite(points.y)
        & np.isfinite(points.z)
    )
    finite_count = int(np.count_nonzero(finite_xyz))
    total_count = len(points.x)
    return {
        "total_points": total_count,
        "finite_xyz_points": finite_count,
        "non_finite_xyz_points": total_count - finite_count,
    }


def evaluate_cluster_proxy(
    points: CloudPoints,
    target: TargetInBase | PointwiseTargetInBase,
    prism: VehiclePrism,
    thresholds: ProxyThresholds,
) -> dict[str, Any]:
    """Evaluate one segmented cloud in the target rear-axle frame."""

    point_geometry = geometry_stats(points)
    if point_geometry["non_finite_xyz_points"] > 0:
        raise ValueError("cluster proxy requires finite XYZ for every point")

    if isinstance(target, PointwiseTargetInBase):
        if len(target.x) != len(points.x):
            raise ValueError(
                "pointwise target poses must match the cloud point count"
            )
        target_valid = np.asarray(target.valid, dtype=bool)
        target_pose_finite = (
            np.isfinite(target.x)
            & np.isfinite(target.y)
            & np.isfinite(target.yaw)
        )
    else:
        target_valid = np.ones(len(points.x), dtype=bool)
        target_pose_finite = np.full(
            len(points.x),
            math.isfinite(target.x)
            and math.isfinite(target.y)
            and math.isfinite(target.yaw),
            dtype=bool,
        )
    if np.any(target_valid & ~target_pose_finite):
        raise ValueError("valid target poses must be finite")
    finite = target_valid & target_pose_finite
    cosine = np.cos(target.yaw)
    sine = np.sin(target.yaw)
    delta_x = points.x - target.x
    delta_y = points.y - target.y
    target_x = cosine * delta_x + sine * delta_y
    target_y = -sine * delta_x + cosine * delta_y
    target_z = points.z

    in_prism = (
        finite
        & (target_x >= prism.longitudinal_min_m)
        & (target_x <= prism.longitudinal_max_m)
        & (np.abs(target_y) <= prism.half_width_m)
        & (target_z >= prism.minimum_z_m)
        & (target_z <= prism.maximum_z_m)
    )
    non_ground = in_prism & (points.label >= 0)
    roi_points = int(np.count_nonzero(in_prism))
    non_ground_points = int(np.count_nonzero(non_ground))
    coverage = (
        non_ground_points / roi_points if roi_points > 0 else None
    )

    result: dict[str, Any] = {
        "eligible_points": int(np.count_nonzero(finite)),
        "excluded_target_unaligned_points": int(
            np.count_nonzero(~target_valid)
        ),
        "roi_points": roi_points,
        "non_ground_roi_points": non_ground_points,
        "non_ground_coverage": coverage,
        "significant_vehicle_cluster_count": 0,
        "significant_cluster_point_threshold": None,
        "dominant_label": None,
        "dominant_roi_points": 0,
        "dominant_share": None,
        "dominant_cluster_total_points": 0,
        "dominant_cluster_extent_x_m": None,
        "dominant_cluster_extent_y_m": None,
        "dominant_cluster_outside_inflated_prism_fraction": None,
        "probable_mix": False,
        "probable_mix_reasons": [],
        "usable": False,
        "unusable_reason": None,
    }

    if roi_points < thresholds.minimum_roi_points:
        result["unusable_reason"] = "insufficient_roi_points"
        return result
    if non_ground_points < thresholds.minimum_non_ground_roi_points:
        result["unusable_reason"] = "insufficient_non_ground_roi_points"
        return result

    labels, counts = np.unique(points.label[non_ground], return_counts=True)
    minimum_significant_points = max(
        thresholds.significant_cluster_minimum_points,
        int(
            math.ceil(
                thresholds.significant_cluster_minimum_share
                * non_ground_points
            )
        ),
    )
    significant_count = int(
        np.count_nonzero(counts >= minimum_significant_points)
    )
    dominant_index = int(np.argmax(counts))
    dominant_label = int(labels[dominant_index])
    dominant_roi_points = int(counts[dominant_index])
    dominant_share = dominant_roi_points / non_ground_points
    dominant_mask = finite & (points.label == dominant_label)
    dominant_total = int(np.count_nonzero(dominant_mask))
    if dominant_total <= 0:
        result["unusable_reason"] = "dominant_cluster_missing"
        return result

    dominant_target_x = target_x[dominant_mask]
    dominant_target_y = target_y[dominant_mask]
    dominant_target_z = target_z[dominant_mask]
    extent_x = float(
        np.max(dominant_target_x) - np.min(dominant_target_x)
    )
    extent_y = float(
        np.max(dominant_target_y) - np.min(dominant_target_y)
    )
    inside_inflated = (
        (
            dominant_target_x
            >= prism.longitudinal_min_m
            - prism.inflation_longitudinal_m
        )
        & (
            dominant_target_x
            <= prism.longitudinal_max_m
            + prism.inflation_longitudinal_m
        )
        & (
            np.abs(dominant_target_y)
            <= prism.half_width_m + prism.inflation_lateral_m
        )
        & (
            dominant_target_z
            >= prism.minimum_z_m - prism.inflation_vertical_m
        )
        & (
            dominant_target_z
            <= prism.maximum_z_m + prism.inflation_vertical_m
        )
    )
    outside_fraction = 1.0 - (
        int(np.count_nonzero(inside_inflated)) / dominant_total
    )

    probable_mix_reasons: list[str] = []
    if extent_x > thresholds.maximum_dominant_extent_x_m:
        probable_mix_reasons.append("dominant_extent_x")
    if extent_y > thresholds.maximum_dominant_extent_y_m:
        probable_mix_reasons.append("dominant_extent_y")
    if (
        outside_fraction
        > thresholds.maximum_dominant_outside_fraction
    ):
        probable_mix_reasons.append("dominant_outside_fraction")

    result.update(
        {
            "significant_vehicle_cluster_count": significant_count,
            "significant_cluster_point_threshold": (
                minimum_significant_points
            ),
            "dominant_label": dominant_label,
            "dominant_roi_points": dominant_roi_points,
            "dominant_share": dominant_share,
            "dominant_cluster_total_points": dominant_total,
            "dominant_cluster_extent_x_m": extent_x,
            "dominant_cluster_extent_y_m": extent_y,
            "dominant_cluster_outside_inflated_prism_fraction": (
                outside_fraction
            ),
            "probable_mix": bool(probable_mix_reasons),
            "probable_mix_reasons": probable_mix_reasons,
            "usable": True,
            "unusable_reason": None,
        }
    )
    return result


def _check(
    checks: dict[str, dict[str, Any]],
    failures: list[str],
    name: str,
    actual: int | float | None,
    operator: str,
    threshold: int | float,
    passed: bool,
) -> None:
    checks[name] = {
        "actual": actual,
        "operator": operator,
        "threshold": threshold,
        "passed": bool(passed),
    }
    if not passed:
        failures.append(
            f"{name}: expected {operator} {threshold}, observed {actual}"
        )


def build_proxy_report(
    frames: Sequence[CloudFrame],
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    config: EvaluationConfig,
    stage_a_bag: str = "",
    raw_bag: str = "",
) -> dict[str, Any]:
    """Align all frames, aggregate proxy metrics, and apply acceptance gates."""

    frame_reports: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    truth_aligned_count = 0
    thresholds = config.thresholds
    ordered_frames = sorted(frames, key=lambda item: item.stamp_ns)
    frame_stamp_counts = Counter(int(frame.stamp_ns) for frame in ordered_frames)
    duplicate_stamps = sorted(
        stamp for stamp, count in frame_stamp_counts.items() if count > 1
    )
    if duplicate_stamps:
        preview = ", ".join(str(stamp) for stamp in duplicate_stamps[:5])
        raise ValueError(
            "duplicate Stage A header stamp(s) are not independent evidence: "
            f"{preview}"
        )
    for frame in ordered_frames:
        if frame.frame_id != "base_link":
            raise ValueError(
                "Stage A frame_id must be base_link, got "
                f"{frame.frame_id!r} at {frame.stamp_ns}"
            )
    target_samples = _deduplicate_samples(target_samples)
    ego_samples = _deduplicate_samples(ego_samples)
    point_alignment_totals: Counter[str] = Counter()
    geometry_totals: Counter[str] = Counter()
    accepted_target_bracket_gaps_s: list[float] = []
    finite_relative_time_minima_s: list[float] = []
    finite_relative_time_maxima_s: list[float] = []
    point_count_fields = (
        "total_points",
        "valid_relative_time_points",
        "invalid_relative_time_points",
        "non_finite_relative_time_points",
        "future_relative_time_points",
        "too_old_relative_time_points",
        "timestamp_overflow_points",
        "target_reference_aligned_points",
        "target_reference_rejected_points",
        "target_no_samples_points",
        "target_unbracketed_points",
        "target_bracket_gap_points",
        "target_non_positive_bracket_points",
        "target_invalid_pose_points",
        "ego_reference_unavailable_points",
    )

    geometry_count_fields = (
        "total_points",
        "finite_xyz_points",
        "non_finite_xyz_points",
    )

    for frame in ordered_frames:
        frame_geometry = geometry_stats(frame.points)
        for field_name in geometry_count_fields:
            geometry_totals[field_name] += int(frame_geometry[field_name])
        captures = reconstruct_capture_stamps(
            frame.stamp_ns,
            frame.points.relative_time_s,
            config.maximum_capture_span_s,
        )
        if captures.counts["minimum_relative_time_s"] is not None:
            finite_relative_time_minima_s.append(
                float(captures.counts["minimum_relative_time_s"])
            )
        if captures.counts["maximum_relative_time_s"] is not None:
            finite_relative_time_maxima_s.append(
                float(captures.counts["maximum_relative_time_s"])
            )
        target_at_scan_end = interpolate_pose(
            target_samples,
            frame.stamp_ns,
            thresholds.truth_max_bracket_gap_s,
        )
        ego_interpolation = interpolate_pose(
            ego_samples,
            frame.stamp_ns,
            thresholds.truth_max_bracket_gap_s,
        )
        frame_report: dict[str, Any] = {
            "stamp_ns": int(frame.stamp_ns),
            "stamp_s": frame.stamp_ns / 1.0e9,
            "frame_id": frame.frame_id,
            "target_reference_bracket_gap_s": (
                target_at_scan_end.bracket_gap_s
            ),
            "target_reference_at_scan_end_rejection_reason": (
                target_at_scan_end.reason
            ),
            "ego_odom_bracket_gap_s": ego_interpolation.bracket_gap_s,
            "target_in_base": None,
            "point_time_alignment": None,
            "geometry": frame_geometry,
            "metrics": None,
            "usable": False,
            "rejection_reason": None,
        }
        if ego_interpolation.pose is None:
            reason = f"ego_{ego_interpolation.reason}"
            valid_timestamps = int(np.count_nonzero(captures.valid))
            point_alignment = dict(captures.counts)
            point_alignment.update(
                {
                    "target_reference_aligned_points": 0,
                    "target_reference_rejected_points": valid_timestamps,
                    "target_reference_alignment_fraction_all_points": 0.0,
                    "target_reference_alignment_fraction_valid_timestamps": (
                        0.0
                    ),
                    "maximum_accepted_target_bracket_gap_s": None,
                    "target_no_samples_points": 0,
                    "target_unbracketed_points": 0,
                    "target_bracket_gap_points": 0,
                    "target_non_positive_bracket_points": 0,
                    "target_invalid_pose_points": 0,
                    "ego_reference_unavailable_points": valid_timestamps,
                }
            )
            frame_report["point_time_alignment"] = point_alignment
            for field_name in point_count_fields:
                point_alignment_totals[field_name] += int(
                    point_alignment[field_name]
                )
            rejection_counts[reason] += 1
            frame_report["rejection_reason"] = reason
            frame_reports.append(frame_report)
            continue

        pointwise_target, point_alignment = align_target_to_capture_times(
            captures,
            target_samples,
            ego_interpolation.pose,
            thresholds.truth_max_bracket_gap_s,
            config.cg_offset_x_m,
        )
        point_alignment["ego_reference_unavailable_points"] = 0
        frame_report["point_time_alignment"] = point_alignment
        for field_name in point_count_fields:
            point_alignment_totals[field_name] += int(
                point_alignment[field_name]
            )
        accepted_gap = point_alignment[
            "maximum_accepted_target_bracket_gap_s"
        ]
        if accepted_gap is not None:
            accepted_target_bracket_gaps_s.append(float(accepted_gap))

        if target_at_scan_end.pose is not None:
            scan_end_target = target_pose_in_base(
                ego_interpolation.pose,
                target_at_scan_end.pose,
                config.cg_offset_x_m,
            )
            frame_report["target_in_base"] = {
                "x_m": scan_end_target.x,
                "y_m": scan_end_target.y,
                "range_m": math.hypot(
                    scan_end_target.x, scan_end_target.y
                ),
                "yaw_rad": scan_end_target.yaw,
            }

        aligned_points = int(
            point_alignment["target_reference_aligned_points"]
        )
        total_point_count = int(point_alignment["total_points"])
        invalid_timestamp_points = int(
            point_alignment["invalid_relative_time_points"]
        )
        if invalid_timestamp_points > 0:
            reason = (
                "no_valid_point_timestamps"
                if int(point_alignment["valid_relative_time_points"]) <= 0
                else "invalid_point_timestamps"
            )
            rejection_counts[reason] += 1
            frame_report["rejection_reason"] = reason
            frame_reports.append(frame_report)
            continue
        if aligned_points <= 0:
            valid_timestamps = int(
                point_alignment["valid_relative_time_points"]
            )
            if valid_timestamps <= 0:
                reason = "no_valid_point_timestamps"
            elif (
                int(point_alignment["target_bracket_gap_points"])
                == valid_timestamps
            ):
                reason = "target_bracket_gap"
            elif (
                int(point_alignment["target_unbracketed_points"])
                == valid_timestamps
            ):
                reason = "target_unbracketed"
            else:
                reason = "target_point_reference_unavailable"
            rejection_counts[reason] += 1
            frame_report["rejection_reason"] = reason
            frame_reports.append(frame_report)
            continue
        if aligned_points != total_point_count:
            reason = "incomplete_target_point_alignment"
            rejection_counts[reason] += 1
            frame_report["rejection_reason"] = reason
            frame_reports.append(frame_report)
            continue

        truth_aligned_count += 1
        if frame_geometry["non_finite_xyz_points"] > 0:
            reason = "invalid_point_geometry"
            rejection_counts[reason] += 1
            frame_report["rejection_reason"] = reason
            frame_reports.append(frame_report)
            continue
        metrics = evaluate_cluster_proxy(
            frame.points,
            pointwise_target,
            config.prism,
            thresholds,
        )
        frame_report["metrics"] = metrics
        frame_report["usable"] = bool(metrics["usable"])
        if not metrics["usable"]:
            reason = str(metrics["unusable_reason"])
            rejection_counts[reason] += 1
            frame_report["rejection_reason"] = reason
        frame_reports.append(frame_report)

    usable = [report for report in frame_reports if report["usable"]]
    coverages = [
        float(report["metrics"]["non_ground_coverage"])
        for report in usable
    ]
    dominant_shares = [
        float(report["metrics"]["dominant_share"])
        for report in usable
    ]
    significant_counts = [
        float(report["metrics"]["significant_vehicle_cluster_count"])
        for report in usable
    ]
    extents_x = [
        float(report["metrics"]["dominant_cluster_extent_x_m"])
        for report in usable
    ]
    extents_y = [
        float(report["metrics"]["dominant_cluster_extent_y_m"])
        for report in usable
    ]
    outside_fractions = [
        float(
            report["metrics"][
                "dominant_cluster_outside_inflated_prism_fraction"
            ]
        )
        for report in usable
    ]
    probable_mix_frames = sum(
        bool(report["metrics"]["probable_mix"]) for report in usable
    )
    total_frames = len(frame_reports)
    reference_alignment_fraction = (
        truth_aligned_count / total_frames if total_frames else 0.0
    )
    total_points = int(point_alignment_totals["total_points"])
    valid_timestamp_points = int(
        point_alignment_totals["valid_relative_time_points"]
    )
    aligned_target_points = int(
        point_alignment_totals["target_reference_aligned_points"]
    )
    point_time_alignment: dict[str, Any] = {
        field_name: int(point_alignment_totals[field_name])
        for field_name in point_count_fields
    }
    point_time_alignment.update(
        {
            "target_reference_alignment_fraction_all_points": (
                aligned_target_points / total_points
                if total_points
                else 0.0
            ),
            "target_reference_alignment_fraction_valid_timestamps": (
                aligned_target_points / valid_timestamp_points
                if valid_timestamp_points
                else 0.0
            ),
            "maximum_accepted_target_bracket_gap_s": (
                max(accepted_target_bracket_gaps_s)
                if accepted_target_bracket_gaps_s
                else None
            ),
            "minimum_relative_time_s": (
                min(finite_relative_time_minima_s)
                if finite_relative_time_minima_s
                else None
            ),
            "maximum_relative_time_s": (
                max(finite_relative_time_maxima_s)
                if finite_relative_time_maxima_s
                else None
            ),
        }
    )
    geometry = {
        field_name: int(geometry_totals[field_name])
        for field_name in geometry_count_fields
    }

    aggregate = {
        "total_stage_a_frames": total_frames,
        "reference_aligned_frames": truth_aligned_count,
        "reference_alignment_fraction": reference_alignment_fraction,
        "reference_aligned_frame_definition": (
            "scan_end_ego_pose_and_all_points_capture_time_target_aligned"
        ),
        "usable_frames": len(usable),
        "rejected_frames": total_frames - len(usable),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "point_time_alignment": point_time_alignment,
        "geometry": geometry,
        "probable_mix_frames": probable_mix_frames,
        "non_ground_coverage": {
            "median": percentile(coverages, 0.50),
            "p10": percentile(coverages, 0.10),
            "minimum": min(coverages) if coverages else None,
        },
        "dominant_share": {
            "acceptance_role": "advisory_only",
            "median": percentile(dominant_shares, 0.50),
            "p10": percentile(dominant_shares, 0.10),
            "minimum": min(dominant_shares) if dominant_shares else None,
        },
        "significant_vehicle_cluster_count": {
            "median": percentile(significant_counts, 0.50),
            "p90": percentile(significant_counts, 0.90),
            "maximum": max(significant_counts)
            if significant_counts
            else None,
        },
        "dominant_cluster_extent_x_m": {
            "median": percentile(extents_x, 0.50),
            "p90": percentile(extents_x, 0.90),
            "maximum": max(extents_x) if extents_x else None,
        },
        "dominant_cluster_extent_y_m": {
            "median": percentile(extents_y, 0.50),
            "p90": percentile(extents_y, 0.90),
            "maximum": max(extents_y) if extents_y else None,
        },
        "dominant_cluster_outside_inflated_prism_fraction": {
            "median": percentile(outside_fractions, 0.50),
            "p90": percentile(outside_fractions, 0.90),
            "maximum": max(outside_fractions)
            if outside_fractions
            else None,
        },
    }

    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    median_coverage = aggregate["non_ground_coverage"]["median"]
    p90_significant = aggregate[
        "significant_vehicle_cluster_count"
    ]["p90"]
    maximum_extent_x = aggregate[
        "dominant_cluster_extent_x_m"
    ]["maximum"]
    maximum_extent_y = aggregate[
        "dominant_cluster_extent_y_m"
    ]["maximum"]
    maximum_outside_fraction = aggregate[
        "dominant_cluster_outside_inflated_prism_fraction"
    ]["maximum"]
    invalid_point_timestamps = int(
        aggregate["point_time_alignment"][
            "invalid_relative_time_points"
        ]
    )
    invalid_point_geometry = int(aggregate["geometry"]["non_finite_xyz_points"])
    _check(
        checks,
        failures,
        "invalid_point_timestamps",
        invalid_point_timestamps,
        "<=",
        0,
        invalid_point_timestamps <= 0,
    )
    _check(
        checks,
        failures,
        "invalid_point_geometry",
        invalid_point_geometry,
        "<=",
        0,
        invalid_point_geometry <= 0,
    )
    _check(
        checks,
        failures,
        "usable_frames",
        len(usable),
        ">=",
        thresholds.minimum_usable_frames,
        len(usable) >= thresholds.minimum_usable_frames,
    )
    _check(
        checks,
        failures,
        "reference_alignment_fraction",
        reference_alignment_fraction,
        ">=",
        thresholds.minimum_truth_alignment_fraction,
        reference_alignment_fraction
        >= thresholds.minimum_truth_alignment_fraction,
    )
    _check(
        checks,
        failures,
        "median_non_ground_coverage",
        median_coverage,
        ">=",
        thresholds.minimum_median_non_ground_coverage,
        median_coverage is not None
        and median_coverage
        >= thresholds.minimum_median_non_ground_coverage,
    )
    _check(
        checks,
        failures,
        "p90_significant_vehicle_clusters",
        p90_significant,
        "<=",
        thresholds.maximum_p90_significant_clusters,
        p90_significant is not None
        and p90_significant
        <= thresholds.maximum_p90_significant_clusters,
    )
    _check(
        checks,
        failures,
        "maximum_dominant_extent_x_m",
        maximum_extent_x,
        "<=",
        thresholds.maximum_dominant_extent_x_m,
        maximum_extent_x is not None
        and maximum_extent_x
        <= thresholds.maximum_dominant_extent_x_m,
    )
    _check(
        checks,
        failures,
        "maximum_dominant_extent_y_m",
        maximum_extent_y,
        "<=",
        thresholds.maximum_dominant_extent_y_m,
        maximum_extent_y is not None
        and maximum_extent_y
        <= thresholds.maximum_dominant_extent_y_m,
    )
    _check(
        checks,
        failures,
        "maximum_dominant_outside_fraction",
        maximum_outside_fraction,
        "<=",
        thresholds.maximum_dominant_outside_fraction,
        maximum_outside_fraction is not None
        and maximum_outside_fraction
        <= thresholds.maximum_dominant_outside_fraction,
    )
    _check(
        checks,
        failures,
        "probable_mix_frames",
        probable_mix_frames,
        "<=",
        thresholds.maximum_probable_mix_frames,
        probable_mix_frames <= thresholds.maximum_probable_mix_frames,
    )

    configuration = asdict(config)
    threshold_configuration = configuration["thresholds"]
    threshold_configuration["reference_max_bracket_gap_s"] = (
        threshold_configuration.pop("truth_max_bracket_gap_s")
    )
    threshold_configuration["minimum_reference_alignment_fraction"] = (
        threshold_configuration.pop("minimum_truth_alignment_fraction")
    )
    threshold_configuration[
        "maximum_p90_significant_vehicle_clusters"
    ] = threshold_configuration.pop(
        "maximum_p90_significant_clusters"
    )

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "verdict": "PASS" if not failures else "FAIL",
        "proxy_not_point_ground_truth": True,
        "reference_is_not_ground_truth": True,
        "methodology": {
            "description": (
                "Capture-time opponent rear-axle-pose-aligned clustering "
                "proxy in the common scan-end ego frame; both transponder "
                "and ego CG poses are shifted to rear axle; this is not "
                "point-level semantic ground truth."
            ),
            "target_reference": (
                "race_msgs/TrackedObject with SOURCE_TRANSPONDER; its "
                "position is derived from opponent VehicleKinematicState CG "
                "through /transponder/in, shifted 1.248 m rearward here, and "
                "is therefore not an independent perception label."
            ),
            "target_reference_usage": (
                "offline_evaluation_only_never_runtime_perception_input"
            ),
            "ego_reference": (
                "/localization/global/odom map->cg, shifted 1.248 m "
                "rearward to AV24 base_link/rear axle."
            ),
            "timestamp_contract": (
                "Stage A PointCloud2 header is the scan-end ego frame; its "
                "FLOAT64 timestamp field is point capture time relative to "
                "that header; ego is interpolated at the header and target "
                "at each valid point capture stamp within the configured "
                "scan span; no extrapolation, no bag-record wall-clock "
                "matching, and no scan-end target-pose fallback."
            ),
            "acceptance_semantics": {
                "over_segmentation_allowed": True,
                "dominant_share": "advisory_only_not_a_hard_gate",
                "insufficient_roi_evidence": (
                    "frames below minimum_roi_points are unusable and are "
                    "not judged for probable cluster mixing"
                ),
                "invalid_or_unaligned_point_time": (
                    "counts are reported per frame and in aggregate; any "
                    "affected point rejects the frame from ROI, label "
                    "extent, and spill scoring"
                ),
                "invalid_point_geometry": (
                    "any non-finite XYZ rejects the frame from ROI, label "
                    "extent, and spill scoring and fails the report"
                ),
                "reference_aligned_frame": (
                    "scan-end ego pose plus valid timestamps and "
                    "capture-time target poses for every point"
                ),
            },
            "limitations": [
                "No raw Laguna topic supplies per-point car, wall, or ground labels.",
                "Non-ground coverage is a pose-aligned ROI proxy, not TPR or recall.",
                (
                    "The transponder pose is an alignment reference/proxy, "
                    "not vehicle point-level ground truth."
                ),
                (
                    "Over-segmentation is allowed because downstream "
                    "vehicle detection can merge several vehicle clusters; "
                    "dominant share is advisory only."
                ),
                (
                    "Probable mix is inferred from label extent and spill "
                    "outside an inflated prism; it is not a semantic proof "
                    "of car-wall mixing."
                ),
                (
                    "Target vertical pose is unavailable because the "
                    "transponder converter publishes z=0; the fixed "
                    "base-frame Z prism is intentionally generous."
                ),
            ],
        },
        "inputs": {
            "stage_a_bag": stage_a_bag,
            "raw_bag": raw_bag,
            "stage_a_topic": SEGMENTED_TOPIC,
            "target_topic": TARGET_TOPIC,
            "ego_odom_topic": EGO_ODOM_TOPIC,
        },
        "configuration": configuration,
        "aggregate": aggregate,
        "acceptance": {
            "passed": not failures,
            "checks": checks,
            "failures": failures,
        },
        "frames": frame_reports,
    }


def _ros_imports() -> tuple[Any, Any, Any]:
    """Import ROS bag/deserialization modules with an actionable error."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise RuntimeError(
            "ROS 2 Python modules are unavailable; source "
            "/opt/ros/jazzy/setup.bash and the matching race_common or "
            "perception-ws overlay before running this evaluator"
        ) from error
    return rosbag2_py, deserialize_message, get_message


def _open_reader(uri: Path) -> tuple[Any, dict[str, str], Any, Any]:
    rosbag2_py, deserialize_message, get_message = _ros_imports()
    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(
            rosbag2_py.StorageOptions(uri=str(uri), storage_id="mcap"),
            rosbag2_py.ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
    except Exception as error:
        raise RuntimeError(f"cannot open MCAP bag {uri}: {error}") from error
    topic_types = {
        topic.name: topic.type for topic in reader.get_all_topics_and_types()
    }
    return reader, topic_types, deserialize_message, get_message


def _cloud_points_from_message(
    cloud: Any,
    *,
    require_float64_timestamp: bool = False,
) -> CloudPoints:
    """Decode geometry/labels and optionally require Stage A point time.

    A few Stage B audit tools reuse this private geometry decoder for compact
    clouds that do not carry the Stage A visualization ``timestamp`` field.
    Only the Stage A reader requests the strict time-bearing schema; legacy
    geometry-only callers receive zero placeholders which they never consume.
    """

    if str(cloud.header.frame_id) != "base_link":
        raise RuntimeError(
            "Stage A segmented cloud must use frame_id=base_link, got "
            f"{cloud.header.frame_id!r}"
        )
    fields = {field.name: field for field in cloud.fields}
    required = {"x", "y", "z", "label"}
    if require_float64_timestamp:
        required.add("timestamp")
    missing = sorted(required - set(fields))
    if missing:
        raise RuntimeError(f"segmented cloud is missing fields: {missing}")
    for name in ("x", "y", "z"):
        if int(fields[name].datatype) != 7 or int(fields[name].count) != 1:
            raise RuntimeError(f"{name} must be scalar FLOAT32")
    if int(fields["label"].datatype) != 5 or int(fields["label"].count) != 1:
        raise RuntimeError("label must be scalar INT32")
    timestamp_field = fields.get("timestamp")
    if timestamp_field is not None and (
        int(timestamp_field.datatype) != 8
        or int(timestamp_field.count) != 1
    ):
        raise RuntimeError(
            "timestamp must be scalar FLOAT64 relative seconds"
        )
    point_count = int(cloud.width) * int(cloud.height)
    if point_count <= 0:
        raise RuntimeError("segmented cloud contains no points")
    expected_row_step = int(cloud.point_step) * int(cloud.width)
    if int(cloud.row_step) != expected_row_step:
        raise RuntimeError(
            "row padding is unsupported for the Stage A proxy: "
            f"row_step={cloud.row_step}, expected={expected_row_step}"
        )
    expected_data_size = int(cloud.row_step) * int(cloud.height)
    if len(cloud.data) < expected_data_size:
        raise RuntimeError(
            f"PointCloud2 data is truncated: {len(cloud.data)} < "
            f"{expected_data_size}"
        )

    endian = ">" if bool(cloud.is_bigendian) else "<"
    names = ["x", "y", "z", "label"]
    formats = [f"{endian}f4"] * 3 + [f"{endian}i4"]
    offsets = [
        int(fields["x"].offset),
        int(fields["y"].offset),
        int(fields["z"].offset),
        int(fields["label"].offset),
    ]
    if timestamp_field is not None:
        names.append("timestamp")
        formats.append(f"{endian}f8")
        offsets.append(int(timestamp_field.offset))
    dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": int(cloud.point_step),
        }
    )
    view = np.frombuffer(cloud.data, dtype=dtype, count=point_count)
    relative_time_s = (
        np.asarray(view["timestamp"], dtype=np.float64)
        if timestamp_field is not None
        else np.zeros(point_count, dtype=np.float64)
    )
    return CloudPoints(
        x=np.asarray(view["x"], dtype=np.float64),
        y=np.asarray(view["y"], dtype=np.float64),
        z=np.asarray(view["z"], dtype=np.float64),
        label=np.asarray(view["label"], dtype=np.int32),
        relative_time_s=relative_time_s,
    )


def read_stage_a_frames(stage_a_bag: Path) -> list[CloudFrame]:
    """Read only Stage A segmented output clouds."""

    reader, topic_types, deserialize_message, get_message = _open_reader(
        stage_a_bag
    )
    actual_type = topic_types.get(SEGMENTED_TOPIC)
    if actual_type != "sensor_msgs/msg/PointCloud2":
        raise RuntimeError(
            f"{SEGMENTED_TOPIC} has type {actual_type!r}, expected "
            "sensor_msgs/msg/PointCloud2"
        )
    try:
        message_class = get_message(actual_type)
    except Exception as error:
        raise RuntimeError(
            f"cannot load {actual_type}; source the ROS 2 overlay: {error}"
        ) from error

    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(rosbag2_py.StorageFilter(topics=[SEGMENTED_TOPIC]))
    frames: list[CloudFrame] = []
    try:
        while reader.has_next():
            topic, serialized, _ = reader.read_next()
            if topic != SEGMENTED_TOPIC:
                continue
            cloud = deserialize_message(serialized, message_class)
            frames.append(
                CloudFrame(
                    stamp_ns=ros_stamp_ns(cloud.header.stamp),
                    frame_id=str(cloud.header.frame_id),
                    points=_cloud_points_from_message(
                        cloud, require_float64_timestamp=True
                    ),
                )
            )
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize Stage A output {stage_a_bag}: {error}"
        ) from error
    if not frames:
        raise RuntimeError(
            f"{stage_a_bag} contains no {SEGMENTED_TOPIC} messages"
        )
    return sorted(frames, key=lambda frame: frame.stamp_ns)


def read_truth_samples(
    raw_bag: Path,
    start_ns: int,
    end_ns: int,
    target_id: int,
) -> tuple[list[PoseSample], list[PoseSample]]:
    """Read bounded target/ego samples from the raw Laguna bag."""

    reader, topic_types, deserialize_message, get_message = _open_reader(
        raw_bag
    )
    expected = {
        TARGET_TOPIC: "race_msgs/msg/TrackedObjectArray",
        EGO_ODOM_TOPIC: "nav_msgs/msg/Odometry",
    }
    classes: dict[str, Any] = {}
    for topic, expected_type in expected.items():
        actual_type = topic_types.get(topic)
        if actual_type != expected_type:
            raise RuntimeError(
                f"{topic} has type {actual_type!r}, expected {expected_type}"
            )
        try:
            classes[topic] = get_message(actual_type)
        except Exception as error:
            raise RuntimeError(
                f"cannot load {actual_type}; source race_common or "
                f"perception-ws install/setup.bash: {error}"
            ) from error

    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(
        rosbag2_py.StorageFilter(topics=list(expected))
    )
    margin_ns = 2_000_000_000
    reader.seek(max(0, int(start_ns) - margin_ns))
    target_samples: list[PoseSample] = []
    ego_samples: list[PoseSample] = []
    try:
        while reader.has_next():
            topic, serialized, bag_stamp_ns = reader.read_next()
            if int(bag_stamp_ns) > int(end_ns) + margin_ns:
                break
            message = deserialize_message(serialized, classes[topic])
            if topic == TARGET_TOPIC:
                for tracked in message.objects:
                    if (
                        int(tracked.header.id) != target_id
                        or int(tracked.header.source)
                        != SOURCE_TRANSPONDER
                    ):
                        continue
                    _require_frame_id(
                        tracked.header.frame_id,
                        MAP_FRAME_ID,
                        "target reference",
                    )
                    target_samples.append(
                        PoseSample(
                            stamp_ns=ros_stamp_ns(tracked.header.stamp),
                            pose=Pose2(
                                x=float(tracked.pose.position.x),
                                y=float(tracked.pose.position.y),
                                yaw=quaternion_yaw(
                                    tracked.pose.orientation
                                ),
                            ),
                        )
                    )
                continue

            _require_frame_id(
                message.header.frame_id,
                MAP_FRAME_ID,
                "ego reference parent",
            )
            _require_frame_id(
                message.child_frame_id,
                EGO_CHILD_FRAME_ID,
                "ego reference child",
            )
            ego_samples.append(
                PoseSample(
                    stamp_ns=ros_stamp_ns(message.header.stamp),
                    pose=Pose2(
                        x=float(message.pose.pose.position.x),
                        y=float(message.pose.pose.position.y),
                        yaw=quaternion_yaw(
                            message.pose.pose.orientation
                        ),
                    ),
                )
            )
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize truth/reference data from {raw_bag}: {error}"
        ) from error

    target_samples = _deduplicate_samples(target_samples)
    ego_samples = _deduplicate_samples(ego_samples)
    if not target_samples:
        raise RuntimeError(
            f"no SOURCE_TRANSPONDER id={target_id} samples found near "
            "the Stage A output interval"
        )
    if not ego_samples:
        raise RuntimeError(
            f"no {EGO_ODOM_TOPIC} samples found near the Stage A interval"
        )
    return target_samples, ego_samples


def evaluate_bags(
    stage_a_bag: Path,
    raw_bag: Path,
    config: EvaluationConfig,
) -> dict[str, Any]:
    """Load both bags and produce the complete JSON-compatible report."""

    stage_a_bag = stage_a_bag.resolve()
    raw_bag = raw_bag.resolve()
    frames = read_stage_a_frames(stage_a_bag)
    target_samples, ego_samples = read_truth_samples(
        raw_bag,
        frames[0].stamp_ns,
        frames[-1].stamp_ns,
        config.target_id,
    )
    report = build_proxy_report(
        frames,
        target_samples,
        ego_samples,
        config,
        stage_a_bag=str(stage_a_bag),
        raw_bag=str(raw_bag),
    )
    report["reference_samples"] = {
        "target": len(target_samples),
        "ego_odom": len(ego_samples),
        "target_first_stamp_ns": target_samples[0].stamp_ns,
        "target_last_stamp_ns": target_samples[-1].stamp_ns,
        "ego_first_stamp_ns": ego_samples[0].stamp_ns,
        "ego_last_stamp_ns": ego_samples[-1].stamp_ns,
    }
    return report


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and non-negative"
        )
    return parsed


def _rate(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError(
            "value must be between zero and one"
        )
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed, Figure-10-aligned opponent-pose Stage A clustering "
            "proxy. Over-segmentation is allowed, dominant share is advisory, "
            "and the transponder reference is not point-level ground truth."
        )
    )
    parser.add_argument("stage_a_bag", type=Path)
    parser.add_argument("raw_bag", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--target-id", type=_non_negative_int, default=10)
    parser.add_argument(
        "--cg-offset-x-m", type=_positive_float, default=1.248
    )
    parser.add_argument(
        "--maximum-capture-span-s",
        type=_positive_float,
        default=0.120,
        help=(
            "maximum age of a point relative to the scan-end header; "
            "matches Laguna Stage A motion_compensation.maximum_capture_span_s"
        ),
    )
    parser.add_argument(
        "--reference-max-bracket-gap-s",
        "--truth-max-bracket-gap-s",
        dest="truth_max_bracket_gap_s",
        metavar="SECONDS",
        type=_positive_float,
        default=0.25,
        help=(
            "maximum reference interpolation bracket; the truth-named "
            "option is retained as a compatibility alias"
        ),
    )
    parser.add_argument(
        "--minimum-usable-frames",
        type=_positive_int,
        default=10,
        help="minimum number of evidence-sufficient aligned frames",
    )
    parser.add_argument(
        "--minimum-reference-alignment-fraction",
        "--minimum-truth-alignment-fraction",
        dest="minimum_truth_alignment_fraction",
        metavar="FRACTION",
        type=_rate,
        default=0.50,
        help=(
            "minimum fraction of Stage A frames with scan-end ego pose and "
            "complete capture-time target alignment"
        ),
    )
    parser.add_argument(
        "--minimum-roi-points",
        type=_positive_int,
        default=100,
        help=(
            "minimum opponent-prism points needed to judge a frame; frames "
            "below this evidence threshold are excluded from mix decisions"
        ),
    )
    parser.add_argument(
        "--minimum-non-ground-roi-points",
        type=_positive_int,
        default=10,
    )
    parser.add_argument(
        "--minimum-median-non-ground-coverage",
        type=_rate,
        default=0.50,
        help="hard gate over usable frames (default: >= 0.50)",
    )
    parser.add_argument(
        "--maximum-p90-significant-vehicle-clusters",
        "--maximum-p90-significant-clusters",
        dest="maximum_p90_significant_clusters",
        metavar="COUNT",
        type=_positive_float,
        default=3.0,
        help=(
            "Figure-10-aligned over-segmentation gate over usable frames; "
            "the shorter option is retained as a compatibility alias"
        ),
    )
    parser.add_argument(
        "--maximum-dominant-extent-x-m",
        type=_positive_float,
        default=8.0,
        help="hard maximum extent of any usable frame's dominant label",
    )
    parser.add_argument(
        "--maximum-dominant-extent-y-m",
        type=_positive_float,
        default=4.0,
        help="hard maximum extent of any usable frame's dominant label",
    )
    parser.add_argument(
        "--maximum-dominant-outside-fraction",
        type=_rate,
        default=0.10,
        help="hard maximum inflated-prism spill fraction (default: <= 0.10)",
    )
    parser.add_argument(
        "--maximum-probable-mix-frames",
        type=_non_negative_int,
        default=0,
        help="hard probable-mix frame limit (default: 0)",
    )
    return parser


def _config_from_arguments(arguments: argparse.Namespace) -> EvaluationConfig:
    return EvaluationConfig(
        target_id=arguments.target_id,
        cg_offset_x_m=arguments.cg_offset_x_m,
        maximum_capture_span_s=arguments.maximum_capture_span_s,
        thresholds=ProxyThresholds(
            truth_max_bracket_gap_s=(
                arguments.truth_max_bracket_gap_s
            ),
            minimum_usable_frames=arguments.minimum_usable_frames,
            minimum_truth_alignment_fraction=(
                arguments.minimum_truth_alignment_fraction
            ),
            minimum_roi_points=arguments.minimum_roi_points,
            minimum_non_ground_roi_points=(
                arguments.minimum_non_ground_roi_points
            ),
            minimum_median_non_ground_coverage=(
                arguments.minimum_median_non_ground_coverage
            ),
            maximum_p90_significant_clusters=(
                arguments.maximum_p90_significant_clusters
            ),
            maximum_dominant_extent_x_m=(
                arguments.maximum_dominant_extent_x_m
            ),
            maximum_dominant_extent_y_m=(
                arguments.maximum_dominant_extent_y_m
            ),
            maximum_dominant_outside_fraction=(
                arguments.maximum_dominant_outside_fraction
            ),
            maximum_probable_mix_frames=(
                arguments.maximum_probable_mix_frames
            ),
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
        report = evaluate_bags(
            arguments.stage_a_bag,
            arguments.raw_bag,
            _config_from_arguments(arguments),
        )
        _emit_json(report, arguments.json_out)
        return 0 if report["acceptance"]["passed"] else 2
    except Exception as error:
        error_report = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "verdict": "ERROR",
            "proxy_not_point_ground_truth": True,
            "error": f"{type(error).__name__}: {error}",
            "inputs": {
                "stage_a_bag": str(arguments.stage_a_bag),
                "raw_bag": str(arguments.raw_bag),
            },
        }
        _emit_json(error_report, arguments.json_out)
        return 1


if __name__ == "__main__":
    sys.exit(main())
