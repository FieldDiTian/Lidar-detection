#!/usr/bin/env python3
"""Develop and cross-validate the offline Stage-B center calibration.

This tool is deliberately isolated from the online detector.  It reads only
already-produced Stage-B result bags plus their frozen evaluation JSON files.
It never opens a raw/decoded LiDAR bag and it has no option for a run offset.

The paper-aligned detector keeps its hard Algorithm-5 corner, REF/VAR decision,
and fixed W/L footprint.  Its Laguna production order is:

1. Apply the online robust-size gate (2%-98% planar span within L and an
   untrimmed 1.12*L hard cap) before pose estimation.
2. Apply deterministic oriented-IoU NMS to the hard pose.
3. Compute a parameter-free soft center from the two L2 boundary norms on each
   selected-heading axis.
4. Fit detector-minus-reference radial and tangential biases as robust linear
   functions of the uncorrected soft-center range.
5. Apply the frozen bias continuously: clamp the model range to [12,100] m,
   use a smoothstep gain below 12 m, and retain full gain above 100 m.

Ground truth is used in this script only for nearest-reference association,
coefficient fitting, and evaluation.  The output explicitly describes the
online feature contract so the fitted model cannot silently acquire a target
ID, scenario, window, timestamp, or future-frame input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


DEFAULT_LENGTH_M = 4.8666334
DEFAULT_WIDTH_M = 2.0241857
DEFAULT_ROBUST_SIZE_TRIM_FRACTION = 0.02
DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE = 1.12
DEFAULT_NMS_IOU = 0.10
DEFAULT_WINDOW_GAP_NS = 500_000_000
DEFAULT_ASSOCIATION_GATE_M = 5.0
DEFAULT_NEAR_ABSOLUTE_X_M = 40.0
DEFAULT_MINIMUM_BIAS_RANGE_M = 12.0
DEFAULT_MAXIMUM_BIAS_RANGE_M = 100.0
K_EPSILON = 1.0e-12

# The current cross-dataset cohort is identified by ROS semantic time, not by
# a result filename or a frozen result/evaluation/manifest artifact hash.  The
# intervals are the finalized raw-bag bounds audited for the two Jul-26 runs;
# they do not overlap, so an explicit dataset declaration can be checked from
# the complete S_all semantic-stamp sequence carried by the accepted manifest
# and evaluation.
CURRENT_DATASET_CONTRACTS = {
    "laguna_jul26_run1": {
        "raw_semantic_start_ns": 1_785_083_352_701_183_774,
        "raw_semantic_end_ns": 1_785_085_015_853_185_016,
        "expected_windows": 5,
        "expected_frames_per_window": 120,
        "minimum_window_span_ns": 11_800_000_000,
        "maximum_window_span_ns": 12_000_000_000,
        "pre_nms_input": False,
    },
    "laguna_jul26_run2": {
        "raw_semantic_start_ns": 1_785_088_977_420_039_891,
        "raw_semantic_end_ns": 1_785_090_527_459_116_821,
        "expected_windows": 5,
        "expected_frames_per_window": 120,
        "minimum_window_span_ns": 11_800_000_000,
        "maximum_window_span_ns": 12_000_000_000,
        "pre_nms_input": False,
    },
}
CURRENT_DATASET_PAIR = frozenset(CURRENT_DATASET_CONTRACTS)
DATASET_ID_ALIASES = {
    "laguna_jul26_run1": "laguna_jul26_run1",
    "run1": "laguna_jul26_run1",
    "run_1": "laguna_jul26_run1",
    "laguna_jul26_run2": "laguna_jul26_run2",
    "run2": "laguna_jul26_run2",
    "run_2": "laguna_jul26_run2",
}
LEGACY_EXPECTED_WINDOWS = {"formal": 8, "fresh": 5}
DEFAULT_EXPECTED_FRAMES_PER_WINDOW = 120
DEVELOPMENT_RESULT_BINDING_WHITELIST = {
    "formal": {
        "pipeline_contract": (
            "production_robust_gate_hard_nms_soft_center_bias_v1"
        ),
        "pre_nms_input": False,
        "evaluation_sha256": (
            "d8d6e12a0be0ae5daa3001c8ab59703"
            "c426b5fde9b0e42df40dd149ac2cce2b6"
        ),
        "manifest_sha256": (
            "1173d2a8d46cc2fc81424be4fdae3fa5"
            "7c65e6b0903ba2dcdbd2ac2494e831ca"
        ),
        "binding": {
            "aggregate_sha256": (
                "29d368d5dcc2547135d3a07a474e894b"
                "defed138877afdebc0dec647a8c5d4b1"
            ),
            "semantic_stamp_sha256": (
                "b6f668ec86369884e2f3179156c80a52"
                "63fcd7476b04baf7d6089bbd1c361d4d"
            ),
        },
    },
    "fresh": {
        "pipeline_contract": (
            "production_robust_gate_hard_nms_soft_center_bias_v1"
        ),
        "pre_nms_input": False,
        "evaluation_sha256": (
            "2c810fe70e42603d4e17889a81d17c85"
            "29c551236d914baabe2a41996dd63003"
        ),
        "manifest_sha256": (
            "b3dbc9fab2b88ff5bacf07e9e44cba6d"
            "194db6ffe248f81bbd6ab511a7d180e9"
        ),
        "binding": {
            "aggregate_sha256": (
                "ebc52b7650bcc6806fbe6964fd190c22"
                "742261e40b3d5c226d96e0028571f2a6"
            ),
            "semantic_stamp_sha256": (
                "5f16d3e574a3dd12653908bec189dcbc"
                "5f3ba1e08f4d939237e7608c75c996b7"
            ),
        },
    },
}


@dataclass(frozen=True)
class Point2:
    x: float
    y: float


@dataclass(frozen=True)
class HardDetectionEvidence:
    x: float
    y: float
    yaw: float
    point_count: int
    reference_inliers: int
    variance_inliers: int
    variance_score: float
    cluster_label: int


@dataclass(frozen=True)
class CalibrationFrame:
    """One reference-resolved Stage-B output frame."""

    scenario: str
    window_index: int
    stamp_ns: int
    target: Point2
    near: bool
    hard_centers: tuple[Point2, ...]
    soft_centers: tuple[Point2, ...]

    @property
    def window_key(self) -> str:
        return f"{self.scenario}:{self.window_index}"


@dataclass(frozen=True)
class WindowDefinition:
    scenario: str
    index: int
    start_stamp_ns: int
    end_stamp_ns: int
    all_frames: int
    reference_resolved_frames: int

    @property
    def key(self) -> str:
        return f"{self.scenario}:{self.index}"


@dataclass(frozen=True)
class ScenarioData:
    scenario: str
    frames: tuple[CalibrationFrame, ...]
    windows: tuple[WindowDefinition, ...]
    candidates_before_nms: int
    candidates_after_nms: int
    pre_nms_input: bool


@dataclass(frozen=True)
class LineFit:
    intercept: float
    slope: float
    iterations: int


@dataclass(frozen=True)
class BiasModel:
    radial: LineFit
    tangential: LineFit
    minimum_range_m: float
    maximum_range_m: float
    associated_training_frames: int
    in_domain_training_frames: int


@dataclass(frozen=True)
class FrameOutcome:
    error_m: float | None
    near: bool
    family_hypotheses: int


def percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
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


def robust_size_gate_accepts(
    extreme_longest_span_m: float,
    trimmed_longest_span_m: float,
    *,
    nominal_length_m: float = DEFAULT_LENGTH_M,
    hard_cap_scale: float = DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE,
) -> bool:
    """Mirror the upstream Laguna robust-size decision.

    A cluster already inside nominal length remains accepted.  A slightly
    oversized cluster is accepted only when its extreme span stays below the
    hard cap and its MBR-aligned 2%-98% longest span fits nominal length.
    """

    values = (
        extreme_longest_span_m,
        trimmed_longest_span_m,
        nominal_length_m,
        hard_cap_scale,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("robust-size inputs must be finite")
    if nominal_length_m <= 0.0 or hard_cap_scale <= 1.0:
        raise ValueError("robust-size length/cap configuration is invalid")
    if extreme_longest_span_m < 0.0 or trimmed_longest_span_m < 0.0:
        raise ValueError("robust-size spans must be non-negative")
    if extreme_longest_span_m <= nominal_length_m:
        return True
    return (
        extreme_longest_span_m <= hard_cap_scale * nominal_length_m
        and trimmed_longest_span_m <= nominal_length_m
    )


def split_window_indices(
    stamps_ns: Sequence[int],
    gap_ns: int = DEFAULT_WINDOW_GAP_NS,
) -> list[int]:
    """Assign contiguous, ordered stamps to windows using a strict gap."""

    if gap_ns <= 0:
        raise ValueError("window gap must be positive")
    if not stamps_ns:
        return []
    indices: list[int] = []
    window = 0
    previous: int | None = None
    for value in stamps_ns:
        stamp = int(value)
        if previous is not None:
            if stamp <= previous:
                raise ValueError("frame stamps must be strictly increasing")
            if stamp - previous > gap_ns:
                window += 1
        indices.append(window)
        previous = stamp
    return indices


def _validated_xy(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    if (
        x_array.ndim != 1
        or y_array.ndim != 1
        or len(x_array) == 0
        or len(x_array) != len(y_array)
    ):
        raise ValueError("x/y must be equal-length non-empty vectors")
    if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("cluster points must be finite")
    return x_array, y_array


def _soft_axis_center(
    projection: np.ndarray,
    fixed_dimension_m: float,
) -> float:
    minimum = float(np.min(projection))
    maximum = float(np.max(projection))
    to_minimum = projection - minimum
    to_maximum = maximum - projection
    norm_minimum = math.sqrt(float(np.dot(to_minimum, to_minimum)))
    norm_maximum = math.sqrt(float(np.dot(to_maximum, to_maximum)))
    center_from_minimum = minimum + 0.5 * fixed_dimension_m
    center_from_maximum = maximum - 0.5 * fixed_dimension_m
    denominator = norm_minimum + norm_maximum
    if denominator <= K_EPSILON:
        return 0.5 * (center_from_minimum + center_from_maximum)
    # This is normalized inverse-L2 weighting without divisions by either
    # individual norm. A small minimum-boundary norm gives the minimum-boundary
    # center a large (opposite-norm) weight.
    return (
        norm_maximum * center_from_minimum
        + norm_minimum * center_from_maximum
    ) / denominator


def _hard_axis_center(
    projection: np.ndarray,
    fixed_dimension_m: float,
) -> float:
    minimum = float(np.min(projection))
    maximum = float(np.max(projection))
    to_minimum = projection - minimum
    to_maximum = maximum - projection
    norm_minimum_squared = float(np.dot(to_minimum, to_minimum))
    norm_maximum_squared = float(np.dot(to_maximum, to_maximum))
    if norm_minimum_squared <= norm_maximum_squared:
        return minimum + 0.5 * fixed_dimension_m
    return maximum - 0.5 * fixed_dimension_m


def hard_fixed_rectangle_center(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    yaw: float,
    length_m: float,
    width_m: float,
) -> Point2:
    """Recompute Algorithm-5's hard center from cluster points and yaw."""

    x_array, y_array = _validated_xy(x, y)
    values = (yaw, length_m, width_m)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("rectangle parameters must be finite")
    if length_m <= 0.0 or width_m <= 0.0:
        raise ValueError("fixed dimensions must be positive")
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    longitudinal = cosine * x_array + sine * y_array
    lateral = -sine * x_array + cosine * y_array
    center_u = _hard_axis_center(longitudinal, length_m)
    center_v = _hard_axis_center(lateral, width_m)
    return Point2(
        x=cosine * center_u - sine * center_v,
        y=sine * center_u + cosine * center_v,
    )


def soft_fixed_rectangle_center(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    yaw: float,
    length_m: float,
    width_m: float,
) -> Point2:
    """Return the parameter-free L2-soft fixed-footprint center."""

    x_array, y_array = _validated_xy(x, y)
    values = (yaw, length_m, width_m)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("rectangle parameters must be finite")
    if length_m <= 0.0 or width_m <= 0.0:
        raise ValueError("fixed dimensions must be positive")
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    longitudinal = cosine * x_array + sine * y_array
    lateral = -sine * x_array + cosine * y_array
    center_u = _soft_axis_center(longitudinal, length_m)
    center_v = _soft_axis_center(lateral, width_m)
    return Point2(
        x=cosine * center_u - sine * center_v,
        y=sine * center_u + cosine * center_v,
    )


def _rectangle_corners(
    x: float,
    y: float,
    yaw: float,
    length_m: float,
    width_m: float,
) -> tuple[Point2, ...]:
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    half_length = 0.5 * length_m
    half_width = 0.5 * width_m

    def transform(longitudinal: float, lateral: float) -> Point2:
        return Point2(
            x=x + cosine * longitudinal - sine * lateral,
            y=y + sine * longitudinal + cosine * lateral,
        )

    return (
        transform(-half_length, -half_width),
        transform(half_length, -half_width),
        transform(half_length, half_width),
        transform(-half_length, half_width),
    )


def _cross(origin: Point2, first: Point2, second: Point2) -> float:
    return (first.x - origin.x) * (second.y - origin.y) - (
        first.y - origin.y
    ) * (second.x - origin.x)


def _line_intersection(
    start: Point2,
    end: Point2,
    first: Point2,
    second: Point2,
) -> Point2:
    direction_x = end.x - start.x
    direction_y = end.y - start.y
    edge_x = second.x - first.x
    edge_y = second.y - first.y
    denominator = direction_x * edge_y - direction_y * edge_x
    if abs(denominator) < 1.0e-14:
        return end
    fraction = (
        (first.x - start.x) * edge_y
        - (first.y - start.y) * edge_x
    ) / denominator
    return Point2(
        start.x + fraction * direction_x,
        start.y + fraction * direction_y,
    )


def _clip_convex_polygon(
    subject: Sequence[Point2],
    clipper: Sequence[Point2],
) -> list[Point2]:
    output = list(subject)
    for edge in range(len(clipper)):
        first = clipper[edge]
        second = clipper[(edge + 1) % len(clipper)]
        input_polygon = output
        output = []
        if not input_polygon:
            break
        start = input_polygon[-1]
        start_inside = _cross(first, second, start) >= -1.0e-10
        for end in input_polygon:
            end_inside = _cross(first, second, end) >= -1.0e-10
            if end_inside:
                if not start_inside:
                    output.append(
                        _line_intersection(start, end, first, second)
                    )
                output.append(end)
            elif start_inside:
                output.append(
                    _line_intersection(start, end, first, second)
                )
            start = end
            start_inside = end_inside
    return output


def _polygon_area(polygon: Sequence[Point2]) -> float:
    if len(polygon) < 3:
        return 0.0
    doubled = 0.0
    for index, first in enumerate(polygon):
        second = polygon[(index + 1) % len(polygon)]
        doubled += first.x * second.y - first.y * second.x
    return 0.5 * abs(doubled)


def oriented_vehicle_iou(
    first: Any,
    second: Any,
    length_m: float,
    width_m: float,
) -> float:
    """Match the C++ fixed-planar-footprint IoU used by Stage-B NMS."""

    values = (
        float(first.x),
        float(first.y),
        float(first.yaw),
        float(second.x),
        float(second.y),
        float(second.yaw),
        length_m,
        width_m,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("IoU inputs must be finite")
    if length_m <= 0.0 or width_m <= 0.0:
        raise ValueError("IoU dimensions must be positive")
    dx = float(first.x) - float(second.x)
    dy = float(first.y) - float(second.y)
    if dx * dx + dy * dy > length_m * length_m + width_m * width_m:
        return 0.0
    first_corners = _rectangle_corners(
        float(first.x),
        float(first.y),
        float(first.yaw),
        length_m,
        width_m,
    )
    second_corners = _rectangle_corners(
        float(second.x),
        float(second.y),
        float(second.yaw),
        length_m,
        width_m,
    )
    intersection = _polygon_area(
        _clip_convex_polygon(first_corners, second_corners)
    )
    if intersection <= 0.0:
        return 0.0
    footprint = length_m * width_m
    union = 2.0 * footprint - intersection
    return max(0.0, min(1.0, intersection / union))


def deterministic_nms_indices(
    detections: Sequence[Any],
    length_m: float,
    width_m: float,
    threshold: float,
) -> list[int]:
    """Reproduce Stage B's evidence ordering and greedy hard-pose NMS."""

    if (
        not math.isfinite(threshold)
        or threshold <= 0.0
        or threshold > 1.0
    ):
        raise ValueError("NMS threshold must be in (0, 1]")

    def quality(index: int) -> tuple[float | int, ...]:
        detection = detections[index]
        variance = float(detection.variance_score)
        if not math.isfinite(variance):
            variance = -math.inf
        return (
            -int(detection.point_count),
            -max(
                int(detection.reference_inliers),
                int(detection.variance_inliers),
            ),
            -int(detection.reference_inliers),
            -int(detection.variance_inliers),
            -variance,
            int(detection.cluster_label),
            index,
        )

    retained: list[int] = []
    for candidate in sorted(range(len(detections)), key=quality):
        if all(
            oriented_vehicle_iou(
                detections[candidate],
                detections[accepted],
                length_m,
                width_m,
            )
            < threshold
            for accepted in retained
        ):
            retained.append(candidate)
    return sorted(retained)


def huber_irls_line(
    ranges_m: Sequence[float] | np.ndarray,
    residuals_m: Sequence[float] | np.ndarray,
    *,
    huber_delta: float = 1.345,
    maximum_iterations: int = 50,
    convergence_tolerance: float = 1.0e-12,
) -> LineFit:
    """Fit ``residual = intercept + slope * range`` with Huber IRLS."""

    ranges = np.asarray(ranges_m, dtype=np.float64)
    residuals = np.asarray(residuals_m, dtype=np.float64)
    if (
        ranges.ndim != 1
        or residuals.ndim != 1
        or len(ranges) < 2
        or len(ranges) != len(residuals)
    ):
        raise ValueError("IRLS needs at least two paired scalar samples")
    if not np.all(np.isfinite(ranges)) or not np.all(
        np.isfinite(residuals)
    ):
        raise ValueError("IRLS samples must be finite")
    if float(np.ptp(ranges)) <= K_EPSILON:
        raise ValueError("IRLS ranges must contain variation")
    if (
        not math.isfinite(huber_delta)
        or huber_delta <= 0.0
        or maximum_iterations <= 0
        or not math.isfinite(convergence_tolerance)
        or convergence_tolerance <= 0.0
    ):
        raise ValueError("invalid IRLS configuration")

    design = np.column_stack((np.ones(len(ranges)), ranges))
    coefficients = np.linalg.lstsq(
        design, residuals, rcond=None
    )[0]
    iterations = 0
    for iterations in range(1, maximum_iterations + 1):
        residual = residuals - design @ coefficients
        center = float(np.median(residual))
        scale = (
            1.4826 * float(np.median(np.abs(residual - center))) + 1.0e-9
        )
        cutoff = huber_delta * scale
        weights = np.minimum(
            1.0,
            cutoff / (np.abs(residual - center) + 1.0e-12),
        )
        square_root = np.sqrt(weights)
        updated = np.linalg.lstsq(
            design * square_root[:, None],
            residuals * square_root,
            rcond=None,
        )[0]
        delta = float(np.max(np.abs(updated - coefficients)))
        coefficients = updated
        if delta < convergence_tolerance:
            break
    return LineFit(
        intercept=float(coefficients[0]),
        slope=float(coefficients[1]),
        iterations=iterations,
    )


def _nearest_association(
    centers: Sequence[Point2],
    target: Point2,
    gate_m: float,
) -> tuple[Point2 | None, float | None, int]:
    distances = [
        math.hypot(center.x - target.x, center.y - target.y)
        for center in centers
    ]
    hypotheses = sum(distance <= gate_m for distance in distances)
    if not distances:
        return None, None, hypotheses
    index = min(range(len(distances)), key=distances.__getitem__)
    if distances[index] > gate_m:
        return None, None, hypotheses
    return centers[index], distances[index], hypotheses


def fit_bias_model(
    frames: Sequence[CalibrationFrame],
    *,
    association_gate_m: float,
    minimum_range_m: float,
    maximum_range_m: float,
) -> BiasModel:
    if not frames:
        raise ValueError("bias fitting requires training frames")
    if (
        not math.isfinite(association_gate_m)
        or association_gate_m <= 0.0
        or not math.isfinite(minimum_range_m)
        or not math.isfinite(maximum_range_m)
        or minimum_range_m <= 0.0
        or maximum_range_m <= minimum_range_m
    ):
        raise ValueError("invalid association/range configuration")

    ranges: list[float] = []
    radial_errors: list[float] = []
    tangential_errors: list[float] = []
    associated = 0
    for frame in frames:
        center, _, _ = _nearest_association(
            frame.soft_centers,
            frame.target,
            association_gate_m,
        )
        if center is None:
            continue
        associated += 1
        range_m = math.hypot(center.x, center.y)
        if not minimum_range_m <= range_m <= maximum_range_m:
            continue
        unit_x = center.x / range_m
        unit_y = center.y / range_m
        error_x = center.x - frame.target.x
        error_y = center.y - frame.target.y
        ranges.append(range_m)
        radial_errors.append(error_x * unit_x + error_y * unit_y)
        tangential_errors.append(-error_x * unit_y + error_y * unit_x)
    radial = huber_irls_line(ranges, radial_errors)
    tangential = huber_irls_line(ranges, tangential_errors)
    return BiasModel(
        radial=radial,
        tangential=tangential,
        minimum_range_m=minimum_range_m,
        maximum_range_m=maximum_range_m,
        associated_training_frames=associated,
        in_domain_training_frames=len(ranges),
    )


def apply_bias_model(center: Point2, model: BiasModel) -> Point2:
    """Correct a soft center with the production-continuous range policy."""

    range_m = math.hypot(center.x, center.y)
    if range_m <= K_EPSILON:
        return center
    fit_range_m = min(
        model.maximum_range_m,
        max(model.minimum_range_m, range_m),
    )
    if range_m < model.minimum_range_m:
        normalized = range_m / model.minimum_range_m
        gain = normalized * normalized * (3.0 - 2.0 * normalized)
    else:
        gain = 1.0
    unit_x = center.x / range_m
    unit_y = center.y / range_m
    radial_bias = (
        model.radial.intercept + model.radial.slope * fit_range_m
    )
    tangential_bias = (
        model.tangential.intercept + model.tangential.slope * fit_range_m
    )
    return Point2(
        x=center.x
        - gain * (radial_bias * unit_x - tangential_bias * unit_y),
        y=center.y
        - gain * (radial_bias * unit_y + tangential_bias * unit_x),
    )


def evaluate_frames(
    frames: Sequence[CalibrationFrame],
    *,
    use_soft_centers: bool,
    association_gate_m: float,
    model: BiasModel | None = None,
) -> list[FrameOutcome]:
    outcomes: list[FrameOutcome] = []
    for frame in frames:
        centers = (
            frame.soft_centers
            if use_soft_centers
            else frame.hard_centers
        )
        if model is not None:
            if not use_soft_centers:
                raise ValueError("the bias model is defined on soft centers")
            centers = tuple(apply_bias_model(center, model) for center in centers)
        _, error, hypotheses = _nearest_association(
            centers,
            frame.target,
            association_gate_m,
        )
        outcomes.append(
            FrameOutcome(
                error_m=error,
                near=frame.near,
                family_hypotheses=hypotheses,
            )
        )
    return outcomes


def summarize_outcomes(
    outcomes: Sequence[FrameOutcome],
) -> dict[str, Any]:
    errors = [
        float(outcome.error_m)
        for outcome in outcomes
        if outcome.error_m is not None
    ]
    near_eligible = sum(outcome.near for outcome in outcomes)
    near_matched = sum(
        outcome.near and outcome.error_m is not None
        for outcome in outcomes
    )
    matched = len(errors)
    frames = len(outcomes)
    hypotheses = sum(outcome.family_hypotheses for outcome in outcomes)
    scans_with_multiple = sum(
        outcome.family_hypotheses > 1 for outcome in outcomes
    )
    return {
        "reference_resolved_frames": frames,
        "matched": matched,
        "recall": matched / frames if frames else None,
        "near_abs_x_frames": near_eligible,
        "near_matched": near_matched,
        "near_recall": (
            near_matched / near_eligible if near_eligible else None
        ),
        "target_family_hypotheses": hypotheses,
        "fragmentation_proxy_count": hypotheses - matched,
        "scans_with_multiple_target_family_hypotheses": scans_with_multiple,
        "position_error_m": {
            "n": matched,
            "mean": (
                float(sum(errors) / matched) if matched else None
            ),
            "median": percentile(errors, 0.5),
            "p95": percentile(errors, 0.95),
            "maximum": max(errors) if errors else None,
        },
    }


def _model_dict(model: BiasModel) -> dict[str, Any]:
    return {
        "range_domain_m": {
            "minimum": model.minimum_range_m,
            "maximum": model.maximum_range_m,
            "range_source": "uncorrected_soft_base_center",
            "fit_range_policy": "clamp_to_training_domain",
            "gain_below_minimum": "smoothstep(range/minimum)",
            "gain_at_or_above_minimum": 1.0,
            "above_maximum_policy": "full_gain_with_fit_range_clamped_to_maximum",
        },
        "radial_detector_minus_reference_m": {
            "intercept": model.radial.intercept,
            "slope_per_m": model.radial.slope,
            "irls_iterations": model.radial.iterations,
        },
        "tangential_detector_minus_reference_m": {
            "intercept": model.tangential.intercept,
            "slope_per_m": model.tangential.slope,
            "irls_iterations": model.tangential.iterations,
        },
        "associated_training_frames": model.associated_training_frames,
        "in_domain_training_frames": model.in_domain_training_frames,
    }


def _config_parameters(model: BiasModel) -> dict[str, float | bool]:
    """Render the exact ROS parameter values consumed by production."""

    return {
        "estimator.soft_boundary_center_enabled": True,
        "estimator.offline_reference_bias_correction_enabled": True,
        "estimator.center_bias_min_range_m": model.minimum_range_m,
        "estimator.center_bias_max_range_m": model.maximum_range_m,
        "estimator.radial_bias_intercept_m": model.radial.intercept,
        "estimator.radial_bias_slope": model.radial.slope,
        "estimator.tangential_bias_intercept_m": model.tangential.intercept,
        "estimator.tangential_bias_slope": model.tangential.slope,
    }


def _metric_delta(
    calibrated: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    calibrated_p95 = calibrated["position_error_m"]["p95"]
    baseline_p95 = baseline["position_error_m"]["p95"]
    return {
        "matched": calibrated["matched"] - baseline["matched"],
        "near_matched": (
            calibrated["near_matched"] - baseline["near_matched"]
        ),
        "position_median_m": (
            None
            if calibrated["position_error_m"]["median"] is None
            or baseline["position_error_m"]["median"] is None
            else calibrated["position_error_m"]["median"]
            - baseline["position_error_m"]["median"]
        ),
        "position_p95_m": (
            None
            if calibrated_p95 is None or baseline_p95 is None
            else calibrated_p95 - baseline_p95
        ),
    }


def _window_dictionary(window: WindowDefinition) -> dict[str, Any]:
    return {
        "key": window.key,
        "scenario": window.scenario,
        "index": window.index,
        "start_stamp_ns": window.start_stamp_ns,
        "end_stamp_ns": window.end_stamp_ns,
        "all_frames": window.all_frames,
        "reference_resolved_frames": window.reference_resolved_frames,
    }


def _development_identity_is_whitelist_verified(
    identity: dict[str, Any] | None,
) -> bool:
    if not identity or identity.get("development_whitelist_verified") is not True:
        return False
    scenarios = identity.get("scenarios")
    if not isinstance(scenarios, dict):
        return False
    for name, whitelist_entry in DEVELOPMENT_RESULT_BINDING_WHITELIST.items():
        observed = scenarios.get(name)
        if not isinstance(observed, dict):
            return False
        if observed.get("development_whitelist_verified") is not True:
            return False
        if observed.get("result_binding") != whitelist_entry["binding"]:
            return False
        evaluation = observed.get("evaluation")
        manifest = observed.get("manifest")
        if (
            not isinstance(evaluation, dict)
            or evaluation.get("sha256")
            != whitelist_entry["evaluation_sha256"]
            or not isinstance(manifest, dict)
            or manifest.get("sha256") != whitelist_entry["manifest_sha256"]
            or observed.get("pre_nms_input")
            != whitelist_entry["pre_nms_input"]
        ):
            return False
    return True


def _development_identity_is_verified(
    identity: dict[str, Any] | None,
) -> bool:
    """Accept either the legacy whitelist or the current manifest contract."""

    if _development_identity_is_whitelist_verified(identity):
        return True
    if not identity or identity.get("development_inputs_verified") is not True:
        return False
    scenarios = identity.get("scenarios")
    if not isinstance(scenarios, dict) or len(scenarios) != 2:
        return False
    dataset_ids = {
        observed.get("dataset_id")
        for observed in scenarios.values()
        if isinstance(observed, dict)
    }
    if dataset_ids != CURRENT_DATASET_PAIR:
        return False
    for name, observed in scenarios.items():
        if not isinstance(observed, dict):
            return False
        window_contract = observed.get("window_contract")
        binding = observed.get("result_binding")
        if (
            observed.get("input_contract_verified") is not True
            or observed.get("verification_mode")
            != "canonical_manifest_dataset_time_contract"
            or observed.get("dataset_id") != name
            or observed.get("fixed_artifact_sha_required") is not False
            or not isinstance(window_contract, dict)
            or window_contract.get("verified") is not True
            or not isinstance(binding, dict)
            or not isinstance(binding.get("aggregate_sha256"), str)
            or not isinstance(binding.get("semantic_stamp_sha256"), str)
        ):
            return False
    return True


def build_cross_validation_report(
    scenarios: Sequence[ScenarioData],
    *,
    association_gate_m: float = DEFAULT_ASSOCIATION_GATE_M,
    minimum_range_m: float = DEFAULT_MINIMUM_BIAS_RANGE_M,
    maximum_range_m: float = DEFAULT_MAXIMUM_BIAS_RANGE_M,
    window_gap_ns: int = DEFAULT_WINDOW_GAP_NS,
    input_identity: dict[str, Any] | None = None,
    length_m: float = DEFAULT_LENGTH_M,
    width_m: float = DEFAULT_WIDTH_M,
    nms_iou_threshold: float = DEFAULT_NMS_IOU,
) -> dict[str, Any]:
    if len(scenarios) != 2:
        raise ValueError("exactly two development scenarios are required")
    if (
        isinstance(input_identity, dict)
        and input_identity.get("verification_mode")
        == "canonical_manifest_dataset_time_contract"
    ):
        # The formal/fresh CLI slots are transport roles only. Canonicalize the
        # current dataset order so fitting and fold output do not acquire tiny
        # floating-point differences when run1/run2 are supplied in reverse.
        scenarios = tuple(sorted(scenarios, key=lambda item: item.scenario))
    names = [scenario.scenario for scenario in scenarios]
    if len(set(names)) != len(names):
        raise ValueError("scenario names must be unique")
    all_frames = [
        frame for scenario in scenarios for frame in scenario.frames
    ]
    windows = [
        window for scenario in scenarios for window in scenario.windows
    ]
    if not all_frames or not windows:
        raise ValueError("development inputs contain no frames/windows")
    window_keys = [window.key for window in windows]
    if len(window_keys) != len(set(window_keys)):
        raise ValueError("window keys must be unique")
    development_binding_verified = _development_identity_is_verified(
        input_identity
    )
    scenario_identities = (
        input_identity.get("scenarios", {})
        if isinstance(input_identity, dict)
        else {}
    )
    if development_binding_verified:
        for scenario in scenarios:
            frozen_pre_nms = scenario_identities[scenario.scenario][
                "pre_nms_input"
            ]
            if scenario.pre_nms_input != frozen_pre_nms:
                raise ValueError(
                    f"{scenario.scenario} NMS declaration differs from its "
                    "frozen development input"
                )

    baseline_outcomes = evaluate_frames(
        all_frames,
        use_soft_centers=False,
        association_gate_m=association_gate_m,
    )
    baseline = summarize_outcomes(baseline_outcomes)
    soft_only = summarize_outcomes(
        evaluate_frames(
            all_frames,
            use_soft_centers=True,
            association_gate_m=association_gate_m,
        )
    )

    oof_outcomes: list[FrameOutcome] = []
    fold_reports: list[dict[str, Any]] = []
    for window in windows:
        training = [
            frame
            for frame in all_frames
            if frame.window_key != window.key
        ]
        testing = [
            frame
            for frame in all_frames
            if frame.window_key == window.key
        ]
        model = fit_bias_model(
            training,
            association_gate_m=association_gate_m,
            minimum_range_m=minimum_range_m,
            maximum_range_m=maximum_range_m,
        )
        baseline_fold = summarize_outcomes(
            evaluate_frames(
                testing,
                use_soft_centers=False,
                association_gate_m=association_gate_m,
            )
        )
        calibrated_outcomes = evaluate_frames(
            testing,
            use_soft_centers=True,
            association_gate_m=association_gate_m,
            model=model,
        )
        calibrated_fold = summarize_outcomes(calibrated_outcomes)
        oof_outcomes.extend(calibrated_outcomes)
        fold_reports.append(
            {
                "held_out_window": _window_dictionary(window),
                "training_window_keys": [
                    key for key in window_keys if key != window.key
                ],
                "model": _model_dict(model),
                "baseline": baseline_fold,
                "calibrated": calibrated_fold,
                "delta": _metric_delta(calibrated_fold, baseline_fold),
            }
        )
    oof = summarize_outcomes(oof_outcomes)

    leave_scenario: dict[str, Any] = {}
    for scenario in scenarios:
        training = [
            frame
            for other in scenarios
            if other.scenario != scenario.scenario
            for frame in other.frames
        ]
        model = fit_bias_model(
            training,
            association_gate_m=association_gate_m,
            minimum_range_m=minimum_range_m,
            maximum_range_m=maximum_range_m,
        )
        baseline_scenario = summarize_outcomes(
            evaluate_frames(
                scenario.frames,
                use_soft_centers=False,
                association_gate_m=association_gate_m,
            )
        )
        calibrated_scenario = summarize_outcomes(
            evaluate_frames(
                scenario.frames,
                use_soft_centers=True,
                association_gate_m=association_gate_m,
                model=model,
            )
        )
        leave_scenario[scenario.scenario] = {
            "training_scenarios": [
                name for name in names if name != scenario.scenario
            ],
            "model": _model_dict(model),
            "baseline": baseline_scenario,
            "calibrated": calibrated_scenario,
            "delta": _metric_delta(
                calibrated_scenario,
                baseline_scenario,
            ),
        }

    frozen_model = fit_bias_model(
        all_frames,
        association_gate_m=association_gate_m,
        minimum_range_m=minimum_range_m,
        maximum_range_m=maximum_range_m,
    )
    frozen_overall = summarize_outcomes(
        evaluate_frames(
            all_frames,
            use_soft_centers=True,
            association_gate_m=association_gate_m,
            model=frozen_model,
        )
    )
    frozen_by_scenario: dict[str, Any] = {}
    for scenario in scenarios:
        scenario_baseline = summarize_outcomes(
            evaluate_frames(
                scenario.frames,
                use_soft_centers=False,
                association_gate_m=association_gate_m,
            )
        )
        scenario_calibrated = summarize_outcomes(
            evaluate_frames(
                scenario.frames,
                use_soft_centers=True,
                association_gate_m=association_gate_m,
                model=frozen_model,
            )
        )
        frozen_by_scenario[scenario.scenario] = {
            "baseline": scenario_baseline,
            "calibrated": scenario_calibrated,
            "delta": _metric_delta(
                scenario_calibrated,
                scenario_baseline,
            ),
        }

    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_center_calibration_development_cv",
        "method": {
            "dimensionality": "planar_2d",
            "sequence": [
                "robust_size_gate_before_pose_estimation",
                "paper_aligned_hard_REF_VAR_fixed_rectangle",
                "hard_pose_oriented_iou_nms",
                "parameter_free_l2_soft_center",
                "continuous_frozen_radial_tangential_linear_bias",
            ],
            "robust_size_gate": {
                "execution": (
                    "required upstream in production before hard-pose NMS; "
                    "the exact input pipeline contract is disclosed per scenario"
                ),
                "trim_fraction": DEFAULT_ROBUST_SIZE_TRIM_FRACTION,
                "trimmed_span": "MBR-aligned 2%-98% longest planar span <= L",
                "extreme_span_hard_cap_scale": (
                    DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE
                ),
                "ground_truth_used": False,
            },
            "soft_center": (
                "on each selected-yaw axis, inverse-L2-normalized blend of "
                "the fixed center anchored at the minimum and maximum "
                "observed boundaries"
            ),
            "fixed_vehicle_length_m": length_m,
            "fixed_vehicle_width_m": width_m,
            "nms_iou_threshold": nms_iou_threshold,
            "association_gate_m": association_gate_m,
            "bias_fit": {
                "model": "detector_minus_reference = intercept + slope*range",
                "basis": "uncorrected soft-center radial/tangential",
                "loss": "Huber IRLS",
                "huber_delta": 1.345,
                "scale": "1.4826*median_absolute_deviation + 1e-9",
                "maximum_iterations": 50,
                "coefficient_tolerance": 1.0e-12,
                "training_range_policy": (
                    "associate and fit only inside "
                    f"[{minimum_range_m},{maximum_range_m}]m"
                ),
            },
            "bias_application": {
                "fit_range": (
                    "clamp(uncorrected_soft_range,"
                    f"{minimum_range_m}m,{maximum_range_m}m)"
                ),
                "below_minimum_gain": (
                    f"smoothstep(range/{minimum_range_m}m)"
                ),
                "at_or_above_minimum_gain": 1.0,
                "above_maximum_policy": (
                    "do_not_switch_off; clamp fit range to "
                    f"{maximum_range_m}m"
                ),
            },
            "ground_truth_policy": {
                "used_offline_for": [
                    "nearest association inside 5m",
                    "IRLS coefficient fitting",
                    "development error measurement",
                ],
                "online_features": [
                    "current cluster planar x/y",
                    "current cluster extreme and 2%-98% planar spans",
                    "selected Stage-B body yaw",
                    "fixed vehicle length/width",
                    "frozen four bias coefficients",
                ],
                "forbidden_online_features": [
                    "transponder or tracked-object message",
                    "target ID",
                    "scenario or window identity",
                    "run offset",
                    "future frame",
                    "reference position or velocity",
                ],
                "raw_or_decoded_bag_read": False,
                "sealed_offsets_read": (
                    [] if development_binding_verified else None
                ),
                "sealed_offsets_claim_requires_whitelist_binding": True,
                "sealed_offsets_claim_requires_verified_input_binding": True,
            },
        },
        "inputs": input_identity or {
            "development_whitelist_verified": False,
        },
        "scenario_processing": {
            scenario.scenario: {
                "input_pipeline_contract": (
                    scenario_identities.get(scenario.scenario, {}).get(
                        "pipeline_contract", "unverified"
                    )
                ),
                "pre_nms_input": scenario.pre_nms_input,
                "candidates_before_nms": scenario.candidates_before_nms,
                "candidates_after_nms": scenario.candidates_after_nms,
            }
            for scenario in scenarios
        },
        "fold_definition": {
            "strategy": "leave_one_contiguous_window_out",
            "gap_ns": window_gap_ns,
            "gap_rule": "new window iff current_stamp-previous_stamp > gap_ns",
            "whole_window_only": True,
            "ordered_window_keys": window_keys,
            "windows": [_window_dictionary(window) for window in windows],
        },
        "baseline": baseline,
        "soft_center_without_bias": {
            "metrics": soft_only,
            "delta": _metric_delta(soft_only, baseline),
        },
        "leave_one_window_out": {
            "folds": fold_reports,
            "aggregate_oof": oof,
            "delta": _metric_delta(oof, baseline),
        },
        "leave_one_scenario_out": leave_scenario,
        "frozen_model": {
            "model": _model_dict(frozen_model),
            "config_parameters": _config_parameters(frozen_model),
            "development_metrics": frozen_overall,
            "delta": _metric_delta(frozen_overall, baseline),
            "by_scenario": frozen_by_scenario,
        },
        "limitations": [
            (
                "The transponder-derived target pose is an operational "
                "reference, not independent point-level semantic truth."
            ),
            (
                "Each scenario records whether its input is pre- or post-NMS; "
                "deterministic hard-pose IoU NMS is replayed only for pre-NMS "
                "inputs, and post-NMS inputs are never suppressed twice."
            ),
            (
                "This is development cross-validation, not sealed acceptance."
            ),
        ],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"not a file: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def bag_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"not a bag directory: {resolved}")
    files = sorted(
        candidate
        for candidate in resolved.rglob("*")
        if candidate.is_file()
    )
    if not files:
        raise ValueError(f"bag directory is empty: {resolved}")
    inventory = []
    aggregate = hashlib.sha256()
    for candidate in files:
        relative = str(candidate.relative_to(resolved))
        size = candidate.stat().st_size
        digest = _sha256(candidate)
        inventory.append(
            {
                "relative_path": relative,
                "size_bytes": size,
                "sha256": digest,
            }
        )
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(digest.encode("ascii"))
        aggregate.update(b"\n")
    return {
        "path": str(resolved),
        "files": inventory,
        "aggregate_sha256": aggregate.hexdigest(),
    }


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.resolve(strict=True).read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be an object")
    return value


def _evaluation_semantic_stamps(
    evaluation: dict[str, Any],
    *,
    scenario: str,
    require_current_contract: bool,
) -> list[int]:
    if evaluation.get("schema_version") != 2:
        raise ValueError(f"{scenario} evaluation schema_version must be 2")
    frames = evaluation.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{scenario} evaluation has no frames")
    stamps: list[int] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(
                f"{scenario} evaluation frame {index} is not an object"
            )
        stamp = frame.get("stamp_ns")
        if isinstance(stamp, bool) or not isinstance(stamp, int):
            raise ValueError(
                f"{scenario} evaluation frame {index} has invalid stamp_ns"
            )
        if require_current_contract and frame.get("all_scan") is not True:
            raise ValueError(
                f"{scenario} evaluation frame {index} is not in S_all"
            )
        stamps.append(stamp)
    if any(
        second <= first for first, second in zip(stamps, stamps[1:])
    ):
        raise ValueError(
            f"{scenario} evaluation stamps are not strictly ascending"
        )
    if require_current_contract:
        scan_sets = evaluation.get("scan_sets")
        if not isinstance(scan_sets, dict):
            raise ValueError(f"{scenario} evaluation has no scan_sets")
        all_scans = scan_sets.get("S_all")
        if (
            not isinstance(all_scans, dict)
            or all_scans.get("scans") != len(stamps)
        ):
            raise ValueError(
                f"{scenario} evaluation S_all count differs from frames"
            )
        temporal = evaluation.get("temporal_contract")
        if (
            not isinstance(temporal, dict)
            or temporal.get("name") != "scan-end-offset-v1"
        ):
            raise ValueError(
                f"{scenario} current cohort requires scan-end-offset-v1"
            )
    return stamps


def _validated_window_contract(
    *,
    scenario: str,
    manifest: dict[str, Any],
    stamps: Sequence[int],
    expected_windows: int,
    expected_frames_per_window: int,
    window_gap_ns: int,
    dataset_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    semantic = manifest.get("semantic_contract")
    if not isinstance(semantic, dict):
        raise ValueError(f"{scenario} manifest has no semantic_contract")
    expected_frames = expected_windows * expected_frames_per_window
    exact_counts = {
        "expected_frame_count": expected_frames,
        "frame_count": expected_frames,
        "expected_window_count": expected_windows,
        "expected_frames_per_window": expected_frames_per_window,
    }
    for field, expected in exact_counts.items():
        if semantic.get(field) != expected:
            raise ValueError(
                f"{scenario} manifest {field}={semantic.get(field)!r}, "
                f"expected {expected}"
            )
    if len(stamps) != expected_frames:
        raise ValueError(
            f"{scenario} evaluation has {len(stamps)} frames, "
            f"expected {expected_frames}"
        )
    manifest_windows = semantic.get("windows")
    if (
        not isinstance(manifest_windows, list)
        or len(manifest_windows) != expected_windows
    ):
        raise ValueError(
            f"{scenario} manifest window list does not contain "
            f"{expected_windows} windows"
        )
    window_indices = split_window_indices(stamps, window_gap_ns)
    observed_windows = max(window_indices) + 1
    if observed_windows != expected_windows:
        raise ValueError(
            f"{scenario} evaluation stamps form {observed_windows} windows, "
            f"expected {expected_windows}"
        )
    grouped = [
        [stamp for stamp, index in zip(stamps, window_indices) if index == window]
        for window in range(expected_windows)
    ]
    normalized_windows: list[dict[str, int]] = []
    for index, (observed, group) in enumerate(
        zip(manifest_windows, grouped)
    ):
        if not isinstance(observed, dict):
            raise ValueError(
                f"{scenario} manifest window {index} is not an object"
            )
        expected_window = {
            "index": index,
            "start_stamp_ns": group[0],
            "end_stamp_ns": group[-1],
            "frame_count": expected_frames_per_window,
        }
        for field, expected in expected_window.items():
            if observed.get(field) != expected:
                raise ValueError(
                    f"{scenario} manifest window {index} {field}="
                    f"{observed.get(field)!r}, expected {expected}"
                )
        if len(group) != expected_frames_per_window:
            raise ValueError(
                f"{scenario} evaluation window {index} has {len(group)} "
                f"frames, expected {expected_frames_per_window}"
            )
        span_ns = group[-1] - group[0]
        if dataset_contract is not None:
            start_ns = int(dataset_contract["raw_semantic_start_ns"])
            end_ns = int(dataset_contract["raw_semantic_end_ns"])
            if group[0] < start_ns or group[-1] > end_ns:
                raise ValueError(
                    f"{scenario} window {index} lies outside declared "
                    "dataset semantic interval"
                )
            if not (
                int(dataset_contract["minimum_window_span_ns"])
                <= span_ns
                <= int(dataset_contract["maximum_window_span_ns"])
            ):
                raise ValueError(
                    f"{scenario} window {index} span {span_ns} ns is not "
                    "a 12-second/120-frame cohort window"
                )
        normalized_windows.append({**expected_window, "span_ns": span_ns})
    return {
        "verified": True,
        "expected_frame_count": expected_frames,
        "expected_window_count": expected_windows,
        "expected_frames_per_window": expected_frames_per_window,
        "split_gap_ns": window_gap_ns,
        "manifest_window_gap_threshold_ns": semantic.get(
            "window_gap_threshold_ns"
        ),
        "windows": normalized_windows,
    }


def validated_development_input_identity(
    *,
    scenario: str,
    bag: Path,
    evaluation_path: Path,
    manifest_path: Path,
    dataset_id: str | None = None,
    expected_windows: int | None = None,
    expected_frames_per_window: int = DEFAULT_EXPECTED_FRAMES_PER_WINDOW,
    window_gap_ns: int = DEFAULT_WINDOW_GAP_NS,
) -> dict[str, Any]:
    """Bind one development input without trusting its filename.

    The current run1/run2 path accepts any newly produced result artifact when
    its canonical manifest is accepted and independently proves the live bag,
    complete evaluation stamps, five-window layout, and declared dataset time
    domain.  Omitting ``dataset_id`` preserves the historical exact-whitelist
    mode for the old formal/fresh artifacts.
    """

    current_mode = dataset_id is not None
    dataset_contract: dict[str, Any] | None = None
    whitelist_entry: dict[str, Any] | None = None
    if current_mode:
        dataset_contract = CURRENT_DATASET_CONTRACTS.get(str(dataset_id))
        if dataset_contract is None:
            raise ValueError(f"unknown current dataset identity {dataset_id!r}")
        expected_from_dataset = int(dataset_contract["expected_windows"])
        if expected_windows is None:
            expected_windows = expected_from_dataset
        elif expected_windows != expected_from_dataset:
            raise ValueError(
                f"{scenario} expected window count {expected_windows} "
                f"conflicts with {dataset_id} contract {expected_from_dataset}"
            )
        expected_frames_from_dataset = int(
            dataset_contract["expected_frames_per_window"]
        )
        if expected_frames_per_window != expected_frames_from_dataset:
            raise ValueError(
                f"{scenario} frames/window {expected_frames_per_window} "
                f"conflicts with {dataset_id} contract "
                f"{expected_frames_from_dataset}"
            )
    else:
        whitelist_entry = DEVELOPMENT_RESULT_BINDING_WHITELIST.get(scenario)
        if whitelist_entry is None:
            raise ValueError(
                f"no legacy development binding whitelist for {scenario!r}"
            )
        if expected_windows is None:
            expected_windows = LEGACY_EXPECTED_WINDOWS[scenario]

    evaluation = _load_json_object(evaluation_path, f"{scenario} evaluation")
    manifest = _load_json_object(manifest_path, f"{scenario} manifest")
    stamps = _evaluation_semantic_stamps(
        evaluation,
        scenario=scenario,
        require_current_contract=current_mode,
    )

    from build_stage_b_result_manifest import load_canonical_result_binding

    binding = load_canonical_result_binding(
        manifest_path,
        result_bag=bag,
        semantic_stamps=stamps,
        upstream_reports=(("evaluation", evaluation),),
    )
    observed_bag = bag_identity(bag)
    if observed_bag["aggregate_sha256"] != binding["aggregate_sha256"]:
        raise ValueError(
            f"{scenario} bag content hash differs from its canonical manifest"
        )
    window_contract = _validated_window_contract(
        scenario=scenario,
        manifest=manifest,
        stamps=stamps,
        expected_windows=int(expected_windows),
        expected_frames_per_window=expected_frames_per_window,
        window_gap_ns=window_gap_ns,
        dataset_contract=dataset_contract,
    )
    observed_evaluation = file_identity(evaluation_path)
    observed_manifest = file_identity(manifest_path)

    if whitelist_entry is not None:
        expected = whitelist_entry["binding"]
        if binding != expected:
            raise ValueError(
                f"{scenario} result binding is not the frozen legacy "
                f"development input: {binding!r}"
            )
        if (
            observed_evaluation["sha256"]
            != whitelist_entry["evaluation_sha256"]
        ):
            raise ValueError(
                f"{scenario} evaluation hash is not the frozen legacy input"
            )
        if (
            observed_manifest["sha256"]
            != whitelist_entry["manifest_sha256"]
        ):
            raise ValueError(
                f"{scenario} manifest hash is not the frozen legacy input"
            )
        pipeline_contract = whitelist_entry["pipeline_contract"]
        pre_nms_input = bool(whitelist_entry["pre_nms_input"])
        verification_mode = "legacy_exact_artifact_whitelist"
    else:
        pipeline_contract = (
            "accepted_canonical_post_nms_stage_b_result_5x120_v1"
        )
        pre_nms_input = bool(dataset_contract["pre_nms_input"])
        verification_mode = "canonical_manifest_dataset_time_contract"

    return {
        "input_contract_verified": True,
        "development_whitelist_verified": whitelist_entry is not None,
        "verification_mode": verification_mode,
        "dataset_id": dataset_id,
        "dataset_identity_evidence": (
            None
            if dataset_contract is None
            else {
                "method": (
                    "explicit declaration verified against non-overlapping "
                    "finalized raw-bag semantic interval"
                ),
                "raw_semantic_start_ns": dataset_contract[
                    "raw_semantic_start_ns"
                ],
                "raw_semantic_end_ns": dataset_contract[
                    "raw_semantic_end_ns"
                ],
            }
        ),
        "pipeline_contract": pipeline_contract,
        "pre_nms_input": pre_nms_input,
        "result_binding": binding,
        "bag": observed_bag,
        "evaluation": {
            **observed_evaluation,
            "schema_version": evaluation.get("schema_version"),
            "engineering_gate_accepted": evaluation.get("accepted"),
            "frame_count": len(stamps),
        },
        "manifest": {
            **observed_manifest,
            "schema_version": manifest.get("schema_version"),
            "accepted": manifest.get("accepted"),
        },
        "window_contract": window_contract,
        "temporal_contract": (
            evaluation.get("temporal_contract", {}).get(
                "name", "legacy-header"
            )
            if isinstance(evaluation.get("temporal_contract", {}), dict)
            else "legacy-header"
        ),
        "fixed_artifact_sha_required": whitelist_entry is not None,
    }


def _read_calibration_bag_inputs(
    bag: Path,
    temporal_contract: str,
) -> tuple[dict[int, Any], dict[int, tuple[Any, ...]]]:
    """Read post-NMS inputs with an explicit detection wire contract."""

    if temporal_contract == "legacy-header":
        # Preserve the historical path byte-for-byte for the frozen inputs.
        from evaluate_stage_b_dimension_sensitivity import _read_bag_inputs

        return _read_bag_inputs(bag)
    if temporal_contract != "scan-end-offset-v1":
        raise RuntimeError(
            f"unsupported Stage-B temporal contract {temporal_contract!r}"
        )

    from evaluate_stage_a_opponent_proxy import (
        _cloud_points_from_message,
        _open_reader,
        _ros_imports,
        ros_stamp_ns,
    )
    from evaluate_stage_b_pose import detections_from_cloud

    cluster_topic = "/lidar_detection/clustered_non_ground_points"
    detection_topic = "/lidar_detection/vehicle_detections"
    reader, topic_types, deserialize_message, get_message = _open_reader(bag)
    required_type = "sensor_msgs/msg/PointCloud2"
    for topic in (cluster_topic, detection_topic):
        if topic_types.get(topic) != required_type:
            raise RuntimeError(
                f"{topic} has type {topic_types.get(topic)!r}, expected "
                f"{required_type!r}"
            )
    message_class = get_message(required_type)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(
        rosbag2_py.StorageFilter(
            topics=[cluster_topic, detection_topic]
        )
    )
    clouds: dict[int, Any] = {}
    detections: dict[int, tuple[Any, ...]] = {}
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, message_class)
        stamp_ns = ros_stamp_ns(message.header.stamp)
        destination = clouds if topic == cluster_topic else detections
        if stamp_ns in destination:
            raise RuntimeError(f"duplicate {topic} header stamp {stamp_ns}")
        if topic == cluster_topic:
            destination[stamp_ns] = _cloud_points_from_message(message)
        else:
            destination[stamp_ns] = detections_from_cloud(
                message,
                temporal_contract,
            )
    if not clouds or not detections:
        raise RuntimeError("Stage-B bag contains no required output frames")
    return clouds, detections


def read_scenario(
    *,
    scenario: str,
    bag: Path,
    evaluation_path: Path,
    expected_windows: int,
    pre_nms_input: bool,
    length_m: float,
    width_m: float,
    nms_iou_threshold: float,
    window_gap_ns: int,
    near_absolute_x_m: float,
    temporal_contract: str = "legacy-header",
) -> ScenarioData:
    """Load result-only inputs; no raw/decoded bag path exists here."""

    evaluation = json.loads(
        evaluation_path.resolve(strict=True).read_text(encoding="utf-8")
    )
    evaluation_frames = evaluation.get("frames")
    if not isinstance(evaluation_frames, list) or not evaluation_frames:
        raise RuntimeError("evaluation JSON has no non-empty frames array")
    stamps = [int(frame["stamp_ns"]) for frame in evaluation_frames]
    window_indices = split_window_indices(stamps, window_gap_ns)
    actual_windows = max(window_indices) + 1
    if actual_windows != expected_windows:
        raise RuntimeError(
            f"{scenario} has {actual_windows} windows, expected "
            f"{expected_windows}"
        )
    clouds, detections = _read_calibration_bag_inputs(
        bag,
        temporal_contract,
    )
    window_rows: list[list[dict[str, Any]]] = [
        [] for _ in range(actual_windows)
    ]
    for frame, index in zip(evaluation_frames, window_indices):
        window_rows[index].append(frame)

    output_frames: list[CalibrationFrame] = []
    candidates_before = 0
    candidates_after = 0
    for frame, window_index in zip(evaluation_frames, window_indices):
        stamp_ns = int(frame["stamp_ns"])
        if stamp_ns not in clouds or stamp_ns not in detections:
            raise RuntimeError(
                f"{scenario} frame {stamp_ns} is missing from result bag"
            )
        frame_detections = detections[stamp_ns]
        cloud = clouds[stamp_ns]
        hard_centers_by_index: list[Point2] = []
        nms_evidence: list[HardDetectionEvidence] = []
        cluster_masks: list[np.ndarray] = []
        for detection in frame_detections:
            mask = cloud.label == detection.cluster_label
            cluster_count = int(np.count_nonzero(mask))
            if cluster_count != int(detection.point_count):
                raise RuntimeError(
                    f"{scenario} {stamp_ns} cluster "
                    f"{detection.cluster_label} has {cluster_count} points, "
                    f"detection reports {detection.point_count}"
                )
            hard_center = hard_fixed_rectangle_center(
                cloud.x[mask],
                cloud.y[mask],
                float(detection.yaw),
                length_m,
                width_m,
            )
            hard_centers_by_index.append(hard_center)
            cluster_masks.append(mask)
            nms_evidence.append(
                HardDetectionEvidence(
                    x=hard_center.x,
                    y=hard_center.y,
                    yaw=float(detection.yaw),
                    point_count=int(detection.point_count),
                    reference_inliers=int(detection.reference_inliers),
                    variance_inliers=int(detection.variance_inliers),
                    variance_score=float(detection.variance_score),
                    cluster_label=int(detection.cluster_label),
                )
            )
        retained_indices = (
            deterministic_nms_indices(
                nms_evidence,
                length_m,
                width_m,
                nms_iou_threshold,
            )
            if pre_nms_input
            else list(range(len(frame_detections)))
        )
        candidates_before += len(frame_detections)
        candidates_after += len(retained_indices)
        if not frame.get("reference_resolved"):
            continue
        target = frame.get("target")
        if not isinstance(target, dict):
            raise RuntimeError(
                f"reference-resolved frame {stamp_ns} has no target"
            )
        hard_centers: list[Point2] = []
        soft_centers: list[Point2] = []
        for index in retained_indices:
            detection = frame_detections[index]
            mask = cluster_masks[index]
            hard_centers.append(hard_centers_by_index[index])
            soft_centers.append(
                soft_fixed_rectangle_center(
                    cloud.x[mask],
                    cloud.y[mask],
                    float(detection.yaw),
                    length_m,
                    width_m,
                )
            )
        target_point = Point2(
            float(target["x_m"]),
            float(target["y_m"]),
        )
        output_frames.append(
            CalibrationFrame(
                scenario=scenario,
                window_index=window_index,
                stamp_ns=stamp_ns,
                target=target_point,
                near=abs(target_point.x) <= near_absolute_x_m,
                hard_centers=tuple(hard_centers),
                soft_centers=tuple(soft_centers),
            )
        )

    windows = tuple(
        WindowDefinition(
            scenario=scenario,
            index=index,
            start_stamp_ns=int(rows[0]["stamp_ns"]),
            end_stamp_ns=int(rows[-1]["stamp_ns"]),
            all_frames=len(rows),
            reference_resolved_frames=sum(
                bool(row.get("reference_resolved")) for row in rows
            ),
        )
        for index, rows in enumerate(window_rows)
    )
    return ScenarioData(
        scenario=scenario,
        frames=tuple(output_frames),
        windows=windows,
        candidates_before_nms=candidates_before,
        candidates_after_nms=candidates_after,
        pre_nms_input=pre_nms_input,
    )


def _parse_dataset_id(value: str) -> str:
    normalized = DATASET_ID_ALIASES.get(value.strip().lower())
    if normalized is None:
        choices = ", ".join(sorted(CURRENT_DATASET_CONTRACTS))
        raise argparse.ArgumentTypeError(
            f"unknown dataset id {value!r}; expected one of {choices}"
        )
    return normalized


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-bag", type=Path, required=True)
    parser.add_argument("--formal-evaluation", type=Path, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument(
        "--formal-dataset-id",
        type=_parse_dataset_id,
        help=(
            "explicit current-cohort identity; omit together with "
            "--fresh-dataset-id only for legacy whitelist compatibility"
        ),
    )
    parser.add_argument("--fresh-bag", type=Path, required=True)
    parser.add_argument("--fresh-evaluation", type=Path, required=True)
    parser.add_argument("--fresh-manifest", type=Path, required=True)
    parser.add_argument(
        "--fresh-dataset-id",
        type=_parse_dataset_id,
        help=(
            "explicit current-cohort identity; run1/run2 may occupy either "
            "formal/fresh slot"
        ),
    )
    parser.add_argument("--output", default="-")
    parser.add_argument(
        "--expected-formal-windows", type=int
    )
    parser.add_argument(
        "--expected-fresh-windows", type=int
    )
    parser.add_argument(
        "--expected-frames-per-window", type=int
    )
    parser.add_argument(
        "--formal-pre-nms",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="declare that the formal input contains pre-NMS detections",
    )
    parser.add_argument(
        "--fresh-pre-nms",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="declare that the fresh input contains pre-NMS detections",
    )
    parser.add_argument(
        "--vehicle-length-m", type=float, default=DEFAULT_LENGTH_M
    )
    parser.add_argument(
        "--vehicle-width-m", type=float, default=DEFAULT_WIDTH_M
    )
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=DEFAULT_NMS_IOU
    )
    parser.add_argument(
        "--window-gap-s", type=float, default=0.5
    )
    parser.add_argument(
        "--association-gate-m",
        type=float,
        default=DEFAULT_ASSOCIATION_GATE_M,
    )
    parser.add_argument(
        "--near-absolute-x-m",
        type=float,
        default=DEFAULT_NEAR_ABSOLUTE_X_M,
    )
    parser.add_argument(
        "--minimum-bias-range-m",
        type=float,
        default=DEFAULT_MINIMUM_BIAS_RANGE_M,
    )
    parser.add_argument(
        "--maximum-bias-range-m",
        type=float,
        default=DEFAULT_MAXIMUM_BIAS_RANGE_M,
    )
    return parser.parse_args()


def _validate_cli(arguments: argparse.Namespace) -> int:
    positive = (
        arguments.vehicle_length_m,
        arguments.vehicle_width_m,
        arguments.window_gap_s,
        arguments.association_gate_m,
        arguments.near_absolute_x_m,
        arguments.minimum_bias_range_m,
    )
    if not all(math.isfinite(value) and value > 0.0 for value in positive):
        raise ValueError("dimensions, gap, gates, and minimum range must be positive")
    if (
        not math.isfinite(arguments.maximum_bias_range_m)
        or arguments.maximum_bias_range_m
        <= arguments.minimum_bias_range_m
    ):
        raise ValueError("bias range domain is invalid")
    if (
        not math.isfinite(arguments.nms_iou_threshold)
        or not 0.0 < arguments.nms_iou_threshold <= 1.0
    ):
        raise ValueError("NMS IoU threshold must be in (0,1]")
    declared_ids = (
        arguments.formal_dataset_id,
        arguments.fresh_dataset_id,
    )
    current_mode = all(value is not None for value in declared_ids)
    if any(value is not None for value in declared_ids) and not current_mode:
        raise ValueError(
            "formal/fresh dataset identities must be declared together"
        )
    if current_mode and set(declared_ids) != CURRENT_DATASET_PAIR:
        raise ValueError(
            "current calibration requires one run1 and one run2 dataset; "
            "duplicates or other pairs are rejected"
        )
    for slot in ("formal", "fresh"):
        if current_mode:
            dataset_id = getattr(arguments, f"{slot}_dataset_id")
            contract = CURRENT_DATASET_CONTRACTS[dataset_id]
            expected_windows = int(contract["expected_windows"])
            expected_pre_nms = bool(contract["pre_nms_input"])
        else:
            expected_windows = LEGACY_EXPECTED_WINDOWS[slot]
            expected_pre_nms = bool(
                DEVELOPMENT_RESULT_BINDING_WHITELIST[slot]["pre_nms_input"]
            )
        supplied_windows = getattr(arguments, f"expected_{slot}_windows")
        if supplied_windows is None:
            setattr(
                arguments,
                f"expected_{slot}_windows",
                expected_windows,
            )
        elif supplied_windows != expected_windows:
            raise ValueError(
                f"{slot} expected window count {supplied_windows} conflicts "
                f"with input contract {expected_windows}"
            )
        observed_pre_nms = bool(getattr(arguments, f"{slot}_pre_nms"))
        if observed_pre_nms != expected_pre_nms:
            qualifier = (
                "current dataset" if current_mode else "frozen development"
            )
            raise ValueError(
                f"{slot} pre-NMS declaration {observed_pre_nms} conflicts "
                f"with the {qualifier} pipeline contract {expected_pre_nms}"
            )
    if arguments.expected_frames_per_window is None:
        arguments.expected_frames_per_window = (
            DEFAULT_EXPECTED_FRAMES_PER_WINDOW
        )
    if arguments.expected_frames_per_window <= 0:
        raise ValueError("expected frames per window must be positive")
    if current_mode:
        for dataset_id in declared_ids:
            expected = int(
                CURRENT_DATASET_CONTRACTS[dataset_id][
                    "expected_frames_per_window"
                ]
            )
            if arguments.expected_frames_per_window != expected:
                raise ValueError(
                    "expected frames per window conflicts with current "
                    f"dataset contract {expected}"
                )
    return int(round(arguments.window_gap_s * 1.0e9))


def main() -> int:
    arguments = parse_arguments()
    try:
        window_gap_ns = _validate_cli(arguments)
        current_mode = arguments.formal_dataset_id is not None
        formal_name = arguments.formal_dataset_id or "formal"
        fresh_name = arguments.fresh_dataset_id or "fresh"
        scenario_identities = {
            formal_name: validated_development_input_identity(
                scenario=formal_name,
                bag=arguments.formal_bag,
                evaluation_path=arguments.formal_evaluation,
                manifest_path=arguments.formal_manifest,
                dataset_id=arguments.formal_dataset_id,
                expected_windows=arguments.expected_formal_windows,
                expected_frames_per_window=(
                    arguments.expected_frames_per_window
                ),
                window_gap_ns=window_gap_ns,
            ),
            fresh_name: validated_development_input_identity(
                scenario=fresh_name,
                bag=arguments.fresh_bag,
                evaluation_path=arguments.fresh_evaluation,
                manifest_path=arguments.fresh_manifest,
                dataset_id=arguments.fresh_dataset_id,
                expected_windows=arguments.expected_fresh_windows,
                expected_frames_per_window=(
                    arguments.expected_frames_per_window
                ),
                window_gap_ns=window_gap_ns,
            ),
        }
        identity = {
            "development_inputs_verified": all(
                item["input_contract_verified"]
                for item in scenario_identities.values()
            ),
            "development_whitelist_verified": all(
                item["development_whitelist_verified"]
                for item in scenario_identities.values()
            ),
            "verification_mode": (
                "canonical_manifest_dataset_time_contract"
                if current_mode
                else "legacy_exact_artifact_whitelist"
            ),
            "scenario_order": [formal_name, fresh_name],
            "scenarios": scenario_identities,
        }
        formal = read_scenario(
            scenario=formal_name,
            bag=arguments.formal_bag,
            evaluation_path=arguments.formal_evaluation,
            expected_windows=arguments.expected_formal_windows,
            pre_nms_input=arguments.formal_pre_nms,
            length_m=arguments.vehicle_length_m,
            width_m=arguments.vehicle_width_m,
            nms_iou_threshold=arguments.nms_iou_threshold,
            window_gap_ns=window_gap_ns,
            near_absolute_x_m=arguments.near_absolute_x_m,
            temporal_contract=scenario_identities[formal_name][
                "temporal_contract"
            ],
        )
        fresh = read_scenario(
            scenario=fresh_name,
            bag=arguments.fresh_bag,
            evaluation_path=arguments.fresh_evaluation,
            expected_windows=arguments.expected_fresh_windows,
            pre_nms_input=arguments.fresh_pre_nms,
            length_m=arguments.vehicle_length_m,
            width_m=arguments.vehicle_width_m,
            nms_iou_threshold=arguments.nms_iou_threshold,
            window_gap_ns=window_gap_ns,
            near_absolute_x_m=arguments.near_absolute_x_m,
            temporal_contract=scenario_identities[fresh_name][
                "temporal_contract"
            ],
        )
        report = build_cross_validation_report(
            (formal, fresh),
            association_gate_m=arguments.association_gate_m,
            minimum_range_m=arguments.minimum_bias_range_m,
            maximum_range_m=arguments.maximum_bias_range_m,
            window_gap_ns=window_gap_ns,
            input_identity=identity,
            length_m=arguments.vehicle_length_m,
            width_m=arguments.vehicle_width_m,
            nms_iou_threshold=arguments.nms_iou_threshold,
        )
        rendered = json.dumps(
            report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        if arguments.output == "-":
            print(rendered)
        else:
            output = Path(arguments.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
        return 0
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
