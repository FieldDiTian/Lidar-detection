#!/usr/bin/env python3
"""Offline Stage-B vehicle-dimension sensitivity audit.

This tool consumes an already-produced Stage-B output bag and its existing
evaluation JSON.  It reads only:

* ``/lidar_detection/clustered_non_ground_points`` (compact XYZ/label cloud);
* ``/lidar_detection/vehicle_detections``; and
* the target/reference entries already frozen in the evaluation report.

It does not decode LiDAR data, rerun ROS, refit a reference-frame offset, or
use per-frame truth to choose a visible corner or center.  The hard fixed
rectangle implementation matches ``vehicle_pose_estimator.cpp`` and remains
the source for Equation-5 inlier counts.  The consumed detections are already
post-NMS, so their published centers are reproduced with the production
post-NMS path: parameter-free L2 soft center followed by the frozen,
continuous radial/tangential bias correction.

The output-bag schema stores the selected heading and both Equation-5 inlier
counts, but not both candidate headings.  Therefore:

* center sensitivity is exact for every associated post-NMS sample while
  holding its online-selected heading fixed and holding the frozen bias model
  fixed;
* REF/VAR reselection is exact for samples whose online source was REF,
  because the selected heading is then ``psi_REF`` and ``psi_VAR`` can be
  recomputed from the compact cluster;
* samples whose online source was VAR are explicitly counted as unresolved
  for reselection, because reconstructing their missing ``psi_REF`` from
  target truth would contaminate the audit.

The size-gate result applies to the nominally associated sample cohort.  A
larger length may admit clusters rejected by the original online run; those
clusters cannot be recovered from the detection association and require an
actual replay.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from build_stage_b_result_manifest import load_canonical_result_binding
from evaluate_stage_b_center_calibration import (
    BiasModel,
    DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE,
    DEFAULT_ROBUST_SIZE_TRIM_FRACTION,
    LineFit,
    apply_bias_model,
    hard_fixed_rectangle_center,
    robust_size_gate_accepts,
    soft_fixed_rectangle_center,
)
from evaluate_stage_b_pose import (
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
    TEMPORAL_CONTRACTS,
    detections_from_cloud,
)


CLUSTER_TOPIC = "/lidar_detection/clustered_non_ground_points"
DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
NOMINAL_LENGTH_M = 4.8666334
NOMINAL_WIDTH_M = 2.0241857
RACE_COMMON_VEHICLE_WIDTH_M = 1.9
K_EPSILON = 1.0e-12
K_PI = math.pi
K_HALF_PI = 0.5 * K_PI
DEFAULT_CENTER_BIAS_MINIMUM_RANGE_M = 12.0
DEFAULT_CENTER_BIAS_MAXIMUM_RANGE_M = 100.0
DEFAULT_RADIAL_BIAS_INTERCEPT_M = -0.9048396155951788
DEFAULT_RADIAL_BIAS_SLOPE = 0.007439964410256283
DEFAULT_TANGENTIAL_BIAS_INTERCEPT_M = -0.11638297193265519
DEFAULT_TANGENTIAL_BIAS_SLOPE = 0.02439289343425735
DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_ENABLED = True
DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_POINT_COUNT = 100
DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_GAP_RATIO = 0.05
DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_OBSERVED_LENGTH_M = 2.0
DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_OBSERVED_WIDTH_M = 1.0


def frozen_bias_model(
    *,
    minimum_range_m: float = DEFAULT_CENTER_BIAS_MINIMUM_RANGE_M,
    maximum_range_m: float = DEFAULT_CENTER_BIAS_MAXIMUM_RANGE_M,
    radial_intercept_m: float = DEFAULT_RADIAL_BIAS_INTERCEPT_M,
    radial_slope: float = DEFAULT_RADIAL_BIAS_SLOPE,
    tangential_intercept_m: float = DEFAULT_TANGENTIAL_BIAS_INTERCEPT_M,
    tangential_slope: float = DEFAULT_TANGENTIAL_BIAS_SLOPE,
) -> BiasModel:
    """Build the frozen production model without fitting per-frame truth."""

    values = (
        minimum_range_m,
        maximum_range_m,
        radial_intercept_m,
        radial_slope,
        tangential_intercept_m,
        tangential_slope,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("frozen center-bias parameters must be finite")
    if minimum_range_m <= 0.0 or maximum_range_m <= minimum_range_m:
        raise ValueError("frozen center-bias range domain is invalid")
    return BiasModel(
        radial=LineFit(radial_intercept_m, radial_slope, 0),
        tangential=LineFit(tangential_intercept_m, tangential_slope, 0),
        minimum_range_m=minimum_range_m,
        maximum_range_m=maximum_range_m,
        associated_training_frames=0,
        in_domain_training_frames=0,
    )


DEFAULT_FROZEN_BIAS_MODEL = frozen_bias_model()


@dataclass(frozen=True)
class DimensionVariant:
    """One fixed planar vehicle-rectangle prior."""

    name: str
    length_m: float
    width_m: float


@dataclass(frozen=True)
class FixedRectangleFit:
    """Project fixed-W/L rectangle interpretation at one supplied heading."""

    center_x: float
    center_y: float
    yaw: float
    inlier_count: int
    u_corner_is_minimum: bool
    v_corner_is_minimum: bool


@dataclass(frozen=True)
class VarianceHeading:
    """Variance-minimizing line heading before long-axis normalization."""

    yaw: float
    score: float


@dataclass(frozen=True)
class SensitivitySample:
    """One nominal target-associated Stage-B cluster."""

    stamp_ns: int
    cluster_label: int
    x: np.ndarray
    y: np.ndarray
    target_x: float
    target_y: float
    target_yaw: float
    published_x: float
    published_y: float
    selected_yaw: float
    original_source: str
    observed_length_m: float
    observed_width_m: float
    strong_variance_bias_bypassed: bool
    robust_trimmed_longest_span_m: float
    reference_yaw: float | None
    variance_yaw: float
    online_reference_inliers: int
    online_variance_inliers: int
    nominal_center_reproduction_error_m: float
    reference_inliers_reproduced: bool | None
    variance_inliers_reproduced: bool


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi]``."""

    return math.atan2(math.sin(angle), math.cos(angle))


def normalize_axial_near(angle: float, reference: float) -> float:
    """Choose an axial representative no farther than pi/2 from reference."""

    candidate = wrap_angle(angle)
    while candidate - reference > K_HALF_PI:
        candidate -= K_PI
    while candidate - reference < -K_HALF_PI:
        candidate += K_PI
    return wrap_angle(candidate)


def _validated_xy(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    if x_array.ndim != 1 or y_array.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if len(x_array) == 0 or len(x_array) != len(y_array):
        raise ValueError("x and y must have the same non-zero length")
    if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("points must be finite")
    return x_array, y_array


def _cross(
    origin: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (
        first[1] - origin[1]
    ) * (second[0] - origin[0])


def _convex_hull(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[tuple[float, float], ...]:
    """Mirror the C++ monotonic-chain hull and its collinear-point policy."""

    ordered = sorted(zip(x.tolist(), y.tolist()))
    unique: list[tuple[float, float]] = []
    for point in ordered:
        if unique and (
            abs(point[0] - unique[-1][0]) <= K_EPSILON
            and abs(point[1] - unique[-1][1]) <= K_EPSILON
        ):
            continue
        unique.append(point)
    if len(unique) <= 2:
        return tuple(unique)

    hull: list[tuple[float, float]] = []
    for point in unique:
        while len(hull) >= 2 and _cross(
            hull[-2], hull[-1], point
        ) <= 0.0:
            hull.pop()
        hull.append(point)
    lower_size = len(hull)
    for point in reversed(unique[:-1]):
        while len(hull) > lower_size and _cross(
            hull[-2], hull[-1], point
        ) <= 0.0:
            hull.pop()
        hull.append(point)
    hull.pop()
    return tuple(hull)


def minimum_bounding_rectangle_yaw(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> float:
    """Return the long-axis yaw selected by the production XY MBR."""

    x_array, y_array = _validated_xy(x, y)
    hull = _convex_hull(x_array, y_array)
    if len(hull) < 3:
        raise ValueError("minimum bounding rectangle is degenerate")

    best_area: float | None = None
    best_yaw: float | None = None
    for index, first in enumerate(hull):
        second = hull[(index + 1) % len(hull)]
        edge_yaw = math.atan2(
            second[1] - first[1], second[0] - first[0]
        )
        cosine = math.cos(edge_yaw)
        sine = math.sin(edge_yaw)
        longitudinal = [
            cosine * point[0] + sine * point[1] for point in hull
        ]
        lateral = [
            -sine * point[0] + cosine * point[1] for point in hull
        ]
        extent_u = max(longitudinal) - min(longitudinal)
        extent_v = max(lateral) - min(lateral)
        area = extent_u * extent_v
        if best_area is None or area < best_area - K_EPSILON:
            best_area = area
            best_yaw = wrap_angle(
                edge_yaw if extent_u >= extent_v else edge_yaw + K_HALF_PI
            )
    if best_yaw is None:
        raise ValueError("minimum bounding rectangle is undefined")
    return best_yaw


def trimmed_longest_planar_span(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    yaw: float,
    trim_fraction: float = DEFAULT_ROBUST_SIZE_TRIM_FRACTION,
) -> float:
    """Mirror the production MBR-aligned linear-quantile robust span."""

    x_array, y_array = _validated_xy(x, y)
    if (
        not math.isfinite(yaw)
        or not math.isfinite(trim_fraction)
        or not 0.0 < trim_fraction < 0.5
    ):
        raise ValueError("trimmed span yaw/fraction is invalid")
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    longitudinal = cosine * x_array + sine * y_array
    lateral = -sine * x_array + cosine * y_array

    def span(values: np.ndarray) -> float:
        ordered = sorted(float(value) for value in values)
        lower = _percentile(ordered, trim_fraction)
        upper = _percentile(ordered, 1.0 - trim_fraction)
        assert lower is not None and upper is not None
        return upper - lower

    return max(span(longitudinal), span(lateral))


def place_fixed_rectangle(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    yaw: float,
    length_m: float,
    width_m: float,
    inlier_margin_m: float = 0.0,
) -> FixedRectangleFit:
    """Apply the paper-aligned Algorithm-5 visible-corner construction."""

    x_array, y_array = _validated_xy(x, y)
    parameters = (yaw, length_m, width_m, inlier_margin_m)
    if not all(math.isfinite(value) for value in parameters):
        raise ValueError("rectangle parameters must be finite")
    if length_m <= 0.0 or width_m <= 0.0:
        raise ValueError("length and width must be positive")
    if inlier_margin_m < 0.0:
        raise ValueError("inlier margin must be non-negative")

    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    longitudinal = cosine * x_array + sine * y_array
    lateral = -sine * x_array + cosine * y_array
    minimum_u = float(np.min(longitudinal))
    maximum_u = float(np.max(longitudinal))
    minimum_v = float(np.min(lateral))
    maximum_v = float(np.max(lateral))

    u_to_minimum = longitudinal - minimum_u
    u_to_maximum = maximum_u - longitudinal
    v_to_minimum = lateral - minimum_v
    v_to_maximum = maximum_v - lateral
    u_corner_is_minimum = float(np.dot(u_to_minimum, u_to_minimum)) <= float(
        np.dot(u_to_maximum, u_to_maximum)
    )
    v_corner_is_minimum = float(np.dot(v_to_minimum, v_to_minimum)) <= float(
        np.dot(v_to_maximum, v_to_maximum)
    )

    hard_center = hard_fixed_rectangle_center(
        x_array, y_array, yaw, length_m, width_m
    )
    center_u = cosine * hard_center.x + sine * hard_center.y
    center_v = -sine * hard_center.x + cosine * hard_center.y

    delta_u = np.abs(longitudinal - center_u)
    delta_v = np.abs(lateral - center_v)
    outside_u = np.maximum(
        0.0, delta_u - 0.5 * length_m - inlier_margin_m
    )
    outside_v = np.maximum(
        0.0, delta_v - 0.5 * width_m - inlier_margin_m
    )
    inlier_count = int(
        np.count_nonzero(
            (outside_u <= K_EPSILON) & (outside_v <= K_EPSILON)
        )
    )
    return FixedRectangleFit(
        center_x=hard_center.x,
        center_y=hard_center.y,
        yaw=wrap_angle(yaw),
        inlier_count=inlier_count,
        u_corner_is_minimum=bool(u_corner_is_minimum),
        v_corner_is_minimum=bool(v_corner_is_minimum),
    )


def operational_fixed_rectangle_fit(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    yaw: float,
    length_m: float,
    width_m: float,
    inlier_margin_m: float = 0.0,
    bias_model: BiasModel = DEFAULT_FROZEN_BIAS_MODEL,
    bypass_frozen_bias: bool = False,
) -> FixedRectangleFit:
    """Return the production published center for one post-NMS detection.

    The hard Algorithm-5 rectangle remains authoritative for Equation-5
    inliers and its visible-corner metadata.  Only after the post-NMS cohort
    is fixed do production and this audit replace the hard center with the
    parameter-free soft center and apply the already-frozen polar bias.
    """

    hard_fit = place_fixed_rectangle(
        x,
        y,
        yaw,
        length_m,
        width_m,
        inlier_margin_m,
    )
    soft_center = soft_fixed_rectangle_center(
        x, y, yaw, length_m, width_m
    )
    corrected_center = (
        soft_center
        if bypass_frozen_bias
        else apply_bias_model(soft_center, bias_model)
    )
    return FixedRectangleFit(
        center_x=corrected_center.x,
        center_y=corrected_center.y,
        yaw=hard_fit.yaw,
        inlier_count=hard_fit.inlier_count,
        u_corner_is_minimum=hard_fit.u_corner_is_minimum,
        v_corner_is_minimum=hard_fit.v_corner_is_minimum,
    )


def strong_variance_bias_bypass_applies(
    *,
    heading_source: int,
    point_count: int,
    reference_inliers: int,
    variance_inliers: int,
    observed_length_m: float,
    observed_width_m: float,
) -> bool:
    """Mirror the production GT-free strong-VAR frozen-bias guard."""

    if point_count < 0 or reference_inliers < 0 or variance_inliers < 0:
        raise ValueError("point and inlier counts must be non-negative")
    if not all(
        math.isfinite(value)
        for value in (observed_length_m, observed_width_m)
    ):
        raise ValueError("observed dimensions must be finite")
    variance_advantage = max(0, variance_inliers - reference_inliers)
    variance_advantage_ratio = (
        variance_advantage / point_count if point_count else 0.0
    )
    return (
        DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_ENABLED
        and heading_source == 1
        and point_count
        >= DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_POINT_COUNT
        and variance_advantage_ratio
        >= DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_GAP_RATIO
        and observed_length_m
        >= DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_OBSERVED_LENGTH_M
        and observed_width_m
        >= DEFAULT_STRONG_VARIANCE_BIAS_BYPASS_MINIMUM_OBSERVED_WIDTH_M
    )


def _population_variance(values: Sequence[float]) -> float:
    if not values:
        return math.inf
    if len(values) == 1:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def variance_minimizing_heading(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    search_step_rad: float,
) -> VarianceHeading:
    """Translate the Stage-B Zhang/Xiao variance-heading search."""

    x_array, y_array = _validated_xy(x, y)
    if (
        not math.isfinite(search_step_rad)
        or search_step_rad <= 0.0
        or search_step_rad >= K_HALF_PI
    ):
        raise ValueError("search step must be finite and in (0, pi/2)")

    best: VarianceHeading | None = None
    yaw = 0.0
    while yaw <= K_HALF_PI - search_step_rad + K_EPSILON:
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        first_projection = (cosine * x_array + sine * y_array).tolist()
        second_projection = (-sine * x_array + cosine * y_array).tolist()
        first_minimum = min(first_projection)
        first_maximum = max(first_projection)
        second_minimum = min(second_projection)
        second_maximum = max(second_projection)

        first_to_minimum = [
            value - first_minimum for value in first_projection
        ]
        first_to_maximum = [
            first_maximum - value for value in first_projection
        ]
        second_to_minimum = [
            value - second_minimum for value in second_projection
        ]
        second_to_maximum = [
            second_maximum - value for value in second_projection
        ]
        first_distances = (
            first_to_minimum
            if sum(value * value for value in first_to_minimum)
            <= sum(value * value for value in first_to_maximum)
            else first_to_maximum
        )
        second_distances = (
            second_to_minimum
            if sum(value * value for value in second_to_minimum)
            <= sum(value * value for value in second_to_maximum)
            else second_to_maximum
        )

        first_edge: list[float] = []
        second_edge: list[float] = []
        for first_distance, second_distance in zip(
            first_distances, second_distances
        ):
            if first_distance < second_distance:
                first_edge.append(first_distance)
            elif second_distance < first_distance:
                second_edge.append(second_distance)
        score = -_population_variance(first_edge) - _population_variance(
            second_edge
        )
        if math.isfinite(score) and (
            best is None or score > best.score + K_EPSILON
        ):
            best = VarianceHeading(wrap_angle(yaw), score)
        yaw += search_step_rad

    if best is None:
        raise ValueError("variance heading is undefined for this cluster")
    return best


def variance_vehicle_yaw(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    search_step_rad: float,
    axial_reference_yaw: float,
) -> tuple[float, float]:
    """Return the long-axis VAR vehicle yaw and its variance score."""

    x_array, y_array = _validated_xy(x, y)
    heading = variance_minimizing_heading(
        x_array, y_array, search_step_rad
    )
    cosine = math.cos(heading.yaw)
    sine = math.sin(heading.yaw)
    longitudinal = cosine * x_array + sine * y_array
    lateral = -sine * x_array + cosine * y_array
    first_axis_is_long = float(np.ptp(longitudinal)) >= float(
        np.ptp(lateral)
    )
    vehicle_yaw = normalize_axial_near(
        heading.yaw + (0.0 if first_axis_is_long else K_HALF_PI),
        axial_reference_yaw,
    )
    return vehicle_yaw, heading.score


def default_variants(
    nominal_length_m: float = NOMINAL_LENGTH_M,
    nominal_width_m: float = NOMINAL_WIDTH_M,
    race_common_width_m: float = RACE_COMMON_VEHICLE_WIDTH_M,
) -> tuple[DimensionVariant, ...]:
    """Return the required non-truth-fitted sensitivity variants."""

    values = (nominal_length_m, nominal_width_m, race_common_width_m)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("default dimensions must be finite and positive")
    return (
        DimensionVariant(
            "nominal", nominal_length_m, nominal_width_m
        ),
        DimensionVariant(
            "race_common_vehicle_width",
            nominal_length_m,
            race_common_width_m,
        ),
        DimensionVariant(
            "width_minus_10pct",
            nominal_length_m,
            0.9 * nominal_width_m,
        ),
        DimensionVariant(
            "length_plus_10pct",
            1.1 * nominal_length_m,
            nominal_width_m,
        ),
    )


def build_sample(
    *,
    stamp_ns: int,
    cluster_label: int,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    target_x: float,
    target_y: float,
    target_yaw: float,
    published_x: float,
    published_y: float,
    selected_yaw: float,
    heading_source: int,
    observed_length_m: float,
    observed_width_m: float,
    online_reference_inliers: int,
    online_variance_inliers: int,
    nominal_length_m: float,
    nominal_width_m: float,
    variance_search_step_rad: float,
    inlier_margin_m: float = 0.0,
) -> SensitivitySample:
    """Prepare one sample and reproduce its nominal online fit."""

    x_array, y_array = _validated_xy(x, y)
    scalar_values = (
        target_x,
        target_y,
        target_yaw,
        published_x,
        published_y,
        selected_yaw,
        observed_length_m,
        observed_width_m,
    )
    if not all(math.isfinite(value) for value in scalar_values):
        raise ValueError("sample pose and extent values must be finite")
    if observed_length_m < 0.0 or observed_width_m < 0.0:
        raise ValueError("observed dimensions must be non-negative")
    if heading_source not in (0, 1):
        raise ValueError("heading source must be 0 (REF) or 1 (VAR)")

    observed_yaw = minimum_bounding_rectangle_yaw(x_array, y_array)
    robust_trimmed_span = trimmed_longest_planar_span(
        x_array,
        y_array,
        observed_yaw,
        DEFAULT_ROBUST_SIZE_TRIM_FRACTION,
    )
    original_source = "REF" if heading_source == 0 else "VAR"
    variance_yaw, _ = variance_vehicle_yaw(
        x_array,
        y_array,
        variance_search_step_rad,
        selected_yaw,
    )
    reference_yaw = selected_yaw if original_source == "REF" else None
    strong_variance_bias_bypassed = strong_variance_bias_bypass_applies(
        heading_source=heading_source,
        point_count=len(x_array),
        reference_inliers=online_reference_inliers,
        variance_inliers=online_variance_inliers,
        observed_length_m=observed_length_m,
        observed_width_m=observed_width_m,
    )

    selected_fit = operational_fixed_rectangle_fit(
        x_array,
        y_array,
        selected_yaw,
        nominal_length_m,
        nominal_width_m,
        inlier_margin_m,
        bypass_frozen_bias=strong_variance_bias_bypassed,
    )
    center_reproduction_error = math.hypot(
        selected_fit.center_x - published_x,
        selected_fit.center_y - published_y,
    )
    variance_fit = place_fixed_rectangle(
        x_array,
        y_array,
        variance_yaw,
        nominal_length_m,
        nominal_width_m,
        inlier_margin_m,
    )
    reference_reproduced: bool | None = None
    if reference_yaw is not None:
        reference_fit = place_fixed_rectangle(
            x_array,
            y_array,
            reference_yaw,
            nominal_length_m,
            nominal_width_m,
            inlier_margin_m,
        )
        reference_reproduced = (
            reference_fit.inlier_count == online_reference_inliers
        )

    return SensitivitySample(
        stamp_ns=int(stamp_ns),
        cluster_label=int(cluster_label),
        x=x_array,
        y=y_array,
        target_x=float(target_x),
        target_y=float(target_y),
        target_yaw=wrap_angle(target_yaw),
        published_x=float(published_x),
        published_y=float(published_y),
        selected_yaw=wrap_angle(selected_yaw),
        original_source=original_source,
        observed_length_m=float(observed_length_m),
        observed_width_m=float(observed_width_m),
        strong_variance_bias_bypassed=strong_variance_bias_bypassed,
        robust_trimmed_longest_span_m=robust_trimmed_span,
        reference_yaw=(
            wrap_angle(reference_yaw)
            if reference_yaw is not None
            else None
        ),
        variance_yaw=variance_yaw,
        online_reference_inliers=int(online_reference_inliers),
        online_variance_inliers=int(online_variance_inliers),
        nominal_center_reproduction_error_m=center_reproduction_error,
        reference_inliers_reproduced=reference_reproduced,
        variance_inliers_reproduced=(
            variance_fit.inlier_count == online_variance_inliers
        ),
    )


def _percentile(values: Sequence[float], quantile: float) -> float | None:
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


def summarize_pose_errors(
    samples_and_fits: Sequence[
        tuple[SensitivitySample, FixedRectangleFit]
    ],
) -> dict[str, Any]:
    """Summarize uncompensated base and target-frame center errors."""

    position_errors: list[float] = []
    signed_x_errors: list[float] = []
    signed_y_errors: list[float] = []
    target_longitudinal_errors: list[float] = []
    target_lateral_errors: list[float] = []
    for sample, fit in samples_and_fits:
        error_x = fit.center_x - sample.target_x
        error_y = fit.center_y - sample.target_y
        cosine = math.cos(sample.target_yaw)
        sine = math.sin(sample.target_yaw)
        position_errors.append(math.hypot(error_x, error_y))
        signed_x_errors.append(error_x)
        signed_y_errors.append(error_y)
        target_longitudinal_errors.append(
            cosine * error_x + sine * error_y
        )
        target_lateral_errors.append(
            -sine * error_x + cosine * error_y
        )

    count = len(position_errors)
    if count == 0:
        return {
            "samples": 0,
            "position_error_m": {
                "median": None,
                "p95": None,
                "maximum": None,
            },
            "base_bias_m": {"x": None, "y": None},
            "target_frame_bias_m": {
                "longitudinal": None,
                "lateral": None,
            },
        }
    return {
        "samples": count,
        "position_error_m": {
            "median": _percentile(position_errors, 0.5),
            "p95": _percentile(position_errors, 0.95),
            "maximum": max(position_errors),
        },
        "base_bias_m": {
            "x": sum(signed_x_errors) / count,
            "y": sum(signed_y_errors) / count,
        },
        "target_frame_bias_m": {
            "longitudinal": sum(target_longitudinal_errors) / count,
            "lateral": sum(target_lateral_errors) / count,
        },
    }


def analyze_variant(
    samples: Sequence[SensitivitySample],
    variant: DimensionVariant,
    inlier_margin_m: float = 0.0,
) -> dict[str, Any]:
    """Evaluate one L/W prior without altering the frozen target reference."""

    if (
        not variant.name
        or not math.isfinite(variant.length_m)
        or not math.isfinite(variant.width_m)
        or variant.length_m <= 0.0
        or variant.width_m <= 0.0
    ):
        raise ValueError("variant name and dimensions must be valid")

    retained = [
        sample
        for sample in samples
        if robust_size_gate_accepts(
            sample.observed_length_m,
            sample.robust_trimmed_longest_span_m,
            nominal_length_m=variant.length_m,
            hard_cap_scale=DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE,
        )
    ]
    fixed_selected_heading: list[
        tuple[SensitivitySample, FixedRectangleFit]
    ] = []
    recomputed_ref_origin: list[
        tuple[SensitivitySample, FixedRectangleFit]
    ] = []
    recomputed_sources: Counter[str] = Counter()
    ref_to_var = 0
    unchanged_ref = 0
    ties_selecting_ref = 0
    unresolved_var = 0

    for sample in retained:
        selected_heading_fit = operational_fixed_rectangle_fit(
            sample.x,
            sample.y,
            sample.selected_yaw,
            variant.length_m,
            variant.width_m,
            inlier_margin_m,
            bypass_frozen_bias=sample.strong_variance_bias_bypassed,
        )
        fixed_selected_heading.append((sample, selected_heading_fit))

        if sample.reference_yaw is None:
            unresolved_var += 1
            continue
        reference_fit = place_fixed_rectangle(
            sample.x,
            sample.y,
            sample.reference_yaw,
            variant.length_m,
            variant.width_m,
            inlier_margin_m,
        )
        variance_fit = place_fixed_rectangle(
            sample.x,
            sample.y,
            sample.variance_yaw,
            variant.length_m,
            variant.width_m,
            inlier_margin_m,
        )
        if reference_fit.inlier_count >= variance_fit.inlier_count:
            selected_yaw = sample.reference_yaw
            selected_source = "REF"
            unchanged_ref += 1
            if reference_fit.inlier_count == variance_fit.inlier_count:
                ties_selecting_ref += 1
        else:
            selected_yaw = sample.variance_yaw
            selected_source = "VAR"
            ref_to_var += 1
        selected_fit = operational_fixed_rectangle_fit(
            sample.x,
            sample.y,
            selected_yaw,
            variant.length_m,
            variant.width_m,
            inlier_margin_m,
            bypass_frozen_bias=sample.strong_variance_bias_bypassed,
        )
        recomputed_sources[selected_source] += 1
        recomputed_ref_origin.append((sample, selected_fit))

    retained_count = len(retained)
    reconstructible = len(recomputed_ref_origin)
    return {
        "length_m": variant.length_m,
        "width_m": variant.width_m,
        "size_gate": {
            "input_nominal_associated_samples": len(samples),
            "retained_samples": retained_count,
            "rejected_samples": len(samples) - retained_count,
            "retained_fraction": (
                retained_count / len(samples) if samples else None
            ),
            "definition": (
                "published extreme XY MBR span <= L, or extreme span <= "
                "1.12*L and MBR-aligned 2%-98% longest planar span <= L; "
                "evaluated on the frozen nominally associated cohort"
            ),
        },
        "selected_heading_fixed_pose": summarize_pose_errors(
            fixed_selected_heading
        ),
        "ref_var_selection": {
            "reconstructible_nominal_ref_samples": reconstructible,
            "unresolved_nominal_var_samples": unresolved_var,
            "reconstruction_fraction": (
                reconstructible / retained_count
                if retained_count > 0
                else None
            ),
            "recomputed_source_counts": {
                "REF": recomputed_sources["REF"],
                "VAR": recomputed_sources["VAR"],
            },
            "unchanged_ref": unchanged_ref,
            "ref_to_var": ref_to_var,
            "ties_selecting_ref": ties_selecting_ref,
            "equation_5_tie_policy": "REF",
            "scope": (
                "exact only for online-REF samples; output bag omits the "
                "unselected REF yaw for online-VAR samples"
            ),
            "recomputed_pose_on_nominal_ref_subset": summarize_pose_errors(
                recomputed_ref_origin
            ),
        },
    }


def analyze_samples(
    samples: Sequence[SensitivitySample],
    variants: Sequence[DimensionVariant],
    *,
    nominal_length_m: float,
    nominal_width_m: float,
    inlier_margin_m: float = 0.0,
    maximum_reproduction_error_m: float = 1.0e-4,
) -> dict[str, Any]:
    """Build a strict, reference-offset-free dimension sensitivity report."""

    if not samples:
        raise ValueError("at least one associated sample is required")
    if not variants:
        raise ValueError("at least one dimension variant is required")
    names = [variant.name for variant in variants]
    if len(names) != len(set(names)):
        raise ValueError("variant names must be unique")
    if (
        not math.isfinite(maximum_reproduction_error_m)
        or maximum_reproduction_error_m < 0.0
    ):
        raise ValueError("maximum reproduction error must be non-negative")

    reproduction_errors = [
        sample.nominal_center_reproduction_error_m for sample in samples
    ]
    maximum_reproduction = max(reproduction_errors)
    if maximum_reproduction > maximum_reproduction_error_m:
        raise ValueError(
            "nominal Algorithm-5 center does not reproduce the online "
            f"output: {maximum_reproduction:.9g} m > "
            f"{maximum_reproduction_error_m:.9g} m"
        )
    source_counts = Counter(sample.original_source for sample in samples)
    reference_checks = [
        sample.reference_inliers_reproduced
        for sample in samples
        if sample.reference_inliers_reproduced is not None
    ]
    variance_checks = [
        sample.variance_inliers_reproduced for sample in samples
    ]
    return {
        "schema_version": 1,
        "method": {
            "planar_only": True,
            "fixed_rectangle": (
                "reuse Xiao Algorithm 5 L2-nearest-boundary rule, then apply "
                "the disclosed project interpretation that intersects the "
                "selected boundaries and imposes fixed L/W"
            ),
            "size_gate": (
                "disclosed planar interpretation: XY minimum-bounding-"
                "rectangle longest dimension <= L, with the production "
                "1.12*L hard cap and MBR-aligned 2%-98% robust span for "
                "sparse outliers; Section III-B does not explicitly resolve "
                "XY versus XYZ"
            ),
            "reference_offset_fitted": False,
            "post_nms_input": True,
            "published_center_pipeline": [
                "hard Algorithm-5 center and Equation-5 heading selection",
                "oriented-IoU NMS already applied in the input bag",
                "parameter-free L2 soft center at the fixed selected heading",
                "continuous frozen radial/tangential bias",
                (
                    "production strong-VAR guard bypasses only the frozen "
                    "bias for its GT-free online-selected cohort"
                ),
            ],
            "frozen_bias": {
                "source": (
                    "offline development calibration; never selected or "
                    "refitted from this audit's per-frame target truth"
                ),
                "minimum_range_m": (
                    DEFAULT_FROZEN_BIAS_MODEL.minimum_range_m
                ),
                "maximum_range_m": (
                    DEFAULT_FROZEN_BIAS_MODEL.maximum_range_m
                ),
                "radial_intercept_m": (
                    DEFAULT_FROZEN_BIAS_MODEL.radial.intercept
                ),
                "radial_slope": DEFAULT_FROZEN_BIAS_MODEL.radial.slope,
                "tangential_intercept_m": (
                    DEFAULT_FROZEN_BIAS_MODEL.tangential.intercept
                ),
                "tangential_slope": (
                    DEFAULT_FROZEN_BIAS_MODEL.tangential.slope
                ),
            },
            "truth_used_for": "error measurement only in this audit",
            "truth_not_used_for": [
                "dimension selection",
                "visible-corner selection",
                "REF/VAR heading reconstruction",
                "per-frame center correction",
                "bias model selection or fitting",
            ],
        },
        "cohort": {
            "nominal_target_associated_samples": len(samples),
            "online_source_counts": {
                "REF": source_counts["REF"],
                "VAR": source_counts["VAR"],
            },
            "strong_variance_bias_bypassed_samples": sum(
                sample.strong_variance_bias_bypassed for sample in samples
            ),
            "nominal_length_m": nominal_length_m,
            "nominal_width_m": nominal_width_m,
        },
        "nominal_online_reproduction": {
            "maximum_center_error_m": maximum_reproduction,
            "median_center_error_m": _percentile(
                reproduction_errors, 0.5
            ),
            "threshold_m": maximum_reproduction_error_m,
            "reference_inlier_checks": len(reference_checks),
            "reference_inlier_exact_matches": sum(reference_checks),
            "variance_inlier_checks": len(variance_checks),
            "variance_inlier_exact_matches": sum(variance_checks),
        },
        "variants": {
            variant.name: analyze_variant(
                samples, variant, inlier_margin_m
            )
            for variant in variants
        },
        "limitations": [
            (
                "The transponder-derived target CG is a pose proxy, not "
                "independent point-level semantic ground truth."
            ),
            (
                "Variant centers use the fixed-footprint L2 soft center and "
                "the same frozen polar bias as production; the target "
                "reference is target CG and no per-frame anchor offset is "
                "fitted."
            ),
            (
                "A larger L can admit previously rejected clusters only in "
                "a real replay; this offline cohort contains nominally "
                "associated detections."
            ),
            (
                "Online-VAR samples lack the unselected REF yaw in the "
                "output schema, so their dimension-dependent REF/VAR "
                "reselection is reported unresolved rather than inferred "
                "from target truth."
            ),
        ],
    }


def _read_bag_inputs(
    bag: Path,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> tuple[dict[int, Any], dict[int, tuple[Any, ...]]]:
    """Read compact clusters and strictly parse the selected wire schema.

    The temporal contract is caller-selected, never inferred from point_step.
    ``detections_from_cloud`` remains the single Stage-B schema authority and
    validates/decodes ``measurement_time_offset_s`` for scan-end bags.
    """

    from evaluate_stage_a_opponent_proxy import (
        _cloud_points_from_message,
        _open_reader,
        _ros_imports,
        ros_stamp_ns,
    )
    reader, topic_types, deserialize_message, get_message = _open_reader(bag)
    required_type = "sensor_msgs/msg/PointCloud2"
    for topic in (CLUSTER_TOPIC, DETECTION_TOPIC):
        if topic_types.get(topic) != required_type:
            raise RuntimeError(
                f"{topic} has type {topic_types.get(topic)!r}, expected "
                f"{required_type!r}"
            )
    message_class = get_message(required_type)
    rosbag2_py, _, _ = _ros_imports()
    reader.set_filter(
        rosbag2_py.StorageFilter(
            topics=[CLUSTER_TOPIC, DETECTION_TOPIC]
        )
    )

    clouds: dict[int, Any] = {}
    detections: dict[int, tuple[Any, ...]] = {}
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, message_class)
        stamp_ns = ros_stamp_ns(message.header.stamp)
        destination = clouds if topic == CLUSTER_TOPIC else detections
        if stamp_ns in destination:
            raise RuntimeError(
                f"duplicate {topic} header stamp {stamp_ns}"
            )
        if topic == CLUSTER_TOPIC:
            destination[stamp_ns] = _cloud_points_from_message(message)
        else:
            destination[stamp_ns] = detections_from_cloud(
                message, temporal_contract
            )
    if not clouds or not detections:
        raise RuntimeError("Stage-B bag contains no required output frames")
    return clouds, detections


def load_samples(
    bag: Path,
    evaluation_path: Path,
    *,
    nominal_length_m: float,
    nominal_width_m: float,
    variance_search_step_rad: float,
    temporal_contract: str,
    inlier_margin_m: float = 0.0,
) -> tuple[list[SensitivitySample], dict[str, Any]]:
    """Join the frozen evaluation association to compact cluster points."""

    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    frames = evaluation.get("frames")
    if not isinstance(frames, list):
        raise RuntimeError("evaluation JSON has no frames array")
    clouds, detections = _read_bag_inputs(
        bag, temporal_contract=temporal_contract
    )
    measurement_offsets_s = [
        float(detection.measurement_time_offset_s)
        for frame_detections in detections.values()
        for detection in frame_detections
    ]
    samples: list[SensitivitySample] = []
    matched_frames = 0
    for frame in frames:
        association = frame.get("association") or {}
        if not association.get("matched"):
            continue
        matched_frames += 1
        stamp_ns = int(frame["stamp_ns"])
        # Preserve this tool's established reference contract exactly: target
        # pose and association index come from the already-frozen evaluation
        # frame. Scan-end measurement offsets are schema-validated evidence,
        # not a request to reinterpret or re-interpolate ground truth here.
        target = frame.get("target")
        if not isinstance(target, dict):
            raise RuntimeError(
                f"matched frame {stamp_ns} has no target reference"
            )
        if stamp_ns not in clouds or stamp_ns not in detections:
            raise RuntimeError(
                f"matched frame {stamp_ns} is missing from Stage-B bag"
            )
        detection_index = int(association["detection_index"])
        frame_detections = detections[stamp_ns]
        if not 0 <= detection_index < len(frame_detections):
            raise RuntimeError(
                f"invalid detection index at stamp {stamp_ns}"
            )
        detection = frame_detections[detection_index]
        cloud = clouds[stamp_ns]
        cluster_mask = cloud.label == detection.cluster_label
        cluster_count = int(np.count_nonzero(cluster_mask))
        if cluster_count != int(detection.point_count):
            raise RuntimeError(
                f"cluster {detection.cluster_label} at {stamp_ns} has "
                f"{cluster_count} compact points but detection reports "
                f"{detection.point_count}"
            )
        samples.append(
            build_sample(
                stamp_ns=stamp_ns,
                cluster_label=int(detection.cluster_label),
                x=cloud.x[cluster_mask],
                y=cloud.y[cluster_mask],
                target_x=float(target["x_m"]),
                target_y=float(target["y_m"]),
                target_yaw=float(target["yaw_rad"]),
                published_x=float(detection.x),
                published_y=float(detection.y),
                selected_yaw=float(detection.yaw),
                heading_source=int(detection.heading_source),
                observed_length_m=float(detection.observed_length),
                observed_width_m=float(detection.observed_width),
                online_reference_inliers=int(
                    detection.reference_inliers
                ),
                online_variance_inliers=int(
                    detection.variance_inliers
                ),
                nominal_length_m=nominal_length_m,
                nominal_width_m=nominal_width_m,
                variance_search_step_rad=variance_search_step_rad,
                inlier_margin_m=inlier_margin_m,
            )
        )
    if not samples:
        raise RuntimeError("evaluation has no matched target samples")
    return samples, {
        "evaluation_frames": len(frames),
        "matched_frames": matched_frames,
        "bag_cluster_frames": len(clouds),
        "bag_detection_frames": len(detections),
        "temporal_contract": temporal_contract,
        "measurement_time_offset_samples": len(measurement_offsets_s),
        "measurement_time_offset_minimum_s": (
            min(measurement_offsets_s) if measurement_offsets_s else None
        ),
        "measurement_time_offset_maximum_s": (
            max(measurement_offsets_s) if measurement_offsets_s else None
        ),
        "reference_time_semantics": (
            "frozen evaluation frame target and association; decoded "
            "measurement offsets are not reapplied"
        ),
    }


def _parse_variant(value: str) -> DimensionVariant:
    parts = value.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "variant must have NAME:LENGTH_M:WIDTH_M"
        )
    name = parts[0].strip()
    try:
        length_m = float(parts[1])
        width_m = float(parts[2])
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "variant dimensions must be numbers"
        ) from error
    if (
        not name
        or not math.isfinite(length_m)
        or not math.isfinite(width_m)
        or length_m <= 0.0
        or width_m <= 0.0
    ):
        raise argparse.ArgumentTypeError(
            "variant name must be non-empty and dimensions positive"
        )
    return DimensionVariant(name, length_m, width_m)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bag",
        type=Path,
        required=True,
        help="Stage-B output MCAP bag directory",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        required=True,
        help="Existing Stage-B evaluation JSON containing frozen references",
    )
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="accepted canonical manifest for --bag and --evaluation",
    )
    parser.add_argument(
        "--temporal-contract",
        choices=TEMPORAL_CONTRACTS,
        required=True,
        help=(
            "explicit Stage-B detection schema; never inferred from "
            "point_step"
        ),
    )
    parser.add_argument(
        "--output",
        default="-",
        help="Output JSON path, or '-' for stdout",
    )
    parser.add_argument(
        "--nominal-length-m",
        type=float,
        default=NOMINAL_LENGTH_M,
    )
    parser.add_argument(
        "--nominal-width-m",
        type=float,
        default=NOMINAL_WIDTH_M,
    )
    parser.add_argument(
        "--race-common-width-m",
        type=float,
        default=RACE_COMMON_VEHICLE_WIDTH_M,
    )
    parser.add_argument(
        "--variance-search-step-deg",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--inlier-margin-m",
        type=float,
        default=0.0,
        help="Must remain zero for the paper-aligned production audit",
    )
    parser.add_argument(
        "--maximum-reproduction-error-m",
        type=float,
        default=1.0e-4,
    )
    parser.add_argument(
        "--variant",
        action="append",
        type=_parse_variant,
        default=[],
        help=(
            "Additional non-truth-fitted NAME:LENGTH_M:WIDTH_M variant; "
            "the four required defaults are always included"
        ),
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        if arguments.inlier_margin_m != 0.0:
            raise ValueError(
                "paper-aligned dimension sensitivity requires "
                "--inlier-margin-m=0"
            )
        variants = list(
            default_variants(
                arguments.nominal_length_m,
                arguments.nominal_width_m,
                arguments.race_common_width_m,
            )
        )
        variants.extend(arguments.variant)
        samples, input_counts = load_samples(
            arguments.bag,
            arguments.evaluation,
            nominal_length_m=arguments.nominal_length_m,
            nominal_width_m=arguments.nominal_width_m,
            variance_search_step_rad=math.radians(
                arguments.variance_search_step_deg
            ),
            temporal_contract=arguments.temporal_contract,
            inlier_margin_m=arguments.inlier_margin_m,
        )
        report = analyze_samples(
            samples,
            variants,
            nominal_length_m=arguments.nominal_length_m,
            nominal_width_m=arguments.nominal_width_m,
            inlier_margin_m=arguments.inlier_margin_m,
            maximum_reproduction_error_m=(
                arguments.maximum_reproduction_error_m
            ),
        )
        report["inputs"] = {
            "bag": str(arguments.bag.resolve()),
            "evaluation": str(arguments.evaluation.resolve()),
            **input_counts,
            "cluster_topic": CLUSTER_TOPIC,
            "detection_topic": DETECTION_TOPIC,
        }
        report["configuration"] = {
            "variance_search_step_deg": (
                arguments.variance_search_step_deg
            ),
            "inlier_margin_m": arguments.inlier_margin_m,
            "race_common_vehicle_width_m": (
                arguments.race_common_width_m
            ),
            "robust_size_trim_fraction": (
                DEFAULT_ROBUST_SIZE_TRIM_FRACTION
            ),
            "robust_size_hard_cap_scale": (
                DEFAULT_ROBUST_SIZE_HARD_CAP_SCALE
            ),
            "center_bias_minimum_range_m": (
                DEFAULT_FROZEN_BIAS_MODEL.minimum_range_m
            ),
            "center_bias_maximum_range_m": (
                DEFAULT_FROZEN_BIAS_MODEL.maximum_range_m
            ),
            "radial_bias_intercept_m": (
                DEFAULT_FROZEN_BIAS_MODEL.radial.intercept
            ),
            "radial_bias_slope": DEFAULT_FROZEN_BIAS_MODEL.radial.slope,
            "tangential_bias_intercept_m": (
                DEFAULT_FROZEN_BIAS_MODEL.tangential.intercept
            ),
            "tangential_bias_slope": (
                DEFAULT_FROZEN_BIAS_MODEL.tangential.slope
            ),
        }
        evaluation_report = json.loads(
            arguments.evaluation.resolve(strict=True).read_text(
                encoding="utf-8"
            )
        )
        if not isinstance(evaluation_report, dict):
            raise ValueError("Stage-B evaluation root must be an object")
        report["result_binding"] = load_canonical_result_binding(
            arguments.result_manifest,
            result_bag=arguments.bag,
            upstream_reports=(("evaluation", evaluation_report),),
        )
        rendered = json.dumps(
            report, indent=2, sort_keys=True, allow_nan=False
        )
        if arguments.output == "-":
            print(rendered)
        else:
            output_path = Path(arguments.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered + "\n", encoding="utf-8")
        return 0
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
