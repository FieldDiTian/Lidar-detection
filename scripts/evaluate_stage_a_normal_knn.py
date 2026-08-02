#!/usr/bin/env python3
"""Evaluate Stage A with the paper's independent normal-plus-KNN reference.

Section V-A of ``2501.14502v1.pdf`` describes an automatic offline reference:

1. fit a plane to each scan point's neighbours and use its PCA normal;
2. label vertical-normal surfaces as ground and other confidently oriented
   surfaces as non-ground; and
3. use K-nearest-neighbour voting to label otherwise ambiguous points.

This script implements that description as an independent *geometric
reference*, not as human-labelled ground truth.  Only XYZ is passed to the
reference constructor.  ``sensor_id`` and the published source ``range`` are
used after construction for stratification, while the Stage A ``class`` field
is read only for scoring.  The predicted cluster ``label`` field is never
read.

The paper does not publish the normal-component, plane-quality, or KNN
thresholds used by its offline labeller.  Every such choice is therefore
explicit, configurable, and emitted in the JSON report.  Non-ground is the
positive class, matching the paper's TPR/PPV/F1 convention.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError as error:  # pragma: no cover - covered with monkeypatch.
    cKDTree = None
    _SCIPY_IMPORT_ERROR: ImportError | None = error
else:
    _SCIPY_IMPORT_ERROR = None


DEFAULT_TOPIC = "/lidar_detection/segmented_points"
POINTCLOUD_TYPE = "sensor_msgs/msg/PointCloud2"

REFERENCE_UNKNOWN = 0
REFERENCE_GROUND = 1
REFERENCE_NON_GROUND = 2

PREDICTION_INVALID = 0
PREDICTION_GROUND = 1
PREDICTION_NON_GROUND = frozenset((2, 3))
SUPPORTED_PREDICTIONS = frozenset(
    (PREDICTION_INVALID, PREDICTION_GROUND, *PREDICTION_NON_GROUND)
)


class EvaluationError(RuntimeError):
    """A fail-closed input, dependency, or evaluation error."""


@dataclass(frozen=True)
class ReferenceConfig:
    """Parameters for the XYZ-only normal-plus-KNN reference."""

    minimum_geometry_range_m: float = 2.0
    maximum_geometry_range_m: float = 120.0

    normal_neighbors: int = 24
    normal_max_radius_m: float = 2.5
    maximum_surface_variation: float = 0.08
    minimum_middle_eigenvalue_ratio: float = 0.01

    ground_minimum_abs_normal_z: float = 0.90
    ground_maximum_abs_normal_xy_component: float = 0.35
    non_ground_maximum_abs_normal_z: float = 0.70
    non_ground_minimum_abs_normal_xy_component: float = 0.55

    knn_neighbors: int = 11
    knn_minimum_neighbors: int = 5
    knn_max_radius_m: float = 3.0
    knn_minimum_vote_fraction: float = 0.67

    query_batch_size: int = 20_000
    query_workers: int = -1
    range_edges_m: tuple[float, ...] = (
        0.0,
        15.0,
        30.0,
        50.0,
        70.0,
        90.0,
        120.0,
    )


@dataclass(frozen=True)
class NormalEstimates:
    """PCA normal estimates for points in the same order as the input."""

    normals: np.ndarray
    surface_variation: np.ndarray
    middle_eigenvalue_ratio: np.ndarray
    neighbor_radius_m: np.ndarray
    neighbor_count: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class KnnResolution:
    """KNN labels and accounting for one ambiguity-resolution pass."""

    labels: np.ndarray
    ground_points: int
    non_ground_points: int
    unresolved_points: int


@dataclass(frozen=True)
class GeometricReference:
    """Full-size reference masks and construction accounting for one frame."""

    eligible: np.ndarray
    normal_labels: np.ndarray
    labels: np.ndarray
    finite_points: int
    eligible_points: int
    normal_supported_points: int
    normal_ground_points: int
    normal_non_ground_points: int
    ambiguous_before_knn: int
    knn_ground_points: int
    knn_non_ground_points: int
    unresolved_points: int


@dataclass(frozen=True)
class ConfusionCounts:
    """Binary confusion counts with non-ground as the positive class."""

    true_positive: int = 0
    false_negative: int = 0
    false_positive: int = 0
    true_negative: int = 0

    def __add__(self, other: "ConfusionCounts") -> "ConfusionCounts":
        return ConfusionCounts(
            true_positive=self.true_positive + other.true_positive,
            false_negative=self.false_negative + other.false_negative,
            false_positive=self.false_positive + other.false_positive,
            true_negative=self.true_negative + other.true_negative,
        )


@dataclass(frozen=True)
class Score:
    """Coverage and exact counts for an arbitrary point subset."""

    eligible_points: int = 0
    evaluated_points: int = 0
    reference_ground_points: int = 0
    reference_non_ground_points: int = 0
    predicted_invalid_points: int = 0
    confusion: ConfusionCounts = ConfusionCounts()

    def __add__(self, other: "Score") -> "Score":
        return Score(
            eligible_points=self.eligible_points + other.eligible_points,
            evaluated_points=self.evaluated_points + other.evaluated_points,
            reference_ground_points=(
                self.reference_ground_points
                + other.reference_ground_points
            ),
            reference_non_ground_points=(
                self.reference_non_ground_points
                + other.reference_non_ground_points
            ),
            predicted_invalid_points=(
                self.predicted_invalid_points
                + other.predicted_invalid_points
            ),
            confusion=self.confusion + other.confusion,
        )


@dataclass(frozen=True)
class FrameEvaluation:
    """One evaluated segmented cloud."""

    stamp_ns: int
    total_points: int
    overall: Score
    by_sensor: Mapping[int, Score]
    by_range: Mapping[str, Score]
    by_sensor_and_range: Mapping[int, Mapping[str, Score]]
    reference: GeometricReference


def _require_scipy() -> None:
    if cKDTree is not None:
        return
    detail = (
        f": {_SCIPY_IMPORT_ERROR}"
        if _SCIPY_IMPORT_ERROR is not None
        else ""
    )
    raise EvaluationError(
        "SciPy is required for the independent PCA/KNN reference "
        f"(missing scipy.spatial.cKDTree){detail}"
    )


def _validate_config(config: ReferenceConfig) -> None:
    positive_floats = {
        "maximum_geometry_range_m": config.maximum_geometry_range_m,
        "normal_max_radius_m": config.normal_max_radius_m,
        "knn_max_radius_m": config.knn_max_radius_m,
    }
    for name, value in positive_floats.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if (
        not math.isfinite(config.minimum_geometry_range_m)
        or config.minimum_geometry_range_m < 0.0
    ):
        raise ValueError(
            "minimum_geometry_range_m must be finite and non-negative"
        )
    if (
        config.maximum_geometry_range_m
        <= config.minimum_geometry_range_m
    ):
        raise ValueError(
            "maximum_geometry_range_m must exceed minimum_geometry_range_m"
        )
    if config.normal_neighbors < 3:
        raise ValueError("normal_neighbors must be at least 3")
    if config.knn_neighbors < 1:
        raise ValueError("knn_neighbors must be positive")
    if not 1 <= config.knn_minimum_neighbors <= config.knn_neighbors:
        raise ValueError(
            "knn_minimum_neighbors must be in [1, knn_neighbors]"
        )
    if config.query_batch_size < 1:
        raise ValueError("query_batch_size must be positive")
    if config.query_workers == 0 or config.query_workers < -1:
        raise ValueError("query_workers must be -1 or a positive integer")

    unit_interval = {
        "maximum_surface_variation": config.maximum_surface_variation,
        "minimum_middle_eigenvalue_ratio": (
            config.minimum_middle_eigenvalue_ratio
        ),
        "ground_minimum_abs_normal_z": (
            config.ground_minimum_abs_normal_z
        ),
        "ground_maximum_abs_normal_xy_component": (
            config.ground_maximum_abs_normal_xy_component
        ),
        "non_ground_maximum_abs_normal_z": (
            config.non_ground_maximum_abs_normal_z
        ),
        "non_ground_minimum_abs_normal_xy_component": (
            config.non_ground_minimum_abs_normal_xy_component
        ),
        "knn_minimum_vote_fraction": (
            config.knn_minimum_vote_fraction
        ),
    }
    for name, value in unit_interval.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if config.ground_minimum_abs_normal_z <= (
        config.non_ground_maximum_abs_normal_z
    ):
        raise ValueError(
            "ground_minimum_abs_normal_z must exceed "
            "non_ground_maximum_abs_normal_z"
        )
    if config.ground_maximum_abs_normal_xy_component >= (
        config.non_ground_minimum_abs_normal_xy_component
    ):
        raise ValueError(
            "ground_maximum_abs_normal_xy_component must be below "
            "non_ground_minimum_abs_normal_xy_component"
        )
    if not 0.5 < config.knn_minimum_vote_fraction <= 1.0:
        raise ValueError(
            "knn_minimum_vote_fraction must be in (0.5, 1]"
        )

    edges = config.range_edges_m
    if len(edges) < 1:
        raise ValueError("range_edges_m must not be empty")
    if edges[0] != 0.0:
        raise ValueError("range_edges_m must start at 0")
    if any(not math.isfinite(edge) or edge < 0.0 for edge in edges):
        raise ValueError(
            "range_edges_m values must be finite and non-negative"
        )
    if any(second <= first for first, second in zip(edges, edges[1:])):
        raise ValueError("range_edges_m values must be strictly increasing")


def _xyz_array(xyz: np.ndarray) -> np.ndarray:
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"XYZ must have shape (N, 3), got {points.shape}")
    return points


def estimate_pca_normals(
    xyz: np.ndarray,
    *,
    neighbors: int,
    maximum_radius_m: float,
    batch_size: int = 20_000,
    workers: int = -1,
) -> NormalEstimates:
    """Fit local planes with fixed-K cKDTree neighbourhoods.

    A point has a valid normal only when all requested neighbours are inside
    ``maximum_radius_m`` and the covariance has non-zero total variance.
    Plane quality thresholds are intentionally applied by the caller so the
    raw PCA diagnostics remain inspectable.
    """

    _require_scipy()
    points = _xyz_array(xyz)
    if not np.all(np.isfinite(points)):
        raise ValueError("PCA input XYZ contains NaN or infinite values")
    if neighbors < 3:
        raise ValueError("neighbors must be at least 3")
    if not math.isfinite(maximum_radius_m) or maximum_radius_m <= 0.0:
        raise ValueError("maximum_radius_m must be finite and positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if workers == 0 or workers < -1:
        raise ValueError("workers must be -1 or a positive integer")

    count = points.shape[0]
    normals = np.full((count, 3), np.nan, dtype=np.float64)
    variation = np.full(count, math.inf, dtype=np.float64)
    middle_ratio = np.zeros(count, dtype=np.float64)
    neighbor_radius = np.full(count, math.inf, dtype=np.float64)
    neighbor_count = np.zeros(count, dtype=np.int32)
    valid = np.zeros(count, dtype=bool)
    if count < neighbors:
        return NormalEstimates(
            normals,
            variation,
            middle_ratio,
            neighbor_radius,
            neighbor_count,
            valid,
        )

    tree = cKDTree(points)
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        distances, indices = tree.query(
            points[start:end],
            k=neighbors,
            distance_upper_bound=maximum_radius_m,
            workers=workers,
        )
        distances = np.asarray(distances)
        indices = np.asarray(indices)
        if neighbors == 1:  # Defensive; validation currently requires >= 3.
            distances = distances[:, np.newaxis]
            indices = indices[:, np.newaxis]

        local_counts = np.count_nonzero(indices < count, axis=1)
        neighbor_count[start:end] = local_counts
        complete = local_counts == neighbors
        if not np.any(complete):
            continue

        rows = np.flatnonzero(complete)
        complete_indices = indices[rows].astype(np.int64, copy=False)
        neighbourhoods = points[complete_indices]
        centered = (
            neighbourhoods
            - np.mean(neighbourhoods, axis=1, keepdims=True)
        )
        covariance = np.einsum(
            "nki,nkj->nij", centered, centered, optimize=True
        ) / float(neighbors)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        total = np.sum(eigenvalues, axis=1)
        non_degenerate = total > np.finfo(np.float64).eps
        if not np.any(non_degenerate):
            continue

        destination = start + rows[non_degenerate]
        chosen_values = eigenvalues[non_degenerate]
        chosen_total = total[non_degenerate]
        normals[destination] = eigenvectors[
            non_degenerate, :, 0
        ]
        variation[destination] = (
            chosen_values[:, 0] / chosen_total
        )
        middle_ratio[destination] = (
            chosen_values[:, 1] / chosen_total
        )
        neighbor_radius[destination] = distances[
            rows[non_degenerate], -1
        ]
        valid[destination] = True

    return NormalEstimates(
        normals=normals,
        surface_variation=variation,
        middle_eigenvalue_ratio=middle_ratio,
        neighbor_radius_m=neighbor_radius,
        neighbor_count=neighbor_count,
        valid=valid,
    )


def resolve_ambiguous_with_knn(
    xyz: np.ndarray,
    initial_labels: np.ndarray,
    ambiguous: np.ndarray,
    *,
    neighbors: int,
    minimum_neighbors: int,
    maximum_radius_m: float,
    minimum_vote_fraction: float,
    batch_size: int = 20_000,
    workers: int = -1,
) -> KnnResolution:
    """Classify ambiguous points by unweighted KNN voting over normal seeds."""

    _require_scipy()
    points = _xyz_array(xyz)
    labels = np.asarray(initial_labels, dtype=np.uint8)
    query_mask = np.asarray(ambiguous, dtype=bool)
    if labels.shape != (points.shape[0],):
        raise ValueError("initial_labels must contain one value per point")
    if query_mask.shape != (points.shape[0],):
        raise ValueError("ambiguous must contain one value per point")
    if not np.all(np.isfinite(points)):
        raise ValueError("KNN input XYZ contains NaN or infinite values")
    unexpected = set(int(value) for value in np.unique(labels)) - {
        REFERENCE_UNKNOWN,
        REFERENCE_GROUND,
        REFERENCE_NON_GROUND,
    }
    if unexpected:
        raise ValueError(
            "initial_labels contains unsupported values: "
            + ", ".join(str(value) for value in sorted(unexpected))
        )
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    if not 1 <= minimum_neighbors <= neighbors:
        raise ValueError("minimum_neighbors must be in [1, neighbors]")
    if not math.isfinite(maximum_radius_m) or maximum_radius_m <= 0.0:
        raise ValueError("maximum_radius_m must be finite and positive")
    if not 0.5 < minimum_vote_fraction <= 1.0:
        raise ValueError("minimum_vote_fraction must be in (0.5, 1]")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if workers == 0 or workers < -1:
        raise ValueError("workers must be -1 or a positive integer")

    output = labels.copy()
    query_indices = np.flatnonzero(query_mask)
    seed_mask = (labels == REFERENCE_GROUND) | (
        labels == REFERENCE_NON_GROUND
    )
    seed_indices = np.flatnonzero(seed_mask)
    if (
        query_indices.size == 0
        or seed_indices.size < minimum_neighbors
    ):
        return KnnResolution(
            labels=output,
            ground_points=0,
            non_ground_points=0,
            unresolved_points=int(query_indices.size),
        )

    seed_points = points[seed_indices]
    seed_labels = labels[seed_indices]
    tree = cKDTree(seed_points)
    query_k = min(neighbors, seed_points.shape[0])
    resolved_ground = 0
    resolved_non_ground = 0

    for start in range(0, query_indices.size, batch_size):
        end = min(start + batch_size, query_indices.size)
        target_indices = query_indices[start:end]
        distances, indices = tree.query(
            points[target_indices],
            k=query_k,
            distance_upper_bound=maximum_radius_m,
            workers=workers,
        )
        distances = np.asarray(distances)
        indices = np.asarray(indices)
        if query_k == 1:
            distances = distances[:, np.newaxis]
            indices = indices[:, np.newaxis]

        valid_neighbor = indices < seed_points.shape[0]
        available = np.count_nonzero(valid_neighbor, axis=1)
        safe_indices = np.minimum(
            indices, max(seed_points.shape[0] - 1, 0)
        )
        neighbor_labels = seed_labels[safe_indices]
        ground_votes = np.count_nonzero(
            valid_neighbor
            & (neighbor_labels == REFERENCE_GROUND),
            axis=1,
        )
        non_ground_votes = np.count_nonzero(
            valid_neighbor
            & (neighbor_labels == REFERENCE_NON_GROUND),
            axis=1,
        )
        winning_votes = np.maximum(ground_votes, non_ground_votes)
        vote_fraction = np.divide(
            winning_votes,
            available,
            out=np.zeros_like(winning_votes, dtype=np.float64),
            where=available > 0,
        )
        supported = (
            (available >= minimum_neighbors)
            & (vote_fraction >= minimum_vote_fraction)
            & (ground_votes != non_ground_votes)
        )
        choose_ground = supported & (ground_votes > non_ground_votes)
        choose_non_ground = supported & (
            non_ground_votes > ground_votes
        )
        output[target_indices[choose_ground]] = REFERENCE_GROUND
        output[target_indices[choose_non_ground]] = (
            REFERENCE_NON_GROUND
        )
        resolved_ground += int(np.count_nonzero(choose_ground))
        resolved_non_ground += int(np.count_nonzero(choose_non_ground))

    unresolved = int(
        np.count_nonzero(
            query_mask & (output == REFERENCE_UNKNOWN)
        )
    )
    return KnnResolution(
        labels=output,
        ground_points=resolved_ground,
        non_ground_points=resolved_non_ground,
        unresolved_points=unresolved,
    )


def build_normal_knn_reference(
    xyz: np.ndarray,
    config: ReferenceConfig = ReferenceConfig(),
) -> GeometricReference:
    """Build a reference from XYZ without accepting prediction arrays."""

    _require_scipy()
    _validate_config(config)
    points = _xyz_array(xyz)
    finite = np.all(np.isfinite(points), axis=1)
    geometry_range = np.full(points.shape[0], math.inf, dtype=np.float64)
    geometry_range[finite] = np.linalg.norm(points[finite], axis=1)
    eligible = (
        finite
        & (geometry_range >= config.minimum_geometry_range_m)
        & (geometry_range <= config.maximum_geometry_range_m)
    )
    eligible_indices = np.flatnonzero(eligible)
    if eligible_indices.size == 0:
        raise EvaluationError(
            "the frame has no finite XYZ points inside the geometry range"
        )

    eligible_points = points[eligible_indices]
    estimates = estimate_pca_normals(
        eligible_points,
        neighbors=config.normal_neighbors,
        maximum_radius_m=config.normal_max_radius_m,
        batch_size=config.query_batch_size,
        workers=config.query_workers,
    )
    abs_normals = np.abs(estimates.normals)
    largest_horizontal_component = np.max(
        abs_normals[:, :2], axis=1
    )
    plane_supported = (
        estimates.valid
        & (
            estimates.surface_variation
            <= config.maximum_surface_variation
        )
        & (
            estimates.middle_eigenvalue_ratio
            >= config.minimum_middle_eigenvalue_ratio
        )
    )
    ground = (
        plane_supported
        & (
            abs_normals[:, 2]
            >= config.ground_minimum_abs_normal_z
        )
        & (
            largest_horizontal_component
            <= config.ground_maximum_abs_normal_xy_component
        )
    )
    non_ground = (
        plane_supported
        & (
            (
                abs_normals[:, 2]
                <= config.non_ground_maximum_abs_normal_z
            )
            | (
                largest_horizontal_component
                >= config.non_ground_minimum_abs_normal_xy_component
            )
        )
    )
    if np.any(ground & non_ground):
        raise EvaluationError(
            "normal thresholds produced overlapping ground/non-ground seeds"
        )

    local_normal_labels = np.full(
        eligible_points.shape[0],
        REFERENCE_UNKNOWN,
        dtype=np.uint8,
    )
    local_normal_labels[ground] = REFERENCE_GROUND
    local_normal_labels[non_ground] = REFERENCE_NON_GROUND
    ambiguous = local_normal_labels == REFERENCE_UNKNOWN
    resolution = resolve_ambiguous_with_knn(
        eligible_points,
        local_normal_labels,
        ambiguous,
        neighbors=config.knn_neighbors,
        minimum_neighbors=config.knn_minimum_neighbors,
        maximum_radius_m=config.knn_max_radius_m,
        minimum_vote_fraction=config.knn_minimum_vote_fraction,
        batch_size=config.query_batch_size,
        workers=config.query_workers,
    )

    normal_labels = np.full(
        points.shape[0], REFERENCE_UNKNOWN, dtype=np.uint8
    )
    labels = normal_labels.copy()
    normal_labels[eligible_indices] = local_normal_labels
    labels[eligible_indices] = resolution.labels
    return GeometricReference(
        eligible=eligible,
        normal_labels=normal_labels,
        labels=labels,
        finite_points=int(np.count_nonzero(finite)),
        eligible_points=int(eligible_indices.size),
        normal_supported_points=int(
            np.count_nonzero(plane_supported)
        ),
        normal_ground_points=int(np.count_nonzero(ground)),
        normal_non_ground_points=int(np.count_nonzero(non_ground)),
        ambiguous_before_knn=int(np.count_nonzero(ambiguous)),
        knn_ground_points=resolution.ground_points,
        knn_non_ground_points=resolution.non_ground_points,
        unresolved_points=resolution.unresolved_points,
    )


def _validate_prediction(
    predicted_class: np.ndarray, point_count: int
) -> np.ndarray:
    classes = np.asarray(predicted_class)
    if classes.ndim != 1 or classes.shape[0] != point_count:
        raise ValueError(
            "predicted_class must contain one value per XYZ point"
        )
    unexpected = (
        set(int(value) for value in np.unique(classes))
        - SUPPORTED_PREDICTIONS
    )
    if unexpected:
        raise EvaluationError(
            "Stage A prediction contains unsupported class values: "
            + ", ".join(str(value) for value in sorted(unexpected))
        )
    return classes.astype(np.uint8, copy=False)


def _score_reference_validated(
    reference: GeometricReference,
    classes: np.ndarray,
    selected: np.ndarray,
) -> Score:
    eligible = selected & reference.eligible
    reference_ground = (
        eligible & (reference.labels == REFERENCE_GROUND)
    )
    reference_non_ground = (
        eligible & (reference.labels == REFERENCE_NON_GROUND)
    )
    evaluated = reference_ground | reference_non_ground
    predicted_non_ground = np.isin(
        classes, tuple(PREDICTION_NON_GROUND)
    )
    predicted_invalid = evaluated & (
        classes == PREDICTION_INVALID
    )
    return Score(
        eligible_points=int(np.count_nonzero(eligible)),
        evaluated_points=int(np.count_nonzero(evaluated)),
        reference_ground_points=int(
            np.count_nonzero(reference_ground)
        ),
        reference_non_ground_points=int(
            np.count_nonzero(reference_non_ground)
        ),
        predicted_invalid_points=int(
            np.count_nonzero(predicted_invalid)
        ),
        confusion=ConfusionCounts(
            true_positive=int(
                np.count_nonzero(
                    predicted_non_ground & reference_non_ground
                )
            ),
            false_negative=int(
                np.count_nonzero(
                    ~predicted_non_ground & reference_non_ground
                )
            ),
            false_positive=int(
                np.count_nonzero(
                    predicted_non_ground & reference_ground
                )
            ),
            true_negative=int(
                np.count_nonzero(
                    ~predicted_non_ground & reference_ground
                )
            ),
        ),
    )


def score_reference(
    reference: GeometricReference,
    predicted_class: np.ndarray,
    subset: np.ndarray | None = None,
) -> Score:
    """Score one subset, treating non-ground as the positive class."""

    classes = _validate_prediction(
        predicted_class, reference.labels.shape[0]
    )
    if subset is None:
        selected = np.ones(reference.labels.shape[0], dtype=bool)
    else:
        selected = np.asarray(subset, dtype=bool)
        if selected.shape != reference.labels.shape:
            raise ValueError("subset must contain one mask value per point")
    return _score_reference_validated(reference, classes, selected)


def _format_edge(value: float) -> str:
    return f"{value:g}"


def range_masks(
    ranges_m: np.ndarray, edges_m: Sequence[float]
) -> dict[str, np.ndarray]:
    """Build exhaustive half-open source-range strata."""

    ranges = np.asarray(ranges_m, dtype=np.float64)
    if ranges.ndim != 1:
        raise ValueError("ranges_m must be one-dimensional")
    edges = tuple(float(edge) for edge in edges_m)
    if not edges or edges[0] != 0.0:
        raise ValueError("edges_m must start at 0")
    if any(second <= first for first, second in zip(edges, edges[1:])):
        raise ValueError("edges_m must be strictly increasing")

    masks: dict[str, np.ndarray] = {}
    finite_non_negative = np.isfinite(ranges) & (ranges >= 0.0)
    for lower, upper in zip(edges, edges[1:]):
        masks[
            f"[{_format_edge(lower)},{_format_edge(upper)})"
        ] = (
            finite_non_negative
            & (ranges >= lower)
            & (ranges < upper)
        )
    last = edges[-1]
    masks[f"[{_format_edge(last)},inf)"] = (
        finite_non_negative & (ranges >= last)
    )
    masks["invalid"] = ~finite_non_negative
    return masks


def evaluate_frame_arrays(
    xyz: np.ndarray,
    predicted_class: np.ndarray,
    sensor_id: np.ndarray,
    source_range_m: np.ndarray,
    *,
    stamp_ns: int = 0,
    config: ReferenceConfig = ReferenceConfig(),
) -> tuple[FrameEvaluation, GeometricReference]:
    """Evaluate one frame with strict prediction/reference separation."""

    # Deliberately freeze the XYZ-only reference before inspecting prediction,
    # source sensor, or source range arrays.
    reference = build_normal_knn_reference(xyz, config)

    point_count = reference.labels.shape[0]
    classes = _validate_prediction(predicted_class, point_count)
    sensors = np.asarray(sensor_id)
    ranges = np.asarray(source_range_m, dtype=np.float64)
    if sensors.ndim != 1 or sensors.shape[0] != point_count:
        raise ValueError("sensor_id must contain one value per XYZ point")
    if ranges.ndim != 1 or ranges.shape[0] != point_count:
        raise ValueError(
            "source_range_m must contain one value per XYZ point"
        )

    sensor_masks = {
        int(sensor): sensors == sensor
        for sensor in sorted(np.unique(sensors))
    }
    source_range_masks = range_masks(ranges, config.range_edges_m)
    by_sensor = {
        int(sensor): _score_reference_validated(
            reference, classes, sensor_mask
        )
        for sensor, sensor_mask in sensor_masks.items()
    }
    by_range = {
        name: _score_reference_validated(reference, classes, mask)
        for name, mask in source_range_masks.items()
    }
    by_sensor_and_range = {
        sensor: {
            name: _score_reference_validated(
                reference, classes, sensor_mask & range_mask
            )
            for name, range_mask in source_range_masks.items()
        }
        for sensor, sensor_mask in sensor_masks.items()
    }
    frame = FrameEvaluation(
        stamp_ns=int(stamp_ns),
        total_points=point_count,
        overall=_score_reference_validated(
            reference,
            classes,
            np.ones(point_count, dtype=bool),
        ),
        by_sensor=by_sensor,
        by_range=by_range,
        by_sensor_and_range=by_sensor_and_range,
        reference=reference,
    )
    return frame, reference


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_to_dict(score: Score) -> dict[str, Any]:
    counts = score.confusion
    return {
        "eligible_points": score.eligible_points,
        "evaluated_points": score.evaluated_points,
        "coverage": _safe_ratio(
            score.evaluated_points, score.eligible_points
        ),
        "reference_ground_points": score.reference_ground_points,
        "reference_non_ground_points": (
            score.reference_non_ground_points
        ),
        "predicted_invalid_points": score.predicted_invalid_points,
        "positive_class": "non_ground",
        "confusion": asdict(counts),
        "tpr": _safe_ratio(
            counts.true_positive,
            counts.true_positive + counts.false_negative,
        ),
        "ppv": _safe_ratio(
            counts.true_positive,
            counts.true_positive + counts.false_positive,
        ),
        "f1": _safe_ratio(
            2 * counts.true_positive,
            2 * counts.true_positive
            + counts.false_positive
            + counts.false_negative,
        ),
    }


def _sum_scores(scores: Iterable[Score]) -> Score:
    total = Score()
    for score in scores:
        total = total + score
    return total


def _distribution(values: Iterable[float | None]) -> dict[str, Any]:
    finite = np.asarray(
        [
            float(value)
            for value in values
            if value is not None and math.isfinite(float(value))
        ],
        dtype=np.float64,
    )
    if finite.size == 0:
        return {
            "samples": 0,
            "mean": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
        }
    return {
        "samples": int(finite.size),
        "mean": float(np.mean(finite)),
        "p05": float(np.quantile(finite, 0.05)),
        "p25": float(np.quantile(finite, 0.25)),
        "median": float(np.quantile(finite, 0.50)),
        "p75": float(np.quantile(finite, 0.75)),
        "p95": float(np.quantile(finite, 0.95)),
    }


def aggregate_frames(
    frames: Sequence[FrameEvaluation],
) -> dict[str, Any]:
    if not frames:
        raise ValueError("at least one frame is required")

    sensor_ids = sorted(
        {
            sensor
            for frame in frames
            for sensor in frame.by_sensor
        }
    )
    range_names = list(frames[0].by_range)
    overall_dicts = [score_to_dict(frame.overall) for frame in frames]
    reference_sums = {
        field: sum(
            int(getattr(frame.reference, field)) for frame in frames
        )
        for field in (
            "finite_points",
            "eligible_points",
            "normal_supported_points",
            "normal_ground_points",
            "normal_non_ground_points",
            "ambiguous_before_knn",
            "knn_ground_points",
            "knn_non_ground_points",
            "unresolved_points",
        )
    }
    return {
        "frames": len(frames),
        "overall": score_to_dict(
            _sum_scores(frame.overall for frame in frames)
        ),
        "by_sensor": {
            str(sensor): score_to_dict(
                _sum_scores(
                    frame.by_sensor.get(sensor, Score())
                    for frame in frames
                )
            )
            for sensor in sensor_ids
        },
        "by_source_range_m": {
            name: score_to_dict(
                _sum_scores(
                    frame.by_range.get(name, Score())
                    for frame in frames
                )
            )
            for name in range_names
        },
        "by_sensor_and_source_range_m": {
            str(sensor): {
                name: score_to_dict(
                    _sum_scores(
                        frame.by_sensor_and_range.get(sensor, {}).get(
                            name, Score()
                        )
                        for frame in frames
                    )
                )
                for name in range_names
            }
            for sensor in sensor_ids
        },
        "per_frame_distribution": {
            metric: _distribution(
                frame_dict[metric] for frame_dict in overall_dicts
            )
            for metric in ("coverage", "tpr", "ppv", "f1")
        },
        "reference_construction_totals": reference_sums,
    }


def _reference_accounting(reference: GeometricReference) -> dict[str, int]:
    return {
        "finite_points": reference.finite_points,
        "eligible_points": reference.eligible_points,
        "normal_supported_points": reference.normal_supported_points,
        "normal_ground_points": reference.normal_ground_points,
        "normal_non_ground_points": reference.normal_non_ground_points,
        "ambiguous_before_knn": reference.ambiguous_before_knn,
        "knn_ground_points": reference.knn_ground_points,
        "knn_non_ground_points": reference.knn_non_ground_points,
        "unresolved_points": reference.unresolved_points,
    }


def frame_to_dict(frame: FrameEvaluation) -> dict[str, Any]:
    return {
        "stamp_ns": frame.stamp_ns,
        "total_points": frame.total_points,
        "overall": score_to_dict(frame.overall),
        "by_sensor": {
            str(sensor): score_to_dict(score)
            for sensor, score in sorted(frame.by_sensor.items())
        },
        "reference_construction": _reference_accounting(
            frame.reference
        ),
    }


def _point_field_schema(message: Any) -> dict[str, tuple[int, int, int]]:
    return {
        str(field.name): (
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    }


def pointcloud_arrays(
    message: Any, topic: str = DEFAULT_TOPIC
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read only fields needed for geometry, scoring, and stratification."""

    try:
        from sensor_msgs.msg import PointField
        from sensor_msgs_py import point_cloud2
    except ImportError as error:
        raise EvaluationError(
            "ROS 2 sensor_msgs Python support is unavailable; source "
            "/opt/ros/jazzy/setup.bash"
        ) from error

    schema = _point_field_schema(message)
    required = {
        "x": PointField.FLOAT32,
        "y": PointField.FLOAT32,
        "z": PointField.FLOAT32,
        "sensor_id": PointField.UINT16,
        "class": PointField.UINT8,
        "range": PointField.FLOAT32,
    }
    for name, datatype in required.items():
        field = schema.get(name)
        if field is None:
            raise EvaluationError(
                f"{topic} is missing required field {name!r}"
            )
        if field[1] != datatype or field[2] != 1:
            raise EvaluationError(
                f"{topic} field {name!r} has datatype/count "
                f"{field[1]}/{field[2]}, expected {datatype}/1"
            )

    # Deliberately omit the prediction's cluster "label" field.
    points = point_cloud2.read_points(
        message,
        field_names=("x", "y", "z", "sensor_id", "class", "range"),
        skip_nans=False,
    )
    xyz = np.column_stack(
        (
            np.asarray(points["x"]).reshape(-1),
            np.asarray(points["y"]).reshape(-1),
            np.asarray(points["z"]).reshape(-1),
        )
    ).astype(np.float64, copy=False)
    sensors = np.asarray(points["sensor_id"], dtype=np.uint16).reshape(-1)
    classes = np.asarray(points["class"], dtype=np.uint8).reshape(-1)
    ranges = np.asarray(points["range"], dtype=np.float64).reshape(-1)
    return xyz, classes, sensors, ranges


def read_bag_frames(
    bag: Path,
    *,
    topic: str,
    config: ReferenceConfig,
    max_frames: int = 0,
    frame_stride: int = 1,
) -> tuple[list[FrameEvaluation], dict[str, Any]]:
    """Stream selected PointCloud2 frames from a rosbag2 MCAP."""

    _require_scipy()
    if max_frames < 0:
        raise ValueError("max_frames must be non-negative")
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise EvaluationError(
            "ROS 2 Python modules are unavailable; source "
            "/opt/ros/jazzy/setup.bash"
        ) from error

    bag = bag.resolve()
    if bag.is_dir():
        if not (bag / "metadata.yaml").is_file():
            raise EvaluationError(
                f"rosbag2 metadata.yaml is missing: {bag}"
            )
        storage_id = ""
    elif bag.is_file() and bag.suffix == ".mcap":
        storage_id = "mcap"
    else:
        raise EvaluationError(
            f"expected a rosbag2 directory or .mcap file: {bag}"
        )

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(
            uri=str(bag), storage_id=storage_id
        ),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {
        entry.name: entry.type
        for entry in reader.get_all_topics_and_types()
    }
    actual_type = topic_types.get(topic)
    if actual_type != POINTCLOUD_TYPE:
        raise EvaluationError(
            f"{topic} type is {actual_type!r}; "
            f"expected {POINTCLOUD_TYPE!r}"
        )
    message_class = get_message(actual_type)

    frames: list[FrameEvaluation] = []
    topic_messages_seen = 0
    while reader.has_next():
        message_topic, serialized, record_stamp_ns = reader.read_next()
        if message_topic != topic:
            continue
        topic_messages_seen += 1
        if (topic_messages_seen - 1) % frame_stride != 0:
            continue

        message = deserialize_message(serialized, message_class)
        xyz, classes, sensors, ranges = pointcloud_arrays(message, topic)
        header_stamp_ns = (
            int(message.header.stamp.sec) * 1_000_000_000
            + int(message.header.stamp.nanosec)
        )
        frame, _ = evaluate_frame_arrays(
            xyz,
            classes,
            sensors,
            ranges,
            stamp_ns=header_stamp_ns or int(record_stamp_ns),
            config=config,
        )
        frames.append(frame)
        if max_frames > 0 and len(frames) >= max_frames:
            break

    if not frames:
        raise EvaluationError(f"no messages were evaluated from {topic}")
    return frames, {
        "path": str(bag),
        "topic": topic,
        "topic_type": actual_type,
        "storage": "mcap",
        "topic_messages_seen": topic_messages_seen,
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "evaluated_messages": len(frames),
    }


LIMITATIONS = (
    "This is an automated geometric proxy, not manually labelled ground "
    "truth.",
    "The paper does not publish its normal-component, PCA-quality, or KNN "
    "thresholds; reported values are explicit implementation choices and "
    "need sensitivity analysis.",
    "A horizontal obstacle surface, such as a vehicle roof, can have a "
    "vertical normal and therefore be labelled ground by this reference.",
    "Normals are least reliable at edges, mixed surfaces, sparse far-range "
    "returns, and degenerate scan-line neighbourhoods; unresolved points are "
    "excluded from TPR/PPV/F1 and exposed through coverage.",
    "KNN assumes local label homogeneity and can propagate an incorrect "
    "normal seed across a nearby boundary; it adds no semantic or temporal "
    "evidence.",
    "The recorded segmented cloud contains valid returns retained by Stage A "
    "and is a decimated visualization product; it cannot score decoder "
    "placeholders or information discarded before publication.",
    "Normals are fitted after the three sensors are transformed and merged "
    "in base_link, so overlap density and unmodelled scan motion can affect "
    "the proxy independently of the online segmentation method.",
)


def build_report(
    frames: Sequence[FrameEvaluation],
    source: Mapping[str, Any],
    config: ReferenceConfig,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": {
            "name": "section_v_normal_pca_plus_knn_reference",
            "paper_section": "V-A.1 Ground Removal",
            "is_human_labelled_ground_truth": False,
            "uses_prediction_to_construct_reference": False,
            "reference_construction_inputs": ["x", "y", "z"],
            "stratification_only_inputs": ["sensor_id", "range"],
            "prediction_inputs_used_only_for_scoring": ["class"],
            "ignored_prediction_fields": ["label"],
            "positive_class": "non_ground",
            "negative_class": "ground_or_noise",
            "range_stratification_basis": (
                "published per-return source range field, metres"
            ),
        },
        "source_bag": dict(source),
        "parameters": asdict(config),
        "aggregate": aggregate_frames(frames),
        "frames": [frame_to_dict(frame) for frame in frames],
        "limitations": list(LIMITATIONS),
    }


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and positive"
        )
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and non-negative"
        )
    return parsed


def _unit_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [0, 1]")
    return parsed


def _majority_fraction(value: str) -> float:
    parsed = _unit_float(value)
    if parsed <= 0.5:
        raise argparse.ArgumentTypeError("value must be in (0.5, 1]")
    return parsed


def _worker_count(value: str) -> int:
    parsed = int(value)
    if parsed == 0 or parsed < -1:
        raise argparse.ArgumentTypeError(
            "value must be -1 or a positive integer"
        )
    return parsed


def _range_edges(value: str) -> tuple[float, ...]:
    try:
        edges = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "range edges must be comma-separated numbers"
        ) from error
    if (
        not edges
        or edges[0] != 0.0
        or any(not math.isfinite(edge) or edge < 0.0 for edge in edges)
        or any(
            second <= first
            for first, second in zip(edges, edges[1:])
        )
    ):
        raise argparse.ArgumentTypeError(
            "range edges must start at 0 and increase strictly"
        )
    return edges


def argument_parser() -> argparse.ArgumentParser:
    defaults = ReferenceConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate recorded Stage A PointCloud2 predictions against an "
            "independent Section V normal/PCA plus KNN geometric reference."
        )
    )
    parser.add_argument("bag", type=Path)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument(
        "--output",
        type=Path,
        help="write the JSON report here in addition to stdout",
    )
    parser.add_argument(
        "--max-frames",
        type=_non_negative_int,
        default=0,
        help="0 evaluates every selected frame",
    )
    parser.add_argument(
        "--frame-stride",
        type=_positive_int,
        default=1,
        help="evaluate every Nth message on the segmented topic",
    )
    parser.add_argument(
        "--minimum-geometry-range-m",
        type=_non_negative_float,
        default=defaults.minimum_geometry_range_m,
    )
    parser.add_argument(
        "--maximum-geometry-range-m",
        type=_positive_float,
        default=defaults.maximum_geometry_range_m,
    )
    parser.add_argument(
        "--normal-neighbors",
        type=_positive_int,
        default=defaults.normal_neighbors,
    )
    parser.add_argument(
        "--normal-max-radius-m",
        type=_positive_float,
        default=defaults.normal_max_radius_m,
    )
    parser.add_argument(
        "--maximum-surface-variation",
        type=_unit_float,
        default=defaults.maximum_surface_variation,
    )
    parser.add_argument(
        "--minimum-middle-eigenvalue-ratio",
        type=_unit_float,
        default=defaults.minimum_middle_eigenvalue_ratio,
    )
    parser.add_argument(
        "--ground-minimum-abs-normal-z",
        type=_unit_float,
        default=defaults.ground_minimum_abs_normal_z,
    )
    parser.add_argument(
        "--ground-maximum-abs-normal-xy-component",
        type=_unit_float,
        default=defaults.ground_maximum_abs_normal_xy_component,
    )
    parser.add_argument(
        "--non-ground-maximum-abs-normal-z",
        type=_unit_float,
        default=defaults.non_ground_maximum_abs_normal_z,
    )
    parser.add_argument(
        "--non-ground-minimum-abs-normal-xy-component",
        type=_unit_float,
        default=defaults.non_ground_minimum_abs_normal_xy_component,
    )
    parser.add_argument(
        "--knn-neighbors",
        type=_positive_int,
        default=defaults.knn_neighbors,
    )
    parser.add_argument(
        "--knn-minimum-neighbors",
        type=_positive_int,
        default=defaults.knn_minimum_neighbors,
    )
    parser.add_argument(
        "--knn-max-radius-m",
        type=_positive_float,
        default=defaults.knn_max_radius_m,
    )
    parser.add_argument(
        "--knn-minimum-vote-fraction",
        type=_majority_fraction,
        default=defaults.knn_minimum_vote_fraction,
    )
    parser.add_argument(
        "--query-batch-size",
        type=_positive_int,
        default=defaults.query_batch_size,
    )
    parser.add_argument(
        "--query-workers",
        type=_worker_count,
        default=defaults.query_workers,
        help="-1 uses all SciPy worker threads",
    )
    parser.add_argument(
        "--range-edges-m",
        type=_range_edges,
        default=defaults.range_edges_m,
        help=(
            "comma-separated lower edges; the final bin is open-ended "
            "(default: 0,15,30,50,70,90,120)"
        ),
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> ReferenceConfig:
    config = ReferenceConfig(
        minimum_geometry_range_m=args.minimum_geometry_range_m,
        maximum_geometry_range_m=args.maximum_geometry_range_m,
        normal_neighbors=args.normal_neighbors,
        normal_max_radius_m=args.normal_max_radius_m,
        maximum_surface_variation=args.maximum_surface_variation,
        minimum_middle_eigenvalue_ratio=(
            args.minimum_middle_eigenvalue_ratio
        ),
        ground_minimum_abs_normal_z=(
            args.ground_minimum_abs_normal_z
        ),
        ground_maximum_abs_normal_xy_component=(
            args.ground_maximum_abs_normal_xy_component
        ),
        non_ground_maximum_abs_normal_z=(
            args.non_ground_maximum_abs_normal_z
        ),
        non_ground_minimum_abs_normal_xy_component=(
            args.non_ground_minimum_abs_normal_xy_component
        ),
        knn_neighbors=args.knn_neighbors,
        knn_minimum_neighbors=args.knn_minimum_neighbors,
        knn_max_radius_m=args.knn_max_radius_m,
        knn_minimum_vote_fraction=args.knn_minimum_vote_fraction,
        query_batch_size=args.query_batch_size,
        query_workers=args.query_workers,
        range_edges_m=args.range_edges_m,
    )
    _validate_config(config)
    return config


def _emit_report(report: Mapping[str, Any], output: Path | None) -> None:
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if output is not None:
        destination = output.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(encoded + "\n", encoding="utf-8")


def _error_report(error: Exception, bag: Path) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": {
            "name": "section_v_normal_pca_plus_knn_reference",
            "is_human_labelled_ground_truth": False,
            "uses_prediction_to_construct_reference": False,
        },
        "source_bag": {"path": str(bag.resolve())},
        "error": {
            "type": type(error).__name__,
            "message": str(error),
        },
        "limitations": list(LIMITATIONS),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = argument_parser().parse_args(argv)
    try:
        config = _config_from_args(args)
        frames, source = read_bag_frames(
            args.bag,
            topic=args.topic,
            config=config,
            max_frames=args.max_frames,
            frame_stride=args.frame_stride,
        )
        report = build_report(frames, source, config)
    except (EvaluationError, OSError, ValueError) as error:
        report = _error_report(error, args.bag)
        _emit_report(report, args.output)
        return 1

    _emit_report(report, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
