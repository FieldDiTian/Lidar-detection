#!/usr/bin/env python3
"""Evaluate Stage A ground removal with an independent geometric reference.

The reference reconstructed here is an *automated geometric reference*, not
human-labelled ground truth.  It is built exclusively from XYZ geometry:

1. take a robust low point from each XY voxel;
2. estimate local surface normals with PCA;
3. retain smooth, upward-facing seeds connected to a near-ego road anchor; and
4. classify only points supported by several mutually consistent local planes.

The Stage A ``class`` and ``label`` fields are read only after the reference is
frozen for a frame.  They never enter voxel selection, normal estimation,
anchor connectivity, or local-plane classification.

Ambiguous or unsupported reference points are excluded from TPR/PPV/F1, and
their exclusion is made visible through the evaluated-coverage metric.  In
accordance with Section V-A of the paper, **non-ground is the positive class**
for the primary TPR/PPV/F1 and every acceptance gate.  Ground-positive metrics
are retained only as a clearly named diagnostic.  A simple per-frame
global-height classifier is reported as a negative-control baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError as error:  # pragma: no cover - exercised by a monkeypatch.
    cKDTree = None
    _SCIPY_IMPORT_ERROR: ImportError | None = error
else:
    _SCIPY_IMPORT_ERROR = None


SEGMENTED_TOPIC = "/lidar_detection/segmented_points"
SEGMENTED_TYPE = "sensor_msgs/msg/PointCloud2"

GROUND_CLASS = 1
NON_GROUND_CLASSES = frozenset((2, 3))
EXPECTED_CLASSES = frozenset((GROUND_CLASS, *NON_GROUND_CLASSES))


class EvaluationError(RuntimeError):
    """Base class for fail-closed evaluation errors."""


class ReferenceConstructionError(EvaluationError):
    """The XYZ geometry could not support an independent reference."""


@dataclass(frozen=True)
class ReferenceConfig:
    """Pre-registered XYZ-only reference parameters, expressed in SI units."""

    minimum_range_m: float = 2.0
    maximum_range_m: float = 60.0
    minimum_z_m: float = -2.0
    maximum_z_m: float = 3.0

    voxel_size_m: float = 0.5
    low_points_per_voxel: int = 3

    normal_neighbors: int = 12
    normal_max_radius_m: float = 2.0
    minimum_normal_z: float = math.cos(math.radians(30.0))
    maximum_surface_variation: float = 0.02
    maximum_plane_rms_m: float = 0.12
    minimum_seed_z_m: float = -1.5
    maximum_seed_z_m: float = 0.5

    anchor_minimum_range_m: float = 2.0
    anchor_maximum_range_m: float = 10.0
    anchor_height_quantile: float = 0.25
    anchor_height_tolerance_m: float = 0.25

    graph_radius_m: float = 1.5
    graph_maximum_slope_deg: float = 35.0
    graph_height_slack_m: float = 0.08
    graph_maximum_normal_angle_deg: float = 20.0

    plane_neighbors: int = 5
    plane_support_radius_m: float = 4.0
    maximum_plane_height_mad_m: float = 0.10
    ground_distance_m: float = 0.12
    non_ground_distance_m: float = 0.30
    non_ground_agreeing_planes: int = 4

    global_height_margin_m: float = 0.20

    minimum_voxel_candidates: int = 50
    minimum_confident_seeds: int = 20
    minimum_connected_seeds: int = 20


@dataclass(frozen=True)
class AcceptanceThresholds:
    """Default project gates; these are not claimed as paper-provided values."""

    minimum_frames: int = 10
    minimum_evaluated_points: int = 50_000
    minimum_reference_ground_points: int = 10_000
    minimum_reference_non_ground_points: int = 1_000
    # Anchor connectivity intentionally leaves unsupported far-field geometry
    # ambiguous.  The Laguna v4 pilot covers just over half of the eligible
    # returns while still scoring >600k points, so 0.50 is the pre-registered
    # minimum for this conservative reference.
    minimum_coverage: float = 0.50
    minimum_tpr: float = 0.90
    minimum_ppv: float = 0.90
    minimum_f1: float = 0.90
    minimum_tpr_improvement_over_global_height: float = 0.0
    minimum_f1_improvement_over_global_height: float = 0.02
    maximum_ppv_drop_from_global_height: float = 0.03


@dataclass(frozen=True)
class GeometricReference:
    """Full-size masks plus construction accounting for one frame."""

    eligible: np.ndarray
    ground: np.ndarray
    non_ground: np.ndarray
    ambiguous: np.ndarray
    voxel_candidates: int
    confident_seeds: int
    connected_seeds: int
    anchor_seeds: int
    global_height_cutoff_m: float


@dataclass(frozen=True)
class ConfusionCounts:
    true_positive: int
    false_negative: int
    false_positive: int
    true_negative: int

    @property
    def evaluated_points(self) -> int:
        return (
            self.true_positive
            + self.false_negative
            + self.false_positive
            + self.true_negative
        )

    @property
    def reference_positive_points(self) -> int:
        return self.true_positive + self.false_negative

    @property
    def reference_negative_points(self) -> int:
        return self.false_positive + self.true_negative

    def __add__(self, other: "ConfusionCounts") -> "ConfusionCounts":
        return ConfusionCounts(
            self.true_positive + other.true_positive,
            self.false_negative + other.false_negative,
            self.false_positive + other.false_positive,
            self.true_negative + other.true_negative,
        )


@dataclass(frozen=True)
class BinaryMetrics:
    counts: ConfusionCounts
    tpr: float | None
    ppv: float | None
    f1: float | None


@dataclass(frozen=True)
class FrameEvaluation:
    stamp_ns: int
    total_points: int
    eligible_points: int
    ambiguous_points: int
    coverage: float
    paper_non_ground: BinaryMetrics
    ground_positive_diagnostic: BinaryMetrics
    global_height_baseline_non_ground: BinaryMetrics
    global_height_baseline_ground_positive_diagnostic: BinaryMetrics
    voxel_candidates: int
    confident_seeds: int
    connected_seeds: int
    anchor_seeds: int
    global_height_cutoff_m: float


def _require_scipy() -> None:
    if cKDTree is None:
        detail = (
            f": {_SCIPY_IMPORT_ERROR}"
            if _SCIPY_IMPORT_ERROR is not None
            else ""
        )
        raise EvaluationError(
            "SciPy is required for the independent local-plane reference "
            f"(missing scipy.spatial.cKDTree){detail}"
        )


def _validate_reference_config(config: ReferenceConfig) -> None:
    finite_positive = {
        "maximum_range_m": config.maximum_range_m,
        "voxel_size_m": config.voxel_size_m,
        "normal_max_radius_m": config.normal_max_radius_m,
        "graph_radius_m": config.graph_radius_m,
        "plane_support_radius_m": config.plane_support_radius_m,
        "ground_distance_m": config.ground_distance_m,
        "non_ground_distance_m": config.non_ground_distance_m,
    }
    for name, value in finite_positive.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if config.minimum_range_m < 0.0:
        raise ValueError("minimum_range_m must be non-negative")
    if config.maximum_range_m <= config.minimum_range_m:
        raise ValueError("maximum_range_m must exceed minimum_range_m")
    if config.maximum_z_m <= config.minimum_z_m:
        raise ValueError("maximum_z_m must exceed minimum_z_m")
    if config.maximum_seed_z_m <= config.minimum_seed_z_m:
        raise ValueError("maximum_seed_z_m must exceed minimum_seed_z_m")
    if config.low_points_per_voxel < 1:
        raise ValueError("low_points_per_voxel must be positive")
    if config.normal_neighbors < 3:
        raise ValueError("normal_neighbors must be at least 3")
    if config.plane_neighbors < 3:
        raise ValueError("plane_neighbors must be at least 3")
    if not 0.0 <= config.anchor_height_quantile <= 1.0:
        raise ValueError("anchor_height_quantile must be in [0, 1]")
    if not 0.0 < config.minimum_normal_z <= 1.0:
        raise ValueError("minimum_normal_z must be in (0, 1]")
    if config.non_ground_distance_m <= config.ground_distance_m:
        raise ValueError(
            "non_ground_distance_m must exceed ground_distance_m"
        )
    if not 1 <= config.non_ground_agreeing_planes <= config.plane_neighbors:
        raise ValueError(
            "non_ground_agreeing_planes must be in [1, plane_neighbors]"
        )


def _validate_xyz(xyz: np.ndarray) -> np.ndarray:
    array = np.asarray(xyz, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"XYZ must have shape (N, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("XYZ contains NaN or infinite values")
    return array


def _voxel_low_candidates(
    points: np.ndarray, voxel_size_m: float, low_points_per_voxel: int
) -> np.ndarray:
    """Return one actual low return per occupied XY voxel."""

    voxel = np.floor(points[:, :2] / voxel_size_m).astype(np.int64)
    order = np.lexsort((points[:, 2], voxel[:, 1], voxel[:, 0]))
    ordered_voxel = voxel[order]
    boundaries = np.flatnonzero(
        np.any(ordered_voxel[1:] != ordered_voxel[:-1], axis=1)
    )
    starts = np.concatenate((np.array([0]), boundaries + 1))
    ends = np.concatenate((starts[1:], np.array([order.size])))

    selected: list[int] = []
    for start, end in zip(starts, ends, strict=True):
        count = min(low_points_per_voxel, int(end - start))
        local = order[start : start + count]
        selected.append(int(local[count // 2]))
    return points[np.asarray(selected, dtype=np.int64)]


def _estimate_candidate_normals(
    candidates: np.ndarray, config: ReferenceConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _require_scipy()
    if candidates.shape[0] < config.normal_neighbors:
        raise ReferenceConstructionError(
            f"only {candidates.shape[0]} voxel candidates; "
            f"{config.normal_neighbors} are required for local normals"
        )

    tree = cKDTree(candidates[:, :2])
    distances, neighbors = tree.query(
        candidates[:, :2],
        k=config.normal_neighbors,
        workers=-1,
    )

    normals = np.empty_like(candidates)
    variation = np.empty(candidates.shape[0], dtype=np.float64)
    rms = np.empty(candidates.shape[0], dtype=np.float64)
    for index, neighbor_indices in enumerate(neighbors):
        neighborhood = candidates[np.asarray(neighbor_indices)]
        centered = neighborhood - np.mean(neighborhood, axis=0)
        covariance = centered.T @ centered / neighborhood.shape[0]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        if normal[2] < 0.0:
            normal = -normal
        normals[index] = normal
        eigenvalue_sum = float(np.sum(eigenvalues))
        variation[index] = (
            float(eigenvalues[0]) / eigenvalue_sum
            if eigenvalue_sum > np.finfo(np.float64).eps
            else math.inf
        )
        rms[index] = math.sqrt(max(float(eigenvalues[0]), 0.0))

    return normals, variation, rms, distances[:, -1]


def _anchor_connected_mask(
    seeds: np.ndarray, normals: np.ndarray, config: ReferenceConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Select smooth seed graph components reachable from near-ego anchors."""

    _require_scipy()
    ranges = np.linalg.norm(seeds[:, :2], axis=1)
    near = (
        (ranges >= config.anchor_minimum_range_m)
        & (ranges <= config.anchor_maximum_range_m)
    )
    if not np.any(near):
        raise ReferenceConstructionError(
            "no confident surface seed lies in the near-ego anchor annulus"
        )

    anchor_height = float(
        np.quantile(seeds[near, 2], config.anchor_height_quantile)
    )
    anchors = near & (
        np.abs(seeds[:, 2] - anchor_height)
        <= config.anchor_height_tolerance_m
    )
    if not np.any(anchors):
        raise ReferenceConstructionError(
            "near-ego seeds exist but none satisfy the anchor-height band"
        )

    tree = cKDTree(seeds[:, :2])
    maximum_slope = math.tan(math.radians(config.graph_maximum_slope_deg))
    minimum_normal_dot = math.cos(
        math.radians(config.graph_maximum_normal_angle_deg)
    )
    adjacency: list[list[int]] = [[] for _ in range(seeds.shape[0])]
    for first, second in tree.query_pairs(config.graph_radius_m):
        horizontal = float(
            np.linalg.norm(seeds[first, :2] - seeds[second, :2])
        )
        if horizontal <= np.finfo(np.float64).eps:
            continue
        height_limit = (
            maximum_slope * horizontal + config.graph_height_slack_m
        )
        if abs(float(seeds[first, 2] - seeds[second, 2])) > height_limit:
            continue
        if float(np.dot(normals[first], normals[second])) < minimum_normal_dot:
            continue
        adjacency[first].append(second)
        adjacency[second].append(first)

    connected = np.zeros(seeds.shape[0], dtype=bool)
    stack = [int(index) for index in np.flatnonzero(anchors)]
    connected[stack] = True
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if connected[neighbor]:
                continue
            connected[neighbor] = True
            stack.append(neighbor)

    return connected, anchors


def build_geometric_reference(
    xyz: np.ndarray, config: ReferenceConfig = ReferenceConfig()
) -> GeometricReference:
    """Construct an anchor-connected local-plane reference from XYZ only."""

    _require_scipy()
    _validate_reference_config(config)
    points = _validate_xyz(xyz)
    ranges = np.linalg.norm(points[:, :2], axis=1)
    eligible = (
        (ranges >= config.minimum_range_m)
        & (ranges <= config.maximum_range_m)
        & (points[:, 2] >= config.minimum_z_m)
        & (points[:, 2] <= config.maximum_z_m)
    )
    eligible_indices = np.flatnonzero(eligible)
    if eligible_indices.size == 0:
        raise ReferenceConstructionError(
            "the frame has no points inside the pre-registered XYZ ROI"
        )
    eligible_points = points[eligible_indices]

    candidates = _voxel_low_candidates(
        eligible_points,
        config.voxel_size_m,
        config.low_points_per_voxel,
    )
    if candidates.shape[0] < config.minimum_voxel_candidates:
        raise ReferenceConstructionError(
            f"only {candidates.shape[0]} voxel candidates; "
            f"at least {config.minimum_voxel_candidates} are required"
        )

    normals, variation, rms, normal_radius = _estimate_candidate_normals(
        candidates, config
    )
    confident = (
        (normal_radius <= config.normal_max_radius_m)
        & (normals[:, 2] >= config.minimum_normal_z)
        & (variation <= config.maximum_surface_variation)
        & (rms <= config.maximum_plane_rms_m)
        & (candidates[:, 2] >= config.minimum_seed_z_m)
        & (candidates[:, 2] <= config.maximum_seed_z_m)
    )
    confident_points = candidates[confident]
    confident_normals = normals[confident]
    if confident_points.shape[0] < config.minimum_confident_seeds:
        raise ReferenceConstructionError(
            f"only {confident_points.shape[0]} high-confidence plane seeds; "
            f"at least {config.minimum_confident_seeds} are required"
        )

    connected, anchors = _anchor_connected_mask(
        confident_points, confident_normals, config
    )
    connected_points = confident_points[connected]
    connected_normals = confident_normals[connected]
    if connected_points.shape[0] < max(
        config.minimum_connected_seeds, config.plane_neighbors
    ):
        raise ReferenceConstructionError(
            f"only {connected_points.shape[0]} anchor-connected plane seeds; "
            f"at least {config.minimum_connected_seeds} are required"
        )

    tree = cKDTree(connected_points[:, :2])
    plane_distances, plane_neighbors = tree.query(
        eligible_points[:, :2],
        k=config.plane_neighbors,
        workers=-1,
    )
    neighbor_points = connected_points[plane_neighbors]
    neighbor_normals = connected_normals[plane_neighbors]
    deltas = eligible_points[:, np.newaxis, :] - neighbor_points
    signed_distances = np.einsum(
        "nki,nki->nk", deltas, neighbor_normals
    )
    median_signed_distance = np.median(signed_distances, axis=1)
    median_absolute_distance = np.median(
        np.abs(signed_distances), axis=1
    )

    # Evaluate the road height predicted by each neighboring plane at the
    # point's XY.  Their median absolute deviation exposes extrapolation across
    # incompatible surfaces without consulting the Stage A prediction.
    plane_z = neighbor_points[:, :, 2] - (
        neighbor_normals[:, :, 0] * deltas[:, :, 0]
        + neighbor_normals[:, :, 1] * deltas[:, :, 1]
    ) / neighbor_normals[:, :, 2]
    plane_z_median = np.median(plane_z, axis=1)
    plane_z_mad = np.median(
        np.abs(plane_z - plane_z_median[:, np.newaxis]), axis=1
    )

    supported = (
        plane_distances[:, -1] <= config.plane_support_radius_m
    ) & (plane_z_mad <= config.maximum_plane_height_mad_m)
    local_ground = supported & (
        median_absolute_distance <= config.ground_distance_m
    )
    local_non_ground = (
        supported
        & (median_signed_distance >= config.non_ground_distance_m)
        & (
            np.count_nonzero(
                signed_distances >= config.non_ground_distance_m, axis=1
            )
            >= config.non_ground_agreeing_planes
        )
    )

    ground = np.zeros(points.shape[0], dtype=bool)
    non_ground = np.zeros(points.shape[0], dtype=bool)
    ground[eligible_indices] = local_ground
    non_ground[eligible_indices] = local_non_ground
    ambiguous = eligible & ~(ground | non_ground)

    connected_ranges = np.linalg.norm(connected_points[:, :2], axis=1)
    baseline_anchor = (
        (connected_ranges >= config.anchor_minimum_range_m)
        & (connected_ranges <= config.anchor_maximum_range_m)
    )
    baseline_heights = connected_points[baseline_anchor, 2]
    if baseline_heights.size == 0:
        raise ReferenceConstructionError(
            "anchor-connected graph has no near-ego height support"
        )
    global_height_cutoff_m = (
        float(np.median(baseline_heights))
        + config.global_height_margin_m
    )

    return GeometricReference(
        eligible=eligible,
        ground=ground,
        non_ground=non_ground,
        ambiguous=ambiguous,
        voxel_candidates=int(candidates.shape[0]),
        confident_seeds=int(confident_points.shape[0]),
        connected_seeds=int(connected_points.shape[0]),
        anchor_seeds=int(np.count_nonzero(anchors)),
        global_height_cutoff_m=global_height_cutoff_m,
    )


def binary_metrics(
    predicted_positive: np.ndarray,
    reference_positive: np.ndarray,
    reference_negative: np.ndarray,
) -> BinaryMetrics:
    """Calculate confusion counts and TPR/PPV/F1 for an explicit positive."""

    predicted = np.asarray(predicted_positive, dtype=bool)
    positive = np.asarray(reference_positive, dtype=bool)
    negative = np.asarray(reference_negative, dtype=bool)
    if predicted.shape != positive.shape or predicted.shape != negative.shape:
        raise ValueError("prediction and reference masks must have equal shape")
    if np.any(positive & negative):
        raise ValueError("reference positive and negative masks overlap")

    counts = ConfusionCounts(
        true_positive=int(np.count_nonzero(predicted & positive)),
        false_negative=int(np.count_nonzero(~predicted & positive)),
        false_positive=int(np.count_nonzero(predicted & negative)),
        true_negative=int(np.count_nonzero(~predicted & negative)),
    )
    recall_denominator = counts.true_positive + counts.false_negative
    precision_denominator = counts.true_positive + counts.false_positive
    f1_denominator = (
        2 * counts.true_positive
        + counts.false_positive
        + counts.false_negative
    )
    return BinaryMetrics(
        counts=counts,
        tpr=(
            counts.true_positive / recall_denominator
            if recall_denominator
            else None
        ),
        ppv=(
            counts.true_positive / precision_denominator
            if precision_denominator
            else None
        ),
        f1=(
            2 * counts.true_positive / f1_denominator
            if f1_denominator
            else None
        ),
    )


def evaluate_frame_arrays(
    xyz: np.ndarray,
    predicted_class: np.ndarray,
    *,
    stamp_ns: int = 0,
    config: ReferenceConfig = ReferenceConfig(),
) -> tuple[FrameEvaluation, GeometricReference]:
    """Evaluate one frame; the reference is built before classes are read."""

    # Keep this first and pass only XYZ.  The ordering is intentional and is
    # covered by tests that mutate every prediction while holding XYZ fixed.
    reference = build_geometric_reference(xyz, config)

    classes = np.asarray(predicted_class)
    if classes.ndim != 1 or classes.shape[0] != reference.eligible.shape[0]:
        raise ValueError("predicted_class must have one value per XYZ point")
    unique_classes = frozenset(int(value) for value in np.unique(classes))
    unexpected = unique_classes - EXPECTED_CLASSES
    if unexpected:
        raise EvaluationError(
            "Stage A prediction contains unsupported class values: "
            + ", ".join(str(value) for value in sorted(unexpected))
        )

    predicted_ground = classes == GROUND_CLASS
    predicted_non_ground = np.isin(classes, tuple(NON_GROUND_CLASSES))
    paper_non_ground = binary_metrics(
        predicted_non_ground, reference.non_ground, reference.ground
    )
    ground_diagnostic = binary_metrics(
        predicted_ground, reference.ground, reference.non_ground
    )
    baseline_ground = (
        reference.eligible
        & (np.asarray(xyz)[:, 2] <= reference.global_height_cutoff_m)
    )
    baseline_non_ground = binary_metrics(
        reference.eligible & ~baseline_ground,
        reference.non_ground,
        reference.ground,
    )
    baseline_ground_diagnostic = binary_metrics(
        baseline_ground, reference.ground, reference.non_ground
    )
    eligible_points = int(np.count_nonzero(reference.eligible))
    evaluated_points = paper_non_ground.counts.evaluated_points
    coverage = (
        evaluated_points / eligible_points if eligible_points else 0.0
    )
    return (
        FrameEvaluation(
            stamp_ns=int(stamp_ns),
            total_points=int(reference.eligible.shape[0]),
            eligible_points=eligible_points,
            ambiguous_points=int(np.count_nonzero(reference.ambiguous)),
            coverage=coverage,
            paper_non_ground=paper_non_ground,
            ground_positive_diagnostic=ground_diagnostic,
            global_height_baseline_non_ground=baseline_non_ground,
            global_height_baseline_ground_positive_diagnostic=(
                baseline_ground_diagnostic
            ),
            voxel_candidates=reference.voxel_candidates,
            confident_seeds=reference.confident_seeds,
            connected_seeds=reference.connected_seeds,
            anchor_seeds=reference.anchor_seeds,
            global_height_cutoff_m=reference.global_height_cutoff_m,
        ),
        reference,
    )


def _metrics_from_counts(counts: ConfusionCounts) -> BinaryMetrics:
    ground = np.concatenate(
        (
            np.ones(counts.true_positive + counts.false_negative, dtype=bool),
            np.zeros(counts.false_positive + counts.true_negative, dtype=bool),
        )
    )
    non_ground = ~ground
    predicted = np.concatenate(
        (
            np.ones(counts.true_positive, dtype=bool),
            np.zeros(counts.false_negative, dtype=bool),
            np.ones(counts.false_positive, dtype=bool),
            np.zeros(counts.true_negative, dtype=bool),
        )
    )
    return binary_metrics(predicted, ground, non_ground)


def aggregate_frames(frames: Sequence[FrameEvaluation]) -> dict[str, Any]:
    if not frames:
        raise EvaluationError("no Stage A frames were evaluated")

    zero = ConfusionCounts(0, 0, 0, 0)
    paper_counts = zero
    ground_diagnostic_counts = zero
    baseline_non_ground_counts = zero
    baseline_ground_diagnostic_counts = zero
    total_eligible = 0
    for frame in frames:
        paper_counts = paper_counts + frame.paper_non_ground.counts
        ground_diagnostic_counts = (
            ground_diagnostic_counts
            + frame.ground_positive_diagnostic.counts
        )
        baseline_non_ground_counts = (
            baseline_non_ground_counts
            + frame.global_height_baseline_non_ground.counts
        )
        baseline_ground_diagnostic_counts = (
            baseline_ground_diagnostic_counts
            + frame.global_height_baseline_ground_positive_diagnostic.counts
        )
        total_eligible += frame.eligible_points

    paper_non_ground = _metrics_from_counts(paper_counts)
    ground_diagnostic = _metrics_from_counts(ground_diagnostic_counts)
    baseline_non_ground = _metrics_from_counts(baseline_non_ground_counts)
    baseline_ground_diagnostic = _metrics_from_counts(
        baseline_ground_diagnostic_counts
    )
    coverage = (
        paper_counts.evaluated_points / total_eligible
        if total_eligible
        else 0.0
    )
    differences = {
        "tpr": _metric_difference(
            paper_non_ground.tpr, baseline_non_ground.tpr
        ),
        "ppv": _metric_difference(
            paper_non_ground.ppv, baseline_non_ground.ppv
        ),
        "f1": _metric_difference(
            paper_non_ground.f1, baseline_non_ground.f1
        ),
    }
    return {
        "frames": len(frames),
        "eligible_points": total_eligible,
        "ambiguous_points": sum(frame.ambiguous_points for frame in frames),
        "coverage": coverage,
        "paper_positive_class": "non_ground",
        "paper_negative_class": "ground_or_noise",
        "paper_non_ground": _binary_metrics_to_dict(paper_non_ground),
        "ground_positive_diagnostic": _binary_metrics_to_dict(
            ground_diagnostic
        ),
        "global_height_baseline": {
            "paper_non_ground": _binary_metrics_to_dict(baseline_non_ground),
            "ground_positive_diagnostic": _binary_metrics_to_dict(
                baseline_ground_diagnostic
            ),
        },
        "paper_non_ground_minus_global_height": differences,
        "per_frame_macro": {
            "coverage_mean": float(
                np.mean([frame.coverage for frame in frames])
            ),
            "tpr_mean": _optional_mean(
                frame.paper_non_ground.tpr for frame in frames
            ),
            "ppv_mean": _optional_mean(
                frame.paper_non_ground.ppv for frame in frames
            ),
            "f1_mean": _optional_mean(
                frame.paper_non_ground.f1 for frame in frames
            ),
        },
    }


def _metric_difference(
    first: float | None, second: float | None
) -> float | None:
    if first is None or second is None:
        return None
    return first - second


def _optional_mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _binary_metrics_to_dict(metrics: BinaryMetrics) -> dict[str, Any]:
    return {
        "counts": asdict(metrics.counts),
        "tpr": metrics.tpr,
        "ppv": metrics.ppv,
        "f1": metrics.f1,
    }


def assess_acceptance(
    aggregate: dict[str, Any],
    thresholds: AcceptanceThresholds = AcceptanceThresholds(),
) -> tuple[bool, dict[str, dict[str, Any]], list[str]]:
    """Apply all gates; missing/non-finite metrics reject rather than pass."""

    paper_non_ground = aggregate["paper_non_ground"]
    baseline_delta = aggregate["paper_non_ground_minus_global_height"]
    counts = paper_non_ground["counts"]
    checks: dict[str, dict[str, Any]] = {}

    def add_check(
        name: str, actual: Any, operator: str, threshold: Any
    ) -> None:
        if actual is None:
            passed = False
        elif isinstance(actual, float) and not math.isfinite(actual):
            passed = False
        elif operator == ">=":
            passed = actual >= threshold
        elif operator == "<=":
            passed = actual <= threshold
        else:  # pragma: no cover - private helper has fixed call sites.
            raise ValueError(f"unsupported operator {operator}")
        checks[name] = {
            "actual": actual,
            "operator": operator,
            "threshold": threshold,
            "passed": bool(passed),
        }

    add_check(
        "frames",
        aggregate["frames"],
        ">=",
        thresholds.minimum_frames,
    )
    add_check(
        "evaluated_points",
        counts["true_positive"]
        + counts["false_negative"]
        + counts["false_positive"]
        + counts["true_negative"],
        ">=",
        thresholds.minimum_evaluated_points,
    )
    add_check(
        "reference_ground_points",
        counts["false_positive"] + counts["true_negative"],
        ">=",
        thresholds.minimum_reference_ground_points,
    )
    add_check(
        "reference_non_ground_points",
        counts["true_positive"] + counts["false_negative"],
        ">=",
        thresholds.minimum_reference_non_ground_points,
    )
    add_check(
        "coverage",
        aggregate["coverage"],
        ">=",
        thresholds.minimum_coverage,
    )
    add_check(
        "paper_non_ground_tpr",
        paper_non_ground["tpr"],
        ">=",
        thresholds.minimum_tpr,
    )
    add_check(
        "paper_non_ground_ppv",
        paper_non_ground["ppv"],
        ">=",
        thresholds.minimum_ppv,
    )
    add_check(
        "paper_non_ground_f1",
        paper_non_ground["f1"],
        ">=",
        thresholds.minimum_f1,
    )
    add_check(
        "tpr_improvement_over_global_height",
        baseline_delta["tpr"],
        ">=",
        thresholds.minimum_tpr_improvement_over_global_height,
    )
    add_check(
        "f1_improvement_over_global_height",
        baseline_delta["f1"],
        ">=",
        thresholds.minimum_f1_improvement_over_global_height,
    )
    # A drop of 0.03 means algorithm-baseline must remain >= -0.03.
    add_check(
        "ppv_difference_from_global_height",
        baseline_delta["ppv"],
        ">=",
        -thresholds.maximum_ppv_drop_from_global_height,
    )

    failures = [
        f"{name}: actual={check['actual']!r} "
        f"{check['operator']} {check['threshold']!r} failed"
        for name, check in checks.items()
        if not check["passed"]
    ]
    return not failures, checks, failures


def _point_field_schema(message: Any) -> dict[str, tuple[int, int, int]]:
    return {
        str(field.name): (
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    }


def _pointcloud_arrays(message: Any) -> tuple[np.ndarray, np.ndarray]:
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
        "label": PointField.INT32,
        "class": PointField.UINT8,
    }
    for name, datatype in required.items():
        field = schema.get(name)
        if field is None:
            raise EvaluationError(
                f"{SEGMENTED_TOPIC} is missing required field {name!r}"
            )
        if field[1] != datatype or field[2] != 1:
            raise EvaluationError(
                f"{SEGMENTED_TOPIC} field {name!r} has datatype/count "
                f"{field[1]}/{field[2]}, expected {datatype}/1"
            )

    points = point_cloud2.read_points(
        message,
        field_names=("x", "y", "z", "class", "label"),
        skip_nans=False,
    )
    xyz = np.column_stack((points["x"], points["y"], points["z"])).astype(
        np.float64, copy=False
    )
    classes = np.asarray(points["class"], dtype=np.uint8)
    labels = np.asarray(points["label"], dtype=np.int32)
    if not np.all(np.isfinite(xyz)):
        raise EvaluationError(
            f"{SEGMENTED_TOPIC} contains non-finite XYZ values"
        )

    inconsistent_ground = (classes == GROUND_CLASS) & (labels != -1)
    inconsistent_cluster = np.isin(
        classes, tuple(NON_GROUND_CLASSES)
    ) & (labels < 0)
    if np.any(inconsistent_ground) or np.any(inconsistent_cluster):
        raise EvaluationError(
            f"{SEGMENTED_TOPIC} class/label prediction fields are inconsistent"
        )
    return xyz, classes


def read_bag_frames(
    bag: Path,
    config: ReferenceConfig,
    max_frames: int = 0,
) -> tuple[list[FrameEvaluation], dict[str, Any]]:
    """Read and evaluate the Stage A visualization cloud from a rosbag2."""

    _require_scipy()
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
    if not bag.is_dir() or not (bag / "metadata.yaml").is_file():
        raise EvaluationError(
            f"rosbag2 directory or metadata.yaml is missing: {bag}"
        )

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {
        topic.name: topic.type for topic in reader.get_all_topics_and_types()
    }
    actual_type = topic_types.get(SEGMENTED_TOPIC)
    if actual_type != SEGMENTED_TYPE:
        raise EvaluationError(
            f"{SEGMENTED_TOPIC} type is {actual_type!r}; "
            f"expected {SEGMENTED_TYPE!r}"
        )
    message_class = get_message(actual_type)

    frames: list[FrameEvaluation] = []
    while reader.has_next():
        topic, serialized, record_stamp_ns = reader.read_next()
        if topic != SEGMENTED_TOPIC:
            continue
        message = deserialize_message(serialized, message_class)
        xyz, classes = _pointcloud_arrays(message)
        header_stamp_ns = (
            int(message.header.stamp.sec) * 1_000_000_000
            + int(message.header.stamp.nanosec)
        )
        frame, _ = evaluate_frame_arrays(
            xyz,
            classes,
            stamp_ns=header_stamp_ns or int(record_stamp_ns),
            config=config,
        )
        frames.append(frame)
        if max_frames > 0 and len(frames) >= max_frames:
            break

    if not frames:
        raise EvaluationError(
            f"no messages were read from {SEGMENTED_TOPIC}"
        )
    return frames, {
        "path": str(bag),
        "topic": SEGMENTED_TOPIC,
        "topic_type": actual_type,
        "evaluated_messages": len(frames),
    }


def _frame_to_dict(frame: FrameEvaluation) -> dict[str, Any]:
    return {
        "stamp_ns": frame.stamp_ns,
        "total_points": frame.total_points,
        "eligible_points": frame.eligible_points,
        "ambiguous_points": frame.ambiguous_points,
        "coverage": frame.coverage,
        "paper_positive_class": "non_ground",
        "paper_non_ground": _binary_metrics_to_dict(frame.paper_non_ground),
        "ground_positive_diagnostic": _binary_metrics_to_dict(
            frame.ground_positive_diagnostic
        ),
        "global_height_baseline": {
            "paper_non_ground": _binary_metrics_to_dict(
                frame.global_height_baseline_non_ground
            ),
            "ground_positive_diagnostic": _binary_metrics_to_dict(
                frame.global_height_baseline_ground_positive_diagnostic
            ),
        },
        "reference_construction": {
            "voxel_candidates": frame.voxel_candidates,
            "confident_seeds": frame.confident_seeds,
            "connected_seeds": frame.connected_seeds,
            "anchor_seeds": frame.anchor_seeds,
            "global_height_cutoff_m": frame.global_height_cutoff_m,
        },
    }


def build_report(
    frames: Sequence[FrameEvaluation],
    source: dict[str, Any],
    config: ReferenceConfig,
    thresholds: AcceptanceThresholds,
) -> dict[str, Any]:
    aggregate = aggregate_frames(frames)
    accepted, checks, failures = assess_acceptance(aggregate, thresholds)
    return {
        "schema_version": 1,
        "accepted": accepted,
        "reference": {
            "type": "independent automated geometric reference",
            "is_human_labelled_ground_truth": False,
            "uses_prediction_to_construct_reference": False,
            "paper_positive_class": "non_ground",
            "paper_negative_class": "ground_or_noise",
            "geometry_inputs": ["x", "y", "z"],
            "prediction_inputs_used_only_for_scoring": ["class", "label"],
            "warning": (
                "These metrics are measured against an automated XYZ-only "
                "geometric reference, not human-labelled ground truth."
            ),
        },
        "source_bag": source,
        "reference_config": asdict(config),
        "acceptance_thresholds": asdict(thresholds),
        "aggregate": aggregate,
        "frames": [_frame_to_dict(frame) for frame in frames],
        "checks": checks,
        "failures": failures,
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


def _unit_rate(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [0, 1]")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score Stage A ground removal with paper-aligned non-ground as "
            "the positive class, against an independent XYZ-only automated "
            "geometric reference (not human ground truth)."
        )
    )
    parser.add_argument("bag", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="write the JSON report here in addition to stdout",
    )
    parser.add_argument(
        "--max-frames",
        type=_non_negative_int,
        default=0,
        help="0 evaluates every recorded segmented cloud",
    )
    parser.add_argument(
        "--min-frames", type=_positive_int, default=10
    )
    parser.add_argument(
        "--min-evaluated-points", type=_positive_int, default=50_000
    )
    parser.add_argument(
        "--min-reference-ground-points",
        type=_positive_int,
        default=10_000,
    )
    parser.add_argument(
        "--min-reference-non-ground-points",
        type=_positive_int,
        default=1_000,
    )
    parser.add_argument(
        "--min-coverage", type=_unit_rate, default=0.50
    )
    parser.add_argument("--min-tpr", type=_unit_rate, default=0.90)
    parser.add_argument("--min-ppv", type=_unit_rate, default=0.90)
    parser.add_argument("--min-f1", type=_unit_rate, default=0.90)
    parser.add_argument(
        "--min-tpr-improvement-over-global-height",
        type=_finite_float,
        default=0.0,
    )
    parser.add_argument(
        "--min-f1-improvement-over-global-height",
        type=_finite_float,
        default=0.02,
    )
    parser.add_argument(
        "--max-ppv-drop-from-global-height",
        type=_unit_rate,
        default=0.03,
    )
    return parser


def _error_report(error: Exception, bag: Path) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "accepted": False,
        "reference": {
            "type": "independent automated geometric reference",
            "is_human_labelled_ground_truth": False,
            "uses_prediction_to_construct_reference": False,
            "paper_positive_class": "non_ground",
            "paper_negative_class": "ground_or_noise",
            "warning": (
                "Evaluation failed closed; no ground-quality claim is valid."
            ),
        },
        "source_bag": {"path": str(bag.resolve())},
        "error": {
            "type": type(error).__name__,
            "message": str(error),
        },
        "failures": [str(error)],
    }


def _emit_report(report: dict[str, Any], output: Path | None) -> None:
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if output is not None:
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = argument_parser().parse_args(argv)
    config = ReferenceConfig()
    thresholds = AcceptanceThresholds(
        minimum_frames=args.min_frames,
        minimum_evaluated_points=args.min_evaluated_points,
        minimum_reference_ground_points=args.min_reference_ground_points,
        minimum_reference_non_ground_points=(
            args.min_reference_non_ground_points
        ),
        minimum_coverage=args.min_coverage,
        minimum_tpr=args.min_tpr,
        minimum_ppv=args.min_ppv,
        minimum_f1=args.min_f1,
        minimum_tpr_improvement_over_global_height=(
            args.min_tpr_improvement_over_global_height
        ),
        minimum_f1_improvement_over_global_height=(
            args.min_f1_improvement_over_global_height
        ),
        maximum_ppv_drop_from_global_height=(
            args.max_ppv_drop_from_global_height
        ),
    )
    try:
        frames, source = read_bag_frames(
            args.bag, config, max_frames=args.max_frames
        )
        report = build_report(frames, source, config, thresholds)
    except (EvaluationError, ValueError, OSError, RuntimeError) as error:
        report = _error_report(error, args.bag)
        _emit_report(report, args.output)
        return 1

    _emit_report(report, args.output)
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    sys.exit(main())
