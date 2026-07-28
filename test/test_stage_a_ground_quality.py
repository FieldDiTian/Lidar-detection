from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "evaluate_stage_a_ground_quality.py"
)
SPEC = importlib.util.spec_from_file_location("stage_a_ground_quality", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
quality = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = quality
SPEC.loader.exec_module(quality)


def synthetic_track_frame() -> tuple[np.ndarray, np.ndarray]:
    """Banked road plus two raised obstacle patches, with no prediction noise."""

    x, y = np.meshgrid(
        np.arange(2.0, 24.01, 0.25),
        np.arange(-5.0, 5.01, 0.25),
        indexing="xy",
    )
    road_z = -0.35 + 0.006 * x + 0.025 * y
    road = np.column_stack((x.ravel(), y.ravel(), road_z.ravel()))

    obstacle_parts: list[np.ndarray] = []
    for center_x, center_y in ((10.5, -1.5), (17.0, 2.0)):
        ox, oy, oz = np.meshgrid(
            np.arange(center_x - 0.75, center_x + 0.76, 0.25),
            np.arange(center_y - 0.5, center_y + 0.51, 0.25),
            np.arange(0.45, 1.46, 0.25),
            indexing="ij",
        )
        base = -0.35 + 0.006 * ox + 0.025 * oy
        obstacle_parts.append(
            np.column_stack(
                (ox.ravel(), oy.ravel(), (base + oz).ravel())
            )
        )

    xyz = np.vstack((road, *obstacle_parts)).astype(np.float64)
    predicted_class = np.concatenate(
        (
            np.full(road.shape[0], quality.GROUND_CLASS, dtype=np.uint8),
            np.full(
                sum(part.shape[0] for part in obstacle_parts),
                2,
                dtype=np.uint8,
            ),
        )
    )
    return xyz, predicted_class


def permissive_thresholds(**changes: object) -> quality.AcceptanceThresholds:
    values = {
        "minimum_frames": 1,
        "minimum_evaluated_points": 1,
        "minimum_reference_ground_points": 1,
        "minimum_reference_non_ground_points": 1,
        "minimum_coverage": 0.0,
        "minimum_tpr": 0.0,
        "minimum_ppv": 0.0,
        "minimum_f1": 0.0,
        "minimum_tpr_improvement_over_global_height": -1.0,
        "minimum_f1_improvement_over_global_height": -1.0,
        "maximum_ppv_drop_from_global_height": 1.0,
    }
    values.update(changes)
    return quality.AcceptanceThresholds(**values)


def test_reference_is_independent_of_all_prediction_values() -> None:
    xyz, correct = synthetic_track_frame()

    first, first_reference = quality.evaluate_frame_arrays(xyz, correct)
    inverted = np.where(
        correct == quality.GROUND_CLASS, 2, quality.GROUND_CLASS
    ).astype(np.uint8)
    second, second_reference = quality.evaluate_frame_arrays(xyz, inverted)

    assert np.array_equal(first_reference.eligible, second_reference.eligible)
    assert np.array_equal(first_reference.ground, second_reference.ground)
    assert np.array_equal(
        first_reference.non_ground, second_reference.non_ground
    )
    assert np.array_equal(
        first_reference.ambiguous, second_reference.ambiguous
    )
    assert first_reference.connected_seeds == second_reference.connected_seeds
    assert first.paper_non_ground.f1 > second.paper_non_ground.f1


def test_binary_metrics_use_explicit_positive_class() -> None:
    predicted_positive = np.array([True, False, True, False])
    reference_positive = np.array([True, True, False, False])
    reference_negative = ~reference_positive

    metrics = quality.binary_metrics(
        predicted_positive, reference_positive, reference_negative
    )

    assert metrics.counts == quality.ConfusionCounts(1, 1, 1, 1)
    assert metrics.tpr == pytest.approx(0.5)
    assert metrics.ppv == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(0.5)


def test_synthetic_reference_has_both_classes_and_reports_coverage() -> None:
    xyz, predicted_class = synthetic_track_frame()

    frame, reference = quality.evaluate_frame_arrays(xyz, predicted_class)

    assert np.count_nonzero(reference.ground) > 1_000
    assert np.count_nonzero(reference.non_ground) > 25
    assert reference.anchor_seeds > 0
    assert reference.connected_seeds >= reference.anchor_seeds
    assert 0.50 <= frame.coverage <= 1.0
    assert frame.paper_non_ground.tpr is not None
    assert frame.paper_non_ground.ppv is not None
    assert frame.paper_non_ground.f1 is not None
    assert frame.paper_non_ground.f1 > 0.95


def test_frame_paper_metrics_use_non_ground_as_positive() -> None:
    xyz, _ = synthetic_track_frame()
    all_ground = np.full(xyz.shape[0], quality.GROUND_CLASS, dtype=np.uint8)

    frame, reference = quality.evaluate_frame_arrays(xyz, all_ground)

    reference_ground = int(np.count_nonzero(reference.ground))
    reference_non_ground = int(np.count_nonzero(reference.non_ground))
    counts = frame.paper_non_ground.counts
    assert counts.true_positive == 0
    assert counts.false_negative == reference_non_ground
    assert counts.false_positive == 0
    assert counts.true_negative == reference_ground
    assert frame.paper_non_ground.tpr == 0.0


def test_reference_construction_fails_closed_without_surface_support() -> None:
    xyz = np.column_stack(
        (
            np.linspace(2.0, 4.0, 10),
            np.zeros(10),
            np.zeros(10),
        )
    )

    with pytest.raises(
        quality.ReferenceConstructionError,
        match="voxel candidates|local normals",
    ):
        quality.build_geometric_reference(xyz)


def test_missing_scipy_has_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(quality, "cKDTree", None)
    monkeypatch.setattr(
        quality,
        "_SCIPY_IMPORT_ERROR",
        ImportError("test import failure"),
    )

    with pytest.raises(
        quality.EvaluationError,
        match=r"SciPy is required.*scipy\.spatial\.cKDTree",
    ):
        quality.build_geometric_reference(np.zeros((100, 3)))


def test_acceptance_rejects_missing_metric_and_strict_threshold() -> None:
    counts = quality.ConfusionCounts(
        true_positive=90,
        false_negative=10,
        false_positive=10,
        true_negative=90,
    )
    metrics = quality._binary_metrics_to_dict(
        quality._metrics_from_counts(counts)
    )
    aggregate = {
        "frames": 1,
        "coverage": 0.8,
        "paper_non_ground": metrics,
        "global_height_baseline": {"paper_non_ground": metrics},
        "paper_non_ground_minus_global_height": {
            "tpr": 0.0,
            "ppv": None,
            "f1": 0.0,
        },
    }

    accepted, checks, failures = quality.assess_acceptance(
        aggregate,
        permissive_thresholds(
            minimum_f1=0.95,
            minimum_f1_improvement_over_global_height=0.01,
        ),
    )

    assert not accepted
    assert not checks["paper_non_ground_f1"]["passed"]
    assert not checks["f1_improvement_over_global_height"]["passed"]
    assert not checks["ppv_difference_from_global_height"]["passed"]
    assert failures


def test_acceptance_reference_counts_follow_non_ground_positive_orientation() -> None:
    # Paper-positive non-ground: 7 TP + 3 FN = 10 non-ground references.
    # Paper-negative ground/noise: 20 FP + 70 TN = 90 ground references.
    metrics = quality._binary_metrics_to_dict(
        quality._metrics_from_counts(quality.ConfusionCounts(7, 3, 20, 70))
    )
    aggregate = {
        "frames": 1,
        "coverage": 1.0,
        "paper_non_ground": metrics,
        "paper_non_ground_minus_global_height": {
            "tpr": 0.0,
            "ppv": 0.0,
            "f1": 0.0,
        },
    }

    _, checks, _ = quality.assess_acceptance(
        aggregate, permissive_thresholds()
    )

    assert checks["reference_non_ground_points"]["actual"] == 10
    assert checks["reference_ground_points"]["actual"] == 90


def test_default_gate_rejects_single_frame_even_when_geometry_is_good() -> None:
    xyz, predicted_class = synthetic_track_frame()
    frame, _ = quality.evaluate_frame_arrays(xyz, predicted_class)
    aggregate = quality.aggregate_frames([frame])

    accepted, checks, _ = quality.assess_acceptance(aggregate)

    assert not accepted
    assert checks["frames"]["actual"] == 1
    assert checks["frames"]["threshold"] == 10
    assert not checks["frames"]["passed"]
