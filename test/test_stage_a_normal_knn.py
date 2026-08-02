from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "evaluate_stage_a_normal_knn.py"
)
SPEC = importlib.util.spec_from_file_location(
    "stage_a_normal_knn", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
normal_knn = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = normal_knn
SPEC.loader.exec_module(normal_knn)


def synthetic_floor_and_wall() -> tuple[np.ndarray, int]:
    """Return separated, exactly planar ground and non-ground surfaces."""

    axis = np.linspace(-2.0, 2.0, 17)
    floor_x, floor_y = np.meshgrid(axis, axis, indexing="xy")
    floor = np.column_stack(
        (
            floor_x.ravel(),
            floor_y.ravel(),
            (0.05 * floor_x).ravel(),
        )
    )

    wall_y, wall_z = np.meshgrid(axis, axis, indexing="xy")
    wall = np.column_stack(
        (
            np.full(wall_y.size, 8.0),
            wall_y.ravel(),
            wall_z.ravel(),
        )
    )
    return np.vstack((floor, wall)), floor.shape[0]


def reference_config(**updates: object) -> normal_knn.ReferenceConfig:
    base = normal_knn.ReferenceConfig(
        minimum_geometry_range_m=0.0,
        maximum_geometry_range_m=20.0,
        normal_neighbors=9,
        normal_max_radius_m=0.8,
        maximum_surface_variation=0.02,
        minimum_middle_eigenvalue_ratio=0.01,
        ground_minimum_abs_normal_z=0.95,
        ground_maximum_abs_normal_xy_component=0.30,
        non_ground_maximum_abs_normal_z=0.30,
        non_ground_minimum_abs_normal_xy_component=0.90,
        knn_neighbors=5,
        knn_minimum_neighbors=3,
        knn_max_radius_m=1.0,
        knn_minimum_vote_fraction=0.60,
        query_batch_size=100,
        query_workers=1,
        range_edges_m=(0.0, 5.0, 10.0),
    )
    return replace(base, **updates)


def test_pca_plane_normals_recover_floor_and_wall_orientation() -> None:
    xyz, floor_points = synthetic_floor_and_wall()

    estimates = normal_knn.estimate_pca_normals(
        xyz,
        neighbors=9,
        maximum_radius_m=0.8,
        batch_size=73,
        workers=1,
    )

    assert np.all(estimates.valid)
    assert np.median(np.abs(estimates.normals[:floor_points, 2])) > 0.99
    assert np.median(np.abs(estimates.normals[floor_points:, 0])) > 0.99
    assert np.max(estimates.surface_variation) < 1.0e-12
    assert np.min(estimates.middle_eigenvalue_ratio) > 0.01


def test_reference_labels_vertical_normal_ground_and_wall_non_ground() -> None:
    xyz, floor_points = synthetic_floor_and_wall()

    reference = normal_knn.build_normal_knn_reference(
        xyz, reference_config()
    )

    assert np.all(
        reference.labels[:floor_points] == normal_knn.REFERENCE_GROUND
    )
    assert np.all(
        reference.labels[floor_points:]
        == normal_knn.REFERENCE_NON_GROUND
    )
    assert reference.normal_ground_points == floor_points
    assert reference.normal_non_ground_points == xyz.shape[0] - floor_points
    assert reference.ambiguous_before_knn == 0
    assert reference.unresolved_points == 0


def test_knn_resolves_supported_ambiguity_and_leaves_far_point_unknown() -> None:
    xyz = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.10, 0.00, 0.00],
            [0.00, 0.10, 0.00],
            [5.00, 0.00, 0.00],
            [5.10, 0.00, 0.00],
            [5.00, 0.10, 0.00],
            [0.04, 0.04, 0.00],
            [5.04, 0.04, 0.00],
            [20.0, 0.00, 0.00],
        ],
        dtype=np.float64,
    )
    labels = np.array(
        [
            normal_knn.REFERENCE_GROUND,
            normal_knn.REFERENCE_GROUND,
            normal_knn.REFERENCE_GROUND,
            normal_knn.REFERENCE_NON_GROUND,
            normal_knn.REFERENCE_NON_GROUND,
            normal_knn.REFERENCE_NON_GROUND,
            normal_knn.REFERENCE_UNKNOWN,
            normal_knn.REFERENCE_UNKNOWN,
            normal_knn.REFERENCE_UNKNOWN,
        ],
        dtype=np.uint8,
    )
    ambiguous = labels == normal_knn.REFERENCE_UNKNOWN

    result = normal_knn.resolve_ambiguous_with_knn(
        xyz,
        labels,
        ambiguous,
        neighbors=3,
        minimum_neighbors=3,
        maximum_radius_m=0.25,
        minimum_vote_fraction=2.0 / 3.0,
        batch_size=2,
        workers=1,
    )

    assert result.labels[6] == normal_knn.REFERENCE_GROUND
    assert result.labels[7] == normal_knn.REFERENCE_NON_GROUND
    assert result.labels[8] == normal_knn.REFERENCE_UNKNOWN
    assert result.ground_points == 1
    assert result.non_ground_points == 1
    assert result.unresolved_points == 1


def test_reference_is_independent_of_prediction_values() -> None:
    xyz, floor_points = synthetic_floor_and_wall()
    correct = np.concatenate(
        (
            np.full(
                floor_points,
                normal_knn.PREDICTION_GROUND,
                dtype=np.uint8,
            ),
            np.full(
                xyz.shape[0] - floor_points,
                min(normal_knn.PREDICTION_NON_GROUND),
                dtype=np.uint8,
            ),
        )
    )
    inverted = np.where(
        correct == normal_knn.PREDICTION_GROUND,
        min(normal_knn.PREDICTION_NON_GROUND),
        normal_knn.PREDICTION_GROUND,
    ).astype(np.uint8)
    sensors = np.concatenate(
        (
            np.zeros(floor_points, dtype=np.uint16),
            np.ones(xyz.shape[0] - floor_points, dtype=np.uint16),
        )
    )
    ranges = np.linalg.norm(xyz, axis=1)

    first_frame, first_reference = normal_knn.evaluate_frame_arrays(
        xyz, correct, sensors, ranges, config=reference_config()
    )
    second_frame, second_reference = normal_knn.evaluate_frame_arrays(
        xyz, inverted, sensors, ranges, config=reference_config()
    )

    assert np.array_equal(first_reference.eligible, second_reference.eligible)
    assert np.array_equal(
        first_reference.normal_labels, second_reference.normal_labels
    )
    assert np.array_equal(first_reference.labels, second_reference.labels)
    assert normal_knn.score_to_dict(first_frame.overall)["f1"] == 1.0
    assert normal_knn.score_to_dict(second_frame.overall)["f1"] == 0.0


def test_score_reports_coverage_and_non_ground_positive_metrics() -> None:
    labels = np.array(
        [
            normal_knn.REFERENCE_NON_GROUND,
            normal_knn.REFERENCE_NON_GROUND,
            normal_knn.REFERENCE_GROUND,
            normal_knn.REFERENCE_GROUND,
            normal_knn.REFERENCE_UNKNOWN,
        ],
        dtype=np.uint8,
    )
    reference = normal_knn.GeometricReference(
        eligible=np.ones(5, dtype=bool),
        normal_labels=labels.copy(),
        labels=labels,
        finite_points=5,
        eligible_points=5,
        normal_supported_points=4,
        normal_ground_points=2,
        normal_non_ground_points=2,
        ambiguous_before_knn=1,
        knn_ground_points=0,
        knn_non_ground_points=0,
        unresolved_points=1,
    )
    predictions = np.array([2, 1, 2, 1, 2], dtype=np.uint8)

    result = normal_knn.score_to_dict(
        normal_knn.score_reference(reference, predictions)
    )

    assert result["coverage"] == pytest.approx(0.8)
    assert result["confusion"] == {
        "true_positive": 1,
        "false_negative": 1,
        "false_positive": 1,
        "true_negative": 1,
    }
    assert result["tpr"] == pytest.approx(0.5)
    assert result["ppv"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_report_contains_sensor_range_strata_and_all_parameters() -> None:
    xyz, floor_points = synthetic_floor_and_wall()
    predictions = np.concatenate(
        (
            np.full(floor_points, 1, dtype=np.uint8),
            np.full(xyz.shape[0] - floor_points, 2, dtype=np.uint8),
        )
    )
    sensors = np.concatenate(
        (
            np.zeros(floor_points, dtype=np.uint16),
            np.ones(xyz.shape[0] - floor_points, dtype=np.uint16),
        )
    )
    ranges = np.linalg.norm(xyz, axis=1)
    config = reference_config()
    frame, _ = normal_knn.evaluate_frame_arrays(
        xyz,
        predictions,
        sensors,
        ranges,
        stamp_ns=123,
        config=config,
    )

    report = normal_knn.build_report(
        [frame],
        {
            "path": "/tmp/deterministic.mcap",
            "topic": normal_knn.DEFAULT_TOPIC,
        },
        config,
    )

    assert report["method"]["uses_prediction_to_construct_reference"] is False
    assert report["method"]["reference_construction_inputs"] == [
        "x",
        "y",
        "z",
    ]
    assert report["method"]["ignored_prediction_fields"] == ["label"]
    assert set(report["aggregate"]["by_sensor"]) == {"0", "1"}
    range_scores = report["aggregate"]["by_source_range_m"]
    assert set(range_scores) == {
        "[0,5)",
        "[5,10)",
        "[10,inf)",
        "invalid",
    }
    assert (
        sum(score["eligible_points"] for score in range_scores.values())
        == xyz.shape[0]
    )
    crossed = report["aggregate"]["by_sensor_and_source_range_m"]
    assert set(crossed) == {"0", "1"}
    assert set(crossed["0"]) == set(range_scores)
    assert sum(
        score["eligible_points"] for score in crossed["0"].values()
    ) == floor_points
    assert sum(
        score["eligible_points"] for score in crossed["1"].values()
    ) == xyz.shape[0] - floor_points
    assert report["parameters"] == {
        **normal_knn.asdict(config),
    }
    assert report["aggregate"]["overall"]["f1"] == 1.0
    assert report["frames"][0]["stamp_ns"] == 123
    assert set(report["frames"][0]["by_sensor"]) == {"0", "1"}
    assert (
        report["frames"][0]["by_sensor"]["0"]["eligible_points"]
        == floor_points
    )
    assert (
        report["frames"][0]["by_sensor"]["1"]["eligible_points"]
        == xyz.shape[0] - floor_points
    )


def test_sparse_points_remain_unresolved_instead_of_becoming_fake_planes() -> None:
    xyz = np.array(
        [[float(index), 0.0, 0.0] for index in range(8)],
        dtype=np.float64,
    )
    config = reference_config(
        maximum_geometry_range_m=50.0,
        normal_neighbors=9,
        normal_max_radius_m=0.1,
    )

    reference = normal_knn.build_normal_knn_reference(xyz, config)

    assert reference.normal_supported_points == 0
    assert reference.unresolved_points == xyz.shape[0]
    score = normal_knn.score_to_dict(
        normal_knn.score_reference(
            reference, np.ones(xyz.shape[0], dtype=np.uint8)
        )
    )
    assert score["coverage"] == 0.0
    assert score["tpr"] is None
    assert score["ppv"] is None
    assert score["f1"] is None
