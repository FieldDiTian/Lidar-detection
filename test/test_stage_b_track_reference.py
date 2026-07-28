import importlib.util
from pathlib import Path
import struct

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_stage_b_track_reference.py"
SPEC = importlib.util.spec_from_file_location(
    "audit_stage_b_track_reference", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class ZeroDistanceTree:
    def query(self, points, workers=-1):
        del workers
        count = len(points)
        return np.zeros(count), np.zeros(count, dtype=np.int64)


def closed_rectangle(radius):
    return np.array(
        [
            [-radius, -radius],
            [radius, -radius],
            [radius, radius],
            [-radius, radius],
        ],
        dtype=float,
    )


def test_tangent_difference_is_wrapped_and_planar():
    first = closed_rectangle(4.0)
    second = np.roll(first, 1, axis=0)
    difference = audit.tangent_difference_degrees(first, second)
    assert difference.shape == (4,)
    assert np.allclose(difference, 90.0)


def test_triplet_uses_boundary_midpoint_not_actual_path():
    left = closed_rectangle(10.0)
    right = closed_rectangle(4.0)
    midpoint = 0.5 * (left + right)
    actual = midpoint + np.array([2.5, 0.0])

    report = audit.analyze_triplet(
        123,
        7,
        actual,
        left,
        right,
        ZeroDistanceTree(),
    )

    assert report["equal_point_counts"] is True
    assert report["finite_xy"] is True
    assert report["all_paths_closed"] is True
    assert report["boundary_width_strictly_positive"] is True
    assert report["actual_equals_midpoint"] is False
    assert report["actual_to_midpoint_position_m"]["median"] == pytest.approx(
        2.5
    )
    assert report["map_raw_xy_nearest_distance_m"]["midpoint"]["p95"] == 0.0


def test_source_contract_proves_actual_does_not_drive_ref(tmp_path):
    publisher = tmp_path / "publisher.cpp"
    publisher.write_text(
        """
        ego.ttl_index;
        wp.left_bound.x;
        wp.right_bound.x;
        wp.location.x;
        actual_path_map_.at(ttl_idx);
        """,
        encoding="utf-8",
    )
    estimator = tmp_path / "estimator.cpp"
    estimator.write_text(
        """
        0.5 * (left[index].x + right[index].x);
        0.5 * (left[index].y + right[index].y);
        """,
        encoding="utf-8",
    )
    node = tmp_path / "node.cpp"
    node.write_text(
        """
        candidate.set_boundaries(left, right);
        for (const auto &point : actual) {}
        """,
        encoding="utf-8",
    )

    report = audit.source_contract(publisher, estimator, node)
    assert report["passed"] is True
    assert all(report["checks"].values())

    node.write_text(
        "candidate.set_boundaries(left, right);", encoding="utf-8"
    )
    assert audit.source_contract(publisher, estimator, node)["passed"] is False


def test_binary_xyz_pcd_parser_is_fail_closed(tmp_path):
    header = (
        b"# .PCD v0.7\n"
        b"VERSION 0.7\n"
        b"FIELDS x y z\n"
        b"SIZE 4 4 4\n"
        b"TYPE F F F\n"
        b"COUNT 1 1 1\n"
        b"WIDTH 2\n"
        b"HEIGHT 1\n"
        b"VIEWPOINT 0 0 0 1 0 0 0\n"
        b"POINTS 2\n"
        b"DATA binary\n"
    )
    path = tmp_path / "map.pcd"
    path.write_bytes(
        header
        + struct.pack("<ffffff", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    )

    points, metadata = audit.read_pcd_xyz(path)
    assert points.shape == (2, 3)
    assert metadata["point_count"] == 2
    assert np.allclose(points[1], [4.0, 5.0, 6.0])

    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="byte size"):
        audit.read_pcd_xyz(path)


def test_source_tree_has_explicit_midpoint_and_actual_probe_contract():
    report = audit.source_contract(
        Path(
            "/home/roar/Documents/race_common/src/tools/race_telemetry/"
            "src/boundary_publisher_node.cpp"
        ),
        ROOT / "src" / "vehicle_pose_estimator.cpp",
        ROOT / "src" / "vehicle_detection_node.cpp",
    )
    assert report["passed"] is True
