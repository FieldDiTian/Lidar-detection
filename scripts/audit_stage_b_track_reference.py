#!/usr/bin/env python3
"""Audit the Laguna track-center reference used by paper Section III-B.

The paper's REF estimator projects a cluster centroid onto the track
*centerline*.  race_common's ``/bmp/actual_path`` is the currently selected
TTL waypoint line and is therefore not necessarily that geometrical
centerline.  This audit verifies the source contract and measures every
timestamp-paired Laguna Path triplet:

* REF is the pointwise midpoint of paired left/right boundaries;
* ``actual_path`` is used only to complete a semantic-stamp triplet and probe
  the fixed-map identity; it never drives the REF tangent;
* all three recorded Path topics are complete, finite, ordered, closed, and
  index-compatible;
* the selected TTL line and boundary midpoint are quantitatively distinct;
* actual, midpoint, and both boundaries conform to the exact fixed PCD in XY.

The map query intentionally uses every raw PCD XY point.  It is an identity
audit, not the runtime's 0.25 m downsampled nearest-neighbor implementation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping

import numpy as np


ACTUAL_TOPIC = "/bmp/actual_path"
LEFT_TOPIC = "/bmp/left_boundary"
RIGHT_TOPIC = "/bmp/right_boundary"
TOPICS = (ACTUAL_TOPIC, LEFT_TOPIC, RIGHT_TOPIC)
EXPECTED_MAP_SHA256 = (
    "6d038d9fe1e99c1ae1f838ce4f1811b6"
    "ea8545682c22e22a02c76b47ceac1ea9"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path, *, include_sha256: bool = True) -> dict[str, Any]:
    resolved = path.resolve()
    stat = resolved.stat()
    result: dict[str, Any] = {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_sha256:
        result["sha256"] = sha256_file(resolved)
    return result


def quantiles(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("quantile input must be a finite non-empty vector")
    return {
        "minimum": float(np.min(array)),
        "median": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "maximum": float(np.max(array)),
    }


def central_tangent(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] < 3:
        raise ValueError("a tangent requires at least three planar points")
    delta = np.roll(array, -1, axis=0) - np.roll(array, 1, axis=0)
    norms = np.linalg.norm(delta, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("path contains a degenerate central tangent")
    return np.arctan2(delta[:, 1], delta[:, 0])


def tangent_difference_degrees(
    first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    difference = central_tangent(first) - central_tangent(second)
    wrapped = np.arctan2(np.sin(difference), np.cos(difference))
    return np.degrees(np.abs(wrapped))


def closed_path_evidence(points: np.ndarray) -> dict[str, Any]:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] < 3:
        raise ValueError("closed-path audit requires at least three XY points")
    neighbor = np.linalg.norm(np.diff(array, axis=0), axis=1)
    if not np.all(np.isfinite(neighbor)) or np.any(neighbor <= 0.0):
        raise ValueError("path has a non-finite or zero neighbor spacing")
    endpoint = float(np.linalg.norm(array[0] - array[-1]))
    median = float(np.median(neighbor))
    limit = max(1.5 * median, 5.0)
    return {
        "closed": endpoint <= limit,
        "endpoint_spacing_m": endpoint,
        "median_neighbor_spacing_m": median,
        "runtime_closure_limit_m": limit,
    }


def source_contract(
    race_common_publisher: Path,
    local_estimator_source: Path,
    local_node_source: Path,
) -> dict[str, Any]:
    publisher_text = race_common_publisher.read_text(encoding="utf-8")
    estimator_text = local_estimator_source.read_text(encoding="utf-8")
    node_text = local_node_source.read_text(encoding="utf-8")

    publisher_tokens = {
        "publisher_selects_current_ego_ttl": "ego.ttl_index",
        "left_is_waypoint_left_bound": "wp.left_bound.x",
        "right_is_waypoint_right_bound": "wp.right_bound.x",
        "actual_is_waypoint_location": "wp.location.x",
        "actual_is_published_by_selected_ttl":
            "actual_path_map_.at(ttl_idx)",
    }
    estimator_patterns = {
        "ref_x_is_boundary_midpoint": (
            r"0\.5\s*\*\s*\(left\[index\]\.x\s*\+\s*"
            r"right\[index\]\.x\)"
        ),
        "ref_y_is_boundary_midpoint": (
            r"0\.5\s*\*\s*\(left\[index\]\.y\s*\+\s*"
            r"right\[index\]\.y\)"
        ),
    }
    node_tokens = {
        "estimator_receives_only_boundaries":
            "candidate.set_boundaries(left, right);",
        "actual_is_map_identity_probe": "for (const auto &point : actual)",
    }

    checks: dict[str, bool] = {}
    checks.update(
        {
            name: token in publisher_text
            for name, token in publisher_tokens.items()
        }
    )
    checks.update(
        {
            name: re.search(pattern, estimator_text) is not None
            for name, pattern in estimator_patterns.items()
        }
    )
    checks.update(
        {name: token in node_text for name, token in node_tokens.items()}
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "files": {
            "race_common_boundary_publisher": file_identity(
                race_common_publisher
            ),
            "local_vehicle_pose_estimator": file_identity(
                local_estimator_source
            ),
            "local_vehicle_detection_node": file_identity(local_node_source),
        },
    }


def read_pcd_xyz(path: Path) -> tuple[np.memmap, dict[str, Any]]:
    header: dict[str, list[str]] = {}
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PCD ended before DATA header")
            decoded = line.decode("ascii").strip()
            if not decoded or decoded.startswith("#"):
                continue
            fields = decoded.split()
            header[fields[0].upper()] = fields[1:]
            if fields[0].upper() == "DATA":
                data_offset = stream.tell()
                break

    expected = {
        "FIELDS": ["x", "y", "z"],
        "SIZE": ["4", "4", "4"],
        "TYPE": ["F", "F", "F"],
        "COUNT": ["1", "1", "1"],
        "HEIGHT": ["1"],
        "DATA": ["binary"],
    }
    for key, value in expected.items():
        if header.get(key) != value:
            raise ValueError(f"unsupported PCD {key}: {header.get(key)!r}")
    if header.get("WIDTH") != header.get("POINTS"):
        raise ValueError("PCD WIDTH and POINTS differ")
    point_count = int(header["POINTS"][0])
    expected_bytes = data_offset + point_count * 3 * 4
    if path.stat().st_size != expected_bytes:
        raise ValueError("PCD byte size does not match binary XYZ header")
    points = np.memmap(
        path,
        mode="r",
        dtype="<f4",
        offset=data_offset,
        shape=(point_count, 3),
    )
    return points, {
        "data_offset_bytes": data_offset,
        "point_count": point_count,
        "fields": header["FIELDS"],
        "storage": "binary float32 XYZ",
    }


def path_signature(
    actual: np.ndarray, left: np.ndarray, right: np.ndarray
) -> str:
    digest = hashlib.sha256()
    for topic, array in zip(TOPICS, (actual, left, right), strict=True):
        digest.update(topic.encode("utf-8"))
        digest.update(np.asarray(array, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def map_distance_summary(tree: Any, points: np.ndarray) -> dict[str, float]:
    distance, _ = tree.query(np.asarray(points, dtype=np.float64), workers=-1)
    return quantiles(np.asarray(distance))


def analyze_triplet(
    stamp_ns: int,
    occurrence_count: int,
    actual: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    map_tree: Any,
) -> dict[str, Any]:
    arrays = {
        "actual": np.asarray(actual, dtype=np.float64),
        "left": np.asarray(left, dtype=np.float64),
        "right": np.asarray(right, dtype=np.float64),
    }
    sizes = {name: len(array) for name, array in arrays.items()}
    equal_sizes = len(set(sizes.values())) == 1
    finite = all(
        array.ndim == 2
        and array.shape[1] == 2
        and np.all(np.isfinite(array))
        for array in arrays.values()
    )
    if not equal_sizes or not finite or sizes["actual"] < 3:
        raise ValueError("triplet arrays must be equal finite Nx2 paths")

    midpoint = 0.5 * (arrays["left"] + arrays["right"])
    widths = np.linalg.norm(arrays["left"] - arrays["right"], axis=1)
    actual_offset = np.linalg.norm(arrays["actual"] - midpoint, axis=1)
    tangent_offset = tangent_difference_degrees(arrays["actual"], midpoint)
    closure = {
        name: closed_path_evidence(array)
        for name, array in {**arrays, "midpoint": midpoint}.items()
    }
    map_conformance = {
        name: map_distance_summary(map_tree, array)
        for name, array in {**arrays, "midpoint": midpoint}.items()
    }
    return {
        "signature_sha256": path_signature(
            arrays["actual"], arrays["left"], arrays["right"]
        ),
        "first_stamp_ns": int(stamp_ns),
        "occurrence_count": int(occurrence_count),
        "point_counts": sizes,
        "equal_point_counts": equal_sizes,
        "finite_xy": finite,
        "all_paths_closed": all(item["closed"] for item in closure.values()),
        "closure": closure,
        "boundary_width_m": quantiles(widths),
        "boundary_width_strictly_positive": bool(np.all(widths > 0.0)),
        "actual_to_midpoint_position_m": quantiles(actual_offset),
        "actual_to_midpoint_tangent_abs_deg": quantiles(tangent_offset),
        "actual_equals_midpoint": bool(np.array_equal(
            arrays["actual"], midpoint
        )),
        "map_raw_xy_nearest_distance_m": map_conformance,
    }


def _stamp_ns(message: Any) -> int:
    return int(message.header.stamp.sec) * 1_000_000_000 + int(
        message.header.stamp.nanosec
    )


def read_path_triplets(
    bag: Path,
) -> tuple[
    dict[int, dict[str, tuple[str, np.ndarray]]],
    Counter[str],
    list[str],
]:
    try:
        from nav_msgs.msg import Path as PathMessage
        from rclpy.serialization import deserialize_message
        from rosbag2_py import (
            ConverterOptions,
            SequentialReader,
            StorageFilter,
            StorageOptions,
        )
    except ImportError as error:  # pragma: no cover - environment failure
        raise RuntimeError(
            "ROS 2 Jazzy Python packages are required; source "
            "/opt/ros/jazzy/setup.bash"
        ) from error

    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag.resolve()), storage_id="mcap"),
        ConverterOptions("cdr", "cdr"),
    )
    types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    missing = [topic for topic in TOPICS if topic not in types]
    if missing:
        raise ValueError(f"raw bag is missing Path topics: {missing}")
    wrong_types = [
        f"{topic}={types[topic]}"
        for topic in TOPICS
        if types[topic] != "nav_msgs/msg/Path"
    ]
    if wrong_types:
        raise ValueError(f"unexpected Path topic types: {wrong_types}")
    reader.set_filter(StorageFilter(topics=list(TOPICS)))

    triplets: dict[int, dict[str, tuple[str, np.ndarray]]] = defaultdict(dict)
    counts: Counter[str] = Counter()
    duplicate_topics: list[str] = []
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, PathMessage)
        stamp = _stamp_ns(message)
        if topic in triplets[stamp]:
            duplicate_topics.append(f"{stamp}:{topic}")
        xy = np.asarray(
            [
                (pose.pose.position.x, pose.pose.position.y)
                for pose in message.poses
            ],
            dtype=np.float64,
        )
        triplets[stamp][topic] = (message.header.frame_id, xy)
        counts[topic] += 1
    return dict(triplets), counts, duplicate_topics


def audit(
    raw_bag: Path,
    map_path: Path,
    race_common_publisher: Path,
    local_estimator_source: Path,
    local_node_source: Path,
    *,
    expected_complete_stamps: int = 168,
    expected_unique_triplets: int = 3,
    map_median_max_m: float = 2.0,
    map_p95_max_m: float = 10.0,
) -> dict[str, Any]:
    failures: list[str] = []
    sources = source_contract(
        race_common_publisher, local_estimator_source, local_node_source
    )
    if not sources["passed"]:
        failures.append("source contract does not prove boundary-midpoint REF")

    triplets, topic_counts, duplicates = read_path_triplets(raw_bag)
    complete = {
        stamp: paths
        for stamp, paths in triplets.items()
        if set(paths) == set(TOPICS)
    }
    incomplete = {
        str(stamp): sorted(set(TOPICS) - set(paths))
        for stamp, paths in triplets.items()
        if set(paths) != set(TOPICS)
    }
    if duplicates:
        failures.append("duplicate Path topic at a semantic header stamp")
    if incomplete:
        failures.append("incomplete timestamp-paired Path triplets")
    if len(complete) != expected_complete_stamps:
        failures.append(
            f"complete Path stamps {len(complete)} != "
            f"{expected_complete_stamps}"
        )
    if any(topic_counts[topic] != expected_complete_stamps for topic in TOPICS):
        failures.append("one or more Path topic counts differ from expected")

    signatures: dict[str, list[int]] = defaultdict(list)
    representatives: dict[
        str, tuple[int, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    frame_errors: list[str] = []
    for stamp, paths in sorted(complete.items()):
        frames = {topic: paths[topic][0] for topic in TOPICS}
        if set(frames.values()) != {"map"}:
            frame_errors.append(f"{stamp}:{frames}")
        actual, left, right = (paths[topic][1] for topic in TOPICS)
        signature = path_signature(actual, left, right)
        signatures[signature].append(stamp)
        representatives.setdefault(
            signature, (stamp, actual, left, right)
        )
    if frame_errors:
        failures.append("Path triplet frame is not exactly map")
    if len(signatures) != expected_unique_triplets:
        failures.append(
            f"unique Path triplets {len(signatures)} != "
            f"{expected_unique_triplets}"
        )

    map_sha256 = sha256_file(map_path)
    if map_sha256 != EXPECTED_MAP_SHA256:
        failures.append("fixed Laguna map SHA-256 mismatch")
    raw_map, pcd = read_pcd_xyz(map_path)
    if not np.all(np.isfinite(raw_map)):
        failures.append("fixed map contains non-finite XYZ")
    try:
        from scipy.spatial import cKDTree
    except ImportError as error:  # pragma: no cover - environment failure
        raise RuntimeError("SciPy is required for fixed-map XY audit") from error
    # cKDTree owns its float64 conversion; the memmap retains only the compact
    # 390 MB float32 map and avoids an additional Python-side copy.
    map_tree = cKDTree(np.asarray(raw_map[:, :2], dtype=np.float64))

    unique_reports: list[dict[str, Any]] = []
    for signature, (stamp, actual, left, right) in sorted(
        representatives.items(), key=lambda item: item[1][0]
    ):
        try:
            report = analyze_triplet(
                stamp,
                len(signatures[signature]),
                actual,
                left,
                right,
                map_tree,
            )
            unique_reports.append(report)
        except ValueError as error:
            failures.append(f"triplet {signature}: {error}")
    del map_tree

    for report in unique_reports:
        if not report["equal_point_counts"]:
            failures.append("triplet Path point counts differ")
        if not report["finite_xy"]:
            failures.append("triplet contains non-finite XY")
        if not report["all_paths_closed"]:
            failures.append("triplet contains a non-closed path")
        if not report["boundary_width_strictly_positive"]:
            failures.append("triplet contains a non-positive track width")
        for name, distance in report[
            "map_raw_xy_nearest_distance_m"
        ].items():
            if (
                distance["median"] > map_median_max_m
                or distance["p95"] > map_p95_max_m
            ):
                failures.append(
                    f"triplet {report['signature_sha256']} {name} does not "
                    "conform to fixed map"
                )
    actual_is_distinct = any(
        not report["actual_equals_midpoint"] for report in unique_reports
    )
    if not actual_is_distinct:
        failures.append(
            "actual_path was not shown distinct from boundary midpoint"
        )

    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_track_reference_audit",
        "accepted": not failures,
        "failures": failures,
        "contract": {
            "paper_ref_definition": "track center line",
            "ref_source": "paired_boundary_midpoint",
            "ref_dimensionality": "planar_xy_tangent",
            "actual_path_role":
                "semantic_stamp_pairing_and_fixed_map_identity_probe",
            "actual_path_drives_ref": False,
            "path_pose_quaternions_used_for_heading": False,
            "path_order_defines_directed_tangent": True,
            "map_query_role": "identity_and_frame_conformance_only",
        },
        "thresholds": {
            "expected_complete_stamps": expected_complete_stamps,
            "expected_unique_triplets": expected_unique_triplets,
            "map_raw_xy_median_max_m": map_median_max_m,
            "map_raw_xy_p95_max_m": map_p95_max_m,
        },
        "provenance": {
            "raw_bag": file_identity(raw_bag, include_sha256=False),
            "fixed_map": {
                **file_identity(map_path, include_sha256=False),
                "sha256": map_sha256,
                **pcd,
            },
            "source_contract": sources,
        },
        "bag_pairing": {
            "topics": list(TOPICS),
            "topic_message_counts": {
                topic: topic_counts[topic] for topic in TOPICS
            },
            "semantic_header_stamps": len(triplets),
            "complete_triplets": len(complete),
            "incomplete_triplets": incomplete,
            "duplicate_topics": duplicates,
            "frame_errors": frame_errors,
            "unique_triplets": len(signatures),
        },
        "actual_and_midpoint_are_interchangeable": not actual_is_distinct,
        "unique_triplets": unique_reports,
        "map_conformance": {
            "index": "scipy.cKDTree over every raw PCD XY point",
            "gated_entities": ["actual", "midpoint", "left", "right"],
            "all_unique_triplets_within_thresholds": not any(
                "does not conform to fixed map" in failure
                for failure in failures
            ),
        },
        "limitations": [
            "Path index correspondence is inherited from the same "
            "race_common TTL waypoint record and verified by equal counts; "
            "the bag does not carry an independent surveyed centerline label.",
            "Raw-map nearest distance establishes Laguna map/frame identity, "
            "not semantic drivable-surface truth or pose accuracy.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_bag", type=Path)
    parser.add_argument("--map", dest="map_path", type=Path, required=True)
    parser.add_argument(
        "--race-common-publisher", type=Path, required=True
    )
    parser.add_argument(
        "--local-estimator-source", type=Path, required=True
    )
    parser.add_argument("--local-node-source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-complete-stamps", type=int, default=168)
    parser.add_argument("--expected-unique-triplets", type=int, default=3)
    return parser


def emit(report: Mapping[str, Any], output: Path | None) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(
        "track_reference "
        f"accepted={str(bool(report['accepted'])).lower()} "
        f"complete={report['bag_pairing']['complete_triplets']} "
        f"unique={report['bag_pairing']['unique_triplets']} "
        f"failures={len(report['failures'])}"
    )


def main(argv: Iterable[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        report = audit(
            arguments.raw_bag,
            arguments.map_path,
            arguments.race_common_publisher,
            arguments.local_estimator_source,
            arguments.local_node_source,
            expected_complete_stamps=arguments.expected_complete_stamps,
            expected_unique_triplets=arguments.expected_unique_triplets,
        )
    except Exception as error:
        report = {
            "schema_version": 1,
            "artifact_kind": "stage_b_track_reference_audit",
            "accepted": False,
            "failures": [f"{type(error).__name__}: {error}"],
        }
    emit(report, arguments.output)
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
