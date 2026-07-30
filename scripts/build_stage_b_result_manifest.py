#!/usr/bin/env python3
"""Build a canonical, content-addressed manifest for one Stage-B result bag.

The manifest is intentionally independent of the acceptance report.  It binds
the complete rosbag directory, the exact nine Stage-A/Stage-B output streams,
and their shared semantic-stamp sequence. Formal acceptance defaults to
960 frames in eight windows; explicit fresh-validation layouts are recorded
in the manifest. The three headerless latency streams are bound by their
one-message-per-frame ordinal association to the six stamped streams; this is
recorded explicitly rather than pretending that ``std_msgs/Float64`` contains
a ROS header.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


EXPECTED_FRAMES = 960
EXPECTED_WINDOWS = 8
EXPECTED_FRAMES_PER_WINDOW = 120
WINDOW_GAP_NS = 1_000_000_000

EXPECTED_TOPICS = {
    "/lidar_detection/clustered_non_ground_points":
        "sensor_msgs/msg/PointCloud2",
    "/lidar_detection/segmentation_diagnostics":
        "diagnostic_msgs/msg/DiagnosticArray",
    "/lidar_detection/segmentation_latency_ms": "std_msgs/msg/Float64",
    "/lidar_detection/vehicle_detections": "sensor_msgs/msg/PointCloud2",
    "/lidar_detection/vehicle_detection_markers":
        "visualization_msgs/msg/MarkerArray",
    "/lidar_detection/vehicle_detection_map_poses":
        "geometry_msgs/msg/PoseArray",
    "/lidar_detection/vehicle_detection_diagnostics":
        "diagnostic_msgs/msg/DiagnosticArray",
    "/lidar_detection/vehicle_detection_latency_ms": "std_msgs/msg/Float64",
    "/lidar_detection/vehicle_detection_total_latency_ms":
        "std_msgs/msg/Float64",
}
STAGE_C_AUXILIARY_TOPICS = {
    "/lidar_detection/primary_track_speed_mps": "std_msgs/msg/Float64",
    "/lidar_detection/target_tracking_diagnostics":
        "diagnostic_msgs/msg/DiagnosticArray",
    "/lidar_detection/target_tracking_latency_ms": "std_msgs/msg/Float64",
    "/lidar_detection/tracked_vehicle_markers":
        "visualization_msgs/msg/MarkerArray",
    "/lidar_detection/tracked_vehicle_poses":
        "geometry_msgs/msg/PoseArray",
    "/lidar_detection/tracked_vehicles": "sensor_msgs/msg/PointCloud2",
    "/lidar_detection/tracked_vehicles_all": "sensor_msgs/msg/PointCloud2",
}
ALLOWED_AUXILIARY_TOPICS = {
    "/lidar_detection/cluster_markers":
        "visualization_msgs/msg/MarkerArray",
    "/lidar_detection/ego_vehicle_markers":
        "visualization_msgs/msg/MarkerArray",
    "/lidar_detection/non_ground_points": "sensor_msgs/msg/PointCloud2",
    "/lidar_detection/segmented_points": "sensor_msgs/msg/PointCloud2",
    **STAGE_C_AUXILIARY_TOPICS,
}
HEADERLESS_TOPICS = frozenset(
    {
        "/lidar_detection/segmentation_latency_ms",
        "/lidar_detection/vehicle_detection_latency_ms",
        "/lidar_detection/vehicle_detection_total_latency_ms",
    }
)
STAMPED_TOPICS = frozenset(EXPECTED_TOPICS) - HEADERLESS_TOPICS
REFERENCE_TOPIC = "/lidar_detection/clustered_non_ground_points"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_lines(values: Iterable[Any]) -> str:
    payload = "".join(f"{value}\n" for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_result_binding(
    manifest: Mapping[str, Any],
    *,
    result_bag: Path | None = None,
    semantic_stamps: Sequence[int] | None = None,
    upstream_reports: Sequence[tuple[str, Mapping[str, Any]]] = (),
) -> dict[str, str]:
    """Validate a canonical manifest and return its immutable binding.

    Derived reports call this at production time instead of copying hashes by
    hand.  When a report directly consumes the Stage-B bag, ``result_bag``
    closes the path identity.  Reports with a complete S_all frame sequence
    additionally pass ``semantic_stamps``.  Reports derived from another JSON
    pass that artifact via ``upstream_reports`` so a stale or cross-result
    input fails closed.
    """

    if manifest.get("schema_version") != 1:
        raise ValueError("result manifest schema_version must be 1")
    if (
        manifest.get("artifact_kind")
        != "stage_b_canonical_result_manifest"
    ):
        raise ValueError("input is not a canonical Stage-B result manifest")
    if manifest.get("accepted") is not True:
        raise ValueError("canonical Stage-B result manifest is not accepted")
    if manifest.get("failures") != []:
        raise ValueError(
            "canonical Stage-B result manifest contains failures"
        )

    identity = manifest.get("result_bag")
    contract = manifest.get("semantic_contract")
    binding = manifest.get("result_binding")
    if not isinstance(identity, Mapping):
        raise ValueError("result manifest has no result_bag identity")
    if not isinstance(contract, Mapping):
        raise ValueError("result manifest has no semantic_contract")
    if not isinstance(binding, Mapping):
        raise ValueError("result manifest has no result_binding")
    if contract.get("accepted") is not True:
        raise ValueError("result manifest semantic contract is not accepted")
    if contract.get("failures") != []:
        raise ValueError("result manifest semantic contract has failures")

    aggregate = binding.get("aggregate_sha256")
    semantic = binding.get("semantic_stamp_sha256")
    if not isinstance(aggregate, str) or not SHA256_PATTERN.fullmatch(
        aggregate
    ):
        raise ValueError("result binding aggregate_sha256 is invalid")
    if not isinstance(semantic, str) or not SHA256_PATTERN.fullmatch(semantic):
        raise ValueError("result binding semantic_stamp_sha256 is invalid")
    if identity.get("aggregate_sha256") != aggregate:
        raise ValueError(
            "result binding aggregate differs from result_bag identity"
        )
    if contract.get("semantic_stamp_sha256") != semantic:
        raise ValueError(
            "result binding semantic digest differs from semantic contract"
        )

    if result_bag is not None:
        manifest_path = identity.get("path")
        if not isinstance(manifest_path, str) or not manifest_path:
            raise ValueError("result manifest result_bag.path is invalid")
        if result_bag.resolve() != Path(manifest_path).resolve():
            raise ValueError(
                "derived report result bag differs from canonical manifest: "
                f"{result_bag.resolve()} != {Path(manifest_path).resolve()}"
            )

    if semantic_stamps is not None:
        stamps = [int(stamp) for stamp in semantic_stamps]
        if any(
            second <= first
            for first, second in zip(stamps, stamps[1:])
        ):
            raise ValueError(
                "derived report semantic stamps are not strictly ascending"
            )
        expected_frames = contract.get("frame_count")
        if expected_frames != len(stamps):
            raise ValueError(
                "derived report semantic stamp count differs from manifest: "
                f"{len(stamps)} != {expected_frames}"
            )
        observed_semantic = _digest_lines(stamps)
        if observed_semantic != semantic:
            raise ValueError(
                "derived report semantic stamps differ from canonical "
                "manifest"
            )

    canonical = {
        "aggregate_sha256": aggregate,
        "semantic_stamp_sha256": semantic,
    }
    for label, report in upstream_reports:
        report_binding = report.get("result_binding")
        if not isinstance(report_binding, Mapping):
            raise ValueError(f"{label} has no result_binding")
        observed = {
            "aggregate_sha256": report_binding.get("aggregate_sha256"),
            "semantic_stamp_sha256": report_binding.get(
                "semantic_stamp_sha256"
            ),
        }
        if observed != canonical:
            raise ValueError(
                f"{label} result_binding differs from canonical manifest"
            )
    return canonical


def load_canonical_result_binding(
    manifest_path: Path,
    **kwargs: Any,
) -> dict[str, str]:
    """Load and validate one manifest for a derived-report production path."""

    try:
        manifest = json.loads(
            manifest_path.resolve(strict=True).read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(
            f"cannot read canonical result manifest {manifest_path}: {error}"
        ) from error
    if not isinstance(manifest, Mapping):
        raise ValueError("canonical result manifest root must be an object")
    return canonical_result_binding(manifest, **kwargs)


def directory_identity(path: Path) -> dict[str, Any]:
    """Hash every regular file below *path* using stable relative paths."""

    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"result bag directory is empty: {path}")
    entries = [
        {
            "relative_path": item.relative_to(path).as_posix(),
            "size_bytes": item.stat().st_size,
            "sha256": sha256_file(item),
        }
        for item in files
    ]
    payload = "".join(
        f"{item['relative_path']}\0{item['size_bytes']}\0"
        f"{item['sha256']}\n"
        for item in entries
    ).encode("utf-8")
    return {
        "path": str(path.resolve()),
        "hash_kind": "full-file SHA-256 manifest",
        "file_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "aggregate_sha256": hashlib.sha256(payload).hexdigest(),
        "files": entries,
    }


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _message_stamp_ns(topic: str, message: Any) -> int | None:
    if topic in HEADERLESS_TOPICS:
        return None
    if topic == "/lidar_detection/vehicle_detection_markers":
        markers = list(message.markers)
        if not markers:
            raise ValueError("marker array has no marker carrying a header")
        stamps = {_stamp_ns(marker.header.stamp) for marker in markers}
        if len(stamps) != 1:
            raise ValueError(
                "marker array contains inconsistent semantic header stamps"
            )
        return next(iter(stamps))
    return _stamp_ns(message.header.stamp)


def read_result_records(
    bag_path: Path,
) -> tuple[list[tuple[str, int | None]], dict[str, str]]:
    """Read expected output topics as ``(topic, semantic_stamp_or_none)``."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ValueError(
            "ROS 2 Python libraries are unavailable; source the Jazzy and "
            "lidar_detection overlays before building the manifest"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(
            uri=str(bag_path.resolve()), storage_id="mcap"
        ),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    message_types = {
        topic: get_message(type_name)
        for topic, type_name in types.items()
        if topic in EXPECTED_TOPICS
    }
    records: list[tuple[str, int | None]] = []
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        if topic not in EXPECTED_TOPICS:
            continue
        message = deserialize_message(serialized, message_types[topic])
        records.append((topic, _message_stamp_ns(topic, message)))
    return records, types


def semantic_contract(
    records: Sequence[tuple[str, int | None]],
    topic_types: Mapping[str, str],
    *,
    expected_frames: int = EXPECTED_FRAMES,
    expected_windows: int = EXPECTED_WINDOWS,
    expected_frames_per_window: int = EXPECTED_FRAMES_PER_WINDOW,
) -> dict[str, Any]:
    """Validate and bind the nine streams to one semantic-stamp sequence."""

    if expected_frames <= 0 or expected_windows <= 0 or (
        expected_frames_per_window <= 0
    ):
        raise ValueError("expected frame/window counts must be positive")
    if expected_windows * expected_frames_per_window != expected_frames:
        raise ValueError(
            "expected_frames must equal expected_windows times "
            "expected_frames_per_window"
        )
    failures: list[str] = []
    observed_lidar_topics = sorted(
        topic for topic in topic_types if topic.startswith("/lidar_detection/")
    )
    allowed_lidar_topics = set(EXPECTED_TOPICS) | set(
        ALLOWED_AUXILIARY_TOPICS
    )
    unexpected_lidar_topics = sorted(
        set(observed_lidar_topics) - allowed_lidar_topics
    )
    if unexpected_lidar_topics:
        failures.append(
            "unexpected /lidar_detection topics: "
            f"{unexpected_lidar_topics!r}"
        )
    for topic, expected_type in EXPECTED_TOPICS.items():
        if topic_types.get(topic) != expected_type:
            failures.append(
                f"{topic} type={topic_types.get(topic)!r}, "
                f"expected {expected_type!r}"
            )
    observed_auxiliary_topics = {
        topic: topic_types[topic]
        for topic in sorted(ALLOWED_AUXILIARY_TOPICS)
        if topic in topic_types
    }
    for topic, observed_type in observed_auxiliary_topics.items():
        expected_type = ALLOWED_AUXILIARY_TOPICS[topic]
        if observed_type != expected_type:
            failures.append(
                f"{topic} type={observed_type!r}, "
                f"expected auxiliary type {expected_type!r}"
            )

    stamps: dict[str, list[int]] = defaultdict(list)
    counts = Counter()
    for topic, stamp in records:
        if topic not in EXPECTED_TOPICS:
            continue
        counts[topic] += 1
        if stamp is not None:
            stamps[topic].append(int(stamp))

    for topic in EXPECTED_TOPICS:
        if counts[topic] != expected_frames:
            failures.append(
                f"{topic} has {counts[topic]} messages, "
                f"expected {expected_frames}"
            )

    reference = stamps.get(REFERENCE_TOPIC, [])
    if len(reference) != expected_frames:
        failures.append(
            f"reference topic has {len(reference)} semantic stamps, "
            f"expected {expected_frames}"
        )
    if len(set(reference)) != len(reference):
        failures.append("reference semantic stamps are not unique")
    if any(second <= first for first, second in zip(reference, reference[1:])):
        failures.append("reference semantic stamps are not strictly ascending")

    topic_stamp_sha256: dict[str, str | None] = {}
    shared_digest = _digest_lines(reference)
    for topic in sorted(EXPECTED_TOPICS):
        if topic in HEADERLESS_TOPICS:
            topic_stamp_sha256[topic] = (
                shared_digest if counts[topic] == len(reference) else None
            )
            continue
        topic_stamps = stamps.get(topic, [])
        topic_stamp_sha256[topic] = _digest_lines(topic_stamps)
        if topic_stamps != reference:
            failures.append(
                f"{topic} semantic-stamp sequence differs from "
                f"{REFERENCE_TOPIC}"
            )

    windows: list[dict[str, int]] = []
    if reference:
        start = 0
        for index in range(1, len(reference)):
            if reference[index] - reference[index - 1] > WINDOW_GAP_NS:
                window_stamps = reference[start:index]
                windows.append(
                    {
                        "index": len(windows),
                        "start_stamp_ns": window_stamps[0],
                        "end_stamp_ns": window_stamps[-1],
                        "frame_count": len(window_stamps),
                    }
                )
                start = index
        window_stamps = reference[start:]
        windows.append(
            {
                "index": len(windows),
                "start_stamp_ns": window_stamps[0],
                "end_stamp_ns": window_stamps[-1],
                "frame_count": len(window_stamps),
            }
        )
    if len(windows) != expected_windows:
        failures.append(
            f"semantic stamps form {len(windows)} windows, "
            f"expected {expected_windows}"
        )
    if any(
        window["frame_count"] != expected_frames_per_window
        for window in windows
    ):
        failures.append(
            "semantic windows do not each contain "
            f"{expected_frames_per_window} frames"
        )

    return {
        "expected_frame_count": expected_frames,
        "expected_window_count": expected_windows,
        "expected_frames_per_window": expected_frames_per_window,
        "expected_topics": dict(sorted(EXPECTED_TOPICS.items())),
        "allowed_auxiliary_topics": dict(
            sorted(ALLOWED_AUXILIARY_TOPICS.items())
        ),
        "observed_auxiliary_topics": observed_auxiliary_topics,
        "topic_counts": {
            topic: counts[topic] for topic in sorted(EXPECTED_TOPICS)
        },
        "frame_count": len(reference),
        "reference_topic": REFERENCE_TOPIC,
        "semantic_stamp_sha256": shared_digest,
        "topic_semantic_stamp_sha256": topic_stamp_sha256,
        "stamped_topics": sorted(STAMPED_TOPICS),
        "headerless_topics": sorted(HEADERLESS_TOPICS),
        "headerless_association": (
            "one message per frame, associated by per-topic ordinal to the "
            "shared strictly-ascending semantic-stamp sequence"
        ),
        "window_gap_threshold_ns": WINDOW_GAP_NS,
        "windows": windows,
        "accepted": not failures,
        "failures": failures,
    }


def _metadata_summary(path: Path) -> dict[str, Any]:
    metadata_path = path / "metadata.yaml"
    try:
        import yaml
    except ImportError as error:
        raise ValueError("PyYAML is required to read rosbag metadata") from error
    try:
        root = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        info = root["rosbag2_bagfile_information"]
        return {
            "storage_identifier": info["storage_identifier"],
            "duration_ns": int(info["duration"]["nanoseconds"]),
            "starting_time_ns": int(
                info["starting_time"]["nanoseconds_since_epoch"]
            ),
            "message_count": int(info["message_count"]),
        }
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"invalid rosbag metadata {metadata_path}: {error}")


def build_result_manifest(
    bag_path: Path,
    *,
    records: Sequence[tuple[str, int | None]] | None = None,
    topic_types: Mapping[str, str] | None = None,
    expected_frames: int = EXPECTED_FRAMES,
    expected_windows: int = EXPECTED_WINDOWS,
    expected_frames_per_window: int = EXPECTED_FRAMES_PER_WINDOW,
) -> dict[str, Any]:
    bag_path = bag_path.resolve()
    if records is None or topic_types is None:
        records, topic_types = read_result_records(bag_path)
    identity = directory_identity(bag_path)
    contract = semantic_contract(
        records,
        topic_types,
        expected_frames=expected_frames,
        expected_windows=expected_windows,
        expected_frames_per_window=expected_frames_per_window,
    )
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "result_bag": identity,
        "rosbag": _metadata_summary(bag_path),
        "semantic_contract": contract,
        "result_binding": {
            "aggregate_sha256": identity["aggregate_sha256"],
            "semantic_stamp_sha256": contract[
                "semantic_stamp_sha256"
            ],
        },
        "accepted": contract["accepted"],
        "failures": contract["failures"],
    }


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-frames", type=int, default=EXPECTED_FRAMES
    )
    parser.add_argument(
        "--expected-windows", type=int, default=EXPECTED_WINDOWS
    )
    parser.add_argument(
        "--expected-frames-per-window",
        type=int,
        default=EXPECTED_FRAMES_PER_WINDOW,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        report = build_result_manifest(
            arguments.result_bag,
            expected_frames=arguments.expected_frames,
            expected_windows=arguments.expected_windows,
            expected_frames_per_window=(
                arguments.expected_frames_per_window
            ),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "output": str(arguments.output.resolve()),
                    "accepted": report["accepted"],
                    "failures": report["failures"],
                    "result_binding": report["result_binding"],
                },
                sort_keys=True,
            )
        )
        return 0 if report["accepted"] else 2
    except (OSError, TypeError, ValueError) as error:
        print(f"Stage B result manifest error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
