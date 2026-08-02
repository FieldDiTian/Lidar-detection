#!/usr/bin/env python3
"""Audit the live Laguna three-LiDAR contract used by Stage A.

This is intentionally a bounded read: metadata plus the opening four frames per
topic. It validates the schema and the first steady-state period without
sequentially scanning the 85.9 GiB MCAP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


EXPECTED_TOPICS = (
    "/luminar_front/points",
    "/luminar_left/points",
    "/luminar_right/points",
)
EXPECTED_TRANSFORMS = {
    "luminar_front_joint": ((2.222, 0.005, 0.448), (0.0, 0.0, 0.0)),
    "luminar_left_joint": (
        (1.564, 0.149, 0.535),
        (0.0, 0.0, 1.9634954084936207),
    ),
    "luminar_right_joint": (
        (1.574, -0.153, 0.535),
        (0.0, 0.0, -1.9634954084936207),
    ),
}
STAGE_A_REQUIRED_AUDITS = ("perception_ws", "urdf", "bag")
MAP_STAGE_SCOPE = "Stage B and later"
FIELD_DATATYPE = {
    "INT8": 1,
    "UINT8": 2,
    "INT16": 3,
    "UINT16": 4,
    "INT32": 5,
    "UINT32": 6,
    "FLOAT32": 7,
    "FLOAT64": 8,
}
EXPECTED_PERCEPTION_WS_FIELDS = (
    ("timestamp", 0, FIELD_DATATYPE["FLOAT64"], 1),
    ("x", 8, FIELD_DATATYPE["FLOAT32"], 1),
    ("y", 12, FIELD_DATATYPE["FLOAT32"], 1),
    ("z", 16, FIELD_DATATYPE["FLOAT32"], 1),
    ("reflectance", 20, FIELD_DATATYPE["FLOAT32"], 1),
    ("return_index", 24, FIELD_DATATYPE["UINT8"], 1),
    ("last_return_index", 25, FIELD_DATATYPE["UINT8"], 1),
    ("sensor_id", 26, FIELD_DATATYPE["UINT8"], 1),
    ("azimuth", 32, FIELD_DATATYPE["FLOAT32"], 1),
    ("elevation", 36, FIELD_DATATYPE["FLOAT32"], 1),
    ("depth", 40, FIELD_DATATYPE["FLOAT32"], 1),
    ("line_index", 44, FIELD_DATATYPE["UINT16"], 1),
    ("frame_index", 46, FIELD_DATATYPE["UINT8"], 1),
    ("detector_site_id", 47, FIELD_DATATYPE["UINT8"], 1),
    ("scan_checkpoint", 48, FIELD_DATATYPE["UINT8"], 1),
    ("existence_probability_percent", 49, FIELD_DATATYPE["UINT8"], 1),
    ("data_qualifier", 50, FIELD_DATATYPE["UINT8"], 1),
    ("blockage_level", 51, FIELD_DATATYPE["UINT8"], 1),
)
EXPECTED_MAP_SHA256 = (
    "6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9"
)
EXPECTED_DECODER_SHA256 = (
    "c6e814760bcdf8c6c190e36b7252db29a9f540e60456b9ed42ef60a69dff5666"
)


def _parse_triplet(value: str | None) -> tuple[float, float, float]:
    if not value:
        return (0.0, 0.0, 0.0)
    parts = tuple(float(item) for item in value.split())
    if len(parts) != 3:
        raise ValueError(f"Expected three values, got {value!r}")
    return parts


def audit_urdf(path: Path, tolerance: float = 1e-7) -> dict[str, Any]:
    path = path.resolve()
    root = ET.parse(path).getroot()
    joints = {joint.attrib.get("name"): joint for joint in root.findall("joint")}
    observed: dict[str, Any] = {}
    failures: list[str] = []
    for name, (expected_xyz, expected_rpy) in EXPECTED_TRANSFORMS.items():
        joint = joints.get(name)
        if joint is None:
            failures.append(f"missing URDF joint {name}")
            continue
        parent = joint.find("parent")
        child = joint.find("child")
        origin = joint.find("origin")
        xyz = _parse_triplet(None if origin is None else origin.attrib.get("xyz"))
        rpy = _parse_triplet(None if origin is None else origin.attrib.get("rpy"))
        observed[name] = {
            "parent": None if parent is None else parent.attrib.get("link"),
            "child": None if child is None else child.attrib.get("link"),
            "xyz": xyz,
            "rpy": rpy,
        }
        if observed[name]["parent"] != "rear_axle_middle":
            failures.append(f"{name} parent is not rear_axle_middle")
        if any(abs(a - b) > tolerance for a, b in zip(xyz, expected_xyz)):
            failures.append(f"{name} xyz changed: {xyz} != {expected_xyz}")
        if any(abs(a - b) > tolerance for a, b in zip(rpy, expected_rpy)):
            failures.append(f"{name} rpy changed: {rpy} != {expected_rpy}")
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "joints": observed,
        "failures": failures,
    }


def _read_numeric(data: bytes, base: int, datatype: int) -> float:
    formats = {
        FIELD_DATATYPE["INT8"]: "<b",
        FIELD_DATATYPE["UINT8"]: "<B",
        FIELD_DATATYPE["INT16"]: "<h",
        FIELD_DATATYPE["UINT16"]: "<H",
        FIELD_DATATYPE["INT32"]: "<i",
        FIELD_DATATYPE["UINT32"]: "<I",
        FIELD_DATATYPE["FLOAT32"]: "<f",
        FIELD_DATATYPE["FLOAT64"]: "<d",
    }
    return float(struct.unpack_from(formats[datatype], data, base)[0])


def summarize_cloud(message: Any) -> dict[str, Any]:
    fields = {field.name: field for field in message.fields}
    schema_failures = []
    observed_layout = tuple(
        (field.name, field.offset, field.datatype, field.count)
        for field in message.fields
    )
    if observed_layout != EXPECTED_PERCEPTION_WS_FIELDS:
        schema_failures.append(
            "full field layout differs from perception-ws Luminar decoder"
        )

    rings: set[int] = set()
    elevations_by_ring: dict[int, list[float]] = {}
    zero_depth = 0
    nonfinite = 0
    valid = 0
    minimum_time = math.inf
    maximum_time = -math.inf
    maximum_xyz_range_residual = 0.0
    point_count = int(message.width) * int(message.height)
    available = min(point_count, len(message.data) // int(message.point_step))
    for index in range(available):
        base = index * int(message.point_step)
        try:
            timestamp = _read_numeric(
                message.data, base + fields["timestamp"].offset, fields["timestamp"].datatype
            )
            x = _read_numeric(message.data, base + fields["x"].offset, fields["x"].datatype)
            y = _read_numeric(message.data, base + fields["y"].offset, fields["y"].datatype)
            z = _read_numeric(message.data, base + fields["z"].offset, fields["z"].datatype)
            depth = _read_numeric(
                message.data, base + fields["depth"].offset, fields["depth"].datatype
            )
            elevation = _read_numeric(
                message.data,
                base + fields["elevation"].offset,
                fields["elevation"].datatype,
            )
            ring = int(
                _read_numeric(
                    message.data,
                    base + fields["line_index"].offset,
                    fields["line_index"].datatype,
                )
            )
        except (KeyError, struct.error):
            nonfinite += 1
            continue
        rings.add(ring)
        if not all(
            math.isfinite(value)
            for value in (timestamp, x, y, z, depth, elevation)
        ):
            nonfinite += 1
            continue
        minimum_time = min(minimum_time, timestamp)
        maximum_time = max(maximum_time, timestamp)
        if depth <= 0.0:
            zero_depth += 1
            continue
        valid += 1
        elevations_by_ring.setdefault(ring, []).append(elevation)
        maximum_xyz_range_residual = max(
            maximum_xyz_range_residual,
            abs(math.sqrt(x * x + y * y + z * z) - depth),
        )
    ring_median_elevation_rad = {
        str(ring): statistics.median(values)
        for ring, values in sorted(elevations_by_ring.items())
    }
    ordered_ring_medians = list(ring_median_elevation_rad.values())
    adjacent_elevation_differences = [
        second - first
        for first, second in zip(
            ordered_ring_medians, ordered_ring_medians[1:]
        )
    ]

    return {
        "frame_id": message.header.frame_id,
        "stamp_ns": int(message.header.stamp.sec) * 1_000_000_000
        + int(message.header.stamp.nanosec),
        "height": int(message.height),
        "width": int(message.width),
        "point_step": int(message.point_step),
        "row_step": int(message.row_step),
        "is_bigendian": bool(message.is_bigendian),
        "is_dense": bool(message.is_dense),
        "field_layout": {
            field.name: {
                "offset": int(field.offset),
                "datatype": int(field.datatype),
                "count": int(field.count),
            }
            for field in message.fields
        },
        "schema_failures": schema_failures,
        "rings": sorted(rings),
        # Laguna's line_index is a scan-layer identifier, not a quantized
        # elevation row. Its interlaced/non-monotonic elevation order is why
        # Stage A must retain the decoder's per-point elevation image exactly
        # as the paper prescribes.
        "ring_median_elevation_rad": ring_median_elevation_rad,
        "ring_median_elevation_strictly_monotonic": (
            bool(adjacent_elevation_differences)
            and (
                all(value > 0.0 for value in adjacent_elevation_differences)
                or all(
                    value < 0.0
                    for value in adjacent_elevation_differences
                )
            )
        ),
        "maximum_adjacent_ring_median_elevation_jump_rad": max(
            (abs(value) for value in adjacent_elevation_differences),
            default=0.0,
        ),
        "valid_points": valid,
        "zero_depth_points": zero_depth,
        "zero_depth_fraction": zero_depth / max(available, 1),
        "nonfinite_points": nonfinite,
        "relative_time_min_s": minimum_time,
        "relative_time_max_s": maximum_time,
        "point_time_span_s": maximum_time - minimum_time,
        "maximum_xyz_range_residual_m": maximum_xyz_range_residual,
    }


def audit_bag(uri: Path, sample_frames: int) -> dict[str, Any]:
    metadata = rosbag2_py.Info().read_metadata(str(uri), "mcap")
    topics = {
        item.topic_metadata.name: {
            "type": item.topic_metadata.type,
            "message_count": int(item.message_count),
        }
        for item in metadata.topics_with_message_count
    }
    failures = []
    if set(topics) != set(EXPECTED_TOPICS):
        failures.append(f"topic set changed: {sorted(topics)}")
    counts = [topics.get(topic, {}).get("message_count") for topic in EXPECTED_TOPICS]
    if len(set(counts)) != 1 or counts[0] in (None, 0):
        failures.append(f"three topic counts are not equal and non-zero: {counts}")
    if int(metadata.message_count) != sum(count for count in counts if count is not None):
        failures.append(
            f"metadata total {metadata.message_count} != topic sum {sum(counts)}"
        )

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(uri), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(EXPECTED_TOPICS)))
    type_by_topic = {
        entry.name: entry.type for entry in reader.get_all_topics_and_types()
    }
    samples: dict[str, list[dict[str, Any]]] = {topic: [] for topic in EXPECTED_TOPICS}
    while reader.has_next() and min(len(values) for values in samples.values()) < sample_frames:
        topic, serialized, log_time_ns = reader.read_next()
        if len(samples[topic]) >= sample_frames:
            continue
        message = deserialize_message(serialized, get_message(type_by_topic[topic]))
        summary = summarize_cloud(message)
        summary["log_time_ns"] = int(log_time_ns)
        samples[topic].append(summary)

    for topic, topic_samples in samples.items():
        if len(topic_samples) != sample_frames:
            failures.append(f"{topic} only yielded {len(topic_samples)} samples")
            continue
        expected_frame = topic.split("/")[1]
        for sample in topic_samples:
            if sample["frame_id"] != expected_frame:
                failures.append(
                    f"{topic} frame {sample['frame_id']} != {expected_frame}"
                )
            if sample["stamp_ns"] != sample["log_time_ns"]:
                failures.append(f"{topic} header stamp differs from MCAP log time")
            if sample["height"] != 1 or sample["point_step"] != 56:
                failures.append(f"{topic} PointCloud2 shape/layout changed")
            if sample["is_bigendian"]:
                failures.append(f"{topic} unexpectedly became big-endian")
            failures.extend(f"{topic}: {item}" for item in sample["schema_failures"])
        steady = topic_samples[-1]
        if steady["rings"] != list(range(64)):
            failures.append(f"{topic} steady sample rings changed: {steady['rings']}")
        if not 0.095 <= steady["point_time_span_s"] <= 0.101:
            failures.append(
                f"{topic} point time span is {steady['point_time_span_s']:.9f}s"
            )
        if steady["zero_depth_points"] <= 0:
            failures.append(f"{topic} sample did not exercise zero-depth filtering")
        if steady["maximum_xyz_range_residual_m"] > 1e-3:
            failures.append(
                f"{topic} xyz/depth residual is "
                f"{steady['maximum_xyz_range_residual_m']:.6g}m"
            )

    periods_ms: dict[str, list[float]] = {}
    for topic, topic_samples in samples.items():
        periods_ms[topic] = [
            (right["stamp_ns"] - left["stamp_ns"]) / 1e6
            for left, right in zip(topic_samples, topic_samples[1:])
        ]
        if topic_samples and len(topic_samples) >= 3:
            for period in periods_ms[topic][1:]:
                if not 99.0 <= period <= 101.0:
                    failures.append(f"{topic} steady period changed to {period:.6f}ms")

    skew_ms = []
    for frame_index in range(sample_frames):
        stamps = [
            samples[topic][frame_index]["stamp_ns"]
            for topic in EXPECTED_TOPICS
            if len(samples[topic]) > frame_index
        ]
        if len(stamps) == len(EXPECTED_TOPICS):
            skew_ms.append((max(stamps) - min(stamps)) / 1e6)
    if skew_ms and max(skew_ms) > 1.0:
        failures.append(f"three-LiDAR synchronization skew exceeds 1ms: {skew_ms}")

    file_counts = {
        file.path: int(file.message_count) for file in metadata.files
    }
    return {
        "uri": str(uri),
        "storage_identifier": metadata.storage_identifier,
        "bag_size_bytes": int(metadata.bag_size),
        "start_time_ns": int(metadata.starting_time.nanoseconds),
        "duration_ns": int(metadata.duration.nanoseconds),
        "message_count": int(metadata.message_count),
        "file_message_counts": file_counts,
        "known_metadata_file_count_anomaly": any(
            count != int(metadata.message_count) for count in file_counts.values()
        ),
        "topics": topics,
        "samples": samples,
        "periods_ms": periods_ms,
        "synchronization_skew_ms": skew_ms,
        "failures": failures,
    }


def git_state(repository: Path) -> dict[str, Any]:
    def run(*arguments: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(repository), *arguments], text=True
        ).strip()

    return {
        "repository": str(repository),
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "status_porcelain": run("status", "--porcelain"),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_perception_ws(
    repository: Path,
    decode_config: Path | None = None,
) -> dict[str, Any]:
    decoder = repository / "src/pcap/src/decoders/luminar_iris_decoder.cpp"
    sdk_codec = (
        repository
        / "src/pcap/thirdparty/luminar_sdk/lib/"
        "lum_drivers_lidar_iris_codecs/include/"
        "lum_drivers_lidar_iris_codecs/combined_layer_codec.h"
    )
    decode_config = (
        decode_config.resolve()
        if decode_config is not None
        else repository / "config/laguna/decode_ls_jul_26_lidar.yaml"
    )
    failures: list[str] = []
    for path in (decoder, sdk_codec, decode_config):
        if not path.is_file():
            failures.append(f"missing perception-ws dependency {path}")

    decoder_sha256 = _sha256(decoder) if decoder.is_file() else None
    if decoder_sha256 != EXPECTED_DECODER_SHA256:
        failures.append(
            "perception-ws Luminar decoder changed; re-audit its output schema"
        )
    if decoder.is_file():
        source = decoder.read_text(encoding="utf-8")
        required_fragments = (
            "field.datatype = sensor_msgs::msg::PointField::FLOAT64",
            "const double rel_sec",
            "UnstructuredCombinedLayer",
        )
        for fragment in required_fragments:
            if fragment not in source:
                failures.append(f"decoder no longer contains {fragment!r}")

    return {
        "git": git_state(repository),
        "decoder_path": str(decoder),
        "decoder_sha256": decoder_sha256,
        "sdk_codec_path": str(sdk_codec),
        "decode_config_path": str(decode_config),
        "decode_config_sha256": (
            _sha256(decode_config) if decode_config.is_file() else None
        ),
        "integration": (
            "header-only SDK CombinedData/field registration; no duplicate "
            "raw-PCAP decoder and no incompatible SDK static libraries"
        ),
        "failures": failures,
    }


def audit_map(path: Path) -> dict[str, Any]:
    failures: list[str] = []
    header: dict[str, list[str]] = {}
    if not path.is_file():
        return {
            "path": str(path),
            "stage_scope": MAP_STAGE_SCOPE,
            "affects_stage_a_verdict": False,
            "failures": ["map file is missing"],
        }

    with path.open("rb") as stream:
        for _ in range(64):
            line = stream.readline()
            if not line:
                failures.append("PCD header ended before DATA")
                break
            try:
                decoded = line.decode("ascii").strip()
            except UnicodeDecodeError:
                failures.append("PCD header is not ASCII")
                break
            if not decoded or decoded.startswith("#"):
                continue
            pieces = decoded.split()
            header[pieces[0].upper()] = pieces[1:]
            if pieces[0].upper() == "DATA":
                break

    expected = {
        "FIELDS": ["x", "y", "z"],
        "SIZE": ["4", "4", "4"],
        "TYPE": ["F", "F", "F"],
        "COUNT": ["1", "1", "1"],
        "WIDTH": ["32494754"],
        "HEIGHT": ["1"],
        "POINTS": ["32494754"],
        "DATA": ["binary"],
    }
    for key, value in expected.items():
        if header.get(key) != value:
            failures.append(f"PCD {key} changed: {header.get(key)} != {value}")
    sha256 = _sha256(path)
    if sha256 != EXPECTED_MAP_SHA256:
        failures.append("laguna26_master_consistent.pcd checksum changed")
    return {
        "path": str(path),
        "stage_scope": MAP_STAGE_SCOPE,
        "affects_stage_a_verdict": False,
        "size_bytes": path.stat().st_size,
        "sha256": sha256,
        "header": header,
        "failures": failures,
    }


def apply_stage_gates(report: dict[str, Any]) -> dict[str, Any]:
    """Attach stage-specific verdicts without letting the map gate Stage A."""

    map_report = report["map"]
    map_report.setdefault("stage_scope", MAP_STAGE_SCOPE)
    map_report.setdefault("affects_stage_a_verdict", False)

    stage_a_failures = {
        name: list(report[name].get("failures", []))
        for name in STAGE_A_REQUIRED_AUDITS
        if report[name].get("failures")
    }
    stage_a_passed = not stage_a_failures
    map_failures = list(map_report.get("failures", []))
    report["stage_gates"] = {
        "stage_a": {
            "required_audits": list(STAGE_A_REQUIRED_AUDITS),
            "excluded_later_stage_audits": ["map"],
            "passed": stage_a_passed,
            "verdict": "PASS" if stage_a_passed else "FAIL",
            "failures_by_audit": stage_a_failures,
        },
        "stage_b_and_later": {
            "required_audits": ["map"],
            "passed": not map_failures,
            "verdict": "PASS" if not map_failures else "FAIL",
            "failures_by_audit": (
                {"map": map_failures} if map_failures else {}
            ),
        },
    }
    # Backward-compatible top-level fields are explicitly the Stage A gate.
    report["stage_a_passed"] = stage_a_passed
    report["passed"] = stage_a_passed
    report["verdict"] = "PASS" if stage_a_passed else "FAIL"
    return report


def parse_arguments(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bag",
        type=Path,
        default=Path(
            "/media/roar/data1/rosbags/Laguna/prep_bag/"
            "ls_jul_26_3lidar_decoded"
        ),
    )
    parser.add_argument(
        "--race-common",
        type=Path,
        default=Path("/home/roar/Documents/race_common"),
    )
    parser.add_argument(
        "--perception-ws",
        type=Path,
        default=Path("/home/roar/Documents/perception-ws"),
    )
    parser.add_argument(
        "--decode-config",
        type=Path,
        help=(
            "exact existing decoder YAML used for this decoded bag; "
            "defaults to perception-ws' Jul26 Laguna config"
        ),
    )
    parser.add_argument(
        "--map",
        type=Path,
        default=Path(
            "/media/roar/data1/rosbags/Laguna/maps/"
            "laguna26_master_consistent.pcd"
        ),
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path(
            "/home/roar/Documents/race_common/src/external/common/"
            "race_metadata/urdf/iac_car/av24.urdf"
        ),
    )
    parser.add_argument("--sample-frames", type=int, default=4)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def main() -> int:
    arguments = parse_arguments()
    report = {
        "contract": "Laguna Jul26 Stage A three-LiDAR",
        "race_common": git_state(arguments.race_common),
        "perception_ws": audit_perception_ws(
            arguments.perception_ws, arguments.decode_config
        ),
        "map": audit_map(arguments.map),
        "urdf": audit_urdf(arguments.urdf),
        "bag": audit_bag(arguments.bag, arguments.sample_frames),
    }
    apply_stage_gates(report)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if arguments.json_out:
        arguments.json_out.parent.mkdir(parents=True, exist_ok=True)
        arguments.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
