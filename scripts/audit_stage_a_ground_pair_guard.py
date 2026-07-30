#!/usr/bin/env python3
"""Pairwise audit of the Laguna Equation (1) observability adapter.

All three input bags must be produced from the same decoded-LiDAR seek window.
The zero-threshold reference is a frozen pre-change run, the baseline is the
current implementation with ``minimum_ground_pair_distance_m=0``, and the
guarded run uses the Laguna value of 0.005 m.  The two zero-threshold clouds
must be bit-for-bit identical.  Baseline/guarded semantic header stamps,
diagnostic support, and clustered XYZ membership are compared fail-closed.
Cluster labels are not compared directly for the guarded delta because a local
split/merge can deterministically renumber otherwise unchanged components.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys
from typing import Any, Mapping, Sequence

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


DIAGNOSTICS_TOPIC = "/lidar_detection/segmentation_diagnostics"
CLUSTERED_TOPIC = "/lidar_detection/clustered_non_ground_points"
GROUND_PAIR_OBSERVABILITY_POLICY = (
    "minimum_3d_connecting_vector_distance"
)
SENSORS = ("front", "left", "right")

LEGACY_TEMPORAL_CONTRACT = "legacy-header"
SCAN_END_TEMPORAL_CONTRACT = "scan-end-offset-v1"
TEMPORAL_CONTRACTS = (
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
)
SCAN_END_MAXIMUM_PAST_OFFSET_S = 0.12
SCAN_END_FUTURE_TOLERANCE_S = 1.0e-9

FLOAT32 = 7
INT32 = 5
LEGACY_CLUSTER_POINT_STEP = 16
SCAN_END_CLUSTER_POINT_STEP = 20
LEGACY_CLUSTER_FIELDS = (
    ("x", 0, FLOAT32, 1),
    ("y", 4, FLOAT32, 1),
    ("z", 8, FLOAT32, 1),
    ("label", 12, INT32, 1),
)
SCAN_END_CLUSTER_FIELDS = (
    *LEGACY_CLUSTER_FIELDS,
    ("relative_time_s", 16, FLOAT32, 1),
)


@dataclass(frozen=True)
class AuditThresholds:
    minimum_frames: int = 40
    baseline_distance_m: float = 0.0
    guarded_distance_m: float = 0.005
    maximum_guard_p95_fraction: float = 0.01
    maximum_guard_fraction: float = 0.02
    maximum_changed_xyz_p95_fraction: float = 0.01
    maximum_changed_xyz_fraction: float = 0.02
    maximum_zero_support_pixels: int = 0


@dataclass(frozen=True)
class RunFrame:
    diagnostic: Mapping[str, str]
    xyz: Counter[bytes]
    cloud_width: int
    cloud_data_sha256: str


def percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = probability * (len(ordered) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    fraction = index - lower
    return ordered[lower] + fraction * (
        ordered[upper] - ordered[lower]
    )


def _stamp_ns(message: Any) -> int:
    return (
        int(message.header.stamp.sec) * 1_000_000_000
        + int(message.header.stamp.nanosec)
    )


def _validate_temporal_contract(value: str) -> str:
    contract = str(value)
    if contract not in TEMPORAL_CONTRACTS:
        raise ValueError(
            f"unsupported Stage A temporal contract {contract!r}"
        )
    return contract


def _cluster_wire_contract(
    temporal_contract: str,
) -> tuple[int, tuple[tuple[str, int, int, int], ...]]:
    contract = _validate_temporal_contract(temporal_contract)
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        return SCAN_END_CLUSTER_POINT_STEP, SCAN_END_CLUSTER_FIELDS
    return LEGACY_CLUSTER_POINT_STEP, LEGACY_CLUSTER_FIELDS


def _validate_scan_end_relative_time_s(value: Any, context: str) -> float:
    relative_time_s = float(value)
    if not math.isfinite(relative_time_s):
        raise ValueError(f"{context}: relative_time_s must be finite")
    if relative_time_s > SCAN_END_FUTURE_TOLERANCE_S:
        raise ValueError(
            f"{context}: scan-end relative_time_s is in the future"
        )
    if (
        relative_time_s
        < -SCAN_END_MAXIMUM_PAST_OFFSET_S
        - SCAN_END_FUTURE_TOLERANCE_S
    ):
        raise ValueError(
            f"{context}: scan-end relative_time_s exceeds "
            "the maximum past offset"
        )
    return min(0.0, relative_time_s)


def _cluster_cloud_evidence(
    message: Any,
    temporal_contract: str,
    context: str,
) -> tuple[Counter[bytes], int, str]:
    contract = _validate_temporal_contract(temporal_contract)
    expected_point_step, expected_fields = _cluster_wire_contract(contract)
    actual_fields = tuple(
        (
            str(field.name),
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    )
    width = int(message.width)
    height = int(message.height)
    point_step = int(message.point_step)
    row_step = int(message.row_step)
    expected_row_step = width * expected_point_step
    if height != 1:
        raise ValueError(f"{context}: clustered cloud height must equal 1")
    if bool(message.is_bigendian):
        raise ValueError(f"{context}: clustered cloud must be little-endian")
    if not bool(message.is_dense):
        raise ValueError(
            f"{context}: clustered cloud must retain is_dense=true"
        )
    if actual_fields != expected_fields:
        raise ValueError(
            f"{context}: clustered cloud fields differ from the exact "
            f"{contract} publisher schema"
        )
    if point_step != expected_point_step:
        raise ValueError(
            f"{context}: {contract} clustered cloud point_step must equal "
            f"{expected_point_step}"
        )
    if row_step != expected_row_step:
        raise ValueError(
            f"{context}: clustered cloud row_step {row_step} != "
            f"{expected_row_step}"
        )
    if len(message.data) != expected_row_step:
        raise ValueError(
            f"{context}: clustered cloud data size {len(message.data)} != "
            f"{expected_row_step}"
        )

    payload = bytes(message.data)
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        for index in range(width):
            offset = index * expected_point_step + 16
            relative_time_s = struct.unpack_from("<f", payload, offset)[0]
            _validate_scan_end_relative_time_s(
                relative_time_s, f"{context} point={index}"
            )
    xyz = Counter(
        payload[offset : offset + 12]
        for offset in range(0, len(payload), expected_point_step)
    )
    return xyz, width, hashlib.sha256(payload).hexdigest()


def read_run(
    path: Path,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> dict[int, RunFrame]:
    contract = _validate_temporal_contract(temporal_contract)
    path = path.resolve()
    if not (path / "metadata.yaml").is_file():
        raise ValueError(f"finalized rosbag2 directory is missing: {path}")

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    expected = {
        DIAGNOSTICS_TOPIC: "diagnostic_msgs/msg/DiagnosticArray",
        CLUSTERED_TOPIC: "sensor_msgs/msg/PointCloud2",
    }
    for topic, message_type in expected.items():
        if types.get(topic) != message_type:
            raise ValueError(
                f"{path}: {topic} type {types.get(topic)!r} "
                f"!= {message_type!r}"
            )
    reader.set_filter(
        rosbag2_py.StorageFilter(topics=list(expected))
    )

    partial: dict[int, dict[str, Any]] = {}
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, get_message(types[topic]))
        stamp = _stamp_ns(message)
        frame = partial.setdefault(stamp, {})
        if topic == DIAGNOSTICS_TOPIC:
            if "diagnostic" in frame:
                raise ValueError(f"{path}: duplicate diagnostic stamp {stamp}")
            statuses = [
                status
                for status in message.status
                if status.name
                == "lidar_detection/point_cloud_segmentation"
            ]
            if len(statuses) != 1:
                raise ValueError(
                    f"{path}: stamp {stamp} has {len(statuses)} "
                    "segmentation statuses"
                )
            frame["diagnostic"] = {
                item.key: item.value for item in statuses[0].values
            }
        else:
            if "xyz" in frame:
                raise ValueError(f"{path}: duplicate cloud stamp {stamp}")
            xyz, cloud_width, cloud_data_sha256 = _cluster_cloud_evidence(
                message,
                contract,
                f"{path}: clustered cloud stamp {stamp}",
            )
            frame["xyz"] = xyz
            frame["cloud_width"] = cloud_width
            frame["cloud_data_sha256"] = cloud_data_sha256

    output: dict[int, RunFrame] = {}
    for stamp, frame in sorted(partial.items()):
        missing = {
            "diagnostic",
            "xyz",
            "cloud_width",
            "cloud_data_sha256",
        } - set(frame)
        if missing:
            raise ValueError(
                f"{path}: stamp {stamp} is incomplete: {sorted(missing)}"
            )
        output[stamp] = RunFrame(**frame)
    return output


def _integer(
    values: Mapping[str, str],
    key: str,
    failures: list[str],
    context: str,
) -> int | None:
    try:
        value = int(values[key])
    except (KeyError, TypeError, ValueError):
        failures.append(f"{context}: missing integer {key}")
        return None
    if value < 0:
        failures.append(f"{context}: negative integer {key}={value}")
        return None
    return value


def _distance(
    values: Mapping[str, str],
    failures: list[str],
    context: str,
) -> float | None:
    try:
        value = float(values["minimum_ground_pair_distance_m"])
    except (KeyError, TypeError, ValueError):
        failures.append(
            f"{context}: missing minimum_ground_pair_distance_m"
        )
        return None
    if not math.isfinite(value) or value < 0.0:
        failures.append(
            f"{context}: invalid minimum_ground_pair_distance_m={value}"
        )
        return None
    return value


def analyze_zero_threshold_compatibility(
    reference: Mapping[int, RunFrame],
    baseline: Mapping[int, RunFrame],
    minimum_frames: int,
) -> dict[str, Any]:
    """Require the current threshold-zero output to match its frozen reference."""

    failures: list[str] = []
    reference_stamps = list(reference)
    baseline_stamps = list(baseline)
    same_stamps = reference_stamps == baseline_stamps
    if not same_stamps:
        failures.append(
            "reference and current threshold-zero semantic stamp cohorts differ"
        )
    stamps = sorted(set(reference) & set(baseline))
    if len(stamps) < minimum_frames:
        failures.append(
            f"threshold-zero paired frames {len(stamps)} < {minimum_frames}"
        )

    mismatched_cloud_stamps: list[int] = []
    reference_cloud_hashes: list[str] = []
    baseline_cloud_hashes: list[str] = []
    for stamp in stamps:
        reference_frame = reference[stamp]
        baseline_frame = baseline[stamp]
        context = f"threshold-zero stamp {stamp}"
        for name, frame in (
            ("reference", reference_frame),
            ("current", baseline_frame),
        ):
            values = frame.diagnostic
            if (
                values.get("ground_pair_observability_policy")
                != GROUND_PAIR_OBSERVABILITY_POLICY
            ):
                failures.append(
                    f"{context} {name}: observability policy mismatch"
                )
            distance = _distance(values, failures, f"{context} {name}")
            if distance is not None and not math.isclose(
                distance, 0.0, rel_tol=0.0, abs_tol=1.0e-9
            ):
                failures.append(
                    f"{context} {name}: distance {distance} != 0.0"
                )

        reference_cloud_hashes.append(reference_frame.cloud_data_sha256)
        baseline_cloud_hashes.append(baseline_frame.cloud_data_sha256)
        if (
            reference_frame.cloud_width != baseline_frame.cloud_width
            or reference_frame.cloud_data_sha256
            != baseline_frame.cloud_data_sha256
        ):
            mismatched_cloud_stamps.append(stamp)

    bit_for_bit_identical = same_stamps and not mismatched_cloud_stamps
    if not bit_for_bit_identical:
        failures.append(
            "threshold-zero clustered PointCloud2 data are not bit-for-bit "
            "identical"
        )
    return {
        "accepted": not failures,
        "paired_frames": len(stamps),
        "same_semantic_stamp_cohort": same_stamps,
        "bit_for_bit_cloud_data_identical": bit_for_bit_identical,
        "mismatched_cloud_stamps": mismatched_cloud_stamps,
        "cloud_data_sequence_sha256": {
            "reference": hashlib.sha256(
                "".join(reference_cloud_hashes).encode("ascii")
            ).hexdigest(),
            "current": hashlib.sha256(
                "".join(baseline_cloud_hashes).encode("ascii")
            ).hexdigest(),
        },
        "failures": failures,
    }


def analyze_runs(
    baseline: Mapping[int, RunFrame],
    guarded: Mapping[int, RunFrame],
    thresholds: AuditThresholds = AuditThresholds(),
    *,
    zero_threshold_reference: Mapping[int, RunFrame] | None = None,
) -> dict[str, Any]:
    failures: list[str] = []
    if zero_threshold_reference is None:
        zero_compatibility = {
            "accepted": False,
            "paired_frames": 0,
            "same_semantic_stamp_cohort": False,
            "bit_for_bit_cloud_data_identical": False,
            "mismatched_cloud_stamps": [],
            "cloud_data_sequence_sha256": {
                "reference": None,
                "current": None,
            },
            "failures": ["zero-threshold reference run was not provided"],
        }
    else:
        zero_compatibility = analyze_zero_threshold_compatibility(
            zero_threshold_reference,
            baseline,
            thresholds.minimum_frames,
        )
    failures.extend(
        f"zero-threshold compatibility: {failure}"
        for failure in zero_compatibility["failures"]
    )
    baseline_stamps = list(baseline)
    guarded_stamps = list(guarded)
    same_stamps = baseline_stamps == guarded_stamps
    if not same_stamps:
        failures.append("baseline and guarded semantic stamp cohorts differ")
    stamps = sorted(set(baseline) & set(guarded))
    if len(stamps) < thresholds.minimum_frames:
        failures.append(
            f"paired frames {len(stamps)} < {thresholds.minimum_frames}"
        )

    guard_fractions: list[float] = []
    changed_xyz_fractions: list[float] = []
    per_sensor: dict[str, dict[str, int]] = {
        sensor: {
            "baseline_raw_slope_samples": 0,
            "guarded_raw_slope_samples": 0,
            "observed_guarded_pairs": 0,
            "zero_support_pixels": 0,
            "ground_point_delta": 0,
            "clustered_point_delta": 0,
            "cluster_delta": 0,
        }
        for sensor in SENSORS
    }
    removed_xyz_total = 0
    added_xyz_total = 0
    baseline_xyz_total = 0
    guarded_xyz_total = 0
    baseline_cloud_hashes: list[str] = []
    guarded_cloud_hashes: list[str] = []

    for stamp in stamps:
        baseline_frame = baseline[stamp]
        guarded_frame = guarded[stamp]
        baseline_values = baseline_frame.diagnostic
        guarded_values = guarded_frame.diagnostic
        context = f"stamp {stamp}"

        for name, values, expected_distance in (
            ("baseline", baseline_values, thresholds.baseline_distance_m),
            ("guarded", guarded_values, thresholds.guarded_distance_m),
        ):
            if (
                values.get("ground_pair_observability_policy")
                != GROUND_PAIR_OBSERVABILITY_POLICY
            ):
                failures.append(
                    f"{context} {name}: observability policy mismatch"
                )
            distance = _distance(values, failures, f"{context} {name}")
            if distance is not None and not math.isclose(
                distance,
                expected_distance,
                rel_tol=0.0,
                abs_tol=1.0e-9,
            ):
                failures.append(
                    f"{context} {name}: distance {distance} "
                    f"!= {expected_distance}"
                )

        for sensor in SENSORS:
            baseline_raw = _integer(
                baseline_values,
                f"{sensor}.raw_slope_samples",
                failures,
                f"{context} baseline",
            )
            guarded_raw = _integer(
                guarded_values,
                f"{sensor}.raw_slope_samples",
                failures,
                f"{context} guarded",
            )
            baseline_guarded = _integer(
                baseline_values,
                f"{sensor}."
                "observed_ground_pairs_below_minimum_distance",
                failures,
                f"{context} baseline",
            )
            guarded_pairs = _integer(
                guarded_values,
                f"{sensor}."
                "observed_ground_pairs_below_minimum_distance",
                failures,
                f"{context} guarded",
            )
            zero_support = _integer(
                guarded_values,
                f"{sensor}.ground_guard_zero_support_observed_pixels",
                failures,
                f"{context} guarded",
            )
            baseline_smoothed = _integer(
                baseline_values,
                f"{sensor}.smoothed_slope_samples",
                failures,
                f"{context} baseline",
            )
            guarded_smoothed = _integer(
                guarded_values,
                f"{sensor}.smoothed_slope_samples",
                failures,
                f"{context} guarded",
            )
            metrics = (
                baseline_raw,
                guarded_raw,
                baseline_guarded,
                guarded_pairs,
                zero_support,
                baseline_smoothed,
                guarded_smoothed,
            )
            if any(value is None for value in metrics):
                continue
            assert baseline_raw is not None
            assert guarded_raw is not None
            assert baseline_guarded is not None
            assert guarded_pairs is not None
            assert zero_support is not None
            assert baseline_smoothed is not None
            assert guarded_smoothed is not None
            if baseline_guarded != 0:
                failures.append(
                    f"{context} {sensor}: baseline guard count "
                    f"{baseline_guarded} != 0"
                )
            raw_reduction = baseline_raw - guarded_raw
            if raw_reduction < 0 or guarded_pairs < raw_reduction:
                failures.append(
                    f"{context} {sensor}: inconsistent guarded/raw counts"
                )
            denominator = guarded_raw + guarded_pairs
            if denominator <= 0:
                failures.append(
                    f"{context} {sensor}: no ground-pair observations"
                )
            else:
                guard_fractions.append(guarded_pairs / denominator)
            if baseline_smoothed != guarded_smoothed:
                failures.append(
                    f"{context} {sensor}: SG support count changed "
                    f"{baseline_smoothed}->{guarded_smoothed}"
                )

            totals = per_sensor[sensor]
            totals["baseline_raw_slope_samples"] += baseline_raw
            totals["guarded_raw_slope_samples"] += guarded_raw
            totals["observed_guarded_pairs"] += guarded_pairs
            totals["zero_support_pixels"] += zero_support
            for key, diagnostic_key in (
                ("ground_point_delta", "ground_points"),
                ("clustered_point_delta", "clustered_points"),
                ("cluster_delta", "clusters"),
            ):
                baseline_value = _integer(
                    baseline_values,
                    f"{sensor}.{diagnostic_key}",
                    failures,
                    f"{context} baseline",
                )
                guarded_value = _integer(
                    guarded_values,
                    f"{sensor}.{diagnostic_key}",
                    failures,
                    f"{context} guarded",
                )
                if baseline_value is not None and guarded_value is not None:
                    totals[key] += guarded_value - baseline_value

        removed = sum(
            (baseline_frame.xyz - guarded_frame.xyz).values()
        )
        added = sum((guarded_frame.xyz - baseline_frame.xyz).values())
        changed = removed + added
        denominator = max(baseline_frame.cloud_width, 1)
        changed_xyz_fractions.append(changed / denominator)
        removed_xyz_total += removed
        added_xyz_total += added
        baseline_xyz_total += baseline_frame.cloud_width
        guarded_xyz_total += guarded_frame.cloud_width
        baseline_cloud_hashes.append(baseline_frame.cloud_data_sha256)
        guarded_cloud_hashes.append(guarded_frame.cloud_data_sha256)

    guard_p95 = percentile(guard_fractions, 0.95)
    guard_maximum = max(guard_fractions) if guard_fractions else None
    changed_p95 = percentile(changed_xyz_fractions, 0.95)
    changed_maximum = (
        max(changed_xyz_fractions) if changed_xyz_fractions else None
    )
    zero_support_total = sum(
        values["zero_support_pixels"] for values in per_sensor.values()
    )
    checks = {
        "zero_threshold_bit_for_bit_compatibility": zero_compatibility[
            "accepted"
        ],
        "same_semantic_stamp_cohort": same_stamps,
        "minimum_paired_frames": len(stamps) >= thresholds.minimum_frames,
        "guard_p95_fraction": (
            guard_p95 is not None
            and guard_p95 <= thresholds.maximum_guard_p95_fraction
        ),
        "guard_maximum_fraction": (
            guard_maximum is not None
            and guard_maximum <= thresholds.maximum_guard_fraction
        ),
        "changed_xyz_p95_fraction": (
            changed_p95 is not None
            and changed_p95
            <= thresholds.maximum_changed_xyz_p95_fraction
        ),
        "changed_xyz_maximum_fraction": (
            changed_maximum is not None
            and changed_maximum
            <= thresholds.maximum_changed_xyz_fraction
        ),
        "zero_support_pixels": (
            zero_support_total
            <= thresholds.maximum_zero_support_pixels
        ),
        "diagnostic_contract": not failures,
    }
    for name, passed in checks.items():
        if not passed:
            failures.append(f"check failed: {name}")

    return {
        "schema_version": 2,
        "artifact_kind": "stage_a_ground_pair_observability_ab",
        "accepted": not failures,
        "paired_frames": len(stamps),
        "first_stamp_ns": stamps[0] if stamps else None,
        "last_stamp_ns": stamps[-1] if stamps else None,
        "thresholds": asdict(thresholds),
        "metrics": {
            "guard_fraction_p95": guard_p95,
            "guard_fraction_maximum": guard_maximum,
            "changed_xyz_fraction_p95": changed_p95,
            "changed_xyz_fraction_maximum": changed_maximum,
            "baseline_xyz_points": baseline_xyz_total,
            "guarded_xyz_points": guarded_xyz_total,
            "removed_xyz_points": removed_xyz_total,
            "added_xyz_points": added_xyz_total,
            "zero_support_pixels": zero_support_total,
            "per_sensor": per_sensor,
        },
        "cloud_data_sequence_sha256": {
            "baseline": hashlib.sha256(
                "".join(baseline_cloud_hashes).encode("ascii")
            ).hexdigest(),
            "guarded": hashlib.sha256(
                "".join(guarded_cloud_hashes).encode("ascii")
            ).hexdigest(),
        },
        "zero_threshold_compatibility": zero_compatibility,
        "checks": checks,
        "failures": failures,
    }


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _rate(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [0, 1]")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and non-negative"
        )
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and positive"
        )
    return parsed


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_window_contract(
    source_bag: Path,
    start_offset_s: float,
    duration_s: float,
    qos_profile: Path,
) -> dict[str, Any]:
    source_bag = source_bag.resolve()
    metadata = source_bag / "metadata.yaml"
    qos_profile = qos_profile.resolve()
    if not metadata.is_file():
        raise ValueError(
            f"source bag metadata is missing: {metadata}"
        )
    if not qos_profile.is_file():
        raise ValueError(
            f"QoS profile is missing: {qos_profile}"
        )
    mcap_files = sorted(source_bag.glob("*.mcap"))
    if not mcap_files:
        raise ValueError(f"source bag has no MCAP file: {source_bag}")
    return {
        "source_bag": str(source_bag),
        "start_offset_s": start_offset_s,
        "duration_s": duration_s,
        "metadata_sha256": _file_sha256(metadata),
        "mcap_files": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in mcap_files
        ],
        "qos_profile": str(qos_profile),
        "qos_profile_sha256": _file_sha256(qos_profile),
        "topics": [
            "/luminar_front/points",
            "/luminar_left/points",
            "/luminar_right/points",
        ],
    }


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("guarded", type=Path)
    parser.add_argument(
        "--zero-threshold-reference",
        type=Path,
        required=True,
        help=(
            "frozen pre-change threshold-zero bag that the current baseline "
            "must reproduce bit-for-bit"
        ),
    )
    parser.add_argument("--source-bag", type=Path, required=True)
    parser.add_argument(
        "--source-start-offset-s",
        type=_non_negative_float,
        required=True,
    )
    parser.add_argument(
        "--source-duration-s",
        type=_positive_float,
        required=True,
    )
    parser.add_argument("--qos-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--temporal-contract",
        choices=TEMPORAL_CONTRACTS,
        default=LEGACY_TEMPORAL_CONTRACT,
        help=(
            "legacy 16-byte clustered points or strict 20-byte scan-end "
            "points with per-point relative_time_s"
        ),
    )
    parser.add_argument(
        "--minimum-frames",
        type=_non_negative_int,
        default=AuditThresholds.minimum_frames,
    )
    parser.add_argument(
        "--maximum-guard-p95-fraction",
        type=_rate,
        default=AuditThresholds.maximum_guard_p95_fraction,
    )
    parser.add_argument(
        "--maximum-guard-fraction",
        type=_rate,
        default=AuditThresholds.maximum_guard_fraction,
    )
    parser.add_argument(
        "--maximum-changed-xyz-p95-fraction",
        type=_rate,
        default=AuditThresholds.maximum_changed_xyz_p95_fraction,
    )
    parser.add_argument(
        "--maximum-changed-xyz-fraction",
        type=_rate,
        default=AuditThresholds.maximum_changed_xyz_fraction,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = create_argument_parser().parse_args(argv)
    thresholds = AuditThresholds(
        minimum_frames=arguments.minimum_frames,
        maximum_guard_p95_fraction=(
            arguments.maximum_guard_p95_fraction
        ),
        maximum_guard_fraction=arguments.maximum_guard_fraction,
        maximum_changed_xyz_p95_fraction=(
            arguments.maximum_changed_xyz_p95_fraction
        ),
        maximum_changed_xyz_fraction=(
            arguments.maximum_changed_xyz_fraction
        ),
    )
    try:
        contract = _validate_temporal_contract(arguments.temporal_contract)
        report = analyze_runs(
            read_run(arguments.baseline, contract),
            read_run(arguments.guarded, contract),
            thresholds,
            zero_threshold_reference=read_run(
                arguments.zero_threshold_reference, contract
            ),
        )
        point_step, fields = _cluster_wire_contract(contract)
        report["temporal_contract"] = {
            "name": contract,
            "cluster_point_step": point_step,
            "cluster_fields": [list(field) for field in fields],
            "frame_header_reference": (
                "scan_end"
                if contract == SCAN_END_TEMPORAL_CONTRACT
                else "legacy_header"
            ),
        }
        report["source_window"] = source_window_contract(
            arguments.source_bag,
            arguments.source_start_offset_s,
            arguments.source_duration_s,
            arguments.qos_profile,
        )
        rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered, encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Stage A ground-pair guard audit error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(rendered)
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
