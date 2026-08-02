#!/usr/bin/env python3
"""Pairwise audit of the Laguna Equation (1) observability adapter.

All three input bags must be produced from the same decoded-LiDAR seek window
and final Stage-A binary.  The zero-threshold reference and baseline are two
independent repeatability runs of the final implementation with
``minimum_ground_pair_distance_m=0``; the guarded run uses the Laguna value of
0.005 m.  The two zero-threshold clouds must be bit-for-bit identical as a
final-config repeatability check.  Baseline/guarded semantic header stamps,
diagnostic support, and
clustered XYZ membership are compared fail-closed.  Cluster labels are not
compared directly for the guarded delta because a local split/merge can
deterministically renumber otherwise unchanged components.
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

# Keep the ground-pair replay provenance on the exact metadata-derived timing
# contract used by run_stage_b_windows.py.  These values describe the raw-bag
# warm-up, post-roll, and decoded-release clock headroom; they are operational
# replay inputs rather than advisory report fields.
RAW_PREFILL_S = 12.800412
RAW_POSTROLL_S = 2.199588
PREFILL_CLOCK_HEADROOM_S = 0.125
MIN_OBVIOUS_PAIR_OVERLAP_FRACTION = 0.90
POINTCLOUD2_TYPE = "sensor_msgs/msg/PointCloud2"
DECODED_TOPICS = (
    "/luminar_front/points",
    "/luminar_left/points",
    "/luminar_right/points",
)
RAW_TOPIC_TYPES = {
    "/localization/global/odom": "nav_msgs/msg/Odometry",
    "/bmp/actual_path": "nav_msgs/msg/Path",
    "/bmp/left_boundary": "nav_msgs/msg/Path",
    "/bmp/right_boundary": "nav_msgs/msg/Path",
}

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


@dataclass(frozen=True)
class BagTopicTimingSummary:
    message_type: str
    message_count: int
    serialization_format: str


@dataclass(frozen=True)
class BagTimingSummary:
    uri: str
    storage_identifier: str
    start_ns: int
    duration_ns: int
    message_count: int
    topics: Mapping[str, BagTopicTimingSummary]

    @property
    def end_ns(self) -> int:
        return self.start_ns + self.duration_ns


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


def analyze_zero_threshold_repeatability(
    reference: Mapping[int, RunFrame],
    baseline: Mapping[int, RunFrame],
    minimum_frames: int,
) -> dict[str, Any]:
    """Require two independent final-binary threshold-zero runs to match."""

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
        zero_repeatability = {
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
        zero_repeatability = analyze_zero_threshold_repeatability(
            zero_threshold_reference,
            baseline,
            thresholds.minimum_frames,
        )
    failures.extend(
        f"zero-threshold repeatability: {failure}"
        for failure in zero_repeatability["failures"]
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
        "zero_threshold_bit_for_bit_repeatability": zero_repeatability[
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
        "zero_threshold_repeatability": zero_repeatability,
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


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _same_float(value: Any, expected: float) -> bool:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return False
    parsed = _finite_number(value)
    return parsed is not None and math.isclose(
        parsed, expected, rel_tol=0.0, abs_tol=1.0e-12
    )


def _read_bag_timing_summary(path: Path) -> BagTimingSummary:
    """Read the exact MCAP metadata fields used by the window runner."""

    resolved = path.resolve()
    if not resolved.exists():
        raise ValueError(f"capture replay input is missing: {resolved}")
    try:
        metadata = rosbag2_py.Info().read_metadata(str(resolved), "mcap")
        topics: dict[str, BagTopicTimingSummary] = {}
        for item in getattr(metadata, "topics_with_message_count"):
            topic_metadata = getattr(item, "topic_metadata")
            name = str(getattr(topic_metadata, "name"))
            if name in topics:
                raise ValueError(f"duplicate topic metadata: {name}")
            topics[name] = BagTopicTimingSummary(
                message_type=str(getattr(topic_metadata, "type")),
                message_count=int(getattr(item, "message_count")),
                serialization_format=str(
                    getattr(topic_metadata, "serialization_format", "")
                ),
            )
        summary = BagTimingSummary(
            uri=str(resolved),
            storage_identifier=str(getattr(metadata, "storage_identifier")),
            start_ns=int(getattr(metadata, "starting_time").nanoseconds),
            duration_ns=int(getattr(metadata, "duration").nanoseconds),
            message_count=int(getattr(metadata, "message_count")),
            topics=topics,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            f"invalid capture replay metadata for {resolved}: {error}"
        ) from error
    except Exception as error:
        raise RuntimeError(
            f"failed to read finalized MCAP metadata from {resolved}: {error}"
        ) from error
    if summary.storage_identifier != "mcap":
        raise ValueError(
            f"capture replay input must use MCAP storage: {resolved} has "
            f"{summary.storage_identifier!r}"
        )
    if summary.duration_ns <= 0 or summary.message_count <= 0:
        raise ValueError(
            f"capture replay input metadata is empty or non-positive: {resolved}"
        )
    return summary


def _bag_timing_provenance(summary: BagTimingSummary) -> dict[str, Any]:
    return {
        "uri": summary.uri,
        "storage_identifier": summary.storage_identifier,
        "start_ns": summary.start_ns,
        "duration_ns": summary.duration_ns,
        "end_ns": summary.end_ns,
        "message_count": summary.message_count,
        "topics": {
            topic: {
                "message_type": entry.message_type,
                "message_count": entry.message_count,
                "serialization_format": entry.serialization_format,
            }
            for topic, entry in sorted(summary.topics.items())
        },
    }


def _require_replay_topic_contract(
    summary: BagTimingSummary,
    expected_types: Mapping[str, str],
    *,
    label: str,
) -> None:
    missing = sorted(set(expected_types) - set(summary.topics))
    empty = sorted(
        topic
        for topic in expected_types
        if topic in summary.topics
        and summary.topics[topic].message_count <= 0
    )
    wrong_types = {
        topic: summary.topics[topic].message_type
        for topic, expected_type in expected_types.items()
        if topic in summary.topics
        and summary.topics[topic].message_type != expected_type
    }
    if missing or empty or wrong_types:
        raise ValueError(
            f"{label} topic contract failed: missing={missing}, empty={empty}, "
            f"wrong_types={wrong_types}"
        )


def _recompute_capture_timing_contract(
    raw_bag: Path,
    decoded_bag: Path,
    decoded_offset_s: float,
    duration_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rebuild one runner timing contract and resolved window from metadata."""

    raw = _read_bag_timing_summary(raw_bag)
    decoded = _read_bag_timing_summary(decoded_bag)
    _require_replay_topic_contract(raw, RAW_TOPIC_TYPES, label="raw bag")
    _require_replay_topic_contract(
        decoded,
        {topic: POINTCLOUD2_TYPE for topic in DECODED_TOPICS},
        label="decoded bag",
    )
    unexpected_decoded_topics = sorted(
        set(decoded.topics) - set(DECODED_TOPICS)
    )
    if unexpected_decoded_topics:
        raise ValueError(
            "decoded bag must contain only the synchronized three-LiDAR "
            f"topics; unexpected={unexpected_decoded_topics}"
        )
    decoded_counts = tuple(
        decoded.topics[topic].message_count for topic in DECODED_TOPICS
    )
    if len(set(decoded_counts)) != 1:
        raise ValueError(
            "decoded three-LiDAR message counts differ: "
            + ", ".join(
                f"{topic}={count}"
                for topic, count in zip(
                    DECODED_TOPICS, decoded_counts, strict=True
                )
            )
        )
    decoded_count = decoded_counts[0]
    if decoded_count < 2:
        raise ValueError(
            "decoded bag needs at least two synchronized frames per LiDAR"
        )

    overlap_start_ns = max(raw.start_ns, decoded.start_ns)
    overlap_end_ns = min(raw.end_ns, decoded.end_ns)
    overlap_duration_ns = overlap_end_ns - overlap_start_ns
    if overlap_duration_ns <= 0:
        raise ValueError("raw and decoded capture bags have no timestamp overlap")
    overlap_fraction = overlap_duration_ns / min(
        raw.duration_ns, decoded.duration_ns
    )
    if overlap_fraction < MIN_OBVIOUS_PAIR_OVERLAP_FRACTION:
        raise ValueError(
            "raw and decoded capture bags are obviously mismatched: "
            f"overlap_fraction={overlap_fraction:.6f} < "
            f"{MIN_OBVIOUS_PAIR_OVERLAP_FRACTION:.2f}"
        )

    decoded_frame_period_ns = decoded.duration_ns / (decoded_count - 1)
    if not decoded_frame_period_ns > 0.0:
        raise ValueError("decoded frame period is non-positive")
    decoded_offset_ns = round(decoded_offset_s * 1.0e9)
    duration_ns = round(duration_s * 1.0e9)
    decoded_start_ns = decoded.start_ns + decoded_offset_ns
    decoded_end_ns = decoded_start_ns + duration_ns
    if decoded_start_ns < decoded.start_ns or decoded_end_ns > decoded.end_ns:
        raise ValueError("ground-pair capture window extends beyond decoded bag")

    prefill_ns = round(RAW_PREFILL_S * 1.0e9)
    postroll_ns = round(RAW_POSTROLL_S * 1.0e9)
    raw_start_ns = decoded_start_ns - prefill_ns
    raw_end_ns = decoded_end_ns + postroll_ns
    if raw_start_ns < raw.start_ns or raw_end_ns > raw.end_ns:
        raise ValueError(
            "ground-pair capture window lacks raw prefill/postroll coverage"
        )
    expected_frames = round(duration_ns / decoded_frame_period_ns)
    if expected_frames <= 0:
        raise ValueError("ground-pair capture window contains no LiDAR frames")

    timing_contract = {
        "source": "rosbag2 MCAP metadata",
        "raw": _bag_timing_provenance(raw),
        "decoded": _bag_timing_provenance(decoded),
        "overlap_start_ns": overlap_start_ns,
        "overlap_end_ns": overlap_end_ns,
        "overlap_fraction": overlap_fraction,
        "minimum_pair_overlap_fraction": MIN_OBVIOUS_PAIR_OVERLAP_FRACTION,
        "raw_prefill_s": RAW_PREFILL_S,
        "raw_postroll_s": RAW_POSTROLL_S,
        "decoded_frame_period_ns": decoded_frame_period_ns,
        "expected_frames": expected_frames,
    }
    window = {
        "decoded_offset_s": decoded_offset_s,
        "duration_s": duration_s,
        "raw_offset_s": (raw_start_ns - raw.start_ns) / 1.0e9,
        "decoded_nominal_start_ns": decoded_start_ns,
        "pause_clock_ns": decoded_start_ns
        + round(PREFILL_CLOCK_HEADROOM_S * 1.0e9),
        "raw_duration_s": (raw_end_ns - raw_start_ns) / 1.0e9,
        "expected_frames": expected_frames,
    }
    return timing_contract, window


GROUND_PAIR_DISTANCE_PARAMETER = (
    "segmentation.minimum_ground_pair_distance_m"
)
CAPTURE_REPORT_SCHEMA_VERSION = 1
CAPTURE_REPORT_ARTIFACT_KIND = "stage_b_window_replay_capture_report"


def _load_capture_report(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        report = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read capture report {resolved}: {error}") from error
    if not isinstance(report, dict):
        raise ValueError(f"capture report must contain an object: {resolved}")
    return report


def capture_report_provenance_contract(
    zero_threshold_reference_capture: Path,
    baseline_capture: Path,
    guarded_capture: Path,
    zero_threshold_reference: Path,
    baseline: Path,
    guarded: Path,
    source_bag: Path,
    start_offset_s: float,
    duration_s: float,
    segmentation_executable: Path,
    canonical_config: Path,
    baseline_distance_m: float = 0.0,
    guarded_distance_m: float = 0.005,
    minimum_frames: int = 40,
) -> dict[str, Any]:
    """Bind each artifact to the runner report that created it."""

    capture_paths = {
        "zero_threshold_reference": zero_threshold_reference_capture.resolve(),
        "baseline": baseline_capture.resolve(),
        "guarded": guarded_capture.resolve(),
    }
    if len(set(capture_paths.values())) != len(capture_paths):
        raise ValueError("ground-pair capture reports must be distinct files")
    artifact_paths = {
        "zero_threshold_reference": zero_threshold_reference.resolve(),
        "baseline": baseline.resolve(),
        "guarded": guarded.resolve(),
    }
    expected_overrides = {
        "zero_threshold_reference": baseline_distance_m,
        "baseline": baseline_distance_m,
        "guarded": guarded_distance_m,
    }
    expected_executable = segmentation_executable.resolve()
    expected_executable_hash = _file_sha256(expected_executable)
    expected_config = canonical_config.resolve()
    expected_config_hash = _file_sha256(expected_config)
    expected_source = source_bag.resolve()
    references: dict[str, Any] = {}
    shared_cohort: str | None = None
    timing_cache: dict[
        tuple[Path, Path], tuple[dict[str, Any], dict[str, Any]]
    ] = {}
    for role in ("zero_threshold_reference", "baseline", "guarded"):
        capture_path = capture_paths[role]
        if not capture_path.is_file():
            raise ValueError(f"ground-pair capture report is missing: {capture_path}")
        report = _load_capture_report(capture_path)
        if (
            report.get("schema_version") != CAPTURE_REPORT_SCHEMA_VERSION
            or report.get("artifact_kind") != CAPTURE_REPORT_ARTIFACT_KIND
            or report.get("pipeline") != "stage-b"
            or report.get("execution_mode") != "standalone"
            or report.get("capture_completed") is not True
            or report.get("execution_status") != "CAPTURE_COMPLETE"
            or report.get("accepted") is not True
        ):
            raise ValueError(f"{role} capture report is not an accepted capture")
        if Path(str(report.get("output_bag"))).resolve() != artifact_paths[role]:
            raise ValueError(f"{role} capture output bag does not match artifact")

        inputs = report.get("inputs")
        windows = report.get("windows")
        runtime = report.get("runtime_binding")
        if (
            not isinstance(inputs, dict)
            or not isinstance(windows, list)
            or len(windows) != 1
            or not isinstance(windows[0], dict)
            or not isinstance(runtime, dict)
        ):
            raise ValueError(f"{role} capture report is missing provenance fields")
        raw_bag = inputs.get("raw_bag")
        decoded_bag = inputs.get("decoded_bag")
        if (
            not isinstance(raw_bag, str)
            or not Path(raw_bag).is_absolute()
            or not isinstance(decoded_bag, str)
            or not Path(decoded_bag).is_absolute()
            or Path(decoded_bag).resolve() != expected_source
            or Path(raw_bag).resolve() == expected_source
        ):
            raise ValueError(f"{role} capture raw/decoded input binding is invalid")
        raw_path = Path(raw_bag).resolve()
        timing_key = (raw_path, expected_source)
        expected_timing = timing_cache.get(timing_key)
        if expected_timing is None:
            expected_timing = _recompute_capture_timing_contract(
                raw_path,
                expected_source,
                start_offset_s,
                duration_s,
            )
            timing_cache[timing_key] = expected_timing
        expected_timing_contract, expected_window = expected_timing
        if expected_window["expected_frames"] != minimum_frames:
            raise ValueError(
                "metadata-derived ground-pair frame count "
                f"{expected_window['expected_frames']} != {minimum_frames}"
            )
        window = windows[0]
        if window != expected_window:
            raise ValueError(
                f"{role} capture window does not match metadata-derived window"
            )

        timing_contract = inputs.get("timing_contract")
        if timing_contract != expected_timing_contract:
            raise ValueError(
                f"{role} capture timing contract does not match replay metadata"
            )

        config = runtime.get("segmentation_config")
        runtime_package = runtime.get("runtime_package")
        executable = (
            runtime_package.get("executables", {}).get("segmentation_node", {})
            if isinstance(runtime_package, dict)
            else {}
        )
        if (
            not isinstance(config, dict)
            or config.get("selection") != "explicit_override"
            or Path(str(config.get("resolved_path"))).resolve()
            != expected_config
            or config.get("sha256") != expected_config_hash
            or not isinstance(executable, dict)
            or Path(str(executable.get("resolved_path"))).resolve()
            != expected_executable
            or executable.get("sha256") != expected_executable_hash
        ):
            raise ValueError(f"{role} capture runtime binary/config binding failed")
        observed_overrides = runtime.get("stage_a_parameter_overrides")
        expected_override = expected_overrides[role]
        if (
            not isinstance(observed_overrides, dict)
            or set(observed_overrides) != {GROUND_PAIR_DISTANCE_PARAMETER}
            or not _same_float(
                observed_overrides.get(GROUND_PAIR_DISTANCE_PARAMETER),
                expected_override,
            )
        ):
            raise ValueError(f"{role} capture ground-pair override is invalid")
        launch_command = runtime.get("launch_command")
        expected_launch_command = [
            "ros2",
            "launch",
            "lidar_detection",
            "laguna_detection.launch.py",
            "use_sim_time:=true",
            f"stage_a_params_file:={expected_config}",
        ]
        vehicle_config = runtime.get("vehicle_detection_config")
        if not isinstance(vehicle_config, dict):
            raise ValueError(
                f"{role} capture vehicle-detection config binding is invalid"
            )
        vehicle_selection = vehicle_config.get("selection")
        if vehicle_selection == "explicit_override":
            vehicle_path = vehicle_config.get("resolved_path")
            if (
                not isinstance(vehicle_path, str)
                or not Path(vehicle_path).is_absolute()
            ):
                raise ValueError(
                    f"{role} capture vehicle-detection config binding is invalid"
                )
            expected_launch_command.append(
                f"stage_b_params_file:={Path(vehicle_path).resolve()}"
            )
        elif vehicle_selection != "installed_launch_default":
            raise ValueError(
                f"{role} capture vehicle-detection config binding is invalid"
            )
        expected_launch_command.append(
            "minimum_ground_pair_distance_m_override:="
            + repr(float(expected_override))
        )
        if launch_command != expected_launch_command:
            raise ValueError(f"{role} capture launch command override is invalid")

        cohort_payload = {
            "raw_bag": str(Path(raw_bag).resolve()),
            "decoded_bag": str(Path(decoded_bag).resolve()),
            "window": window,
            "timing_contract": timing_contract,
        }
        encoded_cohort = json.dumps(
            cohort_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        cohort_sha256 = hashlib.sha256(encoded_cohort).hexdigest()
        if shared_cohort is None:
            shared_cohort = cohort_sha256
        elif cohort_sha256 != shared_cohort:
            raise ValueError("ground-pair capture reports do not share one cohort")
        references[role] = {
            "path": str(capture_path),
            "sha256": _file_sha256(capture_path),
            "output_bag": str(artifact_paths[role]),
            "ground_pair_distance_m_override": expected_override,
        }

    return {
        "cohort_sha256": shared_cohort,
        "raw_bag": str(
            Path(
                _load_capture_report(capture_paths["baseline"])["inputs"][
                    "raw_bag"
                ]
            ).resolve()
        ),
        "decoded_bag": str(expected_source),
        "start_offset_s": start_offset_s,
        "duration_s": duration_s,
        "reports": references,
    }


def _artifact_directory_reference(
    path: Path,
    ground_pair_distance_m_override: float,
) -> dict[str, Any]:
    """Bind one finalized rosbag directory by a deterministic content manifest.

    The digest covers the relative name, byte size, and full-file SHA-256 of
    ``metadata.yaml`` plus every MCAP shard.  Hashing only metadata would not
    prove which point-cloud payload was audited, while storing the individual
    large-file digests in the report would make the acceptance contract more
    complicated than necessary.
    """

    resolved = path.resolve()
    metadata = resolved / "metadata.yaml"
    if not metadata.is_file():
        raise ValueError(
            f"ground-pair artifact metadata is missing: {metadata}"
        )
    mcap_files = sorted(resolved.glob("*.mcap"))
    if not mcap_files:
        raise ValueError(
            f"ground-pair artifact has no MCAP file: {resolved}"
        )
    files = sorted(
        [metadata, *mcap_files],
        key=lambda file: file.relative_to(resolved).as_posix(),
    )
    manifest = [
        {
            "path": file.relative_to(resolved).as_posix(),
            "size_bytes": file.stat().st_size,
            "sha256": _file_sha256(file),
        }
        for file in files
    ]
    encoded = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return {
        "path": str(resolved),
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "ground_pair_distance_m_override": (
            ground_pair_distance_m_override
        ),
    }


def runtime_provenance_contract(
    segmentation_executable: Path,
    canonical_config: Path,
    zero_threshold_reference: Path,
    baseline: Path,
    guarded: Path,
    baseline_distance_m: float = 0.0,
    guarded_distance_m: float = 0.005,
) -> dict[str, Any]:
    """Bind the current runtime and all three finalized A/B artifacts."""

    executable = segmentation_executable.resolve()
    config = canonical_config.resolve()
    if not executable.is_file():
        raise ValueError(
            f"segmentation executable is missing: {executable}"
        )
    if not config.is_file():
        raise ValueError(f"canonical config is missing: {config}")

    artifact_paths = {
        "zero_threshold_reference": zero_threshold_reference.resolve(),
        "baseline": baseline.resolve(),
        "guarded": guarded.resolve(),
    }
    if len(set(artifact_paths.values())) != len(artifact_paths):
        raise ValueError(
            "zero-threshold reference, baseline, and guarded artifacts "
            "must be distinct directories"
        )
    return {
        "segmentation_executable": {
            "path": str(executable),
            "sha256": _file_sha256(executable),
        },
        "canonical_config": {
            "path": str(config),
            "sha256": _file_sha256(config),
        },
        "artifacts": {
            "zero_threshold_reference": _artifact_directory_reference(
                artifact_paths["zero_threshold_reference"],
                baseline_distance_m,
            ),
            "baseline": _artifact_directory_reference(
                artifact_paths["baseline"], baseline_distance_m
            ),
            "guarded": _artifact_directory_reference(
                artifact_paths["guarded"], guarded_distance_m
            ),
        },
    }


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
            "independent final-binary threshold-zero repeatability bag that "
            "the second threshold-zero baseline must reproduce bit-for-bit"
        ),
    )
    parser.add_argument(
        "--zero-threshold-reference-capture-report",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--baseline-capture-report",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--guarded-capture-report",
        type=Path,
        required=True,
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
    parser.add_argument(
        "--segmentation-executable",
        type=Path,
        required=True,
        help=(
            "exact segmentation_node binary used for all three A/B runs; "
            "recorded by full-file SHA-256"
        ),
    )
    parser.add_argument(
        "--canonical-config",
        type=Path,
        required=True,
        help=(
            "canonical Laguna Stage-A YAML; the baseline threshold override "
            "is independently verified from its diagnostics"
        ),
    )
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
        report["runtime_provenance"] = runtime_provenance_contract(
            arguments.segmentation_executable,
            arguments.canonical_config,
            arguments.zero_threshold_reference,
            arguments.baseline,
            arguments.guarded,
            thresholds.baseline_distance_m,
            thresholds.guarded_distance_m,
        )
        report["runtime_provenance"]["capture_reports"] = (
            capture_report_provenance_contract(
                arguments.zero_threshold_reference_capture_report,
                arguments.baseline_capture_report,
                arguments.guarded_capture_report,
                arguments.zero_threshold_reference,
                arguments.baseline,
                arguments.guarded,
                arguments.source_bag,
                arguments.source_start_offset_s,
                arguments.source_duration_s,
                arguments.segmentation_executable,
                arguments.canonical_config,
                thresholds.baseline_distance_m,
                thresholds.guarded_distance_m,
                thresholds.minimum_frames,
            )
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
