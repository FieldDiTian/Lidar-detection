#!/usr/bin/env python3
"""Summarize and gate a Stage A Laguna segmentation replay recording.

This script is deliberately limited to performance and data-flow acceptance.
It does not estimate segmentation precision, recall, or any other perception
quality metric without independently labelled ground truth.

The input must be a finalized rosbag2 directory containing ``metadata.yaml``.
The bag is expected to record the Stage A diagnostic, latency, and visualization
topics. Input delivery is measured from the node's monotonic
``*.received_messages`` diagnostic counters; raw input topics are also reported
when they were included in the acceptance recording.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


DIAGNOSTIC_NAME = "lidar_detection/point_cloud_segmentation"
DIAGNOSTICS_TOPIC = "/lidar_detection/segmentation_diagnostics"
LATENCY_TOPIC = "/lidar_detection/segmentation_latency_ms"
CLOCK_TOPIC = "/clock"
PIXEL_COLLISION_POLICY = "highest_reflectance_unique_return"
COLUMN_HOLE_FILL_POLICY = (
    "nearest_same_column_non_empty_arithmetic_mean"
)
GROUND_PAIR_OBSERVABILITY_POLICY = (
    "minimum_3d_connecting_vector_distance"
)
LAGUNA_MINIMUM_GROUND_PAIR_DISTANCE_M = 0.005
INPUT_EXISTENCE_PROBABILITY_POLICY = (
    "sdk_existence_probability_minimum_uint8"
)
LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8 = 128
VERTICAL_GROUND_CLEANUP_POLICY = (
    "post_merge_thin_cluster_low_or_under_supported_reclassify_ground"
)
LAGUNA_MINIMUM_VERTICAL_SPAN_M = 0.03
LAGUNA_MAXIMUM_GROUND_HEIGHT_M = 0.40
LAGUNA_MINIMUM_ELEVATED_CLUSTER_POINTS = 3
REPORT_SCHEMA_VERSION = 4
NGRIR_OBSERVED_RECOVERY_POLICY = (
    "original_observed_return_supported_by_original_non_ground_"
    "same_final_bfs_label"
)
LAGUNA_NGRIR_OBSERVED_RECOVERY_MAX_RANGE_DELTA_M = 5.0
LAGUNA_NGRIR_OBSERVED_RECOVERY_MAX_SAME_LABEL_3D_DISTANCE_M = 1.0

INPUT_TOPICS = {
    "front": "/luminar_front/points",
    "left": "/luminar_left/points",
    "right": "/luminar_right/points",
}

VISUALIZATION_TOPICS = (
    "/lidar_detection/segmented_points",
    "/lidar_detection/non_ground_points",
    "/lidar_detection/cluster_markers",
)

EXPECTED_TOPIC_TYPES = {
    DIAGNOSTICS_TOPIC: "diagnostic_msgs/msg/DiagnosticArray",
    LATENCY_TOPIC: "std_msgs/msg/Float64",
    CLOCK_TOPIC: "rosgraph_msgs/msg/Clock",
}


@dataclass(frozen=True)
class Thresholds:
    """Acceptance limits for a nominal multi-second replay window."""

    min_input_messages: int = 50
    min_synchronized_sets: int = 50
    min_sync_rate: float = 0.95
    min_processing_rate: float = 0.95
    min_diagnostic_messages: int = 50
    min_latency_messages: int = 50
    min_visualization_messages: int = 1
    max_processing_queue_drops: int = 0
    max_processing_errors: int = 0
    max_algorithm_p95_ms: float = 100.0
    max_sync_skew_ms: float = 1.0
    expected_minimum_ground_pair_distance_m: float = (
        LAGUNA_MINIMUM_GROUND_PAIR_DISTANCE_M
    )
    max_observed_ground_pair_guard_p95_fraction: float = 0.01
    max_observed_ground_pair_guard_fraction: float = 0.02
    max_ground_guard_zero_support_observed_pixels: int = 0
    expected_minimum_vertical_span_m: float = (
        LAGUNA_MINIMUM_VERTICAL_SPAN_M
    )
    expected_maximum_ground_height_m: float = (
        LAGUNA_MAXIMUM_GROUND_HEIGHT_M
    )
    expected_minimum_elevated_cluster_points: int = (
        LAGUNA_MINIMUM_ELEVATED_CLUSTER_POINTS
    )
    expected_ngrir_observed_recovery_max_range_delta_m: float = (
        LAGUNA_NGRIR_OBSERVED_RECOVERY_MAX_RANGE_DELTA_M
    )
    expected_ngrir_observed_recovery_max_same_label_3d_distance_m: float = (
        LAGUNA_NGRIR_OBSERVED_RECOVERY_MAX_SAME_LABEL_3D_DISTANCE_M
    )
    minimum_vertical_cleanup_reclassified_clusters: int = 1


@dataclass(frozen=True)
class BagMetadata:
    path: Path
    storage_identifier: str
    duration_s: float
    total_message_count: int
    topic_counts: dict[str, int]
    topic_types: dict[str, str]


@dataclass(frozen=True)
class DiagnosticObservation:
    """One normalized DiagnosticStatus selected from a DiagnosticArray."""

    timestamp_ns: int
    level: int
    message: str
    values: dict[str, str]


@dataclass(frozen=True)
class BagObservations:
    latencies_ms: list[float]
    diagnostics: list[DiagnosticObservation]
    replay_clock_age_ms: list[float] = field(default_factory=list)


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
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and non-negative"
        )
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _rate(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("rate must be between 0 and 1")
    return parsed


def _require_mapping(value: Any, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be a mapping")
    return value


def _diagnostic_level(value: Any) -> int:
    """Normalize Jazzy's one-byte uint8 Python representation."""

    if isinstance(value, (bytes, bytearray)):
        if len(value) != 1:
            raise RuntimeError(
                f"invalid DiagnosticStatus level byte sequence: {value!r}"
            )
        return value[0]
    return int(value)


def load_metadata(bag_directory: Path) -> BagMetadata:
    """Load the stable topic/count portion of rosbag2 ``metadata.yaml``."""

    bag_directory = bag_directory.resolve()
    metadata_path = bag_directory / "metadata.yaml"
    if not bag_directory.is_dir():
        raise ValueError(f"rosbag2 directory does not exist: {bag_directory}")
    if not metadata_path.is_file():
        raise ValueError(f"rosbag2 metadata is missing: {metadata_path}")

    try:
        document = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read rosbag2 metadata: {error}") from error

    root = _require_mapping(document, "metadata document")
    info = _require_mapping(
        root.get("rosbag2_bagfile_information"),
        "rosbag2_bagfile_information",
    )
    duration = _require_mapping(info.get("duration"), "duration")
    try:
        duration_s = int(duration["nanoseconds"]) / 1.0e9
        total_count = int(info["message_count"])
        storage_identifier = str(info["storage_identifier"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid core rosbag2 metadata: {error}") from error

    topic_counts: dict[str, int] = {}
    topic_types: dict[str, str] = {}
    topic_entries = info.get("topics_with_message_count", [])
    if not isinstance(topic_entries, list):
        raise ValueError("topics_with_message_count must be a list")
    for entry in topic_entries:
        entry_map = _require_mapping(entry, "topic entry")
        topic_metadata = _require_mapping(
            entry_map.get("topic_metadata"), "topic_metadata"
        )
        try:
            name = str(topic_metadata["name"])
            message_type = str(topic_metadata["type"])
            count = int(entry_map["message_count"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid topic metadata: {error}") from error
        if count < 0:
            raise ValueError(f"negative message count for {name}")
        topic_counts[name] = count
        topic_types[name] = message_type

    return BagMetadata(
        path=bag_directory,
        storage_identifier=storage_identifier,
        duration_s=duration_s,
        total_message_count=total_count,
        topic_counts=topic_counts,
        topic_types=topic_types,
    )


def read_observations(metadata: BagMetadata) -> BagObservations:
    """Deserialize only the two small acceptance topics with rosbag2_py."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise RuntimeError(
            "ROS 2 Python modules are unavailable; source "
            "/opt/ros/jazzy/setup.bash before running this script"
        ) from error

    for topic, expected_type in EXPECTED_TOPIC_TYPES.items():
        actual_type = metadata.topic_types.get(topic)
        if actual_type is not None and actual_type != expected_type:
            raise RuntimeError(
                f"{topic} has type {actual_type}, expected {expected_type}"
            )

    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(
        uri=str(metadata.path),
        storage_id=metadata.storage_identifier,
    )
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    try:
        reader.open(storage_options, converter_options)
    except Exception as error:
        raise RuntimeError(f"cannot open rosbag2 recording: {error}") from error

    available_types = {
        topic.name: topic.type for topic in reader.get_all_topics_and_types()
    }
    message_classes: dict[str, Any] = {}
    for topic, expected_type in EXPECTED_TOPIC_TYPES.items():
        if topic in available_types:
            try:
                message_classes[topic] = get_message(available_types[topic])
            except (AttributeError, LookupError, RuntimeError) as error:
                raise RuntimeError(
                    f"cannot load ROS message type {available_types[topic]} "
                    f"for {topic}: {error}"
                ) from error

    latencies_ms: list[float] = []
    diagnostics: list[DiagnosticObservation] = []
    replay_clock_age_ms: list[float] = []
    current_clock_ns: int | None = None
    try:
        while reader.has_next():
            topic, serialized, timestamp_ns = reader.read_next()
            message_class = message_classes.get(topic)
            if message_class is None:
                continue
            message = deserialize_message(serialized, message_class)
            if topic == CLOCK_TOPIC:
                current_clock_ns = (
                    int(message.clock.sec) * 1_000_000_000
                    + int(message.clock.nanosec)
                )
                continue
            if topic == LATENCY_TOPIC:
                latency_ms = float(message.data)
                if not math.isfinite(latency_ms) or latency_ms < 0.0:
                    raise RuntimeError(
                        f"invalid algorithm latency {latency_ms!r} at "
                        f"{timestamp_ns}"
                    )
                latencies_ms.append(latency_ms)
                continue

            for status in message.status:
                if status.name != DIAGNOSTIC_NAME:
                    continue
                if current_clock_ns is not None:
                    header_ns = (
                        int(message.header.stamp.sec) * 1_000_000_000
                        + int(message.header.stamp.nanosec)
                    )
                    replay_clock_age_ms.append(
                        (current_clock_ns - header_ns) / 1.0e6
                    )
                diagnostics.append(
                    DiagnosticObservation(
                        timestamp_ns=int(timestamp_ns),
                        level=_diagnostic_level(status.level),
                        message=str(status.message),
                        values={
                            str(pair.key): str(pair.value)
                            for pair in status.values
                        },
                    )
                )
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"cannot deserialize acceptance recording: {error}"
        ) from error

    return BagObservations(
        latencies_ms=latencies_ms,
        diagnostics=diagnostics,
        replay_clock_age_ms=replay_clock_age_ms,
    )


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile, or ``None`` when empty."""

    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def latency_statistics(values: Sequence[float]) -> dict[str, Any]:
    """Return one consistent latency-statistics object."""

    return {
        "samples": len(values),
        "mean_ms": statistics.fmean(values) if values else None,
        "median_ms": statistics.median(values) if values else None,
        "p95_ms": percentile(values, 0.95),
        "maximum_ms": max(values) if values else None,
    }


def _phase_latency_statistics(
    diagnostics: Sequence[DiagnosticObservation],
) -> dict[str, Any]:
    keys = (
        "adapter_latency_ms",
        "segmentation_latency_ms",
        "sensor_processing_latency_ms",
        "motion_compensation_latency_ms",
        "merge_latency_ms",
        "unattributed_algorithm_latency_ms",
    )
    output: dict[str, Any] = {}
    for key in keys:
        samples = [
            value
            for diagnostic in diagnostics
            if (value := _parse_float(diagnostic.values, key)) is not None
        ]
        if samples:
            output[key.removesuffix("_latency_ms")] = latency_statistics(
                samples
            )
    contracts = sorted(
        {
            diagnostic.values["phase_timing_contract"]
            for diagnostic in diagnostics
            if "phase_timing_contract" in diagnostic.values
        }
    )
    output["contract"] = contracts[0] if len(contracts) == 1 else contracts
    return output


def _parse_counter(values: Mapping[str, str], key: str) -> int | None:
    raw_value = values.get(key)
    if raw_value is None:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        return None
    return value if value >= 0 else None


def _parse_float(values: Mapping[str, str], key: str) -> float | None:
    raw_value = values.get(key)
    if raw_value is None:
        return None
    try:
        value = float(raw_value)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _maximum_diagnostic_counter(
    diagnostics: Iterable[DiagnosticObservation], key: str
) -> int | None:
    parsed = [
        value
        for diagnostic in diagnostics
        if (value := _parse_counter(diagnostic.values, key)) is not None
    ]
    return max(parsed) if parsed else None


def _maximum_diagnostic_float(
    diagnostics: Iterable[DiagnosticObservation], key: str
) -> float | None:
    parsed = [
        value
        for diagnostic in diagnostics
        if (value := _parse_float(diagnostic.values, key)) is not None
    ]
    return max(parsed) if parsed else None


def _latest_complete_diagnostic(
    diagnostics: Sequence[DiagnosticObservation],
) -> DiagnosticObservation | None:
    required_keys = {
        "pixel_collision_policy",
        "column_hole_fill_policy",
        "front.received_messages",
        "left.received_messages",
        "right.received_messages",
        "synchronized_sets",
        "processed_sets",
        "processing_queue_drops",
        "processing_errors",
    }
    candidates = [
        diagnostic
        for diagnostic in diagnostics
        if required_keys.issubset(diagnostic.values)
    ]
    return max(candidates, key=lambda item: item.timestamp_ns) if candidates else None


def _paper_semantics(
    diagnostics: Sequence[DiagnosticObservation],
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Verify the strict Section III-A policy and point accounting per frame."""

    accounting_frames = 0
    policy_frames = 0
    observability_frames = 0
    failures: list[str] = []
    collision_total = 0
    discarded_total = 0
    observed_guarded_pair_total = 0
    zero_support_total = 0
    guarded_pair_fractions: list[float] = []
    for frame_index, diagnostic in enumerate(diagnostics):
        values = diagnostic.values
        try:
            minimum_pair_distance = float(
                values["minimum_ground_pair_distance_m"]
            )
        except (KeyError, TypeError, ValueError):
            minimum_pair_distance = None
        policies_match = (
            values.get("pixel_collision_policy") == PIXEL_COLLISION_POLICY
            and values.get("column_hole_fill_policy")
            == COLUMN_HOLE_FILL_POLICY
            and values.get("ground_pair_observability_policy")
            == GROUND_PAIR_OBSERVABILITY_POLICY
            and minimum_pair_distance is not None
            and math.isfinite(minimum_pair_distance)
            and math.isclose(
                minimum_pair_distance,
                thresholds.expected_minimum_ground_pair_distance_m,
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
        )
        if policies_match:
            policy_frames += 1
        else:
            failures.append(f"diagnostic {frame_index} policy mismatch")

        frame_accounting = True
        frame_observability = True
        for sensor in INPUT_TOPICS:
            valid = _parse_counter(values, f"{sensor}.valid_points")
            clustered = _parse_counter(values, f"{sensor}.clustered_points")
            ground = _parse_counter(values, f"{sensor}.ground_points")
            collisions = _parse_counter(values, f"{sensor}.pixel_collisions")
            discarded = _parse_counter(
                values, f"{sensor}.discarded_collision_points"
            )
            raw_slope_samples = _parse_counter(
                values, f"{sensor}.raw_slope_samples"
            )
            observed_guarded_pairs = _parse_counter(
                values,
                f"{sensor}."
                "observed_ground_pairs_below_minimum_distance",
            )
            zero_support = _parse_counter(
                values,
                f"{sensor}.ground_guard_zero_support_observed_pixels",
            )
            smoothed_slope_samples = _parse_counter(
                values, f"{sensor}.smoothed_slope_samples"
            )
            if (
                valid is None
                or clustered is None
                or ground is None
                or collisions is None
                or discarded is None
                or valid != clustered + ground + discarded
                or collisions != discarded
            ):
                frame_accounting = False
                failures.append(
                    f"diagnostic {frame_index} {sensor} accounting mismatch"
                )
                continue
            collision_total += collisions
            discarded_total += discarded
            if (
                raw_slope_samples is None
                or observed_guarded_pairs is None
                or zero_support is None
                or smoothed_slope_samples is None
                or raw_slope_samples + observed_guarded_pairs <= 0
                or smoothed_slope_samples <= 0
            ):
                frame_observability = False
                failures.append(
                    f"diagnostic {frame_index} {sensor} ground-pair "
                    "observability fields missing or invalid"
                )
                continue
            observed_guarded_pair_total += observed_guarded_pairs
            zero_support_total += zero_support
            guarded_pair_fractions.append(
                observed_guarded_pairs
                / (raw_slope_samples + observed_guarded_pairs)
            )
        if frame_accounting:
            accounting_frames += 1
        if frame_observability:
            observability_frames += 1

    return {
        "pixel_collision_policy": PIXEL_COLLISION_POLICY,
        "column_hole_fill_policy": COLUMN_HOLE_FILL_POLICY,
        "ground_pair_observability_policy": (
            GROUND_PAIR_OBSERVABILITY_POLICY
        ),
        "minimum_ground_pair_distance_m": (
            thresholds.expected_minimum_ground_pair_distance_m
        ),
        "diagnostic_frames": len(diagnostics),
        "policy_verified_frames": policy_frames,
        "accounting_verified_frames": accounting_frames,
        "observability_verified_frames": observability_frames,
        "pixel_collisions_total": collision_total,
        "discarded_collision_points_total": discarded_total,
        "observed_ground_pairs_below_minimum_distance_total": (
            observed_guarded_pair_total
        ),
        "ground_guard_zero_support_observed_pixels_total": (
            zero_support_total
        ),
        "observed_ground_pair_guard_fraction_p95": percentile(
            guarded_pair_fractions, 0.95
        ),
        "observed_ground_pair_guard_fraction_maximum": (
            max(guarded_pair_fractions)
            if guarded_pair_fractions
            else None
        ),
        "all_verified": (
            bool(diagnostics)
            and policy_frames == len(diagnostics)
            and accounting_frames == len(diagnostics)
            and observability_frames == len(diagnostics)
            and not failures
        ),
        "failures": failures,
    }


def _input_adapter(
    diagnostics: Sequence[DiagnosticObservation],
) -> dict[str, Any]:
    """Verify Laguna SDK input filtering without treating it as paper policy."""

    policy_frames = 0
    accounting_frames = 0
    rejected_total = 0
    failures: list[str] = []
    per_sensor = {
        sensor: {
            "input_points_total": 0,
            "valid_points_total": 0,
            "zero_or_negative_depth_total": 0,
            "non_finite_points_total": 0,
            "rejected_existence_probability_points_total": 0,
        }
        for sensor in INPUT_TOPICS
    }

    for frame_index, diagnostic in enumerate(diagnostics):
        values = diagnostic.values
        minimum_existence_probability = _parse_counter(
            values, "minimum_existence_probability_uint8"
        )
        policies_match = (
            values.get("input_existence_probability_policy")
            == INPUT_EXISTENCE_PROBABILITY_POLICY
            and minimum_existence_probability
            == LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8
        )
        if policies_match:
            policy_frames += 1
        else:
            failures.append(
                f"diagnostic {frame_index} input-adapter policy mismatch"
            )

        frame_accounting = True
        for sensor in INPUT_TOPICS:
            input_points = _parse_counter(
                values, f"{sensor}.input_points"
            )
            valid_points = _parse_counter(
                values, f"{sensor}.valid_points"
            )
            zero_or_negative_depth = _parse_counter(
                values, f"{sensor}.zero_or_negative_depth"
            )
            non_finite_points = _parse_counter(
                values, f"{sensor}.non_finite_points"
            )
            rejected_existence_probability = _parse_counter(
                values,
                f"{sensor}.rejected_existence_probability_points",
            )
            if (
                input_points is None
                or valid_points is None
                or zero_or_negative_depth is None
                or non_finite_points is None
                or rejected_existence_probability is None
                or input_points
                != (
                    valid_points
                    + zero_or_negative_depth
                    + non_finite_points
                    + rejected_existence_probability
                )
            ):
                frame_accounting = False
                failures.append(
                    f"diagnostic {frame_index} {sensor} input-adapter "
                    "accounting mismatch"
                )
                continue

            sensor_totals = per_sensor[sensor]
            sensor_totals["input_points_total"] += input_points
            sensor_totals["valid_points_total"] += valid_points
            sensor_totals[
                "zero_or_negative_depth_total"
            ] += zero_or_negative_depth
            sensor_totals["non_finite_points_total"] += non_finite_points
            sensor_totals[
                "rejected_existence_probability_points_total"
            ] += rejected_existence_probability
            rejected_total += rejected_existence_probability

        if frame_accounting:
            accounting_frames += 1

    rejection_activated = rejected_total > 0
    if diagnostics and not rejection_activated:
        failures.append(
            "existence-probability input rejection was not activated"
        )

    return {
        "scope": (
            "Laguna decoded SDK input adaptation; this policy and threshold "
            "are not parameters published by the paper."
        ),
        "input_existence_probability_policy": (
            INPUT_EXISTENCE_PROBABILITY_POLICY
        ),
        "minimum_existence_probability_uint8": (
            LAGUNA_MINIMUM_EXISTENCE_PROBABILITY_UINT8
        ),
        "diagnostic_frames": len(diagnostics),
        "policy_verified_frames": policy_frames,
        "accounting_verified_frames": accounting_frames,
        "rejected_existence_probability_points_total": rejected_total,
        "rejection_activated": rejection_activated,
        "per_sensor": per_sensor,
        "all_verified": (
            bool(diagnostics)
            and policy_frames == len(diagnostics)
            and accounting_frames == len(diagnostics)
            and rejection_activated
            and not failures
        ),
        "failures": failures,
    }


def _vertical_ground_cleanup(
    diagnostics: Sequence[DiagnosticObservation],
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Verify the Laguna post-merge ground-leakage cleanup per frame."""

    policy_frames = 0
    accounting_frames = 0
    candidate_clusters_total = 0
    output_clusters_total = 0
    reclassified_clusters_total = 0
    reclassified_points_total = 0
    failures: list[str] = []

    for frame_index, diagnostic in enumerate(diagnostics):
        values = diagnostic.values
        minimum_vertical_span = _parse_float(
            values, "merged_minimum_vertical_span_m"
        )
        maximum_ground_height = _parse_float(
            values, "merged_maximum_ground_height_m"
        )
        minimum_elevated_cluster_points = _parse_counter(
            values, "merged_minimum_elevated_cluster_points"
        )
        policy_matches = (
            values.get("merged_vertical_ground_cleanup_policy")
            == VERTICAL_GROUND_CLEANUP_POLICY
            and values.get("merged_vertical_ground_cleanup_enabled")
            == "true"
            and minimum_vertical_span is not None
            and maximum_ground_height is not None
            and minimum_elevated_cluster_points
            == thresholds.expected_minimum_elevated_cluster_points
            and math.isclose(
                minimum_vertical_span,
                thresholds.expected_minimum_vertical_span_m,
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
            and math.isclose(
                maximum_ground_height,
                thresholds.expected_maximum_ground_height_m,
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
        )
        if policy_matches:
            policy_frames += 1
        else:
            failures.append(
                f"diagnostic {frame_index} vertical-ground-cleanup "
                "policy mismatch"
            )

        candidate_clusters = _parse_counter(
            values,
            "merged_vertical_ground_cleanup_candidate_clusters",
        )
        output_clusters = _parse_counter(values, "merged_clusters")
        reclassified_clusters = _parse_counter(
            values,
            "merged_vertical_ground_cleanup_reclassified_clusters",
        )
        reclassified_points = _parse_counter(
            values,
            "merged_vertical_ground_cleanup_reclassified_points",
        )
        if (
            candidate_clusters is None
            or output_clusters is None
            or reclassified_clusters is None
            or reclassified_points is None
            or candidate_clusters
            != output_clusters + reclassified_clusters
        ):
            failures.append(
                f"diagnostic {frame_index} vertical-ground-cleanup "
                "accounting mismatch"
            )
            continue

        accounting_frames += 1
        candidate_clusters_total += candidate_clusters
        output_clusters_total += output_clusters
        reclassified_clusters_total += reclassified_clusters
        reclassified_points_total += reclassified_points

    activated = (
        reclassified_clusters_total
        >= thresholds.minimum_vertical_cleanup_reclassified_clusters
    )
    if diagnostics and not activated:
        failures.append(
            "vertical-ground cleanup did not reclassify any cluster"
        )

    return {
        "scope": (
            "Laguna post-merge ground-leakage adaptation; this policy and "
            "threshold are not parameters published by the paper."
        ),
        "policy": VERTICAL_GROUND_CLEANUP_POLICY,
        "enabled": True,
        "minimum_vertical_span_m": (
            thresholds.expected_minimum_vertical_span_m
        ),
        "maximum_ground_height_m": (
            thresholds.expected_maximum_ground_height_m
        ),
        "minimum_elevated_cluster_points": (
            thresholds.expected_minimum_elevated_cluster_points
        ),
        "diagnostic_frames": len(diagnostics),
        "policy_verified_frames": policy_frames,
        "accounting_verified_frames": accounting_frames,
        "candidate_clusters_total": candidate_clusters_total,
        "output_clusters_total": output_clusters_total,
        "reclassified_clusters_total": reclassified_clusters_total,
        "reclassified_points_total": reclassified_points_total,
        "activated": activated,
        "all_verified": (
            bool(diagnostics)
            and policy_frames == len(diagnostics)
            and accounting_frames == len(diagnostics)
            and activated
            and not failures
        ),
        "failures": failures,
    }


def _ngrir_observed_recovery(
    diagnostics: Sequence[DiagnosticObservation],
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Verify Laguna's measured-return NGRIR recovery contract per frame."""

    policy_frames = 0
    sensor_accounting_frames = 0
    merge_accounting_frames = 0
    failures: list[str] = []
    per_sensor = {
        sensor: {
            "repaired_observed_pixels_total": 0,
            "range_rejected_pixels_total": 0,
            "no_same_label_support_pixels_total": 0,
            "distance_rejected_pixels_total": 0,
            "recovered_observed_pixels_total": 0,
            "hash_voxels_total": 0,
            "hash_voxels_maximum": 0,
            "exact_distance_checks_total": 0,
            "exact_distance_checks_maximum": 0,
        }
        for sensor in INPUT_TOPICS
    }
    merged_recovered_total = 0
    merged_retained_total = 0
    merged_reclassified_total = 0

    for frame_index, diagnostic in enumerate(diagnostics):
        values = diagnostic.values
        maximum_range_delta = _parse_float(
            values, "ngrir_observed_recovery_max_range_delta_m"
        )
        maximum_same_label_distance = _parse_float(
            values,
            "ngrir_observed_recovery_max_same_label_3d_distance_m",
        )
        policy_matches = (
            values.get("ngrir_observed_recovery_policy")
            == NGRIR_OBSERVED_RECOVERY_POLICY
            and values.get("ngrir_observed_recovery_enabled") == "true"
            and maximum_range_delta is not None
            and math.isclose(
                maximum_range_delta,
                thresholds.expected_ngrir_observed_recovery_max_range_delta_m,
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
            and maximum_same_label_distance is not None
            and math.isclose(
                maximum_same_label_distance,
                thresholds
                .expected_ngrir_observed_recovery_max_same_label_3d_distance_m,
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
        )
        if policy_matches:
            policy_frames += 1
        else:
            failures.append(
                f"diagnostic {frame_index} NGRIR observed-recovery "
                "policy mismatch"
            )

        frame_sensor_accounting = True
        frame_recovered_total = 0
        for sensor in INPUT_TOPICS:
            repaired = _parse_counter(
                values, f"{sensor}.ngrir_repaired_observed_pixels"
            )
            range_rejected = _parse_counter(
                values,
                f"{sensor}.ngrir_observed_recovery_range_rejected_pixels",
            )
            no_support = _parse_counter(
                values,
                f"{sensor}.ngrir_observed_recovery_no_same_label_support_pixels",
            )
            distance_rejected = _parse_counter(
                values,
                f"{sensor}.ngrir_observed_recovery_distance_rejected_pixels",
            )
            recovered = _parse_counter(
                values, f"{sensor}.ngrir_recovered_observed_pixels"
            )
            hash_voxels = _parse_counter(
                values, f"{sensor}.ngrir_observed_recovery_hash_voxels"
            )
            exact_distance_checks = _parse_counter(
                values,
                f"{sensor}.ngrir_observed_recovery_exact_distance_checks",
            )
            if (
                repaired is None
                or range_rejected is None
                or no_support is None
                or distance_rejected is None
                or recovered is None
                or hash_voxels is None
                or exact_distance_checks is None
                or repaired
                != (
                    range_rejected
                    + no_support
                    + distance_rejected
                    + recovered
                )
            ):
                frame_sensor_accounting = False
                failures.append(
                    f"diagnostic {frame_index} {sensor} NGRIR "
                    "observed-recovery accounting mismatch"
                )
                continue

            totals = per_sensor[sensor]
            totals["repaired_observed_pixels_total"] += repaired
            totals["range_rejected_pixels_total"] += range_rejected
            totals["no_same_label_support_pixels_total"] += no_support
            totals["distance_rejected_pixels_total"] += distance_rejected
            totals["recovered_observed_pixels_total"] += recovered
            frame_recovered_total += recovered
            totals["hash_voxels_total"] += hash_voxels
            totals["hash_voxels_maximum"] = max(
                totals["hash_voxels_maximum"], hash_voxels
            )
            totals["exact_distance_checks_total"] += exact_distance_checks
            totals["exact_distance_checks_maximum"] = max(
                totals["exact_distance_checks_maximum"],
                exact_distance_checks,
            )
        if frame_sensor_accounting:
            sensor_accounting_frames += 1

        merged_recovered = _parse_counter(
            values, "merged_ngrir_recovered_input_points"
        )
        merged_retained = _parse_counter(
            values,
            "merged_vertical_ground_cleanup_retained_ngrir_recovered_points",
        )
        merged_reclassified = _parse_counter(
            values,
            "merged_vertical_ground_cleanup_reclassified_ngrir_recovered_points",
        )
        if (
            merged_recovered is None
            or merged_retained is None
            or merged_reclassified is None
            or not frame_sensor_accounting
            or merged_recovered != frame_recovered_total
            or merged_recovered != merged_retained + merged_reclassified
        ):
            failures.append(
                f"diagnostic {frame_index} merged NGRIR observed-recovery "
                "accounting mismatch"
            )
        else:
            merge_accounting_frames += 1
            merged_recovered_total += merged_recovered
            merged_retained_total += merged_retained
            merged_reclassified_total += merged_reclassified

    recovered_total = sum(
        totals["recovered_observed_pixels_total"]
        for totals in per_sensor.values()
    )
    hash_voxels_total = sum(
        totals["hash_voxels_total"] for totals in per_sensor.values()
    )
    exact_distance_checks_total = sum(
        totals["exact_distance_checks_total"]
        for totals in per_sensor.values()
    )
    activated = recovered_total > 0
    if diagnostics and not activated:
        failures.append(
            "NGRIR observed-return recovery did not recover any point"
        )

    return {
        "scope": (
            "Laguna measured-return adapter for the paper's synthetic NGRIR "
            "repair; recovered points retain their original XYZ/range."
        ),
        "policy": NGRIR_OBSERVED_RECOVERY_POLICY,
        "enabled": True,
        "max_range_delta_m": (
            thresholds.expected_ngrir_observed_recovery_max_range_delta_m
        ),
        "max_same_label_3d_distance_m": (
            thresholds
            .expected_ngrir_observed_recovery_max_same_label_3d_distance_m
        ),
        "diagnostic_frames": len(diagnostics),
        "policy_verified_frames": policy_frames,
        "sensor_accounting_verified_frames": sensor_accounting_frames,
        "merge_accounting_verified_frames": merge_accounting_frames,
        "recovered_observed_pixels_total": recovered_total,
        "hash_voxels_total": hash_voxels_total,
        "hash_voxels_maximum": max(
            (totals["hash_voxels_maximum"] for totals in per_sensor.values()),
            default=0,
        ),
        "exact_distance_checks_total": exact_distance_checks_total,
        "exact_distance_checks_maximum": max(
            (
                totals["exact_distance_checks_maximum"]
                for totals in per_sensor.values()
            ),
            default=0,
        ),
        "merged_recovered_input_points_total": merged_recovered_total,
        "cleanup_retained_recovered_points_total": merged_retained_total,
        "cleanup_reclassified_recovered_points_total": (
            merged_reclassified_total
        ),
        "activated": activated,
        "per_sensor": per_sensor,
        "all_verified": (
            bool(diagnostics)
            and policy_frames == len(diagnostics)
            and sensor_accounting_frames == len(diagnostics)
            and merge_accounting_frames == len(diagnostics)
            and activated
            and not failures
        ),
        "failures": failures,
    }


def _check(
    checks: dict[str, dict[str, Any]],
    failures: list[str],
    name: str,
    actual: int | float | None,
    operator: str,
    threshold: int | float,
    passed: bool,
    failure: str,
) -> None:
    checks[name] = {
        "actual": actual,
        "operator": operator,
        "threshold": threshold,
        "passed": passed,
    }
    if not passed:
        failures.append(failure)


def build_summary(
    metadata: BagMetadata,
    observations: BagObservations,
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Build the JSON-compatible summary and all acceptance decisions."""

    diagnostics = observations.diagnostics
    final_diagnostic = _latest_complete_diagnostic(diagnostics)
    final_values = final_diagnostic.values if final_diagnostic else {}

    node_input_counts = {
        sensor: _parse_counter(final_values, f"{sensor}.received_messages")
        for sensor in INPUT_TOPICS
    }
    recorded_input_counts = {
        sensor: metadata.topic_counts.get(topic, 0)
        for sensor, topic in INPUT_TOPICS.items()
    }
    output_counts = {
        topic: metadata.topic_counts.get(topic, 0)
        for topic in (
            *VISUALIZATION_TOPICS,
            DIAGNOSTICS_TOPIC,
            LATENCY_TOPIC,
        )
    }

    synchronized_sets = _parse_counter(final_values, "synchronized_sets")
    processed_sets = _parse_counter(final_values, "processed_sets")
    processing_queue_drops = _maximum_diagnostic_counter(
        diagnostics, "processing_queue_drops"
    )
    processing_errors = _maximum_diagnostic_counter(
        diagnostics, "processing_errors"
    )
    maximum_queue_depth = _maximum_diagnostic_counter(
        diagnostics, "maximum_processing_queue_depth"
    )
    maximum_sync_skew_ms = _maximum_diagnostic_float(
        diagnostics, "maximum_sync_skew_ms"
    )

    known_input_counts = [
        count for count in node_input_counts.values() if count is not None
    ]
    minimum_input_count = (
        min(known_input_counts)
        if len(known_input_counts) == len(INPUT_TOPICS)
        else None
    )
    maximum_input_count = (
        max(known_input_counts)
        if len(known_input_counts) == len(INPUT_TOPICS)
        else None
    )
    input_balance_rate = (
        minimum_input_count / maximum_input_count
        if minimum_input_count is not None
        and maximum_input_count is not None
        and maximum_input_count > 0
        else None
    )
    sync_rate = (
        synchronized_sets / maximum_input_count
        if synchronized_sets is not None
        and maximum_input_count is not None
        and maximum_input_count > 0
        else None
    )
    processing_rate = (
        processed_sets / synchronized_sets
        if processed_sets is not None
        and synchronized_sets is not None
        and synchronized_sets > 0
        else None
    )

    latencies = observations.latencies_ms
    algorithm_latency_statistics = latency_statistics(latencies)
    phase_latency_statistics = _phase_latency_statistics(diagnostics)
    replay_clock_age_statistics = latency_statistics(
        observations.replay_clock_age_ms
    )

    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    paper_semantics = _paper_semantics(diagnostics, thresholds)
    input_adapter = _input_adapter(diagnostics)
    ngrir_observed_recovery = _ngrir_observed_recovery(
        diagnostics, thresholds
    )
    vertical_ground_cleanup = _vertical_ground_cleanup(
        diagnostics, thresholds
    )
    for sensor, count in node_input_counts.items():
        _check(
            checks,
            failures,
            f"{sensor}_input_messages",
            count,
            ">=",
            thresholds.min_input_messages,
            count is not None and count >= thresholds.min_input_messages,
            f"{sensor} node input count is missing or below "
            f"{thresholds.min_input_messages}: {count}",
        )

    _check(
        checks,
        failures,
        "synchronized_sets",
        synchronized_sets,
        ">=",
        thresholds.min_synchronized_sets,
        synchronized_sets is not None
        and synchronized_sets >= thresholds.min_synchronized_sets,
        "synchronized set count is missing or below "
        f"{thresholds.min_synchronized_sets}: {synchronized_sets}",
    )
    _check(
        checks,
        failures,
        "sync_rate",
        sync_rate,
        ">=",
        thresholds.min_sync_rate,
        sync_rate is not None and sync_rate >= thresholds.min_sync_rate,
        f"synchronization rate is missing or below "
        f"{thresholds.min_sync_rate:.3f}: {sync_rate}",
    )
    _check(
        checks,
        failures,
        "processing_rate",
        processing_rate,
        ">=",
        thresholds.min_processing_rate,
        processing_rate is not None
        and processing_rate >= thresholds.min_processing_rate,
        f"processing rate is missing or below "
        f"{thresholds.min_processing_rate:.3f}: {processing_rate}",
    )
    _check(
        checks,
        failures,
        "diagnostic_messages",
        output_counts[DIAGNOSTICS_TOPIC],
        ">=",
        thresholds.min_diagnostic_messages,
        output_counts[DIAGNOSTICS_TOPIC]
        >= thresholds.min_diagnostic_messages,
        f"recorded diagnostic count is below "
        f"{thresholds.min_diagnostic_messages}: "
        f"{output_counts[DIAGNOSTICS_TOPIC]}",
    )
    _check(
        checks,
        failures,
        "latency_messages",
        output_counts[LATENCY_TOPIC],
        ">=",
        thresholds.min_latency_messages,
        output_counts[LATENCY_TOPIC] >= thresholds.min_latency_messages,
        f"recorded latency count is below {thresholds.min_latency_messages}: "
        f"{output_counts[LATENCY_TOPIC]}",
    )
    for topic in VISUALIZATION_TOPICS:
        count = output_counts[topic]
        _check(
            checks,
            failures,
            f"recorded_{topic.rsplit('/', maxsplit=1)[-1]}",
            count,
            ">=",
            thresholds.min_visualization_messages,
            count >= thresholds.min_visualization_messages,
            f"recorded output {topic} count is below "
            f"{thresholds.min_visualization_messages}: {count}",
        )

    _check(
        checks,
        failures,
        "processing_queue_drops",
        processing_queue_drops,
        "<=",
        thresholds.max_processing_queue_drops,
        processing_queue_drops is not None
        and processing_queue_drops <= thresholds.max_processing_queue_drops,
        f"processing queue drops are missing or exceed "
        f"{thresholds.max_processing_queue_drops}: {processing_queue_drops}",
    )
    _check(
        checks,
        failures,
        "processing_errors",
        processing_errors,
        "<=",
        thresholds.max_processing_errors,
        processing_errors is not None
        and processing_errors <= thresholds.max_processing_errors,
        f"processing errors are missing or exceed "
        f"{thresholds.max_processing_errors}: {processing_errors}",
    )
    latency_p95_ms = algorithm_latency_statistics["p95_ms"]
    _check(
        checks,
        failures,
        "algorithm_latency_p95_ms",
        latency_p95_ms,
        "<=",
        thresholds.max_algorithm_p95_ms,
        latency_p95_ms is not None
        and latency_p95_ms <= thresholds.max_algorithm_p95_ms,
        f"algorithm latency p95 is missing or exceeds "
        f"{thresholds.max_algorithm_p95_ms:.3f} ms: {latency_p95_ms}",
    )
    _check(
        checks,
        failures,
        "maximum_sync_skew_ms",
        maximum_sync_skew_ms,
        "<=",
        thresholds.max_sync_skew_ms,
        maximum_sync_skew_ms is not None
        and maximum_sync_skew_ms <= thresholds.max_sync_skew_ms,
        f"maximum synchronization skew is missing or exceeds "
        f"{thresholds.max_sync_skew_ms:.3f} ms: {maximum_sync_skew_ms}",
    )

    error_diagnostic_count = sum(
        diagnostic.level >= 2 for diagnostic in diagnostics
    )
    _check(
        checks,
        failures,
        "error_diagnostic_messages",
        error_diagnostic_count,
        "<=",
        0,
        error_diagnostic_count == 0,
        f"recording contains {error_diagnostic_count} ERROR diagnostics",
    )
    _check(
        checks,
        failures,
        "decoded_sdk_input_adapter",
        input_adapter["all_verified"],
        "==",
        True,
        input_adapter["all_verified"] is True,
        "decoded SDK existence-probability input-adapter diagnostics are "
        f"incomplete or inconsistent: {input_adapter['failures']}",
    )
    _check(
        checks,
        failures,
        "laguna_ngrir_observed_recovery",
        ngrir_observed_recovery["all_verified"],
        "==",
        True,
        ngrir_observed_recovery["all_verified"] is True,
        "Laguna NGRIR observed-return recovery diagnostics are incomplete "
        f"or inconsistent: {ngrir_observed_recovery['failures']}",
    )
    _check(
        checks,
        failures,
        "laguna_vertical_ground_cleanup",
        vertical_ground_cleanup["all_verified"],
        "==",
        True,
        vertical_ground_cleanup["all_verified"] is True,
        "Laguna post-merge vertical-ground-cleanup diagnostics are "
        "incomplete or inconsistent: "
        f"{vertical_ground_cleanup['failures']}",
    )
    _check(
        checks,
        failures,
        "strict_paper_semantics",
        paper_semantics["all_verified"],
        "==",
        True,
        paper_semantics["all_verified"] is True,
        "strict Section III-A policy/accounting diagnostics are incomplete "
        f"or inconsistent: {paper_semantics['failures']}",
    )
    guard_p95_fraction = paper_semantics[
        "observed_ground_pair_guard_fraction_p95"
    ]
    _check(
        checks,
        failures,
        "observed_ground_pair_guard_p95_fraction",
        guard_p95_fraction,
        "<=",
        thresholds.max_observed_ground_pair_guard_p95_fraction,
        guard_p95_fraction is not None
        and guard_p95_fraction
        <= thresholds.max_observed_ground_pair_guard_p95_fraction,
        "observed ground-pair guard p95 fraction is missing or exceeds "
        f"{thresholds.max_observed_ground_pair_guard_p95_fraction:.3f}: "
        f"{guard_p95_fraction}",
    )
    guard_maximum_fraction = paper_semantics[
        "observed_ground_pair_guard_fraction_maximum"
    ]
    _check(
        checks,
        failures,
        "observed_ground_pair_guard_maximum_fraction",
        guard_maximum_fraction,
        "<=",
        thresholds.max_observed_ground_pair_guard_fraction,
        guard_maximum_fraction is not None
        and guard_maximum_fraction
        <= thresholds.max_observed_ground_pair_guard_fraction,
        "observed ground-pair guard maximum fraction is missing or exceeds "
        f"{thresholds.max_observed_ground_pair_guard_fraction:.3f}: "
        f"{guard_maximum_fraction}",
    )
    zero_support_total = paper_semantics[
        "ground_guard_zero_support_observed_pixels_total"
    ]
    _check(
        checks,
        failures,
        "ground_guard_zero_support_observed_pixels",
        zero_support_total,
        "<=",
        thresholds.max_ground_guard_zero_support_observed_pixels,
        zero_support_total
        <= thresholds.max_ground_guard_zero_support_observed_pixels,
        "ground-pair guard produced unsupported observed pixels: "
        f"{zero_support_total}",
    )

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "acceptance_scope": {
            "performance_and_data_flow": True,
            "perception_quality_ground_truth_evaluated": False,
            "note": (
                "This report does not claim segmentation precision, recall, "
                "or Section V perception-quality results without independent "
                "labelled ground truth."
            ),
        },
        "source_bag": {
            "path": str(metadata.path),
            "storage_identifier": metadata.storage_identifier,
            "duration_s": metadata.duration_s,
            "total_message_count": metadata.total_message_count,
        },
        "topic_counts": {
            "all_recorded_topics": dict(sorted(metadata.topic_counts.items())),
            "raw_input_topics_recorded": recorded_input_counts,
            "node_input_counters": node_input_counts,
            "required_outputs_recorded": output_counts,
        },
        "data_flow": {
            "synchronized_sets": synchronized_sets,
            "processed_sets": processed_sets,
            "input_balance_rate": input_balance_rate,
            "sync_rate": sync_rate,
            "processing_rate": processing_rate,
            "processing_queue_drops": processing_queue_drops,
            "processing_errors": processing_errors,
            "maximum_processing_queue_depth": maximum_queue_depth,
            "maximum_sync_skew_ms": maximum_sync_skew_ms,
            "diagnostic_observations_deserialized": len(diagnostics),
            "error_diagnostic_messages": error_diagnostic_count,
        },
        "algorithm_latency": algorithm_latency_statistics,
        "phase_latency": phase_latency_statistics,
        "replay_clock_to_output_stamp_age": {
            **replay_clock_age_statistics,
            "scope": (
                "offline replay only; diagnostic header is the common "
                "deskew reference stamp"
            ),
        },
        "input_adapter": input_adapter,
        "ngrir_observed_recovery": ngrir_observed_recovery,
        "vertical_ground_cleanup": vertical_ground_cleanup,
        "paper_semantics": paper_semantics,
        "thresholds": asdict(thresholds),
        "checks": checks,
        "accepted": not failures,
        "failures": failures,
    }


def summarize_bag(
    bag_directory: Path, thresholds: Thresholds
) -> dict[str, Any]:
    metadata = load_metadata(bag_directory)
    observations = read_observations(metadata)
    return build_summary(metadata, observations, thresholds)


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gate Stage A replay performance/data flow from a finalized "
            "rosbag2 recording. This is not a ground-truth quality evaluator."
        )
    )
    parser.add_argument("bag", type=Path, help="finalized rosbag2 directory")
    parser.add_argument(
        "--output",
        type=Path,
        help="also write the JSON report to this path",
    )
    parser.add_argument(
        "--min-input-messages",
        type=_non_negative_int,
        default=Thresholds.min_input_messages,
    )
    parser.add_argument(
        "--min-synchronized-sets",
        type=_non_negative_int,
        default=Thresholds.min_synchronized_sets,
    )
    parser.add_argument(
        "--min-sync-rate",
        type=_rate,
        default=Thresholds.min_sync_rate,
    )
    parser.add_argument(
        "--min-processing-rate",
        type=_rate,
        default=Thresholds.min_processing_rate,
    )
    parser.add_argument(
        "--min-diagnostic-messages",
        type=_non_negative_int,
        default=Thresholds.min_diagnostic_messages,
    )
    parser.add_argument(
        "--min-latency-messages",
        type=_non_negative_int,
        default=Thresholds.min_latency_messages,
    )
    parser.add_argument(
        "--min-visualization-messages",
        type=_non_negative_int,
        default=Thresholds.min_visualization_messages,
    )
    parser.add_argument(
        "--max-processing-queue-drops",
        type=_non_negative_int,
        default=Thresholds.max_processing_queue_drops,
    )
    parser.add_argument(
        "--max-processing-errors",
        type=_non_negative_int,
        default=Thresholds.max_processing_errors,
    )
    parser.add_argument(
        "--max-algorithm-p95-ms",
        type=_positive_float,
        default=Thresholds.max_algorithm_p95_ms,
    )
    parser.add_argument(
        "--max-sync-skew-ms",
        type=_positive_float,
        default=Thresholds.max_sync_skew_ms,
    )
    parser.add_argument(
        "--expected-minimum-ground-pair-distance-m",
        type=_non_negative_float,
        default=Thresholds.expected_minimum_ground_pair_distance_m,
    )
    parser.add_argument(
        "--max-observed-ground-pair-guard-p95-fraction",
        type=_rate,
        default=Thresholds.max_observed_ground_pair_guard_p95_fraction,
    )
    parser.add_argument(
        "--max-observed-ground-pair-guard-fraction",
        type=_rate,
        default=Thresholds.max_observed_ground_pair_guard_fraction,
    )
    parser.add_argument(
        "--max-ground-guard-zero-support-observed-pixels",
        type=_non_negative_int,
        default=Thresholds.max_ground_guard_zero_support_observed_pixels,
    )
    parser.add_argument(
        "--expected-minimum-vertical-span-m",
        type=_positive_float,
        default=Thresholds.expected_minimum_vertical_span_m,
    )
    parser.add_argument(
        "--expected-maximum-ground-height-m",
        type=_finite_float,
        default=Thresholds.expected_maximum_ground_height_m,
    )
    parser.add_argument(
        "--expected-minimum-elevated-cluster-points",
        type=_positive_int,
        default=Thresholds.expected_minimum_elevated_cluster_points,
    )
    parser.add_argument(
        "--expected-ngrir-observed-recovery-max-range-delta-m",
        type=_positive_float,
        default=(
            Thresholds
            .expected_ngrir_observed_recovery_max_range_delta_m
        ),
    )
    parser.add_argument(
        "--expected-ngrir-observed-recovery-max-same-label-3d-distance-m",
        type=_positive_float,
        default=(
            Thresholds
            .expected_ngrir_observed_recovery_max_same_label_3d_distance_m
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = create_argument_parser().parse_args(argv)
    thresholds = Thresholds(
        min_input_messages=arguments.min_input_messages,
        min_synchronized_sets=arguments.min_synchronized_sets,
        min_sync_rate=arguments.min_sync_rate,
        min_processing_rate=arguments.min_processing_rate,
        min_diagnostic_messages=arguments.min_diagnostic_messages,
        min_latency_messages=arguments.min_latency_messages,
        min_visualization_messages=arguments.min_visualization_messages,
        max_processing_queue_drops=arguments.max_processing_queue_drops,
        max_processing_errors=arguments.max_processing_errors,
        max_algorithm_p95_ms=arguments.max_algorithm_p95_ms,
        max_sync_skew_ms=arguments.max_sync_skew_ms,
        expected_minimum_ground_pair_distance_m=(
            arguments.expected_minimum_ground_pair_distance_m
        ),
        max_observed_ground_pair_guard_p95_fraction=(
            arguments.max_observed_ground_pair_guard_p95_fraction
        ),
        max_observed_ground_pair_guard_fraction=(
            arguments.max_observed_ground_pair_guard_fraction
        ),
        max_ground_guard_zero_support_observed_pixels=(
            arguments.max_ground_guard_zero_support_observed_pixels
        ),
        expected_minimum_vertical_span_m=(
            arguments.expected_minimum_vertical_span_m
        ),
        expected_maximum_ground_height_m=(
            arguments.expected_maximum_ground_height_m
        ),
        expected_minimum_elevated_cluster_points=(
            arguments.expected_minimum_elevated_cluster_points
        ),
        expected_ngrir_observed_recovery_max_range_delta_m=(
            arguments
            .expected_ngrir_observed_recovery_max_range_delta_m
        ),
        expected_ngrir_observed_recovery_max_same_label_3d_distance_m=(
            arguments
            .expected_ngrir_observed_recovery_max_same_label_3d_distance_m
        ),
    )

    try:
        summary = summarize_bag(arguments.bag, thresholds)
        rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered, encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Stage A replay summary error: {error}", file=sys.stderr)
        return 1

    sys.stdout.write(rendered)
    return 0 if summary["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
