#!/usr/bin/env python3
"""Evaluate planar Stage-C tracks against the frozen Laguna id=10 proxy.

The online tracker is evaluated without truth leakage.  Its association must
already have happened using the paper's Mahalanobis/GNN method.  This script
independently associates *confirmed* output tracks to the sole labelled
reference (id=10) with the same fixed 5 m Cartesian gate used by Stage B.

Laguna is open world: an uninstrumented Tesla Cybertruck may be visible.
Tracks outside the id=10 association are therefore reported as unresolved,
never as semantic false positives.  A numeric semantic false-positive rate is
intentionally impossible in this report.

The production path reads the two canonical ``sensor_msgs/msg/PointCloud2``
track topics from a ROS 2 bag.  Their wire schema is checked field-for-field
before metrics are calculated.  Speed error uses only the explicitly supplied
offline ``race_msgs/msg/TrackedObjectArray`` reference topic's transponder
id=10 ``velocity.linear.x``.  Position differentiation is not a fallback.
``--track-capture-json`` exists only for deterministic fixtures; that mode is
always stamped ``FIXTURE_ONLY`` and can never produce an accepted evaluation.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import statistics
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from generate_stage_c_tested_source import ManifestError, bag_identity
from run_stage_c_windows import (
    ARTIFACT_KIND as STAGE_C_CAPTURE_ARTIFACT_KIND,
    CANONICAL_TOPIC_TYPES,
    CAPTURE_ROLE_PLAYBACK_RATES,
    DEFAULT_STAGE_B_CONTRACT,
    DEFAULT_OUTPUT_TOPICS,
    INPUT_TOPIC,
    LEGACY_DETECTION_POINT_FIELDS,
    LEGACY_DETECTION_POINT_STEP,
    PASS_THROUGH_TOPICS,
    SCAN_END_DETECTION_POINT_FIELDS,
    SCAN_END_DETECTION_POINT_STEP,
    STAGE_B_CONTRACT_PROFILES,
    STAMPED_FRAME_TOPICS,
    TRACK_POINT_FIELDS as CAPTURE_TRACK_POINT_FIELDS,
    ContractError,
    semantic_stamp_sha256,
    stage_b_contract_profile,
    validate_stage_b_artifact_paths,
    validate_stage_b_contract,
    verify_bag_identity,
)


SCHEMA_VERSION = 2
ARTIFACT_KIND = "stage_c_tracking_evaluation"
NORMALIZED_CAPTURE_KIND = "stage_c_normalized_track_capture"

DEFAULT_TRACK_TOPIC = "/lidar_detection/tracked_vehicles"
DEFAULT_ALL_TRACKS_TOPIC = "/lidar_detection/tracked_vehicles_all"
DEFAULT_TRACK_LATENCY_TOPIC = (
    "/lidar_detection/target_tracking_latency_ms"
)
LEGACY_STAGE_B_TEMPORAL_CONTRACT = "legacy-header"
SCAN_END_STAGE_B_TEMPORAL_CONTRACT = "scan-end-offset-v1"
DIRECT_SPEED_REFERENCE_TYPE = "race_msgs/msg/TrackedObjectArray"
SOURCE_TRANSPONDER = 1
# Paper Table I fixes Mc=6. A confirmed-only output cannot appear during the
# first Mc-1 associated measurements of a new tracker epoch. Formal Laguna
# evidence deliberately contains disjoint windows, so expose that cold-start
# effect separately instead of hiding it inside the raw tracking probability.
PAPER_CONFIRMATION_HITS = 6
RAW_OBSERVABLE_POINT_THRESHOLD = 3
SEGMENTATION_LATENCY_TOPIC = (
    "/lidar_detection/segmentation_latency_ms"
)
DETECTION_LATENCY_TOPIC = (
    "/lidar_detection/vehicle_detection_latency_ms"
)


@dataclass(frozen=True)
class Thresholds:
    association_gate_m: float = 5.0
    minimum_paired_scans: int = 30
    minimum_speed_scans: int = 30
    maximum_median_position_error_m: float = 1.5
    maximum_p95_position_error_m: float = 3.0
    maximum_absolute_local_axis_bias_m: float = 1.0
    maximum_median_absolute_speed_error_mps: float = 1.5
    maximum_p95_absolute_speed_error_mps: float = 3.0
    maximum_tracking_latency_p95_ms: float = 5.0
    maximum_tracking_latency_ms: float = 10.0
    maximum_pipeline_latency_ms: float = 100.0
    maximum_canonical_coasting_misses: int = 7
    maximum_canonical_reappearances_after_hidden_gap: int = 0
    minimum_tracking_probability: float | None = None
    minimum_persistent_true_frames: int = 1
    maximum_consecutive_id_switches: int = 0
    minimum_raw_observable_post_cold_start_recall: float = 0.75
    maximum_raw_observable_missed_run_frames: int = 10
    minimum_raw_observable_window_scans: int = 30


@dataclass(frozen=True)
class DirectSpeedSample:
    """One semantic-stamp sample of transponder-derived body-frame speed."""

    stamp_ns: int
    speed_mps: float


@dataclass(frozen=True)
class DirectSpeedReference:
    """Direct offline speed samples plus their auditable source provenance."""

    samples: tuple[DirectSpeedSample, ...]
    provenance: Mapping[str, Any]


@dataclass(frozen=True)
class RawObservabilityEvidence:
    """Validated raw-return eligibility aligned to one Stage-B cohort."""

    raw_observable_by_ordinal: tuple[bool, ...]
    raw_roi_points_by_ordinal: tuple[int, ...]
    provenance: Mapping[str, Any]


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON root must be an object: {path}")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def stage_b_temporal_contract_name(
    stage_b_evaluation: Mapping[str, Any],
) -> str:
    """Resolve and validate the Stage-B timing semantics used by Stage C."""

    value = stage_b_evaluation.get("temporal_contract")
    if value is None:
        # Existing frozen 80-byte reports predate the explicit field and retain
        # their historical header-time semantics.
        return LEGACY_STAGE_B_TEMPORAL_CONTRACT
    contract = _mapping(value, "stage_b_evaluation.temporal_contract")
    name = str(contract.get("name", ""))
    if name == LEGACY_STAGE_B_TEMPORAL_CONTRACT:
        return name
    if name != SCAN_END_STAGE_B_TEMPORAL_CONTRACT:
        raise ContractError(
            f"unsupported Stage-B temporal contract {name!r}"
        )
    if (
        contract.get("frame_header_reference") != "scan_end"
        or contract.get("stage_b_truth_time")
        != "header_plus_per_detection_offset"
        or contract.get("stage_b_base_frame_ego_time") != "frame_header"
        or contract.get("stage_c_truth_time")
        != "frame_header_scan_end"
    ):
        raise ContractError(
            "scan-end Stage-B temporal contract fields differ"
        )
    return name


def stage_b_target_at_output_time(
    stage_b_frame: Mapping[str, Any],
    temporal_contract: str,
) -> Mapping[str, Any] | None:
    """Return the GT target at the Stage-C output/header state time."""

    reference_resolved = bool(stage_b_frame.get("reference_resolved"))
    if temporal_contract == SCAN_END_STAGE_B_TEMPORAL_CONTRACT:
        value = stage_b_frame.get("target_at_header")
        if not reference_resolved:
            if value is not None:
                raise ContractError(
                    "unresolved scan-end frame has target_at_header"
                )
            return None
        target = _mapping(value, "stage_b_frame.target_at_header")
        frame_stamp_ns = int(stage_b_frame["stamp_ns"])
        if int(target.get("stamp_ns", -1)) != frame_stamp_ns:
            raise ContractError(
                "scan-end target_at_header stamp differs from frame stamp"
            )
        legacy_alias = stage_b_frame.get("target")
        if legacy_alias is not None and legacy_alias != value:
            raise ContractError(
                "scan-end target alias differs from target_at_header"
            )
        return target
    if temporal_contract != LEGACY_STAGE_B_TEMPORAL_CONTRACT:
        raise ContractError(
            f"unsupported Stage-B temporal contract {temporal_contract!r}"
        )
    value = stage_b_frame.get("target")
    if not reference_resolved:
        return None
    return _mapping(value, "stage_b_frame.target")


def verify_scan_end_track_bag_binding(
    track_bag: Path,
    manifest: Mapping[str, Any],
    temporal_contract: str,
) -> dict[str, Any] | None:
    """Legacy combined-bag helper retained for API compatibility.

    The production CLI no longer uses this path.  A real Stage-C output bag is
    now bound through :func:`verify_stage_c_capture_binding`, which requires a
    finalized Stage-C capture manifest instead of pretending that the tracker
    output directory is the Stage-B input directory.
    """

    if temporal_contract == LEGACY_STAGE_B_TEMPORAL_CONTRACT:
        return None
    if temporal_contract != SCAN_END_STAGE_B_TEMPORAL_CONTRACT:
        raise ContractError(
            f"unsupported Stage-B temporal contract {temporal_contract!r}"
        )
    identity = _mapping(manifest.get("result_bag"), "manifest.result_bag")
    expected_path = identity.get("path")
    if not isinstance(expected_path, str) or not expected_path:
        raise ContractError("scan-end manifest result_bag.path is invalid")
    if track_bag.resolve() != Path(expected_path).resolve():
        raise ContractError(
            "scan-end track bag differs from the manifest result bag"
        )
    return verify_bag_identity(track_bag, identity)


def _sha256_string(value: Any, label: str) -> str:
    digest = str(value)
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ContractError(f"{label} must be a lowercase SHA-256 digest")
    return digest


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_raw_observability(
    raw_observability: Mapping[str, Any],
    stage_b_evaluation: Mapping[str, Any],
    *,
    contract_name: str,
    provenance: Mapping[str, Any],
) -> RawObservabilityEvidence:
    """Validate exact raw-return membership against the Stage-B frame order."""

    profile = stage_b_contract_profile(contract_name)
    expected_binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    if raw_observability.get("schema_version") not in (2, 3):
        raise ContractError("raw-observability schema_version must be 2 or 3")
    if raw_observability.get("result_binding") != expected_binding:
        raise ContractError("raw-observability result binding differs")

    evaluation_frames_value = stage_b_evaluation.get("frames")
    raw_frames_value = raw_observability.get("frames")
    if (
        not isinstance(evaluation_frames_value, list)
        or not isinstance(raw_frames_value, list)
        or len(evaluation_frames_value) != profile.frames
        or len(raw_frames_value) != profile.frames
    ):
        raise ContractError(
            "raw-observability and Stage-B evaluation must contain exactly "
            f"{profile.frames} frames"
        )
    evaluation_frames = [
        _mapping(value, f"stage_b_evaluation.frames[{index}]")
        for index, value in enumerate(evaluation_frames_value)
    ]
    raw_frames = [
        _mapping(value, f"raw_observability.frames[{index}]")
        for index, value in enumerate(raw_frames_value)
    ]
    expected_stamps = [int(frame["stamp_ns"]) for frame in evaluation_frames]
    observed_stamps = [int(frame.get("stamp_ns", -1)) for frame in raw_frames]
    if observed_stamps != expected_stamps:
        raise ContractError(
            "raw-observability semantic stamps/order differ from Stage B"
        )
    if semantic_stamp_sha256(observed_stamps) != profile.semantic_stamp_sha256:
        raise ContractError("raw-observability semantic-stamp hash differs")

    raw_points: list[int] = []
    raw_observable: list[bool] = []
    for index, (raw_frame, evaluation_frame) in enumerate(
        zip(raw_frames, evaluation_frames, strict=True)
    ):
        if raw_frame.get("S_all") is not True:
            raise ContractError(
                f"raw_observability.frames[{index}].S_all must be true"
            )
        reference_resolved = bool(evaluation_frame.get("reference_resolved"))
        if bool(raw_frame.get("S_ref")) != reference_resolved:
            raise ContractError(
                "raw-observability S_ref membership differs from Stage B"
            )
        point_count = raw_frame.get("raw_roi_points")
        if point_count is None and not reference_resolved:
            # The raw audit intentionally emits null when no target reference
            # exists, because an oriented target ROI is undefined. These
            # frames can never enter the raw-observable denominator.
            point_count = 0
        if (
            isinstance(point_count, bool)
            or not isinstance(point_count, int)
            or point_count < 0
        ):
            raise ContractError(
                f"raw_observability.frames[{index}].raw_roi_points is invalid"
            )
        raw_points.append(point_count)
        raw_observable.append(
            reference_resolved
            and raw_frame.get("S_decoded_complete") is True
            and point_count >= RAW_OBSERVABLE_POINT_THRESHOLD
        )

    aggregate = _mapping(
        raw_observability.get("aggregate"), "raw_observability.aggregate"
    )
    if (
        aggregate.get("S_all") != profile.frames
        or aggregate.get("S_ref") != profile.s_ref
    ):
        raise ContractError("raw-observability aggregate S_all/S_ref differs")
    return RawObservabilityEvidence(
        raw_observable_by_ordinal=tuple(raw_observable),
        raw_roi_points_by_ordinal=tuple(raw_points),
        provenance=dict(provenance),
    )


def load_bound_raw_observability(
    stage_b_handoff_path: Path,
    stage_b_evaluation: Mapping[str, Any],
    *,
    contract_name: str,
) -> RawObservabilityEvidence:
    """Load raw-return evidence only through its sealed Stage-B handoff."""

    profile = stage_b_contract_profile(contract_name)
    expected_binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    handoff = _load_json(stage_b_handoff_path)
    if (
        handoff.get("schema_version") not in (2, 3)
        or handoff.get("artifact_kind")
        != "stage_b_stage_c_profile_handoff"
        or handoff.get("contract_profile") != profile.name
        or handoff.get("engineering_checkpoint_passed") is not True
        or handoff.get("result_binding") != expected_binding
    ):
        raise ContractError("Stage-B handoff status/profile/binding differs")
    result_manifest = _mapping(
        handoff.get("result_manifest"), "stage_b_handoff.result_manifest"
    )
    if result_manifest.get("result_binding") != expected_binding:
        raise ContractError("Stage-B handoff nested result binding differs")
    engineering = _mapping(
        handoff.get("raw_observable_engineering"),
        "stage_b_handoff.raw_observable_engineering",
    )
    if (
        engineering.get("passed") is not True
        or engineering.get("raw_point_threshold")
        != RAW_OBSERVABLE_POINT_THRESHOLD
    ):
        raise ContractError("Stage-B handoff raw-observable contract differs")

    handoff_provenance = _mapping(
        handoff.get("provenance"), "stage_b_handoff.provenance"
    )
    record = _mapping(
        handoff_provenance.get("raw_observability"),
        "stage_b_handoff.provenance.raw_observability",
    )
    raw_path_value = record.get("path")
    if not isinstance(raw_path_value, str) or not raw_path_value:
        raise ContractError("raw-observability provenance path is invalid")
    raw_path = Path(raw_path_value)
    if not raw_path.is_absolute() or not raw_path.is_file():
        raise ContractError("raw-observability provenance path is not a file")
    size_bytes = record.get("size_bytes")
    if (
        isinstance(size_bytes, bool)
        or not isinstance(size_bytes, int)
        or size_bytes <= 0
        or raw_path.stat().st_size != size_bytes
    ):
        raise ContractError("raw-observability live file size differs")
    expected_sha256 = _sha256_string(
        record.get("sha256"),
        "stage_b_handoff.provenance.raw_observability.sha256",
    )
    if _file_sha256(raw_path) != expected_sha256:
        raise ContractError("raw-observability live file SHA-256 differs")
    if (
        record.get("result_binding") != expected_binding
        or record.get("frame_count") != profile.frames
    ):
        raise ContractError("raw-observability provenance metadata differs")

    raw = _load_json(raw_path)
    evidence = validate_raw_observability(
        raw,
        stage_b_evaluation,
        contract_name=profile.name,
        provenance={
            "handoff_path": str(stage_b_handoff_path.resolve()),
            "raw_observability": dict(record),
            "result_binding": expected_binding,
            "raw_point_threshold": RAW_OBSERVABLE_POINT_THRESHOLD,
        },
    )
    evaluation_frames = [
        _mapping(value, "stage_b_evaluation frame")
        for value in stage_b_evaluation["frames"]
    ]
    eligible_by_window = [0] * profile.windows
    matched_by_window = [0] * profile.windows
    for ordinal, (eligible, evaluation_frame) in enumerate(
        zip(
            evidence.raw_observable_by_ordinal,
            evaluation_frames,
            strict=True,
        )
    ):
        if not eligible:
            continue
        window_index = ordinal // profile.frames_per_window
        eligible_by_window[window_index] += 1
        association = _mapping(
            evaluation_frame.get("association") or {},
            "stage_b_evaluation association",
        )
        if bool(association.get("matched")):
            matched_by_window[window_index] += 1
    eligible_total = sum(eligible_by_window)
    matched_total = sum(matched_by_window)
    observed_recall = (
        matched_total / eligible_total if eligible_total else None
    )
    handoff_recall = engineering.get("recall")
    if (
        engineering.get("eligible") != eligible_total
        or engineering.get("matched") != matched_total
        or engineering.get("eligible_by_window") != eligible_by_window
        or engineering.get("matched_by_window") != matched_by_window
        or isinstance(handoff_recall, bool)
        or not isinstance(handoff_recall, (int, float))
        or observed_recall is None
        or not math.isclose(
            float(handoff_recall), observed_recall, rel_tol=0.0, abs_tol=1e-12
        )
    ):
        raise ContractError(
            "Stage-B handoff raw-observable summary differs from bound JSON"
        )
    return evidence


def _bag_file_records(
    value: Any,
    label: str,
    *,
    path_key: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ContractError(f"{label} must be a non-empty array")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item_value in enumerate(value):
        item = _mapping(item_value, f"{label}[{index}]")
        path_value = item.get(path_key)
        if not isinstance(path_value, str) or not path_value:
            raise ContractError(f"{label}[{index}].{path_key} is invalid")
        path = Path(path_value)
        if path.is_absolute() or ".." in path.parts or path == Path("."):
            raise ContractError(f"{label}[{index}].{path_key} is unsafe")
        if path_value in seen:
            raise ContractError(f"{label} contains duplicate path {path_value}")
        seen.add(path_value)
        size_value = item.get("size_bytes")
        if (
            isinstance(size_value, bool)
            or not isinstance(size_value, int)
            or size_value < 0
        ):
            raise ContractError(f"{label}[{index}].size_bytes is invalid")
        records.append(
            {
                path_key: path_value,
                "size_bytes": size_value,
                "sha256": _sha256_string(
                    item.get("sha256"), f"{label}[{index}].sha256"
                ),
            }
        )
    return sorted(records, key=lambda record: str(record[path_key]))


def _canonical_stage_b_file_manifest_sha256(
    records: Sequence[Mapping[str, Any]],
) -> str:
    payload = json.dumps(
        list(records), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _capture_expected_scope(development_only: bool) -> str:
    return "DEVELOPMENT_ONLY" if development_only else "SEALED_ACCEPTANCE_INPUT"


def _verify_capture_stage_b_identity(
    capture: Mapping[str, Any],
    stage_b_manifest: Mapping[str, Any],
    stage_b_contract: Mapping[str, Any],
    *,
    contract_name: str,
) -> None:
    profile = stage_b_contract_profile(contract_name)
    expected_binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    manifest_binding = _mapping(
        stage_b_manifest.get("result_binding"),
        "stage_b_manifest.result_binding",
    )
    if dict(manifest_binding) != expected_binding:
        raise ContractError("Stage-B manifest binding differs from capture profile")
    if stage_b_contract.get("result_binding") != expected_binding:
        raise ContractError("validated Stage-B contract binding differs")

    result_bag = _mapping(
        stage_b_manifest.get("result_bag"),
        "stage_b_manifest.result_bag",
    )
    if result_bag.get("aggregate_sha256") != profile.aggregate_sha256:
        raise ContractError("Stage-B manifest bag aggregate differs")
    manifest_bag_path_value = result_bag.get("path")
    if (
        not isinstance(manifest_bag_path_value, str)
        or not manifest_bag_path_value
    ):
        raise ContractError("Stage-B manifest bag path is invalid")
    manifest_bag_path = Path(manifest_bag_path_value).resolve()
    manifest_files = _bag_file_records(
        result_bag.get("files"),
        "stage_b_manifest.result_bag.files",
        path_key="relative_path",
    )
    manifest_file_count = result_bag.get("file_count")
    manifest_total_size = result_bag.get("total_size_bytes")
    if (
        isinstance(manifest_file_count, bool)
        or manifest_file_count != len(manifest_files)
        or isinstance(manifest_total_size, bool)
        or manifest_total_size
        != sum(record["size_bytes"] for record in manifest_files)
    ):
        raise ContractError("Stage-B manifest bag accounting differs")

    capture_input = _mapping(capture.get("input"), "capture.input")
    if capture_input.get("result_binding") != expected_binding:
        raise ContractError("capture Stage-B result binding differs")
    capture_stage_b_path_value = capture_input.get("stage_b_bag")
    if (
        not isinstance(capture_stage_b_path_value, str)
        or not capture_stage_b_path_value
        or Path(capture_stage_b_path_value).resolve() != manifest_bag_path
    ):
        raise ContractError("capture Stage-B input bag path differs")
    if (
        capture_input.get("frame_topic") != INPUT_TOPIC
        or capture_input.get("pass_through_topics")
        != list(PASS_THROUGH_TOPICS)
        or capture_input.get("temporal_contract")
        != profile.temporal_contract
    ):
        raise ContractError("capture Stage-B input topic/time contract differs")

    verified = _mapping(
        capture_input.get("verified_bag_identity"),
        "capture.input.verified_bag_identity",
    )
    verified_path_value = verified.get("path")
    if (
        not isinstance(verified_path_value, str)
        or not verified_path_value
        or Path(verified_path_value).resolve() != manifest_bag_path
        or verified.get("matches_accepted_manifest") is not True
        or verified.get("accepted_aggregate_sha256")
        != profile.aggregate_sha256
        or verified.get("hash_kind") != "full-file SHA-256"
    ):
        raise ContractError("capture Stage-B verified bag identity differs")
    verified_files = _bag_file_records(
        verified.get("files"),
        "capture.input.verified_bag_identity.files",
        path_key="relative_path",
    )
    if verified_files != manifest_files:
        raise ContractError("capture Stage-B verified files differ from manifest")
    if (
        verified.get("file_count") != len(manifest_files)
        or verified.get("total_size_bytes") != manifest_total_size
        or verified.get("canonical_manifest_sha256")
        != _canonical_stage_b_file_manifest_sha256(manifest_files)
    ):
        raise ContractError("capture Stage-B verified bag accounting differs")

    if capture.get("frozen_sets") != stage_b_contract.get("sets"):
        raise ContractError("capture frozen Stage-B sets differ")
    if capture.get("windows") != stage_b_contract.get("windows"):
        raise ContractError("capture Stage-B windows differ")
    if capture.get("forward_gap_ns") != stage_b_contract.get("forward_gap_ns"):
        raise ContractError("capture Stage-B forward-gap contract differs")


def _verify_capture_content_contract(
    capture: Mapping[str, Any],
    *,
    contract_name: str,
) -> None:
    profile = stage_b_contract_profile(contract_name)
    counts = _mapping(capture.get("topic_counts"), "capture.topic_counts")
    expected_frame_topics = (
        INPUT_TOPIC,
        *PASS_THROUGH_TOPICS,
        *DEFAULT_OUTPUT_TOPICS,
    )
    if set(counts) != {*expected_frame_topics, "/clock"}:
        raise ContractError("capture topic set differs from formal contract")
    for topic in expected_frame_topics:
        value = counts.get(topic)
        if isinstance(value, bool) or value != profile.frames:
            raise ContractError(f"capture topic count differs for {topic}")
    clock_count = counts.get("/clock")
    if (
        isinstance(clock_count, bool)
        or not isinstance(clock_count, int)
        or clock_count <= 0
    ):
        raise ContractError("capture has no valid /clock evidence")

    content = _mapping(capture.get("content_contract"), "capture.content_contract")
    expected_scope = _capture_expected_scope(profile.development_only)
    required_content = {
        "validated": True,
        "validated_before_output_bag_identity": True,
        "contract_profile": profile.name,
        "temporal_contract": profile.temporal_contract,
        "evidence_scope": expected_scope,
        "canonical_scope": "synchronous_1_to_1_tracking_outputs",
        "stamped_sequences_equal": True,
        "clock_backward_jumps": 0,
    }
    if any(content.get(key) != value for key, value in required_content.items()):
        raise ContractError("capture content contract was not canonically validated")
    if content.get("excluded_engineering_smoke_topics") != [
        "/lidar_detection/primary_track_available",
        "/lidar_detection/tracked_vehicles_prediction",
    ]:
        raise ContractError("capture asynchronous-output scope differs")
    if content.get("topic_types") != dict(sorted(CANONICAL_TOPIC_TYPES.items())):
        raise ContractError("capture topic type contract differs")
    if content.get("topic_counts") != dict(sorted(counts.items())):
        raise ContractError("capture content/topic accounting differs")
    if content.get("stamped_frame_topics") != list(STAMPED_FRAME_TOPICS):
        raise ContractError("capture stamped topic contract differs")
    if content.get("semantic_epoch_sha256") != [
        profile.semantic_stamp_sha256
    ]:
        raise ContractError("capture semantic stamp epoch differs from Stage B")

    detection_fields = (
        SCAN_END_DETECTION_POINT_FIELDS
        if profile.temporal_contract == SCAN_END_STAGE_B_TEMPORAL_CONTRACT
        else LEGACY_DETECTION_POINT_FIELDS
    )
    detection_step = (
        SCAN_END_DETECTION_POINT_STEP
        if profile.temporal_contract == SCAN_END_STAGE_B_TEMPORAL_CONTRACT
        else LEGACY_DETECTION_POINT_STEP
    )
    detection_schema = {
        "frame_id": "base_link",
        "point_step": detection_step,
        "fields": [list(field) for field in detection_fields],
    }
    if profile.temporal_contract == SCAN_END_STAGE_B_TEMPORAL_CONTRACT:
        detection_schema["temporal_contract"] = profile.temporal_contract
    track_schema = {
        "frame_id": "map",
        "point_step": TRACK_POINT_STEP,
        "fields": [list(field) for field in CAPTURE_TRACK_POINT_FIELDS],
    }
    if content.get("pointcloud_schemas") != {
        INPUT_TOPIC: detection_schema,
        DEFAULT_TRACK_TOPIC: track_schema,
        DEFAULT_ALL_TRACKS_TOPIC: track_schema,
    }:
        raise ContractError("capture PointCloud2 schema contract differs")
    if content.get("primary_disabled_contract") != {
        "primary_speed_all_nan": True,
        "diagnostic_frames": profile.frames,
        "primary_selection": "disabled",
        "primary_available": False,
        "primary_output_frames": 0,
        "primary_truth_assisted": False,
    }:
        raise ContractError("capture disabled-primary contract differs")


def verify_stage_c_capture_binding(
    track_bag: Path,
    capture_manifest: Mapping[str, Any],
    stage_b_manifest: Mapping[str, Any],
    stage_b_contract: Mapping[str, Any],
    *,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
    track_topic: str = DEFAULT_TRACK_TOPIC,
    all_tracks_topic: str = DEFAULT_ALL_TRACKS_TOPIC,
    tracking_latency_topic: str = DEFAULT_TRACK_LATENCY_TOPIC,
) -> dict[str, Any]:
    """Bind one formal Stage-C output bag to its sealed capture manifest."""

    profile = stage_b_contract_profile(contract_name)
    if (
        track_topic != DEFAULT_TRACK_TOPIC
        or all_tracks_topic != DEFAULT_ALL_TRACKS_TOPIC
        or tracking_latency_topic != DEFAULT_TRACK_LATENCY_TOPIC
    ):
        raise ContractError(
            "formal Stage-C capture evaluation requires canonical topics"
        )
    expected_scope = _capture_expected_scope(profile.development_only)
    required_top_level = {
        "schema_version": 1,
        "artifact_kind": STAGE_C_CAPTURE_ARTIFACT_KIND,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_completed": True,
        "capture_role": "formal_evaluation",
        "contract_profile": profile.name,
        "evidence_scope": expected_scope,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "accepted_for_evaluation": not profile.development_only,
        "stage_c_accepted": False,
    }
    if any(
        capture_manifest.get(key) != value
        for key, value in required_top_level.items()
    ):
        raise ContractError("Stage-C capture schema/status/profile differs")

    expected = _mapping(capture_manifest.get("expected"), "capture.expected")
    required_expected = {
        "frames": profile.frames,
        "windows": profile.windows,
        "frames_per_window": profile.frames_per_window,
        "forward_gap_resets": profile.forward_gap_resets,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
        "stage_b_temporal_contract": profile.temporal_contract,
        "output_topics": list(DEFAULT_OUTPUT_TOPICS),
        "repetitions": 1,
        "capture_frames": profile.frames,
    }
    if any(expected.get(key) != value for key, value in required_expected.items()):
        raise ContractError("Stage-C capture expected contract differs")

    execution = _mapping(
        capture_manifest.get("execution"), "capture.execution"
    )
    replay = _mapping(
        capture_manifest.get("replay_contract"), "capture.replay_contract"
    )
    formal_rate = float(CAPTURE_ROLE_PLAYBACK_RATES["formal_evaluation"])
    playback_rate = execution.get("playback_rate")
    player_delay = execution.get("player_delay_s")
    if (
        execution.get("repetitions") != 1
        or isinstance(playback_rate, bool)
        or not isinstance(playback_rate, (int, float))
        or not math.isfinite(float(playback_rate))
        or float(playback_rate) != formal_rate
        or isinstance(player_delay, bool)
        or not isinstance(player_delay, (int, float))
        or not math.isfinite(float(player_delay))
        or float(player_delay) < 0.0
    ):
        raise ContractError("Stage-C capture execution contract differs")
    required_replay = {
        "capture_role": "formal_evaluation",
        "playback_rate": formal_rate,
        "repetitions": 1,
        "player_delay_s": float(player_delay),
        "expected_frames_per_repetition": profile.frames,
        "expected_capture_frames": profile.frames,
    }
    if dict(replay) != required_replay:
        raise ContractError("Stage-C capture replay contract differs")

    _verify_capture_stage_b_identity(
        capture_manifest,
        stage_b_manifest,
        stage_b_contract,
        contract_name=profile.name,
    )
    _verify_capture_content_contract(
        capture_manifest,
        contract_name=profile.name,
    )

    output_bag_value = capture_manifest.get("output_bag")
    if not isinstance(output_bag_value, str) or not output_bag_value:
        raise ContractError("Stage-C capture output_bag is invalid")
    resolved_track_bag = track_bag.resolve()
    if Path(output_bag_value).resolve() != resolved_track_bag:
        raise ContractError("track bag differs from capture output_bag")
    declared_identity = _mapping(
        capture_manifest.get("output_bag_identity"),
        "capture.output_bag_identity",
    )
    declared_path = declared_identity.get("path")
    if (
        not isinstance(declared_path, str)
        or not declared_path
        or Path(declared_path).resolve() != resolved_track_bag
    ):
        raise ContractError("capture output bag identity path differs")
    try:
        live_identity = bag_identity(resolved_track_bag)
    except ManifestError as error:
        raise ContractError(f"cannot identify Stage-C track bag: {error}") from error
    if dict(declared_identity) != live_identity:
        raise ContractError("live Stage-C track bag identity differs from capture")
    return {
        "validated": True,
        "contract_profile": profile.name,
        "capture_role": "formal_evaluation",
        "stage_b_result_binding": dict(stage_b_contract["result_binding"]),
        "output_bag_identity": live_identity,
    }


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{label} must be finite")
    return number


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def distribution(values: Sequence[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "count": 0,
            "mean": None,
            "bias": None,
            "q2_5": None,
            "q25": None,
            "q50": None,
            "q75": None,
            "q97_5": None,
            "median": None,
            "p95": None,
            "absolute_p95": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "count": len(finite),
        "mean": statistics.fmean(finite),
        "bias": statistics.fmean(finite),
        "q2_5": percentile(finite, 0.025),
        "q25": percentile(finite, 0.25),
        "q50": percentile(finite, 0.50),
        "q75": percentile(finite, 0.75),
        "q97_5": percentile(finite, 0.975),
        "median": statistics.median(finite),
        "p95": percentile(finite, 0.95),
        "absolute_p95": percentile([abs(value) for value in finite], 0.95),
        "minimum": min(finite),
        "maximum": max(finite),
    }


def wilson_95(successes: int, total: int) -> list[float | None]:
    if total <= 0:
        return [None, None]
    z = 1.959963984540054
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            p * (1.0 - p) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


TRACK_POINT_STEP = 176
TRACK_POINT_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("track_epoch", 12, 6, 1),
    ("track_id", 16, 6, 1),
    ("speed_mps", 20, 7, 1),
    ("course_rad", 24, 7, 1),
    ("yaw_rate_radps", 28, 7, 1),
    ("lifecycle", 32, 6, 1),
    ("age_iterations", 36, 6, 1),
    ("total_hits", 40, 6, 1),
    ("hits_in_window", 44, 6, 1),
    ("history_size", 48, 6, 1),
    ("consecutive_misses", 52, 6, 1),
    ("associated", 56, 6, 1),
    ("kinematics_initialized", 60, 6, 1),
    ("source_index", 64, 5, 1),
    ("innovation_squared", 68, 7, 1),
    ("covariance", 72, 7, 25),
    ("position_covariance_trace", 172, 7, 1),
)


def decode_track_cloud(
    message: Any,
    *,
    expected_lifecycle: str | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Decode and fail-closed validate the Stage-C PointCloud2 contract."""

    observed_fields = tuple(
        (
            str(field.name),
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    )
    if observed_fields != TRACK_POINT_FIELDS:
        raise ContractError(
            "Stage-C track PointCloud2 fields differ from the frozen "
            f"176-byte schema: {observed_fields}"
        )
    if str(message.header.frame_id) != "map":
        raise ContractError("Stage-C track frame must be map")
    if bool(message.is_bigendian):
        raise ContractError("big-endian Stage-C track clouds are unsupported")
    if int(message.height) != 1:
        raise ContractError("Stage-C track cloud height must be one")
    if int(message.point_step) != TRACK_POINT_STEP:
        raise ContractError("Stage-C track point_step must be 176")
    if int(message.row_step) != int(message.width) * TRACK_POINT_STEP:
        raise ContractError("Stage-C track row_step is not tightly packed")
    raw = bytes(message.data)
    if len(raw) != int(message.row_step):
        raise ContractError("Stage-C track cloud byte count differs")
    if not bool(message.is_dense):
        raise ContractError("Stage-C track cloud must be dense")

    tracks: list[dict[str, Any]] = []
    identities: set[tuple[int, int]] = set()
    for index in range(int(message.width)):
        offset = index * TRACK_POINT_STEP
        x, y, z = struct.unpack_from("<fff", raw, offset)
        track_epoch, track_id = struct.unpack_from("<II", raw, offset + 12)
        speed, course, yaw_rate = struct.unpack_from(
            "<fff", raw, offset + 20
        )
        (
            lifecycle_code,
            age_iterations,
            total_hits,
            hits_in_window,
            history_size,
            consecutive_misses,
            associated,
            kinematics_initialized,
        ) = struct.unpack_from("<IIIIIIII", raw, offset + 32)
        source_index = struct.unpack_from("<i", raw, offset + 64)[0]
        innovation_squared = struct.unpack_from("<f", raw, offset + 68)[0]
        covariance = list(struct.unpack_from("<25f", raw, offset + 72))
        position_covariance_trace = struct.unpack_from(
            "<f", raw, offset + 172
        )[0]

        finite_values = [
            x,
            y,
            z,
            speed,
            course,
            yaw_rate,
            innovation_squared,
            position_covariance_trace,
            *covariance,
        ]
        if not all(math.isfinite(value) for value in finite_values):
            raise ContractError(f"track point {index} contains non-finite data")
        if abs(z) > 1.0e-6:
            raise ContractError("Stage-C track output must be planar (z=0)")
        if lifecycle_code not in (0, 1):
            raise ContractError(
                f"track point {index} has invalid lifecycle {lifecycle_code}"
            )
        lifecycle = "confirmed" if lifecycle_code == 1 else "tentative"
        if expected_lifecycle and lifecycle != expected_lifecycle:
            raise ContractError(
                f"canonical track cloud contains {lifecycle} track"
            )
        if associated not in (0, 1) or kinematics_initialized not in (0, 1):
            raise ContractError("Stage-C boolean fields must be 0 or 1")
        if lifecycle == "confirmed" and kinematics_initialized != 1:
            raise ContractError(
                "confirmed Stage-C track lacks robust kinematic initialization"
            )
        identity = (int(track_epoch), int(track_id))
        if track_id == 0 or identity in identities:
            raise ContractError(
                f"invalid or duplicate composite track ID {identity}"
            )
        identities.add(identity)

        covariance_matrix = np.asarray(covariance, dtype=np.float64).reshape(
            (5, 5)
        )
        if not np.allclose(
            covariance_matrix,
            covariance_matrix.T,
            rtol=0.0,
            atol=1.0e-3,
        ):
            raise ContractError(f"track point {index} covariance is asymmetric")
        if float(np.linalg.eigvalsh(covariance_matrix)[0]) < -1.0e-3:
            raise ContractError(f"track point {index} covariance is not PSD")
        expected_trace = covariance[0] + covariance[6]
        if not math.isclose(
            position_covariance_trace,
            expected_trace,
            rel_tol=1.0e-5,
            abs_tol=1.0e-4,
        ):
            raise ContractError(
                f"track point {index} position covariance trace differs"
            )
        tracks.append(
            {
                "track_epoch": int(track_epoch),
                "track_id": int(track_id),
                "track_uid": f"{track_epoch}:{track_id}",
                "lifecycle": lifecycle,
                "map_x_m": float(x),
                "map_y_m": float(y),
                "speed_mps": float(speed),
                "course_rad": float(course),
                "yaw_rate_radps": float(yaw_rate),
                "age_iterations": int(age_iterations),
                "total_hits": int(total_hits),
                "hits_in_window": int(hits_in_window),
                "history_size": int(history_size),
                "consecutive_misses": int(consecutive_misses),
                "associated": bool(associated),
                "kinematics_initialized": bool(kinematics_initialized),
                "source_index": int(source_index),
                "innovation_squared": float(innovation_squared),
                "covariance": covariance,
                "position_covariance_trace": float(
                    position_covariance_trace
                ),
            }
        )
    return _stamp_ns(message.header.stamp), tracks


def read_track_bag(
    path: Path,
    *,
    track_topic: str,
    all_tracks_topic: str = DEFAULT_ALL_TRACKS_TOPIC,
    tracking_latency_topic: str,
) -> dict[str, Any]:
    """Normalize the production PointCloud2 track bag into evaluator records."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ContractError(
            "ROS 2 Python libraries are unavailable; source Jazzy and "
            "race_common before evaluating a track bag"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path.resolve()), storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    expected_types = {
        track_topic: "sensor_msgs/msg/PointCloud2",
        all_tracks_topic: "sensor_msgs/msg/PointCloud2",
        tracking_latency_topic: "std_msgs/msg/Float64",
        SEGMENTATION_LATENCY_TOPIC: "std_msgs/msg/Float64",
        DETECTION_LATENCY_TOPIC: "std_msgs/msg/Float64",
    }
    wrong = {
        topic: topic_types.get(topic)
        for topic, expected in expected_types.items()
        if topic_types.get(topic) != expected
    }
    if wrong:
        raise ContractError(f"Stage-C bag topic contract differs: {wrong}")
    selected = list(expected_types)
    reader.set_filter(rosbag2_py.StorageFilter(topics=selected))
    classes = {
        topic: get_message(topic_types[topic]) for topic in selected
    }
    confirmed_frames: list[tuple[int, list[dict[str, Any]]]] = []
    all_track_frames: list[tuple[int, list[dict[str, Any]]]] = []
    latency_by_topic: dict[str, list[float]] = {
        topic: []
        for topic in selected
        if topic not in {track_topic, all_tracks_topic}
    }
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, classes[topic])
        if topic not in {track_topic, all_tracks_topic}:
            latency_by_topic[topic].append(
                _finite(message.data, f"{topic}.data")
            )
            continue
        stamp, tracks = decode_track_cloud(
            message,
            expected_lifecycle=(
                "confirmed" if topic == track_topic else None
            ),
        )
        if topic == track_topic:
            confirmed_frames.append((stamp, tracks))
        else:
            all_track_frames.append((stamp, tracks))

    if len(confirmed_frames) != len(all_track_frames):
        raise ContractError(
            "confirmed/all track frame counts differ: "
            f"{len(confirmed_frames)}/{len(all_track_frames)}"
        )
    frames: list[dict[str, Any]] = []
    for index, (confirmed, all_tracks) in enumerate(
        zip(confirmed_frames, all_track_frames)
    ):
        if confirmed[0] != all_tracks[0]:
            raise ContractError(
                f"confirmed/all track stamps differ at frame {index}"
            )
        all_by_uid = {
            track["track_uid"]: track for track in all_tracks[1]
        }
        for track in confirmed[1]:
            matching = all_by_uid.get(track["track_uid"])
            if matching is None or matching["lifecycle"] != "confirmed":
                raise ContractError(
                    "canonical confirmed track is missing from all-track cloud"
                )
            for key in (
                "map_x_m",
                "map_y_m",
                "speed_mps",
                "course_rad",
                "yaw_rate_radps",
            ):
                if not math.isclose(
                    float(track[key]),
                    float(matching[key]),
                    rel_tol=0.0,
                    abs_tol=1.0e-6,
                ):
                    raise ContractError(
                        f"confirmed/all track {track['track_uid']} differs"
                    )
        frames.append(
            {
                "stamp_ns": confirmed[0],
                "tracks": confirmed[1],
                "all_tracks": all_tracks[1],
            }
        )
    for topic, values in latency_by_topic.items():
        if len(values) != len(frames):
            raise ContractError(
                f"{topic} count {len(values)} differs from tracks "
                f"{len(frames)}"
            )
    for index, frame in enumerate(frames):
        frame["tracking_latency_ms"] = latency_by_topic[
            tracking_latency_topic
        ][index]
        frame["segmentation_latency_ms"] = latency_by_topic[
            SEGMENTATION_LATENCY_TOPIC
        ][index]
        frame["detection_latency_ms"] = latency_by_topic[
            DETECTION_LATENCY_TOPIC
        ][index]
    return {
        "schema_version": 1,
        "artifact_kind": NORMALIZED_CAPTURE_KIND,
        "evidence_kind": "rosbag",
        "source_bag": str(path.resolve()),
        "track_topic": track_topic,
        "all_tracks_topic": all_tracks_topic,
        "frames": frames,
    }


def decode_direct_speed_reference(
    message: Any,
    *,
    target_id: int,
    expected_source: int = SOURCE_TRANSPONDER,
) -> list[DirectSpeedSample]:
    """Extract direct ``velocity.linear.x`` samples from one tracked array."""

    try:
        array_stamp_ns = _stamp_ns(message.stamp)
        objects = message.objects
    except AttributeError as error:
        raise ContractError(
            "direct-speed reference is not a TrackedObjectArray"
        ) from error

    samples: list[DirectSpeedSample] = []
    for tracked in objects:
        try:
            object_id = int(tracked.header.id)
            source = int(tracked.header.source)
        except AttributeError as error:
            raise ContractError(
                "direct-speed reference object lacks race_msgs header fields"
            ) from error
        if object_id != target_id or source != expected_source:
            continue
        try:
            stamp_ns = _stamp_ns(tracked.header.stamp)
            frame_id = str(tracked.header.frame_id)
            speed_mps = _finite(
                tracked.velocity.linear.x,
                "reference.objects[].velocity.linear.x",
            )
        except AttributeError as error:
            raise ContractError(
                "direct-speed reference object lacks velocity.linear.x"
            ) from error
        if stamp_ns != array_stamp_ns:
            raise ContractError(
                "direct-speed object stamp differs from array stamp"
            )
        if frame_id != "map":
            raise ContractError(
                f"direct-speed id={target_id} reference frame must be map"
            )
        samples.append(
            DirectSpeedSample(stamp_ns=stamp_ns, speed_mps=speed_mps)
        )
    return samples


def read_direct_speed_reference_bag(
    path: Path,
    *,
    reference_topic: str,
    target_id: int = 10,
    expected_source: int = SOURCE_TRANSPONDER,
) -> DirectSpeedReference:
    """Read transponder-derived direct speed for offline evaluation only."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ContractError(
            "ROS 2 Python libraries are unavailable; source Jazzy and "
            "race_common before reading the direct-speed reference bag"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path.resolve()), storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    actual_type = topic_types.get(reference_topic)
    if actual_type != DIRECT_SPEED_REFERENCE_TYPE:
        raise ContractError(
            f"direct-speed reference topic {reference_topic!r} has type "
            f"{actual_type!r}, expected {DIRECT_SPEED_REFERENCE_TYPE!r}"
        )
    try:
        message_class = get_message(actual_type)
    except Exception as error:
        raise ContractError(
            f"cannot load {actual_type}; source race_common before evaluation"
        ) from error

    reader.set_filter(
        rosbag2_py.StorageFilter(topics=[reference_topic])
    )
    samples: list[DirectSpeedSample] = []
    topic_message_count = 0
    matching_object_count = 0
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        if topic != reference_topic:
            continue
        topic_message_count += 1
        message = deserialize_message(serialized, message_class)
        decoded = decode_direct_speed_reference(
            message,
            target_id=target_id,
            expected_source=expected_source,
        )
        matching_object_count += len(decoded)
        samples.extend(decoded)

    if not samples:
        raise ContractError(
            "reference bag contains no direct velocity.linear.x samples for "
            f"id={target_id}, source={expected_source}"
        )
    return DirectSpeedReference(
        samples=tuple(samples),
        provenance={
            "evidence_kind": "rosbag",
            "source_bag": str(path.resolve()),
            "reference_topic": reference_topic,
            "topic_type": actual_type,
            "target_id": target_id,
            "expected_source": expected_source,
            "source_name": "SOURCE_TRANSPONDER",
            "speed_field": "objects[].velocity.linear.x",
            "speed_frame": "target body frame",
            "topic_message_count": topic_message_count,
            "matching_object_count": matching_object_count,
            "usage_scope": "offline_evaluation_only",
        },
    )


def align_direct_speed_reference(
    reference: DirectSpeedReference,
    expected_stamps: Sequence[int],
    *,
    maximum_side_gap_s: float = 0.25,
) -> tuple[dict[int, float], dict[str, Any]]:
    """Align direct samples without differentiation, smoothing or extrapolation."""

    if maximum_side_gap_s <= 0.0:
        raise ContractError(
            "direct-speed maximum_side_gap_s must be positive"
        )
    by_stamp: dict[int, float] = {}
    duplicate_stamp_count = 0
    for index, sample in enumerate(reference.samples):
        stamp_ns = int(sample.stamp_ns)
        speed_mps = _finite(
            sample.speed_mps,
            f"direct_speed_reference.samples[{index}].speed_mps",
        )
        previous = by_stamp.get(stamp_ns)
        if previous is not None:
            duplicate_stamp_count += 1
            if not math.isclose(
                previous, speed_mps, rel_tol=0.0, abs_tol=1.0e-6
            ):
                raise ContractError(
                    "conflicting direct-speed samples share semantic stamp "
                    f"{stamp_ns}"
                )
            continue
        by_stamp[stamp_ns] = speed_mps
    if not by_stamp:
        raise ContractError(
            "direct speed truth is required; position-differential fallback "
            "is disabled"
        )

    ordered_stamps = sorted(by_stamp)
    aligned: dict[int, float] = {}
    exact_count = 0
    interpolated_count = 0
    unbracketed_count = 0
    side_gap_rejected_count = 0
    for raw_stamp in expected_stamps:
        stamp_ns = int(raw_stamp)
        index = bisect.bisect_left(ordered_stamps, stamp_ns)
        if (
            index < len(ordered_stamps)
            and ordered_stamps[index] == stamp_ns
        ):
            aligned[stamp_ns] = by_stamp[stamp_ns]
            exact_count += 1
            continue
        if index == 0 or index == len(ordered_stamps):
            unbracketed_count += 1
            continue
        before_stamp = ordered_stamps[index - 1]
        after_stamp = ordered_stamps[index]
        before_gap_s = (stamp_ns - before_stamp) / 1.0e9
        after_gap_s = (after_stamp - stamp_ns) / 1.0e9
        if (
            before_gap_s > maximum_side_gap_s
            or after_gap_s > maximum_side_gap_s
        ):
            side_gap_rejected_count += 1
            continue
        fraction = (stamp_ns - before_stamp) / (
            after_stamp - before_stamp
        )
        aligned[stamp_ns] = by_stamp[before_stamp] + fraction * (
            by_stamp[after_stamp] - by_stamp[before_stamp]
        )
        interpolated_count += 1

    if not aligned:
        raise ContractError(
            "no direct speed truth aligns to Stage-B reference frames; "
            "position-differential fallback is disabled"
        )
    return aligned, {
        "alignment_method": (
            "semantic_stamp exact match or linear interpolation of direct "
            "velocity.linear.x"
        ),
        "smoothing_applied": False,
        "differentiation_applied": False,
        "extrapolation_allowed": False,
        "maximum_side_gap_s": maximum_side_gap_s,
        "direct_speed_sample_count": len(by_stamp),
        "duplicate_stamp_count": duplicate_stamp_count,
        "requested_reference_frame_count": len(expected_stamps),
        "aligned_direct_speed_sample_count": len(aligned),
        "exact_sample_count": exact_count,
        "interpolated_sample_count": interpolated_count,
        "unbracketed_frame_count": unbracketed_count,
        "side_gap_rejected_frame_count": side_gap_rejected_count,
    }


def load_fixture_capture(path: Path) -> dict[str, Any]:
    capture = _load_json(path)
    if capture.get("schema_version") != 1:
        raise ContractError("fixture capture schema_version must be 1")
    if capture.get("artifact_kind") != NORMALIZED_CAPTURE_KIND:
        raise ContractError("input is not a normalized Stage-C capture")
    # JSON is intentionally never trusted as direct rosbag evidence.
    capture = dict(capture)
    capture["evidence_kind"] = "fixture"
    capture["source_bag"] = None
    return capture


def validate_capture(
    capture: Mapping[str, Any],
    expected_stamps: Sequence[int],
    *,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> list[dict[str, Any]]:
    profile = stage_b_contract_profile(contract_name)
    frames_value = capture.get("frames")
    if not isinstance(frames_value, list):
        raise ContractError("capture.frames must be an array")
    if len(frames_value) != profile.frames:
        raise ContractError(
            "track capture must contain exactly "
            f"{profile.frames} frames"
        )
    frames: list[dict[str, Any]] = []
    for index, value in enumerate(frames_value):
        frame = dict(_mapping(value, f"capture.frames[{index}]"))
        stamp = int(frame.get("stamp_ns", -1))
        if stamp != int(expected_stamps[index]):
            raise ContractError(
                f"track stamp mismatch at ordinal {index}: {stamp} != "
                f"{expected_stamps[index]}"
            )
        tracks_value = frame.get("tracks")
        if not isinstance(tracks_value, list):
            raise ContractError(f"frame {index} tracks must be an array")

        def normalize_tracks(
            values: list[Any], label: str
        ) -> list[dict[str, Any]]:
            normalized: list[dict[str, Any]] = []
            ids: set[tuple[int, int]] = set()
            for track_index, track_value in enumerate(values):
                track = dict(
                    _mapping(
                        track_value,
                        f"frame {index} {label} {track_index}",
                    )
                )
                track_epoch = int(track.get("track_epoch", 0))
                track_id = int(track.get("track_id", -1))
                if track_epoch < 0 or track_id <= 0:
                    raise ContractError(
                        "track_epoch must be non-negative and track_id "
                        "must be positive"
                    )
                identity = (track_epoch, track_id)
                if identity in ids:
                    raise ContractError(
                        f"duplicate composite track ID {identity} at "
                        f"frame {index}"
                    )
                ids.add(identity)
                lifecycle = str(track.get("lifecycle", ""))
                if lifecycle not in {"tentative", "confirmed"}:
                    raise ContractError(
                        f"invalid lifecycle {lifecycle!r}"
                    )

                def nonnegative_integer(field: str) -> int:
                    raw = track.get(field)
                    if isinstance(raw, bool) or not isinstance(raw, int):
                        raise ContractError(
                            f"frame {index} {label} {track_index} "
                            f"{field} must be an integer"
                        )
                    if raw < 0:
                        raise ContractError(
                            f"frame {index} {label} {track_index} "
                            f"{field} must be non-negative"
                        )
                    return raw

                def boolean_field(field: str) -> bool:
                    raw = track.get(field)
                    if not isinstance(raw, bool):
                        raise ContractError(
                            f"frame {index} {label} {track_index} "
                            f"{field} must be boolean"
                        )
                    return raw

                source_index = track.get("source_index")
                if (
                    isinstance(source_index, bool)
                    or not isinstance(source_index, int)
                ):
                    raise ContractError(
                        f"frame {index} {label} {track_index} "
                        "source_index must be an integer"
                    )
                covariance_value = track.get("covariance")
                if (
                    not isinstance(covariance_value, list)
                    or len(covariance_value) != 25
                ):
                    raise ContractError(
                        f"frame {index} {label} {track_index} "
                        "covariance must contain 25 values"
                    )
                covariance = [
                    _finite(
                        value,
                        f"frame {index} {label} {track_index} covariance",
                    )
                    for value in covariance_value
                ]
                normalized.append(
                    {
                        "track_epoch": track_epoch,
                        "track_id": track_id,
                        "track_uid": f"{track_epoch}:{track_id}",
                        "lifecycle": lifecycle,
                        "map_x_m": _finite(
                            track.get("map_x_m"), "map_x_m"
                        ),
                        "map_y_m": _finite(
                            track.get("map_y_m"), "map_y_m"
                        ),
                        "speed_mps": _finite(
                            track.get("speed_mps"), "speed_mps"
                        ),
                        "course_rad": _finite(
                            track.get("course_rad"), "course_rad"
                        ),
                        "yaw_rate_radps": _finite(
                            track.get("yaw_rate_radps"), "yaw_rate_radps"
                        ),
                        "age_iterations": nonnegative_integer(
                            "age_iterations"
                        ),
                        "total_hits": nonnegative_integer("total_hits"),
                        "hits_in_window": nonnegative_integer(
                            "hits_in_window"
                        ),
                        "history_size": nonnegative_integer("history_size"),
                        "consecutive_misses": nonnegative_integer(
                            "consecutive_misses"
                        ),
                        "associated": boolean_field("associated"),
                        "kinematics_initialized": boolean_field(
                            "kinematics_initialized"
                        ),
                        "source_index": source_index,
                        "innovation_squared": _finite(
                            track.get("innovation_squared"),
                            "innovation_squared",
                        ),
                        "covariance": covariance,
                        "position_covariance_trace": _finite(
                            track.get("position_covariance_trace"),
                            "position_covariance_trace",
                        ),
                    }
                )
            return normalized

        normalized_tracks = normalize_tracks(tracks_value, "track")
        if any(
            track["lifecycle"] != "confirmed"
            for track in normalized_tracks
        ):
            raise ContractError(
                "capture.tracks is the canonical confirmed-only output"
            )
        all_tracks_value = frame.get("all_tracks", tracks_value)
        if not isinstance(all_tracks_value, list):
            raise ContractError(f"frame {index} all_tracks must be an array")
        normalized_all_tracks = normalize_tracks(
            all_tracks_value, "all_track"
        )
        all_by_uid = {
            track["track_uid"]: track for track in normalized_all_tracks
        }
        for track in normalized_tracks:
            matching = all_by_uid.get(track["track_uid"])
            if matching is None or matching["lifecycle"] != "confirmed":
                raise ContractError(
                    "confirmed track missing from all_tracks"
                )
        frame["tracks"] = normalized_tracks
        frame["all_tracks"] = normalized_all_tracks
        for field in (
            "tracking_latency_ms",
            "segmentation_latency_ms",
            "detection_latency_ms",
        ):
            frame[field] = _finite(frame.get(field), field)
            if frame[field] < 0.0:
                raise ContractError(f"{field} must be non-negative")
        frames.append(frame)
    if semantic_stamp_sha256([frame["stamp_ns"] for frame in frames]) != (
        profile.semantic_stamp_sha256
    ):
        raise ContractError("track capture semantic stamp hash differs")
    return frames


def _check(
    checks: dict[str, dict[str, Any]],
    name: str,
    value: Any,
    operator: str,
    threshold: Any,
    passed: bool,
) -> None:
    checks[name] = {
        "value": value,
        "operator": operator,
        "threshold": threshold,
        "passed": bool(passed),
    }


def evaluate(
    stage_b_evaluation: Mapping[str, Any],
    capture: Mapping[str, Any],
    thresholds: Thresholds = Thresholds(),
    *,
    direct_speed_reference: DirectSpeedReference | None = None,
    raw_observability: RawObservabilityEvidence | None = None,
    reference_maximum_side_gap_s: float = 0.25,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> dict[str, Any]:
    """Build the complete Stage-C metric report from normalized tracks."""

    profile = stage_b_contract_profile(contract_name)
    if (
        not math.isfinite(
            thresholds.minimum_raw_observable_post_cold_start_recall
        )
        or not 0.0
        <= thresholds.minimum_raw_observable_post_cold_start_recall
        <= 1.0
        or isinstance(
            thresholds.maximum_raw_observable_missed_run_frames, bool
        )
        or thresholds.maximum_raw_observable_missed_run_frames < 0
        or isinstance(thresholds.minimum_raw_observable_window_scans, bool)
        or thresholds.minimum_raw_observable_window_scans <= 0
        or isinstance(thresholds.maximum_canonical_coasting_misses, bool)
        or thresholds.maximum_canonical_coasting_misses < 0
        or isinstance(
            thresholds.maximum_canonical_reappearances_after_hidden_gap,
            bool,
        )
        or thresholds.maximum_canonical_reappearances_after_hidden_gap < 0
    ):
        raise ContractError("output stability thresholds are invalid")
    if raw_observability is None and not profile.development_only:
        raise ContractError(
            "formal Stage-C evaluation requires bound raw-observability evidence"
        )
    if raw_observability is not None:
        if not isinstance(raw_observability, RawObservabilityEvidence):
            raise ContractError(
                "raw_observability must be validated RawObservabilityEvidence"
            )
        if (
            len(raw_observability.raw_observable_by_ordinal) != profile.frames
            or len(raw_observability.raw_roi_points_by_ordinal)
            != profile.frames
        ):
            raise ContractError("raw-observability evidence frame count differs")
        raw_provenance = _mapping(
            raw_observability.provenance, "raw_observability.provenance"
        )
        expected_raw_binding = {
            "aggregate_sha256": profile.aggregate_sha256,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
        }
        if (
            raw_provenance.get("result_binding") != expected_raw_binding
            or raw_provenance.get("raw_point_threshold")
            != RAW_OBSERVABLE_POINT_THRESHOLD
        ):
            raise ContractError("raw-observability evidence provenance differs")
    temporal_contract = stage_b_temporal_contract_name(
        stage_b_evaluation
    )
    project_minimum_tracking_probability = (
        profile.s_meas / profile.s_ref
        if thresholds.minimum_tracking_probability is None
        else thresholds.minimum_tracking_probability
    )
    if direct_speed_reference is None:
        raise ContractError(
            "direct speed truth is required; provide an offline reference "
            "bag/topic (position-differential fallback is disabled)"
        )
    if not isinstance(direct_speed_reference, DirectSpeedReference):
        raise ContractError(
            "direct_speed_reference must be a DirectSpeedReference"
        )
    stage_b_frames_value = stage_b_evaluation.get("frames")
    if not isinstance(stage_b_frames_value, list):
        raise ContractError("Stage-B evaluation frames are missing")
    if len(stage_b_frames_value) != profile.frames:
        raise ContractError(
            f"Stage-B evaluation must contain {profile.frames} frames"
        )
    stage_b_binding = _mapping(
        stage_b_evaluation.get("result_binding"),
        "stage_b_evaluation.result_binding",
    )
    if {
        "aggregate_sha256": stage_b_binding.get("aggregate_sha256"),
        "semantic_stamp_sha256": stage_b_binding.get(
            "semantic_stamp_sha256"
        ),
    } != {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }:
        raise ContractError(
            "Stage-B evaluation binding differs from selected contract"
        )
    stage_b_frames = [
        _mapping(frame, f"stage_b.frames[{index}]")
        for index, frame in enumerate(stage_b_frames_value)
    ]
    expected_stamps = [int(frame["stamp_ns"]) for frame in stage_b_frames]
    frames = validate_capture(
        capture,
        expected_stamps,
        contract_name=profile.name,
    )
    reference_frame_stamps = [
        int(frame["stamp_ns"])
        for frame in stage_b_frames
        if bool(frame.get("reference_resolved"))
    ]
    reference_speeds, speed_alignment = align_direct_speed_reference(
        direct_speed_reference,
        reference_frame_stamps,
        maximum_side_gap_s=reference_maximum_side_gap_s,
    )
    reference_provenance = dict(
        _mapping(
            direct_speed_reference.provenance,
            "direct_speed_reference.provenance",
        )
    )
    if (
        reference_provenance.get("topic_type")
        != DIRECT_SPEED_REFERENCE_TYPE
        or not reference_provenance.get("reference_topic")
        or int(reference_provenance.get("target_id", -1)) != 10
        or int(reference_provenance.get("expected_source", -1))
        != SOURCE_TRANSPONDER
    ):
        raise ContractError(
            "direct-speed provenance must identify an explicit "
            "race_msgs/TrackedObjectArray topic with id=10 and "
            "SOURCE_TRANSPONDER"
        )
    reference_sample_stamps = [
        int(sample.stamp_ns) for sample in direct_speed_reference.samples
    ]
    reference_provenance.update(speed_alignment)
    reference_provenance.update(
        {
            "reference_kind": "direct_transponder_speed",
            "speed_field": "objects[].velocity.linear.x",
            "first_direct_speed_stamp_ns": min(reference_sample_stamps),
            "last_direct_speed_stamp_ns": max(reference_sample_stamps),
            "fallback_mode": "DISABLED",
            "online_tracker_input": False,
            "usage_scope": "offline_evaluation_only",
        }
    )

    frame_reports: list[dict[str, Any]] = []
    track_matches = 0
    persistent_true_frames = 0
    unresolved_tracks = 0
    canonical_maximum_consecutive_misses = 0
    canonical_frames_over_coasting_limit = 0
    canonical_presence_by_uid: dict[str, list[dict[str, Any]]] = {}
    duplicate_target_gate_tracks = 0
    pair_count = 0
    speed_count = 0
    map_x_errors: list[float] = []
    map_y_errors: list[float] = []
    map_radial_errors: list[float] = []
    paired_map_x_errors: list[float] = []
    paired_map_y_errors: list[float] = []
    paired_map_radial_errors: list[float] = []
    local_x_errors: list[float] = []
    local_y_errors: list[float] = []
    raw_map_radial_errors: list[float] = []
    raw_local_x_errors: list[float] = []
    raw_local_y_errors: list[float] = []
    speed_errors: list[float] = []
    absolute_speed_errors: list[float] = []
    update_state_errors: dict[str, dict[str, list[float]]] = {
        name: {"position": [], "speed": []}
        for name in (
            "associated",
            "coasting",
            "coasting_misses_1_2",
            "coasting_misses_ge_3",
            "coasting_other",
        )
    }
    moving_speed_cohorts: dict[float, dict[str, Any]] = {
        threshold: {
            "eligible_direct_reference_frames": 0,
            "absolute_speed_errors": [],
        }
        for threshold in (2.0, 5.0)
    }
    first_measurement_stamp_ns: list[int | None] = [
        None
    ] * profile.windows
    first_confirmed_track_stamp_ns: list[int | None] = [
        None
    ] * profile.windows
    track_matches_by_window = [0] * profile.windows
    persistent_true_by_window = [0] * profile.windows
    continuity = [
        {
            "last_uid": None,
            "had_unmatched_gap": False,
        }
        for _ in range(profile.windows)
    ]
    consecutive_id_switches = 0
    fragmentations = 0
    reidentifications_after_gap = 0
    previous_alive_outside_gate = 0
    previous_not_alive = 0
    feasible_identity_kept = 0
    tracking_gaps_recovered_same_id = 0

    for ordinal, (stage_b_frame, capture_frame) in enumerate(
        zip(stage_b_frames, frames)
    ):
        window_index = ordinal // profile.frames_per_window
        stamp_ns = int(stage_b_frame["stamp_ns"])
        reference_resolved = bool(stage_b_frame.get("reference_resolved"))
        target = stage_b_target_at_output_time(
            stage_b_frame,
            temporal_contract,
        )
        speed_reference_mps = reference_speeds.get(stamp_ns)
        speed_error_mps: float | None = None
        if speed_reference_mps is not None:
            for threshold, cohort in moving_speed_cohorts.items():
                if speed_reference_mps > threshold:
                    cohort["eligible_direct_reference_frames"] += 1
        confirmed = [
            track
            for track in capture_frame["tracks"]
            if track["lifecycle"] == "confirmed"
        ]
        for track in confirmed:
            canonical_presence_by_uid.setdefault(
                str(track["track_uid"]), []
            ).append(
                {
                    "ordinal": ordinal,
                    "associated": bool(track["associated"]),
                    "consecutive_misses": int(
                        track["consecutive_misses"]
                    ),
                    "total_hits": int(track["total_hits"]),
                    "source_index": int(track["source_index"]),
                    "map_x_m": float(track["map_x_m"]),
                    "map_y_m": float(track["map_y_m"]),
                    "speed_mps": float(track["speed_mps"]),
                    "position_covariance_trace": float(
                        track["position_covariance_trace"]
                    ),
                }
            )
        frame_maximum_consecutive_misses = max(
            (int(track["consecutive_misses"]) for track in confirmed),
            default=0,
        )
        canonical_maximum_consecutive_misses = max(
            canonical_maximum_consecutive_misses,
            frame_maximum_consecutive_misses,
        )
        canonical_frames_over_coasting_limit += int(
            frame_maximum_consecutive_misses
            > thresholds.maximum_canonical_coasting_misses
        )
        matched_track: Mapping[str, Any] | None = None
        matched_distance: float | None = None
        target_gate_count = 0
        candidate_distances: list[
            tuple[float, int, int, Mapping[str, Any]]
        ] = []
        if reference_resolved and isinstance(target, Mapping):
            for track in confirmed:
                dx = track["map_x_m"] - float(target["map_x_m"])
                dy = track["map_y_m"] - float(target["map_y_m"])
                distance = math.hypot(dx, dy)
                if distance <= thresholds.association_gate_m:
                    target_gate_count += 1
                    candidate_distances.append(
                        (
                            distance,
                            int(track["track_epoch"]),
                            int(track["track_id"]),
                            track,
                        )
                    )
            if candidate_distances:
                candidate_distances.sort(key=lambda item: item[:3])
                previous_uid = continuity[window_index]["last_uid"]
                previous_candidate = next(
                    (
                        candidate
                        for candidate in candidate_distances
                        if candidate[3]["track_uid"] == previous_uid
                    ),
                    None,
                )
                # Offline association is temporally continuous: a nearer
                # newcomer cannot steal the labelled proxy while the previous
                # composite ID remains inside the same fixed 5 m gate.
                selected = previous_candidate or candidate_distances[0]
                matched_distance, _, _, matched_track = selected
                if previous_candidate is not None:
                    feasible_identity_kept += 1
        duplicate_target_gate_tracks += max(0, target_gate_count - 1)
        unresolved_tracks += len(confirmed) - (1 if matched_track else 0)
        state = continuity[window_index]
        previous_uid = state["last_uid"]
        if matched_track is None:
            if previous_uid is not None:
                state["had_unmatched_gap"] = True
        else:
            current_uid = str(matched_track["track_uid"])
            if previous_uid is not None:
                previous_alive = any(
                    track["track_uid"] == previous_uid for track in confirmed
                )
                previous_feasible = any(
                    candidate[3]["track_uid"] == previous_uid
                    for candidate in candidate_distances
                )
                if current_uid != previous_uid:
                    fragmentations += 1
                    if previous_feasible:
                        # This is fail-closed and should be impossible with
                        # the selection rule above.
                        consecutive_id_switches += 1
                    elif previous_alive:
                        previous_alive_outside_gate += 1
                    else:
                        previous_not_alive += 1
                    if state["had_unmatched_gap"]:
                        reidentifications_after_gap += 1
                elif state["had_unmatched_gap"]:
                    tracking_gaps_recovered_same_id += 1
            state["last_uid"] = current_uid
            state["had_unmatched_gap"] = False

        raw_association = _mapping(
            stage_b_frame.get("association") or {}, "association"
        )
        measurement_matched = bool(raw_association.get("matched"))
        if (
            measurement_matched
            and first_measurement_stamp_ns[window_index] is None
        ):
            first_measurement_stamp_ns[window_index] = stamp_ns
        if matched_track is not None and isinstance(target, Mapping):
            if (
                first_measurement_stamp_ns[window_index] is not None
                and first_confirmed_track_stamp_ns[window_index] is None
            ):
                first_confirmed_track_stamp_ns[window_index] = stamp_ns
            track_matches += 1
            track_matches_by_window[window_index] += 1
            if not measurement_matched:
                persistent_true_frames += 1
                persistent_true_by_window[window_index] += 1
            dx = float(matched_track["map_x_m"]) - float(target["map_x_m"])
            dy = float(matched_track["map_y_m"]) - float(target["map_y_m"])
            absolute_position_error = math.hypot(dx, dy)
            map_x_errors.append(dx)
            map_y_errors.append(dy)
            map_radial_errors.append(absolute_position_error)

            if bool(matched_track["associated"]):
                update_state_keys = ("associated",)
            else:
                consecutive_misses = int(
                    matched_track["consecutive_misses"]
                )
                if 1 <= consecutive_misses <= 2:
                    miss_bucket = "coasting_misses_1_2"
                elif consecutive_misses >= 3:
                    miss_bucket = "coasting_misses_ge_3"
                else:
                    miss_bucket = "coasting_other"
                update_state_keys = ("coasting", miss_bucket)
            for key in update_state_keys:
                update_state_errors[key]["position"].append(
                    absolute_position_error
                )

            if measurement_matched:
                pair_count += 1
                paired_map_x_errors.append(dx)
                paired_map_y_errors.append(dy)
                paired_map_radial_errors.append(math.hypot(dx, dy))
                raw_map_x = float(raw_association["map_error_x_m"])
                raw_map_y = float(raw_association["map_error_y_m"])
                raw_local_x = float(raw_association["error_x_m"])
                raw_local_y = float(raw_association["error_y_m"])
                raw_map_radial_errors.append(
                    float(raw_association["map_position_error_m"])
                )
                raw_local_x_errors.append(raw_local_x)
                raw_local_y_errors.append(raw_local_y)
                if math.hypot(raw_local_x, raw_local_y) > 1.0e-6:
                    ego_yaw = math.atan2(
                        raw_map_y, raw_map_x
                    ) - math.atan2(raw_local_y, raw_local_x)
                    cosine = math.cos(ego_yaw)
                    sine = math.sin(ego_yaw)
                    local_x_errors.append(cosine * dx + sine * dy)
                    local_y_errors.append(-sine * dx + cosine * dy)

            if speed_reference_mps is not None:
                speed_error_mps = (
                    float(matched_track["speed_mps"])
                    - speed_reference_mps
                )
                speed_errors.append(speed_error_mps)
                absolute_speed_errors.append(abs(speed_error_mps))
                speed_count += 1
                for key in update_state_keys:
                    update_state_errors[key]["speed"].append(
                        abs(speed_error_mps)
                    )
                for threshold, cohort in moving_speed_cohorts.items():
                    if speed_reference_mps > threshold:
                        cohort["absolute_speed_errors"].append(
                            abs(speed_error_mps)
                        )

        frame_reports.append(
            {
                "ordinal": ordinal,
                "window_index": window_index,
                "stamp_ns": stamp_ns,
                "S_all": True,
                "S_ref": reference_resolved,
                "S_meas": measurement_matched,
                "S_track": matched_track is not None,
                "S_raw_observable": (
                    bool(
                        raw_observability.raw_observable_by_ordinal[ordinal]
                    )
                    if raw_observability is not None
                    else None
                ),
                "raw_roi_points": (
                    int(
                        raw_observability.raw_roi_points_by_ordinal[ordinal]
                    )
                    if raw_observability is not None
                    else None
                ),
                "S_pair": measurement_matched and matched_track is not None,
                "S_speed": (
                    matched_track is not None
                    and speed_reference_mps is not None
                ),
                "direct_speed_reference_mps": speed_reference_mps,
                "track_speed_mps": (
                    float(matched_track["speed_mps"])
                    if matched_track is not None
                    else None
                ),
                "direct_speed_error_mps": speed_error_mps,
                "matched_track_id": (
                    int(matched_track["track_id"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_epoch": (
                    int(matched_track["track_epoch"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_uid": (
                    str(matched_track["track_uid"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_associated": (
                    bool(matched_track["associated"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_consecutive_misses": (
                    int(matched_track["consecutive_misses"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_age_iterations": (
                    int(matched_track["age_iterations"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_total_hits": (
                    int(matched_track["total_hits"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_hits_in_window": (
                    int(matched_track["hits_in_window"])
                    if matched_track is not None
                    else None
                ),
                "matched_track_history_size": (
                    int(matched_track["history_size"])
                    if matched_track is not None
                    else None
                ),
                "matched_distance_m": matched_distance,
                "confirmed_tracks": len(confirmed),
                "unresolved_open_world_tracks": (
                    len(confirmed) - (1 if matched_track else 0)
                ),
                "target_gate_track_count": target_gate_count,
            }
        )

    def update_state_report(name: str) -> dict[str, Any]:
        values = update_state_errors[name]
        return {
            "matched_track_frames": len(values["position"]),
            "position_absolute_error_m": distribution(values["position"]),
            "speed_absolute_error_mps": distribution(values["speed"]),
        }

    confirmation_windows: list[dict[str, Any]] = []
    confirmation_ages_s: list[float] = []
    for window_index in range(profile.windows):
        measurement_stamp = first_measurement_stamp_ns[window_index]
        track_stamp = first_confirmed_track_stamp_ns[window_index]
        confirmation_age_s: float | None = None
        if measurement_stamp is not None and track_stamp is not None:
            confirmation_age_s = (track_stamp - measurement_stamp) / 1.0e9
            if confirmation_age_s < 0.0:
                raise ContractError(
                    "confirmation diagnostic produced a negative age"
                )
            confirmation_ages_s.append(confirmation_age_s)
        confirmation_windows.append(
            {
                "window_index": window_index,
                "first_S_meas_stamp_ns": measurement_stamp,
                "first_matched_confirmed_S_track_stamp_ns": track_stamp,
                "confirmation_age_s": confirmation_age_s,
            }
        )

    canonical_track_continuity: list[dict[str, Any]] = []
    canonical_reappearances_after_hidden_gap = 0
    for uid in sorted(
        canonical_presence_by_uid,
        key=lambda value: tuple(int(part) for part in value.split(":")),
    ):
        samples = canonical_presence_by_uid[uid]
        runs: list[dict[str, int]] = []
        run_start = int(samples[0]["ordinal"])
        run_end = run_start
        for sample in samples[1:]:
            ordinal = int(sample["ordinal"])
            if ordinal != run_end + 1:
                runs.append(
                    {
                        "start_ordinal": run_start,
                        "end_ordinal": run_end,
                        "frames": run_end - run_start + 1,
                    }
                )
                run_start = ordinal
            run_end = ordinal
        runs.append(
            {
                "start_ordinal": run_start,
                "end_ordinal": run_end,
                "frames": run_end - run_start + 1,
            }
        )
        reappearances = len(runs) - 1
        canonical_reappearances_after_hidden_gap += reappearances
        path_length_m = sum(
            math.hypot(
                float(current["map_x_m"]) - float(previous["map_x_m"]),
                float(current["map_y_m"]) - float(previous["map_y_m"]),
            )
            for previous, current in zip(samples, samples[1:])
        )
        state_displacement_m = math.hypot(
            float(samples[-1]["map_x_m"]) - float(samples[0]["map_x_m"]),
            float(samples[-1]["map_y_m"]) - float(samples[0]["map_y_m"]),
        )
        associated_frames = sum(
            int(bool(sample["associated"])) for sample in samples
        )
        canonical_track_continuity.append(
            {
                "track_uid": uid,
                "canonical_frames": len(samples),
                "associated_frames": associated_frames,
                "associated_fraction": associated_frames / len(samples),
                "coasting_frames": len(samples) - associated_frames,
                "associated_source_index_available_frames": sum(
                    int(
                        bool(sample["associated"])
                        and int(sample["source_index"]) >= 0
                    )
                    for sample in samples
                ),
                "maximum_consecutive_misses": max(
                    int(sample["consecutive_misses"])
                    for sample in samples
                ),
                "maximum_total_hits": max(
                    int(sample["total_hits"]) for sample in samples
                ),
                "state_path_length_m": path_length_m,
                "state_displacement_m": state_displacement_m,
                "speed_mps": distribution(
                    [float(sample["speed_mps"]) for sample in samples]
                ),
                "position_covariance_trace": distribution(
                    [
                        float(sample["position_covariance_trace"])
                        for sample in samples
                    ]
                ),
                "runs": runs,
                "reappearances_after_hidden_gap": reappearances,
            }
        )

    stratified_diagnostics = {
        "acceptance_gated": False,
        "uses_ground_truth_online": False,
        "ground_truth_usage": "offline_diagnostics_only",
        "matched_track_update_state": {
            "denominator": "S_track",
            "associated": update_state_report("associated"),
            "coasting": {
                **update_state_report("coasting"),
                "by_consecutive_misses": {
                    "1_to_2": update_state_report(
                        "coasting_misses_1_2"
                    ),
                    "3_or_more": update_state_report(
                        "coasting_misses_ge_3"
                    ),
                    "other": update_state_report("coasting_other"),
                },
            },
        },
        "moving_direct_speed_cohorts": {
            f"gt_speed_gt_{threshold:g}_mps": {
                "predicate": (
                    f"direct offline GT speed > {threshold:g} m/s"
                ),
                "eligible_direct_reference_frames": int(
                    cohort["eligible_direct_reference_frames"]
                ),
                "speed_absolute_error_mps": distribution(
                    cohort["absolute_speed_errors"]
                ),
            }
            for threshold, cohort in moving_speed_cohorts.items()
        },
        "confirmation_age": {
            "definition": (
                "within each semantic window, elapsed time from first "
                "S_meas to first later-or-equal matched confirmed S_track"
            ),
            "windows": confirmation_windows,
            "confirmed_window_count": len(confirmation_ages_s),
            "unconfirmed_or_unmeasured_window_count": (
                profile.windows - len(confirmation_ages_s)
            ),
            "summary_s": distribution(confirmation_ages_s),
        },
    }

    bins: dict[str, Any] = {}
    for lower in range(-100, 100, 10):
        upper = lower + 10
        eligible = [
            (stage_b_frame, frame_report)
            for stage_b_frame, frame_report in zip(
                stage_b_frames, frame_reports
            )
            if frame_report["S_ref"]
            and isinstance(stage_b_frame.get("target"), Mapping)
            and lower <= float(stage_b_frame["target"]["x_m"]) < upper
        ]
        detected = sum(report["S_meas"] for _, report in eligible)
        tracked = sum(report["S_track"] for _, report in eligible)
        bins[f"[{lower},{upper})"] = {
            "denominator": "S_ref",
            "eligible": len(eligible),
            "detected": detected,
            "detection_probability": (
                detected / len(eligible) if eligible else None
            ),
            "detection_wilson_95": wilson_95(detected, len(eligible)),
            "tracked": tracked,
            "tracking_confirmation_probability": (
                tracked / len(eligible) if eligible else None
            ),
            "tracking_wilson_95": wilson_95(tracked, len(eligible)),
        }

    reach = [
        report
        for stage_b_frame, report in zip(stage_b_frames, frame_reports)
        if report["S_ref"]
        and isinstance(stage_b_frame.get("target"), Mapping)
        and 75.0 <= float(stage_b_frame["target"]["x_m"]) <= 85.0
    ]
    tracking_probability = track_matches / profile.s_ref
    cold_start_ordinals_by_window: list[list[int]] = []
    cold_start_ordinals: set[int] = set()
    for window_index in range(profile.windows):
        window_measurements = [
            report
            for report in frame_reports
            if report["window_index"] == window_index and report["S_meas"]
        ]
        excluded = [
            int(report["ordinal"])
            for report in window_measurements[
                : PAPER_CONFIRMATION_HITS - 1
            ]
        ]
        cold_start_ordinals_by_window.append(excluded)
        cold_start_ordinals.update(excluded)
    post_cold_start_frames = [
        report
        for report in frame_reports
        if int(report["ordinal"]) not in cold_start_ordinals
    ]
    post_cold_start_s_ref = sum(
        int(bool(report["S_ref"])) for report in post_cold_start_frames
    )
    post_cold_start_s_meas = sum(
        int(bool(report["S_meas"])) for report in post_cold_start_frames
    )
    post_cold_start_s_track = sum(
        int(bool(report["S_track"])) for report in post_cold_start_frames
    )
    post_cold_start_detection_probability = (
        post_cold_start_s_meas / post_cold_start_s_ref
        if post_cold_start_s_ref
        else None
    )
    post_cold_start_tracking_probability = (
        post_cold_start_s_track / post_cold_start_s_ref
        if post_cold_start_s_ref
        else None
    )
    post_cold_start_probability_delta = (
        post_cold_start_tracking_probability
        - post_cold_start_detection_probability
        if post_cold_start_tracking_probability is not None
        and post_cold_start_detection_probability is not None
        else None
    )
    raw_observable_post_cold_start_recall: float | None = None
    raw_observable_maximum_missed_run: int | None = None
    raw_observable_continuity_assessable = False
    raw_observable_stability: dict[str, Any]
    if raw_observability is None:
        raw_observable_stability = {
            "status": "NOT_RUN_DEVELOPMENT_PROFILE",
            "acceptance_gated": False,
            "raw_point_threshold": RAW_OBSERVABLE_POINT_THRESHOLD,
            "total": None,
            "windows": [],
        }
    else:
        raw_windows: list[dict[str, Any]] = []
        total_eligible = 0
        total_tracked = 0
        total_post_cold_eligible = 0
        total_post_cold_tracked = 0
        qualifying_window_count = 0
        unassessable_window_count = 0
        assessed_missed_runs: list[int] = []
        for window_index in range(profile.windows):
            window_reports = [
                report
                for report in frame_reports
                if report["window_index"] == window_index
            ]
            eligible_reports = [
                report
                for report in window_reports
                if report["S_raw_observable"] is True
            ]
            tracked_reports = [
                report for report in eligible_reports if report["S_track"]
            ]
            post_cold_eligible = [
                report
                for report in eligible_reports
                if int(report["ordinal"]) not in cold_start_ordinals
            ]
            post_cold_tracked = [
                report for report in post_cold_eligible if report["S_track"]
            ]
            eligible_count = len(eligible_reports)
            tracked_count = len(tracked_reports)
            post_cold_eligible_count = len(post_cold_eligible)
            post_cold_tracked_count = len(post_cold_tracked)
            total_eligible += eligible_count
            total_tracked += tracked_count
            total_post_cold_eligible += post_cold_eligible_count
            total_post_cold_tracked += post_cold_tracked_count

            qualifies_for_continuity = (
                eligible_count
                >= thresholds.minimum_raw_observable_window_scans
            )
            if qualifies_for_continuity:
                qualifying_window_count += 1
            first_tracked = tracked_reports[0] if tracked_reports else None
            longest_missed_run: int | None = None
            if first_tracked is not None:
                longest_missed_run = 0
                current_missed_run = 0
                first_tracked_ordinal = int(first_tracked["ordinal"])
                for report in window_reports:
                    if int(report["ordinal"]) <= first_tracked_ordinal:
                        continue
                    if report["S_raw_observable"] is not True:
                        current_missed_run = 0
                    elif report["S_track"]:
                        current_missed_run = 0
                    else:
                        current_missed_run += 1
                        longest_missed_run = max(
                            longest_missed_run, current_missed_run
                        )
            if qualifies_for_continuity:
                if longest_missed_run is None:
                    unassessable_window_count += 1
                else:
                    assessed_missed_runs.append(longest_missed_run)
            raw_windows.append(
                {
                    "window_index": window_index,
                    "eligible": eligible_count,
                    "tracked": tracked_count,
                    "recall": (
                        tracked_count / eligible_count
                        if eligible_count
                        else None
                    ),
                    "post_cold_start": {
                        "eligible": post_cold_eligible_count,
                        "tracked": post_cold_tracked_count,
                        "recall": (
                            post_cold_tracked_count
                            / post_cold_eligible_count
                            if post_cold_eligible_count
                            else None
                        ),
                    },
                    "qualifies_for_continuity_gate": (
                        qualifies_for_continuity
                    ),
                    "first_raw_observable_tracked_ordinal": (
                        int(first_tracked["ordinal"])
                        if first_tracked is not None
                        else None
                    ),
                    "first_raw_observable_tracked_stamp_ns": (
                        int(first_tracked["stamp_ns"])
                        if first_tracked is not None
                        else None
                    ),
                    "longest_consecutive_raw_observable_missed_run_after_first_track_frames": (
                        longest_missed_run
                    ),
                }
            )
        raw_observable_post_cold_start_recall = (
            total_post_cold_tracked / total_post_cold_eligible
            if total_post_cold_eligible
            else None
        )
        raw_observable_maximum_missed_run = (
            max(assessed_missed_runs) if assessed_missed_runs else None
        )
        raw_observable_continuity_assessable = (
            qualifying_window_count > 0 and unassessable_window_count == 0
        )
        raw_observable_stability = {
            "status": "EVALUATED",
            "acceptance_gated": True,
            "raw_point_threshold": RAW_OBSERVABLE_POINT_THRESHOLD,
            "provenance": dict(raw_observability.provenance),
            "cold_start_exclusion": {
                "confirmation_hits": PAPER_CONFIRMATION_HITS,
                "definition": (
                    "exclude the first Mc-1 frozen Stage-B S_meas ordinals "
                    "in each semantic reset window"
                ),
                "excluded_ordinals_by_window": (
                    cold_start_ordinals_by_window
                ),
            },
            "total": {
                "eligible": total_eligible,
                "tracked": total_tracked,
                "recall": (
                    total_tracked / total_eligible
                    if total_eligible
                    else None
                ),
                "post_cold_start": {
                    "eligible": total_post_cold_eligible,
                    "tracked": total_post_cold_tracked,
                    "recall": raw_observable_post_cold_start_recall,
                },
            },
            "continuity_gate": {
                "minimum_eligible_scans_per_window": (
                    thresholds.minimum_raw_observable_window_scans
                ),
                "qualifying_window_count": qualifying_window_count,
                "unassessable_window_count": unassessable_window_count,
                "maximum_longest_missed_run_frames": (
                    raw_observable_maximum_missed_run
                ),
            },
            "windows": raw_windows,
        }
    map_radial = distribution(map_radial_errors)
    paired_map_x = distribution(paired_map_x_errors)
    paired_map_y = distribution(paired_map_y_errors)
    paired_map_radial = distribution(paired_map_radial_errors)
    map_x = distribution(map_x_errors)
    map_y = distribution(map_y_errors)
    local_x = distribution(local_x_errors)
    local_y = distribution(local_y_errors)
    raw_radial = distribution(raw_map_radial_errors)
    raw_local_x = distribution(raw_local_x_errors)
    raw_local_y = distribution(raw_local_y_errors)
    speed_signed = distribution(speed_errors)
    speed_absolute = distribution(absolute_speed_errors)
    tracking_latency = distribution(
        [float(frame["tracking_latency_ms"]) for frame in frames]
    )
    pipeline_values = [
        float(frame["segmentation_latency_ms"])
        + float(frame["detection_latency_ms"])
        + float(frame["tracking_latency_ms"])
        for frame in frames
    ]
    pipeline_latency = distribution(pipeline_values)

    checks: dict[str, dict[str, Any]] = {}
    _check(
        checks,
        "paired_scans",
        pair_count,
        ">=",
        thresholds.minimum_paired_scans,
        pair_count >= thresholds.minimum_paired_scans,
    )
    _check(
        checks,
        "speed_scans",
        speed_count,
        ">=",
        thresholds.minimum_speed_scans,
        speed_count >= thresholds.minimum_speed_scans,
    )
    _check(
        checks,
        "tracking_probability",
        tracking_probability,
        ">=",
        project_minimum_tracking_probability,
        tracking_probability >= project_minimum_tracking_probability,
    )
    _check(
        checks,
        "persistent_true_frames",
        persistent_true_frames,
        ">=",
        thresholds.minimum_persistent_true_frames,
        persistent_true_frames >= thresholds.minimum_persistent_true_frames,
    )
    _check(
        checks,
        "consecutive_id_switches",
        consecutive_id_switches,
        "<=",
        thresholds.maximum_consecutive_id_switches,
        consecutive_id_switches <= thresholds.maximum_consecutive_id_switches,
    )
    _check(
        checks,
        "median_position_error_m",
        paired_map_radial["median"],
        "<=",
        thresholds.maximum_median_position_error_m,
        paired_map_radial["median"] is not None
        and paired_map_radial["median"]
        <= thresholds.maximum_median_position_error_m,
    )
    _check(
        checks,
        "p95_position_error_m",
        paired_map_radial["p95"],
        "<=",
        thresholds.maximum_p95_position_error_m,
        paired_map_radial["p95"] is not None
        and paired_map_radial["p95"]
        <= thresholds.maximum_p95_position_error_m,
    )
    paired_track_p95 = paired_map_radial["p95"]
    _check(
        checks,
        "paired_tracking_p95_not_worse_than_raw",
        paired_track_p95,
        "<=",
        raw_radial["p95"],
        paired_track_p95 is not None
        and raw_radial["p95"] is not None
        and paired_track_p95 <= raw_radial["p95"],
    )
    for name, metric in (("x", local_x), ("y", local_y)):
        _check(
            checks,
            f"absolute_local_{name}_bias_m",
            abs(metric["mean"]) if metric["mean"] is not None else None,
            "<=",
            thresholds.maximum_absolute_local_axis_bias_m,
            metric["mean"] is not None
            and abs(metric["mean"])
            <= thresholds.maximum_absolute_local_axis_bias_m,
        )
    _check(
        checks,
        "median_absolute_speed_error_mps",
        speed_absolute["median"],
        "<=",
        thresholds.maximum_median_absolute_speed_error_mps,
        speed_absolute["median"] is not None
        and speed_absolute["median"]
        <= thresholds.maximum_median_absolute_speed_error_mps,
    )
    _check(
        checks,
        "p95_absolute_speed_error_mps",
        speed_absolute["p95"],
        "<=",
        thresholds.maximum_p95_absolute_speed_error_mps,
        speed_absolute["p95"] is not None
        and speed_absolute["p95"]
        <= thresholds.maximum_p95_absolute_speed_error_mps,
    )
    _check(
        checks,
        "tracking_latency_p95_ms",
        tracking_latency["p95"],
        "<=",
        thresholds.maximum_tracking_latency_p95_ms,
        tracking_latency["p95"] is not None
        and tracking_latency["p95"]
        <= thresholds.maximum_tracking_latency_p95_ms,
    )
    _check(
        checks,
        "tracking_latency_maximum_ms",
        tracking_latency["maximum"],
        "<=",
        thresholds.maximum_tracking_latency_ms,
        tracking_latency["maximum"] is not None
        and tracking_latency["maximum"]
        <= thresholds.maximum_tracking_latency_ms,
    )
    _check(
        checks,
        "pipeline_latency_maximum_ms",
        pipeline_latency["maximum"],
        "<",
        thresholds.maximum_pipeline_latency_ms,
        pipeline_latency["maximum"] is not None
        and pipeline_latency["maximum"]
        < thresholds.maximum_pipeline_latency_ms,
    )
    _check(
        checks,
        "canonical_maximum_consecutive_misses",
        canonical_maximum_consecutive_misses,
        "<=",
        thresholds.maximum_canonical_coasting_misses,
        canonical_maximum_consecutive_misses
        <= thresholds.maximum_canonical_coasting_misses,
    )
    _check(
        checks,
        "canonical_reappearances_after_hidden_gap",
        canonical_reappearances_after_hidden_gap,
        "<=",
        thresholds.maximum_canonical_reappearances_after_hidden_gap,
        canonical_reappearances_after_hidden_gap
        <= thresholds.maximum_canonical_reappearances_after_hidden_gap,
    )
    if raw_observability is not None:
        _check(
            checks,
            "raw_observable_post_cold_start_recall",
            raw_observable_post_cold_start_recall,
            ">=",
            thresholds.minimum_raw_observable_post_cold_start_recall,
            raw_observable_post_cold_start_recall is not None
            and raw_observable_post_cold_start_recall
            >= thresholds.minimum_raw_observable_post_cold_start_recall,
        )
        _check(
            checks,
            "raw_observable_longest_missed_run_after_first_track_frames",
            raw_observable_maximum_missed_run,
            "<=",
            thresholds.maximum_raw_observable_missed_run_frames,
            raw_observable_continuity_assessable
            and raw_observable_maximum_missed_run is not None
            and raw_observable_maximum_missed_run
            <= thresholds.maximum_raw_observable_missed_run_frames,
        )

    # The paper publishes neither a 3 m radial p95 bound, a 3 m/s speed p95
    # bound, nor a global requirement that confirmed-track probability must
    # be at least raw detection probability. It also explicitly states that
    # the chosen EKF tuning sacrifices x/y precision to obtain smooth
    # velocity. These are project diagnostics, not Section-V claims.
    #
    # In particular, the formal evidence consists of deliberately disjoint
    # windows. Each reset pays the paper's fixed Mc=6 confirmation delay
    # again. The raw probability comparison remains unmodified and honest,
    # while the cold-start-excluded diagnostic below is advisory only.
    project_check_names = {
        "p95_position_error_m",
        "paired_tracking_p95_not_worse_than_raw",
        "p95_absolute_speed_error_mps",
        "tracking_probability",
    }
    engineering_check_names = set(checks) - project_check_names
    engineering_failures = sorted(
        name
        for name in engineering_check_names
        if not checks[name]["passed"]
    )
    project_gate_shortfalls = sorted(
        name
        for name in project_check_names
        if not checks[name]["passed"]
    )
    evidence_kind = str(capture.get("evidence_kind"))
    real_track_bag_evidence = evidence_kind == "rosbag"
    reference_evidence_kind = str(
        reference_provenance.get("evidence_kind")
    )
    real_reference_bag_evidence = (
        reference_evidence_kind == "rosbag"
        and bool(reference_provenance.get("source_bag"))
    )
    complete_real_bag_evidence = (
        real_track_bag_evidence and real_reference_bag_evidence
    )
    stage_b_failures = set(
        str(value)
        for value in _mapping(
            stage_b_evaluation.get("acceptance") or {}, "acceptance"
        ).get("failures", [])
    )
    stage_b_project_gate_shortfalls = sorted(
        {
            "overall_recall",
            "overall_recall_wilson_lower",
            "near_abs_x_le_40_recall",
            "near_recall_wilson_lower",
            "p95_position_error_m",
            "map_p95_position_error_m",
        }
        & stage_b_failures
    )
    stage_b_project_gate_shortfall = bool(
        stage_b_project_gate_shortfalls
    )
    tracking_effect_checks = {
        "tracking_probability",
        "persistent_true_frames",
        "median_position_error_m",
        "p95_position_error_m",
        "paired_tracking_p95_not_worse_than_raw",
        "median_absolute_speed_error_mps",
        "p95_absolute_speed_error_mps",
    }
    project_tracking_gates_pass = all(
        checks[name]["passed"] for name in tracking_effect_checks
    )
    if not complete_real_bag_evidence:
        section_v_verdict = "NOT_RUN"
    elif profile.development_only:
        section_v_verdict = "NOT_RUN"
    else:
        # Figure 9's same-reference 2.5D benchmark is not run here; Figure
        # 10's point-semantic vehicle/wall truth and Figure 11's exhaustive
        # semantic false-positive denominator do not exist in Laguna.  A
        # project threshold or relation to the paper's approximate 26 ms
        # mean must therefore never manufacture PASS/SHORTFALL.
        section_v_verdict = "NOT_OBSERVABLE"

    pipeline_mean_ms = pipeline_latency["mean"]
    if pipeline_mean_ms is None:
        latency_relation = "NOT_OBSERVABLE"
    elif math.isclose(float(pipeline_mean_ms), 26.0, abs_tol=1.0e-12):
        latency_relation = "EQUAL_TO_REPORTED_APPROXIMATE_MEAN"
    elif float(pipeline_mean_ms) < 26.0:
        latency_relation = "BELOW_REPORTED_APPROXIMATE_MEAN"
    else:
        latency_relation = "ABOVE_REPORTED_APPROXIMATE_MEAN"
    forward_80m_status = "OBSERVED" if reach else "NOT_OBSERVABLE"
    figure_12_status = (
        "MEASURED_NO_NUMERIC_PAPER_GATE"
        if pair_count or speed_count
        else "NOT_OBSERVABLE"
    )
    paper_not_observable_claims = [
        "figure_9.same_reference_2_5d_benchmark",
        "figure_10.point_semantic_vehicle_wall_cluster_truth",
        "figure_11.semantic_false_positive_probability",
    ]
    if not reach:
        paper_not_observable_claims.append(
            "figure_11.forward_75_to_85_m_probability"
        )
    paper_not_run = section_v_verdict == "NOT_RUN"
    if paper_not_run:
        paper_not_observable_claims = []
    paper_results = {
        "overall_status": section_v_verdict,
        "figures": {
            "figure_9": {
                "status": "NOT_RUN" if paper_not_run else "NOT_REPRODUCED",
                "reason": (
                    "same-reference 2.5D benchmark comparison was not run"
                ),
            },
            "figure_10": {
                "status": (
                    "NOT_RUN" if paper_not_run else "NOT_FULLY_OBSERVABLE"
                ),
                "reason": (
                    "Laguna has no exhaustive point-semantic vehicle/wall "
                    "cluster ground truth"
                ),
            },
            "figure_11": {
                "status": "NOT_RUN" if paper_not_run else "NOT_OBSERVABLE",
                "signed_distance_probability_status": (
                    "OBSERVED" if profile.s_ref else "NOT_OBSERVABLE"
                ),
                "forward_75_to_85_m_status": forward_80m_status,
                "semantic_false_positive_probability_status": (
                    "NOT_OBSERVABLE"
                ),
                "reason": (
                    "signed-distance curves are reported when covered, but "
                    "id=10 is not exhaustive scene truth"
                ),
            },
            "figure_12": {
                "status": "NOT_RUN" if paper_not_run else figure_12_status,
                "paper_numeric_hard_gate": False,
                "reason": (
                    "signed error distributions are reported; the paper "
                    "does not publish a numeric pass threshold"
                ),
            },
            "latency": {
                "status": "NOT_RUN" if paper_not_run else latency_relation,
                "observed_pipeline_mean_ms": pipeline_mean_ms,
                "paper_reported_approximate_mean_ms": 26.0,
                "paper_hard_gate": False,
                "hardware_and_scan_regime_comparable": False,
            },
        },
        "paper_defined_shortfalls": [],
        "not_observable_claims": paper_not_observable_claims,
    }
    project_gate_shortfalls_with_stage_b = [
        *(f"stage_b:{name}" for name in stage_b_project_gate_shortfalls),
        *(f"stage_c:{name}" for name in project_gate_shortfalls),
    ]
    project_gates = {
        "status": (
            "PROJECT_GATE_SHORTFALL"
            if project_gate_shortfalls_with_stage_b
            else "PROJECT_GATE_PASS"
        ),
        "checks": {
            name: checks[name] for name in sorted(project_check_names)
        },
        "stage_b_shortfalls": stage_b_project_gate_shortfalls,
        "stage_c_shortfalls": project_gate_shortfalls,
        "shortfalls": project_gate_shortfalls_with_stage_b,
        "blocks_engineering": False,
        "blocks_paper_results": False,
    }

    evidence_failures = []
    if not real_track_bag_evidence:
        evidence_failures.append("real_rosbag_evidence_missing")
    if not real_reference_bag_evidence:
        evidence_failures.append(
            "direct_speed_reference_rosbag_evidence_missing"
        )
    if profile.development_only:
        evidence_failures.append(
            "development_contract_not_formal_acceptance_eligible"
        )
    accepted = (
        complete_real_bag_evidence
        and not engineering_failures
        and not profile.development_only
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": accepted,
        "evidence_status": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else (
                "ROSBAG_EVALUATED"
                if complete_real_bag_evidence
                else (
                    "FIXTURE_ONLY"
                    if not real_track_bag_evidence
                    else "REFERENCE_NOT_ROSBAG"
                )
            )
        ),
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "evaluation_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_FORMAL"
        ),
        "failures": engineering_failures + evidence_failures,
        "result_binding": {
            "aggregate_sha256": profile.aggregate_sha256,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
        },
        "input_evidence": {
            "evidence_kind": evidence_kind,
            "source_bag": capture.get("source_bag"),
            "track_topic": capture.get("track_topic", DEFAULT_TRACK_TOPIC),
            "all_tracks_topic": capture.get(
                "all_tracks_topic", DEFAULT_ALL_TRACKS_TOPIC
            ),
        },
        "reference_evidence": reference_provenance,
        "raw_observable_stability": raw_observable_stability,
        "stratified_diagnostics": stratified_diagnostics,
        "paper_alignment": {
            "state": ["x", "y", "v", "course", "yaw_rate"],
            "measurement": ["map_x", "map_y"],
            "planar_only": True,
            "online_truth_used": False,
            "body_heading_is_not_course": True,
            "stage_b_temporal_contract": temporal_contract,
            "track_state_reference_time": (
                "frame_header_scan_end"
                if temporal_contract
                == SCAN_END_STAGE_B_TEMPORAL_CONTRACT
                else "frame_header"
            ),
            "velocity_reference": (
                "offline transponder-derived id=10 "
                "objects[].velocity.linear.x, aligned by semantic stamp"
            ),
            "velocity_reference_fallback": "DISABLED",
            "velocity_reference_used_online": False,
        },
        "scan_sets": {
            "S_all": {
                "scans": profile.frames,
                "definition": "every Stage-B semantic frame",
            },
            "S_ref": {
                "scans": profile.s_ref,
                "definition": (
                    "valid id=10 and ego interpolation; no detection or "
                    "tracking-result gate"
                ),
            },
            "S_meas": {
                "scans": profile.s_meas,
                "definition": "Stage-B id=10 measurement under fixed 5m gate",
            },
            "S_track": {
                "scans": track_matches,
                "definition": (
                    "confirmed Stage-C track independently associated to "
                    "id=10 under fixed 5m gate"
                ),
            },
            "S_pair": {
                "scans": pair_count,
                "definition": "S_meas intersection S_track",
            },
            "S_speed": {
                "scans": speed_count,
                "definition": (
                    "S_track intersected with valid aligned direct "
                    "transponder velocity.linear.x truth"
                ),
                "reference_kind": "direct_transponder_speed",
            },
        },
        "association": {
            "evaluation_gate_m": thresholds.association_gate_m,
            "ground_truth_association_is_evaluation_only": True,
            "association_is_geometric_proxy_not_semantic_proof": True,
            "temporal_continuity_rule": (
                "within each window retain the previous composite ID while "
                "it remains confirmed and inside the fixed 5 m gate; "
                "otherwise choose nearest"
            ),
            "matched_confirmed_tracks": track_matches,
            "matched_by_window": track_matches_by_window,
            "tracking_probability": tracking_probability,
            "wilson_95": wilson_95(track_matches, profile.s_ref),
            "confirmation_cold_start_advisory": {
                "acceptance_gated": False,
                "comparison_only": True,
                "qualification_status": (
                    "POST_SEALED_DIAGNOSTIC_NOT_ENGINEERING_GATE"
                ),
                "confirmation_hits": PAPER_CONFIRMATION_HITS,
                "excluded_set_definition": (
                    "W is the first Mc-1 S_meas frames in each reset window; "
                    "W depends only on frozen Stage-B measurements and Mc"
                ),
                "excluded_ordinals_by_window": (
                    cold_start_ordinals_by_window
                ),
                "excluded_frame_count": len(cold_start_ordinals),
                "post_cold_start": {
                    "S_ref": post_cold_start_s_ref,
                    "S_meas": post_cold_start_s_meas,
                    "S_track": post_cold_start_s_track,
                    "detection_probability": (
                        post_cold_start_detection_probability
                    ),
                    "tracking_probability": (
                        post_cold_start_tracking_probability
                    ),
                    "tracking_minus_detection_probability": (
                        post_cold_start_probability_delta
                    ),
                },
                "interpretation_limit": (
                    "reported after the first sealed evaluation and therefore "
                    "not eligible to replace a preregistered engineering gate"
                ),
            },
            "persistent_true_frames": persistent_true_frames,
            "persistent_true_by_window": persistent_true_by_window,
            "duplicate_target_gate_track_proxy": (
                duplicate_target_gate_tracks
            ),
            "duplicate_target_gate_track_proxy_limit": (
                "extra confirmed tracks inside the evaluation-only id=10 "
                "gate; each can be a distinct Stage-B fragment, clutter "
                "track, or open-world vehicle and is not a cloned-measurement "
                "or semantic false-positive count"
            ),
            "window_2_caveat": (
                "geometric proxy matches in window index 2 may include "
                "open-world chance associations and are not semantic proof"
            ),
        },
        "id_continuity": {
            "consecutive_id_switches": consecutive_id_switches,
            "unexpected_switch_while_previous_feasible": (
                consecutive_id_switches
            ),
            "fragmentations": fragmentations,
            "reidentifications_after_gap": reidentifications_after_gap,
            "previous_alive_but_outside_gate": previous_alive_outside_gate,
            "previous_not_alive": previous_not_alive,
            "feasible_identity_kept": feasible_identity_kept,
            "tracking_gaps_recovered_same_id": (
                tracking_gaps_recovered_same_id
            ),
            "note": (
                "a changed ID is an unexpected consecutive switch only when "
                "the previous ID is still confirmed and feasible; loss, "
                "out-of-gate motion, and M/N reinitialization are reported "
                "as fragmentation/reinitialization"
            ),
        },
        "open_world": {
            "possible_uninstrumented_observation_vehicle": (
                "Tesla Cybertruck"
            ),
            "observation_status": "POSSIBLE_NOT_SEMANTICALLY_CONFIRMED",
            "unresolved_confirmed_tracks": unresolved_tracks,
            "semantic_false_positive_probability": {
                "status": "NOT_OBSERVABLE",
                "value": None,
                "acceptance_gated": False,
                "reason": (
                    "id=10 transponder is not exhaustive semantic ground "
                    "truth; unmatched tracks may be real vehicles"
                ),
            },
        },
        "canonical_output_stability": {
            "acceptance_gated": True,
            "ground_truth_used": False,
            "maximum_consecutive_misses": (
                canonical_maximum_consecutive_misses
            ),
            "maximum_allowed_consecutive_misses": (
                thresholds.maximum_canonical_coasting_misses
            ),
            "frames_over_coasting_limit": (
                canonical_frames_over_coasting_limit
            ),
            "internal_track_lifecycle_evidence": (
                "REQUIRES_SEPARATE_BASELINE_INVARIANCE_AUDIT"
            ),
            "target_count_cap_used": False,
        },
        "canonical_output_continuity": {
            "acceptance_gated": True,
            "ground_truth_used": False,
            "canonical_track_count": len(canonical_track_continuity),
            "canonical_instances": sum(
                track["canonical_frames"]
                for track in canonical_track_continuity
            ),
            "reappearances_after_hidden_gap": (
                canonical_reappearances_after_hidden_gap
            ),
            "maximum_allowed_reappearances_after_hidden_gap": (
                thresholds
                .maximum_canonical_reappearances_after_hidden_gap
            ),
            "uids_with_reappearance": [
                track["track_uid"]
                for track in canonical_track_continuity
                if track["reappearances_after_hidden_gap"] > 0
            ],
            "tracks": canonical_track_continuity,
            "target_count_cap_used": False,
        },
        "figure_11": {
            "denominator": "S_ref",
            "signed_x_bins_m": bins,
            "forward_75_to_85_m": {
                "eligible": len(reach),
                "tracked": sum(report["S_track"] for report in reach),
                "probability": (
                    sum(report["S_track"] for report in reach) / len(reach)
                    if reach
                    else None
                ),
                "claim_limit": (
                    "capture observation only; not a generalized 80m proof"
                ),
            },
        },
        "figure_12": {
            "paired_selection": "S_pair only",
            "violin_crop": "central 95 percent [q2.5,q97.5]",
            "raw_measurement": {
                "map_radial_error_m": raw_radial,
                "x_rel_error_m": raw_local_x,
                "y_rel_error_m": raw_local_y,
            },
            "tracking": {
                "x_map_error_m": paired_map_x,
                "y_map_error_m": paired_map_y,
                "map_radial_error_m": paired_map_radial,
                "x_rel_error_m": local_x,
                "y_rel_error_m": local_y,
                "velocity_reference_kind": "direct_transponder_speed",
                "velocity_signed_error_mps": speed_signed,
                "velocity_absolute_error_mps": speed_absolute,
                "course_vs_body_heading": "NOT_EQUIVALENT_ADVISORY_ONLY",
            },
            "all_S_track_advisory": {
                "x_map_error_m": map_x,
                "y_map_error_m": map_y,
                "map_radial_error_m": map_radial,
            },
        },
        "latency_ms": {
            "tracking_core": tracking_latency,
            "pipeline_computational_sum": pipeline_latency,
            "paper_mean_26ms_comparison": {
                "value": pipeline_mean_ms,
                "threshold": 26.0,
                "passed": (
                    pipeline_mean_ms is not None
                    and pipeline_mean_ms <= 26.0
                ),
                "passed_scope": (
                    "LEGACY_REPORTED_RESULT_RELATION_ALIAS"
                ),
                "relation_to_reported_approximate_mean": latency_relation,
                "paper_hard_gate": False,
                "hardware_and_scan_regime_comparable": False,
                "engineering_gated": False,
            },
        },
        "thresholds": {
            **thresholds.__dict__,
            "project_minimum_tracking_probability": (
                project_minimum_tracking_probability
            ),
            # Deprecated compatibility alias.  This threshold has always
            # been a project diagnostic and is not a paper-defined gate.
            "minimum_tracking_probability": (
                project_minimum_tracking_probability
            ),
            "minimum_tracking_probability_scope": (
                "PROJECT_GATE_DEPRECATED_ALIAS"
            ),
        },
        "project_gates": project_gates,
        "paper_results": paper_results,
        "acceptance": {
            "checks": checks,
            "engineering_check_names": sorted(engineering_check_names),
            "engineering_failures": engineering_failures,
            "project_check_names": sorted(project_check_names),
            "project_gate_shortfalls": project_gate_shortfalls,
            # Deprecated aliases retained for one schema transition.  They
            # must never be interpreted as paper comparison claims.
            "comparison_check_names": sorted(project_check_names),
            "comparison_shortfalls": project_gate_shortfalls,
            "comparison_shortfalls_scope": (
                "PROJECT_GATE_DEPRECATED_ALIAS"
            ),
            # Backward-readable alias for pre-commit tooling.  It deliberately
            # contains only failures that block the engineering checkpoint.
            "metric_failures": engineering_failures,
            "comparison_shortfalls_block_engineering": False,
            "comparison_thresholds_are_project_not_paper_values": True,
            "paper_explicitly_trades_xy_precision_for_smooth_velocity": True,
            "real_rosbag_evidence_required": True,
            "real_track_and_direct_reference_rosbag_evidence_required": True,
            "position_differential_speed_fallback_enabled": False,
        },
        "section_v": {
            "verdict": section_v_verdict,
            "reproduced": section_v_verdict == "PASS",
            "paper_results": paper_results,
            "project_gates": project_gates,
            "stage_b_project_gate_shortfall_carried_forward": (
                stage_b_project_gate_shortfall
            ),
            "project_tracking_gates_pass": project_tracking_gates_pass,
            # Deprecated aliases; their scope is explicitly project-only.
            "stage_b_shortfall_carried_forward": (
                stage_b_project_gate_shortfall
            ),
            "tracking_effects_pass": project_tracking_gates_pass,
            "legacy_shortfall_fields_scope": (
                "PROJECT_GATE_DEPRECATED_ALIAS"
            ),
            "false_positive_result": "NOT_OBSERVABLE",
        },
        "frames": frame_reports,
    }


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-manifest", type=Path, required=True)
    parser.add_argument("--stage-b-evaluation", type=Path, required=True)
    parser.add_argument(
        "--stage-b-handoff",
        type=Path,
        help=(
            "required for formal evaluation; binds the raw-observability "
            "JSON path, byte size, SHA-256, result binding, and frame order"
        ),
    )
    parser.add_argument(
        "--contract",
        choices=tuple(sorted(STAGE_B_CONTRACT_PROFILES)),
        default=DEFAULT_STAGE_B_CONTRACT,
        help=(
            "exact Stage-B cohort; development profiles always emit "
            "DEVELOPMENT_ONLY and can never pass formal acceptance"
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--track-bag", type=Path)
    source.add_argument("--track-capture-json", type=Path)
    parser.add_argument(
        "--capture-manifest",
        type=Path,
        help=(
            "required with --track-bag; finalized Stage-C formal capture "
            "manifest binding the Stage-B input and Stage-C output identity"
        ),
    )
    parser.add_argument(
        "--reference-bag",
        type=Path,
        required=True,
        help=(
            "offline-only bag containing the direct transponder-derived "
            "speed reference"
        ),
    )
    parser.add_argument(
        "--reference-topic",
        required=True,
        help=(
            "explicit race_msgs/TrackedObjectArray topic whose id=10 "
            "objects[].velocity.linear.x is direct speed truth"
        ),
    )
    parser.add_argument(
        "--reference-maximum-side-gap-s",
        type=float,
        default=0.25,
    )
    parser.add_argument("--track-topic", default=DEFAULT_TRACK_TOPIC)
    parser.add_argument(
        "--all-tracks-topic", default=DEFAULT_ALL_TRACKS_TOPIC
    )
    parser.add_argument(
        "--tracking-latency-topic", default=DEFAULT_TRACK_LATENCY_TOPIC
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--association-gate-m", type=float, default=5.0)
    parser.add_argument(
        "--minimum-raw-observable-post-cold-start-recall",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--maximum-raw-observable-missed-run-frames",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--maximum-canonical-coasting-misses",
        type=int,
        default=7,
        help=(
            "truth-free maximum consecutive misses allowed on any canonical "
            "track; the internal all_tracks M/N lifecycle remains separate"
        ),
    )
    parser.add_argument(
        "--maximum-canonical-reappearances-after-hidden-gap",
        type=int,
        default=0,
        help=(
            "truth-free maximum times a canonical UID may disappear and "
            "later reappear within its tracker epoch"
        ),
    )
    parser.add_argument(
        "--minimum-raw-observable-window-scans",
        type=int,
        default=30,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        if arguments.track_bag is not None and arguments.capture_manifest is None:
            raise ContractError(
                "--capture-manifest is required with --track-bag"
            )
        if (
            arguments.track_capture_json is not None
            and arguments.capture_manifest is not None
        ):
            raise ContractError(
                "--capture-manifest is only valid with --track-bag"
            )
        source_repository = Path(__file__).resolve().parents[1]
        validate_stage_b_artifact_paths(
            contract_name=arguments.contract,
            repository=source_repository,
            manifest_path=arguments.stage_b_manifest,
            evaluation_path=arguments.stage_b_evaluation,
        )
        manifest = _load_json(arguments.stage_b_manifest)
        stage_b_evaluation = _load_json(arguments.stage_b_evaluation)
        stage_b_contract = validate_stage_b_contract(
            manifest,
            stage_b_evaluation,
            contract_name=arguments.contract,
        )
        profile = stage_b_contract_profile(arguments.contract)
        raw_observability: RawObservabilityEvidence | None = None
        if arguments.stage_b_handoff is not None:
            raw_observability = load_bound_raw_observability(
                arguments.stage_b_handoff.resolve(),
                stage_b_evaluation,
                contract_name=arguments.contract,
            )
        elif not profile.development_only:
            raise ContractError(
                "--stage-b-handoff is required for formal evaluation"
            )
        capture_binding: dict[str, Any] | None = None
        if arguments.track_bag is not None:
            capture_manifest = _load_json(arguments.capture_manifest)
            capture_binding = verify_stage_c_capture_binding(
                arguments.track_bag,
                capture_manifest,
                manifest,
                stage_b_contract,
                contract_name=arguments.contract,
                track_topic=arguments.track_topic,
                all_tracks_topic=arguments.all_tracks_topic,
                tracking_latency_topic=arguments.tracking_latency_topic,
            )
            capture = read_track_bag(
                arguments.track_bag,
                track_topic=arguments.track_topic,
                all_tracks_topic=arguments.all_tracks_topic,
                tracking_latency_topic=arguments.tracking_latency_topic,
            )
        else:
            capture = load_fixture_capture(arguments.track_capture_json)
        direct_speed_reference = read_direct_speed_reference_bag(
            arguments.reference_bag,
            reference_topic=arguments.reference_topic,
        )
        report = evaluate(
            stage_b_evaluation,
            capture,
            Thresholds(
                association_gate_m=arguments.association_gate_m,
                minimum_raw_observable_post_cold_start_recall=(
                    arguments.minimum_raw_observable_post_cold_start_recall
                ),
                maximum_raw_observable_missed_run_frames=(
                    arguments.maximum_raw_observable_missed_run_frames
                ),
                maximum_canonical_coasting_misses=(
                    arguments.maximum_canonical_coasting_misses
                ),
                maximum_canonical_reappearances_after_hidden_gap=(
                    arguments
                    .maximum_canonical_reappearances_after_hidden_gap
                ),
                minimum_raw_observable_window_scans=(
                    arguments.minimum_raw_observable_window_scans
                ),
            ),
            direct_speed_reference=direct_speed_reference,
            raw_observability=raw_observability,
            reference_maximum_side_gap_s=(
                arguments.reference_maximum_side_gap_s
            ),
            contract_name=arguments.contract,
        )
        if capture_binding is not None:
            report_input = _mapping(
                report.get("input_evidence"), "report.input_evidence"
            )
            report_input["capture_manifest"] = {
                "path": str(arguments.capture_manifest.resolve()),
                "sha256": hashlib.sha256(
                    arguments.capture_manifest.read_bytes()
                ).hexdigest(),
                **capture_binding,
            }
    except (ContractError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"Stage-C evaluation failed: {error}", file=sys.stderr)
        return 1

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
                "evidence_status": report["evidence_status"],
                "contract_profile": report["contract_profile"],
                "formal_acceptance_eligible": report[
                    "formal_acceptance_eligible"
                ],
                "section_v_verdict": report["section_v"]["verdict"],
                "failures": report["failures"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
