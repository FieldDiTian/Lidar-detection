#!/usr/bin/env python3
"""Prove that a canonical-output policy did not change internal tracks.

The audit compares the serialized ``tracked_vehicles_all`` PointCloud2
payload at every semantic frame between a frozen baseline capture and a
candidate capture. Recorder receive timestamps are deliberately excluded:
they describe two different executions, while the serialized message binds
the complete header, track state, covariance, lifecycle, association, and
source-index payload produced by the tracker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from generate_stage_c_tested_source import ManifestError, bag_identity
from run_stage_c_windows import ContractError, stage_b_contract_profile


SCHEMA_VERSION = 1
ARTIFACT_KIND = "stage_c_internal_track_invariance_audit"
DEFAULT_TOPIC = "/lidar_detection/tracked_vehicles_all"
DEFAULT_CANONICAL_TOPIC = "/lidar_detection/tracked_vehicles"
EXPECTED_TOPIC_TYPE = "sensor_msgs/msg/PointCloud2"


class InvarianceError(RuntimeError):
    """Raised when either capture or topic stream is not auditable."""


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InvarianceError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise InvarianceError(f"JSON root must be an object: {path}")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InvarianceError(f"{label} must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_stream_sha256(payloads: Sequence[bytes]) -> str:
    """Hash one ordered payload sequence with unambiguous length framing."""

    digest = hashlib.sha256()
    for payload in payloads:
        digest.update(struct.pack("<Q", len(payload)))
        digest.update(payload)
    return digest.hexdigest()


def compare_payload_sequences(
    baseline: Sequence[bytes], candidate: Sequence[bytes]
) -> dict[str, Any]:
    shared = min(len(baseline), len(candidate))
    mismatched_ordinals = [
        ordinal
        for ordinal in range(shared)
        if baseline[ordinal] != candidate[ordinal]
    ]
    if len(baseline) != len(candidate):
        mismatched_ordinals.extend(
            range(shared, max(len(baseline), len(candidate)))
        )
    return {
        "baseline_messages": len(baseline),
        "candidate_messages": len(candidate),
        "baseline_payload_stream_sha256": payload_stream_sha256(baseline),
        "candidate_payload_stream_sha256": payload_stream_sha256(candidate),
        "mismatched_messages": len(mismatched_ordinals),
        "mismatched_ordinals": mismatched_ordinals,
        "exact_serialized_payload_equality": not mismatched_ordinals,
    }


def _read_topic(path: Path, topic: str) -> tuple[str, list[bytes]]:
    try:
        import rosbag2_py
    except ImportError as error:
        raise InvarianceError(
            "rosbag2_py is unavailable; source ROS 2 Jazzy before auditing"
        ) from error

    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(
            rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
            rosbag2_py.ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
    except RuntimeError as error:
        raise InvarianceError(f"cannot open MCAP bag {path}: {error}") from error
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    topic_type = topic_types.get(topic)
    if topic_type != EXPECTED_TOPIC_TYPE:
        raise InvarianceError(
            f"{path} topic {topic} type differs: {topic_type!r}"
        )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    payloads: list[bytes] = []
    while reader.has_next():
        observed_topic, serialized, _ = reader.read_next()
        if observed_topic != topic:
            raise InvarianceError("rosbag topic filter returned another topic")
        payloads.append(bytes(serialized))
    return topic_type, payloads


def _validate_capture(
    *,
    capture_path: Path,
    bag_path: Path,
    contract_name: str,
    topic: str,
    expected_messages: int,
) -> dict[str, Any]:
    profile = stage_b_contract_profile(contract_name)
    capture = _load(capture_path)
    if (
        capture.get("schema_version") != 1
        or capture.get("artifact_kind")
        != "stage_c_formal_replay_capture_manifest"
        or capture.get("contract_profile") != profile.name
        or capture.get("capture_role") != "formal_evaluation"
        or capture.get("execution_status") != "CAPTURE_COMPLETE"
        or capture.get("capture_completed") is not True
        or capture.get("accepted_for_evaluation") is not True
        or capture.get("formal_acceptance_eligible") is not True
    ):
        raise InvarianceError(f"capture status/contract differs: {capture_path}")
    if Path(str(capture.get("output_bag", ""))).resolve() != bag_path.resolve():
        raise InvarianceError("capture output_bag path differs")
    counts = _mapping(capture.get("topic_counts"), "capture.topic_counts")
    if counts.get(topic) != expected_messages:
        raise InvarianceError("capture all-tracks topic count differs")
    input_value = _mapping(capture.get("input"), "capture.input")
    if input_value.get("result_binding") != {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }:
        raise InvarianceError("capture Stage-B result binding differs")
    observed_identity = bag_identity(bag_path)
    if observed_identity != capture.get("output_bag_identity"):
        raise InvarianceError("capture output bag full-file identity differs")
    runtime = _mapping(capture.get("runtime_binding"), "capture.runtime_binding")
    return {
        "capture": {
            "path": str(capture_path.resolve()),
            "size_bytes": capture_path.stat().st_size,
            "sha256": _sha256(capture_path),
        },
        "bag_identity": observed_identity,
        "runtime": {
            "git_head": runtime.get("git_head"),
            "binary_sha256": runtime.get("binary_sha256"),
            "config_sha256": runtime.get("config_sha256"),
            "source_manifest_sha256": runtime.get("source_manifest_sha256"),
            "compiled_source_manifest_sha256": runtime.get(
                "compiled_source_manifest_sha256"
            ),
        },
    }


def build_audit(
    *,
    contract_name: str,
    baseline_bag: Path,
    baseline_capture: Path,
    candidate_bag: Path,
    candidate_capture: Path,
    topic: str = DEFAULT_TOPIC,
    canonical_topic: str = DEFAULT_CANONICAL_TOPIC,
) -> dict[str, Any]:
    profile = stage_b_contract_profile(contract_name)
    baseline = _validate_capture(
        capture_path=baseline_capture,
        bag_path=baseline_bag,
        contract_name=profile.name,
        topic=topic,
        expected_messages=profile.frames,
    )
    candidate = _validate_capture(
        capture_path=candidate_capture,
        bag_path=candidate_bag,
        contract_name=profile.name,
        topic=topic,
        expected_messages=profile.frames,
    )
    baseline_type, baseline_payloads = _read_topic(baseline_bag, topic)
    candidate_type, candidate_payloads = _read_topic(candidate_bag, topic)
    comparison = compare_payload_sequences(
        baseline_payloads, candidate_payloads
    )
    baseline_canonical_type, baseline_canonical_payloads = _read_topic(
        baseline_bag, canonical_topic
    )
    candidate_canonical_type, candidate_canonical_payloads = _read_topic(
        candidate_bag, canonical_topic
    )
    canonical_comparison = compare_payload_sequences(
        baseline_canonical_payloads, candidate_canonical_payloads
    )
    failures: list[str] = []
    if baseline_type != candidate_type:
        failures.append("topic_type")
    if len(baseline_payloads) != profile.frames:
        failures.append("baseline_message_count")
    if len(candidate_payloads) != profile.frames:
        failures.append("candidate_message_count")
    if not comparison["exact_serialized_payload_equality"]:
        failures.append("serialized_payload_equality")
    if baseline_canonical_type != candidate_canonical_type:
        failures.append("canonical_topic_type")
    if len(baseline_canonical_payloads) != profile.frames:
        failures.append("baseline_canonical_message_count")
    if len(candidate_canonical_payloads) != profile.frames:
        failures.append("candidate_canonical_message_count")
    if canonical_comparison["exact_serialized_payload_equality"]:
        failures.append("canonical_policy_no_observed_change")
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "stage": "C - Target Tracking",
        "contract_profile": profile.name,
        "topic": topic,
        "topic_type": baseline_type,
        "canonical_topic": canonical_topic,
        "canonical_topic_type": baseline_canonical_type,
        "expected_messages": profile.frames,
        "accepted": not failures,
        "failures": failures,
        "comparison": comparison,
        "canonical_comparison": canonical_comparison,
        "baseline": baseline,
        "candidate": candidate,
        "claim_boundary": {
            "proves_serialized_all_tracks_payload_unchanged": (
                comparison["exact_serialized_payload_equality"]
            ),
            "canonical_output_observed_to_differ": (
                not canonical_comparison["exact_serialized_payload_equality"]
            ),
            "recorder_receive_timestamps_compared": False,
            "ground_truth_used": False,
            "target_count_cap_used": False,
            "association_or_mn_modified": False,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--baseline-bag", type=Path, required=True)
    parser.add_argument("--baseline-capture", type=Path, required=True)
    parser.add_argument("--candidate-bag", type=Path, required=True)
    parser.add_argument("--candidate-capture", type=Path, required=True)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--canonical-topic", default=DEFAULT_CANONICAL_TOPIC)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        report = build_audit(
            contract_name=arguments.contract,
            baseline_bag=arguments.baseline_bag.resolve(),
            baseline_capture=arguments.baseline_capture.resolve(),
            candidate_bag=arguments.candidate_bag.resolve(),
            candidate_capture=arguments.candidate_capture.resolve(),
            topic=arguments.topic,
            canonical_topic=arguments.canonical_topic,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (
        ContractError,
        InvarianceError,
        ManifestError,
        OSError,
        ValueError,
    ) as error:
        print(f"Stage-C internal invariance audit failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "accepted": report["accepted"],
                "contract_profile": report["contract_profile"],
                "failures": report["failures"],
                "output": str(arguments.output.resolve()),
            },
            sort_keys=True,
        )
    )
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
