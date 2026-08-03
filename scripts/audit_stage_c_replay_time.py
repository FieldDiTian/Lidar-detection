#!/usr/bin/env python3
"""Audit Stage-C semantic-time, forward-gap, slow, and loop behavior.

Three captures are required.  Their exact size, semantic-stamp digest, reset
layout, frozen Stage-B sets, and temporal contract come from the explicitly
selected ``run_stage_c_windows`` contract profile:

* ``formal``: one canonical Stage-B semantic sequence, including the profile's
  large forward gaps that must reset the tracker before the next update;
* ``slow``: the same sequence at a slow wall replay rate, which must produce
  the same semantic stamps and confirmed track IDs; and
* ``loop``: at least four temporal epochs with three internal backward jumps.

The production path reads ROS 2 bags.  JSON captures are supported only for
unit fixtures and are forcibly marked ``FIXTURE_ONLY``; they can never pass the
audit.  Reset cleanup is part of the per-frame output contract: the first
frame after a reset must publish an empty confirmed-track array and exactly one
Marker ``DELETEALL`` action, without adding an unpaired output frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from run_stage_c_windows import (
    ARTIFACT_KIND as CAPTURE_MANIFEST_KIND,
    CAPTURE_ROLE_REPETITIONS,
    CAPTURE_ROLE_PLAYBACK_RATES,
    DEFAULT_STAGE_B_CONTRACT,
    STAGE_B_CONTRACT_PROFILES,
    StageBContractProfile,
    WINDOW_GAP_NS,
    ContractError,
    semantic_stamp_sha256,
    stage_b_contract_profile,
)
from evaluate_stage_c_tracking import decode_track_cloud
from generate_stage_c_tested_source import ManifestError, bag_identity


SCHEMA_VERSION = 1
ARTIFACT_KIND = "stage_c_replay_time_audit"
CAPTURE_KIND = "stage_c_replay_capture"
EXPECTED_LOOP_EPOCHS = CAPTURE_ROLE_REPETITIONS[
    "replay_time_loop_audit"
]
CAPTURE_MANIFEST_ROLES = {
    "formal": "formal_evaluation",
    "slow": "slow_rate_audit",
    "loop": "replay_time_loop_audit",
}

CLOCK_TOPIC = "/clock"
TRACK_TOPIC = "/lidar_detection/tracked_vehicles"
ALL_TRACKS_TOPIC = "/lidar_detection/tracked_vehicles_all"
MARKER_TOPIC = "/lidar_detection/tracked_vehicle_markers"
DIAGNOSTIC_TOPIC = "/lidar_detection/target_tracking_diagnostics"
STATUS_NAME = "lidar_detection/target_tracking"

REQUIRED_DIAGNOSTIC_FIELDS = (
    "input_frames",
    "valid_frames",
    "output_frames",
    "adapter_errors",
    "processing_errors",
    "large_gap_resets",
    "backward_time_resets",
    "track_epoch",
    "confirmed_tracks",
    "confirmed_output_tracks",
    "tentative_tracks",
)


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


def _profile_binding(profile: StageBContractProfile) -> dict[str, str]:
    return {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }


def _profile_frozen_sets(profile: StageBContractProfile) -> dict[str, int]:
    return {
        "S_all": profile.frames,
        "S_ref": profile.s_ref,
        "S_meas": profile.s_meas,
    }


def _profile_evidence_scope(profile: StageBContractProfile) -> str:
    return (
        "DEVELOPMENT_ONLY"
        if profile.development_only
        else "SEALED_ACCEPTANCE_INPUT"
    )


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _uint8(value: Any) -> int:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != 1:
            raise ContractError("ROS uint8 byte field has invalid width")
        return value[0]
    return int(value)


def _track_payload_hashes(message: Any) -> tuple[str, str]:
    """Hash exact track bytes and an epoch-normalized semantic payload."""

    raw = bytes(message.data)
    semantic = bytearray(raw)
    for index in range(int(message.width)):
        struct.pack_into("<I", semantic, index * int(message.point_step) + 12, 0)
    return (
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(bytes(semantic)).hexdigest(),
    )


def _frame_semantic_sequence_sha256(
    frames: Sequence[Mapping[str, Any]],
) -> str:
    payload = "".join(
        f"{frame['stamp_ns']}|"
        f"{frame['confirmed_semantic_sha256']}|"
        f"{frame['all_tracks_semantic_sha256']}\n"
        for frame in frames
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _diagnostic_values(message: Any) -> tuple[int, dict[str, Any]]:
    matching = [
        status for status in message.status if status.name == STATUS_NAME
    ]
    if len(matching) != 1:
        raise ContractError(
            f"diagnostic must contain one {STATUS_NAME!r} status"
        )
    status = matching[0]
    values = {item.key: item.value for item in status.values}
    missing = sorted(set(REQUIRED_DIAGNOSTIC_FIELDS) - set(values))
    if missing:
        raise ContractError(f"tracking diagnostic fields missing: {missing}")
    parsed: dict[str, Any] = {}
    for key in REQUIRED_DIAGNOSTIC_FIELDS:
        text = str(values[key])
        if not text.isdigit():
            raise ContractError(f"diagnostic {key} is not unsigned integer")
        parsed[key] = int(text)
    parsed["reset_reason"] = str(values.get("reset_reason", "missing"))
    return _stamp_ns(message.header.stamp), parsed


def read_replay_bag(path: Path) -> dict[str, Any]:
    """Normalize one Stage-C replay bag into dependency-free records."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ContractError(
            "ROS 2 Python libraries unavailable; source Jazzy and race_common"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path.resolve()), storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    expected_types = {
        CLOCK_TOPIC: "rosgraph_msgs/msg/Clock",
        TRACK_TOPIC: "sensor_msgs/msg/PointCloud2",
        ALL_TRACKS_TOPIC: "sensor_msgs/msg/PointCloud2",
        MARKER_TOPIC: "visualization_msgs/msg/MarkerArray",
        DIAGNOSTIC_TOPIC: "diagnostic_msgs/msg/DiagnosticArray",
    }
    wrong = {
        topic: types.get(topic)
        for topic, expected in expected_types.items()
        if types.get(topic) != expected
    }
    if wrong:
        raise ContractError(f"replay bag topic contract differs: {wrong}")
    selected = list(expected_types)
    reader.set_filter(rosbag2_py.StorageFilter(topics=selected))
    classes = {topic: get_message(types[topic]) for topic in selected}
    clocks_ns: list[int] = []
    tracks: list[tuple[int, list[str], str, str]] = []
    all_tracks: list[tuple[int, list[str], str, str]] = []
    markers: list[tuple[int, list[int]]] = []
    diagnostics: list[tuple[int, dict[str, Any]]] = []
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, classes[topic])
        if topic == CLOCK_TOPIC:
            clocks_ns.append(_stamp_ns(message.clock))
        elif topic in {TRACK_TOPIC, ALL_TRACKS_TOPIC}:
            stamp, decoded = decode_track_cloud(
                message,
                expected_lifecycle=(
                    "confirmed" if topic == TRACK_TOPIC else None
                ),
            )
            ids = [str(track["track_uid"]) for track in decoded]
            payload_sha256, semantic_sha256 = _track_payload_hashes(message)
            value = (stamp, ids, payload_sha256, semantic_sha256)
            if topic == TRACK_TOPIC:
                tracks.append(value)
            else:
                all_tracks.append(value)
        elif topic == MARKER_TOPIC:
            marker_values = list(message.markers)
            if not marker_values:
                raise ContractError(
                    "marker array must carry a stamped marker or DELETEALL"
                )
            stamps = {_stamp_ns(marker.header.stamp) for marker in marker_values}
            if len(stamps) != 1:
                raise ContractError("marker array has inconsistent stamps")
            markers.append(
                (
                    next(iter(stamps)),
                    [_uint8(marker.action) for marker in marker_values],
                )
            )
        else:
            diagnostics.append(_diagnostic_values(message))
    if not (
        len(tracks) == len(all_tracks) == len(markers) == len(diagnostics)
    ):
        raise ContractError(
            "track/all-track/marker/diagnostic bundle counts differ: "
            f"{len(tracks)}/{len(all_tracks)}/"
            f"{len(markers)}/{len(diagnostics)}"
        )
    frames: list[dict[str, Any]] = []
    for index, (track, all_track, marker, diagnostic) in enumerate(
        zip(tracks, all_tracks, markers, diagnostics)
    ):
        stamps = {track[0], all_track[0], marker[0], diagnostic[0]}
        if len(stamps) != 1:
            raise ContractError(f"frame bundle {index} stamps differ")
        if not set(track[1]).issubset(set(all_track[1])):
            raise ContractError(
                f"confirmed tracks missing from all-track frame {index}"
            )
        frames.append(
            {
                "stamp_ns": track[0],
                "track_ids": track[1],
                "all_track_ids": all_track[1],
                "confirmed_payload_sha256": track[2],
                "confirmed_semantic_sha256": track[3],
                "all_tracks_payload_sha256": all_track[2],
                "all_tracks_semantic_sha256": all_track[3],
                "marker_actions": marker[1],
                "diagnostic": diagnostic[1],
            }
        )
    return {
        "schema_version": 1,
        "artifact_kind": CAPTURE_KIND,
        "evidence_kind": "rosbag",
        "source_bag": str(path.resolve()),
        "clocks_ns": clocks_ns,
        "frames": frames,
    }


def load_fixture_capture(path: Path) -> dict[str, Any]:
    capture = _load_json(path)
    if capture.get("schema_version") != 1:
        raise ContractError("fixture replay schema_version must be 1")
    if capture.get("artifact_kind") != CAPTURE_KIND:
        raise ContractError("input is not a Stage-C replay capture")
    capture = dict(capture)
    capture["evidence_kind"] = "fixture"
    capture["source_bag"] = None
    return capture


def verify_capture_manifest_binding(
    manifest: Mapping[str, Any],
    *,
    label: str,
    expected_role: str,
    profile: StageBContractProfile,
    source_bag: Path,
) -> dict[str, Any]:
    """Bind one replay bag to the runner manifest for the same profile/role."""

    if (
        manifest.get("schema_version") != 1
        or manifest.get("artifact_kind") != CAPTURE_MANIFEST_KIND
        or manifest.get("execution_status") != "CAPTURE_COMPLETE"
        or manifest.get("capture_completed") is not True
        or manifest.get("stage_c_accepted") is not False
    ):
        raise ContractError(f"{label} capture manifest schema/status differs")
    if manifest.get("capture_role") != expected_role:
        raise ContractError(f"{label} capture role differs")

    expected_scope = _profile_evidence_scope(profile)
    if (
        manifest.get("contract_profile") != profile.name
        or manifest.get("evidence_scope") != expected_scope
        or manifest.get("development_only") is not profile.development_only
        or manifest.get("formal_acceptance_eligible")
        is not (not profile.development_only)
    ):
        raise ContractError(f"{label} capture profile/scope differs")
    expected_evaluation_eligibility = (
        expected_role == "formal_evaluation" and not profile.development_only
    )
    if (
        manifest.get("accepted_for_evaluation")
        is not expected_evaluation_eligibility
    ):
        raise ContractError(f"{label} capture evaluation eligibility differs")

    expected_binding = _profile_binding(profile)
    input_value = _mapping(manifest.get("input"), f"{label}.input")
    if input_value.get("result_binding") != expected_binding:
        raise ContractError(f"{label} capture result binding differs")
    if input_value.get("temporal_contract") != profile.temporal_contract:
        raise ContractError(f"{label} capture temporal contract differs")

    repetitions = CAPTURE_ROLE_REPETITIONS[expected_role]
    expected_capture_frames = profile.frames * repetitions
    expected_value = _mapping(
        manifest.get("expected"), f"{label}.expected"
    )
    expected_contract = {
        "frames": profile.frames,
        "windows": profile.windows,
        "frames_per_window": profile.frames_per_window,
        "forward_gap_resets": profile.forward_gap_resets,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
        "stage_b_temporal_contract": profile.temporal_contract,
        "repetitions": repetitions,
        "capture_frames": expected_capture_frames,
    }
    if any(
        expected_value.get(key) != value
        for key, value in expected_contract.items()
    ):
        raise ContractError(f"{label} capture expected contract differs")
    if manifest.get("frozen_sets") != _profile_frozen_sets(profile):
        raise ContractError(f"{label} capture frozen sets differ")

    replay = _mapping(
        manifest.get("replay_contract"), f"{label}.replay_contract"
    )
    expected_replay = {
        "capture_role": expected_role,
        "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[expected_role],
        "repetitions": repetitions,
        "expected_frames_per_repetition": profile.frames,
        "expected_capture_frames": expected_capture_frames,
    }
    if any(replay.get(key) != value for key, value in expected_replay.items()):
        raise ContractError(f"{label} capture replay contract differs")

    source_bag = source_bag.resolve()
    output_bag_value = manifest.get("output_bag")
    if (
        not isinstance(output_bag_value, str)
        or not output_bag_value
        or Path(output_bag_value).resolve() != source_bag
    ):
        raise ContractError(f"{label} capture output bag path differs")
    try:
        live_identity = bag_identity(source_bag)
    except ManifestError as error:
        raise ContractError(
            f"{label} capture output bag identity cannot be read: {error}"
        ) from error
    if manifest.get("output_bag_identity") != live_identity:
        raise ContractError(f"{label} capture output bag identity differs")
    return {
        "validated": True,
        "capture_role": expected_role,
        "contract_profile": profile.name,
        "result_binding": expected_binding,
        "output_bag": str(source_bag),
        "output_bag_identity": live_identity,
    }


def verify_capture_manifest_set(
    manifests: Mapping[str, Mapping[str, Any] | None],
    *,
    captures: Mapping[str, Mapping[str, Any]],
    profile: StageBContractProfile,
    real_rosbag_evidence: bool,
) -> dict[str, Any]:
    """Require and cross-check runner manifests for non-legacy real bags."""

    labels = tuple(CAPTURE_MANIFEST_ROLES)
    supplied = [label for label in labels if manifests.get(label) is not None]
    required = (
        real_rosbag_evidence and profile.name != DEFAULT_STAGE_B_CONTRACT
    )
    if required and len(supplied) != len(labels):
        missing = sorted(set(labels) - set(supplied))
        raise ContractError(
            "non-default real-bag replay audit requires formal/slow/loop "
            f"capture manifests; missing={missing}"
        )
    if supplied and len(supplied) != len(labels):
        missing = sorted(set(labels) - set(supplied))
        raise ContractError(
            "capture manifests must be supplied as a complete "
            f"formal/slow/loop set; missing={missing}"
        )
    if not supplied:
        return {
            "required": required,
            "provided": False,
            "validated": not required,
            "status": (
                "FIXTURE_COMPATIBILITY"
                if not real_rosbag_evidence
                else "LEGACY_SEALED5_COMPATIBILITY"
            ),
            "captures": {},
        }
    if not real_rosbag_evidence:
        return {
            "required": False,
            "provided": True,
            "validated": False,
            "status": "FIXTURE_MANIFESTS_NOT_AUDITED",
            "captures": {},
        }

    verified: dict[str, Any] = {}
    for label, expected_role in CAPTURE_MANIFEST_ROLES.items():
        manifest = manifests[label]
        assert manifest is not None
        source_bag_value = captures[label].get("source_bag")
        if not isinstance(source_bag_value, str) or not source_bag_value:
            raise ContractError(f"{label} real capture source bag is missing")
        verified[label] = verify_capture_manifest_binding(
            manifest,
            label=label,
            expected_role=expected_role,
            profile=profile,
            source_bag=Path(source_bag_value),
        )
    observed_profiles = {
        value["contract_profile"] for value in verified.values()
    }
    if observed_profiles != {profile.name}:
        raise ContractError(
            "formal/slow/loop capture manifest profiles differ"
        )
    return {
        "required": required,
        "provided": True,
        "validated": True,
        "status": "CAPTURE_MANIFESTS_VERIFIED",
        "captures": verified,
    }


def normalize_capture(
    capture: Mapping[str, Any], label: str
) -> dict[str, Any]:
    frames_value = capture.get("frames")
    clocks_value = capture.get("clocks_ns")
    if not isinstance(frames_value, list) or not isinstance(clocks_value, list):
        raise ContractError(f"{label} frames/clocks must be arrays")
    frames: list[dict[str, Any]] = []
    previous_counters: dict[str, int] | None = None
    for index, frame_value in enumerate(frames_value):
        frame = _mapping(frame_value, f"{label}.frames[{index}]")
        stamp = int(frame.get("stamp_ns", -1))
        if stamp < 0:
            raise ContractError(f"{label} frame stamp must be non-negative")
        track_ids_value = frame.get("track_ids")
        all_track_ids_value = frame.get("all_track_ids", track_ids_value)
        actions_value = frame.get("marker_actions")
        if (
            not isinstance(track_ids_value, list)
            or not isinstance(all_track_ids_value, list)
            or not isinstance(actions_value, list)
        ):
            raise ContractError(f"{label} frame arrays are malformed")
        track_ids = [str(value) for value in track_ids_value]
        all_track_ids = [str(value) for value in all_track_ids_value]
        if len(set(track_ids)) != len(track_ids):
            raise ContractError(f"{label} duplicate track ID at frame {index}")
        if len(set(all_track_ids)) != len(all_track_ids):
            raise ContractError(
                f"{label} duplicate all-track ID at frame {index}"
            )
        if not set(track_ids).issubset(set(all_track_ids)):
            raise ContractError(
                f"{label} confirmed track missing from all tracks"
            )
        payload_hashes: dict[str, str] = {}
        for key in (
            "confirmed_payload_sha256",
            "confirmed_semantic_sha256",
            "all_tracks_payload_sha256",
            "all_tracks_semantic_sha256",
        ):
            value = frame.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ContractError(
                    f"{label} frame {index} {key} must be lowercase SHA-256"
                )
            payload_hashes[key] = value
        actions = [int(value) for value in actions_value]
        diagnostic_value = _mapping(
            frame.get("diagnostic"), f"{label}.diagnostic"
        )
        diagnostic: dict[str, Any] = {}
        for key in REQUIRED_DIAGNOSTIC_FIELDS:
            value = diagnostic_value.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractError(
                    f"{label} diagnostic {key} must be unsigned integer"
                )
            diagnostic[key] = value
        reset_reason = diagnostic_value.get("reset_reason")
        if not isinstance(reset_reason, str):
            raise ContractError(
                f"{label} diagnostic reset_reason must be a string"
            )
        diagnostic["reset_reason"] = reset_reason
        if previous_counters is not None:
            for key in (
                "input_frames",
                "output_frames",
                "valid_frames",
                "large_gap_resets",
                "backward_time_resets",
                "adapter_errors",
                "processing_errors",
                "track_epoch",
            ):
                if diagnostic[key] < previous_counters[key]:
                    raise ContractError(
                        f"{label} diagnostic {key} is not monotonic"
                    )
        previous_counters = diagnostic
        if diagnostic["confirmed_output_tracks"] != len(track_ids):
            raise ContractError(
                f"{label} confirmed output count differs at frame {index}"
            )
        if (
            diagnostic["tentative_tracks"]
            + diagnostic["confirmed_tracks"]
            != len(all_track_ids)
        ):
            raise ContractError(
                f"{label} lifecycle count differs at frame {index}"
            )
        expected_epoch_prefix = f"{diagnostic['track_epoch']}:"
        if any(
            not identity.startswith(expected_epoch_prefix)
            for identity in all_track_ids
        ):
            raise ContractError(
                f"{label} track epoch differs from diagnostic at frame {index}"
            )
        frames.append(
            {
                "stamp_ns": stamp,
                "track_ids": track_ids,
                "all_track_ids": all_track_ids,
                **payload_hashes,
                "marker_actions": actions,
                "diagnostic": diagnostic,
            }
        )
    clocks_ns = [int(value) for value in clocks_value]
    return {
        "evidence_kind": str(capture.get("evidence_kind")),
        "source_bag": capture.get("source_bag"),
        "clocks_ns": clocks_ns,
        "frames": frames,
    }


def _backward_indices(values: Sequence[int]) -> list[int]:
    return [
        index
        for index in range(1, len(values))
        if int(values[index]) < int(values[index - 1])
    ]


def _forward_gap_indices(values: Sequence[int]) -> list[int]:
    return [
        index
        for index in range(1, len(values))
        if int(values[index]) - int(values[index - 1]) > WINDOW_GAP_NS
    ]


def _counter_final(capture: Mapping[str, Any], key: str) -> int | None:
    frames = capture["frames"]
    if not frames:
        return None
    return int(frames[-1]["diagnostic"][key])


def _runtime_errors_final(capture: Mapping[str, Any]) -> int | None:
    adapter = _counter_final(capture, "adapter_errors")
    processing = _counter_final(capture, "processing_errors")
    if adapter is None or processing is None:
        return None
    return adapter + processing


def _active_tracks_final(capture: Mapping[str, Any]) -> int | None:
    tentative = _counter_final(capture, "tentative_tracks")
    confirmed = _counter_final(capture, "confirmed_tracks")
    if tentative is None or confirmed is None:
        return None
    return tentative + confirmed


def _cleanup_ok(frame: Mapping[str, Any]) -> bool:
    return frame["track_ids"] == [] and Counter(
        frame["marker_actions"]
    )[3] == 1


def audit_replay_time(
    formal_capture: Mapping[str, Any],
    slow_capture: Mapping[str, Any],
    loop_capture: Mapping[str, Any],
    *,
    minimum_loop_epochs: int = EXPECTED_LOOP_EPOCHS,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
    formal_capture_manifest: Mapping[str, Any] | None = None,
    slow_capture_manifest: Mapping[str, Any] | None = None,
    loop_capture_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    profile = stage_b_contract_profile(contract_name)
    formal = normalize_capture(formal_capture, "formal")
    slow = normalize_capture(slow_capture, "slow")
    loop = normalize_capture(loop_capture, "loop")
    captures = {"formal": formal, "slow": slow, "loop": loop}
    evidence_kinds = {
        formal["evidence_kind"],
        slow["evidence_kind"],
        loop["evidence_kind"],
    }
    real_rosbag_evidence = evidence_kinds == {"rosbag"}
    manifest_contract = verify_capture_manifest_set(
        {
            "formal": formal_capture_manifest,
            "slow": slow_capture_manifest,
            "loop": loop_capture_manifest,
        },
        captures=captures,
        profile=profile,
        real_rosbag_evidence=real_rosbag_evidence,
    )
    failures: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, value: Any, expected: Any, passed: bool) -> None:
        checks[name] = {
            "value": value,
            "expected": expected,
            "passed": bool(passed),
        }
        if not passed:
            failures.append(name)

    check(
        "contract_profile_formal_acceptance_eligible",
        not profile.development_only,
        True,
        not profile.development_only,
    )

    formal_stamps = [frame["stamp_ns"] for frame in formal["frames"]]
    slow_stamps = [frame["stamp_ns"] for frame in slow["frames"]]
    check(
        "formal_frame_count",
        len(formal_stamps),
        profile.frames,
        len(formal_stamps) == profile.frames,
    )
    check(
        "formal_semantic_stamp_sha256",
        semantic_stamp_sha256(formal_stamps),
        profile.semantic_stamp_sha256,
        len(formal_stamps) == profile.frames
        and semantic_stamp_sha256(formal_stamps)
        == profile.semantic_stamp_sha256,
    )
    forward_indices = _forward_gap_indices(formal_stamps)
    formal_window_starts = [0, *forward_indices]
    formal_window_ends = [*forward_indices, len(formal_stamps)]
    formal_window_lengths = [
        end - start
        for start, end in zip(formal_window_starts, formal_window_ends)
    ]
    check(
        "formal_window_count",
        len(formal_window_lengths),
        profile.windows,
        len(formal_window_lengths) == profile.windows,
    )
    check(
        "formal_window_lengths",
        formal_window_lengths,
        [profile.frames_per_window] * profile.windows,
        formal_window_lengths
        == [profile.frames_per_window] * profile.windows,
    )
    check(
        "formal_forward_gap_count",
        len(forward_indices),
        profile.forward_gap_resets,
        len(forward_indices) == profile.forward_gap_resets,
    )
    check(
        "formal_forward_reset_counter",
        _counter_final(formal, "large_gap_resets"),
        profile.forward_gap_resets,
        _counter_final(formal, "large_gap_resets")
        == profile.forward_gap_resets,
    )
    check(
        "formal_backward_reset_counter",
        _counter_final(formal, "backward_time_resets"),
        0,
        _counter_final(formal, "backward_time_resets") == 0,
    )
    check(
        "formal_input_valid_output_accounting",
        {
            key: _counter_final(formal, key)
            for key in ("input_frames", "valid_frames", "output_frames")
        },
        {key: profile.frames for key in (
            "input_frames",
            "valid_frames",
            "output_frames",
        )},
        all(
            _counter_final(formal, key) == profile.frames
            for key in ("input_frames", "valid_frames", "output_frames")
        ),
    )
    formal_reset_reasons = [
        formal["frames"][index]["diagnostic"]["reset_reason"]
        for index in forward_indices
    ]
    check(
        "formal_reset_reasons",
        formal_reset_reasons,
        ["measurement_gap"] * profile.forward_gap_resets,
        formal_reset_reasons
        == ["measurement_gap"] * profile.forward_gap_resets,
    )
    formal_reset_epochs = [
        formal["frames"][index]["diagnostic"]["track_epoch"]
        for index in forward_indices
    ]
    check(
        "formal_reset_epochs",
        formal_reset_epochs,
        list(range(1, profile.forward_gap_resets + 1)),
        formal_reset_epochs
        == list(range(1, profile.forward_gap_resets + 1)),
    )
    check(
        "formal_reset_cleanup",
        sum(_cleanup_ok(formal["frames"][index]) for index in forward_indices),
        profile.forward_gap_resets,
        len(forward_indices) == profile.forward_gap_resets
        and all(_cleanup_ok(formal["frames"][index]) for index in forward_indices),
    )
    check(
        "formal_runtime_errors",
        _runtime_errors_final(formal),
        0,
        _runtime_errors_final(formal) == 0,
    )

    formal_ids = [frame["track_ids"] for frame in formal["frames"]]
    slow_ids = [frame["track_ids"] for frame in slow["frames"]]
    formal_semantics = [
        (
            frame["confirmed_semantic_sha256"],
            frame["all_tracks_semantic_sha256"],
        )
        for frame in formal["frames"]
    ]
    slow_semantics = [
        (
            frame["confirmed_semantic_sha256"],
            frame["all_tracks_semantic_sha256"],
        )
        for frame in slow["frames"]
    ]
    formal_payloads = [
        (
            frame["confirmed_payload_sha256"],
            frame["all_tracks_payload_sha256"],
        )
        for frame in formal["frames"]
    ]
    slow_payloads = [
        (
            frame["confirmed_payload_sha256"],
            frame["all_tracks_payload_sha256"],
        )
        for frame in slow["frames"]
    ]
    check(
        "slow_frame_count",
        len(slow_stamps),
        profile.frames,
        len(slow_stamps) == profile.frames,
    )
    check(
        "slow_semantic_stamps_equal_formal",
        slow_stamps == formal_stamps,
        True,
        slow_stamps == formal_stamps,
    )
    check(
        "slow_track_ids_equal_formal",
        slow_ids == formal_ids,
        True,
        slow_ids == formal_ids,
    )
    check(
        "slow_full_track_payloads_equal_formal",
        slow_payloads == formal_payloads,
        True,
        slow_payloads == formal_payloads,
    )
    check(
        "slow_epoch_normalized_semantics_equal_formal",
        slow_semantics == formal_semantics,
        True,
        slow_semantics == formal_semantics,
    )
    check(
        "slow_runtime_errors",
        _runtime_errors_final(slow),
        0,
        _runtime_errors_final(slow) == 0,
    )
    check(
        "slow_forward_reset_counter",
        _counter_final(slow, "large_gap_resets"),
        profile.forward_gap_resets,
        _counter_final(slow, "large_gap_resets")
        == profile.forward_gap_resets,
    )
    check(
        "slow_backward_reset_counter",
        _counter_final(slow, "backward_time_resets"),
        0,
        _counter_final(slow, "backward_time_resets") == 0,
    )

    loop_stamps = [frame["stamp_ns"] for frame in loop["frames"]]
    frame_backward = _backward_indices(loop_stamps)
    clock_backward = _backward_indices(loop["clocks_ns"])
    epoch_starts = [0, *frame_backward]
    epoch_ends = [*frame_backward, len(loop_stamps)]
    epochs = [
        loop["frames"][start:end]
        for start, end in zip(epoch_starts, epoch_ends)
    ]
    expected_backward = minimum_loop_epochs - 1
    expected_loop_frames = minimum_loop_epochs * profile.frames
    check(
        "loop_frame_count",
        len(loop_stamps),
        expected_loop_frames,
        len(loop_stamps) == expected_loop_frames,
    )
    check(
        "loop_frame_backward_jumps",
        len(frame_backward),
        expected_backward,
        len(frame_backward) == expected_backward,
    )
    check(
        "loop_clock_backward_jumps",
        len(clock_backward),
        expected_backward,
        len(clock_backward) == expected_backward,
    )
    check(
        "loop_epoch_count",
        len(epochs),
        minimum_loop_epochs,
        len(epochs) == minimum_loop_epochs,
    )
    epoch_lengths = [len(epoch) for epoch in epochs]
    check(
        "loop_epoch_lengths",
        epoch_lengths,
        [profile.frames] * minimum_loop_epochs,
        epoch_lengths == [profile.frames] * minimum_loop_epochs,
    )
    epoch_forward_gap_counts = [
        len(
            _forward_gap_indices(
                [frame["stamp_ns"] for frame in epoch]
            )
        )
        for epoch in epochs
    ]
    check(
        "loop_each_epoch_forward_gap_count",
        epoch_forward_gap_counts,
        [profile.forward_gap_resets] * minimum_loop_epochs,
        epoch_forward_gap_counts
        == [profile.forward_gap_resets] * minimum_loop_epochs,
    )
    epoch_stamp_hashes = [
        semantic_stamp_sha256([frame["stamp_ns"] for frame in epoch])
        for epoch in epochs
    ]
    check(
        "loop_each_epoch_formal_stamps",
        epoch_stamp_hashes,
        [profile.semantic_stamp_sha256] * minimum_loop_epochs,
        epoch_stamp_hashes
        == [profile.semantic_stamp_sha256] * minimum_loop_epochs,
    )
    formal_semantic_pairs = [
        (
            frame["confirmed_semantic_sha256"],
            frame["all_tracks_semantic_sha256"],
        )
        for frame in formal["frames"]
    ]
    loop_epoch_semantics = [
        [
            (
                frame["confirmed_semantic_sha256"],
                frame["all_tracks_semantic_sha256"],
            )
            for frame in epoch
        ]
        for epoch in epochs
    ]
    check(
        "loop_each_epoch_track_semantics_equal_formal",
        [
            semantics == formal_semantic_pairs
            for semantics in loop_epoch_semantics
        ],
        [True] * minimum_loop_epochs,
        len(loop_epoch_semantics) == minimum_loop_epochs
        and all(
            semantics == formal_semantic_pairs
            for semantics in loop_epoch_semantics
        ),
    )
    reset_final = _counter_final(loop, "backward_time_resets")
    check(
        "loop_reset_counter_matches_frames",
        reset_final,
        len(frame_backward),
        reset_final == len(frame_backward),
    )
    loop_reset_reasons = [
        loop["frames"][index]["diagnostic"]["reset_reason"]
        for index in frame_backward
    ]
    check(
        "loop_backward_reset_reasons",
        loop_reset_reasons,
        ["backward_sensor_stamp"] * len(frame_backward),
        loop_reset_reasons
        == ["backward_sensor_stamp"] * len(frame_backward),
    )
    expected_loop_large_gaps = (
        minimum_loop_epochs * profile.forward_gap_resets
    )
    check(
        "loop_forward_reset_counter",
        _counter_final(loop, "large_gap_resets"),
        expected_loop_large_gaps,
        _counter_final(loop, "large_gap_resets")
        == expected_loop_large_gaps,
    )
    reset_starts = frame_backward
    check(
        "loop_reset_cleanup",
        sum(_cleanup_ok(loop["frames"][index]) for index in reset_starts),
        len(reset_starts),
        all(_cleanup_ok(loop["frames"][index]) for index in reset_starts),
    )
    epoch_reconfirmed = [any(frame["track_ids"] for frame in epoch) for epoch in epochs]
    check(
        "loop_all_epochs_reconfirmed",
        epoch_reconfirmed,
        [True] * len(epochs),
        bool(epochs) and all(epoch_reconfirmed),
    )
    check(
        "loop_runtime_errors",
        _runtime_errors_final(loop),
        0,
        _runtime_errors_final(loop) == 0,
    )
    check(
        "loop_final_active_matches_output",
        _active_tracks_final(loop),
        (
            len(loop["frames"][-1]["all_track_ids"])
            if loop["frames"]
            else None
        ),
        bool(loop["frames"])
        and _active_tracks_final(loop)
        == len(loop["frames"][-1]["all_track_ids"]),
    )

    check(
        "real_rosbag_evidence",
        sorted(evidence_kinds),
        ["rosbag"],
        real_rosbag_evidence,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": not failures,
        "failures": failures,
        "evidence_status": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else (
                "ROSBAG_AUDITED"
                if real_rosbag_evidence
                else "FIXTURE_ONLY"
            )
        ),
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "evidence_scope": _profile_evidence_scope(profile),
        "audit_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_FORMAL"
        ),
        "temporal_contract": profile.temporal_contract,
        "result_binding": _profile_binding(profile),
        "frozen_sets": _profile_frozen_sets(profile),
        "requirements": {
            "formal_frames": profile.frames,
            "formal_windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
            "frozen_sets": _profile_frozen_sets(profile),
            "temporal_contract": profile.temporal_contract,
            "minimum_loop_epochs": minimum_loop_epochs,
            "cleanup": (
                "first post-reset frame has empty confirmed array and exactly "
                "one Marker DELETEALL"
            ),
            "slow_equivalence": (
                "semantic stamps plus exact confirmed/all PointCloud2 "
                "state, covariance, lifecycle, and counter payloads"
            ),
            "loop_equivalence": (
                f"exactly {minimum_loop_epochs} {profile.frames}-frame "
                "formal stamp sequences and full "
                "track semantics after normalizing only track_epoch"
            ),
        },
        "checks": checks,
        "formal": {
            "frame_count": len(formal_stamps),
            "track_semantic_sequence_sha256": (
                _frame_semantic_sequence_sha256(formal["frames"])
            ),
            "window_lengths": formal_window_lengths,
            "forward_gap_indices": forward_indices,
            "forward_gap_resets_final": _counter_final(
                formal, "large_gap_resets"
            ),
        },
        "slow": {
            "frame_count": len(slow_stamps),
            "semantically_equal": slow_stamps == formal_stamps,
            "track_ids_equal": slow_ids == formal_ids,
            "full_track_payloads_equal": slow_payloads == formal_payloads,
            "track_semantics_equal": slow_semantics == formal_semantics,
            "track_semantic_sequence_sha256": (
                _frame_semantic_sequence_sha256(slow["frames"])
            ),
        },
        "loop": {
            "frame_count": len(loop_stamps),
            "frame_backward_indices": frame_backward,
            "clock_backward_indices": clock_backward,
            "epoch_count": len(epochs),
            "epoch_lengths": epoch_lengths,
            "epoch_forward_gap_counts": epoch_forward_gap_counts,
            "epoch_stamp_sha256": epoch_stamp_hashes,
            "epoch_track_semantic_sequence_sha256": [
                _frame_semantic_sequence_sha256(epoch) for epoch in epochs
            ],
            "epoch_reconfirmed": epoch_reconfirmed,
            "forward_gap_resets_final": _counter_final(
                loop, "large_gap_resets"
            ),
            "backward_time_resets_final": reset_final,
            "reset_counter_final": reset_final,
        },
        "inputs": {
            "formal": formal["source_bag"],
            "slow": slow["source_bag"],
            "loop": loop["source_bag"],
            "capture_manifests": manifest_contract,
        },
    }


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        choices=tuple(sorted(STAGE_B_CONTRACT_PROFILES)),
        default=DEFAULT_STAGE_B_CONTRACT,
        help=(
            "exact Stage-B cohort; non-default real-bag audits require all "
            "three runner capture manifests, and development profiles can "
            "never pass formal acceptance"
        ),
    )
    for name in ("formal", "slow", "loop"):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f"--{name}-bag", type=Path)
        group.add_argument(f"--{name}-capture-json", type=Path)
        parser.add_argument(
            f"--{name}-capture-manifest",
            type=Path,
            help=(
                "run_stage_c_windows capture manifest binding this replay "
                "bag; all three are required for non-default real-bag "
                "profiles"
            ),
        )
    parser.add_argument(
        "--minimum-loop-epochs",
        type=int,
        default=EXPECTED_LOOP_EPOCHS,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _capture(arguments: argparse.Namespace, name: str) -> dict[str, Any]:
    bag = getattr(arguments, f"{name}_bag")
    if bag is not None:
        return read_replay_bag(bag)
    return load_fixture_capture(getattr(arguments, f"{name}_capture_json"))


def _capture_manifest(
    arguments: argparse.Namespace, name: str
) -> dict[str, Any] | None:
    path = getattr(arguments, f"{name}_capture_manifest")
    return _load_json(path) if path is not None else None


def _validate_cli_manifest_dependencies(arguments: argparse.Namespace) -> None:
    labels = tuple(CAPTURE_MANIFEST_ROLES)
    supplied = [
        label
        for label in labels
        if getattr(arguments, f"{label}_capture_manifest") is not None
    ]
    all_real_bags = all(
        getattr(arguments, f"{label}_bag") is not None for label in labels
    )
    required = (
        all_real_bags and arguments.contract != DEFAULT_STAGE_B_CONTRACT
    )
    if (required or supplied) and len(supplied) != len(labels):
        missing = sorted(set(labels) - set(supplied))
        raise ContractError(
            "formal/slow/loop capture manifests are required as a complete "
            f"set for this replay mode; missing={missing}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        _validate_cli_manifest_dependencies(arguments)
        report = audit_replay_time(
            _capture(arguments, "formal"),
            _capture(arguments, "slow"),
            _capture(arguments, "loop"),
            minimum_loop_epochs=arguments.minimum_loop_epochs,
            contract_name=arguments.contract,
            formal_capture_manifest=_capture_manifest(arguments, "formal"),
            slow_capture_manifest=_capture_manifest(arguments, "slow"),
            loop_capture_manifest=_capture_manifest(arguments, "loop"),
        )
    except (ContractError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"Stage-C replay-time audit failed: {error}", file=sys.stderr)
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
                "failures": report["failures"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
