from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_stage_c_tested_source import (
    CANONICAL_TOPIC_TYPES,
    CAPTURE_EXPECTATIONS,
    DETECTION_POINT_FIELDS,
    MINIMUM_REQUIRED_PATHS,
    OUTPUT_TOPICS,
    PASS_THROUGH_TOPICS,
    STAMPED_FRAME_TOPICS,
    TRACK_POINT_FIELDS,
    INPUT_TOPIC,
    ManifestError,
    bag_identity,
    build_manifest,
    build_source_identity,
    canonical_json_sha256,
    sha256_file,
    verify_manifest,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_bag(path: Path, token: str) -> None:
    path.mkdir(parents=True)
    (path / "metadata.yaml").write_text(
        f"rosbag2_bagfile_information:\n  relative_file_paths: [{token}.mcap]\n",
        encoding="utf-8",
    )
    (path / f"{token}.mcap").write_bytes(f"mcap-{token}".encode())


def _git_init(repository: Path) -> str:
    subprocess.run(("git", "init", "-q"), cwd=repository, check=True)
    subprocess.run(
        ("git", "config", "user.email", "stage-c-test@example.invalid"),
        cwd=repository,
        check=True,
    )
    subprocess.run(
        ("git", "config", "user.name", "Stage C Test"),
        cwd=repository,
        check=True,
    )
    subprocess.run(("git", "add", "."), cwd=repository, check=True)
    subprocess.run(
        ("git", "commit", "-qm", "fixture"),
        cwd=repository,
        check=True,
    )
    return subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _fixture(tmp_path: Path) -> dict:
    repository = tmp_path / "repo"
    for relative in sorted(MINIMUM_REQUIRED_PATHS):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture:{relative}\n", encoding="utf-8")
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    git_head = _git_init(repository)
    source = build_source_identity(repository)

    binary = tmp_path / "install" / "target_tracking_node"
    installed_config = tmp_path / "install" / "laguna_target_tracking.yaml"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"tracker-binary")
    installed_config.write_bytes(
        (repository / "config/laguna_target_tracking.yaml").read_bytes()
    )
    os.utime(binary, ns=(2_000_000_000, 2_000_000_000))
    os.utime(installed_config, ns=(2_000_000_000, 2_000_000_000))

    bags = {
        label: tmp_path / "bags" / label
        for label in ("formal", "slow", "loop")
    }
    for label, bag in bags.items():
        _make_bag(bag, label)
    runtime_binding = {
        "binary_path": str(binary.absolute()),
        "binary_resolved_path": str(binary.resolve()),
        "binary_size_bytes": binary.stat().st_size,
        "binary_sha256": sha256_file(binary),
        "config_path": str(installed_config.absolute()),
        "config_resolved_path": str(installed_config.resolve()),
        "config_size_bytes": installed_config.stat().st_size,
        "config_sha256": sha256_file(installed_config),
        "source_manifest_sha256": source["manifest_sha256"],
        "source_file_count": source["file_count"],
        "compiled_source_manifest_sha256": source[
            "compiled_manifest_sha256"
        ],
        "compiled_source_file_count": source["compiled_file_count"],
        "git_head": git_head,
        "binary_mtime_ns": binary.stat().st_mtime_ns,
        "latest_compiled_source_mtime_ns": 1_000_000_000,
        "binary_fresh_vs_compiled_source": True,
        "recorded_before_replay": True,
        "tracker_command": [
            str(binary.resolve()),
            "--ros-args",
            "--params-file",
            str(installed_config.resolve()),
            "-p",
            "use_sim_time:=true",
        ],
        "command_binary_resolved_path": str(binary.resolve()),
        "command_config_resolved_path": str(installed_config.resolve()),
        "command_matches_hashed_runtime": True,
    }
    captures = {}
    for label, bag in bags.items():
        contract = CAPTURE_EXPECTATIONS[label]
        frames = int(contract["frames"])
        repetitions = int(contract["repetitions"])
        topic_counts = {
            topic: frames
            for topic in (
                INPUT_TOPIC,
                *PASS_THROUGH_TOPICS,
                *OUTPUT_TOPICS,
            )
        }
        topic_counts["/clock"] = frames * 2
        content_contract = {
            "validated": True,
            "validated_before_output_bag_identity": True,
            "canonical_scope": "synchronous_1_to_1_tracking_outputs",
            "excluded_engineering_smoke_topics": [
                "/lidar_detection/primary_track_available",
                "/lidar_detection/tracked_vehicles_prediction",
            ],
            "topic_types": dict(sorted(CANONICAL_TOPIC_TYPES.items())),
            "topic_counts": dict(sorted(topic_counts.items())),
            "stamped_frame_topics": list(STAMPED_FRAME_TOPICS),
            "stamped_sequences_equal": True,
            "semantic_epoch_sha256": [
                "fd97ace20f7d25c45cf6d1b55ea85aa18ef2e28b85087a5a5fb3fa6d3f56130d"
            ]
            * repetitions,
            "clock_backward_jumps": repetitions - 1,
            "pointcloud_schemas": {
                INPUT_TOPIC: {
                    "frame_id": "base_link",
                    "point_step": 80,
                    "fields": [
                        list(field) for field in DETECTION_POINT_FIELDS
                    ],
                },
                OUTPUT_TOPICS[0]: {
                    "frame_id": "map",
                    "point_step": 176,
                    "fields": [list(field) for field in TRACK_POINT_FIELDS],
                },
                OUTPUT_TOPICS[1]: {
                    "frame_id": "map",
                    "point_step": 176,
                    "fields": [list(field) for field in TRACK_POINT_FIELDS],
                },
            },
            "primary_disabled_contract": {
                "primary_speed_all_nan": True,
                "diagnostic_frames": frames,
                "primary_selection": "disabled",
                "primary_available": False,
                "primary_output_frames": 0,
                "primary_truth_assisted": False,
            },
        }
        captures[label] = {
            "schema_version": 1,
            "artifact_kind": "stage_c_formal_replay_capture_manifest",
            "execution_status": "CAPTURE_COMPLETE",
            "capture_completed": True,
            "accepted_for_evaluation": contract[
                "accepted_for_evaluation"
            ],
            "stage_c_accepted": False,
            "capture_role": contract["role"],
            "output_bag": str(bag.resolve()),
            "runtime_binding": copy.deepcopy(runtime_binding),
            "input": {
                "stage_b_bag": "/fixture/stage_b",
                "result_binding": {
                    "aggregate_sha256": (
                        "34afa335ff151e0c9c14a17498753f3ed0b44d2bf372094cd5de820614e0688c"
                    ),
                    "semantic_stamp_sha256": (
                        "fd97ace20f7d25c45cf6d1b55ea85aa18ef2e28b85087a5a5fb3fa6d3f56130d"
                    ),
                },
                "frame_topic": INPUT_TOPIC,
                "pass_through_topics": list(PASS_THROUGH_TOPICS),
            },
            "frozen_sets": {
                "S_all": 960,
                "S_ref": 808,
                "S_meas": 379,
            },
            "expected": {
                "frames": 960,
                "windows": 8,
                "frames_per_window": 120,
                "forward_gap_resets": 7,
                "semantic_stamp_sha256": (
                    "fd97ace20f7d25c45cf6d1b55ea85aa18ef2e28b85087a5a5fb3fa6d3f56130d"
                ),
                "output_topics": list(OUTPUT_TOPICS),
                "repetitions": repetitions,
                "capture_frames": frames,
            },
            "topic_counts": dict(sorted(topic_counts.items())),
            "content_contract": content_contract,
            "execution": {
                "tracker_command": runtime_binding["tracker_command"],
                "ros_domain_id": "201",
                "playback_rate": contract["playback_rate"],
                "repetitions": repetitions,
                "player_delay_s": 2.0,
                "discovery_wait_s": 2.0,
            },
            "replay_contract": {
                "capture_role": contract["role"],
                "playback_rate": contract["playback_rate"],
                "repetitions": repetitions,
                "player_delay_s": 2.0,
                "expected_frames_per_repetition": 960,
                "expected_capture_frames": frames,
            },
            "output_bag_identity": bag_identity(bag),
        }
    evaluation = {
        "schema_version": 1,
        "artifact_kind": "stage_c_tracking_evaluation",
        "input_evidence": {
            "evidence_kind": "rosbag",
            "source_bag": str(bags["formal"].resolve()),
            "track_topic": OUTPUT_TOPICS[0],
            "all_tracks_topic": OUTPUT_TOPICS[1],
        },
    }
    replay = {
        "schema_version": 1,
        "artifact_kind": "stage_c_replay_time_audit",
        "inputs": {
            label: str(path.resolve()) for label, path in bags.items()
        },
    }
    values = {
        "stage_b_acceptance": {"kind": "stage_b"},
        "formal_capture": captures["formal"],
        "slow_capture": captures["slow"],
        "loop_capture": captures["loop"],
        "evaluation": evaluation,
        "replay_audit": replay,
    }
    paths = {
        label: tmp_path / "artifacts" / f"{label}.json"
        for label in values
    }
    for label, value in values.items():
        _write_json(paths[label], value)
    arguments = {
        "repository": repository,
        "installed_binary": binary,
        "installed_config": installed_config,
        "stage_b_acceptance_path": paths["stage_b_acceptance"],
        "formal_capture_path": paths["formal_capture"],
        "slow_capture_path": paths["slow_capture"],
        "loop_capture_path": paths["loop_capture"],
        "evaluation_path": paths["evaluation"],
        "replay_audit_path": paths["replay_audit"],
    }
    manifest = build_manifest(**arguments)
    return {
        "repository": repository,
        "binary": binary,
        "installed_config": installed_config,
        "paths": paths,
        "values": values,
        "arguments": arguments,
        "manifest": manifest,
    }


def _redigest(manifest: dict) -> None:
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)


def test_generator_is_reproducible_and_self_verifying(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    first = fixture["manifest"]
    second = build_manifest(**fixture["arguments"])
    assert first == second
    assert verify_manifest(
        first, expected_repository=fixture["repository"]
    ) == []
    assert first["source"]["file_count"] >= len(MINIMUM_REQUIRED_PATHS)
    assert first["cross_bindings"] == {
        "all_capture_runtime_hashes_match": True,
        "all_capture_runtime_bindings_identical": True,
        "all_capture_output_bag_identities_match_live": True,
        "all_capture_content_contracts_verified": True,
        "evaluation_uses_formal_capture": True,
        "replay_inputs_match_capture_bags": True,
    }


def test_missing_manifest_entry_and_new_source_are_rejected(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    manifest = copy.deepcopy(fixture["manifest"])
    manifest["source"]["files"].pop()
    manifest["source"]["file_count"] -= 1
    _redigest(manifest)
    failures = verify_manifest(manifest)
    assert "source_file_set" in failures

    manifest = fixture["manifest"]
    added = fixture["repository"] / "src" / "new_behavior.cpp"
    added.write_text("new behavior\n", encoding="utf-8")
    failures = verify_manifest(manifest)
    assert "source_file_set" in failures


def test_source_binary_config_and_artifact_tampering_are_rejected(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    manifest = fixture["manifest"]

    source_path = fixture["repository"] / "src" / "target_tracking_node.cpp"
    source_path.write_text("tampered\n", encoding="utf-8")
    assert any(
        failure.startswith("source:src/target_tracking_node.cpp:sha256")
        for failure in verify_manifest(manifest)
    )

    fixture = _fixture(tmp_path / "binary")
    fixture["binary"].write_bytes(b"tampered binary")
    assert "runtime:installed_binary:sha256" in verify_manifest(
        fixture["manifest"]
    )

    fixture = _fixture(tmp_path / "config")
    fixture["installed_config"].write_bytes(b"tampered config")
    failures = verify_manifest(fixture["manifest"])
    assert "runtime:installed_config:sha256" in failures
    assert "runtime:config_mismatch" in failures

    fixture = _fixture(tmp_path / "artifact")
    replay_path = fixture["paths"]["replay_audit"]
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    replay["tampered"] = True
    _write_json(replay_path, replay)
    failures = verify_manifest(fixture["manifest"])
    assert "artifact:replay_audit:sha256" in failures


def test_compiled_source_newer_than_binary_is_rejected_without_hash_change(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    core = fixture["repository"] / "src" / "cvtr_tracker.cpp"
    os.utime(core, ns=(3_000_000_000, 3_000_000_000))
    failures = verify_manifest(fixture["manifest"])
    assert "runtime:binary_stale_vs_compiled_source" in failures

    fixture = _fixture(tmp_path / "script_only")
    script = (
        fixture["repository"]
        / "scripts"
        / "evaluate_stage_c_tracking.py"
    )
    os.utime(script, ns=(4_000_000_000, 4_000_000_000))
    failures = verify_manifest(fixture["manifest"])
    assert "runtime:binary_stale_vs_compiled_source" not in failures


def test_capture_runtime_binding_omission_or_mismatch_blocks_generation(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    formal_path = fixture["paths"]["formal_capture"]
    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    del formal["runtime_binding"]["source_manifest_sha256"]
    _write_json(formal_path, formal)
    with pytest.raises(
        ManifestError, match="source_manifest_sha256 differs"
    ):
        build_manifest(**fixture["arguments"])

    fixture = _fixture(tmp_path / "hash")
    formal_path = fixture["paths"]["formal_capture"]
    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    formal["runtime_binding"]["binary_sha256"] = "0" * 64
    _write_json(formal_path, formal)
    with pytest.raises(ManifestError, match="binary_sha256 differs"):
        build_manifest(**fixture["arguments"])


@pytest.mark.parametrize(
    "label,mutation,match",
    [
        (
            "slow_capture",
            lambda value: value.__setitem__(
                "capture_role", "formal_evaluation"
            ),
            "slow capture role differs",
        ),
        (
            "slow_capture",
            lambda value: value["execution"].__setitem__(
                "playback_rate", 20.0
            ),
            "slow playback rate differs",
        ),
        (
            "loop_capture",
            lambda value: value["execution"].__setitem__("repetitions", 3),
            "loop.execution.repetitions",
        ),
        (
            "formal_capture",
            lambda value: value["topic_counts"].__setitem__(
                OUTPUT_TOPICS[0], 959
            ),
            "formal capture topic counts differ",
        ),
        (
            "formal_capture",
            lambda value: value["content_contract"].__setitem__(
                "stamped_sequences_equal", False
            ),
            "formal content was not canonically validated",
        ),
        (
            "formal_capture",
            lambda value: value["output_bag_identity"].__setitem__(
                "aggregate_sha256", "0" * 64
            ),
            "formal capture output bag identity differs",
        ),
    ],
)
def test_capture_role_rate_count_content_and_bag_tamper_fail_closed(
    tmp_path: Path,
    label: str,
    mutation,
    match: str,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"][label]
    value = json.loads(path.read_text(encoding="utf-8"))
    mutation(value)
    _write_json(path, value)
    with pytest.raises(ManifestError, match=match):
        build_manifest(**fixture["arguments"])


def test_capture_runtime_bindings_must_be_identical(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["slow_capture"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["runtime_binding"]["recorded_before_replay"] = False
    _write_json(path, value)
    with pytest.raises(
        ManifestError, match="recorded_before_replay differs"
    ):
        build_manifest(**fixture["arguments"])


def test_required_behavior_file_omission_fails_discovery(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    required = (
        fixture["repository"]
        / "include"
        / "lidar_detection"
        / "prediction_horizon_guard.hpp"
    )
    required.unlink()
    with pytest.raises(ManifestError, match="behavior surface is incomplete"):
        build_source_identity(fixture["repository"])
