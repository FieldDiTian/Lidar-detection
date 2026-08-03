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

import generate_stage_c_tested_source as tested_source_generator
from generate_stage_c_tested_source import (
    CANONICAL_TOPIC_TYPES,
    CAPTURE_EXPECTATIONS,
    DEFAULT_STAGE_B_CONTRACT,
    EXPECTED_FRAMES,
    EXPECTED_STAGE_B_AGGREGATE_SHA256,
    EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    MINIMUM_REQUIRED_PATHS,
    OUTPUT_TOPICS,
    PASS_THROUGH_TOPICS,
    STAMPED_FRAME_TOPICS,
    TRACK_POINT_FIELDS,
    INPUT_TOPIC,
    ManifestError,
    argument_parser,
    bag_identity,
    build_manifest,
    build_source_identity,
    canonical_json_sha256,
    sha256_file,
    verify_manifest,
)
from run_stage_c_windows import (
    _detection_wire_contract,
    stage_b_contract_profile,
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


def _fake_serialized_topic(
    path: Path, topic: str
) -> tuple[str, list[bytes]]:
    """Provide deterministic serialized streams for unit-only fake bags."""

    if topic == "/lidar_detection/tracked_vehicles_all":
        payloads = [
            f"all-tracks:{ordinal}".encode()
            for ordinal in range(EXPECTED_FRAMES)
        ]
    elif topic == "/lidar_detection/tracked_vehicles":
        payloads = [
            f"canonical:{ordinal}".encode()
            for ordinal in range(EXPECTED_FRAMES)
        ]
        if path.resolve().name == "formal":
            payloads[0] = b"canonical:candidate-policy:0"
    else:
        raise AssertionError(topic)
    return "sensor_msgs/msg/PointCloud2", payloads


@pytest.fixture(autouse=True)
def _stub_serialized_mcap_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit fixtures independent of ROS while exercising recomputation."""

    monkeypatch.setattr(
        tested_source_generator,
        "_read_serialized_topic",
        _fake_serialized_topic,
    )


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


def _fixture(
    tmp_path: Path,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> dict:
    profile = stage_b_contract_profile(contract_name)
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
    baseline_bag = tmp_path / "bags" / "baseline"
    _make_bag(baseline_bag, "baseline")
    stage_b_bag = Path("/fixture/stage_b").resolve()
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
    detection_point_step, detection_point_fields = _detection_wire_contract(
        profile.temporal_contract
    )
    for label, bag in bags.items():
        contract = CAPTURE_EXPECTATIONS[label]
        repetitions = int(contract["repetitions"])
        frames = profile.frames * repetitions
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
            "contract_profile": profile.name,
            "temporal_contract": profile.temporal_contract,
            "evidence_scope": (
                "DEVELOPMENT_ONLY"
                if profile.development_only
                else "SEALED_ACCEPTANCE_INPUT"
            ),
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
                profile.semantic_stamp_sha256
            ]
            * repetitions,
            "clock_backward_jumps": repetitions - 1,
            "pointcloud_schemas": {
                INPUT_TOPIC: {
                    "frame_id": "base_link",
                    "point_step": detection_point_step,
                    "fields": [
                        list(field) for field in detection_point_fields
                    ],
                    "temporal_contract": profile.temporal_contract,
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
            "contract_profile": profile.name,
            "path_policy": profile.path_policy,
            "evidence_scope": (
                "DEVELOPMENT_ONLY"
                if profile.development_only
                else "SEALED_ACCEPTANCE_INPUT"
            ),
            "development_only": profile.development_only,
            "formal_acceptance_eligible": not profile.development_only,
            "accepted_for_evaluation": contract[
                "accepted_for_evaluation"
            ] and not profile.development_only,
            "stage_c_accepted": False,
            "capture_role": contract["role"],
            "output_bag": str(bag.resolve()),
            "runtime_binding": copy.deepcopy(runtime_binding),
            "input": {
                "stage_b_bag": str(stage_b_bag),
                "result_binding": {
                    "aggregate_sha256": profile.aggregate_sha256,
                    "semantic_stamp_sha256": profile.semantic_stamp_sha256,
                },
                "frame_topic": INPUT_TOPIC,
                "pass_through_topics": list(PASS_THROUGH_TOPICS),
                "temporal_contract": profile.temporal_contract,
            },
            "frozen_sets": {
                "S_all": profile.frames,
                "S_ref": profile.s_ref,
                "S_meas": profile.s_meas,
            },
            "expected": {
                "frames": profile.frames,
                "windows": profile.windows,
                "frames_per_window": profile.frames_per_window,
                "forward_gap_resets": profile.forward_gap_resets,
                "semantic_stamp_sha256": profile.semantic_stamp_sha256,
                "stage_b_temporal_contract": profile.temporal_contract,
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
                "expected_frames_per_repetition": profile.frames,
                "expected_capture_frames": frames,
            },
            "output_bag_identity": bag_identity(bag),
        }
    project_gates = {
        "status": "PROJECT_GATE_PASS",
        "checks": {},
        "stage_b_shortfalls": [],
        "stage_c_shortfalls": [],
        "shortfalls": [],
        "blocks_engineering": False,
        "blocks_paper_results": False,
    }
    paper_results = {
        "overall_status": "NOT_OBSERVABLE",
        "figures": {
            "figure_9": {"status": "NOT_REPRODUCED"},
            "figure_10": {"status": "NOT_FULLY_OBSERVABLE"},
            "figure_11": {"status": "NOT_OBSERVABLE"},
            "figure_12": {
                "status": "MEASURED_NO_NUMERIC_PAPER_GATE",
                "paper_numeric_hard_gate": False,
            },
            "latency": {
                "status": "ABOVE_REPORTED_APPROXIMATE_MEAN",
                "paper_hard_gate": False,
                "hardware_and_scan_regime_comparable": False,
            },
        },
        "paper_defined_shortfalls": [],
        "not_observable_claims": ["figure_9"],
    }
    evaluation = {
        "schema_version": 2,
        "artifact_kind": "stage_c_tracking_evaluation",
        "accepted": True,
        "evidence_status": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "ROSBAG_EVALUATED"
        ),
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "evaluation_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_FORMAL"
        ),
        "result_binding": {
            "aggregate_sha256": profile.aggregate_sha256,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
        },
        "input_evidence": {
            "evidence_kind": "rosbag",
            "source_bag": str(bags["formal"].resolve()),
            "track_topic": OUTPUT_TOPICS[0],
            "all_tracks_topic": OUTPUT_TOPICS[1],
        },
        "paper_alignment": {
            "stage_b_temporal_contract": profile.temporal_contract,
        },
        "project_gates": project_gates,
        "paper_results": paper_results,
        "acceptance": {
            "engineering_failures": [],
            "project_gate_shortfalls": [],
            "comparison_shortfalls": [],
            "comparison_shortfalls_scope": (
                "PROJECT_GATE_DEPRECATED_ALIAS"
            ),
            "comparison_shortfalls_block_engineering": False,
        },
        "section_v": {
            "verdict": "NOT_OBSERVABLE",
            "reproduced": False,
            "project_gates": project_gates,
            "paper_results": paper_results,
        },
        "canonical_output_stability": {
            "acceptance_gated": True,
            "ground_truth_used": False,
            "maximum_consecutive_misses": 7,
            "maximum_allowed_consecutive_misses": 7,
            "frames_over_coasting_limit": 0,
            "internal_track_lifecycle_evidence": (
                "REQUIRES_SEPARATE_BASELINE_INVARIANCE_AUDIT"
            ),
            "target_count_cap_used": False,
        },
        "canonical_output_continuity": {
            "acceptance_gated": True,
            "ground_truth_used": False,
            "reappearances_after_hidden_gap": 0,
            "maximum_allowed_reappearances_after_hidden_gap": 0,
            "uids_with_reappearance": [],
            "target_count_cap_used": False,
        },
        "scan_sets": {
            "S_all": {"scans": profile.frames},
            "S_ref": {"scans": profile.s_ref},
            "S_meas": {"scans": profile.s_meas},
        },
    }
    replay = {
        "schema_version": 1,
        "artifact_kind": "stage_c_replay_time_audit",
        "accepted": True,
        "evidence_status": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "ROSBAG_AUDITED"
        ),
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "evidence_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_ACCEPTANCE_INPUT"
        ),
        "audit_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_FORMAL"
        ),
        "temporal_contract": profile.temporal_contract,
        "result_binding": {
            "aggregate_sha256": profile.aggregate_sha256,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
        },
        "requirements": {
            "formal_frames": profile.frames,
            "formal_windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
            "frozen_sets": {
                "S_all": profile.frames,
                "S_ref": profile.s_ref,
                "S_meas": profile.s_meas,
            },
            "minimum_loop_epochs": 4,
            "temporal_contract": profile.temporal_contract,
        },
        "frozen_sets": {
            "S_all": profile.frames,
            "S_ref": profile.s_ref,
            "S_meas": profile.s_meas,
        },
        "inputs": {
            label: str(path.resolve()) for label, path in bags.items()
        },
    }
    stage_b_counts = {
        topic: profile.frames
        for topic in (INPUT_TOPIC, *PASS_THROUGH_TOPICS)
    }
    stage_b_acceptance = {
        "schema_version": 2,
        "stage": "B - Vehicle Detection and Pose Estimation",
        "engineering_checkpoint_passed": True,
        "commit_allowed": True,
        "capture_report": {
            "schema_version": 1,
            "artifact_kind": "stage_b_window_replay_capture_report",
            "accepted": True,
            "capture_completed": True,
            "execution_status": "CAPTURE_COMPLETE",
            "output_bag": str(stage_b_bag),
            "windows": [
                {"index": index} for index in range(profile.windows)
            ],
            "topic_counts": stage_b_counts,
        },
        "result_manifest": {
            "schema_version": 1,
            "artifact_kind": "stage_b_canonical_result_manifest",
            "accepted": True,
            "result_bag": {
                "path": str(stage_b_bag),
                "aggregate_sha256": profile.aggregate_sha256,
            },
            "result_binding": {
                "aggregate_sha256": profile.aggregate_sha256,
                "semantic_stamp_sha256": profile.semantic_stamp_sha256,
            },
            "semantic_contract": {
                "accepted": True,
                "frame_count": profile.frames,
                "expected_frame_count": profile.frames,
                "expected_window_count": profile.windows,
                "expected_frames_per_window": profile.frames_per_window,
                "semantic_stamp_sha256": profile.semantic_stamp_sha256,
                "windows": [
                    {"frame_count": profile.frames_per_window}
                    for _ in range(profile.windows)
                ],
                "topic_counts": stage_b_counts,
            },
        },
    }
    values = {
        "stage_b_acceptance": stage_b_acceptance,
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
    baseline_capture = copy.deepcopy(captures["formal"])
    baseline_capture["output_bag"] = str(baseline_bag.resolve())
    baseline_capture["output_bag_identity"] = bag_identity(baseline_bag)
    baseline_capture_path = tmp_path / "artifacts" / "baseline_capture.json"
    _write_json(baseline_capture_path, baseline_capture)
    runtime_keys = (
        "git_head",
        "binary_sha256",
        "config_sha256",
        "source_manifest_sha256",
        "compiled_source_manifest_sha256",
    )
    observed_invariance = (
        tested_source_generator._recompute_internal_invariance_comparisons(
            baseline_bag=baseline_bag,
            candidate_bag=bags["formal"],
        )
    )
    internal_invariance = {
        "schema_version": 1,
        "artifact_kind": "stage_c_internal_track_invariance_audit",
        "stage": "C - Target Tracking",
        "contract_profile": profile.name,
        "topic": "/lidar_detection/tracked_vehicles_all",
        "topic_type": observed_invariance["topic_types"]["baseline"],
        "canonical_topic": "/lidar_detection/tracked_vehicles",
        "canonical_topic_type": observed_invariance[
            "canonical_topic_types"
        ]["baseline"],
        "expected_messages": profile.frames,
        "accepted": True,
        "failures": [],
        "comparison": observed_invariance["comparison"],
        "canonical_comparison": observed_invariance[
            "canonical_comparison"
        ],
        "baseline": {
            "capture": {
                "path": str(baseline_capture_path.resolve()),
                "size_bytes": baseline_capture_path.stat().st_size,
                "sha256": sha256_file(baseline_capture_path),
            },
            "bag_identity": bag_identity(baseline_bag),
            "runtime": {
                key: baseline_capture["runtime_binding"][key]
                for key in runtime_keys
            },
        },
        "candidate": {
            "capture": {
                "path": str(paths["formal_capture"].resolve()),
                "size_bytes": paths["formal_capture"].stat().st_size,
                "sha256": sha256_file(paths["formal_capture"]),
            },
            "bag_identity": bag_identity(bags["formal"]),
            "runtime": {
                key: captures["formal"]["runtime_binding"][key]
                for key in runtime_keys
            },
        },
        "claim_boundary": {
            "proves_serialized_all_tracks_payload_unchanged": True,
            "canonical_output_observed_to_differ": True,
            "recorder_receive_timestamps_compared": False,
            "ground_truth_used": False,
            "target_count_cap_used": False,
            "association_or_mn_modified": False,
        },
    }
    values["internal_invariance"] = internal_invariance
    paths["internal_invariance"] = (
        tmp_path / "artifacts" / "internal_invariance.json"
    )
    _write_json(paths["internal_invariance"], internal_invariance)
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
        "internal_invariance_path": paths["internal_invariance"],
        "contract_name": profile.name,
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
        "profile": profile,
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
    source_files = {
        record["path"]: record for record in first["source"]["files"]
    }
    assert source_files["test/test_stage_b_stage_c_handoff.py"]["groups"] == [
        "stage_c_python_tests"
    ]
    assert first["contract_profile"] == DEFAULT_STAGE_B_CONTRACT
    assert first["development_only"] is False
    assert first["formal_acceptance_eligible"] is True
    assert first["result_binding"] == {
        "aggregate_sha256": EXPECTED_STAGE_B_AGGREGATE_SHA256,
        "semantic_stamp_sha256": EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    }
    assert first["cross_bindings"] == {
        "all_capture_runtime_hashes_match": True,
        "all_capture_runtime_bindings_identical": True,
        "all_capture_output_bag_identities_match_live": True,
        "all_capture_content_contracts_verified": True,
        "stage_b_sealed_contract_verified": True,
        "all_capture_inputs_match_stage_b_acceptance": True,
        "evaluation_uses_formal_capture": True,
        "replay_inputs_match_capture_bags": True,
        "internal_invariance_candidate_matches_formal_capture": True,
        "internal_invariance_baseline_and_candidate_bags_match_live": True,
        "internal_invariance_comparisons_match_live_bag_payloads": True,
        "internal_invariance_runtime_matches_formal_capture": True,
    }


@pytest.mark.parametrize(
    "contract_name",
    ["safe-sealed5-v1", "online-scan-end5-v1"],
)
def test_nondefault_formal_profiles_drive_every_frozen_contract(
    tmp_path: Path,
    contract_name: str,
) -> None:
    fixture = _fixture(tmp_path, contract_name)
    profile = fixture["profile"]
    manifest = fixture["manifest"]
    assert verify_manifest(manifest) == []
    assert manifest["contract_profile"] == profile.name
    assert manifest["temporal_contract"] == profile.temporal_contract
    assert manifest["result_binding"] == {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    assert manifest["capture_contract"]["frozen_sets"] == {
        "S_all": profile.frames,
        "S_ref": profile.s_ref,
        "S_meas": profile.s_meas,
    }
    point_step, fields = _detection_wire_contract(profile.temporal_contract)
    detection_schema = fixture["values"]["formal_capture"][
        "content_contract"
    ]["pointcloud_schemas"][INPUT_TOPIC]
    assert detection_schema == {
        "frame_id": "base_link",
        "point_step": point_step,
        "fields": [list(field) for field in fields],
        "temporal_contract": profile.temporal_contract,
    }


@pytest.mark.parametrize(
    "label,match",
    [
        ("formal_capture", "formal capture contract profile differs"),
        ("slow_capture", "slow capture contract profile differs"),
        ("loop_capture", "loop capture contract profile differs"),
        ("evaluation", "evaluation contract profile differs"),
        ("replay_audit", "replay contract profile differs"),
        ("internal_invariance", "internal invariance status/contract differs"),
    ],
)
def test_mixed_profile_artifacts_fail_closed(
    tmp_path: Path,
    label: str,
    match: str,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"][label]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["contract_profile"] = "safe-sealed5-v1"
    _write_json(path, value)
    with pytest.raises(ManifestError, match=match):
        build_manifest(**fixture["arguments"])


def test_scan_end_wire_schema_is_profile_owned(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, "online-scan-end5-v1")
    path = fixture["paths"]["formal_capture"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["content_contract"]["pointcloud_schemas"][INPUT_TOPIC][
        "point_step"
    ] = 80
    _write_json(path, value)
    with pytest.raises(ManifestError, match="PointCloud2 schema contract"):
        build_manifest(**fixture["arguments"])


def test_development_profile_cannot_generate_or_verify_formal_evidence(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    arguments = dict(fixture["arguments"])
    arguments["contract_name"] = "laguna-jul26-run2-range100-dev-v1"
    with pytest.raises(ManifestError, match="DEVELOPMENT_ONLY"):
        build_manifest(**arguments)

    manifest = copy.deepcopy(fixture["manifest"])
    manifest["contract_profile"] = (
        "laguna-jul26-run2-range100-dev-v1"
    )
    _redigest(manifest)
    failures = verify_manifest(manifest, verify_live_artifacts=False)
    assert len(failures) == 1
    assert failures[0].startswith("contract_profile:")
    assert "DEVELOPMENT_ONLY" in failures[0]


def test_cli_exposes_explicit_contract_selector(tmp_path: Path) -> None:
    values = [
        "--installed-binary",
        str(tmp_path / "binary"),
        "--installed-config",
        str(tmp_path / "config"),
        "--stage-b-acceptance",
        str(tmp_path / "stage_b.json"),
        "--formal-capture",
        str(tmp_path / "formal.json"),
        "--slow-capture",
        str(tmp_path / "slow.json"),
        "--loop-capture",
        str(tmp_path / "loop.json"),
        "--evaluation",
        str(tmp_path / "evaluation.json"),
        "--replay-audit",
        str(tmp_path / "replay.json"),
        "--internal-invariance",
        str(tmp_path / "internal_invariance.json"),
        "--output",
        str(tmp_path / "tested_source.json"),
    ]
    assert argument_parser().parse_args(values).contract == (
        DEFAULT_STAGE_B_CONTRACT
    )
    assert argument_parser().parse_args(
        [*values, "--contract", "online-scan-end5-v1"]
    ).contract == "online-scan-end5-v1"


def test_checkpoint_commit_may_change_head_when_source_hashes_stay_exact(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    manifest = fixture["manifest"]
    repository = fixture["repository"]

    # The evidence is necessarily captured before its checkpoint commit.
    # Advancing HEAD with a file outside the bound behavior surface must not
    # invalidate the still-identical source, binary, config, bags, or reports.
    marker = repository / "README.md"
    marker.write_text("checkpoint commit marker\n", encoding="utf-8")
    subprocess.run(("git", "add", "README.md"), cwd=repository, check=True)
    subprocess.run(
        ("git", "commit", "-qm", "checkpoint"),
        cwd=repository,
        check=True,
    )
    assert subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() != manifest["git_head"]
    assert verify_manifest(
        manifest, expected_repository=repository
    ) == []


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

    fixture = _fixture(tmp_path / "internal_invariance")
    invariance_path = fixture["paths"]["internal_invariance"]
    invariance = json.loads(invariance_path.read_text(encoding="utf-8"))
    invariance["accepted"] = False
    _write_json(invariance_path, invariance)
    failures = verify_manifest(fixture["manifest"])
    assert "artifact:internal_invariance:sha256" in failures


def test_internal_invariance_is_mandatory_even_without_live_verification(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    manifest = copy.deepcopy(fixture["manifest"])
    del manifest["artifacts"]["internal_invariance"]
    _redigest(manifest)
    assert "artifact_set" in verify_manifest(
        manifest, verify_live_artifacts=False
    )


@pytest.mark.parametrize(
    "case,match",
    [
        ("rejected", "status/contract"),
        ("internal_changed", "payload comparison"),
        ("canonical_noop", "canonical comparison"),
        ("candidate_capture", "candidate capture identity"),
        ("candidate_bag", "candidate bag identity"),
        ("candidate_runtime", "candidate runtime"),
        ("unsafe_claim", "claim boundary"),
    ],
)
def test_internal_invariance_semantic_tampering_fails_closed(
    tmp_path: Path,
    case: str,
    match: str,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["internal_invariance"]
    value = json.loads(path.read_text(encoding="utf-8"))
    if case == "rejected":
        value["accepted"] = False
        value["failures"] = ["serialized_payload_equality"]
    elif case == "internal_changed":
        value["comparison"].update(
            {
                "candidate_payload_stream_sha256": "9" * 64,
                "mismatched_messages": 1,
                "mismatched_ordinals": [0],
                "exact_serialized_payload_equality": False,
            }
        )
    elif case == "canonical_noop":
        baseline_digest = value["canonical_comparison"][
            "baseline_payload_stream_sha256"
        ]
        value["canonical_comparison"].update(
            {
                "candidate_payload_stream_sha256": baseline_digest,
                "mismatched_messages": 0,
                "mismatched_ordinals": [],
                "exact_serialized_payload_equality": True,
            }
        )
    elif case == "candidate_capture":
        value["candidate"]["capture"]["sha256"] = "9" * 64
    elif case == "candidate_bag":
        value["candidate"]["bag_identity"]["aggregate_sha256"] = "9" * 64
    elif case == "candidate_runtime":
        value["candidate"]["runtime"]["binary_sha256"] = "9" * 64
    elif case == "unsafe_claim":
        value["claim_boundary"]["ground_truth_used"] = True
    else:
        raise AssertionError(case)
    _write_json(path, value)
    with pytest.raises(ManifestError, match=match):
        build_manifest(**fixture["arguments"])


def test_self_consistent_declared_payload_hash_forgery_is_recomputed(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["internal_invariance"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["comparison"]["baseline_payload_stream_sha256"] = "9" * 64
    value["comparison"]["candidate_payload_stream_sha256"] = "9" * 64
    _write_json(path, value)

    with pytest.raises(
        ManifestError, match="live all-tracks payload comparison differs"
    ):
        build_manifest(**fixture["arguments"])


def test_live_verify_rejects_redigested_declared_payload_hash_forgery(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["internal_invariance"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["comparison"]["baseline_payload_stream_sha256"] = "9" * 64
    value["comparison"]["candidate_payload_stream_sha256"] = "9" * 64
    _write_json(path, value)

    manifest = copy.deepcopy(fixture["manifest"])
    artifact = manifest["artifacts"]["internal_invariance"]
    artifact["size_bytes"] = path.stat().st_size
    artifact["sha256"] = sha256_file(path)
    artifact["canonical_json_sha256"] = canonical_json_sha256(value)
    _redigest(manifest)

    failures = verify_manifest(manifest)
    assert any(
        failure.startswith("internal_invariance_contract:")
        and "live all-tracks payload comparison differs" in failure
        for failure in failures
    )


def test_declared_canonical_mismatch_ordinals_are_recomputed(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["internal_invariance"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["canonical_comparison"]["mismatched_ordinals"] = [1]
    _write_json(path, value)

    with pytest.raises(
        ManifestError, match="live canonical payload comparison differs"
    ):
        build_manifest(**fixture["arguments"])


def test_live_verification_rereads_both_bound_bag_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)

    def changed_candidate_stream(
        path: Path, topic: str
    ) -> tuple[str, list[bytes]]:
        topic_type, payloads = _fake_serialized_topic(path, topic)
        if (
            path.resolve().name == "formal"
            and topic == "/lidar_detection/tracked_vehicles_all"
        ):
            payloads[-1] = b"changed-live-candidate-payload"
        return topic_type, payloads

    monkeypatch.setattr(
        tested_source_generator,
        "_read_serialized_topic",
        changed_candidate_stream,
    )
    failures = verify_manifest(fixture["manifest"])
    assert any(
        failure.startswith("internal_invariance_contract:")
        and "live all-tracks payload comparison differs" in failure
        for failure in failures
    )


def test_live_topic_type_mismatch_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)

    def changed_candidate_type(
        path: Path, topic: str
    ) -> tuple[str, list[bytes]]:
        topic_type, payloads = _fake_serialized_topic(path, topic)
        if (
            path.resolve().name == "formal"
            and topic == "/lidar_detection/tracked_vehicles"
        ):
            topic_type = "example_msgs/msg/Forged"
        return topic_type, payloads

    monkeypatch.setattr(
        tested_source_generator,
        "_read_serialized_topic",
        changed_candidate_type,
    )
    with pytest.raises(
        ManifestError, match="live canonical topic types differ"
    ):
        build_manifest(**fixture["arguments"])


def test_internal_invariance_baseline_assets_remain_live_bound(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    baseline_capture = Path(
        fixture["values"]["internal_invariance"]["baseline"]["capture"][
            "path"
        ]
    )
    baseline_capture.write_text("{}\n", encoding="utf-8")
    failures = verify_manifest(fixture["manifest"])
    assert any(
        failure.startswith("internal_invariance_contract:")
        and "baseline capture identity differs" in failure
        for failure in failures
    )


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
                OUTPUT_TOPICS[0], EXPECTED_FRAMES - 1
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
        (
            "formal_capture",
            lambda value: value["input"].__setitem__(
                "stage_b_bag", "/fixture/legacy_stage_b"
            ),
            "formal Stage-B input bag differs from acceptance",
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


def test_legacy_stage_b_summary_cannot_seed_tested_source(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["stage_b_acceptance"]
    _write_json(
        path,
        {
            "schema_version": 2,
            "report_kind": "stage_b_compact_acceptance_summary",
            "engineering_checkpoint_passed": True,
            "commit_allowed": True,
            "formal_replay": {
                "frames": 960,
                "windows": 8,
            },
        },
    )
    with pytest.raises(
        ManifestError, match="Stage-B combined acceptance status differs"
    ):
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


def test_evaluation_canonical_reappearance_fails_tested_source(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["evaluation"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["canonical_output_continuity"][
        "reappearances_after_hidden_gap"
    ] = 1
    value["canonical_output_continuity"][
        "uids_with_reappearance"
    ] = ["2:10"]
    _write_json(path, value)

    with pytest.raises(
        ManifestError, match="canonical output continuity"
    ):
        build_manifest(**fixture["arguments"])


def test_legacy_evaluation_schema_fails_tested_source(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["evaluation"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["schema_version"] = 1
    _write_json(path, value)

    with pytest.raises(
        ManifestError, match="evaluation schema/evidence status"
    ):
        build_manifest(**fixture["arguments"])


def test_project_gate_cannot_tamper_paper_results_in_tested_source(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    path = fixture["paths"]["evaluation"]
    value = json.loads(path.read_text(encoding="utf-8"))
    paper = value["paper_results"]
    paper["overall_status"] = "COMPARISON_SHORTFALL"
    paper["paper_defined_shortfalls"] = ["tracking_probability"]
    value["section_v"].update(
        {
            "verdict": "COMPARISON_SHORTFALL",
            "paper_results": paper,
        }
    )
    _write_json(path, value)

    with pytest.raises(ManifestError, match="paper-results contract"):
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
