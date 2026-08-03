from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import assess_stage_c_acceptance as acceptance_module
from assess_stage_c_acceptance import (
    EXPECTED_BINDING,
    EXPECTED_LOOP_EPOCHS,
    assess,
    main,
)
from generate_stage_c_tested_source import (
    ARTIFACT_KIND as TESTED_SOURCE_ARTIFACT_KIND,
    SCHEMA_VERSION as TESTED_SOURCE_SCHEMA_VERSION,
    canonical_json_sha256,
)
from run_stage_c_windows import (
    DEFAULT_STAGE_B_CONTRACT,
    DEFAULT_OUTPUT_TOPICS,
    EXPECTED_FRAMES,
    StageBContractProfile,
    stage_b_contract_profile,
)


STAGE_B_BAG = "/fixture/stage_b_sealed"
FORMAL_BAG = "/fixture/stage_c_formal"
SLOW_BAG = "/fixture/stage_c_slow"
LOOP_BAG = "/fixture/stage_c_loop"
SEMANTIC_SHA256 = "c" * 64
DEFAULT_PROFILE = stage_b_contract_profile(DEFAULT_STAGE_B_CONTRACT)


def profile_binding(profile: StageBContractProfile) -> dict[str, str]:
    return {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }


def stage_b(profile: StageBContractProfile = DEFAULT_PROFILE) -> dict:
    binding = profile_binding(profile)
    topic_counts = {
        topic: profile.frames
        for topic in (
            "/lidar_detection/vehicle_detections",
            "/lidar_detection/segmentation_latency_ms",
            "/lidar_detection/vehicle_detection_latency_ms",
            "/lidar_detection/vehicle_detection_total_latency_ms",
        )
    }
    return {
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
            "output_bag": STAGE_B_BAG,
            "windows": [
                {"index": index} for index in range(profile.windows)
            ],
            "topic_counts": topic_counts,
        },
        "result_manifest": {
            "schema_version": 1,
            "artifact_kind": "stage_b_canonical_result_manifest",
            "accepted": True,
            "result_bag": {
                "path": STAGE_B_BAG,
                "aggregate_sha256": binding["aggregate_sha256"],
            },
            "result_binding": copy.deepcopy(binding),
            "semantic_contract": {
                "accepted": True,
                "frame_count": profile.frames,
                "expected_frame_count": profile.frames,
                "expected_window_count": profile.windows,
                "expected_frames_per_window": (
                    profile.frames_per_window
                ),
                "semantic_stamp_sha256": binding[
                    "semantic_stamp_sha256"
                ],
                "windows": [
                    {"frame_count": profile.frames_per_window}
                    for _ in range(profile.windows)
                ],
                "topic_counts": topic_counts,
            },
        },
    }


def capture(profile: StageBContractProfile = DEFAULT_PROFILE) -> dict:
    binding = profile_binding(profile)
    counts = {
        topic: profile.frames
        for topic in (
            "/lidar_detection/vehicle_detections",
            "/lidar_detection/segmentation_latency_ms",
            "/lidar_detection/vehicle_detection_latency_ms",
            "/lidar_detection/vehicle_detection_total_latency_ms",
            *DEFAULT_OUTPUT_TOPICS,
        )
    }
    counts["/clock"] = profile.frames * 2
    return {
        "schema_version": 1,
        "artifact_kind": "stage_c_formal_replay_capture_manifest",
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_completed": True,
        "accepted_for_evaluation": True,
        "stage_c_accepted": False,
        "capture_role": "formal_evaluation",
        "output_bag": FORMAL_BAG,
        "runtime_binding": {
            "recorded_before_replay": True,
            "binary_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "source_manifest_sha256": "d" * 64,
            "source_file_count": 49,
            "compiled_source_manifest_sha256": "e" * 64,
            "compiled_source_file_count": 27,
            "binary_mtime_ns": 2,
            "latest_compiled_source_mtime_ns": 1,
            "binary_fresh_vs_compiled_source": True,
        },
        "input": {
            "result_binding": copy.deepcopy(binding),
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
            "semantic_stamp_sha256": binding["semantic_stamp_sha256"],
            "stage_b_temporal_contract": profile.temporal_contract,
            "output_topics": list(DEFAULT_OUTPUT_TOPICS),
        },
        "topic_counts": counts,
    }


def internal_invariance(
    profile: StageBContractProfile = DEFAULT_PROFILE,
    capture_value: dict | None = None,
) -> dict:
    capture_value = capture_value or capture(profile)
    runtime = capture_value["runtime_binding"]
    runtime_keys = (
        "git_head",
        "binary_sha256",
        "config_sha256",
        "source_manifest_sha256",
        "compiled_source_manifest_sha256",
    )
    return {
        "schema_version": 1,
        "artifact_kind": "stage_c_internal_track_invariance_audit",
        "stage": "C - Target Tracking",
        "contract_profile": profile.name,
        "topic": "/lidar_detection/tracked_vehicles_all",
        "topic_type": "sensor_msgs/msg/PointCloud2",
        "canonical_topic": "/lidar_detection/tracked_vehicles",
        "canonical_topic_type": "sensor_msgs/msg/PointCloud2",
        "expected_messages": profile.frames,
        "accepted": True,
        "failures": [],
        "comparison": {
            "baseline_messages": profile.frames,
            "candidate_messages": profile.frames,
            "baseline_payload_stream_sha256": "2" * 64,
            "candidate_payload_stream_sha256": "2" * 64,
            "mismatched_messages": 0,
            "mismatched_ordinals": [],
            "exact_serialized_payload_equality": True,
        },
        "canonical_comparison": {
            "baseline_messages": profile.frames,
            "candidate_messages": profile.frames,
            "baseline_payload_stream_sha256": "3" * 64,
            "candidate_payload_stream_sha256": "4" * 64,
            "mismatched_messages": 1,
            "mismatched_ordinals": [0],
            "exact_serialized_payload_equality": False,
        },
        "baseline": {
            "capture": {
                "path": "/fixture/baseline_capture.json",
                "size_bytes": 1,
                "sha256": "5" * 64,
            },
            "bag_identity": {"path": "/fixture/stage_c_baseline"},
            "runtime": {key: runtime.get(key) for key in runtime_keys},
        },
        "candidate": {
            "capture": {
                "path": "/fixture/formal_capture.json",
                "size_bytes": 1,
                "sha256": "6" * 64,
            },
            "bag_identity": {"path": capture_value["output_bag"]},
            "runtime": {key: runtime.get(key) for key in runtime_keys},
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


def evaluation(profile: StageBContractProfile = DEFAULT_PROFILE) -> dict:
    binding = profile_binding(profile)
    comparison_shortfalls = [
        "p95_position_error_m",
        "paired_tracking_p95_not_worse_than_raw",
        "p95_absolute_speed_error_mps",
        "tracking_probability",
    ]
    project_gates = {
        "status": "PROJECT_GATE_SHORTFALL",
        "checks": {name: {} for name in comparison_shortfalls},
        "stage_b_shortfalls": [],
        "stage_c_shortfalls": comparison_shortfalls,
        "shortfalls": [
            f"stage_c:{name}" for name in comparison_shortfalls
        ],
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
    return {
        "schema_version": 2,
        "artifact_kind": "stage_c_tracking_evaluation",
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "accepted": True,
        "evidence_status": "ROSBAG_EVALUATED",
        "failures": [],
        "result_binding": copy.deepcopy(binding),
        "input_evidence": {
            "evidence_kind": "rosbag",
            "source_bag": FORMAL_BAG,
        },
        "scan_sets": {
            "S_all": {"scans": profile.frames},
            "S_ref": {"scans": profile.s_ref},
            "S_meas": {"scans": profile.s_meas},
        },
        "paper_alignment": {
            "stage_b_temporal_contract": profile.temporal_contract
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
        "open_world": {
            "semantic_false_positive_probability": {
                "status": "NOT_OBSERVABLE",
                "value": None,
                "acceptance_gated": False,
            }
        },
        "figure_12": {"paired_selection": "S_pair only"},
        "association": {
            "association_is_geometric_proxy_not_semantic_proof": True
        },
        "acceptance": {
            "engineering_failures": [],
            "project_gate_shortfalls": comparison_shortfalls,
            "comparison_shortfalls": comparison_shortfalls,
            "comparison_shortfalls_scope": (
                "PROJECT_GATE_DEPRECATED_ALIAS"
            ),
            "metric_failures": [],
            "comparison_shortfalls_block_engineering": False,
        },
        "project_gates": project_gates,
        "paper_results": paper_results,
        "section_v": {
            "verdict": "NOT_OBSERVABLE",
            "reproduced": False,
            "project_gates": project_gates,
            "paper_results": paper_results,
        },
    }


def replay(profile: StageBContractProfile = DEFAULT_PROFILE) -> dict:
    binding = profile_binding(profile)
    return {
        "schema_version": 1,
        "artifact_kind": "stage_c_replay_time_audit",
        "accepted": True,
        "failures": [],
        "evidence_status": "ROSBAG_AUDITED",
        "result_binding": copy.deepcopy(binding),
        "inputs": {
            "formal": FORMAL_BAG,
            "slow": SLOW_BAG,
            "loop": LOOP_BAG,
        },
        "checks": {
            name: {"passed": True}
            for name in acceptance_module.REQUIRED_REPLAY_CHECKS
        },
        "formal": {
            "frame_count": profile.frames,
            "forward_gap_resets_final": profile.forward_gap_resets,
            "track_semantic_sequence_sha256": SEMANTIC_SHA256,
        },
        "slow": {
            "frame_count": profile.frames,
            "semantically_equal": True,
            "track_ids_equal": True,
            "full_track_payloads_equal": True,
            "track_semantics_equal": True,
            "track_semantic_sequence_sha256": SEMANTIC_SHA256,
        },
        "loop": {
            "frame_count": profile.frames * EXPECTED_LOOP_EPOCHS,
            "epoch_count": EXPECTED_LOOP_EPOCHS,
            "epoch_lengths": [profile.frames] * EXPECTED_LOOP_EPOCHS,
            "epoch_forward_gap_counts": [
                profile.forward_gap_resets
            ]
            * EXPECTED_LOOP_EPOCHS,
            "forward_gap_resets_final": (
                profile.forward_gap_resets * EXPECTED_LOOP_EPOCHS
            ),
            "backward_time_resets_final": EXPECTED_LOOP_EPOCHS - 1,
            "reset_counter_final": EXPECTED_LOOP_EPOCHS - 1,
            "epoch_reconfirmed": [True] * EXPECTED_LOOP_EPOCHS,
            "epoch_stamp_sha256": [
                binding["semantic_stamp_sha256"]
            ]
            * EXPECTED_LOOP_EPOCHS,
            "epoch_track_semantic_sequence_sha256": [
                SEMANTIC_SHA256
            ]
            * EXPECTED_LOOP_EPOCHS,
        },
    }


def make_tested_source(
    stage_b_value: dict,
    capture_value: dict,
    evaluation_value: dict,
    replay_value: dict | None,
    internal_invariance_value: dict | None = None,
) -> dict:
    if internal_invariance_value is None:
        profile = stage_b_contract_profile(
            str(evaluation_value["contract_profile"])
        )
        internal_invariance_value = internal_invariance(
            profile, capture_value
        )
    artifacts = {
        "stage_b_acceptance": {
            "canonical_json_sha256": canonical_json_sha256(stage_b_value)
        },
        "formal_capture": {
            "canonical_json_sha256": canonical_json_sha256(capture_value)
        },
        "evaluation": {
            "canonical_json_sha256": canonical_json_sha256(evaluation_value)
        },
        "slow_capture": {"canonical_json_sha256": "f" * 64},
        "loop_capture": {"canonical_json_sha256": "0" * 64},
        "internal_invariance": {
            "canonical_json_sha256": canonical_json_sha256(
                internal_invariance_value
            )
        },
    }
    if replay_value is not None:
        artifacts["replay_audit"] = {
            "canonical_json_sha256": canonical_json_sha256(replay_value)
        }
    else:
        artifacts["replay_audit"] = {"canonical_json_sha256": "1" * 64}
    return {
        "schema_version": TESTED_SOURCE_SCHEMA_VERSION,
        "artifact_kind": TESTED_SOURCE_ARTIFACT_KIND,
        "source": {
            "manifest_sha256": "d" * 64,
            "file_count": 49,
            "compiled_manifest_sha256": "e" * 64,
            "compiled_file_count": 27,
            "coverage_contract": {
                "all_cpp_headers_and_sources": True,
                "all_runtime_config_and_launch": True,
                "stage_c_scripts_and_tests": True,
                "build_and_package_contract": True,
            },
        },
        "runtime": {
            "installed_binary": {"sha256": "a" * 64},
            "installed_config": {"sha256": "b" * 64},
        },
        "artifacts": artifacts,
        "cross_bindings": {
            "all_capture_runtime_hashes_match": True,
            "all_capture_runtime_bindings_identical": True,
            "all_capture_output_bag_identities_match_live": True,
            "all_capture_content_contracts_verified": True,
            "stage_b_sealed_contract_verified": True,
            "all_capture_inputs_match_stage_b_acceptance": True,
            "replay_inputs_match_capture_bags": True,
            "evaluation_uses_formal_capture": True,
            "internal_invariance_candidate_matches_formal_capture": True,
            "internal_invariance_baseline_and_candidate_bags_match_live": (
                True
            ),
            "internal_invariance_runtime_matches_formal_capture": True,
        },
    }


def evidence(
    profile: StageBContractProfile = DEFAULT_PROFILE,
) -> tuple[dict, dict, dict, dict, dict, dict]:
    stage_b_value = stage_b(profile)
    capture_value = capture(profile)
    evaluation_value = evaluation(profile)
    replay_value = replay(profile)
    internal_invariance_value = internal_invariance(
        profile, capture_value
    )
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    return (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )


def test_legacy_stage_b_formal_replay_schema_is_rejected() -> None:
    stage_b_value = {
        "schema_version": 2,
        "report_kind": "stage_b_compact_acceptance_summary",
        "engineering_checkpoint_passed": True,
        "commit_allowed": True,
        "formal_replay": {
            "frames": 960,
            "windows": 8,
            "result_bag": copy.deepcopy(EXPECTED_BINDING),
        },
    }
    capture_value = capture()
    evaluation_value = evaluation()
    replay_value = replay()
    internal_invariance_value = internal_invariance(
        DEFAULT_PROFILE, capture_value
    )
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )
    assert "stage_b_stage" in report["blocking_failures"]
    assert "stage_b_capture_status" in report["blocking_failures"]
    assert "stage_b_result_manifest_status" in report["blocking_failures"]


def test_missing_replay_audit_is_honest_failure() -> None:
    stage_b_value = stage_b()
    capture_value = capture()
    evaluation_value = evaluation()
    internal_invariance_value = internal_invariance(
        DEFAULT_PROFILE, capture_value
    )
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        None,
        internal_invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        None,
        source_value,
        internal_invariance_value,
    )
    assert report["commit_allowed"] is False
    assert "replay_time_audit_missing" in report["blocking_failures"]
    assert report["section_v_verdict"] == "NOT_OBSERVABLE"


def test_project_gate_shortfalls_do_not_block_engineering_commit() -> None:
    values = evidence()
    report = assess(*values)
    assert report["engineering_checkpoint_passed"] is True
    assert report["commit_allowed"] is True
    assert report["contract_profile"] == DEFAULT_STAGE_B_CONTRACT
    assert report["result_binding"] == EXPECTED_BINDING
    assert report["project_gate_shortfalls"] == evaluation()["acceptance"][
        "project_gate_shortfalls"
    ]
    assert report["comparison_shortfalls"] == report[
        "project_gate_shortfalls"
    ]
    assert report["comparison_shortfalls_scope"] == (
        "PROJECT_GATE_DEPRECATED_ALIAS"
    )
    assert report["paper_results"]["overall_status"] == "NOT_OBSERVABLE"
    assert report["section_v_reproduced"] is False
    assert report["final_pipeline_acceptance_passed"] is False


def _assess_with_rebound_evaluation(
    values: tuple[dict, dict, dict, dict, dict, dict]
) -> dict:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = values
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    return assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )


def test_project_shortfall_cannot_be_promoted_to_paper_shortfall() -> None:
    values = evidence()
    evaluation_value = values[2]
    paper = evaluation_value["paper_results"]
    paper["overall_status"] = "COMPARISON_SHORTFALL"
    paper["paper_defined_shortfalls"] = ["tracking_probability"]
    evaluation_value["section_v"].update(
        {
            "verdict": "COMPARISON_SHORTFALL",
            "reproduced": False,
            "paper_results": paper,
        }
    )

    report = _assess_with_rebound_evaluation(values)

    assert report["commit_allowed"] is False
    assert "evaluation_paper_aggregate_mismatch" in report[
        "blocking_failures"
    ]


def test_missing_paper_figure_fails_closed() -> None:
    values = evidence()
    evaluation_value = values[2]
    evaluation_value["paper_results"]["figures"].pop("figure_9")
    evaluation_value["section_v"]["paper_results"] = evaluation_value[
        "paper_results"
    ]

    report = _assess_with_rebound_evaluation(values)

    assert report["commit_allowed"] is False
    assert "evaluation_paper_figure_coverage" in report[
        "blocking_failures"
    ]


def test_missing_paper_evidence_cannot_claim_pass() -> None:
    values = evidence()
    evaluation_value = values[2]
    paper = evaluation_value["paper_results"]
    paper["overall_status"] = "PASS"
    evaluation_value["section_v"].update(
        {"verdict": "PASS", "reproduced": True, "paper_results": paper}
    )

    report = _assess_with_rebound_evaluation(values)

    assert report["commit_allowed"] is False
    assert "evaluation_paper_aggregate_mismatch" in report[
        "blocking_failures"
    ]


def test_explicit_nondefault_contract_drives_all_profile_checks() -> None:
    profile = stage_b_contract_profile("safe-sealed5-v1")

    report = assess(*evidence(profile), contract_name=profile.name)

    assert report["engineering_checkpoint_passed"] is True
    assert report["commit_allowed"] is True
    assert report["contract_profile"] == profile.name
    assert report["result_binding"] == profile_binding(profile)
    assert report["formal_capture"] == {
        "bag": FORMAL_BAG,
        "frames": profile.frames,
        "windows": profile.windows,
        "frames_per_window": profile.frames_per_window,
        "forward_gap_resets": profile.forward_gap_resets,
    }


def test_capture_and_evaluation_profile_bindings_fail_closed() -> None:
    profile = stage_b_contract_profile("safe-sealed5-v1")
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = evidence(profile)
    capture_value.pop("contract_profile")
    evaluation_value["contract_profile"] = DEFAULT_STAGE_B_CONTRACT
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )

    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
        contract_name=profile.name,
    )

    assert report["commit_allowed"] is False
    assert "capture_contract_profile" in report["blocking_failures"]
    assert "evaluation_contract_profile" in report["blocking_failures"]


def test_development_contract_cannot_self_promote_to_formal_pass() -> None:
    profile = stage_b_contract_profile(
        "laguna-jul26-run2-range100-dev-v1"
    )

    report = assess(*evidence(profile), contract_name=profile.name)

    assert report["development_only"] is True
    assert report["formal_acceptance_eligible"] is False
    assert report["commit_allowed"] is False
    assert "contract_profile_not_formal_acceptance_eligible" in report[
        "blocking_failures"
    ]


def test_engineering_failure_blocks_commit_but_is_not_comparison() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = evidence()
    evaluation_value["accepted"] = False
    evaluation_value["acceptance"]["engineering_failures"] = [
        "tracking_latency_p95_ms"
    ]
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )
    assert "engineering:tracking_latency_p95_ms" in report[
        "blocking_failures"
    ]
    assert report["commit_allowed"] is False
    assert "tracking_latency_p95_ms" not in report[
        "project_gate_shortfalls"
    ]


def test_canonical_hidden_gap_reappearance_blocks_commit() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = evidence()
    evaluation_value["canonical_output_continuity"].update(
        {
            "reappearances_after_hidden_gap": 1,
            "uids_with_reappearance": ["2:10"],
        }
    )
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )

    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )

    assert report["commit_allowed"] is False
    assert "canonical_output_continuity" in report["blocking_failures"]


def test_fixture_claim_can_never_pass() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = evidence()
    evaluation_value["evidence_status"] = "FIXTURE_ONLY"
    replay_value["evidence_status"] = "FIXTURE_ONLY"
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )
    assert "evaluation_real_rosbag_missing" in report["blocking_failures"]
    assert "replay_time_real_rosbag_missing" in report["blocking_failures"]


def test_numeric_open_world_false_positive_claim_is_rejected() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = evidence()
    semantic = evaluation_value["open_world"][
        "semantic_false_positive_probability"
    ]
    semantic.update({"status": "OBSERVED", "value": 0.0})
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )
    assert "open_world_semantic_false_positive_contract" in (
        report["blocking_failures"]
    )


def test_truncated_loop_report_is_rejected_even_if_accepted() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        internal_invariance_value,
    ) = evidence()
    replay_value["loop"]["frame_count"] = (
        EXPECTED_FRAMES * EXPECTED_LOOP_EPOCHS - 43
    )
    replay_value["loop"]["epoch_lengths"] = [
        EXPECTED_FRAMES - 43,
        *([EXPECTED_FRAMES] * (EXPECTED_LOOP_EPOCHS - 1)),
    ]
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        internal_invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        internal_invariance_value,
    )
    assert "replay_time_loop_exact_four_epochs" in (
        report["blocking_failures"]
    )


def test_tested_source_live_failure_blocks_commit() -> None:
    values = evidence()
    report = assess(
        *values,
        tested_source_live_failures=["capture_contract:tampered"],
    )
    assert (
        "tested_source_live:capture_contract:tampered"
        in report["blocking_failures"]
    )


def test_internal_invariance_is_required_for_commit() -> None:
    values = evidence()
    report = assess(*values[:5])
    assert report["commit_allowed"] is False
    assert "internal_invariance_missing" in report["blocking_failures"]


def test_internal_invariance_rejection_blocks_commit() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        invariance_value,
    ) = evidence()
    invariance_value["accepted"] = False
    invariance_value["failures"] = ["serialized_payload_equality"]
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        invariance_value,
    )
    assert report["commit_allowed"] is False
    assert "internal_invariance_status_or_contract" in report[
        "blocking_failures"
    ]


def test_internal_invariance_noop_and_candidate_mismatch_fail_closed() -> None:
    (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        _,
        invariance_value,
    ) = evidence()
    baseline_digest = invariance_value["canonical_comparison"][
        "baseline_payload_stream_sha256"
    ]
    invariance_value["canonical_comparison"].update(
        {
            "candidate_payload_stream_sha256": baseline_digest,
            "mismatched_messages": 0,
            "mismatched_ordinals": [],
            "exact_serialized_payload_equality": True,
        }
    )
    invariance_value["candidate"]["bag_identity"]["path"] = (
        "/fixture/not_formal"
    )
    invariance_value["candidate"]["runtime"]["binary_sha256"] = "9" * 64
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        invariance_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
        invariance_value,
    )
    assert report["commit_allowed"] is False
    assert "internal_invariance_canonical_comparison" in report[
        "blocking_failures"
    ]
    assert "internal_invariance_candidate_bag" in report[
        "blocking_failures"
    ]
    assert "internal_invariance_candidate_runtime" in report[
        "blocking_failures"
    ]


def test_tested_source_binds_the_exact_internal_invariance_json() -> None:
    values = list(evidence())
    invariance_value = copy.deepcopy(values[5])
    invariance_value["claim_boundary"]["ground_truth_used"] = True
    report = assess(*values[:5], invariance_value)
    assert report["commit_allowed"] is False
    assert "tested_source_artifact:internal_invariance" in report[
        "blocking_failures"
    ]
    assert "internal_invariance_claim_boundary" in report[
        "blocking_failures"
    ]


def test_cli_explicit_contract_accepts_matching_nondefault_profile(
    tmp_path: Path,
    monkeypatch,
) -> None:
    profile = stage_b_contract_profile("safe-sealed5-v1")
    values = evidence(profile)
    paths = {}
    for label, value in zip(
        (
            "stage_b",
            "capture",
            "evaluation",
            "replay",
            "source",
            "internal_invariance",
        ),
        values,
        strict=True,
    ):
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        paths[label] = path
    monkeypatch.setattr(
        acceptance_module, "verify_manifest", lambda *args, **kwargs: []
    )
    output = tmp_path / "acceptance.json"

    code = main(
        [
            "--repository",
            str(ROOT),
            "--contract",
            profile.name,
            "--stage-b-acceptance",
            str(paths["stage_b"]),
            "--capture-manifest",
            str(paths["capture"]),
            "--evaluation",
            str(paths["evaluation"]),
            "--replay-time-audit",
            str(paths["replay"]),
            "--internal-invariance",
            str(paths["internal_invariance"]),
            "--tested-source",
            str(paths["source"]),
            "--output",
            str(output),
        ]
    )

    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["commit_allowed"] is True
    assert report["contract_profile"] == profile.name
    assert report["result_binding"] == profile_binding(profile)


def test_cli_writes_fail_report_without_ignored_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    stage_b_value = stage_b()
    capture_value = capture()
    evaluation_value = evaluation()
    internal_invariance_value = internal_invariance(
        DEFAULT_PROFILE, capture_value
    )
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        None,
        internal_invariance_value,
    )
    paths = {}
    for label, value in {
        "stage_b": stage_b_value,
        "capture": capture_value,
        "evaluation": evaluation_value,
        "internal_invariance": internal_invariance_value,
        "source": source_value,
    }.items():
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        paths[label] = path
    monkeypatch.setattr(
        acceptance_module, "verify_manifest", lambda *args, **kwargs: []
    )
    output = tmp_path / "acceptance.json"
    code = main(
        [
            "--repository",
            str(ROOT),
            "--stage-b-acceptance",
            str(paths["stage_b"]),
            "--capture-manifest",
            str(paths["capture"]),
            "--evaluation",
            str(paths["evaluation"]),
            "--internal-invariance",
            str(paths["internal_invariance"]),
            "--tested-source",
            str(paths["source"]),
            "--output",
            str(output),
        ]
    )
    assert code == 2
    assert json.loads(output.read_text(encoding="utf-8"))[
        "commit_allowed"
    ] is False
