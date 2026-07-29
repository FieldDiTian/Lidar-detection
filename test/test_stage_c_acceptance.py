from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import assess_stage_c_acceptance as acceptance_module
from assess_stage_c_acceptance import EXPECTED_BINDING, assess, main
from generate_stage_c_tested_source import (
    ARTIFACT_KIND as TESTED_SOURCE_ARTIFACT_KIND,
    SCHEMA_VERSION as TESTED_SOURCE_SCHEMA_VERSION,
    canonical_json_sha256,
)
from run_stage_c_windows import DEFAULT_OUTPUT_TOPICS


FORMAL_BAG = "/fixture/stage_c_formal"
SLOW_BAG = "/fixture/stage_c_slow"
LOOP_BAG = "/fixture/stage_c_loop"
SEMANTIC_SHA256 = "c" * 64


def stage_b() -> dict:
    return {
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


def capture() -> dict:
    counts = {
        topic: 960
        for topic in (
            "/lidar_detection/vehicle_detections",
            "/lidar_detection/segmentation_latency_ms",
            "/lidar_detection/vehicle_detection_latency_ms",
            "/lidar_detection/vehicle_detection_total_latency_ms",
            *DEFAULT_OUTPUT_TOPICS,
        )
    }
    counts["/clock"] = 1920
    return {
        "schema_version": 1,
        "artifact_kind": "stage_c_formal_replay_capture_manifest",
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
        "input": {"result_binding": copy.deepcopy(EXPECTED_BINDING)},
        "expected": {
            "frames": 960,
            "forward_gap_resets": 7,
            "semantic_stamp_sha256": EXPECTED_BINDING[
                "semantic_stamp_sha256"
            ],
            "output_topics": list(DEFAULT_OUTPUT_TOPICS),
        },
        "topic_counts": counts,
    }


def evaluation() -> dict:
    comparison_shortfalls = [
        "p95_position_error_m",
        "paired_tracking_p95_not_worse_than_raw",
        "p95_absolute_speed_error_mps",
    ]
    return {
        "schema_version": 1,
        "artifact_kind": "stage_c_tracking_evaluation",
        "accepted": True,
        "evidence_status": "ROSBAG_EVALUATED",
        "failures": [],
        "result_binding": copy.deepcopy(EXPECTED_BINDING),
        "input_evidence": {
            "evidence_kind": "rosbag",
            "source_bag": FORMAL_BAG,
        },
        "scan_sets": {
            "S_all": {"scans": 960},
            "S_ref": {"scans": 808},
            "S_meas": {"scans": 379},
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
            "comparison_shortfalls": comparison_shortfalls,
            "metric_failures": [],
            "comparison_shortfalls_block_engineering": False,
        },
        "section_v": {"verdict": "COMPARISON_SHORTFALL"},
    }


def replay() -> dict:
    return {
        "schema_version": 1,
        "artifact_kind": "stage_c_replay_time_audit",
        "accepted": True,
        "failures": [],
        "evidence_status": "ROSBAG_AUDITED",
        "result_binding": copy.deepcopy(EXPECTED_BINDING),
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
            "frame_count": 960,
            "forward_gap_resets_final": 7,
            "track_semantic_sequence_sha256": SEMANTIC_SHA256,
        },
        "slow": {
            "frame_count": 960,
            "semantically_equal": True,
            "track_ids_equal": True,
            "full_track_payloads_equal": True,
            "track_semantics_equal": True,
            "track_semantic_sequence_sha256": SEMANTIC_SHA256,
        },
        "loop": {
            "frame_count": 3840,
            "epoch_count": 4,
            "epoch_lengths": [960] * 4,
            "reset_counter_final": 3,
            "epoch_reconfirmed": [True] * 4,
            "epoch_stamp_sha256": [
                EXPECTED_BINDING["semantic_stamp_sha256"]
            ]
            * 4,
            "epoch_track_semantic_sequence_sha256": [
                SEMANTIC_SHA256
            ]
            * 4,
        },
    }


def make_tested_source(
    stage_b_value: dict,
    capture_value: dict,
    evaluation_value: dict,
    replay_value: dict | None,
) -> dict:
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
            "replay_inputs_match_capture_bags": True,
            "evaluation_uses_formal_capture": True,
        },
    }


def evidence() -> tuple[dict, dict, dict, dict, dict]:
    stage_b_value = stage_b()
    capture_value = capture()
    evaluation_value = evaluation()
    replay_value = replay()
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
    )
    return (
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
    )


def test_missing_replay_audit_is_honest_failure() -> None:
    stage_b_value = stage_b()
    capture_value = capture()
    evaluation_value = evaluation()
    source_value = make_tested_source(
        stage_b_value, capture_value, evaluation_value, None
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        None,
        source_value,
    )
    assert report["commit_allowed"] is False
    assert "replay_time_audit_missing" in report["blocking_failures"]
    assert report["section_v_verdict"] == "COMPARISON_SHORTFALL"


def test_comparison_shortfalls_do_not_block_engineering_commit() -> None:
    values = evidence()
    report = assess(*values)
    assert report["engineering_checkpoint_passed"] is True
    assert report["commit_allowed"] is True
    assert report["comparison_shortfalls"] == evaluation()["acceptance"][
        "comparison_shortfalls"
    ]
    assert report["section_v_reproduced"] is False
    assert report["final_pipeline_acceptance_passed"] is False


def test_engineering_failure_blocks_commit_but_is_not_comparison() -> None:
    stage_b_value, capture_value, evaluation_value, replay_value, _ = evidence()
    evaluation_value["accepted"] = False
    evaluation_value["acceptance"]["engineering_failures"] = [
        "tracking_probability"
    ]
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
    )
    assert "engineering:tracking_probability" in report["blocking_failures"]
    assert report["commit_allowed"] is False
    assert "tracking_probability" not in report["comparison_shortfalls"]


def test_fixture_claim_can_never_pass() -> None:
    stage_b_value, capture_value, evaluation_value, replay_value, _ = evidence()
    evaluation_value["evidence_status"] = "FIXTURE_ONLY"
    replay_value["evidence_status"] = "FIXTURE_ONLY"
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
    )
    assert "evaluation_real_rosbag_missing" in report["blocking_failures"]
    assert "replay_time_real_rosbag_missing" in report["blocking_failures"]


def test_numeric_open_world_false_positive_claim_is_rejected() -> None:
    stage_b_value, capture_value, evaluation_value, replay_value, _ = evidence()
    semantic = evaluation_value["open_world"][
        "semantic_false_positive_probability"
    ]
    semantic.update({"status": "OBSERVED", "value": 0.0})
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
    )
    assert "open_world_semantic_false_positive_contract" in (
        report["blocking_failures"]
    )


def test_truncated_loop_report_is_rejected_even_if_accepted() -> None:
    stage_b_value, capture_value, evaluation_value, replay_value, _ = evidence()
    replay_value["loop"]["frame_count"] = 3797
    replay_value["loop"]["epoch_lengths"] = [917, 960, 960, 960]
    source_value = make_tested_source(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
    )
    report = assess(
        stage_b_value,
        capture_value,
        evaluation_value,
        replay_value,
        source_value,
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


def test_cli_writes_fail_report_without_ignored_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    stage_b_value = stage_b()
    capture_value = capture()
    evaluation_value = evaluation()
    source_value = make_tested_source(
        stage_b_value, capture_value, evaluation_value, None
    )
    paths = {}
    for label, value in {
        "stage_b": stage_b_value,
        "capture": capture_value,
        "evaluation": evaluation_value,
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
