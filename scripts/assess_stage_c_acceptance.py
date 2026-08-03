#!/usr/bin/env python3
"""Combine Stage-C capture, metric, and replay-time evidence fail-closed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from generate_stage_c_tested_source import (
    ARTIFACT_KIND as TESTED_SOURCE_ARTIFACT_KIND,
    REQUIRED_ARTIFACT_LABELS,
    SCHEMA_VERSION as TESTED_SOURCE_SCHEMA_VERSION,
    ManifestError,
    canonical_json_sha256,
    verify_manifest,
)
from run_stage_c_windows import (
    CAPTURE_ROLE_REPETITIONS,
    DEFAULT_STAGE_B_CONTRACT,
    DEFAULT_OUTPUT_TOPICS,
    STAGE_B_CONTRACT_PROFILES,
    ContractError,
    StageBContractProfile,
    stage_b_contract_profile,
)


SCHEMA_VERSION = 3
REPORT_KIND = "stage_c_compact_acceptance_summary"
PAPER_OVERALL_STATUSES = frozenset(
    {"PASS", "COMPARISON_SHORTFALL", "NOT_OBSERVABLE", "NOT_RUN"}
)
PAPER_FIGURE_KEYS = frozenset(
    {"figure_9", "figure_10", "figure_11", "figure_12", "latency"}
)
# Backward-compatible public alias for callers that build the legacy default
# fixtures. Acceptance checks below always use the explicitly resolved profile.
_DEFAULT_PROFILE = stage_b_contract_profile(DEFAULT_STAGE_B_CONTRACT)
EXPECTED_BINDING = {
    "aggregate_sha256": _DEFAULT_PROFILE.aggregate_sha256,
    "semantic_stamp_sha256": _DEFAULT_PROFILE.semantic_stamp_sha256,
}
EXPECTED_LOOP_EPOCHS = CAPTURE_ROLE_REPETITIONS[
    "replay_time_loop_audit"
]
REQUIRED_REPLAY_CHECKS = frozenset(
    {
        "formal_frame_count",
        "formal_semantic_stamp_sha256",
        "formal_forward_gap_count",
        "formal_forward_reset_counter",
        "formal_backward_reset_counter",
        "formal_input_valid_output_accounting",
        "formal_reset_reasons",
        "formal_reset_epochs",
        "formal_reset_cleanup",
        "formal_runtime_errors",
        "slow_frame_count",
        "slow_semantic_stamps_equal_formal",
        "slow_track_ids_equal_formal",
        "slow_full_track_payloads_equal_formal",
        "slow_epoch_normalized_semantics_equal_formal",
        "slow_runtime_errors",
        "slow_forward_reset_counter",
        "slow_backward_reset_counter",
        "loop_frame_count",
        "loop_frame_backward_jumps",
        "loop_clock_backward_jumps",
        "loop_epoch_count",
        "loop_epoch_lengths",
        "loop_each_epoch_forward_gap_count",
        "loop_each_epoch_formal_stamps",
        "loop_each_epoch_track_semantics_equal_formal",
        "loop_reset_counter_matches_frames",
        "loop_backward_reset_reasons",
        "loop_forward_reset_counter",
        "loop_reset_cleanup",
        "loop_all_epochs_reconfirmed",
        "loop_runtime_errors",
        "loop_final_active_matches_output",
        "real_rosbag_evidence",
    }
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


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _binding(value: Any, label: str) -> dict[str, Any]:
    mapping = _mapping(value, label)
    return {
        "aggregate_sha256": mapping.get("aggregate_sha256"),
        "semantic_stamp_sha256": mapping.get("semantic_stamp_sha256"),
    }


def _profile_binding(profile: StageBContractProfile) -> dict[str, str]:
    return {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }


def _profile_scan_sets(profile: StageBContractProfile) -> dict[str, int]:
    return {
        "S_all": profile.frames,
        "S_ref": profile.s_ref,
        "S_meas": profile.s_meas,
    }


def _check_profile_scope(
    artifact: Mapping[str, Any],
    *,
    label: str,
    profile: StageBContractProfile,
) -> list[str]:
    failures: list[str] = []
    if artifact.get("contract_profile") != profile.name:
        failures.append(f"{label}_contract_profile")
    if (
        artifact.get("development_only") is not profile.development_only
        or artifact.get("formal_acceptance_eligible")
        is not (not profile.development_only)
    ):
        failures.append(f"{label}_contract_scope")
    return failures


def _check_stage_b(
    stage_b: Mapping[str, Any], profile: StageBContractProfile
) -> list[str]:
    failures: list[str] = []
    expected_binding = _profile_binding(profile)
    if stage_b.get("schema_version") != 2:
        failures.append("stage_b_schema")
    if stage_b.get("stage") != "B - Vehicle Detection and Pose Estimation":
        failures.append("stage_b_stage")
    if stage_b.get("engineering_checkpoint_passed") is not True:
        failures.append("stage_b_engineering_checkpoint")
    if stage_b.get("commit_allowed") is not True:
        failures.append("stage_b_commit")
    if stage_b.get("artifact_kind") == "stage_b_stage_c_profile_handoff":
        if (
            stage_b.get("contract_profile") != profile.name
            or stage_b.get("development_only") is not False
            or stage_b.get("formal_acceptance_eligible") is not True
            or stage_b.get("result_binding") != expected_binding
        ):
            failures.append("stage_b_profile_handoff")
        if _mapping(
            stage_b.get("raw_observable_engineering") or {},
            "stage_b.raw_observable_engineering",
        ).get("passed") is not True:
            failures.append("stage_b_raw_observable_engineering")

    capture = _mapping(
        stage_b.get("capture_report") or {}, "stage_b.capture_report"
    )
    if (
        capture.get("schema_version") != 1
        or capture.get("artifact_kind")
        != "stage_b_window_replay_capture_report"
        or capture.get("accepted") is not True
        or capture.get("capture_completed") is not True
        or capture.get("execution_status") != "CAPTURE_COMPLETE"
    ):
        failures.append("stage_b_capture_status")
    capture_windows = capture.get("windows")
    if (
        not isinstance(capture_windows, list)
        or len(capture_windows) != profile.windows
    ):
        failures.append("stage_b_capture_windows")

    result_manifest = _mapping(
        stage_b.get("result_manifest") or {},
        "stage_b.result_manifest",
    )
    if (
        result_manifest.get("schema_version") != 1
        or result_manifest.get("artifact_kind")
        != "stage_b_canonical_result_manifest"
        or result_manifest.get("accepted") is not True
    ):
        failures.append("stage_b_result_manifest_status")
    if _binding(
        result_manifest.get("result_binding") or {},
        "stage_b.result_binding",
    ) != expected_binding:
        failures.append("stage_b_result_binding")

    result_bag = _mapping(
        result_manifest.get("result_bag") or {},
        "stage_b.result_bag",
    )
    if (
        result_bag.get("aggregate_sha256") != profile.aggregate_sha256
        or not str(result_bag.get("path", ""))
    ):
        failures.append("stage_b_result_bag_identity")
    if Path(str(capture.get("output_bag", ""))).resolve() != Path(
        str(result_bag.get("path", ""))
    ).resolve():
        failures.append("stage_b_capture_result_bag_binding")

    semantic = _mapping(
        result_manifest.get("semantic_contract") or {},
        "stage_b.semantic_contract",
    )
    expected_semantic = {
        "accepted": True,
        "frame_count": profile.frames,
        "expected_frame_count": profile.frames,
        "expected_window_count": profile.windows,
        "expected_frames_per_window": profile.frames_per_window,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    if any(
        semantic.get(key) != expected
        for key, expected in expected_semantic.items()
    ):
        failures.append("stage_b_semantic_contract")
    semantic_windows = semantic.get("windows")
    if (
        not isinstance(semantic_windows, list)
        or len(semantic_windows) != profile.windows
        or any(
            not isinstance(window, Mapping)
            or window.get("frame_count") != profile.frames_per_window
            for window in semantic_windows
        )
    ):
        failures.append("stage_b_semantic_windows")
    for label, counts_value in (
        ("capture", capture.get("topic_counts")),
        ("manifest", semantic.get("topic_counts")),
    ):
        counts = _mapping(counts_value or {}, f"stage_b.{label}.counts")
        if any(
            counts.get(topic) != profile.frames
            for topic in (
                "/lidar_detection/vehicle_detections",
                "/lidar_detection/segmentation_latency_ms",
                "/lidar_detection/vehicle_detection_latency_ms",
                "/lidar_detection/vehicle_detection_total_latency_ms",
            )
        ):
            failures.append(f"stage_b_{label}_topic_accounting")
    return failures


def _check_capture(
    capture: Mapping[str, Any], profile: StageBContractProfile
) -> list[str]:
    failures = _check_profile_scope(
        capture, label="capture", profile=profile
    )
    expected_binding = _profile_binding(profile)
    if capture.get("schema_version") != 1:
        failures.append("capture_schema")
    if capture.get("artifact_kind") != (
        "stage_c_formal_replay_capture_manifest"
    ):
        failures.append("capture_artifact_kind")
    if (
        capture.get("execution_status") != "CAPTURE_COMPLETE"
        or capture.get("capture_completed") is not True
        or capture.get("accepted_for_evaluation") is not True
    ):
        failures.append("capture_not_complete")
    # A capture is deliberately never itself a Stage-C acceptance.
    if capture.get("stage_c_accepted") is not False:
        failures.append("capture_claims_stage_c_acceptance")
    if not str(capture.get("output_bag", "")):
        failures.append("capture_output_bag_missing")
    runtime = _mapping(
        capture.get("runtime_binding") or {}, "capture.runtime_binding"
    )
    if not (
        runtime.get("recorded_before_replay") is True
        and isinstance(runtime.get("binary_sha256"), str)
        and len(runtime["binary_sha256"]) == 64
        and isinstance(runtime.get("config_sha256"), str)
        and len(runtime["config_sha256"]) == 64
    ):
        failures.append("capture_runtime_binding")
    input_value = _mapping(capture.get("input") or {}, "capture.input")
    if (
        _binding(input_value.get("result_binding"), "capture binding")
        != expected_binding
    ):
        failures.append("capture_result_binding")
    if input_value.get("temporal_contract") != profile.temporal_contract:
        failures.append("capture_temporal_contract")
    expected = _mapping(capture.get("expected") or {}, "capture.expected")
    if (
        int(expected.get("frames", -1)) != profile.frames
        or int(expected.get("windows", -1)) != profile.windows
        or int(expected.get("frames_per_window", -1))
        != profile.frames_per_window
        or int(expected.get("forward_gap_resets", -1))
        != profile.forward_gap_resets
        or expected.get("semantic_stamp_sha256")
        != profile.semantic_stamp_sha256
        or expected.get("stage_b_temporal_contract")
        != profile.temporal_contract
        or tuple(expected.get("output_topics") or ())
        != DEFAULT_OUTPUT_TOPICS
    ):
        failures.append("capture_expected_contract")
    counts = _mapping(capture.get("topic_counts") or {}, "topic_counts")
    required = (
        "/lidar_detection/vehicle_detections",
        "/lidar_detection/segmentation_latency_ms",
        "/lidar_detection/vehicle_detection_latency_ms",
        "/lidar_detection/vehicle_detection_total_latency_ms",
        *DEFAULT_OUTPUT_TOPICS,
    )
    if any(
        int(counts.get(topic, -1)) != profile.frames
        for topic in required
    ):
        failures.append("capture_topic_accounting")
    if int(counts.get("/clock", 0)) <= 0:
        failures.append("capture_clock_missing")
    if capture.get("frozen_sets") != _profile_scan_sets(profile):
        failures.append("capture_frozen_scan_sets")
    return failures


def _expected_paper_overall_status(
    paper_results: Mapping[str, Any],
) -> str:
    """Recompute the Section-V aggregate without project-gate leakage."""

    figures = _mapping(
        paper_results.get("figures") or {}, "paper_results.figures"
    )
    missing_statuses = {
        "NOT_RUN",
        "NOT_REPRODUCED",
        "NOT_FULLY_OBSERVABLE",
        "NOT_OBSERVABLE",
        "NOT_EVALUATED",
    }
    statuses = {
        str(_mapping(figures.get(name) or {}, name).get("status", ""))
        for name in PAPER_FIGURE_KEYS
    }
    if statuses & missing_statuses:
        return "NOT_OBSERVABLE"
    paper_shortfalls = paper_results.get("paper_defined_shortfalls")
    if (
        "COMPARISON_SHORTFALL" in statuses
        or isinstance(paper_shortfalls, list)
        and paper_shortfalls
    ):
        return "COMPARISON_SHORTFALL"
    return "PASS"


def _check_evaluation(
    evaluation: Mapping[str, Any], profile: StageBContractProfile
) -> list[str]:
    failures = _check_profile_scope(
        evaluation, label="evaluation", profile=profile
    )
    expected_binding = _profile_binding(profile)
    if (
        evaluation.get("schema_version") != 2
        or evaluation.get("artifact_kind") != "stage_c_tracking_evaluation"
    ):
        failures.append("evaluation_schema_or_kind")
    if evaluation.get("evidence_status") != "ROSBAG_EVALUATED":
        failures.append("evaluation_real_rosbag_missing")
    if _binding(
        evaluation.get("result_binding"), "evaluation binding"
    ) != expected_binding:
        failures.append("evaluation_result_binding")
    scan_sets = _mapping(evaluation.get("scan_sets") or {}, "scan_sets")
    observed_sets = {
        name: int(_mapping(scan_sets.get(name) or {}, name).get("scans", -1))
        for name in ("S_all", "S_ref", "S_meas")
    }
    if observed_sets != _profile_scan_sets(profile):
        failures.append("evaluation_scan_sets")
    paper_alignment = _mapping(
        evaluation.get("paper_alignment") or {}, "paper_alignment"
    )
    if (
        paper_alignment.get("stage_b_temporal_contract")
        != profile.temporal_contract
    ):
        failures.append("evaluation_temporal_contract")
    semantic = _mapping(
        _mapping(evaluation.get("open_world") or {}, "open_world").get(
            "semantic_false_positive_probability"
        )
        or {},
        "semantic false positive",
    )
    if not (
        semantic.get("status") == "NOT_OBSERVABLE"
        and semantic.get("value") is None
        and semantic.get("acceptance_gated") is False
    ):
        failures.append("open_world_semantic_false_positive_contract")
    figure_12 = _mapping(evaluation.get("figure_12") or {}, "figure_12")
    if figure_12.get("paired_selection") != "S_pair only":
        failures.append("figure_12_pairing")
    association = _mapping(
        evaluation.get("association") or {}, "association"
    )
    if association.get(
        "association_is_geometric_proxy_not_semantic_proof"
    ) is not True:
        failures.append("geometric_proxy_disclaimer")
    stability = _mapping(
        evaluation.get("canonical_output_stability") or {},
        "canonical_output_stability",
    )
    if not (
        stability.get("acceptance_gated") is True
        and stability.get("ground_truth_used") is False
        and stability.get("maximum_allowed_consecutive_misses") == 7
        and isinstance(stability.get("maximum_consecutive_misses"), int)
        and not isinstance(stability.get("maximum_consecutive_misses"), bool)
        and 0 <= stability["maximum_consecutive_misses"] <= 7
        and stability.get("frames_over_coasting_limit") == 0
        and stability.get("internal_track_lifecycle_evidence")
        == "REQUIRES_SEPARATE_BASELINE_INVARIANCE_AUDIT"
        and "internal_track_lifecycle_unchanged" not in stability
        and stability.get("target_count_cap_used") is False
    ):
        failures.append("canonical_output_stability")
    continuity = _mapping(
        evaluation.get("canonical_output_continuity") or {},
        "canonical_output_continuity",
    )
    if not (
        continuity.get("acceptance_gated") is True
        and continuity.get("ground_truth_used") is False
        and continuity.get("reappearances_after_hidden_gap") == 0
        and continuity.get(
            "maximum_allowed_reappearances_after_hidden_gap"
        )
        == 0
        and continuity.get("uids_with_reappearance") == []
        and continuity.get("target_count_cap_used") is False
    ):
        failures.append("canonical_output_continuity")
    acceptance = _mapping(
        evaluation.get("acceptance") or {}, "evaluation.acceptance"
    )
    if not isinstance(acceptance.get("engineering_failures"), list):
        failures.append("evaluation_engineering_failures_missing")
    project_shortfalls = acceptance.get("project_gate_shortfalls")
    if not isinstance(project_shortfalls, list):
        failures.append("evaluation_project_gate_shortfalls_missing")
        project_shortfalls = []
    if (
        acceptance.get("comparison_shortfalls") != project_shortfalls
        or acceptance.get("comparison_shortfalls_scope")
        != "PROJECT_GATE_DEPRECATED_ALIAS"
    ):
        failures.append("evaluation_legacy_project_alias")
    if acceptance.get("comparison_shortfalls_block_engineering") is not False:
        failures.append("evaluation_acceptance_partition")
    project_gates = _mapping(
        evaluation.get("project_gates") or {}, "project_gates"
    )
    if not (
        isinstance(project_gates.get("checks"), Mapping)
        and isinstance(project_gates.get("shortfalls"), list)
        and isinstance(project_gates.get("stage_b_shortfalls"), list)
        and project_gates.get("stage_c_shortfalls") == project_shortfalls
        and project_gates.get("shortfalls")
        == [
            *(
                f"stage_b:{value}"
                for value in project_gates.get("stage_b_shortfalls", [])
            ),
            *(f"stage_c:{value}" for value in project_shortfalls),
        ]
        and project_gates.get("blocks_engineering") is False
        and project_gates.get("blocks_paper_results") is False
        and project_gates.get("status")
        == (
            "PROJECT_GATE_SHORTFALL"
            if project_gates.get("shortfalls")
            else "PROJECT_GATE_PASS"
        )
    ):
        failures.append("evaluation_project_gate_contract")
    paper_results = _mapping(
        evaluation.get("paper_results") or {}, "paper_results"
    )
    figures = _mapping(
        paper_results.get("figures") or {}, "paper_results.figures"
    )
    if set(figures) != PAPER_FIGURE_KEYS:
        failures.append("evaluation_paper_figure_coverage")
    else:
        allowed_figure_statuses = {
            "figure_9": {
                "PASS",
                "COMPARISON_SHORTFALL",
                "NOT_REPRODUCED",
                "NOT_RUN",
            },
            "figure_10": {
                "PASS",
                "COMPARISON_SHORTFALL",
                "NOT_FULLY_OBSERVABLE",
                "NOT_RUN",
            },
            "figure_11": {
                "PASS",
                "COMPARISON_SHORTFALL",
                "NOT_OBSERVABLE",
                "NOT_RUN",
            },
            "figure_12": {
                "MEASURED_NO_NUMERIC_PAPER_GATE",
                "NOT_OBSERVABLE",
                "NOT_RUN",
            },
            "latency": {
                "BELOW_REPORTED_APPROXIMATE_MEAN",
                "EQUAL_TO_REPORTED_APPROXIMATE_MEAN",
                "ABOVE_REPORTED_APPROXIMATE_MEAN",
                "NOT_OBSERVABLE",
                "NOT_RUN",
            },
        }
        if any(
            str(_mapping(figures[name], name).get("status", ""))
            not in allowed_figure_statuses[name]
            for name in PAPER_FIGURE_KEYS
        ):
            failures.append("evaluation_paper_figure_status")
    if not isinstance(paper_results.get("paper_defined_shortfalls"), list):
        failures.append("evaluation_paper_shortfalls_missing")
    if not isinstance(paper_results.get("not_observable_claims"), list):
        failures.append("evaluation_paper_not_observable_missing")
    if set(figures) == PAPER_FIGURE_KEYS:
        figure_12_contract = _mapping(figures["figure_12"], "figure_12")
        latency_contract = _mapping(figures["latency"], "latency")
        if figure_12_contract.get("status") != "NOT_RUN" and (
            figure_12_contract.get("paper_numeric_hard_gate") is not False
        ):
            failures.append("evaluation_figure_12_hard_gate_contract")
        if latency_contract.get("status") != "NOT_RUN" and not (
            latency_contract.get("paper_hard_gate") is False
            and latency_contract.get("hardware_and_scan_regime_comparable")
            is False
        ):
            failures.append("evaluation_latency_comparison_contract")
    declared_paper_status = str(paper_results.get("overall_status", ""))
    if declared_paper_status not in PAPER_OVERALL_STATUSES:
        failures.append("evaluation_paper_overall_status")
    elif set(figures) == PAPER_FIGURE_KEYS:
        expected_paper_status = _expected_paper_overall_status(paper_results)
        if declared_paper_status != expected_paper_status:
            failures.append("evaluation_paper_aggregate_mismatch")
    section_v = _mapping(
        evaluation.get("section_v") or {}, "evaluation.section_v"
    )
    if not (
        section_v.get("verdict") == declared_paper_status
        and section_v.get("reproduced")
        is (declared_paper_status == "PASS")
        and section_v.get("paper_results") == paper_results
        and section_v.get("project_gates") == project_gates
    ):
        failures.append("evaluation_section_v_partition")
    return failures


def _check_replay(
    replay: Mapping[str, Any] | None, profile: StageBContractProfile
) -> list[str]:
    if replay is None:
        return ["replay_time_audit_missing"]
    failures: list[str] = []
    if (
        replay.get("schema_version") != 1
        or replay.get("artifact_kind") != "stage_c_replay_time_audit"
    ):
        failures.append("replay_time_schema_or_kind")
    if replay.get("evidence_status") != "ROSBAG_AUDITED":
        failures.append("replay_time_real_rosbag_missing")
    if (
        _binding(replay.get("result_binding"), "replay binding")
        != _profile_binding(profile)
    ):
        failures.append("replay_time_result_binding")
    formal = _mapping(replay.get("formal") or {}, "replay.formal")
    formal_semantic_sha256 = formal.get(
        "track_semantic_sequence_sha256"
    )
    if (
        int(formal.get("frame_count", -1)) != profile.frames
        or int(formal.get("forward_gap_resets_final", -1))
        != profile.forward_gap_resets
        or not isinstance(formal_semantic_sha256, str)
        or len(formal_semantic_sha256) != 64
    ):
        failures.append("replay_time_formal_reset_contract")
    slow = _mapping(replay.get("slow") or {}, "replay.slow")
    if not (
        int(slow.get("frame_count", -1)) == profile.frames
        and slow.get("semantically_equal") is True
        and slow.get("track_ids_equal") is True
        and slow.get("full_track_payloads_equal") is True
        and slow.get("track_semantics_equal") is True
        and slow.get("track_semantic_sequence_sha256")
        == formal_semantic_sha256
    ):
        failures.append("replay_time_slow_full_semantics")
    loop = _mapping(replay.get("loop") or {}, "replay.loop")
    expected_loop_forward_resets = (
        EXPECTED_LOOP_EPOCHS * profile.forward_gap_resets
    )
    expected_backward_resets = EXPECTED_LOOP_EPOCHS - 1
    if not (
        int(loop.get("frame_count", -1))
        == profile.frames * EXPECTED_LOOP_EPOCHS
        and int(loop.get("epoch_count", -1)) == EXPECTED_LOOP_EPOCHS
        and loop.get("epoch_lengths")
        == [profile.frames] * EXPECTED_LOOP_EPOCHS
        and loop.get("epoch_forward_gap_counts")
        == [profile.forward_gap_resets] * EXPECTED_LOOP_EPOCHS
        and int(loop.get("forward_gap_resets_final", -1))
        == expected_loop_forward_resets
        and int(loop.get("backward_time_resets_final", -1))
        == expected_backward_resets
        and int(loop.get("reset_counter_final", -1))
        == expected_backward_resets
        and loop.get("epoch_reconfirmed")
        == [True] * EXPECTED_LOOP_EPOCHS
        and loop.get("epoch_stamp_sha256")
        == [profile.semantic_stamp_sha256] * EXPECTED_LOOP_EPOCHS
        and loop.get("epoch_track_semantic_sequence_sha256")
        == [formal_semantic_sha256] * EXPECTED_LOOP_EPOCHS
    ):
        failures.append("replay_time_loop_exact_four_epochs")
    if replay.get("accepted") is not True:
        failures.append("replay_time_checks")
    if replay.get("failures") != []:
        failures.append("replay_time_failure_list")
    checks = _mapping(replay.get("checks") or {}, "replay.checks")
    if not REQUIRED_REPLAY_CHECKS.issubset(checks):
        failures.append("replay_time_required_checks")
    elif any(
        _mapping(checks[name], f"replay.checks.{name}").get("passed")
        is not True
        for name in REQUIRED_REPLAY_CHECKS
    ):
        failures.append("replay_time_check_revalidation")
    return failures


def _check_tested_source(
    tested_source: Mapping[str, Any] | None,
    *,
    stage_b: Mapping[str, Any],
    capture: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    replay: Mapping[str, Any] | None,
    internal_invariance: Mapping[str, Any] | None,
    live_failures: Sequence[str],
) -> list[str]:
    if tested_source is None:
        return ["tested_source_identity_missing"]
    failures: list[str] = []
    if (
        tested_source.get("schema_version") != TESTED_SOURCE_SCHEMA_VERSION
        or tested_source.get("artifact_kind")
        != TESTED_SOURCE_ARTIFACT_KIND
    ):
        failures.append("tested_source_schema_or_kind")
    source = _mapping(
        tested_source.get("source") or {}, "tested_source.source"
    )
    coverage = _mapping(
        source.get("coverage_contract") or {}, "source.coverage_contract"
    )
    if not coverage or not all(value is True for value in coverage.values()):
        failures.append("tested_source_coverage_contract")
    runtime = _mapping(
        tested_source.get("runtime") or {}, "tested_source.runtime"
    )
    binary = _mapping(
        runtime.get("installed_binary") or {}, "runtime.installed_binary"
    )
    config = _mapping(
        runtime.get("installed_config") or {}, "runtime.installed_config"
    )
    capture_runtime = _mapping(
        capture.get("runtime_binding") or {}, "capture.runtime_binding"
    )
    if capture_runtime.get("binary_sha256") != binary.get("sha256"):
        failures.append("tested_source_capture_binary")
    if capture_runtime.get("config_sha256") != config.get("sha256"):
        failures.append("tested_source_capture_config")
    if (
        capture_runtime.get("source_manifest_sha256")
        != source.get("manifest_sha256")
        or capture_runtime.get("source_file_count")
        != source.get("file_count")
    ):
        failures.append("tested_source_capture_source_manifest")
    if (
        capture_runtime.get("compiled_source_manifest_sha256")
        != source.get("compiled_manifest_sha256")
        or capture_runtime.get("compiled_source_file_count")
        != source.get("compiled_file_count")
    ):
        failures.append("tested_source_capture_compiled_manifest")
    if (
        capture_runtime.get("binary_fresh_vs_compiled_source") is not True
        or int(capture_runtime.get("binary_mtime_ns", -1))
        < int(capture_runtime.get("latest_compiled_source_mtime_ns", 0))
    ):
        failures.append("tested_source_capture_binary_freshness")

    artifacts = _mapping(
        tested_source.get("artifacts") or {}, "tested_source.artifacts"
    )
    if set(artifacts) != REQUIRED_ARTIFACT_LABELS:
        failures.append("tested_source_artifact_set")
    expected_json = {
        "stage_b_acceptance": stage_b,
        "formal_capture": capture,
        "evaluation": evaluation,
    }
    if replay is not None:
        expected_json["replay_audit"] = replay
    if internal_invariance is not None:
        expected_json["internal_invariance"] = internal_invariance
    for label, value in expected_json.items():
        record = _mapping(artifacts.get(label) or {}, f"artifact.{label}")
        if record.get("canonical_json_sha256") != canonical_json_sha256(value):
            failures.append(f"tested_source_artifact:{label}")

    cross_bindings = _mapping(
        tested_source.get("cross_bindings") or {},
        "tested_source.cross_bindings",
    )
    if not cross_bindings or not all(
        value is True for value in cross_bindings.values()
    ):
        failures.append("tested_source_cross_bindings")
    failures.extend(
        f"tested_source_live:{failure}" for failure in live_failures
    )
    return failures


def _check_internal_invariance(
    invariance: Mapping[str, Any] | None,
    *,
    capture: Mapping[str, Any],
    profile: StageBContractProfile,
) -> list[str]:
    """Require the independent baseline audit, not an evaluator assertion."""

    if invariance is None:
        return ["internal_invariance_missing"]
    failures: list[str] = []
    if (
        invariance.get("schema_version") != 1
        or invariance.get("artifact_kind")
        != "stage_c_internal_track_invariance_audit"
        or invariance.get("stage") != "C - Target Tracking"
        or invariance.get("contract_profile") != profile.name
        or invariance.get("accepted") is not True
        or invariance.get("failures") != []
        or invariance.get("topic")
        != "/lidar_detection/tracked_vehicles_all"
        or invariance.get("canonical_topic")
        != "/lidar_detection/tracked_vehicles"
        or invariance.get("topic_type")
        != "sensor_msgs/msg/PointCloud2"
        or invariance.get("canonical_topic_type")
        != "sensor_msgs/msg/PointCloud2"
        or invariance.get("expected_messages") != profile.frames
    ):
        failures.append("internal_invariance_status_or_contract")
    comparison = _mapping(
        invariance.get("comparison") or {},
        "internal_invariance.comparison",
    )
    if not (
        comparison.get("baseline_messages") == profile.frames
        and comparison.get("candidate_messages") == profile.frames
        and comparison.get("mismatched_messages") == 0
        and comparison.get("mismatched_ordinals") == []
        and comparison.get("exact_serialized_payload_equality") is True
        and comparison.get("baseline_payload_stream_sha256")
        == comparison.get("candidate_payload_stream_sha256")
        and _is_sha256(
            comparison.get("baseline_payload_stream_sha256")
        )
    ):
        failures.append("internal_invariance_payload_comparison")
    canonical = _mapping(
        invariance.get("canonical_comparison") or {},
        "internal_invariance.canonical_comparison",
    )
    canonical_ordinals = canonical.get("mismatched_ordinals")
    if not (
        canonical.get("baseline_messages") == profile.frames
        and canonical.get("candidate_messages") == profile.frames
        and canonical.get("exact_serialized_payload_equality") is False
        and isinstance(canonical.get("mismatched_messages"), int)
        and not isinstance(canonical.get("mismatched_messages"), bool)
        and canonical["mismatched_messages"] > 0
        and canonical["mismatched_messages"] <= profile.frames
        and isinstance(canonical_ordinals, list)
        and len(canonical_ordinals)
        == canonical["mismatched_messages"]
        and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in canonical_ordinals
        )
        and canonical_ordinals == sorted(set(canonical_ordinals))
        and all(0 <= value < profile.frames for value in canonical_ordinals)
        and canonical.get("baseline_payload_stream_sha256")
        != canonical.get("candidate_payload_stream_sha256")
        and _is_sha256(
            canonical.get("baseline_payload_stream_sha256")
        )
        and _is_sha256(
            canonical.get("candidate_payload_stream_sha256")
        )
    ):
        failures.append("internal_invariance_canonical_comparison")
    if invariance.get("claim_boundary") != {
        "proves_serialized_all_tracks_payload_unchanged": True,
        "canonical_output_observed_to_differ": True,
        "recorder_receive_timestamps_compared": False,
        "ground_truth_used": False,
        "target_count_cap_used": False,
        "association_or_mn_modified": False,
    }:
        failures.append("internal_invariance_claim_boundary")

    candidate = _mapping(
        invariance.get("candidate") or {}, "internal_invariance.candidate"
    )
    candidate_bag = _mapping(
        candidate.get("bag_identity") or {},
        "internal_invariance.candidate.bag_identity",
    )
    if Path(str(candidate_bag.get("path", ""))).resolve() != Path(
        str(capture.get("output_bag", ""))
    ).resolve():
        failures.append("internal_invariance_candidate_bag")
    output_bag_identity = capture.get("output_bag_identity")
    if (
        isinstance(output_bag_identity, Mapping)
        and candidate_bag != output_bag_identity
    ):
        failures.append("internal_invariance_candidate_bag_identity")
    candidate_capture = _mapping(
        candidate.get("capture") or {},
        "internal_invariance.candidate.capture",
    )
    if not (
        isinstance(candidate_capture.get("path"), str)
        and bool(candidate_capture.get("path"))
        and isinstance(candidate_capture.get("size_bytes"), int)
        and not isinstance(candidate_capture.get("size_bytes"), bool)
        and candidate_capture["size_bytes"] > 0
        and _is_sha256(candidate_capture.get("sha256"))
    ):
        failures.append("internal_invariance_candidate_capture")
    capture_runtime = _mapping(
        capture.get("runtime_binding") or {}, "capture.runtime_binding"
    )
    runtime_keys = (
        "git_head",
        "binary_sha256",
        "config_sha256",
        "source_manifest_sha256",
        "compiled_source_manifest_sha256",
    )
    expected_runtime = {
        key: capture_runtime.get(key) for key in runtime_keys
    }
    if candidate.get("runtime") != expected_runtime:
        failures.append("internal_invariance_candidate_runtime")
    baseline = _mapping(
        invariance.get("baseline") or {}, "internal_invariance.baseline"
    )
    baseline_capture = _mapping(
        baseline.get("capture") or {},
        "internal_invariance.baseline.capture",
    )
    baseline_bag = _mapping(
        baseline.get("bag_identity") or {},
        "internal_invariance.baseline.bag_identity",
    )
    if not (
        isinstance(baseline_capture.get("path"), str)
        and bool(baseline_capture.get("path"))
        and isinstance(baseline_capture.get("size_bytes"), int)
        and not isinstance(baseline_capture.get("size_bytes"), bool)
        and baseline_capture["size_bytes"] > 0
        and _is_sha256(baseline_capture.get("sha256"))
        and isinstance(baseline_bag.get("path"), str)
        and bool(baseline_bag.get("path"))
        and isinstance(baseline.get("runtime"), Mapping)
    ):
        failures.append("internal_invariance_baseline_provenance")
    return failures


def _check_cross_evidence(
    capture: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    replay: Mapping[str, Any] | None,
) -> list[str]:
    failures: list[str] = []
    formal_bag = Path(str(capture.get("output_bag", ""))).resolve()
    input_evidence = _mapping(
        evaluation.get("input_evidence") or {},
        "evaluation.input_evidence",
    )
    if Path(str(input_evidence.get("source_bag", ""))).resolve() != formal_bag:
        failures.append("evaluation_formal_bag_binding")
    if replay is not None:
        replay_inputs = _mapping(
            replay.get("inputs") or {}, "replay.inputs"
        )
        if Path(str(replay_inputs.get("formal", ""))).resolve() != formal_bag:
            failures.append("replay_formal_bag_binding")
    return failures


def assess(
    stage_b: Mapping[str, Any],
    capture: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    replay: Mapping[str, Any] | None,
    tested_source: Mapping[str, Any] | None = None,
    internal_invariance: Mapping[str, Any] | None = None,
    tested_source_live_failures: Sequence[str] = (),
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> dict[str, Any]:
    """Return a compact, non-self-certifying Stage-C verdict."""

    profile = stage_b_contract_profile(contract_name)
    evidence_failures = [
        *(
            ["contract_profile_not_formal_acceptance_eligible"]
            if profile.development_only
            else []
        ),
        *_check_stage_b(stage_b, profile),
        *_check_capture(capture, profile),
        *_check_evaluation(evaluation, profile),
        *_check_replay(replay, profile),
        *_check_cross_evidence(capture, evaluation, replay),
        *_check_internal_invariance(
            internal_invariance,
            capture=capture,
            profile=profile,
        ),
        *_check_tested_source(
            tested_source,
            stage_b=stage_b,
            capture=capture,
            evaluation=evaluation,
            replay=replay,
            internal_invariance=internal_invariance,
            live_failures=tested_source_live_failures,
        ),
    ]
    acceptance = _mapping(
        evaluation.get("acceptance") or {}, "evaluation.acceptance"
    )
    engineering_failures = [
        str(value)
        for value in acceptance.get("engineering_failures", [])
    ]
    project_gate_shortfalls = [
        str(value)
        for value in acceptance.get("project_gate_shortfalls", [])
    ]
    evaluation_accepted = evaluation.get("accepted") is True
    replay_accepted = replay is not None and replay.get("accepted") is True
    engineering_checkpoint_passed = (
        not evidence_failures
        and not engineering_failures
        and evaluation_accepted
        and replay_accepted
    )
    section_v = _mapping(
        evaluation.get("section_v") or {}, "evaluation.section_v"
    )
    section_v_verdict = str(section_v.get("verdict", "NOT_RUN"))
    if section_v_verdict not in PAPER_OVERALL_STATUSES:
        raise ContractError(
            f"invalid Stage-C Section V verdict {section_v_verdict!r}"
        )
    paper_results = _mapping(
        evaluation.get("paper_results") or {}, "paper_results"
    )
    project_gates = _mapping(
        evaluation.get("project_gates") or {}, "project_gates"
    )
    section_v_reproduced = (
        engineering_checkpoint_passed and section_v_verdict == "PASS"
    )
    final_pipeline_acceptance_passed = (
        engineering_checkpoint_passed and section_v_reproduced
    )
    blocking_failures = [
        *evidence_failures,
        *(f"engineering:{failure}" for failure in engineering_failures),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "report_kind": REPORT_KIND,
        "stage": "C - Target Tracking",
        "engineering_verdict": (
            "PASS" if engineering_checkpoint_passed else "FAIL"
        ),
        "engineering_checkpoint_passed": engineering_checkpoint_passed,
        "engineering_accepted": engineering_checkpoint_passed,
        "commit_allowed": engineering_checkpoint_passed,
        "blocking_failures": blocking_failures,
        "section_v_verdict": section_v_verdict,
        "section_v_reproduced": section_v_reproduced,
        "final_pipeline_acceptance_passed": (
            final_pipeline_acceptance_passed
        ),
        "paper_results": paper_results,
        "project_gates": project_gates,
        "project_gate_shortfalls": project_gate_shortfalls,
        # Deprecated alias retained for consumers of summary schema 2.
        "comparison_shortfalls": project_gate_shortfalls,
        "comparison_shortfalls_scope": (
            "PROJECT_GATE_DEPRECATED_ALIAS"
        ),
        "contract_profile": profile.name,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "result_binding": _profile_binding(profile),
        "source_identity": tested_source,
        "formal_capture": {
            "bag": capture.get("output_bag"),
            "frames": profile.frames,
            "windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
        },
        "scan_sets": evaluation.get("scan_sets"),
        "tracking_metrics": {
            "association": evaluation.get("association"),
            "id_continuity": evaluation.get("id_continuity"),
            "figure_11": evaluation.get("figure_11"),
            "figure_12": evaluation.get("figure_12"),
            "latency_ms": evaluation.get("latency_ms"),
            "canonical_output_stability": evaluation.get(
                "canonical_output_stability"
            ),
            "canonical_output_continuity": evaluation.get(
                "canonical_output_continuity"
            ),
        },
        "open_world": evaluation.get("open_world"),
        "replay_time": replay,
        "internal_invariance": internal_invariance,
        "verdict_contract": {
            "capture_is_not_acceptance": True,
            "fixture_evidence_can_never_pass": True,
            "stage_c_commit_requires": (
                "real ROS bag metric gates, formal/slow/loop replay-time "
                "audit, and independent internal-track invariance all PASS"
            ),
            "project_gate_shortfall_is_not_a_paper_shortfall": True,
            "comparison_shortfall_alias_scope": (
                "PROJECT_GATE_DEPRECATED_ALIAS"
            ),
            "not_observable_is_not_pass": True,
            "full_pipeline_requires_engineering_and_section_v_pass": True,
        },
    }


def argument_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=repository)
    parser.add_argument(
        "--contract",
        choices=tuple(sorted(STAGE_B_CONTRACT_PROFILES)),
        default=DEFAULT_STAGE_B_CONTRACT,
        help=(
            "exact Stage-B cohort; capture and evaluation must bind the same "
            "profile, and development profiles cannot pass formal acceptance"
        ),
    )
    parser.add_argument("--stage-b-acceptance", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--replay-time-audit", type=Path)
    parser.add_argument("--internal-invariance", type=Path, required=True)
    parser.add_argument("--tested-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        stage_b = _load_json(arguments.stage_b_acceptance)
        capture = _load_json(arguments.capture_manifest)
        evaluation = _load_json(arguments.evaluation)
        replay = (
            _load_json(arguments.replay_time_audit)
            if arguments.replay_time_audit is not None
            else None
        )
        internal_invariance = _load_json(arguments.internal_invariance)
        tested_source = _load_json(arguments.tested_source)
        try:
            live_failures = verify_manifest(
                tested_source,
                expected_repository=arguments.repository,
            )
        except (ManifestError, OSError, TypeError, ValueError) as error:
            live_failures = [f"verification_error:{error}"]
        report = assess(
            stage_b,
            capture,
            evaluation,
            replay,
            tested_source,
            internal_invariance,
            tested_source_live_failures=live_failures,
            contract_name=arguments.contract,
        )
    except (ContractError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"Stage-C acceptance failed: {error}", file=sys.stderr)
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
                "contract_profile": report["contract_profile"],
                "engineering_verdict": report["engineering_verdict"],
                "commit_allowed": report["commit_allowed"],
                "section_v_verdict": report["section_v_verdict"],
                "final_pipeline_acceptance_passed": report[
                    "final_pipeline_acceptance_passed"
                ],
                "blocking_failures": report["blocking_failures"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["commit_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
