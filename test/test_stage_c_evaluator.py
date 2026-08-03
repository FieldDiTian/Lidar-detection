from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_stage_c_tracking as evaluator_module
from evaluate_stage_c_tracking import (
    DIRECT_SPEED_REFERENCE_TYPE,
    NORMALIZED_CAPTURE_KIND,
    SOURCE_TRANSPONDER,
    TRACK_POINT_FIELDS,
    TRACK_POINT_STEP,
    ContractError,
    DirectSpeedReference,
    DirectSpeedSample,
    RawObservabilityEvidence,
    Thresholds,
    align_direct_speed_reference,
    argument_parser,
    decode_direct_speed_reference,
    decode_track_cloud,
    evaluate,
    load_fixture_capture,
    load_bound_raw_observability,
    main,
    validate_raw_observability,
    validate_capture,
    verify_stage_c_capture_binding,
)
from run_stage_c_windows import (
    ARTIFACT_KIND as STAGE_C_CAPTURE_ARTIFACT_KIND,
    CANONICAL_TOPIC_TYPES,
    CAPTURE_ROLE_PLAYBACK_RATES,
    DEFAULT_STAGE_B_CONTRACT,
    DEFAULT_OUTPUT_TOPICS,
    EXPECTED_FRAMES,
    EXPECTED_S_MEAS,
    EXPECTED_S_REF,
    EXPECTED_STAGE_B_AGGREGATE_SHA256,
    EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH,
    EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH,
    EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    INPUT_TOPIC,
    LEGACY_DETECTION_POINT_FIELDS,
    LEGACY_DETECTION_POINT_STEP,
    PASS_THROUGH_TOPICS,
    SCAN_END_DETECTION_POINT_FIELDS,
    SCAN_END_DETECTION_POINT_STEP,
    STAGE_B_CONTRACT_PROFILES,
    STAMPED_FRAME_TOPICS,
    TRACK_POINT_FIELDS as CAPTURE_TRACK_POINT_FIELDS,
)


DIRECT_SPEED_MPS = 12.5


MANIFEST_PATH = ROOT / EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH
EVALUATION_PATH = ROOT / EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH


@pytest.fixture(scope="module")
def stage_b_evaluation() -> dict:
    if not (MANIFEST_PATH.is_file() and EVALUATION_PATH.is_file()):
        pytest.skip(
            "optional recorded Stage-B evaluator artifacts are absent; "
            "recorded-data regression tests are opt-in"
        )
    return json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))


def ideal_direct_speed_reference(
    stage_b_evaluation: dict,
    *,
    evidence_kind: str = "rosbag",
    speed_mps: float = DIRECT_SPEED_MPS,
) -> DirectSpeedReference:
    samples = tuple(
        DirectSpeedSample(
            stamp_ns=int(frame["stamp_ns"]),
            speed_mps=speed_mps,
        )
        for frame in stage_b_evaluation["frames"]
        if frame["reference_resolved"]
    )
    return DirectSpeedReference(
        samples=samples,
        provenance={
            "evidence_kind": evidence_kind,
            "source_bag": (
                "/recorded/reference.mcap"
                if evidence_kind == "rosbag"
                else None
            ),
            "reference_topic": "/perception/tracked_objects",
            "topic_type": DIRECT_SPEED_REFERENCE_TYPE,
            "target_id": 10,
            "expected_source": SOURCE_TRANSPONDER,
        },
    )


def ideal_capture(stage_b_evaluation: dict, evidence_kind: str) -> dict:
    frames = []
    for ordinal, source in enumerate(stage_b_evaluation["frames"]):
        target = source.get("target")
        tracks = []
        if source["reference_resolved"] and target is not None:
            tracks.append(
                {
                    "track_epoch": ordinal // 120,
                    "track_id": ordinal // 120 + 1,
                    "lifecycle": "confirmed",
                    "map_x_m": target["map_x_m"],
                    "map_y_m": target["map_y_m"],
                    "speed_mps": DIRECT_SPEED_MPS,
                    "course_rad": 0.0,
                    "yaw_rate_radps": 0.0,
                    "age_iterations": ordinal % 120 + 1,
                    "total_hits": ordinal % 120 + 1,
                    "hits_in_window": min(6, ordinal % 120 + 1),
                    "history_size": min(20, ordinal % 120 + 1),
                    "consecutive_misses": 0,
                    "associated": True,
                    "kinematics_initialized": True,
                    "source_index": 0,
                    "innovation_squared": 0.0,
                    "covariance": [
                        1.0 if row == column else 0.0
                        for row in range(5)
                        for column in range(5)
                    ],
                    "position_covariance_trace": 2.0,
                }
            )
        frames.append(
            {
                "stamp_ns": source["stamp_ns"],
                "tracks": tracks,
                "tracking_latency_ms": 1.0,
                "segmentation_latency_ms": 40.0,
                "detection_latency_ms": 6.0,
            }
        )
    return {
        "schema_version": 1,
        "artifact_kind": NORMALIZED_CAPTURE_KIND,
        "evidence_kind": evidence_kind,
        "frames": frames,
    }


def ideal_raw_observability(
    stage_b_evaluation: dict,
    *,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
    raw_roi_points: int = 3,
) -> RawObservabilityEvidence:
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    raw = {
        "schema_version": 2,
        "result_binding": binding,
        "aggregate": {
            "S_all": profile.frames,
            "S_ref": profile.s_ref,
        },
        "frames": [
            {
                "S_all": True,
                "S_ref": bool(frame["reference_resolved"]),
                "S_decoded_complete": bool(frame["reference_resolved"]),
                "stamp_ns": int(frame["stamp_ns"]),
                "raw_roi_points": (
                    raw_roi_points if frame["reference_resolved"] else 0
                ),
            }
            for frame in stage_b_evaluation["frames"]
        ],
    }
    return validate_raw_observability(
        raw,
        stage_b_evaluation,
        contract_name=contract_name,
        provenance={
            "evidence_kind": "fixture",
            "result_binding": binding,
            "raw_point_threshold": 3,
        },
    )


def _write_json(path: Path, value: dict) -> Path:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _bound_raw_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, dict, Path, Path]:
    contract_name = "laguna-jul26-run1-blind6-v1"
    template = STAGE_B_CONTRACT_PROFILES[contract_name]
    stamps = [
        1_800_000_000_000_000_000 + ordinal * 50_000_000
        for ordinal in range(720)
    ]
    semantic_hash = hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()
    binding = {
        "aggregate_sha256": "b" * 64,
        "semantic_stamp_sha256": semantic_hash,
    }
    profile = replace(
        template,
        aggregate_sha256=binding["aggregate_sha256"],
        semantic_stamp_sha256=semantic_hash,
        frames=720,
        windows=6,
        frames_per_window=120,
        forward_gap_resets=5,
        s_ref=720,
        s_meas=720,
        s_ref_by_window=(120,) * 6,
        s_meas_by_window=(120,) * 6,
    )
    monkeypatch.setitem(STAGE_B_CONTRACT_PROFILES, contract_name, profile)
    evaluation = {
        "result_binding": binding,
        "frames": [
            {
                "stamp_ns": stamp,
                "reference_resolved": True,
                "association": {"matched": True},
            }
            for stamp in stamps
        ],
    }
    raw = {
        "schema_version": 2,
        "result_binding": binding,
        "aggregate": {"S_all": 720, "S_ref": 720},
        "frames": [
            {
                "S_all": True,
                "S_ref": True,
                "S_decoded_complete": True,
                "stamp_ns": stamp,
                "raw_roi_points": 3,
            }
            for stamp in stamps
        ],
    }
    raw_path = _write_json(tmp_path / "raw_observability.json", raw)
    raw_record = {
        "path": str(raw_path.resolve()),
        "size_bytes": raw_path.stat().st_size,
        "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "result_binding": binding,
        "frame_count": 720,
    }
    handoff = {
        "schema_version": 2,
        "artifact_kind": "stage_b_stage_c_profile_handoff",
        "contract_profile": contract_name,
        "engineering_checkpoint_passed": True,
        "result_binding": binding,
        "result_manifest": {"result_binding": binding},
        "raw_observable_engineering": {
            "passed": True,
            "raw_point_threshold": 3,
            "eligible": 720,
            "matched": 720,
            "recall": 1.0,
            "eligible_by_window": [120] * 6,
            "matched_by_window": [120] * 6,
        },
        "provenance": {"raw_observability": raw_record},
    }
    handoff_path = _write_json(tmp_path / "stage_b_handoff.json", handoff)
    return contract_name, evaluation, handoff_path, raw_path


def evaluate_with_direct_truth(
    stage_b_evaluation: dict,
    capture: dict,
    *,
    thresholds: Thresholds = Thresholds(),
    raw_observability: RawObservabilityEvidence | None = None,
) -> dict:
    return evaluate(
        stage_b_evaluation,
        capture,
        thresholds,
        direct_speed_reference=ideal_direct_speed_reference(
            stage_b_evaluation
        ),
        raw_observability=(
            raw_observability
            if raw_observability is not None
            else ideal_raw_observability(stage_b_evaluation)
        ),
    )


@pytest.mark.parametrize("handoff_schema_version", (2, 3))
def test_loads_exact_720_frame_raw_observability_from_bound_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handoff_schema_version: int,
) -> None:
    contract_name, evaluation, handoff_path, _ = _bound_raw_fixture(
        tmp_path, monkeypatch
    )
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    handoff["schema_version"] = handoff_schema_version
    _write_json(handoff_path, handoff)

    evidence = load_bound_raw_observability(
        handoff_path,
        evaluation,
        contract_name=contract_name,
    )

    assert len(evidence.raw_observable_by_ordinal) == 720
    assert all(evidence.raw_observable_by_ordinal)
    assert evidence.provenance["raw_point_threshold"] == 3
    assert evidence.provenance["raw_observability"]["frame_count"] == 720


@pytest.mark.parametrize("schema_version", (2, 3))
def test_raw_observability_allows_null_roi_only_without_reference(
    monkeypatch: pytest.MonkeyPatch,
    schema_version: int,
) -> None:
    contract_name = "raw-null-without-reference-fixture-v1"
    template = STAGE_B_CONTRACT_PROFILES[DEFAULT_STAGE_B_CONTRACT]
    stamps = [1_000_000_000, 1_100_000_000]
    semantic_hash = hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()
    profile = replace(
        template,
        name=contract_name,
        development_only=False,
        aggregate_sha256="d" * 64,
        semantic_stamp_sha256=semantic_hash,
        frames=2,
        windows=1,
        frames_per_window=2,
        forward_gap_resets=0,
        s_ref=1,
        s_meas=1,
        s_ref_by_window=(1,),
        s_meas_by_window=(1,),
    )
    monkeypatch.setitem(STAGE_B_CONTRACT_PROFILES, contract_name, profile)
    evaluation = {
        "frames": [
            {"stamp_ns": stamps[0], "reference_resolved": True},
            {"stamp_ns": stamps[1], "reference_resolved": False},
        ]
    }
    binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    raw = {
        "schema_version": schema_version,
        "result_binding": binding,
        "aggregate": {"S_all": 2, "S_ref": 1},
        "frames": [
            {
                "S_all": True,
                "S_ref": True,
                "S_decoded_complete": True,
                "stamp_ns": stamps[0],
                "raw_roi_points": 3,
            },
            {
                "S_all": True,
                "S_ref": False,
                "S_decoded_complete": False,
                "stamp_ns": stamps[1],
                "raw_roi_points": None,
            },
        ],
    }

    evidence = validate_raw_observability(
        raw,
        evaluation,
        contract_name=contract_name,
        provenance={"result_binding": binding},
    )
    assert evidence.raw_roi_points_by_ordinal == (3, 0)
    assert evidence.raw_observable_by_ordinal == (True, False)

    raw["frames"][0]["raw_roi_points"] = None
    with pytest.raises(ContractError, match="raw_roi_points is invalid"):
        validate_raw_observability(
            raw,
            evaluation,
            contract_name=contract_name,
            provenance={"result_binding": binding},
        )


def test_bound_raw_observability_rejects_handoff_result_binding_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_name, evaluation, handoff_path, _ = _bound_raw_fixture(
        tmp_path, monkeypatch
    )
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    handoff["result_binding"]["aggregate_sha256"] = "0" * 64
    _write_json(handoff_path, handoff)

    with pytest.raises(ContractError, match="handoff status/profile/binding"):
        load_bound_raw_observability(
            handoff_path,
            evaluation,
            contract_name=contract_name,
        )


def test_bound_raw_observability_rejects_stamp_order_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_name, evaluation, handoff_path, raw_path = _bound_raw_fixture(
        tmp_path, monkeypatch
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw["frames"][10], raw["frames"][11] = (
        raw["frames"][11],
        raw["frames"][10],
    )
    _write_json(raw_path, raw)
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    record = handoff["provenance"]["raw_observability"]
    record["size_bytes"] = raw_path.stat().st_size
    record["sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    _write_json(handoff_path, handoff)

    with pytest.raises(ContractError, match="stamps/order differ"):
        load_bound_raw_observability(
            handoff_path,
            evaluation,
            contract_name=contract_name,
        )


def test_bound_raw_observability_rejects_raw_result_binding_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_name, evaluation, handoff_path, raw_path = _bound_raw_fixture(
        tmp_path, monkeypatch
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw["result_binding"]["aggregate_sha256"] = "0" * 64
    _write_json(raw_path, raw)
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    record = handoff["provenance"]["raw_observability"]
    record["size_bytes"] = raw_path.stat().st_size
    record["sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    _write_json(handoff_path, handoff)

    with pytest.raises(ContractError, match="result binding differs"):
        load_bound_raw_observability(
            handoff_path,
            evaluation,
            contract_name=contract_name,
        )


def test_raw_observable_low_stability_is_an_engineering_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract_name = "raw-stability-fixture-v1"
    template = STAGE_B_CONTRACT_PROFILES[DEFAULT_STAGE_B_CONTRACT]
    stamps = [2_000_000_000 + ordinal * 50_000_000 for ordinal in range(40)]
    semantic_hash = hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()
    profile = replace(
        template,
        name=contract_name,
        development_only=False,
        aggregate_sha256="c" * 64,
        semantic_stamp_sha256=semantic_hash,
        frames=40,
        windows=1,
        frames_per_window=40,
        forward_gap_resets=0,
        s_ref=40,
        s_meas=39,
        s_ref_by_window=(40,),
        s_meas_by_window=(39,),
    )
    monkeypatch.setitem(STAGE_B_CONTRACT_PROFILES, contract_name, profile)
    binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    frames = []
    for ordinal, stamp in enumerate(stamps):
        matched = ordinal != 39
        frames.append(
            {
                "stamp_ns": stamp,
                "reference_resolved": True,
                "target": {
                    "map_x_m": float(ordinal),
                    "map_y_m": 0.0,
                    "x_m": float(ordinal),
                    "y_m": 0.0,
                },
                "association": (
                    {
                        "matched": True,
                        "map_error_x_m": 0.1,
                        "map_error_y_m": 0.1,
                        "error_x_m": 0.1,
                        "error_y_m": 0.1,
                        "map_position_error_m": math.sqrt(0.02),
                    }
                    if matched
                    else {"matched": False}
                ),
            }
        )
    stage_b = {
        "result_binding": binding,
        "frames": frames,
        "acceptance": {"failures": []},
    }
    capture = ideal_capture(stage_b, "rosbag")
    for ordinal in range(10, 26):
        capture["frames"][ordinal]["tracks"] = []
    raw = ideal_raw_observability(stage_b, contract_name=contract_name)

    report = evaluate(
        stage_b,
        capture,
        Thresholds(minimum_paired_scans=1, minimum_speed_scans=1),
        direct_speed_reference=ideal_direct_speed_reference(stage_b),
        raw_observability=raw,
        contract_name=contract_name,
    )

    stability = report["raw_observable_stability"]
    assert stability["total"]["eligible"] == 40
    assert stability["total"]["tracked"] == 24
    assert stability["total"]["recall"] == pytest.approx(0.6)
    assert stability["total"]["post_cold_start"] == {
        "eligible": 35,
        "tracked": 19,
        "recall": pytest.approx(19 / 35),
    }
    assert stability["windows"][0][
        "longest_consecutive_raw_observable_missed_run_after_first_track_frames"
    ] == 16
    failures = report["acceptance"]["engineering_failures"]
    assert "raw_observable_post_cold_start_recall" in failures
    assert (
        "raw_observable_longest_missed_run_after_first_track_frames"
        in failures
    )
    assert report["accepted"] is False
    assert report["scan_sets"]["S_ref"]["scans"] == 40
    assert report["scan_sets"]["S_track"]["scans"] == 24
    assert report["association"]["tracking_probability"] == pytest.approx(0.6)
    assert "tracking_probability" in report["acceptance"][
        "project_check_names"
    ]
    assert report["section_v"]["verdict"] == "NOT_OBSERVABLE"
    assert report["section_v"]["reproduced"] is False
    assert report["paper_results"]["overall_status"] == "NOT_OBSERVABLE"
    assert report["paper_results"]["paper_defined_shortfalls"] == []
    assert report["paper_results"]["figures"]["latency"]["status"] == (
        "ABOVE_REPORTED_APPROXIMATE_MEAN"
    )
    assert report["latency_ms"]["paper_mean_26ms_comparison"][
        "paper_hard_gate"
    ] is False
    assert report["project_gates"]["blocks_paper_results"] is False
    assert report["acceptance"]["comparison_shortfalls_scope"] == (
        "PROJECT_GATE_DEPRECATED_ALIAS"
    )


def test_ideal_real_capture_passes_engineering_with_paper_not_observable(
    stage_b_evaluation: dict,
) -> None:
    report = evaluate_with_direct_truth(
        stage_b_evaluation,
        ideal_capture(stage_b_evaluation, "rosbag"),
    )

    assert report["accepted"] is True
    assert report["contract_profile"] == DEFAULT_STAGE_B_CONTRACT
    assert report["formal_acceptance_eligible"] is True
    assert report["result_binding"] == {
        "aggregate_sha256": EXPECTED_STAGE_B_AGGREGATE_SHA256,
        "semantic_stamp_sha256": EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    }
    assert report["scan_sets"]["S_all"]["scans"] == EXPECTED_FRAMES
    assert report["scan_sets"]["S_ref"]["scans"] == EXPECTED_S_REF
    assert report["scan_sets"]["S_meas"]["scans"] == EXPECTED_S_MEAS
    assert report["scan_sets"]["S_track"]["scans"] == EXPECTED_S_REF
    assert report["scan_sets"]["S_pair"]["scans"] == EXPECTED_S_MEAS
    assert report["scan_sets"]["S_speed"]["scans"] == EXPECTED_S_REF
    reference = report["reference_evidence"]
    assert reference["reference_kind"] == "direct_transponder_speed"
    assert reference["speed_field"] == "objects[].velocity.linear.x"
    assert reference["direct_speed_sample_count"] == EXPECTED_S_REF
    assert reference["aligned_direct_speed_sample_count"] == EXPECTED_S_REF
    assert reference["smoothing_applied"] is False
    assert reference["differentiation_applied"] is False
    assert reference["fallback_mode"] == "DISABLED"
    assert reference["online_tracker_input"] is False
    assert reference["usage_scope"] == "offline_evaluation_only"
    assert report["paper_alignment"]["online_truth_used"] is False
    assert report["canonical_output_stability"] == {
        "acceptance_gated": True,
        "ground_truth_used": False,
        "maximum_consecutive_misses": 0,
        "maximum_allowed_consecutive_misses": 7,
        "frames_over_coasting_limit": 0,
        "internal_track_lifecycle_evidence": (
            "REQUIRES_SEPARATE_BASELINE_INVARIANCE_AUDIT"
        ),
        "target_count_cap_used": False,
    }
    continuity = report["canonical_output_continuity"]
    assert continuity["acceptance_gated"] is True
    assert continuity["ground_truth_used"] is False
    assert continuity["reappearances_after_hidden_gap"] == 0
    assert continuity["maximum_allowed_reappearances_after_hidden_gap"] == 0
    assert continuity["uids_with_reappearance"] == []
    assert continuity["target_count_cap_used"] is False
    diagnostics = report["stratified_diagnostics"]
    assert diagnostics["acceptance_gated"] is False
    assert diagnostics["uses_ground_truth_online"] is False
    update_state = diagnostics["matched_track_update_state"]
    assert update_state["associated"]["matched_track_frames"] == (
        EXPECTED_S_REF
    )
    assert update_state["coasting"]["matched_track_frames"] == 0
    for cohort in diagnostics["moving_direct_speed_cohorts"].values():
        assert cohort["eligible_direct_reference_frames"] == EXPECTED_S_REF
        assert cohort["speed_absolute_error_mps"]["count"] == EXPECTED_S_REF
    confirmation = diagnostics["confirmation_age"]
    assert confirmation["confirmed_window_count"] == 5
    assert confirmation["summary_s"]["median"] == pytest.approx(0.0)
    assert confirmation["summary_s"]["p95"] == pytest.approx(0.0)
    assert report["figure_12"]["tracking"][
        "velocity_absolute_error_mps"
    ]["p95"] == pytest.approx(0.0)
    assert report["association"]["persistent_true_frames"] == 196
    cold_start = report["association"][
        "confirmation_cold_start_advisory"
    ]
    assert cold_start["acceptance_gated"] is False
    assert cold_start["comparison_only"] is True
    assert cold_start["confirmation_hits"] == 6
    assert cold_start["excluded_frame_count"] == 25
    assert [len(values) for values in cold_start[
        "excluded_ordinals_by_window"
    ]] == [5, 5, 5, 5, 5]
    assert cold_start["post_cold_start"] == {
        "S_ref": EXPECTED_S_REF - 25,
        "S_meas": EXPECTED_S_MEAS - 25,
        "S_track": EXPECTED_S_REF - 25,
        "detection_probability": pytest.approx(
            (EXPECTED_S_MEAS - 25) / (EXPECTED_S_REF - 25)
        ),
        "tracking_probability": pytest.approx(1.0),
        "tracking_minus_detection_probability": pytest.approx(
            1.0 - (EXPECTED_S_MEAS - 25) / (EXPECTED_S_REF - 25)
        ),
    }
    assert "tracking_probability" in report["acceptance"][
        "project_check_names"
    ]
    assert "tracking_probability" not in report["acceptance"][
        "engineering_check_names"
    ]
    assert report["figure_12"]["paired_selection"] == "S_pair only"
    assert report["figure_12"]["tracking"][
        "map_radial_error_m"
    ]["count"] == EXPECTED_S_MEAS
    assert report["section_v"]["verdict"] == "NOT_OBSERVABLE"
    assert report["section_v"][
        "stage_b_project_gate_shortfall_carried_forward"
    ] is True


@pytest.mark.parametrize(
    "contract_name",
    (
        "development-formal8-v2",
        "development-fresh5-v3",
    ),
)
def test_development_evaluation_is_marked_and_never_formally_accepted(
    contract_name: str,
) -> None:
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    if (
        profile.evaluation_relative_path is None
        or not (ROOT / profile.evaluation_relative_path).is_file()
    ):
        pytest.skip(f"optional {contract_name} evaluator artifact is absent")
    stage_b_evaluation = json.loads(
        (ROOT / profile.evaluation_relative_path).read_text(encoding="utf-8")
    )
    report = evaluate(
        stage_b_evaluation,
        ideal_capture(stage_b_evaluation, "rosbag"),
        direct_speed_reference=ideal_direct_speed_reference(
            stage_b_evaluation
        ),
        contract_name=contract_name,
    )

    assert report["contract_profile"] == contract_name
    assert report["evidence_status"] == "DEVELOPMENT_ONLY"
    assert report["evaluation_scope"] == "DEVELOPMENT_ONLY"
    assert report["development_only"] is True
    assert report["formal_acceptance_eligible"] is False
    assert report["accepted"] is False
    assert (
        "development_contract_not_formal_acceptance_eligible"
        in report["failures"]
    )
    assert report["result_binding"] == {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    assert report["scan_sets"]["S_all"]["scans"] == profile.frames
    assert report["scan_sets"]["S_ref"]["scans"] == profile.s_ref
    assert report["scan_sets"]["S_meas"]["scans"] == profile.s_meas
    assert report["thresholds"]["minimum_tracking_probability"] == (
        pytest.approx(profile.s_meas / profile.s_ref)
    )
    cold_start = report["association"][
        "confirmation_cold_start_advisory"
    ]
    assert cold_start["excluded_frame_count"] == sum(
        min(5, count) for count in profile.s_meas_by_window
    )
    assert [
        len(values)
        for values in cold_start["excluded_ordinals_by_window"]
    ] == [
        min(5, count) for count in profile.s_meas_by_window
    ]
    diagnostics = report["stratified_diagnostics"]
    assert len(diagnostics["confirmation_age"]["windows"]) == profile.windows
    assert diagnostics["confirmation_age"]["confirmed_window_count"] == sum(
        count > 0 for count in profile.s_meas_by_window
    )
    assert diagnostics["matched_track_update_state"]["associated"][
        "matched_track_frames"
    ] == profile.s_ref
    assert diagnostics["moving_direct_speed_cohorts"][
        "gt_speed_gt_5_mps"
    ]["speed_absolute_error_mps"]["count"] == profile.s_ref
    assert report["section_v"]["verdict"] == "NOT_RUN"


def test_update_state_diagnostics_stratify_coasting_miss_age(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    selected = [
        frame
        for frame in capture["frames"]
        if frame["tracks"]
    ][:3]
    for error, frame in enumerate(selected, start=1):
        track = frame["tracks"][0]
        track["associated"] = False
        track["consecutive_misses"] = error
        track["map_x_m"] += float(error)
        track["speed_mps"] += float(error)

    report = evaluate_with_direct_truth(
        stage_b_evaluation,
        capture,
        thresholds=Thresholds(maximum_canonical_coasting_misses=2),
    )
    assert report["accepted"] is False
    assert "canonical_maximum_consecutive_misses" in report[
        "acceptance"
    ]["engineering_failures"]
    assert report["canonical_output_stability"] == {
        "acceptance_gated": True,
        "ground_truth_used": False,
        "maximum_consecutive_misses": 3,
        "maximum_allowed_consecutive_misses": 2,
        "frames_over_coasting_limit": 1,
        "internal_track_lifecycle_evidence": (
            "REQUIRES_SEPARATE_BASELINE_INVARIANCE_AUDIT"
        ),
        "target_count_cap_used": False,
    }
    diagnostics = report["stratified_diagnostics"]
    assert diagnostics["acceptance_gated"] is False
    coasting = diagnostics["matched_track_update_state"]["coasting"]
    assert coasting["matched_track_frames"] == 3
    assert coasting["position_absolute_error_m"]["median"] == (
        pytest.approx(2.0)
    )
    assert coasting["position_absolute_error_m"]["p95"] == (
        pytest.approx(2.9)
    )
    assert coasting["position_absolute_error_m"]["maximum"] == (
        pytest.approx(3.0)
    )
    assert coasting["speed_absolute_error_mps"]["count"] == 3
    short = coasting["by_consecutive_misses"]["1_to_2"]
    assert short["position_absolute_error_m"]["count"] == 2
    assert short["position_absolute_error_m"]["median"] == pytest.approx(1.5)
    assert short["position_absolute_error_m"]["p95"] == pytest.approx(1.95)
    assert short["speed_absolute_error_mps"]["maximum"] == pytest.approx(2.0)
    long = coasting["by_consecutive_misses"]["3_or_more"]
    assert long["position_absolute_error_m"]["count"] == 1
    assert long["position_absolute_error_m"]["maximum"] == pytest.approx(3.0)
    assert long["speed_absolute_error_mps"]["maximum"] == pytest.approx(3.0)
    assert coasting["by_consecutive_misses"]["other"][
        "matched_track_frames"
    ] == 0
    first_report = next(
        frame for frame in report["frames"] if frame["S_track"]
    )
    assert first_report["matched_track_associated"] is False
    assert first_report["matched_track_consecutive_misses"] == 1
    assert first_report["matched_track_age_iterations"] == 1


def test_canonical_hidden_gap_reappearance_is_truth_free_failure(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    hidden_index = next(
        index
        for index in range(1, len(capture["frames"]) - 1)
        if capture["frames"][index - 1]["tracks"]
        and capture["frames"][index]["tracks"]
        and capture["frames"][index + 1]["tracks"]
        and capture["frames"][index - 1]["tracks"][0]["track_uid"]
        == capture["frames"][index]["tracks"][0]["track_uid"]
        == capture["frames"][index + 1]["tracks"][0]["track_uid"]
    )
    uid = capture["frames"][hidden_index]["tracks"][0]["track_uid"]
    capture["frames"][hidden_index]["tracks"] = []

    report = evaluate_with_direct_truth(stage_b_evaluation, capture)

    assert report["accepted"] is False
    assert "canonical_reappearances_after_hidden_gap" in report[
        "acceptance"
    ]["engineering_failures"]
    continuity = report["canonical_output_continuity"]
    assert continuity["reappearances_after_hidden_gap"] == 1
    assert continuity["uids_with_reappearance"] == [uid]
    track = next(
        item for item in continuity["tracks"] if item["track_uid"] == uid
    )
    assert track["reappearances_after_hidden_gap"] == 1
    assert len(track["runs"]) == 2


def test_moving_speed_diagnostics_use_direct_offline_gt_thresholds(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    for frame in capture["frames"]:
        for track in frame["tracks"]:
            track["speed_mps"] = 4.0
    report = evaluate(
        stage_b_evaluation,
        capture,
        direct_speed_reference=ideal_direct_speed_reference(
            stage_b_evaluation,
            speed_mps=3.0,
        ),
        raw_observability=ideal_raw_observability(stage_b_evaluation),
    )

    cohorts = report["stratified_diagnostics"][
        "moving_direct_speed_cohorts"
    ]
    above_two = cohorts["gt_speed_gt_2_mps"]
    assert above_two["eligible_direct_reference_frames"] == EXPECTED_S_REF
    assert above_two["speed_absolute_error_mps"]["count"] == EXPECTED_S_REF
    assert above_two["speed_absolute_error_mps"]["median"] == pytest.approx(1.0)
    above_five = cohorts["gt_speed_gt_5_mps"]
    assert above_five["eligible_direct_reference_frames"] == 0
    assert above_five["speed_absolute_error_mps"]["count"] == 0
    assert above_five["speed_absolute_error_mps"]["median"] is None


def test_confirmation_age_reports_null_for_unconfirmed_window(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    for frame in capture["frames"][:120]:
        frame["tracks"] = []

    report = evaluate_with_direct_truth(stage_b_evaluation, capture)
    confirmation = report["stratified_diagnostics"]["confirmation_age"]
    first_window = confirmation["windows"][0]
    assert first_window["first_S_meas_stamp_ns"] is not None
    assert first_window["first_matched_confirmed_S_track_stamp_ns"] is None
    assert first_window["confirmation_age_s"] is None
    assert confirmation["confirmed_window_count"] == 4
    assert confirmation["unconfirmed_or_unmeasured_window_count"] == 1
    assert confirmation["summary_s"]["count"] == 4
    assert confirmation["summary_s"]["median"] == pytest.approx(0.0)
    assert confirmation["summary_s"]["p95"] == pytest.approx(0.0)


def test_missing_direct_truth_fails_closed(
    stage_b_evaluation: dict,
) -> None:
    with pytest.raises(
        ContractError,
        match="direct speed truth is required.*fallback is disabled",
    ):
        evaluate(
            stage_b_evaluation,
            ideal_capture(stage_b_evaluation, "rosbag"),
            raw_observability=ideal_raw_observability(stage_b_evaluation),
        )


def test_reference_fixture_cannot_produce_accepted_evaluation(
    stage_b_evaluation: dict,
) -> None:
    report = evaluate(
        stage_b_evaluation,
        ideal_capture(stage_b_evaluation, "rosbag"),
        direct_speed_reference=ideal_direct_speed_reference(
            stage_b_evaluation,
            evidence_kind="fixture",
        ),
        raw_observability=ideal_raw_observability(stage_b_evaluation),
    )
    assert report["accepted"] is False
    assert report["evidence_status"] == "REFERENCE_NOT_ROSBAG"
    assert (
        "direct_speed_reference_rosbag_evidence_missing"
        in report["failures"]
    )


def test_direct_speed_alignment_is_linear_and_never_extrapolates() -> None:
    reference = DirectSpeedReference(
        samples=(
            DirectSpeedSample(stamp_ns=1_000_000_000, speed_mps=10.0),
            DirectSpeedSample(stamp_ns=1_100_000_000, speed_mps=14.0),
        ),
        provenance={"evidence_kind": "fixture"},
    )
    aligned, diagnostics = align_direct_speed_reference(
        reference,
        [1_050_000_000, 1_200_000_000],
        maximum_side_gap_s=0.10,
    )
    assert aligned == {1_050_000_000: pytest.approx(12.0)}
    assert diagnostics["interpolated_sample_count"] == 1
    assert diagnostics["unbracketed_frame_count"] == 1
    assert diagnostics["smoothing_applied"] is False
    assert diagnostics["differentiation_applied"] is False
    assert diagnostics["extrapolation_allowed"] is False


def test_conflicting_direct_speed_duplicate_stamp_fails_closed() -> None:
    reference = DirectSpeedReference(
        samples=(
            DirectSpeedSample(stamp_ns=1, speed_mps=10.0),
            DirectSpeedSample(stamp_ns=1, speed_mps=11.0),
        ),
        provenance={"evidence_kind": "fixture"},
    )
    with pytest.raises(ContractError, match="conflicting direct-speed"):
        align_direct_speed_reference(reference, [1])


def _tracked_object_array(
    *,
    speed_mps: float = 17.25,
    object_stamp_ns: int = 2_000_000_003,
    array_stamp_ns: int = 2_000_000_003,
) -> SimpleNamespace:
    def stamp(value: int) -> SimpleNamespace:
        return SimpleNamespace(
            sec=value // 1_000_000_000,
            nanosec=value % 1_000_000_000,
        )

    tracked = SimpleNamespace(
        header=SimpleNamespace(
            stamp=stamp(object_stamp_ns),
            frame_id="map",
            id=10,
            source=SOURCE_TRANSPONDER,
        ),
        velocity=SimpleNamespace(
            linear=SimpleNamespace(x=speed_mps),
        ),
    )
    return SimpleNamespace(stamp=stamp(array_stamp_ns), objects=[tracked])


def test_direct_speed_decoder_uses_velocity_linear_x() -> None:
    samples = decode_direct_speed_reference(
        _tracked_object_array(),
        target_id=10,
    )
    assert samples == [
        DirectSpeedSample(
            stamp_ns=2_000_000_003,
            speed_mps=pytest.approx(17.25),
        )
    ]


def test_direct_speed_decoder_rejects_stamp_mismatch() -> None:
    with pytest.raises(ContractError, match="stamp differs"):
        decode_direct_speed_reference(
            _tracked_object_array(object_stamp_ns=2_000_000_004),
            target_id=10,
        )


def test_fixture_can_never_be_accepted(stage_b_evaluation: dict) -> None:
    report = evaluate_with_direct_truth(
        stage_b_evaluation,
        ideal_capture(stage_b_evaluation, "fixture"),
    )
    assert report["accepted"] is False
    assert report["evidence_status"] == "FIXTURE_ONLY"
    assert "real_rosbag_evidence_missing" in report["failures"]
    assert report["section_v"]["verdict"] == "NOT_RUN"


def test_unpublished_tail_targets_are_project_not_engineering_gates(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    changed = 0
    for source, frame in zip(stage_b_evaluation["frames"], capture["frames"]):
        association = source.get("association")
        if (
            changed >= 50
            or not source["reference_resolved"]
            or not isinstance(association, dict)
            or not association["matched"]
            or not frame["tracks"]
        ):
            continue
        frame["tracks"][0]["map_x_m"] += 4.0
        frame["tracks"][0]["speed_mps"] += 6.0
        changed += 1
    assert changed == 50

    report = evaluate_with_direct_truth(stage_b_evaluation, capture)

    assert report["accepted"] is True
    assert report["failures"] == []
    acceptance = report["acceptance"]
    assert acceptance["engineering_failures"] == []
    assert set(acceptance["project_gate_shortfalls"]) == {
        "p95_position_error_m",
        "paired_tracking_p95_not_worse_than_raw",
        "p95_absolute_speed_error_mps",
    }
    assert acceptance["comparison_shortfalls_block_engineering"] is False
    assert (
        acceptance["comparison_thresholds_are_project_not_paper_values"]
        is True
    )
    assert report["section_v"]["verdict"] == "NOT_OBSERVABLE"
    assert report["paper_results"]["overall_status"] == "NOT_OBSERVABLE"


def test_open_world_extra_track_is_unresolved_not_false_positive(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    capture["frames"][0]["tracks"].append(
        {
            "track_id": 999,
            "lifecycle": "confirmed",
            "map_x_m": 1000.0,
            "map_y_m": 1000.0,
            "speed_mps": 5.0,
            "course_rad": 0.0,
            "yaw_rate_radps": 0.0,
            "age_iterations": 20,
            "total_hits": 10,
            "hits_in_window": 6,
            "history_size": 20,
            "consecutive_misses": 0,
            "associated": True,
            "kinematics_initialized": True,
            "source_index": 0,
            "innovation_squared": 0.0,
            "covariance": [
                1.0 if row == column else 0.0
                for row in range(5)
                for column in range(5)
            ],
            "position_covariance_trace": 2.0,
        }
    )
    report = evaluate_with_direct_truth(stage_b_evaluation, capture)
    open_world = report["open_world"]
    assert open_world["unresolved_confirmed_tracks"] == 1
    assert open_world["possible_uninstrumented_observation_vehicle"] == (
        "Tesla Cybertruck"
    )
    assert open_world["observation_status"] == (
        "POSSIBLE_NOT_SEMANTICALLY_CONFIRMED"
    )
    semantic = open_world["semantic_false_positive_probability"]
    assert semantic["status"] == "NOT_OBSERVABLE"
    assert semantic["value"] is None
    assert semantic["acceptance_gated"] is False
    assert report["accepted"] is True


def test_track_association_is_independent_fixed_5m_gate(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    first = next(
        index
        for index, frame in enumerate(capture["frames"])
        if frame["tracks"]
    )
    capture["frames"][first]["tracks"][0]["map_x_m"] += 5.01
    report = evaluate_with_direct_truth(stage_b_evaluation, capture)
    assert report["frames"][first]["S_ref"] is True
    assert report["frames"][first]["S_track"] is False
    assert report["open_world"]["unresolved_confirmed_tracks"] == 1


def test_lost_previous_id_is_fragmentation_not_unexpected_switch(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    pair = next(
        (first, second)
        for first, second in zip(
            range(len(capture["frames"]) - 1),
            range(1, len(capture["frames"])),
        )
        if capture["frames"][first]["tracks"]
        and capture["frames"][second]["tracks"]
        and first // 120 == second // 120
    )
    capture["frames"][pair[1]]["tracks"][0]["track_id"] = 12345
    report = evaluate_with_direct_truth(stage_b_evaluation, capture)
    assert report["id_continuity"]["consecutive_id_switches"] == 0
    assert report["id_continuity"]["fragmentations"] >= 1
    assert report["id_continuity"]["previous_not_alive"] >= 1
    assert (
        report["acceptance"]["checks"]["consecutive_id_switches"]["passed"]
        is True
    )
    assert report["accepted"] is True


def test_nearer_newcomer_does_not_steal_feasible_previous_id(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    first, second = next(
        (first, second)
        for first, second in zip(
            range(len(capture["frames"]) - 1),
            range(1, len(capture["frames"])),
        )
        if capture["frames"][first]["tracks"]
        and capture["frames"][second]["tracks"]
        and first // 120 == second // 120
    )
    old = capture["frames"][second]["tracks"][0]
    expected_old_id = old["track_id"]
    old["map_x_m"] += 1.0
    newcomer = copy.deepcopy(old)
    newcomer["track_id"] = 9999
    newcomer["map_x_m"] -= 1.0
    capture["frames"][second]["tracks"].append(newcomer)

    report = evaluate_with_direct_truth(stage_b_evaluation, capture)

    assert report["frames"][second]["matched_track_id"] == expected_old_id
    assert report["id_continuity"]["consecutive_id_switches"] == 0
    assert report["id_continuity"]["feasible_identity_kept"] >= 1


def test_capture_stamp_or_duplicate_id_tamper_fails_closed(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "fixture")
    stamps = [frame["stamp_ns"] for frame in stage_b_evaluation["frames"]]
    capture["frames"][0]["stamp_ns"] += 1
    with pytest.raises(ContractError, match="stamp mismatch"):
        validate_capture(capture, stamps)

    capture = ideal_capture(stage_b_evaluation, "fixture")
    first = next(frame for frame in capture["frames"] if frame["tracks"])
    first["tracks"].append(copy.deepcopy(first["tracks"][0]))
    with pytest.raises(ContractError, match="duplicate composite track ID"):
        validate_capture(capture, stamps)


def test_validate_capture_preserves_track_management_fields(
    stage_b_evaluation: dict,
) -> None:
    capture = ideal_capture(stage_b_evaluation, "fixture")
    stamps = [frame["stamp_ns"] for frame in stage_b_evaluation["frames"]]
    normalized = validate_capture(capture, stamps)
    track = next(frame["tracks"][0] for frame in normalized if frame["tracks"])

    assert track["associated"] is True
    assert track["consecutive_misses"] == 0
    assert track["age_iterations"] == 1
    assert track["total_hits"] == 1
    assert track["hits_in_window"] == 1
    assert track["history_size"] == 1
    assert track["kinematics_initialized"] is True
    assert track["source_index"] == 0
    assert track["innovation_squared"] == pytest.approx(0.0)
    assert len(track["covariance"]) == 25
    assert track["position_covariance_trace"] == pytest.approx(2.0)


def test_json_loader_forces_fixture_even_if_claimed_rosbag(
    tmp_path: Path, stage_b_evaluation: dict
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture), encoding="utf-8")
    loaded = load_fixture_capture(path)
    assert loaded["evidence_kind"] == "fixture"
    assert loaded["source_bag"] is None


def _formal_capture_binding_fixture(
    tmp_path: Path,
    *,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> tuple[Path, dict, dict, dict, dict]:
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    evidence_scope = (
        "DEVELOPMENT_ONLY"
        if profile.development_only
        else "SEALED_ACCEPTANCE_INPUT"
    )
    stage_b_bag = (tmp_path / "stage_b_input").resolve()
    track_bag = (tmp_path / "stage_c_output").resolve()
    binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    stage_b_files = [
        {
            "relative_path": "metadata.yaml",
            "size_bytes": 11,
            "sha256": "1" * 64,
        },
        {
            "relative_path": "stage_b_0.mcap",
            "size_bytes": 29,
            "sha256": "2" * 64,
        },
    ]
    canonical_stage_b_files = hashlib.sha256(
        json.dumps(
            stage_b_files, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    stage_b_manifest = {
        "result_binding": dict(binding),
        "result_bag": {
            "path": str(stage_b_bag),
            "aggregate_sha256": profile.aggregate_sha256,
            "file_count": len(stage_b_files),
            "total_size_bytes": 40,
            "files": copy.deepcopy(stage_b_files),
        },
    }
    windows = [
        {
            "index": index,
            "start_stamp_ns": index * 10_000 + 1,
            "end_stamp_ns": index * 10_000 + profile.frames_per_window,
            "frame_count": profile.frames_per_window,
            "S_ref": profile.s_ref_by_window[index],
            "S_meas": profile.s_meas_by_window[index],
        }
        for index in range(profile.windows)
    ]
    stage_b_contract = {
        "result_binding": dict(binding),
        "sets": {
            "S_all": profile.frames,
            "S_ref": profile.s_ref,
            "S_meas": profile.s_meas,
        },
        "windows": windows,
        "forward_gap_ns": [9_000] * profile.forward_gap_resets,
    }
    topic_counts = {
        topic: profile.frames
        for topic in (
            INPUT_TOPIC,
            *PASS_THROUGH_TOPICS,
            *DEFAULT_OUTPUT_TOPICS,
        )
    }
    topic_counts["/clock"] = 1234
    detection_fields = (
        SCAN_END_DETECTION_POINT_FIELDS
        if profile.temporal_contract == "scan-end-offset-v1"
        else LEGACY_DETECTION_POINT_FIELDS
    )
    detection_step = (
        SCAN_END_DETECTION_POINT_STEP
        if profile.temporal_contract == "scan-end-offset-v1"
        else LEGACY_DETECTION_POINT_STEP
    )
    detection_schema = {
        "frame_id": "base_link",
        "point_step": detection_step,
        "fields": [list(field) for field in detection_fields],
    }
    if profile.temporal_contract == "scan-end-offset-v1":
        detection_schema["temporal_contract"] = profile.temporal_contract
    track_schema = {
        "frame_id": "map",
        "point_step": TRACK_POINT_STEP,
        "fields": [list(field) for field in CAPTURE_TRACK_POINT_FIELDS],
    }
    output_identity = {
        "path": str(track_bag),
        "files": [
            {
                "path": "metadata.yaml",
                "size_bytes": 13,
                "sha256": "3" * 64,
            },
            {
                "path": "stage_c_0.mcap",
                "size_bytes": 31,
                "sha256": "4" * 64,
            },
        ],
        "aggregate_sha256": "5" * 64,
        "total_size_bytes": 44,
    }
    capture = {
        "schema_version": 1,
        "artifact_kind": STAGE_C_CAPTURE_ARTIFACT_KIND,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_completed": True,
        "capture_role": "formal_evaluation",
        "contract_profile": profile.name,
        "evidence_scope": evidence_scope,
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "accepted_for_evaluation": not profile.development_only,
        "stage_c_accepted": False,
        "input": {
            "stage_b_bag": str(stage_b_bag),
            "result_binding": dict(binding),
            "verified_bag_identity": {
                "path": str(stage_b_bag),
                "file_count": len(stage_b_files),
                "total_size_bytes": 40,
                "files": copy.deepcopy(stage_b_files),
                "canonical_manifest_sha256": canonical_stage_b_files,
                "hash_kind": "full-file SHA-256",
                "matches_accepted_manifest": True,
                "accepted_aggregate_sha256": profile.aggregate_sha256,
            },
            "frame_topic": INPUT_TOPIC,
            "pass_through_topics": list(PASS_THROUGH_TOPICS),
            "temporal_contract": profile.temporal_contract,
        },
        "expected": {
            "frames": profile.frames,
            "windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
            "stage_b_temporal_contract": profile.temporal_contract,
            "output_topics": list(DEFAULT_OUTPUT_TOPICS),
            "repetitions": 1,
            "capture_frames": profile.frames,
        },
        "frozen_sets": stage_b_contract["sets"],
        "windows": windows,
        "forward_gap_ns": stage_b_contract["forward_gap_ns"],
        "execution": {
            "repetitions": 1,
            "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[
                "formal_evaluation"
            ],
            "player_delay_s": 2.0,
        },
        "replay_contract": {
            "capture_role": "formal_evaluation",
            "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[
                "formal_evaluation"
            ],
            "repetitions": 1,
            "player_delay_s": 2.0,
            "expected_frames_per_repetition": profile.frames,
            "expected_capture_frames": profile.frames,
        },
        "topic_counts": topic_counts,
        "content_contract": {
            "validated": True,
            "validated_before_output_bag_identity": True,
            "contract_profile": profile.name,
            "temporal_contract": profile.temporal_contract,
            "evidence_scope": evidence_scope,
            "canonical_scope": "synchronous_1_to_1_tracking_outputs",
            "excluded_engineering_smoke_topics": [
                "/lidar_detection/primary_track_available",
                "/lidar_detection/tracked_vehicles_prediction",
            ],
            "topic_types": dict(sorted(CANONICAL_TOPIC_TYPES.items())),
            "topic_counts": dict(sorted(topic_counts.items())),
            "stamped_frame_topics": list(STAMPED_FRAME_TOPICS),
            "stamped_sequences_equal": True,
            "semantic_epoch_sha256": [profile.semantic_stamp_sha256],
            "clock_backward_jumps": 0,
            "pointcloud_schemas": {
                INPUT_TOPIC: detection_schema,
                DEFAULT_OUTPUT_TOPICS[0]: track_schema,
                DEFAULT_OUTPUT_TOPICS[1]: track_schema,
            },
            "primary_disabled_contract": {
                "primary_speed_all_nan": True,
                "diagnostic_frames": profile.frames,
                "primary_selection": "disabled",
                "primary_available": False,
                "primary_output_frames": 0,
                "primary_truth_assisted": False,
            },
        },
        "output_bag": str(track_bag),
        "output_bag_identity": output_identity,
    }
    return (
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        output_identity,
    )


def test_formal_capture_binding_accepts_distinct_stage_c_output_bag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        output_identity,
    ) = _formal_capture_binding_fixture(tmp_path)
    observed_paths: list[Path] = []

    def identify(path: Path) -> dict:
        observed_paths.append(path)
        return output_identity

    monkeypatch.setattr(evaluator_module, "bag_identity", identify)
    result = verify_stage_c_capture_binding(
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
    )

    assert track_bag != Path(capture["input"]["stage_b_bag"])
    assert observed_paths == [track_bag]
    assert result["validated"] is True
    assert result["stage_b_result_binding"] == stage_b_contract[
        "result_binding"
    ]
    assert result["output_bag_identity"] == output_identity


def test_development_scan_end_capture_uses_same_fail_closed_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract_name = "laguna-jul26-run2-range100-dev-v1"
    if contract_name not in STAGE_B_CONTRACT_PROFILES:
        pytest.skip("run2 Stage-B development profile is not registered")
    (
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        output_identity,
    ) = _formal_capture_binding_fixture(
        tmp_path,
        contract_name=contract_name,
    )
    monkeypatch.setattr(
        evaluator_module, "bag_identity", lambda path: output_identity
    )

    result = verify_stage_c_capture_binding(
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        contract_name=contract_name,
    )

    assert result["validated"] is True
    assert result["contract_profile"] == contract_name
    assert capture["accepted_for_evaluation"] is False
    assert capture["content_contract"]["pointcloud_schemas"][INPUT_TOPIC][
        "temporal_contract"
    ] == "scan-end-offset-v1"


@pytest.mark.parametrize(
    ("tamper", "message"),
    (
        ("incomplete", "schema/status/profile"),
        ("profile", "schema/status/profile"),
        ("content", "content contract"),
        ("stage_b_binding", "Stage-B result binding"),
        ("stage_b_files", "verified files"),
        ("output_path", "differs from capture output_bag"),
    ),
)
def test_formal_capture_binding_rejects_manifest_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    message: str,
) -> None:
    (
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        output_identity,
    ) = _formal_capture_binding_fixture(tmp_path)
    if tamper == "incomplete":
        capture["capture_completed"] = False
    elif tamper == "profile":
        capture["contract_profile"] = "other-profile"
    elif tamper == "content":
        capture["content_contract"]["validated"] = False
    elif tamper == "stage_b_binding":
        capture["input"]["result_binding"]["aggregate_sha256"] = "0" * 64
    elif tamper == "stage_b_files":
        capture["input"]["verified_bag_identity"]["files"][0][
            "sha256"
        ] = "0" * 64
    elif tamper == "output_path":
        capture["output_bag"] = str(tmp_path / "different_output")
    monkeypatch.setattr(
        evaluator_module, "bag_identity", lambda path: output_identity
    )

    with pytest.raises(ContractError, match=message):
        verify_stage_c_capture_binding(
            track_bag,
            capture,
            stage_b_manifest,
            stage_b_contract,
        )


def test_formal_capture_binding_rejects_live_track_bag_identity_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        output_identity,
    ) = _formal_capture_binding_fixture(tmp_path)
    changed_identity = copy.deepcopy(output_identity)
    changed_identity["files"][1]["sha256"] = "0" * 64
    monkeypatch.setattr(
        evaluator_module, "bag_identity", lambda path: changed_identity
    )

    with pytest.raises(ContractError, match="live Stage-C track bag identity"):
        verify_stage_c_capture_binding(
            track_bag,
            capture,
            stage_b_manifest,
            stage_b_contract,
        )


def test_formal_capture_binding_rejects_noncanonical_track_topic(
    tmp_path: Path,
) -> None:
    (
        track_bag,
        capture,
        stage_b_manifest,
        stage_b_contract,
        _,
    ) = _formal_capture_binding_fixture(tmp_path)

    with pytest.raises(ContractError, match="requires canonical topics"):
        verify_stage_c_capture_binding(
            track_bag,
            capture,
            stage_b_manifest,
            stage_b_contract,
            track_topic="/other/tracks",
        )


def test_cli_requires_explicit_reference_bag_and_topic(
    tmp_path: Path,
) -> None:
    base = [
        "--stage-b-manifest",
        str(MANIFEST_PATH),
        "--stage-b-evaluation",
        str(EVALUATION_PATH),
        "--track-capture-json",
        str(tmp_path / "capture.json"),
        "--output",
        str(tmp_path / "evaluation.json"),
    ]
    with pytest.raises(SystemExit):
        argument_parser().parse_args(base)
    with pytest.raises(SystemExit):
        argument_parser().parse_args(
            [*base, "--reference-bag", str(tmp_path / "reference.mcap")]
        )
    parsed = argument_parser().parse_args(
        [
            *base,
            "--reference-bag",
            str(tmp_path / "reference.mcap"),
            "--reference-topic",
            "/perception/tracked_objects",
        ]
    )
    assert parsed.reference_topic == "/perception/tracked_objects"
    assert parsed.capture_manifest is None
    assert parsed.minimum_raw_observable_post_cold_start_recall == 0.75
    assert parsed.maximum_raw_observable_missed_run_frames == 10
    assert parsed.maximum_canonical_coasting_misses == 7
    assert (
        parsed.maximum_canonical_reappearances_after_hidden_gap == 0
    )
    assert parsed.minimum_raw_observable_window_scans == 30


def test_cli_requires_capture_manifest_only_for_real_track_bag(
    tmp_path: Path,
) -> None:
    common = [
        "--stage-b-manifest",
        str(tmp_path / "stage_b_manifest.json"),
        "--stage-b-evaluation",
        str(tmp_path / "stage_b_evaluation.json"),
        "--reference-bag",
        str(tmp_path / "reference.mcap"),
        "--reference-topic",
        "/perception/tracked_objects",
        "--output",
        str(tmp_path / "evaluation.json"),
    ]
    assert main(
        [
            *common,
            "--track-bag",
            str(tmp_path / "tracks"),
        ]
    ) == 1
    assert main(
        [
            *common,
            "--track-capture-json",
            str(tmp_path / "fixture.json"),
            "--capture-manifest",
            str(tmp_path / "capture.json"),
        ]
    ) == 1

    parsed_fixture = argument_parser().parse_args(
        [
            *common,
            "--track-capture-json",
            str(tmp_path / "fixture.json"),
        ]
    )
    assert parsed_fixture.capture_manifest is None


def test_cli_fixture_emits_report_but_returns_not_accepted(
    tmp_path: Path,
    stage_b_evaluation: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture_path = tmp_path / "capture.json"
    output = tmp_path / "evaluation.json"
    capture_path.write_text(
        json.dumps(ideal_capture(stage_b_evaluation, "rosbag")),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        evaluator_module,
        "read_direct_speed_reference_bag",
        lambda *args, **kwargs: ideal_direct_speed_reference(
            stage_b_evaluation
        ),
    )
    monkeypatch.setattr(
        evaluator_module,
        "load_bound_raw_observability",
        lambda *args, **kwargs: ideal_raw_observability(stage_b_evaluation),
    )
    code = main(
        [
            "--stage-b-manifest",
            str(MANIFEST_PATH),
            "--stage-b-evaluation",
            str(EVALUATION_PATH),
            "--stage-b-handoff",
            str(tmp_path / "stage_b_handoff.json"),
            "--track-capture-json",
            str(capture_path),
            "--reference-bag",
            str(tmp_path / "reference.mcap"),
            "--reference-topic",
            "/perception/tracked_objects",
            "--output",
            str(output),
        ]
    )
    assert code == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["accepted"] is False
    assert report["evidence_status"] == "FIXTURE_ONLY"
    assert report["open_world"]["semantic_false_positive_probability"][
        "status"
    ] == "NOT_OBSERVABLE"


@pytest.mark.parametrize(
    "contract_name",
    (
        "development-formal8-v2",
        "development-fresh5-v3",
    ),
)
def test_development_cli_emits_only_development_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contract_name: str,
) -> None:
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    if (
        profile.manifest_relative_path is None
        or profile.evaluation_relative_path is None
        or not (ROOT / profile.manifest_relative_path).is_file()
        or not (ROOT / profile.evaluation_relative_path).is_file()
    ):
        pytest.skip(f"optional {contract_name} evaluator artifacts are absent")
    stage_b_evaluation = json.loads(
        (ROOT / profile.evaluation_relative_path).read_text(encoding="utf-8")
    )
    capture_path = tmp_path / f"{contract_name}_capture.json"
    output = tmp_path / f"{contract_name}_evaluation.json"
    capture_path.write_text(
        json.dumps(ideal_capture(stage_b_evaluation, "rosbag")),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        evaluator_module,
        "read_direct_speed_reference_bag",
        lambda *args, **kwargs: ideal_direct_speed_reference(
            stage_b_evaluation
        ),
    )

    code = main(
        [
            "--contract",
            contract_name,
            "--stage-b-manifest",
            str(ROOT / profile.manifest_relative_path),
            "--stage-b-evaluation",
            str(ROOT / profile.evaluation_relative_path),
            "--track-capture-json",
            str(capture_path),
            "--reference-bag",
            str(tmp_path / "reference.mcap"),
            "--reference-topic",
            "/perception/tracked_objects",
            "--output",
            str(output),
        ]
    )
    assert code == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["contract_profile"] == contract_name
    assert report["evidence_status"] == "DEVELOPMENT_ONLY"
    assert report["formal_acceptance_eligible"] is False
    assert report["accepted"] is False


def test_velocity_thresholds_are_project_gates_not_paper_values() -> None:
    thresholds = Thresholds()
    assert thresholds.maximum_median_absolute_speed_error_mps == 1.5
    assert thresholds.maximum_p95_absolute_speed_error_mps == 3.0
    assert thresholds.minimum_raw_observable_post_cold_start_recall == 0.75
    assert thresholds.maximum_raw_observable_missed_run_frames == 10
    assert thresholds.minimum_raw_observable_window_scans == 30
    assert thresholds.maximum_canonical_coasting_misses == 7
    assert thresholds.maximum_canonical_reappearances_after_hidden_gap == 0


def _track_cloud(
    *, lifecycle: int = 1, kinematics_initialized: int = 1
) -> SimpleNamespace:
    data = bytearray(TRACK_POINT_STEP)
    struct.pack_into("<fff", data, 0, 1.25, -2.5, 0.0)
    struct.pack_into("<II", data, 12, 7, 42)
    struct.pack_into("<fff", data, 20, 12.0, 0.25, -0.1)
    struct.pack_into(
        "<IIIIIIII",
        data,
        32,
        lifecycle,
        20,
        10,
        6,
        20,
        0,
        1,
        kinematics_initialized,
    )
    struct.pack_into("<i", data, 64, 3)
    struct.pack_into("<f", data, 68, 1.5)
    covariance = [
        1.0 if row == column else 0.0
        for row in range(5)
        for column in range(5)
    ]
    struct.pack_into("<25f", data, 72, *covariance)
    struct.pack_into("<f", data, 172, 2.0)
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=123, nanosec=456),
            frame_id="map",
        ),
        height=1,
        width=1,
        fields=[
            SimpleNamespace(
                name=name,
                offset=offset,
                datatype=datatype,
                count=count,
            )
            for name, offset, datatype, count in TRACK_POINT_FIELDS
        ],
        is_bigendian=False,
        point_step=TRACK_POINT_STEP,
        row_step=TRACK_POINT_STEP,
        data=data,
        is_dense=True,
    )


def test_pointcloud_wire_schema_decodes_composite_id() -> None:
    stamp, tracks = decode_track_cloud(
        _track_cloud(), expected_lifecycle="confirmed"
    )
    assert stamp == 123_000_000_456
    assert len(tracks) == 1
    assert tracks[0]["track_uid"] == "7:42"
    assert tracks[0]["lifecycle"] == "confirmed"
    assert tracks[0]["position_covariance_trace"] == 2.0


def test_pointcloud_wire_schema_fails_closed() -> None:
    cloud = _track_cloud(lifecycle=0)
    with pytest.raises(ContractError, match="contains tentative"):
        decode_track_cloud(cloud, expected_lifecycle="confirmed")

    cloud = _track_cloud(kinematics_initialized=0)
    with pytest.raises(ContractError, match="lacks robust"):
        decode_track_cloud(cloud, expected_lifecycle="confirmed")

    cloud = _track_cloud()
    cloud.fields[0].offset = 4
    with pytest.raises(ContractError, match="fields differ"):
        decode_track_cloud(cloud)
