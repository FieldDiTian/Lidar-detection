from __future__ import annotations

import copy
import json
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
    Thresholds,
    align_direct_speed_reference,
    argument_parser,
    decode_direct_speed_reference,
    decode_track_cloud,
    evaluate,
    load_fixture_capture,
    main,
    validate_capture,
)
from run_stage_c_windows import (
    DEFAULT_STAGE_B_CONTRACT,
    EXPECTED_FRAMES,
    EXPECTED_S_MEAS,
    EXPECTED_S_REF,
    EXPECTED_STAGE_B_AGGREGATE_SHA256,
    EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH,
    EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH,
    EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    STAGE_B_CONTRACT_PROFILES,
)


DIRECT_SPEED_MPS = 12.5


MANIFEST_PATH = ROOT / EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH
EVALUATION_PATH = ROOT / EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH
pytestmark = pytest.mark.skipif(
    not (MANIFEST_PATH.is_file() and EVALUATION_PATH.is_file()),
    reason=(
        "optional recorded Stage-B evaluator artifacts are absent; "
        "recorded-data regression tests are opt-in"
    ),
)


@pytest.fixture(scope="module")
def stage_b_evaluation() -> dict:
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


def evaluate_with_direct_truth(
    stage_b_evaluation: dict,
    capture: dict,
) -> dict:
    return evaluate(
        stage_b_evaluation,
        capture,
        direct_speed_reference=ideal_direct_speed_reference(
            stage_b_evaluation
        ),
    )


def test_ideal_real_capture_passes_engineering_but_carries_shortfall(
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
        "comparison_check_names"
    ]
    assert "tracking_probability" not in report["acceptance"][
        "engineering_check_names"
    ]
    assert report["figure_12"]["paired_selection"] == "S_pair only"
    assert report["figure_12"]["tracking"][
        "map_radial_error_m"
    ]["count"] == EXPECTED_S_MEAS
    assert report["section_v"]["verdict"] == "COMPARISON_SHORTFALL"
    assert report["section_v"]["stage_b_shortfall_carried_forward"] is True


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

    report = evaluate_with_direct_truth(stage_b_evaluation, capture)
    assert report["accepted"] is True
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


def test_unpublished_tail_targets_are_comparison_not_engineering_gates(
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
    assert set(acceptance["comparison_shortfalls"]) == {
        "p95_position_error_m",
        "paired_tracking_p95_not_worse_than_raw",
        "p95_absolute_speed_error_mps",
    }
    assert acceptance["comparison_shortfalls_block_engineering"] is False
    assert (
        acceptance["comparison_thresholds_are_project_not_paper_values"]
        is True
    )
    assert report["section_v"]["verdict"] == "COMPARISON_SHORTFALL"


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
    code = main(
        [
            "--stage-b-manifest",
            str(MANIFEST_PATH),
            "--stage-b-evaluation",
            str(EVALUATION_PATH),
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
