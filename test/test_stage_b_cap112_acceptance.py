from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
ADDENDUM_PATH = ROOT / "docs" / "stage_b_cap112_acceptance_addendum.json"
sys.path.insert(0, str(ROOT / "scripts"))

from run_stage_c_windows import (  # noqa: E402
    SCAN_END_TEMPORAL_CONTRACT,
    STAGE_B_CONTRACT_PROFILES,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound_json(binding: dict) -> dict | None:
    path = ROOT / binding["path"]
    assert re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])
    assert binding["size_bytes"] > 0
    if not path.exists():
        return None
    assert path.stat().st_size == binding["size_bytes"]
    assert _sha256(path) == binding["sha256"]
    return _load_json(path)


def _nested(document: dict, dotted_name: str):
    value = document
    for component in dotted_name.split("."):
        value = value[component]
    return value


@pytest.fixture(scope="module")
def addendum() -> dict:
    return _load_json(ADDENDUM_PATH)


def test_verdict_is_narrow_and_does_not_hide_section_v_shortfall(
    addendum: dict,
) -> None:
    assert addendum["status"] == "PASS"
    assert addendum["engineering_checkpoint_passed"] is True
    assert addendum["commit_allowed"] is True
    assert addendum["blocking_failures"] == []
    assert addendum["stage_b_overall_completed"] is False
    assert addendum["section_v_verdict"] == "COMPARISON_SHORTFALL"
    assert addendum["section_v_reproduced"] is False
    assert set(addendum["comparison_shortfalls"]) == {
        "overall_recall",
        "tracking_probability",
    }


def test_online_algorithm_uses_neither_gt_nor_scene_count_cap(
    addendum: dict,
) -> None:
    safety = addendum["online_safety_contract"]
    assert safety["ground_truth_usage"] == "OFFLINE_EVALUATION_ONLY"
    assert safety["ground_truth_enters_online_algorithm"] is False
    assert safety["online_target_count_cap_applied"] is False
    assert safety["cybertruck_ground_truth_available"] is False
    assert safety["outside_id10_outputs_are_semantic_false_positives"] is False
    assert addendum["scene_audit"]["maximum_is_an_online_cap"] is False


def test_runtime_config_and_scan_end_profile_are_bound(
    addendum: dict,
) -> None:
    runtime = addendum["runtime_binding"]
    binding = runtime["vehicle_detection_config"]
    path = ROOT / binding["path"]
    assert addendum["historical_snapshot"] is True
    assert addendum["superseded_by"] == "docs/stage_b_acceptance.json"
    assert re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])
    assert binding["size_bytes"] > 0
    # This addendum seals the earlier 1.12L experiment.  The current shared
    # run1/run2 Stage-B cycle has its own binding and must not rewrite the
    # historical hash in place.
    current = _load_json(ROOT / addendum["superseded_by"])
    current_binding = current["runtime_binding"]
    assert path.stat().st_size == current_binding[
        "vehicle_detection_config_size_bytes"
    ]
    assert _sha256(path) == current_binding[
        "vehicle_detection_config_sha256"
    ]

    parameters = yaml.safe_load(path.read_text(encoding="utf-8"))[
        "laguna_vehicle_detection"
    ]["ros__parameters"]
    for name, expected in runtime["policy_parameters"].items():
        actual = _nested(parameters, name)
        if isinstance(expected, float):
            assert actual == pytest.approx(expected)
        else:
            assert actual == expected

    result = addendum["five_window_replay"]["result_binding"]
    profile = STAGE_B_CONTRACT_PROFILES[result["contract_profile"]]
    assert profile.development_only is False
    assert profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    assert profile.aggregate_sha256 == result["aggregate_sha256"]
    assert profile.semantic_stamp_sha256 == (
        result["semantic_stamp_sha256"]
    )
    assert profile.s_ref == 588
    assert profile.s_meas == 390
    assert profile.s_meas_by_window == (120, 10, 30, 112, 118)


def test_optional_five_window_artifacts_match_the_sealed_metrics(
    addendum: dict,
) -> None:
    replay = addendum["five_window_replay"]
    capture = _bound_json(replay["capture_report"])
    manifest = _bound_json(replay["result_manifest"])
    stage_b = _bound_json(replay["stage_b_evaluation"])
    stage_c = _bound_json(replay["stage_c_evaluation"])
    scene = _bound_json(replay["stage_c_scene_audit"])
    if not all(
        item is not None
        for item in (capture, manifest, stage_b, stage_c, scene)
    ):
        pytest.skip("ignored local replay artifacts are unavailable")

    assert capture["accepted"] is True
    assert capture["capture_completed"] is True
    assert capture["execution_status"] == "CAPTURE_COMPLETE"
    required_topics = capture["runtime_binding"]["recorded_output_topics"]
    assert len(required_topics) == 17
    assert {
        capture["topic_counts"][topic] for topic in required_topics
    } == {600}
    assert capture["runtime_binding"]["vehicle_detection_config"][
        "sha256"
    ] == addendum["runtime_binding"]["vehicle_detection_config"]["sha256"]

    result_binding = replay["result_binding"]
    assert manifest["accepted"] is True
    assert manifest["result_binding"]["aggregate_sha256"] == (
        result_binding["aggregate_sha256"]
    )
    assert manifest["result_binding"]["semantic_stamp_sha256"] == (
        result_binding["semantic_stamp_sha256"]
    )
    assert manifest["semantic_contract"]["frame_count"] == 600
    assert [item["frame_count"] for item in manifest["semantic_contract"][
        "windows"
    ]] == [120] * 5

    expected_b = addendum["stage_b_result"]
    assert stage_b["association"]["matched"] == expected_b["S_meas"]
    assert stage_b["association"]["recall"] == pytest.approx(
        expected_b["overall_recall"]
    )
    assert stage_b["near_abs_x_le_40_m"]["matched"] == (
        expected_b["near_abs_x_le_40_m"]["matched"]
    )
    assert stage_b["pose"]["position_error_m"]["median"] == pytest.approx(
        expected_b["position_error_m"]["median"]
    )
    assert stage_b["acceptance"]["failures"] == ["overall_recall"]

    expected_c = addendum["stage_c_result"]
    assert stage_c["accepted"] is True
    assert stage_c["failures"] == []
    assert stage_c["scan_sets"]["S_pair"]["scans"] == expected_c["S_pair"]
    assert stage_c["scan_sets"]["S_track"]["scans"] == expected_c["S_track"]
    assert stage_c["scan_sets"]["S_speed"]["scans"] == expected_c["S_speed"]
    assert stage_c["figure_12"]["tracking"]["map_radial_error_m"][
        "median"
    ] == pytest.approx(expected_c["position_error_m"]["median"])
    assert stage_c["figure_12"]["tracking"][
        "velocity_absolute_error_mps"
    ]["p95"] == pytest.approx(expected_c["absolute_speed_error_mps"]["p95"])
    assert stage_c["id_continuity"]["consecutive_id_switches"] == 0
    assert stage_c["id_continuity"]["fragmentations"] == 0

    assert scene["scope"]["online_target_cap_applied"] is False
    assert scene["target_count"]["histogram"] == (
        addendum["scene_audit"]["canonical_target_count_histogram"]
    )
    assert scene["target_count"]["maximum_per_frame"] == 2
    assert scene["open_world_unresolved"][
        "semantic_false_positive_rate_available"
    ] is False


def test_candidate_changes_exactly_one_stage_b_output_frame(
    addendum: dict,
) -> None:
    baseline = _bound_json(
        addendum["baseline_binding"]["stage_b_evaluation"]
    )
    candidate = _bound_json(
        addendum["five_window_replay"]["stage_b_evaluation"]
    )
    if baseline is None or candidate is None:
        pytest.skip("ignored local comparison artifacts are unavailable")

    baseline_by_stamp = {
        frame["stamp_ns"]: frame for frame in baseline["frames"]
    }
    candidate_by_stamp = {
        frame["stamp_ns"]: frame for frame in candidate["frames"]
    }
    assert baseline_by_stamp.keys() == candidate_by_stamp.keys()
    changed = [
        stamp
        for stamp in baseline_by_stamp
        if baseline_by_stamp[stamp]["detection_count"]
        != candidate_by_stamp[stamp]["detection_count"]
    ]
    delta = addendum["bounded_delta_vs_motion_guard_raw5_v4"]
    assert changed == [delta["recovered_stamp_ns"]]

    stamp = changed[0]
    assert baseline_by_stamp[stamp]["detection_count"] == 0
    assert baseline_by_stamp[stamp]["association"]["matched"] is False
    assert candidate_by_stamp[stamp]["detection_count"] == 1
    assert candidate_by_stamp[stamp]["association"]["matched"] is True
    assert candidate_by_stamp[stamp]["association"][
        "position_error_m"
    ] == pytest.approx(delta["recovered_position_error_m"])

    assert baseline["association"]["matched"] == 389
    assert candidate["association"]["matched"] == 390
    assert baseline["id10_excluded_candidate_proxy"]["detections"] == 731
    assert candidate["id10_excluded_candidate_proxy"]["detections"] == 731
    assert baseline["target_family"]["fragmentation_proxy_count"] == 13
    assert candidate["target_family"]["fragmentation_proxy_count"] == 13


def test_observability_limit_is_not_misrepresented_as_tuning_failure(
    addendum: dict,
) -> None:
    limit = addendum["raw_observability_limit"]
    assert limit["raw_narrow_roi_observable"] == 398
    assert limit["matched_without_narrow_roi_return"] == 5
    assert limit["perfect_observable_union_ceiling"]["matched"] == 403
    assert limit["perfect_observable_union_ceiling"][
        "recall"
    ] == pytest.approx(403 / 588)
    assert limit["perfect_observable_union_ceiling"]["recall"] < 0.70
    assert "cannot create measurements" in limit["relative_speed_filter_limit"]


def test_recorder_free_replay_has_no_backend_gap(addendum: dict) -> None:
    live = addendum["recorder_free_live_replay"]
    assert live["result_bag_created"] is False
    assert live["expected_semantic_frames"] == 600
    assert live["observed_topics"] == 10
    assert live["all_topic_counts"] == 600
    assert live["all_diagnostic_max_levels"] == 0
    assert live["semantic_interval_ms"]["samples"] == 599
    assert live["semantic_interval_ms"]["nonpositive"] == 0
    assert live["semantic_interval_ms"]["gaps_gt_150ms"] == 0
    assert live["maximum_wall_arrival_gap_ms_across_topics"] < 150.0
    assert live["wall_arrival_gaps_gt_150ms_across_topics"] == 0
