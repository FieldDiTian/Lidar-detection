from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = (
    ROOT / "docs" / "stage_c_motion_guard_acceptance_addendum.json"
)
sys.path.insert(0, str(ROOT / "scripts"))

from run_stage_c_windows import (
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


def _assert_bound_file(binding: dict) -> Path:
    path = ROOT / binding["path"]
    assert path.is_file()
    assert path.stat().st_size == binding["size_bytes"]
    assert _sha256(path) == binding["sha256"]
    return path


@pytest.fixture(scope="module")
def report() -> dict:
    return _load_json(REPORT_PATH)


def test_checkpoint_scope_is_honest_and_does_not_inherit_full_pass(
    report: dict,
) -> None:
    assert report["schema_version"] == 1
    assert report["report_kind"] == (
        "stage_c_motion_guard_acceptance_addendum"
    )
    assert report["status"] == "PASS"
    assert report["engineering_checkpoint_passed"] is True
    assert report["commit_allowed"] is True
    assert report["blocking_failures"] == []
    assert report["stage_b_overall_completed"] is False
    assert report["section_v_verdict"] == "COMPARISON_SHORTFALL"
    assert report["section_v_reproduced"] is False
    assert report["final_pipeline_acceptance_passed"] is False
    assert report["frontend_accepted"] is False

    scope = report["scope"]
    assert scope["online_ground_truth_used"] is False
    assert scope["online_transponder_used"] is False
    assert scope["canonical_target_count_cap_applied"] is False
    assert scope["cybertruck_ground_truth_available"] is False
    assert scope["unmatched_semantic_false_positive_rate_available"] is False
    assert scope["ui_selected_legacy_maximum_two_outside_scope"] is True


def test_historical_runtime_binding_and_current_policy_are_explicit(
    report: dict,
) -> None:
    runtime = report["runtime_binding"]
    assert report["historical_snapshot"] is True
    assert report["superseded_by"] == "docs/stage_c_acceptance.json"
    historical_config = runtime["target_tracking_config"]
    assert re.fullmatch(r"[0-9a-f]{64}", historical_config["sha256"])
    assert historical_config["size_bytes"] > 0
    parameters = yaml.safe_load(
        (ROOT / historical_config["path"]).read_text(
            encoding="utf-8"
        )
    )["laguna_target_tracking"]["ros__parameters"]["tracker"]

    for relative_path, binding in runtime["algorithm_sources"].items():
        path = ROOT / relative_path
        assert path.is_file()
        assert binding["size_bytes"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])

    contract = report["algorithm_contract"]
    assert parameters["canonical_reportability"]["motion"] == {
        "minimum_point_count": 3,
        "minimum_samples": 8,
        "minimum_span_s": pytest.approx(0.5),
        "maximum_sample_gap_s": pytest.approx(0.2),
        "minimum_speed_mps": pytest.approx(2.0),
        "maximum_model_residual_m": pytest.approx(1.25),
        "required_consecutive_fits": 2,
    }
    assert parameters["canonical_conflict_suppression"] == {
        "enabled": True,
        "maximum_center_distance_m": pytest.approx(2.25),
        "maximum_lateral_separation_m": pytest.approx(1.8),
        "minimum_speed_mps": pytest.approx(2.0),
        "maximum_speed_difference_mps": pytest.approx(3.0),
        "maximum_course_difference_rad": pytest.approx(
            0.2617993877991494
        ),
        "minimum_age_difference_iterations": 5,
    }
    assert contract["canonical_conflict_defense"][
        "target_count_limited"
    ] is False
    assert contract["canonical_conflict_defense"][
        "live_v4_triggered_track_frames"
    ] == 0
    assert "synthetic" in contract["canonical_conflict_defense"][
        "evidence_limit"
    ]


def test_registered_v4_profile_exactly_binds_fresh_result(
    report: dict,
) -> None:
    replay = report["fresh_live_replay"]
    profile = STAGE_B_CONTRACT_PROFILES[replay["contract_profile"]]
    binding = replay["result_binding"]

    assert profile.name == "motion-guard-raw5-v4"
    assert profile.development_only is False
    assert profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    assert profile.aggregate_sha256 == binding["aggregate_sha256"]
    assert profile.semantic_stamp_sha256 == (
        binding["semantic_stamp_sha256"]
    )
    assert profile.frames == 600
    assert profile.windows == 5
    assert profile.frames_per_window == 120
    assert profile.forward_gap_resets == 4
    assert profile.s_ref == 588
    assert profile.s_meas == 389
    assert profile.s_ref_by_window == (120, 116, 118, 114, 120)
    assert profile.s_meas_by_window == (120, 10, 30, 111, 118)


def test_optional_live_artifacts_match_every_bound_hash_and_metric(
    report: dict,
) -> None:
    replay = report["fresh_live_replay"]
    bindings = {
        name: replay[name]
        for name in (
            "capture_report",
            "result_manifest",
            "stage_b_evaluation",
            "stage_c_evaluation",
            "scene_audit",
        )
    }
    bindings["continuous_capture_report"] = report[
        "continuous_replay"
    ]["capture_report"]
    if not all((ROOT / item["path"]).is_file() for item in bindings.values()):
        pytest.skip("optional ignored live replay artifacts are absent")

    documents = {
        name: _load_json(_assert_bound_file(binding))
        for name, binding in bindings.items()
    }
    capture = documents["capture_report"]
    assert capture["accepted"] is True
    assert capture["capture_completed"] is True
    assert capture["execution_status"] == "CAPTURE_COMPLETE"
    assert all(
        capture["topic_counts"][topic] == 600
        for topic in capture["runtime_binding"]["recorded_output_topics"]
    )
    assert capture["runtime_binding"]["target_tracking_config"]["sha256"] == (
        report["runtime_binding"]["target_tracking_config"]["sha256"]
    )
    component = capture["runtime_binding"]["runtime_package"]["components"][
        "target_tracking_component"
    ]
    assert component["sha256"] == report["runtime_binding"][
        "target_tracking_component"
    ]["sha256"]

    manifest = documents["result_manifest"]
    assert manifest["accepted"] is True
    assert manifest["result_binding"] == replay["result_binding"]
    stage_b = documents["stage_b_evaluation"]
    assert stage_b["accepted"] is False
    assert stage_b["acceptance"]["failures"] == ["overall_recall"]
    assert stage_b["association"]["recall"] == pytest.approx(
        0.6615646258503401
    )

    stage_c = documents["stage_c_evaluation"]
    assert stage_c["accepted"] is True
    assert stage_c["failures"] == []
    assert stage_c["contract_profile"] == "motion-guard-raw5-v4"
    assert stage_c["section_v"]["verdict"] == "COMPARISON_SHORTFALL"
    for name, scans in report["tracking_results"]["scan_sets"].items():
        assert stage_c["scan_sets"][name]["scans"] == scans
    assert stage_c["figure_12"]["tracking"][
        "map_radial_error_m"
    ]["median"] == pytest.approx(
        report["tracking_results"]["position_error_m"]["median"]
    )
    assert stage_c["figure_12"]["tracking"][
        "velocity_absolute_error_mps"
    ]["p95"] == pytest.approx(
        report["tracking_results"]["absolute_speed_error_mps"]["p95"]
    )

    scene = documents["scene_audit"]
    assert scene["audit_status"] == "COMPUTED"
    assert scene["target_count"]["frames_over_scene_prior"] == 0
    assert scene["id10_reference"]["extra_gate_hypotheses"] == 0
    assert scene["open_world_unresolved"][
        "semantic_false_positive_rate_available"
    ] is False

    continuous = documents["continuous_capture_report"]
    assert continuous["accepted"] is True
    assert continuous["capture_completed"] is True
    assert all(
        continuous["topic_counts"][topic] == 600
        for topic in continuous["runtime_binding"][
            "recorded_output_topics"
        ]
    )
