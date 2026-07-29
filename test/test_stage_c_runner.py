from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_stage_c_windows import (
    DEFAULT_OUTPUT_TOPICS,
    EXPECTED_FORWARD_GAP_RESETS,
    EXPECTED_FRAMES,
    EXPECTED_S_MEAS_BY_WINDOW,
    EXPECTED_S_REF_BY_WINDOW,
    EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    ContractError,
    bag_file_identity,
    build_replay_plan,
    main,
    metadata_topic_counts,
    validate_capture_role,
    validate_stage_b_contract,
    validate_tracker_invocation,
    verify_bag_identity,
    verify_capture_counts,
)


MANIFEST_PATH = (
    ROOT
    / "stage_b_artifacts"
    / "stage_b_f1dbd7f_sdk128_formal960_v2_result_manifest.json"
)
EVALUATION_PATH = (
    ROOT
    / "stage_b_artifacts"
    / "stage_b_f1dbd7f_sdk128_formal960_v2_evaluation.json"
)
pytestmark = pytest.mark.skipif(
    not (MANIFEST_PATH.is_file() and EVALUATION_PATH.is_file()),
    reason=(
        "optional recorded Stage-B replay artifacts are absent; "
        "provenance/contract tests remain covered by self-contained fixtures"
    ),
)


def load_inputs() -> tuple[dict, dict]:
    return (
        json.loads(MANIFEST_PATH.read_text(encoding="utf-8")),
        json.loads(EVALUATION_PATH.read_text(encoding="utf-8")),
    )


def test_frozen_stage_b_contract_is_exact() -> None:
    manifest, evaluation = load_inputs()
    contract = validate_stage_b_contract(manifest, evaluation)

    assert contract["sets"] == {
        "S_all": 960,
        "S_ref": 808,
        "S_meas": 379,
    }
    assert len(contract["windows"]) == 8
    assert [window["frame_count"] for window in contract["windows"]] == [
        120
    ] * 8
    assert tuple(
        window["S_ref"] for window in contract["windows"]
    ) == EXPECTED_S_REF_BY_WINDOW
    assert tuple(
        window["S_meas"] for window in contract["windows"]
    ) == EXPECTED_S_MEAS_BY_WINDOW
    assert len(contract["forward_gap_ns"]) == EXPECTED_FORWARD_GAP_RESETS
    assert contract["result_binding"]["semantic_stamp_sha256"] == (
        EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256
    )


@pytest.mark.parametrize(
    "mutation, match",
    [
        (
            lambda manifest, evaluation: manifest["result_binding"].__setitem__(
                "semantic_stamp_sha256", "0" * 64
            ),
            "binding differs",
        ),
        (
            lambda manifest, evaluation: evaluation["scan_sets"]["S_ref"].__setitem__(
                "scans", 807
            ),
            "frozen Stage-B sets differ",
        ),
        (
            lambda manifest, evaluation: evaluation["frames"][120].__setitem__(
                "stamp_ns",
                evaluation["frames"][119]["stamp_ns"] + 100_000_000,
            ),
            "semantic stamps are stale",
        ),
    ],
)
def test_contract_tampering_fails_closed(mutation, match: str) -> None:
    manifest, evaluation = load_inputs()
    mutation(manifest, evaluation)
    with pytest.raises(ContractError, match=match):
        validate_stage_b_contract(manifest, evaluation)


def test_plan_is_explicitly_not_acceptance() -> None:
    manifest, evaluation = load_inputs()
    bag = Path(manifest["result_bag"]["path"])
    plan = build_replay_plan(
        stage_b_bag=bag,
        manifest=manifest,
        evaluation=evaluation,
        output_bag=ROOT / "stage_c_artifacts" / "not_created",
        output_topics=DEFAULT_OUTPUT_TOPICS,
    )

    assert plan["execution_status"] == "NOT_RUN"
    assert plan["capture_completed"] is False
    assert plan["accepted_for_evaluation"] is False
    assert plan["stage_c_accepted"] is False
    assert plan["expected"]["frames"] == EXPECTED_FRAMES
    assert plan["expected"]["forward_gap_resets"] == 7
    assert tuple(plan["expected"]["output_topics"]) == (
        "/lidar_detection/tracked_vehicles",
        "/lidar_detection/tracked_vehicles_all",
        "/lidar_detection/tracked_vehicle_poses",
        "/lidar_detection/tracked_vehicle_markers",
        "/lidar_detection/primary_track_speed_mps",
        "/lidar_detection/target_tracking_diagnostics",
        "/lidar_detection/target_tracking_latency_ms",
    )


def test_plan_only_cli_writes_not_run_artifact(tmp_path: Path) -> None:
    manifest, _ = load_inputs()
    output = tmp_path / "plan.json"
    code = main(
        [
            "--stage-b-bag",
            manifest["result_bag"]["path"],
            "--stage-b-manifest",
            str(MANIFEST_PATH),
            "--stage-b-evaluation",
            str(EVALUATION_PATH),
            "--output-report",
            str(output),
            "--plan-only",
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["execution_status"] == "NOT_RUN"
    assert report["accepted_for_evaluation"] is False


def _metadata(count: int) -> dict:
    topics = [
        {
            "topic_metadata": {"name": topic},
            "message_count": count,
        }
        for topic in (
            "/lidar_detection/vehicle_detections",
            "/lidar_detection/segmentation_latency_ms",
            "/lidar_detection/vehicle_detection_latency_ms",
            "/lidar_detection/vehicle_detection_total_latency_ms",
            *DEFAULT_OUTPUT_TOPICS,
        )
    ]
    topics.append(
        {
            "topic_metadata": {"name": "/clock"},
            "message_count": 100,
        }
    )
    return {
        "rosbag2_bagfile_information": {
            "topics_with_message_count": topics
        }
    }


def test_capture_metadata_requires_every_frame_topic(tmp_path: Path) -> None:
    bag = tmp_path / "capture"
    bag.mkdir()
    (bag / "metadata.yaml").write_text(
        yaml.safe_dump(_metadata(EXPECTED_FRAMES)), encoding="utf-8"
    )
    counts = metadata_topic_counts(bag)
    verify_capture_counts(counts, DEFAULT_OUTPUT_TOPICS)

    bad = copy.deepcopy(counts)
    bad[DEFAULT_OUTPUT_TOPICS[0]] -= 1
    with pytest.raises(ContractError, match="accounting failed"):
        verify_capture_counts(bad, DEFAULT_OUTPUT_TOPICS)


def test_live_bag_bytes_are_checked_against_manifest(
    tmp_path: Path,
) -> None:
    bag = tmp_path / "input"
    bag.mkdir()
    (bag / "metadata.yaml").write_text("metadata", encoding="utf-8")
    (bag / "data.mcap").write_bytes(b"accepted bytes")
    identity = bag_file_identity(bag)

    verified = verify_bag_identity(bag, identity)
    assert verified["matches_accepted_manifest"] is True

    (bag / "data.mcap").write_bytes(b"tampered bytes")
    with pytest.raises(ContractError, match="live Stage-B bag files differ"):
        verify_bag_identity(bag, identity)


def test_loop_capture_accounting_accepts_exact_repetition_count(
    tmp_path: Path,
) -> None:
    bag = tmp_path / "loop_capture"
    bag.mkdir()
    (bag / "metadata.yaml").write_text(
        yaml.safe_dump(_metadata(EXPECTED_FRAMES * 4)),
        encoding="utf-8",
    )
    verify_capture_counts(
        metadata_topic_counts(bag),
        DEFAULT_OUTPUT_TOPICS,
        expected_frames=EXPECTED_FRAMES * 4,
    )


def test_execution_requires_explicit_tracker_and_output(
    tmp_path: Path,
) -> None:
    manifest, _ = load_inputs()
    code = main(
        [
            "--stage-b-bag",
            manifest["result_bag"]["path"],
            "--stage-b-manifest",
            str(MANIFEST_PATH),
            "--stage-b-evaluation",
            str(EVALUATION_PATH),
            "--output-report",
            str(tmp_path / "report.json"),
        ]
    )
    assert code == 1
    assert not (tmp_path / "report.json").exists()


def test_tracker_invocation_is_exactly_the_hashed_binary_and_config(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "install" / "target_tracking_node"
    config = tmp_path / "install" / "laguna_target_tracking.yaml"
    binary.parent.mkdir()
    binary.write_bytes(b"binary")
    binary.chmod(0o755)
    config.write_text("config\n", encoding="utf-8")
    command = (
        str(binary),
        "--ros-args",
        "--params-file",
        str(config),
        "-p",
        "use_sim_time:=true",
    )

    assert validate_tracker_invocation(command, binary, config) == command

    other_binary = tmp_path / "other_tracker"
    other_binary.write_bytes(b"other")
    other_binary.chmod(0o755)
    with pytest.raises(ContractError, match="executable differs"):
        validate_tracker_invocation(
            (str(other_binary), *command[1:]),
            binary,
            config,
        )

    other_config = tmp_path / "other.yaml"
    other_config.write_text("other\n", encoding="utf-8")
    with pytest.raises(ContractError, match="parameter file differs"):
        validate_tracker_invocation(
            (*command[:3], str(other_config), *command[4:]),
            binary,
            config,
        )


@pytest.mark.parametrize(
    "role,repetitions,playback_rate",
    [
        ("formal_evaluation", 1, 20.0),
        ("slow_rate_audit", 1, 2.0),
        ("replay_time_loop_audit", 4, 20.0),
    ],
)
def test_capture_roles_have_exact_repetition_contract(
    role: str,
    repetitions: int,
    playback_rate: float,
) -> None:
    validate_capture_role(role, repetitions, playback_rate)
    with pytest.raises(ContractError, match="requires exactly"):
        validate_capture_role(role, repetitions + 1, playback_rate)
    with pytest.raises(ContractError, match="playback rate"):
        validate_capture_role(role, repetitions, playback_rate / 2.0)
