from __future__ import annotations

import copy
from dataclasses import replace
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_stage_c_windows import (
    DEFAULT_STAGE_B_CONTRACT,
    DEFAULT_OUTPUT_TOPICS,
    EXPECTED_FORWARD_GAP_RESETS,
    EXPECTED_FRAMES,
    EXPECTED_FRAMES_PER_WINDOW,
    EXPECTED_S_MEAS_BY_WINDOW,
    EXPECTED_S_REF_BY_WINDOW,
    EXPECTED_STAGE_B_AGGREGATE_SHA256,
    EXPECTED_STAGE_B_BAG_RELATIVE_PATH,
    EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH,
    EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH,
    EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    EXPECTED_WINDOWS,
    INPUT_TOPIC,
    LEGACY_DETECTION_POINT_FIELDS,
    LEGACY_DETECTION_POINT_STEP,
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_DETECTION_POINT_FIELDS,
    SCAN_END_DETECTION_POINT_STEP,
    SCAN_END_TEMPORAL_CONTRACT,
    STAGE_B_CONTRACT_PROFILES,
    ContractError,
    _pointcloud_schema,
    bag_file_identity,
    build_replay_plan,
    main,
    metadata_topic_counts,
    validate_capture_role,
    validate_stage_b_artifact_paths,
    validate_stage_b_contract,
    validate_tracker_invocation,
    verify_bag_identity,
    verify_capture_counts,
)


MANIFEST_PATH = ROOT / EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH
EVALUATION_PATH = ROOT / EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH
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


def namespace(**values):
    return SimpleNamespace(**values)


def detection_cloud(
    *,
    temporal_contract: str,
    measurement_time_offset_s: float = -0.05,
):
    if temporal_contract == SCAN_END_TEMPORAL_CONTRACT:
        fields = SCAN_END_DETECTION_POINT_FIELDS
        point_step = SCAN_END_DETECTION_POINT_STEP
    else:
        fields = LEGACY_DETECTION_POINT_FIELDS
        point_step = LEGACY_DETECTION_POINT_STEP
    data = bytearray(point_step)
    if temporal_contract == SCAN_END_TEMPORAL_CONTRACT:
        struct.pack_into(
            "<f", data, 80, float(measurement_time_offset_s)
        )
    return namespace(
        header=namespace(frame_id="base_link"),
        fields=[
            namespace(
                name=name,
                offset=offset,
                datatype=datatype,
                count=count,
            )
            for name, offset, datatype, count in fields
        ],
        is_bigendian=False,
        height=1,
        width=1,
        point_step=point_step,
        row_step=point_step,
        data=data,
        is_dense=True,
    )


def test_frozen_stage_b_contract_is_exact() -> None:
    manifest, evaluation = load_inputs()
    contract = validate_stage_b_contract(manifest, evaluation)

    assert contract["contract_profile"] == DEFAULT_STAGE_B_CONTRACT
    assert contract["temporal_contract"] == LEGACY_TEMPORAL_CONTRACT
    assert contract["evidence_scope"] == "SEALED_ACCEPTANCE_INPUT"
    assert contract["formal_acceptance_eligible"] is True
    assert contract["sets"] == {
        "S_all": 600,
        "S_ref": 588,
        "S_meas": 392,
    }
    assert len(contract["windows"]) == EXPECTED_WINDOWS == 5
    assert [window["frame_count"] for window in contract["windows"]] == [
        EXPECTED_FRAMES_PER_WINDOW
    ] * EXPECTED_WINDOWS
    assert tuple(
        window["S_ref"] for window in contract["windows"]
    ) == EXPECTED_S_REF_BY_WINDOW
    assert tuple(
        window["S_meas"] for window in contract["windows"]
    ) == EXPECTED_S_MEAS_BY_WINDOW
    assert len(contract["forward_gap_ns"]) == EXPECTED_FORWARD_GAP_RESETS
    assert contract["result_binding"]["aggregate_sha256"] == (
        EXPECTED_STAGE_B_AGGREGATE_SHA256
    )
    assert contract["result_binding"]["semantic_stamp_sha256"] == (
        EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256
    )
    assert Path(manifest["result_bag"]["path"]).resolve() == (
        ROOT / EXPECTED_STAGE_B_BAG_RELATIVE_PATH
    ).resolve()


def test_safe_sealed_stage_b_contract_is_formal_and_exact() -> None:
    contract_name = "safe-sealed5-v1"
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    manifest = json.loads(
        (ROOT / profile.manifest_relative_path).read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (ROOT / profile.evaluation_relative_path).read_text(encoding="utf-8")
    )

    contract = validate_stage_b_contract(
        manifest,
        evaluation,
        contract_name=contract_name,
    )

    assert contract["contract_profile"] == contract_name
    assert contract["temporal_contract"] == LEGACY_TEMPORAL_CONTRACT
    assert contract["evidence_scope"] == "SEALED_ACCEPTANCE_INPUT"
    assert contract["development_only"] is False
    assert contract["formal_acceptance_eligible"] is True
    assert contract["sets"] == {
        "S_all": 600,
        "S_ref": 588,
        "S_meas": 387,
    }
    assert tuple(
        window["S_ref"] for window in contract["windows"]
    ) == profile.s_ref_by_window
    assert tuple(
        window["S_meas"] for window in contract["windows"]
    ) == profile.s_meas_by_window


def test_profiles_explicitly_bind_their_temporal_wire() -> None:
    assert STAGE_B_CONTRACT_PROFILES
    scan_end_profiles = {
        "online-scan-end5-v1",
        "motion-guard-raw5-v4",
        "motion-guard-cap112-raw5-v1",
    }
    assert {
        name
        for name, profile in STAGE_B_CONTRACT_PROFILES.items()
        if profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    } == scan_end_profiles
    assert {
        profile.temporal_contract
        for name, profile in STAGE_B_CONTRACT_PROFILES.items()
        if name not in scan_end_profiles
    } == {LEGACY_TEMPORAL_CONTRACT}


def test_pointcloud_schema_uses_selected_profile_without_guessing() -> None:
    legacy_profile = STAGE_B_CONTRACT_PROFILES[
        DEFAULT_STAGE_B_CONTRACT
    ]
    scan_end_profile = replace(
        legacy_profile,
        name="synthetic-scan-end",
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    legacy_message = detection_cloud(
        temporal_contract=LEGACY_TEMPORAL_CONTRACT
    )
    scan_end_message = detection_cloud(
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT
    )

    legacy_schema = _pointcloud_schema(
        legacy_message,
        INPUT_TOPIC,
        profile=legacy_profile,
    )
    scan_end_schema = _pointcloud_schema(
        scan_end_message,
        INPUT_TOPIC,
        profile=scan_end_profile,
    )

    assert legacy_schema["temporal_contract"] == LEGACY_TEMPORAL_CONTRACT
    assert legacy_schema["point_step"] == LEGACY_DETECTION_POINT_STEP
    assert len(legacy_schema["fields"]) == 20
    assert scan_end_schema["temporal_contract"] == (
        SCAN_END_TEMPORAL_CONTRACT
    )
    assert scan_end_schema["point_step"] == SCAN_END_DETECTION_POINT_STEP
    assert len(scan_end_schema["fields"]) == 21
    assert scan_end_schema["fields"][-1] == [
        "measurement_time_offset_s",
        80,
        7,
        1,
    ]
    with pytest.raises(ContractError, match="field schema differs"):
        _pointcloud_schema(
            scan_end_message,
            INPUT_TOPIC,
            profile=legacy_profile,
        )
    with pytest.raises(ContractError, match="field schema differs"):
        _pointcloud_schema(
            legacy_message,
            INPUT_TOPIC,
            profile=scan_end_profile,
        )


@pytest.mark.parametrize(
    "measurement_time_offset_s",
    (float("nan"), 1.0e-6, -0.13),
)
def test_scan_end_profile_rejects_invalid_measurement_time_offset(
    measurement_time_offset_s: float,
) -> None:
    profile = replace(
        STAGE_B_CONTRACT_PROFILES[DEFAULT_STAGE_B_CONTRACT],
        name="synthetic-scan-end",
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    message = detection_cloud(
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        measurement_time_offset_s=measurement_time_offset_s,
    )

    with pytest.raises(ContractError, match="measurement_time_offset_s"):
        _pointcloud_schema(message, INPUT_TOPIC, profile=profile)


def test_scan_end_profile_requires_measurement_time_field_at_offset_80() -> None:
    profile = replace(
        STAGE_B_CONTRACT_PROFILES[DEFAULT_STAGE_B_CONTRACT],
        name="synthetic-scan-end",
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    message = detection_cloud(
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT
    )
    message.fields[-1].offset = 79

    with pytest.raises(ContractError, match="field schema differs"):
        _pointcloud_schema(message, INPUT_TOPIC, profile=profile)


@pytest.mark.parametrize(
    "contract_name",
    (
        "development-formal8-v2",
        "development-fresh5-v3",
    ),
)
def test_allowlisted_development_contracts_are_exact_and_never_formal(
    contract_name: str,
) -> None:
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    manifest_path = ROOT / profile.manifest_relative_path
    evaluation_path = ROOT / profile.evaluation_relative_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))

    contract = validate_stage_b_contract(
        manifest,
        evaluation,
        contract_name=contract_name,
    )
    assert contract["contract_profile"] == contract_name
    assert contract["evidence_scope"] == "DEVELOPMENT_ONLY"
    assert contract["development_only"] is True
    assert contract["formal_acceptance_eligible"] is False
    assert contract["sets"] == {
        "S_all": profile.frames,
        "S_ref": profile.s_ref,
        "S_meas": profile.s_meas,
    }
    assert tuple(
        window["S_ref"] for window in contract["windows"]
    ) == profile.s_ref_by_window
    assert tuple(
        window["S_meas"] for window in contract["windows"]
    ) == profile.s_meas_by_window

    with pytest.raises(ContractError, match="binding differs"):
        validate_stage_b_contract(manifest, evaluation)

    bag = ROOT / profile.bag_relative_path
    plan = build_replay_plan(
        stage_b_bag=bag,
        manifest=manifest,
        evaluation=evaluation,
        output_bag=ROOT / "stage_c_artifacts" / "not_created",
        output_topics=DEFAULT_OUTPUT_TOPICS,
        contract_name=contract_name,
    )
    assert plan["evidence_scope"] == "DEVELOPMENT_ONLY"
    assert plan["development_only"] is True
    assert plan["formal_acceptance_eligible"] is False
    assert plan["accepted_for_evaluation"] is False
    assert plan["expected"]["frames"] == profile.frames
    assert plan["expected"]["windows"] == profile.windows

    with pytest.raises(ContractError, match="path is not allowlisted"):
        validate_stage_b_artifact_paths(
            contract_name=contract_name,
            repository=ROOT,
            stage_b_bag=ROOT / EXPECTED_STAGE_B_BAG_RELATIVE_PATH,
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
                "scans", 587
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
    assert (
        plan["input"]["temporal_contract"]
        == LEGACY_TEMPORAL_CONTRACT
    )
    assert (
        plan["expected"]["stage_b_temporal_contract"]
        == LEGACY_TEMPORAL_CONTRACT
    )
    assert plan["expected"]["frames"] == EXPECTED_FRAMES
    assert (
        plan["expected"]["forward_gap_resets"]
        == EXPECTED_FORWARD_GAP_RESETS
    )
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


@pytest.mark.parametrize(
    "contract_name",
    (
        "development-formal8-v2",
        "development-fresh5-v3",
    ),
)
def test_development_plan_cli_is_permanently_non_formal(
    tmp_path: Path,
    contract_name: str,
) -> None:
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    output = tmp_path / f"{contract_name}.json"
    code = main(
        [
            "--contract",
            contract_name,
            "--stage-b-bag",
            str(ROOT / profile.bag_relative_path),
            "--stage-b-manifest",
            str(ROOT / profile.manifest_relative_path),
            "--stage-b-evaluation",
            str(ROOT / profile.evaluation_relative_path),
            "--output-report",
            str(output),
            "--plan-only",
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["contract_profile"] == contract_name
    assert report["evidence_scope"] == "DEVELOPMENT_ONLY"
    assert report["development_only"] is True
    assert report["formal_acceptance_eligible"] is False
    assert report["accepted_for_evaluation"] is False
    assert report["stage_c_accepted"] is False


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
