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

from evaluate_stage_c_tracking import (
    NORMALIZED_CAPTURE_KIND,
    TRACK_POINT_FIELDS,
    TRACK_POINT_STEP,
    ContractError,
    Thresholds,
    decode_track_cloud,
    derive_reference_speeds,
    evaluate,
    load_fixture_capture,
    main,
    validate_capture,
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
        "optional recorded Stage-B evaluator artifacts are absent; "
        "recorded-data regression tests are opt-in"
    ),
)


@pytest.fixture(scope="module")
def stage_b_evaluation() -> dict:
    return json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))


def ideal_capture(stage_b_evaluation: dict, evidence_kind: str) -> dict:
    speeds = derive_reference_speeds(stage_b_evaluation["frames"])
    frames = []
    for ordinal, source in enumerate(stage_b_evaluation["frames"]):
        target = source.get("target")
        tracks = []
        if source["reference_resolved"] and target is not None:
            reference = speeds.get(source["stamp_ns"])
            tracks.append(
                {
                    "track_epoch": ordinal // 120,
                    "track_id": ordinal // 120 + 1,
                    "lifecycle": "confirmed",
                    "map_x_m": target["map_x_m"],
                    "map_y_m": target["map_y_m"],
                    "speed_mps": (
                        reference["speed_mps"] if reference else 0.0
                    ),
                    "course_rad": (
                        reference["course_rad"] if reference else 0.0
                    ),
                    "yaw_rate_radps": 0.0,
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


def test_ideal_real_capture_passes_engineering_but_carries_shortfall(
    stage_b_evaluation: dict,
) -> None:
    report = evaluate(
        stage_b_evaluation,
        ideal_capture(stage_b_evaluation, "rosbag"),
    )

    assert report["accepted"] is True
    assert report["scan_sets"]["S_all"]["scans"] == 960
    assert report["scan_sets"]["S_ref"]["scans"] == 808
    assert report["scan_sets"]["S_meas"]["scans"] == 379
    assert report["scan_sets"]["S_track"]["scans"] == 808
    assert report["scan_sets"]["S_pair"]["scans"] == 379
    assert report["scan_sets"]["S_speed"]["scans"] >= 30
    assert report["association"]["persistent_true_frames"] == 429
    assert report["figure_12"]["paired_selection"] == "S_pair only"
    assert report["figure_12"]["tracking"][
        "map_radial_error_m"
    ]["count"] == 379
    assert report["section_v"]["verdict"] == "COMPARISON_SHORTFALL"
    assert report["section_v"]["stage_b_shortfall_carried_forward"] is True


def test_fixture_can_never_be_accepted(stage_b_evaluation: dict) -> None:
    report = evaluate(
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
    reference_speeds = derive_reference_speeds(stage_b_evaluation["frames"])
    changed = 0
    for source, frame in zip(stage_b_evaluation["frames"], capture["frames"]):
        association = source.get("association")
        if (
            changed >= 50
            or not source["reference_resolved"]
            or not isinstance(association, dict)
            or not association["matched"]
            or source["stamp_ns"] not in reference_speeds
            or not frame["tracks"]
        ):
            continue
        frame["tracks"][0]["map_x_m"] += 4.0
        frame["tracks"][0]["speed_mps"] += 6.0
        changed += 1
    assert changed == 50

    report = evaluate(stage_b_evaluation, capture)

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
        }
    )
    report = evaluate(stage_b_evaluation, capture)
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
    report = evaluate(stage_b_evaluation, capture)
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
    report = evaluate(stage_b_evaluation, capture)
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

    report = evaluate(stage_b_evaluation, capture)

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


def test_json_loader_forces_fixture_even_if_claimed_rosbag(
    tmp_path: Path, stage_b_evaluation: dict
) -> None:
    capture = ideal_capture(stage_b_evaluation, "rosbag")
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture), encoding="utf-8")
    loaded = load_fixture_capture(path)
    assert loaded["evidence_kind"] == "fixture"
    assert loaded["source_bag"] is None


def test_cli_fixture_emits_report_but_returns_not_accepted(
    tmp_path: Path, stage_b_evaluation: dict
) -> None:
    capture_path = tmp_path / "capture.json"
    output = tmp_path / "evaluation.json"
    capture_path.write_text(
        json.dumps(ideal_capture(stage_b_evaluation, "rosbag")),
        encoding="utf-8",
    )
    code = main(
        [
            "--stage-b-manifest",
            str(MANIFEST_PATH),
            "--stage-b-evaluation",
            str(EVALUATION_PATH),
            "--track-capture-json",
            str(capture_path),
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
