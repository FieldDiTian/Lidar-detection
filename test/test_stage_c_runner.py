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
    MANIFEST_BOUND_ANY_PATH_POLICY,
    REPOSITORY_RELATIVE_PATH_POLICY,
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
    semantic_stamp_sha256,
    stage_b_contract_profile,
    validate_capture_role,
    validate_stage_b_artifact_paths,
    validate_stage_b_contract,
    validate_tracker_invocation,
    verify_bag_identity,
    verify_capture_counts,
)


MANIFEST_PATH = ROOT / EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH
EVALUATION_PATH = ROOT / EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH
requires_recorded_stage_b = pytest.mark.skipif(
    not (MANIFEST_PATH.is_file() and EVALUATION_PATH.is_file()),
    reason=(
        "optional recorded Stage-B replay artifacts are absent; "
        "provenance/contract tests remain covered by self-contained fixtures"
    ),
)


CURRENT_DEVELOPMENT_PROFILES = {
    "laguna-jul26-run1-range100-dev-v1": {
        "aggregate_sha256": (
            "06009f5ea691c0b3e28c1ff168d74775"
            "65beb149201c577ab90aaa8ea4c1ab9a"
        ),
        "semantic_stamp_sha256": (
            "aacdded3af68f6185af3dbff479625bb"
            "9b284d1e743787e6479c3c9c03896cfd"
        ),
        "s_ref": 588,
        "s_meas": 248,
        "s_ref_by_window": (120, 109, 120, 119, 120),
        "s_meas_by_window": (0, 1, 11, 119, 117),
    },
    "laguna-jul26-run2-range100-dev-v1": {
        "aggregate_sha256": (
            "27351e0a30bf37e394b89bf5059c4863"
            "e0a884874390642e62806b5725a11149"
        ),
        "semantic_stamp_sha256": (
            "3cd685d44feaff25d5cf7aa343fd1701"
            "7eddc73829711e4fc1c6637828b27839"
        ),
        "s_ref": 590,
        "s_meas": 423,
        "s_ref_by_window": (120, 110, 120, 120, 120),
        "s_meas_by_window": (1, 110, 119, 73, 120),
    },
}

CURRENT_FORMAL_BLIND6_PROFILES = {
    "laguna-jul26-run1-blind6-v1": {
        "aggregate_sha256": (
            "8a2c449b49de2d36b13b1c5f0d6a2f"
            "5ecf2c32b0062c972d7858b559064811fd"
        ),
        "semantic_stamp_sha256": (
            "4953719c4c46538f56605c38717d3ece"
            "9647c91d38af576fb86dd058d9789ea0"
        ),
        "s_ref": 707,
        "s_meas": 580,
        "s_ref_by_window": (120, 116, 120, 120, 120, 111),
        "s_meas_by_window": (120, 10, 120, 106, 120, 104),
    },
    "laguna-jul26-run2-blind6-v1": {
        "aggregate_sha256": (
            "1b7448068e18d5780051c17388443a72"
            "6be1287a530613377a3581937482a61b"
        ),
        "semantic_stamp_sha256": (
            "aff40c37b75e437cf2c5798902315b748"
            "e36bde61dcb0927c22e7520476728b8"
        ),
        "s_ref": 688,
        "s_meas": 357,
        "s_ref_by_window": (120, 89, 119, 120, 120, 120),
        "s_meas_by_window": (0, 0, 0, 119, 120, 118),
    },
}

CURRENT_FORMAL_NMS001_PROFILES = {
    "laguna-jul26-run1-nms001-v1": {
        "aggregate_sha256": (
            "e8ab59c35aad941c6fb79583eb61d78e"
            "6d53bac1ebc42eb2c4443e398d47e76e"
        ),
        "semantic_stamp_sha256": (
            "aacdded3af68f6185af3dbff479625bb"
            "9b284d1e743787e6479c3c9c03896cfd"
        ),
        "s_ref": 588,
        "s_meas": 262,
        "s_ref_by_window": (120, 109, 120, 119, 120),
        "s_meas_by_window": (0, 1, 24, 119, 118),
        "acceptance_dataset_key": "laguna_jul26_run1",
    },
    "laguna-jul26-run2-nms001-v1": {
        "aggregate_sha256": (
            "c19502b0b15d7c587a09067c9a1365fa"
            "b6aeaa44d040568fafa7d94b90c0e5d1"
        ),
        "semantic_stamp_sha256": (
            "3cd685d44feaff25d5cf7aa343fd1701"
            "7eddc73829711e4fc1c6637828b27839"
        ),
        "s_ref": 590,
        "s_meas": 431,
        "s_ref_by_window": (120, 110, 120, 120, 120),
        "s_meas_by_window": (1, 110, 120, 80, 120),
        "acceptance_dataset_key": "laguna_jul26_run2",
    },
}

NMS001_STAGE_B_CHECKPOINT = {
    "checkpoint_commit": "5f7e5207efa4cc45d4d34baf8f26b459f186ed77",
    "acceptance_sha256": (
        "a02f3a5bb2d9e52f2572b77354878177"
        "354d4e90ba06446884c382de87408cf6"
    ),
    "acceptance_repository_path": Path("docs/stage_b_acceptance.json"),
    "required_stage_a_commit": (
        "7103943143562dc3948acdd3ee33bd92849936da"
    ),
    "tested_repository_head": (
        "7103943143562dc3948acdd3ee33bd92849936da"
    ),
    "segmentation_config_sha256": (
        "a59e5fccc4274b3bcba8fbecf5f01b4"
        "f1adfbb61613075353f7ba5d79fc2fcb9"
    ),
    "vehicle_detection_config_sha256": (
        "b4ef159876f032603d287a43cafb46ed"
        "39fd44c7da4174915e2e655060d481e0"
    ),
    "segmentation_node_sha256": (
        "cf335a61d4e18ab9ff35f4adedcb280b"
        "ce1181235eb821e67b041b10bd769ce6"
    ),
    "vehicle_detection_node_sha256": (
        "ab5b615921cb17f96a2f80b35d442640"
        "372ee5c9ea6a34c88f30221c4d51e1d0"
    ),
}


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


@requires_recorded_stage_b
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
    if (
        profile.manifest_relative_path is None
        or profile.evaluation_relative_path is None
        or not (ROOT / profile.manifest_relative_path).is_file()
        or not (ROOT / profile.evaluation_relative_path).is_file()
    ):
        pytest.skip("optional safe-sealed Stage-B artifacts are absent")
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
        *CURRENT_DEVELOPMENT_PROFILES,
        *CURRENT_FORMAL_NMS001_PROFILES,
        *CURRENT_FORMAL_BLIND6_PROFILES,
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


@pytest.mark.parametrize(
    "contract_name, expected",
    tuple(CURRENT_DEVELOPMENT_PROFILES.items()),
)
def test_current_dual_dataset_profiles_are_exact_and_development_only(
    contract_name: str,
    expected: dict,
) -> None:
    profile = stage_b_contract_profile(contract_name)

    assert profile.development_only is True
    assert profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    assert profile.path_policy == MANIFEST_BOUND_ANY_PATH_POLICY
    assert profile.bag_relative_path is None
    assert profile.manifest_relative_path is None
    assert profile.evaluation_relative_path is None
    assert profile.frames == 600
    assert profile.windows == 5
    assert profile.frames_per_window == 120
    assert profile.forward_gap_resets == 4
    assert profile.aggregate_sha256 == expected["aggregate_sha256"]
    assert profile.semantic_stamp_sha256 == expected["semantic_stamp_sha256"]
    assert profile.s_ref == expected["s_ref"]
    assert profile.s_meas == expected["s_meas"]
    assert profile.s_ref_by_window == expected["s_ref_by_window"]
    assert profile.s_meas_by_window == expected["s_meas_by_window"]


@pytest.mark.parametrize(
    "contract_name, expected",
    tuple(CURRENT_FORMAL_BLIND6_PROFILES.items()),
)
def test_current_blind6_profiles_are_exact_and_formal(
    contract_name: str,
    expected: dict,
) -> None:
    profile = stage_b_contract_profile(contract_name)

    assert profile.development_only is False
    assert profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    assert profile.path_policy == REPOSITORY_RELATIVE_PATH_POLICY
    assert profile.frames == 720
    assert profile.windows == 6
    assert profile.frames_per_window == 120
    assert profile.forward_gap_resets == 5
    assert profile.aggregate_sha256 == expected["aggregate_sha256"]
    assert profile.semantic_stamp_sha256 == expected[
        "semantic_stamp_sha256"
    ]
    assert profile.s_ref == expected["s_ref"]
    assert profile.s_meas == expected["s_meas"]
    assert profile.s_ref_by_window == expected["s_ref_by_window"]
    assert profile.s_meas_by_window == expected["s_meas_by_window"]


@pytest.mark.parametrize(
    "contract_name, expected",
    tuple(CURRENT_FORMAL_NMS001_PROFILES.items()),
)
def test_current_nms001_profiles_are_exact_and_formal(
    contract_name: str,
    expected: dict,
) -> None:
    profile = stage_b_contract_profile(contract_name)

    assert profile.development_only is False
    assert profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    assert profile.path_policy == REPOSITORY_RELATIVE_PATH_POLICY
    assert profile.frames == 600
    assert profile.windows == 5
    assert profile.frames_per_window == 120
    assert profile.forward_gap_resets == 4
    assert profile.aggregate_sha256 == expected["aggregate_sha256"]
    assert profile.semantic_stamp_sha256 == expected[
        "semantic_stamp_sha256"
    ]
    assert profile.s_ref == expected["s_ref"]
    assert profile.s_meas == expected["s_meas"]
    assert profile.s_ref_by_window == expected["s_ref_by_window"]
    assert profile.s_meas_by_window == expected["s_meas_by_window"]
    checkpoint = profile.checkpoint_binding
    assert checkpoint is not None
    assert checkpoint.acceptance_dataset_key == expected[
        "acceptance_dataset_key"
    ]
    for field, value in NMS001_STAGE_B_CHECKPOINT.items():
        assert getattr(checkpoint, field) == value


@pytest.mark.parametrize(
    "checkpoint_update, message",
    (
        ({"checkpoint_commit": "not-a-commit"}, "checkpoint commit"),
        ({"acceptance_sha256": "A" * 64}, "acceptance SHA-256"),
        (
            {"acceptance_repository_path": Path("../acceptance.json")},
            "acceptance path",
        ),
        ({"acceptance_dataset_key": ""}, "acceptance dataset key"),
    ),
)
def test_checkpoint_profile_metadata_fails_closed(
    checkpoint_update: dict,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract_name = "laguna-jul26-run1-nms001-v1"
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]
    assert profile.checkpoint_binding is not None
    malformed_checkpoint = replace(
        profile.checkpoint_binding, **checkpoint_update
    )
    monkeypatch.setitem(
        STAGE_B_CONTRACT_PROFILES,
        contract_name,
        replace(profile, checkpoint_binding=malformed_checkpoint),
    )

    with pytest.raises(ContractError, match=message):
        stage_b_contract_profile(contract_name)


def _manifest_bound_profile_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contract_name: str,
) -> tuple[object, Path, Path, Path, dict, dict]:
    configured = STAGE_B_CONTRACT_PROFILES[contract_name]
    stamps = [
        1_700_000_000_000_000_000
        + window_index * 30_000_000_000
        + frame_index * 100_000_000
        for window_index in range(configured.windows)
        for frame_index in range(configured.frames_per_window)
    ]
    semantic_hash = semantic_stamp_sha256(stamps)
    aggregate_hash = (
        "1" * 64 if "run1" in contract_name else "2" * 64
    )
    profile = replace(
        configured,
        aggregate_sha256=aggregate_hash,
        semantic_stamp_sha256=semantic_hash,
    )
    monkeypatch.setitem(STAGE_B_CONTRACT_PROFILES, contract_name, profile)

    export_root = tmp_path / "relocated exports" / contract_name
    bag = export_root / "arbitrary bag location"
    bag.mkdir(parents=True)
    (bag / "metadata.yaml").write_text("metadata\n", encoding="utf-8")
    (bag / "data.mcap").write_bytes(b"full-file identity fixture")
    result_bag = bag_file_identity(bag)
    result_bag["aggregate_sha256"] = aggregate_hash

    frames = []
    manifest_windows = []
    ordinal = 0
    for window_index in range(profile.windows):
        start = ordinal
        for frame_index in range(profile.frames_per_window):
            frames.append(
                {
                    "stamp_ns": stamps[ordinal],
                    "reference_resolved": (
                        frame_index < profile.s_ref_by_window[window_index]
                    ),
                    "association": {
                        "matched": (
                            frame_index
                            < profile.s_meas_by_window[window_index]
                        )
                    },
                }
            )
            ordinal += 1
        manifest_windows.append(
            {
                "index": window_index,
                "start_stamp_ns": stamps[start],
                "end_stamp_ns": stamps[ordinal - 1],
                "frame_count": profile.frames_per_window,
            }
        )

    binding = {
        "aggregate_sha256": aggregate_hash,
        "semantic_stamp_sha256": semantic_hash,
    }
    manifest = {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "accepted": True,
        "failures": [],
        "result_binding": dict(binding),
        "result_bag": result_bag,
        "semantic_contract": {
            "accepted": True,
            "failures": [],
            "frame_count": profile.frames,
            "expected_frame_count": profile.frames,
            "expected_window_count": profile.windows,
            "expected_frames_per_window": profile.frames_per_window,
            "semantic_stamp_sha256": semantic_hash,
            "windows": manifest_windows,
        },
    }
    evaluation = {
        "result_binding": dict(binding),
        "frames": frames,
        "scan_sets": {
            "S_all": {"scans": profile.frames},
            "S_ref": {"scans": profile.s_ref},
        },
        "association": {"matched": profile.s_meas},
        "temporal_contract": {
            "name": SCAN_END_TEMPORAL_CONTRACT,
            "frame_header_reference": "scan_end",
            "stage_b_truth_time": "header_plus_per_detection_offset",
            "stage_b_base_frame_ego_time": "frame_header",
            "stage_c_truth_time": "frame_header_scan_end",
        },
    }
    manifest_path = export_root / "manifests" / "stage_b.json"
    evaluation_path = export_root / "reports" / "evaluation.json"
    manifest_path.parent.mkdir()
    evaluation_path.parent.mkdir()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    return (
        profile,
        bag,
        manifest_path,
        evaluation_path,
        manifest,
        evaluation,
    )


@pytest.mark.parametrize("contract_name", tuple(CURRENT_DEVELOPMENT_PROFILES))
def test_manifest_bound_profiles_accept_arbitrary_paths_but_remain_nonformal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contract_name: str,
) -> None:
    (
        profile,
        bag,
        manifest_path,
        evaluation_path,
        manifest,
        evaluation,
    ) = _manifest_bound_profile_fixture(tmp_path, monkeypatch, contract_name)

    validate_stage_b_artifact_paths(
        contract_name=contract_name,
        repository=tmp_path / "unrelated repository",
        stage_b_bag=bag,
        manifest_path=manifest_path,
        evaluation_path=evaluation_path,
    )
    contract = validate_stage_b_contract(
        manifest,
        evaluation,
        contract_name=contract_name,
    )
    assert contract["path_policy"] == MANIFEST_BOUND_ANY_PATH_POLICY
    assert contract["evidence_scope"] == "DEVELOPMENT_ONLY"
    assert contract["formal_acceptance_eligible"] is False

    output = tmp_path / "plans" / f"{contract_name}.json"
    code = main(
        [
            "--contract",
            contract_name,
            "--stage-b-bag",
            str(bag),
            "--stage-b-manifest",
            str(manifest_path),
            "--stage-b-evaluation",
            str(evaluation_path),
            "--output-report",
            str(output),
            "--plan-only",
        ]
    )
    assert code == 0
    plan = json.loads(output.read_text(encoding="utf-8"))
    assert plan["contract_profile"] == profile.name
    assert plan["path_policy"] == MANIFEST_BOUND_ANY_PATH_POLICY
    assert plan["development_only"] is True
    assert plan["formal_acceptance_eligible"] is False
    assert plan["accepted_for_evaluation"] is False
    assert plan["input"]["verified_bag_identity"][
        "matches_accepted_manifest"
    ] is True


@pytest.mark.parametrize(
    "mutation, match",
    (
        (
            lambda manifest, evaluation: manifest["result_bag"].__setitem__(
                "aggregate_sha256", "0" * 64
            ),
            "result_bag aggregate differs",
        ),
        (
            lambda manifest, evaluation: manifest[
                "semantic_contract"
            ].__setitem__("semantic_stamp_sha256", "0" * 64),
            "manifest semantic-stamp hash differs",
        ),
        (
            lambda manifest, evaluation: manifest["semantic_contract"][
                "windows"
            ][0].__setitem__("end_stamp_ns", 0),
            "manifest window differs",
        ),
        (
            lambda manifest, evaluation: evaluation["frames"][0].__setitem__(
                "stamp_ns", 0
            ),
            "semantic stamps are stale",
        ),
    ),
)
def test_manifest_bound_contract_hash_and_layout_tampering_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation,
    match: str,
) -> None:
    contract_name = "laguna-jul26-run1-range100-dev-v1"
    _, _, _, _, manifest, evaluation = _manifest_bound_profile_fixture(
        tmp_path, monkeypatch, contract_name
    )
    mutation(manifest, evaluation)

    with pytest.raises(ContractError, match=match):
        validate_stage_b_contract(
            manifest,
            evaluation,
            contract_name=contract_name,
        )


def test_manifest_bound_contract_full_file_hash_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract_name = "laguna-jul26-run2-range100-dev-v1"
    _, bag, _, _, manifest, evaluation = _manifest_bound_profile_fixture(
        tmp_path, monkeypatch, contract_name
    )
    (bag / "data.mcap").write_bytes(b"tampered after manifest capture")

    with pytest.raises(ContractError, match="bag files differ"):
        build_replay_plan(
            stage_b_bag=bag,
            manifest=manifest,
            evaluation=evaluation,
            output_bag=tmp_path / "unused output",
            output_topics=DEFAULT_OUTPUT_TOPICS,
            contract_name=contract_name,
        )


def test_stage_b_profile_path_policy_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract_name = "laguna-jul26-run1-range100-dev-v1"
    profile = STAGE_B_CONTRACT_PROFILES[contract_name]

    monkeypatch.setitem(
        STAGE_B_CONTRACT_PROFILES,
        contract_name,
        replace(profile, path_policy="unknown-policy"),
    )
    with pytest.raises(ContractError, match="unsupported path policy"):
        stage_b_contract_profile(contract_name)

    monkeypatch.setitem(
        STAGE_B_CONTRACT_PROFILES,
        contract_name,
        replace(profile, development_only=False),
    )
    with pytest.raises(ContractError, match="restricted to DEVELOPMENT_ONLY"):
        stage_b_contract_profile(contract_name)

    monkeypatch.setitem(
        STAGE_B_CONTRACT_PROFILES,
        contract_name,
        replace(
            profile,
            path_policy=REPOSITORY_RELATIVE_PATH_POLICY,
            bag_relative_path=Path("../escaped-bag"),
            manifest_relative_path=Path("manifest.json"),
            evaluation_relative_path=Path("evaluation.json"),
        ),
    )
    with pytest.raises(ContractError, match="safe repository-relative path"):
        stage_b_contract_profile(contract_name)


def test_legacy_repository_relative_path_allowlist_is_unchanged() -> None:
    profile = stage_b_contract_profile(DEFAULT_STAGE_B_CONTRACT)
    assert profile.path_policy == REPOSITORY_RELATIVE_PATH_POLICY
    assert profile.bag_relative_path is not None
    assert profile.manifest_relative_path is not None
    assert profile.evaluation_relative_path is not None

    validate_stage_b_artifact_paths(
        contract_name=DEFAULT_STAGE_B_CONTRACT,
        repository=ROOT,
        stage_b_bag=ROOT / profile.bag_relative_path,
        manifest_path=ROOT / profile.manifest_relative_path,
        evaluation_path=ROOT / profile.evaluation_relative_path,
    )
    with pytest.raises(ContractError, match="path is not allowlisted"):
        validate_stage_b_artifact_paths(
            contract_name=DEFAULT_STAGE_B_CONTRACT,
            repository=ROOT,
            stage_b_bag=ROOT / "relocated" / "stage_b",
        )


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
    if (
        profile.manifest_relative_path is None
        or profile.evaluation_relative_path is None
        or profile.bag_relative_path is None
        or not (ROOT / profile.manifest_relative_path).is_file()
        or not (ROOT / profile.evaluation_relative_path).is_file()
        or not (ROOT / profile.bag_relative_path).exists()
    ):
        pytest.skip(f"optional {contract_name} Stage-B artifacts are absent")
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
@requires_recorded_stage_b
def test_contract_tampering_fails_closed(mutation, match: str) -> None:
    manifest, evaluation = load_inputs()
    mutation(manifest, evaluation)
    with pytest.raises(ContractError, match=match):
        validate_stage_b_contract(manifest, evaluation)


@requires_recorded_stage_b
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


@requires_recorded_stage_b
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
    if (
        profile.manifest_relative_path is None
        or profile.evaluation_relative_path is None
        or profile.bag_relative_path is None
        or not (ROOT / profile.manifest_relative_path).is_file()
        or not (ROOT / profile.evaluation_relative_path).is_file()
        or not (ROOT / profile.bag_relative_path).exists()
    ):
        pytest.skip(f"optional {contract_name} Stage-B artifacts are absent")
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


@requires_recorded_stage_b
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
