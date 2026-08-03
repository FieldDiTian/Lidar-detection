from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage_c_replay_time as replay_audit
from audit_stage_c_replay_time import (
    CAPTURE_KIND,
    EXPECTED_LOOP_EPOCHS,
    ContractError,
    argument_parser,
    audit_replay_time,
    normalize_capture,
)
from generate_stage_c_tested_source import bag_identity
from run_stage_c_windows import (
    CAPTURE_ROLE_PLAYBACK_RATES,
    CAPTURE_ROLE_REPETITIONS,
    DEFAULT_STAGE_B_CONTRACT,
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
    StageBContractProfile,
    semantic_stamp_sha256,
)


FRAMES_PER_WINDOW = 4
WINDOWS = 3
FRAMES = FRAMES_PER_WINDOW * WINDOWS
FORWARD_GAP_RESETS = WINDOWS - 1


def _stamps() -> list[int]:
    return [
        1_000_000_000
        + window * 10_000_000_000
        + local * 100_000_000
        for window in range(WINDOWS)
        for local in range(FRAMES_PER_WINDOW)
    ]


STAMPS = _stamps()


def make_profile(
    *,
    name: str = DEFAULT_STAGE_B_CONTRACT,
    development_only: bool = False,
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT,
) -> StageBContractProfile:
    return StageBContractProfile(
        name=name,
        development_only=development_only,
        aggregate_sha256=hashlib.sha256(name.encode()).hexdigest(),
        semantic_stamp_sha256=semantic_stamp_sha256(STAMPS),
        bag_relative_path=Path("stage_b_artifacts/synthetic"),
        manifest_relative_path=Path("stage_b_artifacts/synthetic.json"),
        evaluation_relative_path=Path(
            "stage_b_artifacts/synthetic_evaluation.json"
        ),
        frames=FRAMES,
        windows=WINDOWS,
        frames_per_window=FRAMES_PER_WINDOW,
        forward_gap_resets=FORWARD_GAP_RESETS,
        s_ref=11,
        s_meas=7,
        s_ref_by_window=(4, 3, 4),
        s_meas_by_window=(2, 3, 2),
        temporal_contract=temporal_contract,
    )


def install_profile(
    monkeypatch: pytest.MonkeyPatch, profile: StageBContractProfile
) -> None:
    def resolve(name: str) -> StageBContractProfile:
        if name != profile.name:
            raise ContractError(f"unexpected profile {name}")
        return profile

    monkeypatch.setattr(replay_audit, "stage_b_contract_profile", resolve)


def make_capture(
    profile: StageBContractProfile,
    *,
    loop_count: int = 1,
    evidence_kind: str = "rosbag",
    source_bag: str | None = None,
) -> dict:
    frames = []
    clocks = []
    input_frames = 0
    epoch = 0
    backward_resets = 0
    large_gap_resets = 0
    for loop_index in range(loop_count):
        for ordinal, stamp in enumerate(STAMPS):
            window = ordinal // profile.frames_per_window
            local = ordinal % profile.frames_per_window
            reset_reason = "none"
            if loop_index > 0 and ordinal == 0:
                epoch += 1
                backward_resets += 1
                reset_reason = "backward_sensor_stamp"
            elif local == 0 and window > 0:
                epoch += 1
                large_gap_resets += 1
                reset_reason = "measurement_gap"
            input_frames += 1
            confirmed = [f"{epoch}:1"] if local >= 1 else []
            semantic_sha256 = hashlib.sha256(
                f"{ordinal}|{bool(confirmed)}|local_id=1".encode()
            ).hexdigest()
            payload_sha256 = hashlib.sha256(
                f"{loop_index}|{epoch}|{ordinal}|{confirmed}".encode()
            ).hexdigest()
            frames.append(
                {
                    "stamp_ns": stamp,
                    "track_ids": confirmed,
                    "all_track_ids": confirmed,
                    "confirmed_payload_sha256": payload_sha256,
                    "confirmed_semantic_sha256": semantic_sha256,
                    "all_tracks_payload_sha256": payload_sha256,
                    "all_tracks_semantic_sha256": semantic_sha256,
                    "marker_actions": [3],
                    "diagnostic": {
                        "input_frames": input_frames,
                        "valid_frames": input_frames,
                        "output_frames": input_frames,
                        "adapter_errors": 0,
                        "processing_errors": 0,
                        "large_gap_resets": large_gap_resets,
                        "backward_time_resets": backward_resets,
                        "track_epoch": epoch,
                        "confirmed_tracks": len(confirmed),
                        "confirmed_output_tracks": len(confirmed),
                        "tentative_tracks": 0,
                        "reset_reason": reset_reason,
                    },
                }
            )
            clocks.append(stamp)
    return {
        "schema_version": 1,
        "artifact_kind": CAPTURE_KIND,
        "evidence_kind": evidence_kind,
        "source_bag": source_bag or f"/fixture/{loop_count}",
        "clocks_ns": clocks,
        "frames": frames,
    }


def make_bag(path: Path) -> Path:
    path.mkdir()
    (path / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
    (path / f"{path.name}_0.mcap").write_bytes(path.name.encode())
    return path.resolve()


def make_manifest(
    profile: StageBContractProfile,
    *,
    label: str,
    bag: Path,
) -> dict:
    role = replay_audit.CAPTURE_MANIFEST_ROLES[label]
    repetitions = CAPTURE_ROLE_REPETITIONS[role]
    return {
        "schema_version": 1,
        "artifact_kind": replay_audit.CAPTURE_MANIFEST_KIND,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_completed": True,
        "accepted_for_evaluation": (
            role == "formal_evaluation" and not profile.development_only
        ),
        "stage_c_accepted": False,
        "capture_role": role,
        "contract_profile": profile.name,
        "evidence_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_ACCEPTANCE_INPUT"
        ),
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "input": {
            "result_binding": {
                "aggregate_sha256": profile.aggregate_sha256,
                "semantic_stamp_sha256": profile.semantic_stamp_sha256,
            },
            "temporal_contract": profile.temporal_contract,
        },
        "expected": {
            "frames": profile.frames,
            "windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
            "stage_b_temporal_contract": profile.temporal_contract,
            "repetitions": repetitions,
            "capture_frames": profile.frames * repetitions,
        },
        "frozen_sets": {
            "S_all": profile.frames,
            "S_ref": profile.s_ref,
            "S_meas": profile.s_meas,
        },
        "replay_contract": {
            "capture_role": role,
            "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[role],
            "repetitions": repetitions,
            "player_delay_s": 2.0,
            "expected_frames_per_repetition": profile.frames,
            "expected_capture_frames": profile.frames * repetitions,
        },
        "output_bag": str(bag),
        "output_bag_identity": bag_identity(bag),
    }


def make_real_capture_set(
    tmp_path: Path, profile: StageBContractProfile
) -> tuple[dict[str, dict], dict[str, dict]]:
    bags = {
        label: make_bag(tmp_path / f"{label}_bag")
        for label in ("formal", "slow", "loop")
    }
    formal = make_capture(profile, source_bag=str(bags["formal"]))
    slow = copy.deepcopy(formal)
    slow["source_bag"] = str(bags["slow"])
    loop = make_capture(
        profile,
        loop_count=EXPECTED_LOOP_EPOCHS,
        source_bag=str(bags["loop"]),
    )
    captures = {"formal": formal, "slow": slow, "loop": loop}
    manifests = {
        label: make_manifest(profile, label=label, bag=bags[label])
        for label in bags
    }
    return captures, manifests


def call_audit(
    captures: dict[str, dict],
    profile: StageBContractProfile,
    manifests: dict[str, dict] | None = None,
) -> dict:
    manifests = manifests or {}
    return audit_replay_time(
        captures["formal"],
        captures["slow"],
        captures["loop"],
        contract_name=profile.name,
        formal_capture_manifest=manifests.get("formal"),
        slow_capture_manifest=manifests.get("slow"),
        loop_capture_manifest=manifests.get("loop"),
    )


def test_default_contract_remains_backward_compatible_and_profile_driven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile()
    install_profile(monkeypatch, profile)
    formal = make_capture(profile)
    captures = {
        "formal": formal,
        "slow": copy.deepcopy(formal),
        "loop": make_capture(profile, loop_count=EXPECTED_LOOP_EPOCHS),
    }

    report = call_audit(captures, profile)

    assert report["accepted"] is True
    assert report["evidence_status"] == "ROSBAG_AUDITED"
    assert report["contract_profile"] == DEFAULT_STAGE_B_CONTRACT
    assert report["development_only"] is False
    assert report["formal_acceptance_eligible"] is True
    assert report["result_binding"] == {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    assert report["frozen_sets"] == {
        "S_all": profile.frames,
        "S_ref": profile.s_ref,
        "S_meas": profile.s_meas,
    }
    assert report["requirements"]["formal_frames"] == profile.frames
    assert report["requirements"]["formal_windows"] == profile.windows
    assert report["requirements"]["frames_per_window"] == (
        profile.frames_per_window
    )
    assert report["requirements"]["forward_gap_resets"] == (
        profile.forward_gap_resets
    )
    assert report["requirements"]["temporal_contract"] == (
        profile.temporal_contract
    )
    assert report["formal"]["window_lengths"] == [
        profile.frames_per_window
    ] * profile.windows
    manifest_status = report["inputs"]["capture_manifests"]
    assert manifest_status["status"] == "LEGACY_SEALED5_COMPATIBILITY"
    assert manifest_status["provided"] is False


def test_nondefault_real_bags_require_all_capture_manifests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile(name="synthetic-sealed-v1")
    install_profile(monkeypatch, profile)
    captures = {
        "formal": make_capture(profile),
        "slow": make_capture(profile),
        "loop": make_capture(profile, loop_count=EXPECTED_LOOP_EPOCHS),
    }

    with pytest.raises(ContractError, match="requires formal/slow/loop"):
        call_audit(captures, profile)


def test_nondefault_real_bags_accept_exact_manifest_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = make_profile(
        name="synthetic-scan-end-v1",
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    install_profile(monkeypatch, profile)
    captures, manifests = make_real_capture_set(tmp_path, profile)

    report = call_audit(captures, profile, manifests)

    assert report["accepted"] is True
    assert report["temporal_contract"] == SCAN_END_TEMPORAL_CONTRACT
    contract = report["inputs"]["capture_manifests"]
    assert contract["required"] is True
    assert contract["validated"] is True
    assert contract["status"] == "CAPTURE_MANIFESTS_VERIFIED"
    assert set(contract["captures"]) == {"formal", "slow", "loop"}
    assert {
        item["contract_profile"] for item in contract["captures"].values()
    } == {profile.name}


def test_development_profile_is_marked_and_can_never_formally_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = make_profile(
        name="synthetic-development-v1",
        development_only=True,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )
    install_profile(monkeypatch, profile)
    captures, manifests = make_real_capture_set(tmp_path, profile)

    report = call_audit(captures, profile, manifests)

    assert report["accepted"] is False
    assert report["evidence_status"] == "DEVELOPMENT_ONLY"
    assert report["evidence_scope"] == "DEVELOPMENT_ONLY"
    assert report["audit_scope"] == "DEVELOPMENT_ONLY"
    assert report["development_only"] is True
    assert report["formal_acceptance_eligible"] is False
    assert "contract_profile_formal_acceptance_eligible" in report["failures"]
    assert report["checks"][
        "contract_profile_formal_acceptance_eligible"
    ]["passed"] is False


def test_loop_capture_manifest_profile_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = make_profile(name="synthetic-sealed-v1")
    install_profile(monkeypatch, profile)
    captures, manifests = make_real_capture_set(tmp_path, profile)
    manifests["loop"]["contract_profile"] = "another-profile"

    with pytest.raises(ContractError, match="loop capture profile/scope"):
        call_audit(captures, profile, manifests)


def test_formal_capture_manifest_role_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = make_profile(name="synthetic-sealed-v1")
    install_profile(monkeypatch, profile)
    captures, manifests = make_real_capture_set(tmp_path, profile)
    manifests["formal"]["capture_role"] = "slow_rate_audit"

    with pytest.raises(ContractError, match="formal capture role differs"):
        call_audit(captures, profile, manifests)


def test_slow_capture_manifest_result_binding_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = make_profile(name="synthetic-sealed-v1")
    install_profile(monkeypatch, profile)
    captures, manifests = make_real_capture_set(tmp_path, profile)
    manifests["slow"]["input"]["result_binding"][
        "aggregate_sha256"
    ] = "0" * 64

    with pytest.raises(ContractError, match="slow capture result binding"):
        call_audit(captures, profile, manifests)


def test_loop_capture_manifest_output_identity_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = make_profile(name="synthetic-sealed-v1")
    install_profile(monkeypatch, profile)
    captures, manifests = make_real_capture_set(tmp_path, profile)
    manifests["loop"]["output_bag_identity"][
        "aggregate_sha256"
    ] = "0" * 64

    with pytest.raises(ContractError, match="output bag identity differs"):
        call_audit(captures, profile, manifests)


def test_nondefault_fixture_mode_keeps_manifest_optional_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile(name="synthetic-fixture-v1")
    install_profile(monkeypatch, profile)
    formal = make_capture(profile, evidence_kind="fixture")
    captures = {
        "formal": formal,
        "slow": copy.deepcopy(formal),
        "loop": make_capture(
            profile,
            loop_count=EXPECTED_LOOP_EPOCHS,
            evidence_kind="fixture",
        ),
    }

    report = call_audit(captures, profile)

    assert report["accepted"] is False
    assert report["evidence_status"] == "FIXTURE_ONLY"
    assert "real_rosbag_evidence" in report["failures"]
    assert report["inputs"]["capture_manifests"]["status"] == (
        "FIXTURE_COMPATIBILITY"
    )


def test_missing_reset_cleanup_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile()
    install_profile(monkeypatch, profile)
    formal = make_capture(profile)
    reset_index = profile.frames_per_window
    formal["frames"][reset_index]["track_ids"] = ["1:99"]
    formal["frames"][reset_index]["all_track_ids"] = ["1:99"]
    formal["frames"][reset_index]["diagnostic"]["confirmed_tracks"] = 1
    formal["frames"][reset_index]["diagnostic"][
        "confirmed_output_tracks"
    ] = 1
    captures = {
        "formal": formal,
        "slow": make_capture(profile),
        "loop": make_capture(profile, loop_count=EXPECTED_LOOP_EPOCHS),
    }

    report = call_audit(captures, profile)

    assert report["accepted"] is False
    assert "formal_reset_cleanup" in report["failures"]


def test_lifecycle_diagnostic_mismatch_is_rejected() -> None:
    profile = make_profile()
    capture = make_capture(profile)
    capture["frames"][2]["diagnostic"]["confirmed_output_tracks"] = 2
    with pytest.raises(ContractError, match="confirmed output count differs"):
        normalize_capture(capture, "tampered")


def test_slow_identity_difference_is_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile()
    install_profile(monkeypatch, profile)
    formal = make_capture(profile)
    slow = make_capture(profile)
    slow["frames"][2]["track_ids"] = ["0:2"]
    slow["frames"][2]["all_track_ids"] = ["0:2"]
    captures = {
        "formal": formal,
        "slow": slow,
        "loop": make_capture(profile, loop_count=EXPECTED_LOOP_EPOCHS),
    }

    report = call_audit(captures, profile)

    assert report["accepted"] is False
    assert "slow_track_ids_equal_formal" in report["failures"]


def test_truncated_loop_can_never_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile()
    install_profile(monkeypatch, profile)
    loop = make_capture(profile, loop_count=EXPECTED_LOOP_EPOCHS)
    del loop["frames"][:3]
    captures = {
        "formal": make_capture(profile),
        "slow": make_capture(profile),
        "loop": loop,
    }

    report = call_audit(captures, profile)

    assert report["accepted"] is False
    assert "loop_frame_count" in report["failures"]
    assert "loop_epoch_lengths" in report["failures"]


def test_slow_full_state_or_covariance_change_is_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = make_profile()
    install_profile(monkeypatch, profile)
    slow = make_capture(profile)
    slow["frames"][2]["confirmed_payload_sha256"] = "a" * 64
    slow["frames"][2]["confirmed_semantic_sha256"] = "b" * 64
    captures = {
        "formal": make_capture(profile),
        "slow": slow,
        "loop": make_capture(profile, loop_count=EXPECTED_LOOP_EPOCHS),
    }

    report = call_audit(captures, profile)

    assert report["accepted"] is False
    assert "slow_full_track_payloads_equal_formal" in report["failures"]
    assert "slow_epoch_normalized_semantics_equal_formal" in (
        report["failures"]
    )


def test_cli_contract_default_and_manifest_arguments_are_explicit() -> None:
    parser = argument_parser()
    parsed = parser.parse_args(
        [
            "--formal-capture-json",
            "formal.json",
            "--slow-capture-json",
            "slow.json",
            "--loop-capture-json",
            "loop.json",
            "--output",
            "report.json",
        ]
    )
    assert parsed.contract == DEFAULT_STAGE_B_CONTRACT
    assert parsed.formal_capture_manifest is None
    assert parsed.slow_capture_manifest is None
    assert parsed.loop_capture_manifest is None


def test_cli_rejects_nondefault_real_bags_without_manifest_set() -> None:
    contract = next(
        name
        for name in replay_audit.STAGE_B_CONTRACT_PROFILES
        if name != DEFAULT_STAGE_B_CONTRACT
    )
    parsed = argument_parser().parse_args(
        [
            "--contract",
            contract,
            "--formal-bag",
            "formal",
            "--slow-bag",
            "slow",
            "--loop-bag",
            "loop",
            "--output",
            "report.json",
        ]
    )
    with pytest.raises(ContractError, match="required as a complete set"):
        replay_audit._validate_cli_manifest_dependencies(parsed)
