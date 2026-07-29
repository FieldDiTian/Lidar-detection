from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_c_replay_time import (
    CAPTURE_KIND,
    ContractError,
    EXPECTED_LOOP_EPOCHS,
    audit_replay_time,
    normalize_capture,
)
from run_stage_c_windows import (
    EXPECTED_FORWARD_GAP_RESETS,
    EXPECTED_FRAMES,
    EXPECTED_FRAMES_PER_WINDOW,
    EXPECTED_STAGE_B_AGGREGATE_SHA256,
    EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256,
    EXPECTED_WINDOWS,
)


STAGE_B_EVALUATION_PATH = (
    ROOT
    / "stage_b_artifacts"
    / "stage_b_prod_sealed5_v1_evaluation.json"
)
pytestmark = pytest.mark.skipif(
    not STAGE_B_EVALUATION_PATH.is_file(),
    reason=(
        "optional recorded Stage-B replay-time artifact is absent; "
        "recorded-data regression tests are opt-in"
    ),
)
STAGE_B_EVALUATION = (
    json.loads(STAGE_B_EVALUATION_PATH.read_text(encoding="utf-8"))
    if STAGE_B_EVALUATION_PATH.is_file()
    else {"frames": []}
)
STAMPS = [frame["stamp_ns"] for frame in STAGE_B_EVALUATION["frames"]]


def make_capture(loop_count: int = 1, evidence_kind: str = "rosbag") -> dict:
    frames = []
    clocks = []
    input_frames = 0
    epoch = 0
    backward_resets = 0
    large_gap_resets = 0
    for loop_index in range(loop_count):
        for ordinal, stamp in enumerate(STAMPS):
            window = ordinal // EXPECTED_FRAMES_PER_WINDOW
            local = ordinal % EXPECTED_FRAMES_PER_WINDOW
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
            confirmed = [f"{epoch}:1"] if local >= 5 else []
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
        "source_bag": f"/fixture/{loop_count}",
        "clocks_ns": clocks,
        "frames": frames,
    }


def test_complete_rosbag_records_pass_replay_time_audit() -> None:
    formal = make_capture()
    slow = copy.deepcopy(formal)
    slow["source_bag"] = "/fixture/slow"
    loop = make_capture(loop_count=EXPECTED_LOOP_EPOCHS)

    report = audit_replay_time(formal, slow, loop)

    assert report["accepted"] is True
    assert report["evidence_status"] == "ROSBAG_AUDITED"
    assert report["result_binding"] == {
        "aggregate_sha256": EXPECTED_STAGE_B_AGGREGATE_SHA256,
        "semantic_stamp_sha256": (
            EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256
        ),
    }
    assert report["requirements"]["formal_frames"] == EXPECTED_FRAMES
    assert report["requirements"]["formal_windows"] == EXPECTED_WINDOWS
    assert (
        report["requirements"]["frames_per_window"]
        == EXPECTED_FRAMES_PER_WINDOW
    )
    assert (
        report["requirements"]["forward_gap_resets"]
        == EXPECTED_FORWARD_GAP_RESETS
    )
    assert report["formal"]["frame_count"] == EXPECTED_FRAMES
    assert (
        report["formal"]["forward_gap_resets_final"]
        == EXPECTED_FORWARD_GAP_RESETS
    )
    assert report["loop"]["epoch_count"] == EXPECTED_LOOP_EPOCHS
    assert report["loop"]["epoch_lengths"] == [
        EXPECTED_FRAMES
    ] * EXPECTED_LOOP_EPOCHS
    assert report["loop"]["epoch_forward_gap_counts"] == [
        EXPECTED_FORWARD_GAP_RESETS
    ] * EXPECTED_LOOP_EPOCHS
    assert report["loop"]["forward_gap_resets_final"] == (
        EXPECTED_LOOP_EPOCHS * EXPECTED_FORWARD_GAP_RESETS
    )
    assert report["loop"]["backward_time_resets_final"] == (
        EXPECTED_LOOP_EPOCHS - 1
    )
    assert report["loop"]["reset_counter_final"] == EXPECTED_LOOP_EPOCHS - 1
    assert report["loop"]["epoch_reconfirmed"] == [
        True
    ] * EXPECTED_LOOP_EPOCHS


def test_fixture_evidence_can_never_pass() -> None:
    formal = make_capture(evidence_kind="fixture")
    report = audit_replay_time(
        formal,
        copy.deepcopy(formal),
        make_capture(
            loop_count=EXPECTED_LOOP_EPOCHS,
            evidence_kind="fixture",
        ),
    )
    assert report["accepted"] is False
    assert report["evidence_status"] == "FIXTURE_ONLY"
    assert "real_rosbag_evidence" in report["failures"]


def test_missing_reset_cleanup_fails_closed() -> None:
    formal = make_capture()
    formal["frames"][120]["track_ids"] = ["1:99"]
    formal["frames"][120]["all_track_ids"] = ["1:99"]
    formal["frames"][120]["diagnostic"]["confirmed_tracks"] = 1
    formal["frames"][120]["diagnostic"]["confirmed_output_tracks"] = 1
    report = audit_replay_time(
        formal,
        make_capture(),
        make_capture(loop_count=EXPECTED_LOOP_EPOCHS),
    )
    assert report["accepted"] is False
    assert "formal_reset_cleanup" in report["failures"]


def test_lifecycle_diagnostic_mismatch_is_rejected() -> None:
    capture = make_capture()
    capture["frames"][10]["diagnostic"]["confirmed_output_tracks"] = 2
    with pytest.raises(ContractError, match="confirmed output count differs"):
        normalize_capture(capture, "tampered")


def test_slow_identity_difference_is_detected() -> None:
    formal = make_capture()
    slow = make_capture()
    slow["frames"][10]["track_ids"] = ["0:2"]
    slow["frames"][10]["all_track_ids"] = ["0:2"]
    report = audit_replay_time(
        formal,
        slow,
        make_capture(loop_count=EXPECTED_LOOP_EPOCHS),
    )
    assert report["accepted"] is False
    assert "slow_track_ids_equal_formal" in report["failures"]


def test_truncated_loop_can_never_pass() -> None:
    loop = make_capture(loop_count=EXPECTED_LOOP_EPOCHS)
    del loop["frames"][:43]
    report = audit_replay_time(
        make_capture(),
        make_capture(),
        loop,
    )
    assert report["accepted"] is False
    assert "loop_frame_count" in report["failures"]
    assert "loop_epoch_lengths" in report["failures"]


def test_slow_full_state_or_covariance_change_is_detected() -> None:
    slow = make_capture()
    slow["frames"][100]["confirmed_payload_sha256"] = "a" * 64
    slow["frames"][100]["confirmed_semantic_sha256"] = "b" * 64
    report = audit_replay_time(
        make_capture(),
        slow,
        make_capture(loop_count=EXPECTED_LOOP_EPOCHS),
    )
    assert report["accepted"] is False
    assert "slow_full_track_payloads_equal_formal" in report["failures"]
    assert "slow_epoch_normalized_semantics_equal_formal" in (
        report["failures"]
    )
