from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage_c_internal_invariance as audit_module
from audit_stage_c_internal_invariance import (
    compare_payload_sequences,
    payload_stream_sha256,
)
from generate_stage_c_tested_source import ManifestError
from run_stage_c_windows import ContractError


def test_length_framed_payload_hash_is_unambiguous() -> None:
    first = [b"a", b"bc"]
    second = [b"ab", b"c"]

    assert b"".join(first) == b"".join(second)
    assert payload_stream_sha256(first) != payload_stream_sha256(second)
    expected = hashlib.sha256(
        struct.pack("<Q", 1) + b"a" + struct.pack("<Q", 2) + b"bc"
    ).hexdigest()
    assert payload_stream_sha256(first) == expected


def test_exact_payload_sequence_passes() -> None:
    payloads = [b"frame-0", b"frame-1", b""]

    report = compare_payload_sequences(payloads, list(payloads))

    assert report["baseline_messages"] == 3
    assert report["candidate_messages"] == 3
    assert report["mismatched_messages"] == 0
    assert report["mismatched_ordinals"] == []
    assert report["exact_serialized_payload_equality"] is True
    assert report["baseline_payload_stream_sha256"] == report[
        "candidate_payload_stream_sha256"
    ]


def test_payload_and_count_mismatches_are_reported_by_ordinal() -> None:
    report = compare_payload_sequences(
        [b"same", b"baseline", b"extra"],
        [b"same", b"candidate"],
    )

    assert report["baseline_messages"] == 3
    assert report["candidate_messages"] == 2
    assert report["mismatched_messages"] == 2
    assert report["mismatched_ordinals"] == [1, 2]
    assert report["exact_serialized_payload_equality"] is False


def test_build_audit_requires_internal_equality_and_observed_canonical_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        audit_module,
        "stage_b_contract_profile",
        lambda _name: SimpleNamespace(name="test-contract", frames=2),
    )
    monkeypatch.setattr(
        audit_module,
        "_validate_capture",
        lambda **_kwargs: {"validated": True},
    )

    def read_topic(path: Path, topic: str):
        if topic == audit_module.DEFAULT_TOPIC:
            return audit_module.EXPECTED_TOPIC_TYPE, [b"all-0", b"all-1"]
        if "baseline" in path.name:
            return audit_module.EXPECTED_TOPIC_TYPE, [b"old-0", b"old-1"]
        return audit_module.EXPECTED_TOPIC_TYPE, [b"new-0", b"old-1"]

    monkeypatch.setattr(audit_module, "_read_topic", read_topic)
    report = audit_module.build_audit(
        contract_name="test-contract",
        baseline_bag=tmp_path / "baseline",
        baseline_capture=tmp_path / "baseline.json",
        candidate_bag=tmp_path / "candidate",
        candidate_capture=tmp_path / "candidate.json",
    )

    assert report["accepted"] is True
    assert report["failures"] == []
    assert report["comparison"]["exact_serialized_payload_equality"] is True
    assert (
        report["canonical_comparison"]["exact_serialized_payload_equality"]
        is False
    )
    assert report["claim_boundary"] == {
        "proves_serialized_all_tracks_payload_unchanged": True,
        "canonical_output_observed_to_differ": True,
        "recorder_receive_timestamps_compared": False,
        "ground_truth_used": False,
        "target_count_cap_used": False,
        "association_or_mn_modified": False,
    }


def test_build_audit_rejects_a_noop_canonical_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        audit_module,
        "stage_b_contract_profile",
        lambda _name: SimpleNamespace(name="test-contract", frames=1),
    )
    monkeypatch.setattr(
        audit_module,
        "_validate_capture",
        lambda **_kwargs: {"validated": True},
    )
    monkeypatch.setattr(
        audit_module,
        "_read_topic",
        lambda _path, _topic: (
            audit_module.EXPECTED_TOPIC_TYPE,
            [b"same"],
        ),
    )

    report = audit_module.build_audit(
        contract_name="test-contract",
        baseline_bag=tmp_path / "baseline",
        baseline_capture=tmp_path / "baseline.json",
        candidate_bag=tmp_path / "candidate",
        candidate_capture=tmp_path / "candidate.json",
    )

    assert report["accepted"] is False
    assert report["failures"] == ["canonical_policy_no_observed_change"]


@pytest.mark.parametrize("error_type", [ContractError, ManifestError])
def test_cli_fails_cleanly_for_dependency_contract_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error_type: type[Exception],
) -> None:
    def fail_audit(**_kwargs):
        raise error_type("deliberate dependency failure")

    monkeypatch.setattr(audit_module, "build_audit", fail_audit)
    output = tmp_path / "audit.json"
    result = audit_module.main(
        [
            "--contract",
            "invalid-for-test",
            "--baseline-bag",
            str(tmp_path / "baseline"),
            "--baseline-capture",
            str(tmp_path / "baseline.json"),
            "--candidate-bag",
            str(tmp_path / "candidate"),
            "--candidate-capture",
            str(tmp_path / "candidate.json"),
            "--output",
            str(output),
        ]
    )

    assert result == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert "Stage-C internal invariance audit failed" in captured.err
    assert "deliberate dependency failure" in captured.err
