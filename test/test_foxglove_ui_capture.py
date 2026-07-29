#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))

import capture_foxglove_ui as capture_ui  # noqa: E402
from capture_foxglove_ui import (  # noqa: E402
    ALLOWED_PROCESS_RETURN_CODES,
    ARTIFACT_KIND,
    CaptureError,
    _canonical_manifest_sha256,
    _scan_logs,
    _validate_frozen_runtime,
    _write_json_atomic_new,
)
from build_foxglove_demo_bag import UI_CAPTURE_TOPIC_TYPES  # noqa: E402


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fake_process(path: Path, text: str, return_code: int = 0):
    path.write_text(text, encoding="utf-8")
    return SimpleNamespace(
        command=("fake", "command"),
        log_path=path,
        process=SimpleNamespace(poll=lambda: return_code),
    )


def test_manifest_digest_ignores_only_its_own_digest():
    manifest = {
        "schema_version": 1,
        "artifact_kind": ARTIFACT_KIND,
        "capture_completed": True,
    }
    digest = _canonical_manifest_sha256(manifest)
    manifest["manifest_sha256"] = "not-the-digest"
    assert _canonical_manifest_sha256(manifest) == digest
    manifest["capture_completed"] = False
    assert _canonical_manifest_sha256(manifest) != digest


def test_log_scan_accepts_clean_shutdown(tmp_path):
    processes = {
        "tracker": fake_process(
            tmp_path / "tracker.log",
            "[INFO] Stage C ready\n[INFO] signal_handler(SIGINT)\n",
            -2,
        ),
        "recorder": fake_process(
            tmp_path / "record.log",
            "[INFO] Recording stopped\n",
            0,
        ),
    }
    records, audit = _scan_logs(processes)
    assert audit["accepted"] is True
    assert audit["blocking_findings"] == []
    assert records["tracker"]["return_code"] in ALLOWED_PROCESS_RETURN_CODES


def test_log_scan_rejects_runtime_error(tmp_path):
    processes = {
        "tracker": fake_process(
            tmp_path / "tracker.log",
            "[ERROR] processing failed\n",
        ),
    }
    with pytest.raises(CaptureError, match="blocking runtime log"):
        _scan_logs(processes)


def test_capture_topic_set_is_exact_and_truth_free():
    assert len(UI_CAPTURE_TOPIC_TYPES) == 14
    assert "/transponder/in" not in UI_CAPTURE_TOPIC_TYPES
    assert "/perception/tracked_objects" not in UI_CAPTURE_TOPIC_TYPES
    assert UI_CAPTURE_TOPIC_TYPES[
        "/lidar_detection/tracked_vehicles_low_latency"
    ] == "sensor_msgs/msg/PointCloud2"
    assert UI_CAPTURE_TOPIC_TYPES[
        "/lidar_detection/tracked_vehicle_low_latency_markers"
    ] == "visualization_msgs/msg/MarkerArray"


def frozen_runtime_fixture(tmp_path, monkeypatch):
    binary = tmp_path / "target_tracking_node"
    binary.write_bytes(b"fixture tracker binary")
    binary.chmod(0o755)
    config = tmp_path / "laguna_target_tracking.yaml"
    config.write_bytes(b"/**:\\n  ros__parameters:\\n    fixture: true\\n")
    source = {
        "manifest_sha256": "1" * 64,
        "compiled_manifest_sha256": "2" * 64,
        "file_count": 52,
        "compiled_file_count": 29,
    }
    tested_source = {"manifest_sha256": "3" * 64}
    acceptance = {
        "source_identity": {
            "source_manifest_sha256": source["manifest_sha256"],
            "compiled_source_manifest_sha256": (
                source["compiled_manifest_sha256"]
            ),
            "source_file_count": source["file_count"],
            "compiled_source_file_count": source["compiled_file_count"],
            "tested_source_manifest_sha256": (
                tested_source["manifest_sha256"]
            ),
            "binary_sha256": hashlib.sha256(
                binary.read_bytes()
            ).hexdigest(),
            "config_sha256": hashlib.sha256(
                config.read_bytes()
            ).hexdigest(),
        }
    }
    verification_calls = []
    monkeypatch.setattr(
        capture_ui,
        "build_source_identity",
        lambda repository: source,
    )

    def verify(manifest, **arguments):
        verification_calls.append((manifest, arguments))
        return []

    monkeypatch.setattr(capture_ui, "verify_manifest", verify)
    return (
        binary,
        config,
        acceptance,
        tested_source,
        source,
        verification_calls,
    )


def test_frozen_runtime_matches_stage_c_acceptance(
    tmp_path, monkeypatch
):
    (
        binary,
        config,
        acceptance,
        tested_source,
        source,
        verification_calls,
    ) = frozen_runtime_fixture(tmp_path, monkeypatch)
    command, binding = _validate_frozen_runtime(
        repository=REPOSITORY,
        tracker_binary=binary,
        tracker_config=config,
        stage_c_acceptance=acceptance,
        tested_source_manifest=tested_source,
    )
    expected = acceptance["source_identity"]
    assert binding["binary"]["sha256"] == expected["binary_sha256"]
    assert binding["config"]["sha256"] == expected["config_sha256"]
    assert (
        binding["source_manifest_sha256"]
        == expected["source_manifest_sha256"]
    )
    assert (
        binding["compiled_source_manifest_sha256"]
        == expected["compiled_source_manifest_sha256"]
    )
    assert binding["source_file_count"] == source["file_count"]
    assert len(verification_calls) == 1
    assert verification_calls[0][1] == {
        "verify_live_artifacts": True,
        "expected_repository": REPOSITORY,
    }
    assert command[0].endswith("/target_tracking_node")
    assert command[1:] == (
        "--ros-args",
        "--params-file",
        str(config.resolve()),
        "-p",
        "use_sim_time:=true",
    )


def test_frozen_runtime_rejects_wrong_tested_source_digest(
    tmp_path, monkeypatch
):
    (
        binary,
        config,
        acceptance,
        tested_source,
        _,
        _,
    ) = frozen_runtime_fixture(tmp_path, monkeypatch)
    tested_source = dict(tested_source)
    tested_source["manifest_sha256"] = "0" * 64
    with pytest.raises(CaptureError, match="tested-source manifest differs"):
        _validate_frozen_runtime(
            repository=REPOSITORY,
            tracker_binary=binary,
            tracker_config=config,
            stage_c_acceptance=acceptance,
            tested_source_manifest=tested_source,
        )


def test_frozen_runtime_rejects_full_manifest_verification_failure(
    tmp_path, monkeypatch
):
    (
        binary,
        config,
        acceptance,
        tested_source,
        _,
        _,
    ) = frozen_runtime_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        capture_ui,
        "verify_manifest",
        lambda manifest, **arguments: ["source:tampered"],
    )
    with pytest.raises(CaptureError, match="full live verification"):
        _validate_frozen_runtime(
            repository=REPOSITORY,
            tracker_binary=binary,
            tracker_config=config,
            stage_c_acceptance=acceptance,
            tested_source_manifest=tested_source,
        )


def test_atomic_manifest_write_refuses_overwrite(tmp_path):
    output = tmp_path / "manifest.json"
    _write_json_atomic_new(output, {"accepted": True})
    assert load_json(output) == {"accepted": True}
    assert list(tmp_path.glob(".*.tmp")) == []
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _write_json_atomic_new(output, {"accepted": False})
    assert load_json(output) == {"accepted": True}
