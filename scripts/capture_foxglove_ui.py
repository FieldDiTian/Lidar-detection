#!/usr/bin/env python3
"""Capture and audit a truth-free Laguna Stage-C Foxglove source bag.

This runner is deliberately outside the formal Stage-C acceptance surface.
It replays the sealed Stage-B result through the already-qualified tracker,
records the canonical outputs plus the two fresh UI topics, then binds the
finalized MCAP, process logs, runtime binary/configuration, and tested source
identity in a deterministic manifest.  The resulting artifact is eligible
only as Foxglove visualization evidence; it cannot change Stage-C metrics.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))

from build_foxglove_demo_bag import (  # noqa: E402
    LOW_LATENCY_CLOUD_TOPIC,
    LOW_LATENCY_MARKERS_TOPIC,
    UI_CAPTURE_TOPIC_TYPES,
    _bag_identity,
    _canonical_json_sha256,
    _metadata_count_summary,
    _read_low_latency_join,
    _serialized_sequence_sha256,
    _serialized_topic_sequences,
)
from generate_stage_c_tested_source import (  # noqa: E402
    build_source_identity,
    verify_manifest,
)
from run_stage_c_windows import (  # noqa: E402
    DEFAULT_OUTPUT_TOPICS,
    INPUT_TOPIC,
    PASS_THROUGH_TOPICS,
    ManagedProcess,
    _load_json,
    _wait_for_text,
    build_replay_plan,
    file_sha256,
    validate_tracker_invocation,
)


SCHEMA_VERSION = 1
ARTIFACT_KIND = "foxglove_ui_source_capture_manifest"
EXPECTED_FRAMES = 600
EXPECTED_WINDOWS = 5
EXPECTED_FRAMES_PER_WINDOW = 120
EXPECTED_CLOCK_MESSAGES = 13_948
EXPECTED_STAGE_B_AGGREGATE_SHA256 = (
    "209cbbeb195c4674f5d3dfa17568fbfbc"
    "96d2c85a46b7c7140028ccb18b79096"
)
EXPECTED_SEMANTIC_STAMP_SHA256 = (
    "9418d29d6de3f4d2a13a2d734cc046e"
    "7f9af6471601afc841d3e50327e523f1c"
)
READY_TEXT = "Stage C ready:"
ALLOWED_PROCESS_RETURN_CODES = frozenset({-2, 0, 130})
ERROR_PATTERN = re.compile(
    r"\b(?:ERROR|FATAL|Traceback|exception)\b", re.IGNORECASE
)


class CaptureError(RuntimeError):
    """A fail-closed UI capture or provenance failure."""


def _canonical_manifest_sha256(value: Mapping[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("manifest_sha256", None)
    return _canonical_json_sha256(unsigned)


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise CaptureError(f"required file is missing: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": file_sha256(resolved),
    }


def _write_json_atomic_new(path: Path, value: Mapping[str, Any]) -> None:
    """Atomically create a JSON artifact without overwriting any output."""

    resolved = path.resolve()
    if resolved.exists():
        raise FileExistsError(f"refusing to overwrite {resolved}")
    temporary = resolved.with_name(
        f".{resolved.name}.{os.getpid()}.tmp"
    )
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, resolved)
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _stop_process(process: ManagedProcess) -> None:
    """Stop one owned process group, including a bounded SIGKILL fallback."""

    try:
        process.interrupt()
        return
    except (OSError, subprocess.SubprocessError, TimeoutError) as error:
        first_error = error
    try:
        if process.process.poll() is None:
            os.killpg(process.process.pid, signal.SIGKILL)
            process.process.wait(timeout=5.0)
    except (OSError, subprocess.SubprocessError, TimeoutError) as error:
        raise CaptureError(
            f"failed to stop owned process group {process.process.pid}: "
            f"{first_error}; SIGKILL fallback: {error}"
        ) from error
    finally:
        if not process.log.closed:
            process.log.close()


def _stop_all_processes(
    processes: Sequence[ManagedProcess],
) -> list[str]:
    """Attempt every cleanup even if an earlier owned process fails."""

    failures: list[str] = []
    for process in processes:
        try:
            _stop_process(process)
        except CaptureError as error:
            failures.append(str(error))
    return failures


def _git_provenance(repository: Path) -> dict[str, Any]:
    head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--short"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "git_head": head,
        "git_dirty": bool(status),
        "git_status_short": status,
        "ros_domain_id": str(os.environ["ROS_DOMAIN_ID"]),
        "runner": _file_record(Path(__file__)),
    }


def _validate_frozen_runtime(
    *,
    repository: Path,
    tracker_binary: Path,
    tracker_config: Path,
    stage_c_acceptance: Mapping[str, Any],
    tested_source_manifest: Mapping[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    expected = stage_c_acceptance.get("source_identity")
    if not isinstance(expected, Mapping):
        raise CaptureError("Stage-C acceptance has no source_identity")
    source = build_source_identity(repository)
    expected_source = {
        "source_manifest_sha256": expected.get("source_manifest_sha256"),
        "compiled_source_manifest_sha256": expected.get(
            "compiled_source_manifest_sha256"
        ),
        "source_file_count": expected.get("source_file_count"),
        "compiled_source_file_count": expected.get(
            "compiled_source_file_count"
        ),
    }
    observed_source = {
        "source_manifest_sha256": source.get("manifest_sha256"),
        "compiled_source_manifest_sha256": source.get(
            "compiled_manifest_sha256"
        ),
        "source_file_count": source.get("file_count"),
        "compiled_source_file_count": source.get("compiled_file_count"),
    }
    if observed_source != expected_source:
        raise CaptureError(
            "current Stage-C behavior surface differs from acceptance: "
            f"{observed_source} != {expected_source}"
        )
    tested_failures = verify_manifest(
        tested_source_manifest,
        verify_live_artifacts=True,
        expected_repository=repository,
    )
    if tested_failures:
        raise CaptureError(
            "tested-source manifest failed full live verification: "
            f"{tested_failures}"
        )
    tested_digest = tested_source_manifest.get("manifest_sha256")
    if tested_digest != expected.get("tested_source_manifest_sha256"):
        raise CaptureError("tested-source manifest differs from acceptance")
    binary = tracker_binary.resolve()
    config = tracker_config.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise CaptureError(f"tracker binary is not executable: {binary}")
    if not config.is_file():
        raise CaptureError(f"tracker config is missing: {config}")
    binary_hash = file_sha256(binary)
    config_hash = file_sha256(config)
    if binary_hash != expected.get("binary_sha256"):
        raise CaptureError("tracker binary differs from Stage-C acceptance")
    if config_hash != expected.get("config_sha256"):
        raise CaptureError("tracker config differs from Stage-C acceptance")
    command = validate_tracker_invocation(
        (
            str(binary),
            "--ros-args",
            "--params-file",
            str(config),
            "-p",
            "use_sim_time:=true",
        ),
        binary,
        config,
    )
    return (
        command,
        {
            "binary": _file_record(binary),
            "config": _file_record(config),
            **observed_source,
            "tested_source_manifest_sha256": tested_digest,
            "source_matches_stage_c_acceptance": True,
            "binary_config_match_stage_c_acceptance": True,
            "tracker_command": command,
        },
    )


def _exact_topic_audit(
    bag: Path,
    *,
    expected_stamps: Sequence[int],
    formal_bag: Path,
) -> dict[str, Any]:
    topics = tuple(sorted(UI_CAPTURE_TOPIC_TYPES))
    sequences, types = _serialized_topic_sequences(bag, topics)
    if types != UI_CAPTURE_TOPIC_TYPES:
        missing = sorted(set(UI_CAPTURE_TOPIC_TYPES) - set(types))
        unexpected = sorted(set(types) - set(UI_CAPTURE_TOPIC_TYPES))
        wrong = {
            topic: {
                "observed": types.get(topic),
                "expected": expected_type,
            }
            for topic, expected_type in UI_CAPTURE_TOPIC_TYPES.items()
            if types.get(topic) != expected_type
        }
        raise CaptureError(
            "UI bag topic/type set differs: "
            f"missing={missing}, unexpected={unexpected}, wrong={wrong}"
        )
    counts = {topic: len(messages) for topic, messages in sequences.items()}
    expected_counts = {
        topic: (
            EXPECTED_CLOCK_MESSAGES if topic == "/clock" else EXPECTED_FRAMES
        )
        for topic in UI_CAPTURE_TOPIC_TYPES
    }
    if counts != expected_counts:
        raise CaptureError(
            f"UI bag exact topic counts differ: {counts} != {expected_counts}"
        )
    metadata = _metadata_count_summary(bag)
    if (
        metadata["message_count"] != sum(counts.values())
        or metadata["topic_message_count"] != sum(counts.values())
        or metadata["file_message_count"] != sum(counts.values())
    ):
        raise CaptureError(
            f"UI bag metadata count paths disagree: {metadata}"
        )
    _, _, low_audit = _read_low_latency_join(
        formal_bag=formal_bag,
        ui_bag=bag,
        expected_stamps=expected_stamps,
    )
    return {
        "accepted": True,
        "topic_types": dict(sorted(types.items())),
        "topic_counts": dict(sorted(counts.items())),
        "reader_message_count": sum(counts.values()),
        "metadata_counts": metadata,
        "topic_serialized_sequence_sha256": {
            topic: _serialized_sequence_sha256(messages)
            for topic, messages in sorted(sequences.items())
        },
        "semantic_stamp_sha256": EXPECTED_SEMANTIC_STAMP_SHA256,
        "semantic_stamps_equal_stage_b": True,
        "low_latency": low_audit,
        "truth_topics_absent": [
            "/transponder/in",
            "/perception/tracked_objects",
        ],
        "diagnostics_contract": {
            "adapter_errors": 0,
            "processing_errors": 0,
            "expected_forward_gap_resets": 4,
        },
    }


def _scan_logs(
    processes: Mapping[str, ManagedProcess],
) -> tuple[dict[str, Any], dict[str, Any]]:
    process_records: dict[str, Any] = {}
    findings: list[dict[str, Any]] = []
    for name, process in sorted(processes.items()):
        code = process.process.poll()
        if code not in ALLOWED_PROCESS_RETURN_CODES:
            raise CaptureError(
                f"{name} exited with unacceptable return code {code}"
            )
        text = process.log_path.read_text(
            encoding="utf-8", errors="replace"
        )
        for line_number, line in enumerate(text.splitlines(), start=1):
            if ERROR_PATTERN.search(line):
                findings.append(
                    {
                        "process": name,
                        "line": line_number,
                        "text": line,
                    }
                )
        process_records[name] = {
            "command": list(process.command),
            "return_code": code,
            "log": _file_record(process.log_path),
        }
    if findings:
        raise CaptureError(f"blocking runtime log findings: {findings}")
    return (
        process_records,
        {
            "blocking_findings": findings,
            "accepted": True,
            "policy": "ERROR/FATAL/Traceback/exception are blocking",
        },
    )


def capture(
    *,
    repository: Path,
    stage_b_bag: Path,
    stage_b_manifest_path: Path,
    stage_b_evaluation_path: Path,
    stage_c_formal_bag: Path,
    stage_c_acceptance_path: Path,
    tested_source_path: Path,
    tracker_binary: Path,
    tracker_config: Path,
    output_bag: Path,
    output_manifest: Path,
    playback_rate: float,
    player_delay_s: float,
    discovery_wait_s: float,
    timeout_s: float,
) -> dict[str, Any]:
    if "ROS_DOMAIN_ID" not in os.environ:
        raise CaptureError("set an isolated ROS_DOMAIN_ID explicitly")
    if output_bag.exists() or output_manifest.exists():
        raise FileExistsError(
            f"refusing to overwrite {output_bag} or {output_manifest}"
        )
    log_directory = output_bag.parent / f"{output_bag.name}_run_logs"
    if log_directory.exists():
        raise FileExistsError(f"refusing to overwrite {log_directory}")
    if playback_rate <= 0.0:
        raise CaptureError("playback rate must be positive")

    stage_b_manifest = _load_json(stage_b_manifest_path)
    stage_b_evaluation = _load_json(stage_b_evaluation_path)
    stage_c_acceptance = _load_json(stage_c_acceptance_path)
    tested_source = _load_json(tested_source_path)
    plan = build_replay_plan(
        stage_b_bag=stage_b_bag,
        manifest=stage_b_manifest,
        evaluation=stage_b_evaluation,
        output_bag=output_bag,
        output_topics=(
            *DEFAULT_OUTPUT_TOPICS,
            LOW_LATENCY_CLOUD_TOPIC,
            LOW_LATENCY_MARKERS_TOPIC,
        ),
        repository=repository,
    )
    binding = plan["input"]["result_binding"]
    if (
        binding.get("aggregate_sha256")
        != EXPECTED_STAGE_B_AGGREGATE_SHA256
        or binding.get("semantic_stamp_sha256")
        != EXPECTED_SEMANTIC_STAMP_SHA256
    ):
        raise CaptureError("Stage-B sealed binding differs")
    expected_stamps = [
        int(frame["stamp_ns"]) for frame in stage_b_evaluation["frames"]
    ]
    if len(expected_stamps) != EXPECTED_FRAMES:
        raise CaptureError("Stage-B evaluation frame count differs")
    formal_identity = _bag_identity(stage_c_formal_bag)
    expected_formal = stage_c_acceptance.get("formal_replay", {})
    if (
        formal_identity["aggregate_sha256"]
        != expected_formal.get("aggregate_sha256")
    ):
        raise CaptureError("formal Stage-C bag differs from acceptance")
    tracker_command, runtime_binding = _validate_frozen_runtime(
        repository=repository,
        tracker_binary=tracker_binary,
        tracker_config=tracker_config,
        stage_c_acceptance=stage_c_acceptance,
        tested_source_manifest=tested_source,
    )

    output_bag.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    log_directory.mkdir()
    environment = dict(os.environ)
    children: dict[str, ManagedProcess] = {}
    try:
        tracker = ManagedProcess.start(
            tracker_command,
            log_directory / "tracker.log",
            environment,
        )
        children["tracker"] = tracker
        _wait_for_text(tracker.log_path, READY_TEXT, timeout_s=60.0)
        if tracker.process.poll() is not None:
            raise CaptureError("tracker exited before replay")

        recorder_topics = tuple(sorted(UI_CAPTURE_TOPIC_TYPES))
        recorder = ManagedProcess.start(
            (
                "ros2",
                "bag",
                "record",
                "--storage",
                "mcap",
                "--storage-preset-profile",
                "zstd_fast",
                "--disable-keyboard-controls",
                "--node-name",
                "foxglove_ui_source_recorder",
                "--output",
                str(output_bag.resolve()),
                "--topics",
                *recorder_topics,
            ),
            log_directory / "record.log",
            environment,
        )
        children["recorder"] = recorder
        time.sleep(discovery_wait_s)
        if recorder.process.poll() is not None:
            raise CaptureError("recorder exited before replay")

        player = ManagedProcess.start(
            (
                "ros2",
                "bag",
                "play",
                str(stage_b_bag.resolve()),
                "--read-ahead-queue-size",
                "1000",
                "--rate",
                f"{playback_rate:.9f}",
                "--delay",
                f"{player_delay_s:.9f}",
                "--disable-keyboard-controls",
                "--wait-for-all-acked",
                "10000",
                "--topics",
                "/clock",
                INPUT_TOPIC,
                *PASS_THROUGH_TOPICS,
                "--remap",
                "__node:=foxglove_ui_source_player",
            ),
            log_directory / "play.log",
            environment,
        )
        children["player"] = player
        player_code = player.wait(timeout_s)
        _stop_process(player)
        if player_code != 0:
            raise CaptureError(f"player exited with {player_code}")
        time.sleep(1.0)
        _stop_process(recorder)
        _stop_process(tracker)

        capture_audit = _exact_topic_audit(
            output_bag,
            expected_stamps=expected_stamps,
            formal_bag=stage_c_formal_bag,
        )
        process_records, error_scan = _scan_logs(children)
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": ARTIFACT_KIND,
            "evidence_scope": "FOXGLOVE_VISUALIZATION_ONLY",
            "formal_acceptance_eligible": False,
            "stage_c_metrics_changed": False,
            "execution_status": "CAPTURE_COMPLETE",
            "capture_completed": True,
            "repository": str(repository.resolve()),
            "provenance": _git_provenance(repository),
            "input": {
                "stage_b_bag": str(stage_b_bag.resolve()),
                "stage_b_result_binding": dict(binding),
                "stage_b_verified_bag_identity": plan["input"][
                    "verified_bag_identity"
                ],
                "frames": EXPECTED_FRAMES,
                "windows": EXPECTED_WINDOWS,
                "frames_per_window": EXPECTED_FRAMES_PER_WINDOW,
                "formal_stage_c_bag": formal_identity,
            },
            "runtime_binding": runtime_binding,
            "replay_contract": {
                "playback_rate": playback_rate,
                "player_delay_s": player_delay_s,
                "discovery_wait_s": discovery_wait_s,
                "input_topics": [
                    "/clock",
                    INPUT_TOPIC,
                    *PASS_THROUGH_TOPICS,
                ],
                "recorded_topic_types": dict(
                    sorted(UI_CAPTURE_TOPIC_TYPES.items())
                ),
                "online_truth_used": False,
            },
            "processes": process_records,
            "capture_audit": capture_audit,
            "output_bag_identity": _bag_identity(output_bag),
            "error_scan": error_scan,
            "manifest_sha256_kind": (
                "canonical_json_without_manifest_sha256"
            ),
        }
        manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)
        _write_json_atomic_new(output_manifest, manifest)
        return manifest
    finally:
        cleanup_failures = _stop_all_processes(
            tuple(reversed(tuple(children.values())))
        )
        for failure in cleanup_failures:
            print(
                f"Foxglove UI cleanup warning: {failure}",
                file=sys.stderr,
            )


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-bag", type=Path, required=True)
    parser.add_argument("--stage-b-manifest", type=Path, required=True)
    parser.add_argument("--stage-b-evaluation", type=Path, required=True)
    parser.add_argument("--stage-c-formal-bag", type=Path, required=True)
    parser.add_argument(
        "--stage-c-acceptance",
        type=Path,
        default=REPOSITORY / "docs/stage_c_acceptance.json",
    )
    parser.add_argument(
        "--tested-source",
        type=Path,
        required=True,
    )
    parser.add_argument("--tracker-binary", type=Path, required=True)
    parser.add_argument("--tracker-config", type=Path, required=True)
    parser.add_argument("--output-bag", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--playback-rate", type=float, default=20.0)
    parser.add_argument("--player-delay-s", type=float, default=2.0)
    parser.add_argument("--discovery-wait-s", type=float, default=2.0)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        manifest = capture(
            repository=REPOSITORY,
            stage_b_bag=arguments.stage_b_bag,
            stage_b_manifest_path=arguments.stage_b_manifest,
            stage_b_evaluation_path=arguments.stage_b_evaluation,
            stage_c_formal_bag=arguments.stage_c_formal_bag,
            stage_c_acceptance_path=arguments.stage_c_acceptance,
            tested_source_path=arguments.tested_source,
            tracker_binary=arguments.tracker_binary,
            tracker_config=arguments.tracker_config,
            output_bag=arguments.output_bag,
            output_manifest=arguments.output_manifest,
            playback_rate=arguments.playback_rate,
            player_delay_s=arguments.player_delay_s,
            discovery_wait_s=arguments.discovery_wait_s,
            timeout_s=arguments.timeout_s,
        )
    except (
        CaptureError,
        FileExistsError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        TimeoutError,
        ValueError,
    ) as error:
        print(f"Foxglove UI capture failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "capture_completed": manifest["capture_completed"],
                "manifest_sha256": manifest["manifest_sha256"],
                "output_bag": manifest["output_bag_identity"]["path"],
                "aggregate_sha256": manifest["output_bag_identity"][
                    "aggregate_sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
