#!/usr/bin/env python3
"""Generate and verify a reproducible Stage-C tested-source manifest.

The manifest binds the complete conservative Stage-C behavior surface, the
installed tracker binary/configuration, all three replay capture manifests and
bags, the metric evaluation, and the replay-time audit.  It contains no wall
clock generation time, so identical inputs produce byte-identical JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 3
ARTIFACT_KIND = "stage_c_tested_source_manifest"
CAPTURE_ARTIFACT_KIND = "stage_c_formal_replay_capture_manifest"
INTERNAL_INVARIANCE_ARTIFACT_KIND = (
    "stage_c_internal_track_invariance_audit"
)
INTERNAL_TRACK_TOPIC = "/lidar_detection/tracked_vehicles_all"
CANONICAL_TRACK_TOPIC = "/lidar_detection/tracked_vehicles"
# Keep these names and values as sealed5-v1 compatibility aliases for callers
# that imported the original single-contract generator.  All acceptance checks
# below resolve their values from the selected runner profile instead.
DEFAULT_STAGE_B_CONTRACT = "sealed5-v1"
EXPECTED_FRAMES = 600
EXPECTED_WINDOWS = 5
EXPECTED_FRAMES_PER_WINDOW = 120
EXPECTED_FORWARD_GAP_RESETS = 4
EXPECTED_S_REF = 588
EXPECTED_S_MEAS = 392
EXPECTED_STAGE_B_AGGREGATE_SHA256 = (
    "209cbbeb195c4674f5d3dfa17568fbfbc96d2c85a46b7c7140028ccb18b79096"
)
EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256 = (
    "9418d29d6de3f4d2a13a2d734cc046e7f9af6471601afc841d3e50327e523f1c"
)
INPUT_TOPIC = "/lidar_detection/vehicle_detections"
PASS_THROUGH_TOPICS = (
    "/lidar_detection/segmentation_latency_ms",
    "/lidar_detection/vehicle_detection_latency_ms",
    "/lidar_detection/vehicle_detection_total_latency_ms",
)
OUTPUT_TOPICS = (
    "/lidar_detection/tracked_vehicles",
    "/lidar_detection/tracked_vehicles_all",
    "/lidar_detection/tracked_vehicle_poses",
    "/lidar_detection/tracked_vehicle_markers",
    "/lidar_detection/primary_track_speed_mps",
    "/lidar_detection/target_tracking_diagnostics",
    "/lidar_detection/target_tracking_latency_ms",
)
CAPTURE_EXPECTATIONS = {
    "formal": {
        "role": "formal_evaluation",
        "repetitions": 1,
        "frames": EXPECTED_FRAMES,
        "playback_rate": 20.0,
        "accepted_for_evaluation": True,
    },
    "slow": {
        "role": "slow_rate_audit",
        "repetitions": 1,
        "frames": EXPECTED_FRAMES,
        "playback_rate": 2.0,
        "accepted_for_evaluation": False,
    },
    "loop": {
        "role": "replay_time_loop_audit",
        "repetitions": 4,
        "frames": EXPECTED_FRAMES * 4,
        "playback_rate": 20.0,
        "accepted_for_evaluation": False,
    },
}
CANONICAL_TOPIC_TYPES = {
    "/clock": "rosgraph_msgs/msg/Clock",
    INPUT_TOPIC: "sensor_msgs/msg/PointCloud2",
    PASS_THROUGH_TOPICS[0]: "std_msgs/msg/Float64",
    PASS_THROUGH_TOPICS[1]: "std_msgs/msg/Float64",
    PASS_THROUGH_TOPICS[2]: "std_msgs/msg/Float64",
    OUTPUT_TOPICS[0]: "sensor_msgs/msg/PointCloud2",
    OUTPUT_TOPICS[1]: "sensor_msgs/msg/PointCloud2",
    OUTPUT_TOPICS[2]: "geometry_msgs/msg/PoseArray",
    OUTPUT_TOPICS[3]: "visualization_msgs/msg/MarkerArray",
    OUTPUT_TOPICS[4]: "std_msgs/msg/Float64",
    OUTPUT_TOPICS[5]: "diagnostic_msgs/msg/DiagnosticArray",
    OUTPUT_TOPICS[6]: "std_msgs/msg/Float64",
}
STAMPED_FRAME_TOPICS = (
    INPUT_TOPIC,
    OUTPUT_TOPICS[0],
    OUTPUT_TOPICS[1],
    OUTPUT_TOPICS[2],
    OUTPUT_TOPICS[3],
    OUTPUT_TOPICS[5],
)
DETECTION_POINT_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("yaw", 12, 7, 1),
    ("length", 16, 7, 1),
    ("width", 20, 7, 1),
    ("map_x", 24, 7, 1),
    ("map_y", 28, 7, 1),
    ("map_yaw", 32, 7, 1),
    ("heading_source", 36, 6, 1),
    ("cluster_label", 40, 5, 1),
    ("point_count", 44, 6, 1),
    ("reference_inliers", 48, 6, 1),
    ("variance_inliers", 52, 6, 1),
    ("variance_score", 56, 7, 1),
    ("observed_length", 60, 7, 1),
    ("observed_width", 64, 7, 1),
    ("map_support_distance", 68, 7, 1),
    ("track_lateral", 72, 7, 1),
    ("track_half_width", 76, 7, 1),
)
TRACK_POINT_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("track_epoch", 12, 6, 1),
    ("track_id", 16, 6, 1),
    ("speed_mps", 20, 7, 1),
    ("course_rad", 24, 7, 1),
    ("yaw_rate_radps", 28, 7, 1),
    ("lifecycle", 32, 6, 1),
    ("age_iterations", 36, 6, 1),
    ("total_hits", 40, 6, 1),
    ("hits_in_window", 44, 6, 1),
    ("history_size", 48, 6, 1),
    ("consecutive_misses", 52, 6, 1),
    ("associated", 56, 6, 1),
    ("kinematics_initialized", 60, 6, 1),
    ("source_index", 64, 5, 1),
    ("innovation_squared", 68, 7, 1),
    ("covariance", 72, 7, 25),
    ("position_covariance_trace", 172, 7, 1),
)
REQUIRED_ARTIFACT_LABELS = frozenset(
    {
        "stage_b_acceptance",
        "formal_capture",
        "slow_capture",
        "loop_capture",
        "evaluation",
        "internal_invariance",
        "replay_audit",
    }
)

MINIMUM_REQUIRED_PATHS = frozenset(
    {
        "CMakeLists.txt",
        "package.xml",
        "config/laguna_replay_reliable_qos.yaml",
        "config/laguna_segmentation.yaml",
        "config/laguna_target_tracking.yaml",
        "config/laguna_vehicle_detection.yaml",
        "launch/laguna_detection.launch.py",
        "launch/laguna_segmentation.launch.py",
        "launch/laguna_tracking.launch.py",
        "include/lidar_detection/cvtr_tracker.hpp",
        "include/lidar_detection/map_surface_index.hpp",
        "include/lidar_detection/multi_sensor_merger.hpp",
        "include/lidar_detection/perception_ws_luminar_adapter.hpp",
        "include/lidar_detection/pose_interpolator.hpp",
        "include/lidar_detection/prediction_horizon_guard.hpp",
        "include/lidar_detection/range_image_segmenter.hpp",
        "include/lidar_detection/replay_epoch_guard.hpp",
        "include/lidar_detection/segmentation_types.hpp",
        "include/lidar_detection/sensor_time_epoch_guard.hpp",
        "include/lidar_detection/stage_a_cluster_adapter.hpp",
        "include/lidar_detection/vehicle_detection_measurement_adapter.hpp",
        "include/lidar_detection/vehicle_pose_estimator.hpp",
        "src/cvtr_tracker.cpp",
        "src/map_surface_index.cpp",
        "src/multi_sensor_merger.cpp",
        "src/perception_ws_luminar_adapter.cpp",
        "src/pose_interpolator.cpp",
        "src/range_image_segmenter.cpp",
        "src/segmentation_node.cpp",
        "src/stage_a_cluster_adapter.cpp",
        "src/target_tracking_node.cpp",
        "src/vehicle_detection_measurement_adapter.cpp",
        "src/vehicle_detection_node.cpp",
        "src/vehicle_pose_estimator.cpp",
        "scripts/assess_stage_c_acceptance.py",
        "scripts/audit_stage_c_internal_invariance.py",
        "scripts/audit_stage_c_replay_time.py",
        "scripts/evaluate_stage_c_tracking.py",
        "scripts/generate_stage_c_tested_source.py",
        "scripts/run_stage_c_windows.py",
        "test/test_cvtr_tracker.cpp",
        "test/test_prediction_horizon_guard.cpp",
        "test/test_sensor_time_epoch_guard.cpp",
        "test/test_stage_b_stage_c_handoff.py",
        "test/test_stage_c_acceptance.py",
        "test/test_stage_c_config.py",
        "test/test_stage_c_evaluator.py",
        "test/test_stage_c_internal_invariance.py",
        "test/test_stage_c_replay_time.py",
        "test/test_stage_c_runner.py",
        "test/test_stage_c_tested_source.py",
        "test/test_vehicle_detection_measurement_adapter.cpp",
    }
)


class ManifestError(RuntimeError):
    """Raised when tested-source evidence is incomplete or inconsistent."""


def _stage_b_contract_profile(name: str) -> Any:
    """Resolve the runner-owned profile lazily to avoid an import cycle.

    ``run_stage_c_windows`` imports ``bag_identity`` and
    ``build_source_identity`` from this module, so importing the runner at
    module initialization time would leave both modules partially initialized.
    """

    from run_stage_c_windows import ContractError, stage_b_contract_profile

    try:
        return stage_b_contract_profile(name)
    except ContractError as error:
        raise ManifestError(str(error)) from error


def _stage_b_contract_names() -> tuple[str, ...]:
    """Return the current runner allowlist without duplicating its registry."""

    from run_stage_c_windows import STAGE_B_CONTRACT_PROFILES

    return tuple(sorted(STAGE_B_CONTRACT_PROFILES))


def _formal_stage_b_contract_profile(name: str) -> Any:
    profile = _stage_b_contract_profile(name)
    if profile.development_only:
        raise ManifestError(
            f"Stage-B contract profile {profile.name} is DEVELOPMENT_ONLY and "
            "cannot generate formal tested-source evidence"
        )
    return profile


def _profile_result_binding(profile: Any) -> dict[str, str]:
    return {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }


def _profile_frozen_sets(profile: Any) -> dict[str, int]:
    return {
        "S_all": profile.frames,
        "S_ref": profile.s_ref,
        "S_meas": profile.s_meas,
    }


def _capture_expectations(profile: Any) -> dict[str, dict[str, Any]]:
    from run_stage_c_windows import (
        CAPTURE_ROLE_PLAYBACK_RATES,
        CAPTURE_ROLE_REPETITIONS,
    )

    formal_role = "formal_evaluation"
    slow_role = "slow_rate_audit"
    loop_role = "replay_time_loop_audit"
    return {
        "formal": {
            "role": formal_role,
            "repetitions": CAPTURE_ROLE_REPETITIONS[formal_role],
            "frames": (
                profile.frames * CAPTURE_ROLE_REPETITIONS[formal_role]
            ),
            "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[formal_role],
            "accepted_for_evaluation": True,
        },
        "slow": {
            "role": slow_role,
            "repetitions": CAPTURE_ROLE_REPETITIONS[slow_role],
            "frames": profile.frames * CAPTURE_ROLE_REPETITIONS[slow_role],
            "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[slow_role],
            "accepted_for_evaluation": False,
        },
        "loop": {
            "role": loop_role,
            "repetitions": CAPTURE_ROLE_REPETITIONS[loop_role],
            "frames": profile.frames * CAPTURE_ROLE_REPETITIONS[loop_role],
            "playback_rate": CAPTURE_ROLE_PLAYBACK_RATES[loop_role],
            "accepted_for_evaluation": False,
        },
    }


def _profile_detection_schema(profile: Any) -> dict[str, Any]:
    from run_stage_c_windows import _detection_wire_contract

    point_step, fields = _detection_wire_contract(profile.temporal_contract)
    return {
        "frame_id": "base_link",
        "point_step": point_step,
        "fields": [list(field) for field in fields],
        "temporal_contract": profile.temporal_contract,
    }


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of one regular file without loading it at once."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically for content identity checks."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    """Return the deterministic semantic SHA-256 of a JSON-compatible value."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    """Load an object-root JSON file or fail with manifest context."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ManifestError(f"JSON root must be an object: {path}")
    return value


def _relative_file(repository: Path, path: Path) -> str:
    try:
        relative = path.resolve().relative_to(repository.resolve())
    except ValueError as error:
        raise ManifestError(
            f"behavior file escapes repository: {path}"
        ) from error
    return relative.as_posix()


def discover_stage_c_behavior_files(repository: Path) -> dict[str, list[str]]:
    """Discover the conservative, complete Stage-C behavior surface.

    All C++ implementation/header files and runtime config/launch files are
    included deliberately.  This over-binds rather than silently omitting a
    newly introduced dependency linked into ``target_tracking_node``.
    """

    repository = repository.resolve()
    grouped_paths: dict[str, set[str]] = {}

    def add(group: str, paths: Iterable[Path]) -> None:
        for path in paths:
            if path.is_file() and "__pycache__" not in path.parts:
                relative = _relative_file(repository, path)
                grouped_paths.setdefault(relative, set()).add(group)

    add(
        "build_contract",
        (repository / "CMakeLists.txt", repository / "package.xml"),
    )
    add("runtime_config", (repository / "config").glob("*"))
    add("launch", (repository / "launch").glob("*.py"))
    add(
        "cpp_headers",
        (repository / "include" / "lidar_detection").glob("*.hpp"),
    )
    add("cpp_sources", (repository / "src").glob("*.cpp"))
    add("stage_c_scripts", (repository / "scripts").glob("*stage_c*.py"))
    add("stage_c_python_tests", (repository / "test").glob("test_stage_c*.py"))
    add(
        "stage_c_python_tests",
        (repository / "test" / "test_stage_b_stage_c_handoff.py",),
    )
    add(
        "stage_c_test_fixtures",
        (repository / "test" / "fixtures").glob("stage_c*"),
    )
    cpp_tests = (
        "test_cvtr_tracker.cpp",
        "test_prediction_horizon_guard.cpp",
        "test_sensor_time_epoch_guard.cpp",
        "test_vehicle_detection_measurement_adapter.cpp",
    )
    add(
        "stage_c_cpp_tests",
        (repository / "test" / name for name in cpp_tests),
    )

    observed = set(grouped_paths)
    missing = sorted(MINIMUM_REQUIRED_PATHS - observed)
    if missing:
        raise ManifestError(
            f"Stage-C behavior surface is incomplete; missing: {missing}"
        )
    return {
        path: sorted(groups)
        for path, groups in sorted(grouped_paths.items())
    }


def _file_record(path: Path, display_path: str) -> dict[str, Any]:
    if not path.is_file():
        raise ManifestError(f"required file is missing: {path}")
    stat = path.stat()
    return {
        "path": display_path,
        "size_bytes": stat.st_size,
        "sha256": sha256_file(path),
    }


def _json_artifact_record(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    value = load_json(path)
    record = _file_record(path, str(path.resolve()))
    record["canonical_json_sha256"] = canonical_json_sha256(value)
    return record, value


def _bag_record(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_dir():
        raise ManifestError(f"rosbag directory is missing: {path}")
    files = [path / "metadata.yaml", *sorted(path.glob("*.mcap"))]
    if len(files) < 2 or not all(file.is_file() for file in files):
        raise ManifestError(f"rosbag is not finalized MCAP: {path}")
    records = [
        _file_record(file, file.relative_to(path).as_posix())
        for file in files
    ]
    return {
        "path": str(path),
        "files": records,
        "aggregate_sha256": canonical_json_sha256(records),
        "total_size_bytes": sum(record["size_bytes"] for record in records),
    }


def bag_identity(path: Path) -> dict[str, Any]:
    """Return the finalized MCAP directory identity used in capture reports."""

    return _bag_record(path)


def _payload_stream_sha256(payloads: Sequence[bytes]) -> str:
    """Hash an ordered serialized-message stream with length framing."""

    digest = hashlib.sha256()
    for payload in payloads:
        digest.update(struct.pack("<Q", len(payload)))
        digest.update(payload)
    return digest.hexdigest()


def _compare_serialized_payload_sequences(
    baseline: Sequence[bytes], candidate: Sequence[bytes]
) -> dict[str, Any]:
    """Return the complete comparison encoded by the invariance audit."""

    shared = min(len(baseline), len(candidate))
    mismatched_ordinals = [
        ordinal
        for ordinal in range(shared)
        if baseline[ordinal] != candidate[ordinal]
    ]
    if len(baseline) != len(candidate):
        mismatched_ordinals.extend(
            range(shared, max(len(baseline), len(candidate)))
        )
    return {
        "baseline_messages": len(baseline),
        "candidate_messages": len(candidate),
        "baseline_payload_stream_sha256": _payload_stream_sha256(baseline),
        "candidate_payload_stream_sha256": _payload_stream_sha256(candidate),
        "mismatched_messages": len(mismatched_ordinals),
        "mismatched_ordinals": mismatched_ordinals,
        "exact_serialized_payload_equality": not mismatched_ordinals,
    }


def _read_serialized_topic(path: Path, topic: str) -> tuple[str, list[bytes]]:
    """Read one complete serialized topic stream from a bound MCAP bag."""

    try:
        import rosbag2_py
    except ImportError as error:
        raise ManifestError(
            "rosbag2_py is unavailable; source ROS 2 Jazzy before "
            "validating Stage-C invariance"
        ) from error

    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(
            rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
            rosbag2_py.ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
    except RuntimeError as error:
        raise ManifestError(f"cannot open MCAP bag {path}: {error}") from error
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    topic_type = topic_types.get(topic)
    expected_type = "sensor_msgs/msg/PointCloud2"
    if topic_type != expected_type:
        raise ManifestError(
            f"{path} topic {topic} type differs: {topic_type!r}"
        )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    payloads: list[bytes] = []
    while reader.has_next():
        observed_topic, serialized, _ = reader.read_next()
        if observed_topic != topic:
            raise ManifestError(
                "rosbag topic filter returned another topic while "
                "validating Stage-C invariance"
            )
        payloads.append(bytes(serialized))
    return topic_type, payloads


def _recompute_internal_invariance_comparisons(
    *, baseline_bag: Path, candidate_bag: Path
) -> dict[str, Any]:
    """Recompute both invariance comparisons from the bound bag payloads."""

    baseline_type, baseline_payloads = _read_serialized_topic(
        baseline_bag, INTERNAL_TRACK_TOPIC
    )
    candidate_type, candidate_payloads = _read_serialized_topic(
        candidate_bag, INTERNAL_TRACK_TOPIC
    )
    baseline_canonical_type, baseline_canonical_payloads = (
        _read_serialized_topic(baseline_bag, CANONICAL_TRACK_TOPIC)
    )
    candidate_canonical_type, candidate_canonical_payloads = (
        _read_serialized_topic(candidate_bag, CANONICAL_TRACK_TOPIC)
    )
    return {
        "topic_types": {
            "baseline": baseline_type,
            "candidate": candidate_type,
        },
        "canonical_topic_types": {
            "baseline": baseline_canonical_type,
            "candidate": candidate_canonical_type,
        },
        "comparison": _compare_serialized_payload_sequences(
            baseline_payloads, candidate_payloads
        ),
        "canonical_comparison": _compare_serialized_payload_sequences(
            baseline_canonical_payloads, candidate_canonical_payloads
        ),
    }


def _runtime_record(path: Path) -> dict[str, Any]:
    requested = path.absolute()
    resolved = path.resolve()
    record = _file_record(resolved, str(requested))
    record["resolved_path"] = str(resolved)
    record["mtime_ns"] = resolved.stat().st_mtime_ns
    return record


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{label} must be an object")
    return value


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _capture_bag(capture: Mapping[str, Any], label: str) -> Path:
    if (
        capture.get("execution_status") != "CAPTURE_COMPLETE"
        or capture.get("capture_completed") is not True
    ):
        raise ManifestError(f"{label} capture is not complete")
    value = capture.get("output_bag")
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{label} capture output_bag is missing")
    return Path(value).resolve()


def _runtime_binding(capture: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    binding = _mapping(capture.get("runtime_binding"), f"{label}.runtime")
    for key in ("binary_sha256", "config_sha256"):
        value = binding.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ManifestError(f"{label} capture lacks valid {key}")
    return binding


def _git_head(repository: Path) -> str:
    result = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def build_source_identity(repository: Path) -> dict[str, Any]:
    """Hash the complete behavior surface and compiled-source subset."""

    repository = repository.resolve()
    behavior_groups = discover_stage_c_behavior_files(repository)
    source_files: list[dict[str, Any]] = []
    for relative_path, groups in behavior_groups.items():
        record = _file_record(repository / relative_path, relative_path)
        record["groups"] = groups
        source_files.append(record)
    compiled_files = [
        record
        for record in source_files
        if {
            "build_contract",
            "cpp_headers",
            "cpp_sources",
        }
        & set(record["groups"])
    ]
    return {
        "files": source_files,
        "file_count": len(source_files),
        "manifest_sha256": canonical_json_sha256(source_files),
        "compiled_file_count": len(compiled_files),
        "compiled_manifest_sha256": canonical_json_sha256(compiled_files),
        "coverage_contract": {
            "all_cpp_headers_and_sources": True,
            "all_runtime_config_and_launch": True,
            "stage_c_scripts_and_tests": True,
            "build_and_package_contract": True,
        },
    }


def _exact_int(value: Any, expected: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise ManifestError(f"{label} must equal {expected}")


def _validate_stage_b_acceptance(
    stage_b: Mapping[str, Any],
    *,
    profile: Any,
) -> dict[str, Any]:
    """Validate the sealed Stage-B combined-report contract consumed by C."""

    if (
        stage_b.get("schema_version") != 2
        or stage_b.get("stage") != "B - Vehicle Detection and Pose Estimation"
        or stage_b.get("engineering_checkpoint_passed") is not True
        or stage_b.get("commit_allowed") is not True
    ):
        raise ManifestError("Stage-B combined acceptance status differs")
    if stage_b.get("artifact_kind") == "stage_b_stage_c_profile_handoff":
        if (
            stage_b.get("contract_profile") != profile.name
            or stage_b.get("development_only") is not False
            or stage_b.get("formal_acceptance_eligible") is not True
            or stage_b.get("result_binding")
            != _profile_result_binding(profile)
            or _mapping(
                stage_b.get("raw_observable_engineering"),
                "stage_b.raw_observable_engineering",
            ).get("passed")
            is not True
        ):
            raise ManifestError("Stage-B profile handoff contract differs")

    capture = _mapping(
        stage_b.get("capture_report"), "stage_b.capture_report"
    )
    if (
        capture.get("schema_version") != 1
        or capture.get("artifact_kind")
        != "stage_b_window_replay_capture_report"
        or capture.get("accepted") is not True
        or capture.get("capture_completed") is not True
        or capture.get("execution_status") != "CAPTURE_COMPLETE"
    ):
        raise ManifestError("Stage-B capture report status differs")
    capture_windows = capture.get("windows")
    if (
        not isinstance(capture_windows, list)
        or len(capture_windows) != profile.windows
    ):
        raise ManifestError("Stage-B capture window count differs")

    result_manifest = _mapping(
        stage_b.get("result_manifest"), "stage_b.result_manifest"
    )
    if (
        result_manifest.get("schema_version") != 1
        or result_manifest.get("artifact_kind")
        != "stage_b_canonical_result_manifest"
        or result_manifest.get("accepted") is not True
    ):
        raise ManifestError("Stage-B result manifest status differs")
    expected_binding = _profile_result_binding(profile)
    if result_manifest.get("result_binding") != expected_binding:
        raise ManifestError("Stage-B result binding differs")

    result_bag = _mapping(
        result_manifest.get("result_bag"), "stage_b.result_manifest.result_bag"
    )
    result_bag_path = result_bag.get("path")
    if (
        not isinstance(result_bag_path, str)
        or not result_bag_path
        or result_bag.get("aggregate_sha256")
        != profile.aggregate_sha256
    ):
        raise ManifestError("Stage-B result bag identity differs")
    if Path(str(capture.get("output_bag", ""))).resolve() != Path(
        result_bag_path
    ).resolve():
        raise ManifestError("Stage-B capture/result bag path differs")

    semantic = _mapping(
        result_manifest.get("semantic_contract"),
        "stage_b.result_manifest.semantic_contract",
    )
    expected_semantic_scalars = {
        "accepted": True,
        "frame_count": profile.frames,
        "expected_frame_count": profile.frames,
        "expected_window_count": profile.windows,
        "expected_frames_per_window": profile.frames_per_window,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    if any(
        semantic.get(key) != expected
        for key, expected in expected_semantic_scalars.items()
    ):
        raise ManifestError("Stage-B semantic contract differs")
    semantic_windows = semantic.get("windows")
    if (
        not isinstance(semantic_windows, list)
        or len(semantic_windows) != profile.windows
        or any(
            not isinstance(window, Mapping)
            or window.get("frame_count") != profile.frames_per_window
            for window in semantic_windows
        )
    ):
        raise ManifestError("Stage-B semantic windows differ")

    for label, counts_value in (
        ("capture", capture.get("topic_counts")),
        ("manifest", semantic.get("topic_counts")),
    ):
        counts = _mapping(counts_value, f"stage_b.{label}.topic_counts")
        if any(
            counts.get(topic) != profile.frames
            for topic in (INPUT_TOPIC, *PASS_THROUGH_TOPICS)
        ):
            raise ManifestError(
                f"Stage-B {label} Stage-C input topic counts differ"
            )
    return {
        "stage_b_bag": Path(result_bag_path).resolve(),
        "result_binding": expected_binding,
        "temporal_contract": profile.temporal_contract,
    }


def _capture_runtime_contract(
    binding: Mapping[str, Any],
    *,
    label: str,
    binary: Mapping[str, Any],
    installed_config: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    git_head: str,
    latest_compiled_source_mtime_ns: int,
) -> None:
    required_runtime = {
        "binary_path": binary.get("path"),
        "binary_resolved_path": binary.get("resolved_path"),
        "binary_size_bytes": binary.get("size_bytes"),
        "binary_sha256": binary.get("sha256"),
        "config_path": installed_config.get("path"),
        "config_resolved_path": installed_config.get("resolved_path"),
        "config_size_bytes": installed_config.get("size_bytes"),
        "config_sha256": installed_config.get("sha256"),
        "source_manifest_sha256": source_identity.get("manifest_sha256"),
        "source_file_count": source_identity.get("file_count"),
        "compiled_source_manifest_sha256": source_identity.get(
            "compiled_manifest_sha256"
        ),
        "compiled_source_file_count": source_identity.get(
            "compiled_file_count"
        ),
        "git_head": git_head,
        "binary_mtime_ns": binary.get("mtime_ns"),
        "latest_compiled_source_mtime_ns": (
            latest_compiled_source_mtime_ns
        ),
        "binary_fresh_vs_compiled_source": True,
        "recorded_before_replay": True,
        "command_binary_resolved_path": binary.get("resolved_path"),
        "command_config_resolved_path": installed_config.get(
            "resolved_path"
        ),
        "command_matches_hashed_runtime": True,
    }
    for key, expected in required_runtime.items():
        if binding.get(key) != expected:
            raise ManifestError(
                f"{label} capture runtime {key} differs"
            )
    expected_command = [
        str(binary.get("resolved_path")),
        "--ros-args",
        "--params-file",
        str(installed_config.get("resolved_path")),
        "-p",
        "use_sim_time:=true",
    ]
    if binding.get("tracker_command") != expected_command:
        raise ManifestError(
            f"{label} capture tracker command is not bound to runtime"
        )


def _capture_content_contract(
    capture: Mapping[str, Any],
    *,
    label: str,
    expected_frames: int,
    repetitions: int,
    profile: Any,
) -> None:
    counts = _mapping(capture.get("topic_counts"), f"{label}.topic_counts")
    expected_counts = {
        topic: expected_frames
        for topic in (
            INPUT_TOPIC,
            *PASS_THROUGH_TOPICS,
            *OUTPUT_TOPICS,
        )
    }
    if set(counts) != {*expected_counts, "/clock"}:
        raise ManifestError(f"{label} capture topic set differs")
    if any(counts.get(topic) != count for topic, count in expected_counts.items()):
        raise ManifestError(f"{label} capture topic counts differ")
    if (
        isinstance(counts.get("/clock"), bool)
        or not isinstance(counts.get("/clock"), int)
        or int(counts["/clock"]) <= 0
    ):
        raise ManifestError(f"{label} capture lacks /clock")

    content = _mapping(
        capture.get("content_contract"), f"{label}.content_contract"
    )
    if (
        content.get("validated") is not True
        or content.get("validated_before_output_bag_identity") is not True
        or content.get("contract_profile") != profile.name
        or content.get("temporal_contract") != profile.temporal_contract
        or content.get("evidence_scope") != "SEALED_ACCEPTANCE_INPUT"
        or content.get("canonical_scope")
        != "synchronous_1_to_1_tracking_outputs"
        or content.get("stamped_sequences_equal") is not True
    ):
        raise ManifestError(f"{label} content was not canonically validated")
    if content.get("excluded_engineering_smoke_topics") != [
        "/lidar_detection/primary_track_available",
        "/lidar_detection/tracked_vehicles_prediction",
    ]:
        raise ManifestError(
            f"{label} asynchronous engineering-smoke scope differs"
        )
    if content.get("topic_types") != dict(
        sorted(CANONICAL_TOPIC_TYPES.items())
    ):
        raise ManifestError(f"{label} topic type contract differs")
    if content.get("topic_counts") != dict(sorted(counts.items())):
        raise ManifestError(f"{label} content/topic accounting differs")
    if content.get("stamped_frame_topics") != list(STAMPED_FRAME_TOPICS):
        raise ManifestError(f"{label} stamped topic contract differs")
    if content.get("semantic_epoch_sha256") != [
        profile.semantic_stamp_sha256
    ] * repetitions:
        raise ManifestError(f"{label} semantic stamp epochs differ")
    if content.get("clock_backward_jumps") != repetitions - 1:
        raise ManifestError(f"{label} /clock epoch count differs")

    schemas = _mapping(
        content.get("pointcloud_schemas"),
        f"{label}.pointcloud_schemas",
    )
    expected_schemas = {
        INPUT_TOPIC: _profile_detection_schema(profile),
        OUTPUT_TOPICS[0]: {
            "frame_id": "map",
            "point_step": 176,
            "fields": [list(field) for field in TRACK_POINT_FIELDS],
        },
        OUTPUT_TOPICS[1]: {
            "frame_id": "map",
            "point_step": 176,
            "fields": [list(field) for field in TRACK_POINT_FIELDS],
        },
    }
    if schemas != expected_schemas:
        raise ManifestError(f"{label} PointCloud2 schema contract differs")
    if content.get("primary_disabled_contract") != {
        "primary_speed_all_nan": True,
        "diagnostic_frames": expected_frames,
        "primary_selection": "disabled",
        "primary_available": False,
        "primary_output_frames": 0,
        "primary_truth_assisted": False,
    }:
        raise ManifestError(
            f"{label} disabled primary-selection contract differs"
        )


def _validate_capture_contracts(
    *,
    captures: Mapping[str, Mapping[str, Any]],
    live_bags: Mapping[str, Mapping[str, Any]],
    stage_b_bag: Path,
    binary: Mapping[str, Any],
    installed_config: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    git_head: str,
    latest_compiled_source_mtime_ns: int,
    profile: Any,
) -> dict[str, Any]:
    """Validate all capture provenance and replay-shape cross-bindings."""

    runtime_bindings: dict[str, Mapping[str, Any]] = {}
    input_contracts: dict[str, Mapping[str, Any]] = {}
    rates: dict[str, float] = {}
    player_delays: dict[str, float] = {}
    capture_expectations = _capture_expectations(profile)
    expected_binding = _profile_result_binding(profile)
    for label, expected in capture_expectations.items():
        capture = _mapping(captures.get(label), f"capture.{label}")
        if (
            capture.get("schema_version") != 1
            or capture.get("artifact_kind") != CAPTURE_ARTIFACT_KIND
            or capture.get("execution_status") != "CAPTURE_COMPLETE"
            or capture.get("capture_completed") is not True
            or capture.get("stage_c_accepted") is not False
        ):
            raise ManifestError(f"{label} capture schema/status differs")
        if (
            capture.get("contract_profile") != profile.name
            or capture.get("path_policy") != profile.path_policy
            or capture.get("evidence_scope") != "SEALED_ACCEPTANCE_INPUT"
            or capture.get("development_only") is not False
            or capture.get("formal_acceptance_eligible") is not True
        ):
            raise ManifestError(f"{label} capture contract profile differs")
        if capture.get("capture_role") != expected["role"]:
            raise ManifestError(f"{label} capture role differs")
        if (
            capture.get("accepted_for_evaluation")
            is not expected["accepted_for_evaluation"]
        ):
            raise ManifestError(
                f"{label} evaluation eligibility differs"
            )
        capture_bag = _capture_bag(capture, label)
        live_bag = _mapping(live_bags.get(label), f"bag.{label}")
        if capture_bag != Path(str(live_bag.get("path", ""))).resolve():
            raise ManifestError(f"{label} capture bag path differs")
        if capture.get("output_bag_identity") != live_bag:
            raise ManifestError(
                f"{label} capture output bag identity differs from live bag"
            )

        expected_value = _mapping(
            capture.get("expected"), f"{label}.expected"
        )
        expected_exact = {
            "frames": profile.frames,
            "windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
            "stage_b_temporal_contract": profile.temporal_contract,
            "output_topics": list(OUTPUT_TOPICS),
            "repetitions": expected["repetitions"],
            "capture_frames": expected["frames"],
        }
        for key, value in expected_exact.items():
            if expected_value.get(key) != value:
                raise ManifestError(
                    f"{label} expected {key} contract differs"
                )

        execution = _mapping(
            capture.get("execution"), f"{label}.execution"
        )
        replay_contract = _mapping(
            capture.get("replay_contract"),
            f"{label}.replay_contract",
        )
        _exact_int(
            execution.get("repetitions"),
            int(expected["repetitions"]),
            f"{label}.execution.repetitions",
        )
        rate = execution.get("playback_rate")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise ManifestError(f"{label} playback rate is invalid")
        rate = float(rate)
        if not math.isclose(
            rate,
            float(expected["playback_rate"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ManifestError(f"{label} playback rate differs")
        delay = execution.get("player_delay_s")
        if (
            isinstance(delay, bool)
            or not isinstance(delay, (int, float))
            or not math.isfinite(float(delay))
            or float(delay) < 0.0
        ):
            raise ManifestError(f"{label} player delay is invalid")
        rates[label] = rate
        player_delays[label] = float(delay)
        expected_replay_contract = {
            "capture_role": expected["role"],
            "playback_rate": rate,
            "repetitions": expected["repetitions"],
            "player_delay_s": float(delay),
            "expected_frames_per_repetition": profile.frames,
            "expected_capture_frames": expected["frames"],
        }
        if replay_contract != expected_replay_contract:
            raise ManifestError(f"{label} replay contract differs")

        binding = _runtime_binding(capture, label)
        _capture_runtime_contract(
            binding,
            label=label,
            binary=binary,
            installed_config=installed_config,
            source_identity=source_identity,
            git_head=git_head,
            latest_compiled_source_mtime_ns=(
                latest_compiled_source_mtime_ns
            ),
        )
        if execution.get("tracker_command") != binding.get("tracker_command"):
            raise ManifestError(
                f"{label} executed command differs from runtime binding"
            )
        runtime_bindings[label] = binding
        input_value = _mapping(
            capture.get("input"), f"{label}.input"
        )
        if input_value.get("result_binding") != expected_binding:
            raise ManifestError(f"{label} Stage-B result binding differs")
        if (
            input_value.get("frame_topic") != INPUT_TOPIC
            or input_value.get("pass_through_topics")
            != list(PASS_THROUGH_TOPICS)
            or input_value.get("temporal_contract")
            != profile.temporal_contract
        ):
            raise ManifestError(
                f"{label} Stage-B topic/time contract differs"
            )
        if Path(str(input_value.get("stage_b_bag", ""))).resolve() != (
            stage_b_bag.resolve()
        ):
            raise ManifestError(
                f"{label} Stage-B input bag differs from acceptance"
            )
        if capture.get("frozen_sets") != _profile_frozen_sets(profile):
            raise ManifestError(f"{label} frozen scan sets differ")
        input_contracts[label] = input_value
        _capture_content_contract(
            capture,
            label=label,
            expected_frames=int(expected["frames"]),
            repetitions=int(expected["repetitions"]),
            profile=profile,
        )

    runtime_digests = {
        canonical_json_sha256(binding)
        for binding in runtime_bindings.values()
    }
    if len(runtime_digests) != 1:
        raise ManifestError(
            "formal/slow/loop runtime bindings are not identical"
        )
    input_digests = {
        canonical_json_sha256(value) for value in input_contracts.values()
    }
    if len(input_digests) != 1:
        raise ManifestError(
            "formal/slow/loop Stage-B input contracts are not identical"
        )
    if len(set(player_delays.values())) != 1:
        raise ManifestError(
            "formal/slow/loop player delays are not identical"
        )
    return {
        "runtime_binding_sha256": next(iter(runtime_digests)),
        "input_contract_sha256": next(iter(input_digests)),
        "playback_rates": rates,
        "player_delay_s": next(iter(player_delays.values())),
        "roles_repetitions_rates_exact": True,
        "topic_types_counts_stamps_and_schemas_exact": True,
        "disabled_primary_contract_exact": True,
        "output_bag_identities_match_live": True,
        "all_runtime_bindings_identical": True,
        "stage_b_input_bag": str(stage_b_bag.resolve()),
        "contract_profile": profile.name,
        "temporal_contract": profile.temporal_contract,
        "result_binding": expected_binding,
        "frozen_sets": _profile_frozen_sets(profile),
        "asynchronous_outputs_are_separate_engineering_smoke": True,
    }


def _validate_evaluation_contract(
    evaluation: Mapping[str, Any],
    *,
    formal_bag: Path,
    profile: Any,
) -> None:
    """Bind formal metric evidence to the selected Stage-B cohort."""

    if (
        evaluation.get("schema_version") != 2
        or evaluation.get("artifact_kind")
        != "stage_c_tracking_evaluation"
        or evaluation.get("evidence_status") != "ROSBAG_EVALUATED"
    ):
        raise ManifestError("evaluation schema/evidence status differs")
    if (
        evaluation.get("contract_profile") != profile.name
        or evaluation.get("development_only") is not False
        or evaluation.get("formal_acceptance_eligible") is not True
        or evaluation.get("evaluation_scope") != "SEALED_FORMAL"
    ):
        raise ManifestError("evaluation contract profile differs")
    if evaluation.get("result_binding") != _profile_result_binding(profile):
        raise ManifestError("evaluation Stage-B result binding differs")

    project_gates = _mapping(
        evaluation.get("project_gates"), "evaluation.project_gates"
    )
    if not (
        project_gates.get("status")
        in {"PROJECT_GATE_PASS", "PROJECT_GATE_SHORTFALL"}
        and isinstance(project_gates.get("checks"), Mapping)
        and isinstance(project_gates.get("shortfalls"), list)
        and project_gates.get("blocks_engineering") is False
        and project_gates.get("blocks_paper_results") is False
    ):
        raise ManifestError("evaluation project-gate contract differs")
    paper_results = _mapping(
        evaluation.get("paper_results"), "evaluation.paper_results"
    )
    paper_figures = _mapping(
        paper_results.get("figures"), "evaluation.paper_results.figures"
    )
    expected_paper_statuses = {
        "figure_9": "NOT_REPRODUCED",
        "figure_10": "NOT_FULLY_OBSERVABLE",
        "figure_11": "NOT_OBSERVABLE",
    }
    if (
        paper_results.get("overall_status") != "NOT_OBSERVABLE"
        or set(paper_figures)
        != {"figure_9", "figure_10", "figure_11", "figure_12", "latency"}
        or any(
            _mapping(paper_figures[name], name).get("status") != status
            for name, status in expected_paper_statuses.items()
        )
        or not isinstance(paper_results.get("paper_defined_shortfalls"), list)
        or not isinstance(paper_results.get("not_observable_claims"), list)
    ):
        raise ManifestError("evaluation paper-results contract differs")
    section_v = _mapping(
        evaluation.get("section_v"), "evaluation.section_v"
    )
    if not (
        section_v.get("verdict") == "NOT_OBSERVABLE"
        and section_v.get("reproduced") is False
        and section_v.get("paper_results") == paper_results
        and section_v.get("project_gates") == project_gates
    ):
        raise ManifestError("evaluation Section-V partition differs")
    acceptance = _mapping(
        evaluation.get("acceptance"), "evaluation.acceptance"
    )
    if not (
        isinstance(acceptance.get("project_gate_shortfalls"), list)
        and acceptance.get("comparison_shortfalls")
        == acceptance.get("project_gate_shortfalls")
        and acceptance.get("comparison_shortfalls_scope")
        == "PROJECT_GATE_DEPRECATED_ALIAS"
        and acceptance.get("comparison_shortfalls_block_engineering") is False
    ):
        raise ManifestError("evaluation acceptance partition differs")

    stability = _mapping(
        evaluation.get("canonical_output_stability"),
        "evaluation.canonical_output_stability",
    )
    if (
        stability.get("acceptance_gated") is not True
        or stability.get("ground_truth_used") is not False
        or stability.get("maximum_allowed_consecutive_misses") != 7
        or int(stability.get("maximum_consecutive_misses", -1)) > 7
        or stability.get("frames_over_coasting_limit") != 0
        or stability.get("internal_track_lifecycle_evidence")
        != "REQUIRES_SEPARATE_BASELINE_INVARIANCE_AUDIT"
        or "internal_track_lifecycle_unchanged" in stability
        or stability.get("target_count_cap_used") is not False
    ):
        raise ManifestError("evaluation canonical output stability differs")
    continuity = _mapping(
        evaluation.get("canonical_output_continuity"),
        "evaluation.canonical_output_continuity",
    )
    if (
        continuity.get("acceptance_gated") is not True
        or continuity.get("ground_truth_used") is not False
        or continuity.get("reappearances_after_hidden_gap") != 0
        or continuity.get(
            "maximum_allowed_reappearances_after_hidden_gap"
        )
        != 0
        or continuity.get("uids_with_reappearance") != []
        or continuity.get("target_count_cap_used") is not False
    ):
        raise ManifestError("evaluation canonical output continuity differs")

    scan_sets = _mapping(evaluation.get("scan_sets"), "evaluation.scan_sets")
    expected_sets = _profile_frozen_sets(profile)
    for name, expected in expected_sets.items():
        scan_set = _mapping(scan_sets.get(name), f"evaluation.scan_sets.{name}")
        if scan_set.get("scans") != expected:
            raise ManifestError(f"evaluation {name} frozen set differs")
    paper_alignment = _mapping(
        evaluation.get("paper_alignment"), "evaluation.paper_alignment"
    )
    if (
        paper_alignment.get("stage_b_temporal_contract")
        != profile.temporal_contract
    ):
        raise ManifestError("evaluation temporal contract differs")

    input_evidence = _mapping(
        evaluation.get("input_evidence"), "evaluation.input_evidence"
    )
    if Path(str(input_evidence.get("source_bag", ""))).resolve() != (
        formal_bag.resolve()
    ):
        raise ManifestError(
            "evaluation source bag differs from formal capture"
        )
    if (
        input_evidence.get("evidence_kind") != "rosbag"
        or input_evidence.get("track_topic") != OUTPUT_TOPICS[0]
        or input_evidence.get("all_tracks_topic") != OUTPUT_TOPICS[1]
    ):
        raise ManifestError("evaluation input topic/evidence contract differs")


def _validate_replay_contract(
    replay: Mapping[str, Any],
    *,
    capture_bags: Mapping[str, Path],
    profile: Any,
) -> None:
    """Bind replay-time evidence and each audited bag to one profile."""

    if (
        replay.get("schema_version") != 1
        or replay.get("artifact_kind") != "stage_c_replay_time_audit"
        or replay.get("evidence_status") != "ROSBAG_AUDITED"
    ):
        raise ManifestError("replay schema/evidence status differs")
    if (
        replay.get("contract_profile") != profile.name
        or replay.get("development_only") is not False
        or replay.get("formal_acceptance_eligible") is not True
        or replay.get("evidence_scope") != "SEALED_ACCEPTANCE_INPUT"
        or replay.get("audit_scope") != "SEALED_FORMAL"
        or replay.get("temporal_contract") != profile.temporal_contract
    ):
        raise ManifestError("replay contract profile differs")
    if replay.get("result_binding") != _profile_result_binding(profile):
        raise ManifestError("replay Stage-B result binding differs")
    if replay.get("frozen_sets") != _profile_frozen_sets(profile):
        raise ManifestError("replay frozen scan sets differ")
    requirements = _mapping(
        replay.get("requirements"), "replay.requirements"
    )
    expected_requirements = {
        "formal_frames": profile.frames,
        "formal_windows": profile.windows,
        "frames_per_window": profile.frames_per_window,
        "forward_gap_resets": profile.forward_gap_resets,
        "frozen_sets": _profile_frozen_sets(profile),
        "minimum_loop_epochs": _capture_expectations(profile)["loop"][
            "repetitions"
        ],
        "temporal_contract": profile.temporal_contract,
    }
    for key, expected in expected_requirements.items():
        if requirements.get(key) != expected:
            raise ManifestError(f"replay {key} contract differs")

    replay_inputs = _mapping(replay.get("inputs"), "replay.inputs")
    for label in ("formal", "slow", "loop"):
        replay_path = Path(str(replay_inputs.get(label, ""))).resolve()
        if replay_path != capture_bags[label].resolve():
            raise ManifestError(
                f"replay {label} bag differs from capture manifest"
            )


def _validate_internal_invariance_contract(
    invariance: Mapping[str, Any],
    *,
    formal_capture_path: Path,
    formal_capture_record: Mapping[str, Any],
    formal_capture: Mapping[str, Any],
    formal_bag_record: Mapping[str, Any],
    profile: Any,
) -> None:
    """Bind the baseline comparison to the exact formal candidate runtime."""

    if (
        invariance.get("schema_version") != 1
        or invariance.get("artifact_kind")
        != INTERNAL_INVARIANCE_ARTIFACT_KIND
        or invariance.get("stage") != "C - Target Tracking"
        or invariance.get("contract_profile") != profile.name
        or invariance.get("accepted") is not True
        or invariance.get("failures") != []
        or invariance.get("topic") != INTERNAL_TRACK_TOPIC
        or invariance.get("canonical_topic") != CANONICAL_TRACK_TOPIC
        or invariance.get("topic_type")
        != "sensor_msgs/msg/PointCloud2"
        or invariance.get("canonical_topic_type")
        != "sensor_msgs/msg/PointCloud2"
        or invariance.get("expected_messages") != profile.frames
    ):
        raise ManifestError("internal invariance status/contract differs")

    comparison = _mapping(
        invariance.get("comparison"), "internal_invariance.comparison"
    )
    if (
        comparison.get("baseline_messages") != profile.frames
        or comparison.get("candidate_messages") != profile.frames
        or comparison.get("mismatched_messages") != 0
        or comparison.get("mismatched_ordinals") != []
        or comparison.get("exact_serialized_payload_equality") is not True
        or comparison.get("baseline_payload_stream_sha256")
        != comparison.get("candidate_payload_stream_sha256")
    ):
        raise ManifestError("internal invariance payload comparison differs")
    internal_digest = comparison.get("baseline_payload_stream_sha256")
    if not _is_sha256(internal_digest):
        raise ManifestError("internal invariance payload digest differs")

    canonical = _mapping(
        invariance.get("canonical_comparison"),
        "internal_invariance.canonical_comparison",
    )
    mismatched_ordinals = canonical.get("mismatched_ordinals")
    if (
        canonical.get("baseline_messages") != profile.frames
        or canonical.get("candidate_messages") != profile.frames
        or canonical.get("exact_serialized_payload_equality") is not False
        or not isinstance(canonical.get("mismatched_messages"), int)
        or isinstance(canonical.get("mismatched_messages"), bool)
        or not 1 <= canonical["mismatched_messages"] <= profile.frames
        or not isinstance(mismatched_ordinals, list)
        or len(mismatched_ordinals) != canonical["mismatched_messages"]
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in mismatched_ordinals
        )
        or mismatched_ordinals
        != sorted(set(mismatched_ordinals))
        or any(
            value < 0 or value >= profile.frames
            for value in mismatched_ordinals
        )
        or canonical.get("baseline_payload_stream_sha256")
        == canonical.get("candidate_payload_stream_sha256")
    ):
        raise ManifestError("internal invariance canonical comparison differs")
    for label in (
        "baseline_payload_stream_sha256",
        "candidate_payload_stream_sha256",
    ):
        digest = canonical.get(label)
        if not _is_sha256(digest):
            raise ManifestError("internal invariance canonical digest differs")

    claim = _mapping(
        invariance.get("claim_boundary"),
        "internal_invariance.claim_boundary",
    )
    if claim != {
        "proves_serialized_all_tracks_payload_unchanged": True,
        "canonical_output_observed_to_differ": True,
        "recorder_receive_timestamps_compared": False,
        "ground_truth_used": False,
        "target_count_cap_used": False,
        "association_or_mn_modified": False,
    }:
        raise ManifestError("internal invariance claim boundary differs")

    candidate = _mapping(
        invariance.get("candidate"), "internal_invariance.candidate"
    )
    candidate_capture = _mapping(
        candidate.get("capture"),
        "internal_invariance.candidate.capture",
    )
    expected_capture = {
        "path": str(formal_capture_path.resolve()),
        "size_bytes": formal_capture_record.get("size_bytes"),
        "sha256": formal_capture_record.get("sha256"),
    }
    if candidate_capture != expected_capture:
        raise ManifestError(
            "internal invariance candidate capture identity differs"
        )
    if candidate.get("bag_identity") != formal_bag_record:
        raise ManifestError(
            "internal invariance candidate bag identity differs"
        )
    formal_runtime = _mapping(
        formal_capture.get("runtime_binding"), "formal_capture.runtime_binding"
    )
    runtime_keys = (
        "git_head",
        "binary_sha256",
        "config_sha256",
        "source_manifest_sha256",
        "compiled_source_manifest_sha256",
    )
    expected_runtime = {key: formal_runtime.get(key) for key in runtime_keys}
    if candidate.get("runtime") != expected_runtime:
        raise ManifestError("internal invariance candidate runtime differs")

    baseline = _mapping(
        invariance.get("baseline"), "internal_invariance.baseline"
    )
    baseline_capture = _mapping(
        baseline.get("capture"),
        "internal_invariance.baseline.capture",
    )
    baseline_capture_path = Path(str(baseline_capture.get("path", "")))
    observed_baseline_capture = _file_record(
        baseline_capture_path,
        str(baseline_capture_path.resolve()),
    )
    if baseline_capture != observed_baseline_capture:
        raise ManifestError(
            "internal invariance baseline capture identity differs"
        )
    baseline_capture_value = load_json(baseline_capture_path)
    baseline_input = _mapping(
        baseline_capture_value.get("input"),
        "internal_invariance.baseline.capture.input",
    )
    baseline_counts = _mapping(
        baseline_capture_value.get("topic_counts"),
        "internal_invariance.baseline.capture.topic_counts",
    )
    if (
        baseline_capture_value.get("schema_version") != 1
        or baseline_capture_value.get("artifact_kind")
        != CAPTURE_ARTIFACT_KIND
        or baseline_capture_value.get("contract_profile") != profile.name
        or baseline_capture_value.get("capture_role")
        != "formal_evaluation"
        or baseline_capture_value.get("execution_status")
        != "CAPTURE_COMPLETE"
        or baseline_capture_value.get("capture_completed") is not True
        or baseline_capture_value.get("accepted_for_evaluation") is not True
        or baseline_capture_value.get("formal_acceptance_eligible") is not True
        or baseline_input.get("result_binding")
        != _profile_result_binding(profile)
        or baseline_counts.get(INTERNAL_TRACK_TOPIC) != profile.frames
        or baseline_counts.get(CANONICAL_TRACK_TOPIC) != profile.frames
    ):
        raise ManifestError(
            "internal invariance baseline capture contract differs"
        )
    baseline_runtime = _mapping(
        baseline_capture_value.get("runtime_binding"),
        "internal_invariance.baseline.capture.runtime_binding",
    )
    if baseline.get("runtime") != {
        key: baseline_runtime.get(key) for key in runtime_keys
    }:
        raise ManifestError("internal invariance baseline runtime differs")
    baseline_bag = _mapping(
        baseline.get("bag_identity"),
        "internal_invariance.baseline.bag_identity",
    )
    observed_baseline_bag = _bag_record(
        Path(str(baseline_bag.get("path", "")))
    )
    if baseline_bag != observed_baseline_bag:
        raise ManifestError(
            "internal invariance baseline bag identity differs"
        )
    if (
        Path(str(baseline_capture_value.get("output_bag", ""))).resolve()
        != Path(str(baseline_bag.get("path", ""))).resolve()
        or baseline_capture_value.get("output_bag_identity") != baseline_bag
    ):
        raise ManifestError(
            "internal invariance baseline capture/bag binding differs"
        )

    observed_comparisons = _recompute_internal_invariance_comparisons(
        baseline_bag=Path(str(baseline_bag.get("path", ""))).resolve(),
        candidate_bag=Path(
            str(formal_bag_record.get("path", ""))
        ).resolve(),
    )
    expected_topic_type = invariance.get("topic_type")
    if observed_comparisons["topic_types"] != {
        "baseline": expected_topic_type,
        "candidate": expected_topic_type,
    }:
        raise ManifestError(
            "internal invariance live all-tracks topic types differ"
        )
    expected_canonical_type = invariance.get("canonical_topic_type")
    if observed_comparisons["canonical_topic_types"] != {
        "baseline": expected_canonical_type,
        "candidate": expected_canonical_type,
    }:
        raise ManifestError(
            "internal invariance live canonical topic types differ"
        )
    if observed_comparisons["comparison"] != comparison:
        raise ManifestError(
            "internal invariance live all-tracks payload comparison differs"
        )
    if observed_comparisons["canonical_comparison"] != canonical:
        raise ManifestError(
            "internal invariance live canonical payload comparison differs"
        )


def build_manifest(
    *,
    repository: Path,
    installed_binary: Path,
    installed_config: Path,
    stage_b_acceptance_path: Path,
    formal_capture_path: Path,
    slow_capture_path: Path,
    loop_capture_path: Path,
    evaluation_path: Path,
    replay_audit_path: Path,
    internal_invariance_path: Path,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> dict[str, Any]:
    """Build a deterministic manifest after validating all cross-bindings."""

    profile = _formal_stage_b_contract_profile(contract_name)
    repository = repository.resolve()
    source_identity = build_source_identity(repository)

    artifact_paths = {
        "stage_b_acceptance": stage_b_acceptance_path.resolve(),
        "formal_capture": formal_capture_path.resolve(),
        "slow_capture": slow_capture_path.resolve(),
        "loop_capture": loop_capture_path.resolve(),
        "evaluation": evaluation_path.resolve(),
        "replay_audit": replay_audit_path.resolve(),
        "internal_invariance": internal_invariance_path.resolve(),
    }
    artifacts: dict[str, dict[str, Any]] = {}
    artifact_values: dict[str, dict[str, Any]] = {}
    for label, path in artifact_paths.items():
        record, value = _json_artifact_record(path)
        artifacts[label] = record
        artifact_values[label] = value
    stage_b_contract = _validate_stage_b_acceptance(
        artifact_values["stage_b_acceptance"], profile=profile
    )

    binary = _runtime_record(installed_binary)
    installed_config_record = _runtime_record(installed_config)
    source_config = _file_record(
        repository / "config" / "laguna_target_tracking.yaml",
        "config/laguna_target_tracking.yaml",
    )
    if installed_config_record["sha256"] != source_config["sha256"]:
        raise ManifestError("installed and source Stage-C configs differ")
    git_head = _git_head(repository)

    capture_values = {
        "formal": artifact_values["formal_capture"],
        "slow": artifact_values["slow_capture"],
        "loop": artifact_values["loop_capture"],
    }
    capture_bags = {
        label: _capture_bag(value, label)
        for label, value in capture_values.items()
    }
    live_bags = {
        label: _bag_record(path)
        for label, path in capture_bags.items()
    }
    compiled_paths = [
        repository / str(record["path"])
        for record in source_identity["files"]
        if {
            "build_contract",
            "cpp_headers",
            "cpp_sources",
        }
        & set(record["groups"])
    ]
    latest_compiled_source_mtime_ns = max(
        path.stat().st_mtime_ns for path in compiled_paths
    )
    if int(binary["mtime_ns"]) < latest_compiled_source_mtime_ns:
        raise ManifestError(
            "installed tracker binary predates compilation-relevant source"
        )
    capture_contract = _validate_capture_contracts(
        captures=capture_values,
        live_bags=live_bags,
        stage_b_bag=stage_b_contract["stage_b_bag"],
        binary=binary,
        installed_config=installed_config_record,
        source_identity=source_identity,
        git_head=git_head,
        latest_compiled_source_mtime_ns=latest_compiled_source_mtime_ns,
        profile=profile,
    )

    _validate_replay_contract(
        artifact_values["replay_audit"],
        capture_bags=capture_bags,
        profile=profile,
    )
    _validate_evaluation_contract(
        artifact_values["evaluation"],
        formal_bag=capture_bags["formal"],
        profile=profile,
    )
    _validate_internal_invariance_contract(
        artifact_values["internal_invariance"],
        formal_capture_path=artifact_paths["formal_capture"],
        formal_capture_record=artifacts["formal_capture"],
        formal_capture=artifact_values["formal_capture"],
        formal_bag_record=live_bags["formal"],
        profile=profile,
    )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "contract_profile": profile.name,
        "temporal_contract": profile.temporal_contract,
        "development_only": False,
        "formal_acceptance_eligible": True,
        "result_binding": _profile_result_binding(profile),
        "repository": str(repository),
        # Captures are intentionally produced before the checkpoint commit.
        # This HEAD is provenance for that pre-commit state, not a demand that
        # later verification run at the same commit. The complete source-file
        # and compiled-source hashes below are the authoritative content
        # identity and remain stable when the tested tree is committed.
        "git_head": git_head,
        "git_head_contract": (
            "PRE_COMMIT_PROVENANCE_SOURCE_HASHES_AUTHORITATIVE"
        ),
        "source": source_identity,
        "runtime": {
            "installed_binary": binary,
            "installed_config": installed_config_record,
            "source_config": source_config,
            "installed_config_matches_source": True,
        },
        "artifacts": artifacts,
        "bags": live_bags,
        "capture_contract": capture_contract,
        "cross_bindings": {
            "all_capture_runtime_hashes_match": True,
            "all_capture_runtime_bindings_identical": True,
            "all_capture_output_bag_identities_match_live": True,
            "all_capture_content_contracts_verified": True,
            "stage_b_sealed_contract_verified": True,
            "all_capture_inputs_match_stage_b_acceptance": True,
            "replay_inputs_match_capture_bags": True,
            "evaluation_uses_formal_capture": True,
            "internal_invariance_candidate_matches_formal_capture": True,
            "internal_invariance_baseline_and_candidate_bags_match_live": (
                True
            ),
            "internal_invariance_comparisons_match_live_bag_payloads": True,
            "internal_invariance_runtime_matches_formal_capture": True,
        },
    }
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)
    return manifest


def _compare_record(
    failures: list[str],
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
    label: str,
) -> None:
    for key in ("path", "size_bytes", "sha256"):
        if observed.get(key) != expected.get(key):
            failures.append(f"{label}:{key}")


def verify_manifest(
    manifest: Mapping[str, Any],
    *,
    verify_live_artifacts: bool = True,
    expected_repository: Path | None = None,
) -> list[str]:
    """Recompute the current filesystem identity and return all failures."""

    failures: list[str] = []
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("artifact_kind") != ARTIFACT_KIND
    ):
        return ["manifest_schema_or_kind"]
    contract_name = manifest.get("contract_profile")
    if not isinstance(contract_name, str) or not contract_name:
        return ["contract_profile:missing"]
    try:
        profile = _formal_stage_b_contract_profile(contract_name)
    except ManifestError as error:
        return [f"contract_profile:{error}"]
    expected_profile_contract = {
        "contract_profile": profile.name,
        "temporal_contract": profile.temporal_contract,
        "development_only": False,
        "formal_acceptance_eligible": True,
        "result_binding": _profile_result_binding(profile),
    }
    if any(
        manifest.get(key) != expected
        for key, expected in expected_profile_contract.items()
    ):
        failures.append("manifest_contract_profile")
    without_digest = dict(manifest)
    recorded_digest = without_digest.pop("manifest_sha256", None)
    if canonical_json_sha256(without_digest) != recorded_digest:
        failures.append("manifest_sha256")
    artifacts = _mapping(manifest.get("artifacts"), "artifacts")
    if set(artifacts) != REQUIRED_ARTIFACT_LABELS:
        failures.append("artifact_set")
    expected_cross_bindings = {
        "all_capture_runtime_hashes_match": True,
        "all_capture_runtime_bindings_identical": True,
        "all_capture_output_bag_identities_match_live": True,
        "all_capture_content_contracts_verified": True,
        "stage_b_sealed_contract_verified": True,
        "all_capture_inputs_match_stage_b_acceptance": True,
        "replay_inputs_match_capture_bags": True,
        "evaluation_uses_formal_capture": True,
        "internal_invariance_candidate_matches_formal_capture": True,
        "internal_invariance_baseline_and_candidate_bags_match_live": True,
        "internal_invariance_comparisons_match_live_bag_payloads": True,
        "internal_invariance_runtime_matches_formal_capture": True,
    }
    if manifest.get("cross_bindings") != expected_cross_bindings:
        failures.append("cross_bindings")

    repository = Path(str(manifest.get("repository", ""))).resolve()
    if (
        expected_repository is not None
        and repository != expected_repository.resolve()
    ):
        failures.append("repository_path")
    try:
        discovered = discover_stage_c_behavior_files(repository)
    except (ManifestError, OSError) as error:
        return [*failures, f"source_discovery:{error}"]
    if manifest.get("git_head_contract") != (
        "PRE_COMMIT_PROVENANCE_SOURCE_HASHES_AUTHORITATIVE"
    ):
        failures.append("git_head_contract")
    source = _mapping(manifest.get("source"), "source")
    if source.get("coverage_contract") != {
        "all_cpp_headers_and_sources": True,
        "all_runtime_config_and_launch": True,
        "stage_c_scripts_and_tests": True,
        "build_and_package_contract": True,
    }:
        failures.append("source_coverage_contract")
    records_value = source.get("files")
    if not isinstance(records_value, list):
        return [*failures, "source_files_not_array"]
    records = {
        str(_mapping(record, "source record").get("path")): record
        for record in records_value
    }
    if set(records) != set(discovered):
        failures.append("source_file_set")
    for relative_path, groups in discovered.items():
        recorded = records.get(relative_path)
        if recorded is None:
            continue
        observed = _file_record(repository / relative_path, relative_path)
        _compare_record(failures, recorded, observed, f"source:{relative_path}")
        if recorded.get("groups") != groups:
            failures.append(f"source:{relative_path}:groups")
    ordered_records = [records[path] for path in sorted(records)]
    if source.get("file_count") != len(records):
        failures.append("source_file_count")
    if source.get("manifest_sha256") != canonical_json_sha256(ordered_records):
        failures.append("source_manifest_sha256")
    compiled_records = [
        record
        for record in ordered_records
        if {
            "build_contract",
            "cpp_headers",
            "cpp_sources",
        }
        & set(record.get("groups") or [])
    ]
    if source.get("compiled_file_count") != len(compiled_records):
        failures.append("compiled_source_file_count")
    if source.get("compiled_manifest_sha256") != canonical_json_sha256(
        compiled_records
    ):
        failures.append("compiled_source_manifest_sha256")

    runtime = _mapping(manifest.get("runtime"), "runtime")
    observed_runtime_paths: dict[str, Path] = {}
    observed_runtime_records: dict[str, dict[str, Any]] = {}
    for key in ("installed_binary", "installed_config"):
        recorded = _mapping(runtime.get(key), f"runtime.{key}")
        requested = Path(str(recorded.get("path", "")))
        observed = _runtime_record(requested)
        observed_runtime_paths[key] = requested.resolve()
        observed_runtime_records[key] = observed
        _compare_record(failures, recorded, observed, f"runtime:{key}")
        if recorded.get("resolved_path") != observed.get("resolved_path"):
            failures.append(f"runtime:{key}:resolved_path")
        if recorded.get("mtime_ns") != observed.get("mtime_ns"):
            failures.append(f"runtime:{key}:mtime_ns")
    source_config = _mapping(runtime.get("source_config"), "source_config")
    observed_source_config = _file_record(
        repository / "config" / "laguna_target_tracking.yaml",
        "config/laguna_target_tracking.yaml",
    )
    _compare_record(
        failures,
        source_config,
        observed_source_config,
        "runtime:source_config",
    )
    installed_config = _mapping(
        runtime.get("installed_config"), "installed_config"
    )
    if (
        observed_runtime_records.get("installed_config", {}).get("sha256")
        != observed_source_config.get("sha256")
    ):
        failures.append("runtime:config_mismatch")
    if compiled_records and "installed_binary" in observed_runtime_paths:
        latest_compiled_mtime_ns = max(
            (repository / str(record["path"])).stat().st_mtime_ns
            for record in compiled_records
        )
        binary_mtime_ns = observed_runtime_paths[
            "installed_binary"
        ].stat().st_mtime_ns
        if binary_mtime_ns < latest_compiled_mtime_ns:
            failures.append("runtime:binary_stale_vs_compiled_source")

    if verify_live_artifacts:
        artifact_values: dict[str, dict[str, Any]] = {}
        for label, record_value in artifacts.items():
            record = _mapping(record_value, f"artifact.{label}")
            path = Path(str(record.get("path", "")))
            observed, value = _json_artifact_record(path)
            artifact_values[label] = value
            _compare_record(failures, record, observed, f"artifact:{label}")
            if record.get("canonical_json_sha256") != (
                canonical_json_sha256(value)
            ):
                failures.append(f"artifact:{label}:canonical_json_sha256")

        bags = _mapping(manifest.get("bags"), "bags")
        if set(bags) != {"formal", "slow", "loop"}:
            failures.append("bag_set")
        observed_bags: dict[str, dict[str, Any]] = {}
        for label, record_value in bags.items():
            record = _mapping(record_value, f"bag.{label}")
            observed = _bag_record(Path(str(record.get("path", ""))))
            observed_bags[label] = observed
            if record != observed:
                failures.append(f"bag:{label}:identity")

        if REQUIRED_ARTIFACT_LABELS.issubset(artifact_values):
            capture_values = {
                "formal": artifact_values["formal_capture"],
                "slow": artifact_values["slow_capture"],
                "loop": artifact_values["loop_capture"],
            }
            capture_bags: dict[str, Path] = {}
            if set(observed_bags) == set(_capture_expectations(profile)):
                try:
                    stage_b_contract = _validate_stage_b_acceptance(
                        artifact_values["stage_b_acceptance"],
                        profile=profile,
                    )
                    latest_compiled_mtime_ns = max(
                        (
                            repository / str(record["path"])
                        ).stat().st_mtime_ns
                        for record in compiled_records
                    )
                    observed_capture_contract = _validate_capture_contracts(
                        captures=capture_values,
                        live_bags=observed_bags,
                        stage_b_bag=stage_b_contract["stage_b_bag"],
                        binary=observed_runtime_records[
                            "installed_binary"
                        ],
                        installed_config=observed_runtime_records[
                            "installed_config"
                        ],
                        source_identity=source,
                        git_head=str(manifest.get("git_head", "")),
                        latest_compiled_source_mtime_ns=(
                            latest_compiled_mtime_ns
                        ),
                        profile=profile,
                    )
                    if manifest.get("capture_contract") != (
                        observed_capture_contract
                    ):
                        failures.append("capture_contract")
                except (ManifestError, OSError, TypeError, ValueError) as error:
                    failures.append(f"capture_contract:{error}")
            for label, capture in capture_values.items():
                try:
                    capture_bags[label] = _capture_bag(capture, label)
                except ManifestError as error:
                    failures.append(f"capture:{label}:{error}")

            if set(capture_bags) == set(_capture_expectations(profile)):
                try:
                    _validate_replay_contract(
                        artifact_values["replay_audit"],
                        capture_bags=capture_bags,
                        profile=profile,
                    )
                except (ManifestError, TypeError, ValueError) as error:
                    failures.append(f"replay_contract:{error}")
                try:
                    _validate_evaluation_contract(
                        artifact_values["evaluation"],
                        formal_bag=capture_bags["formal"],
                        profile=profile,
                    )
                except (ManifestError, TypeError, ValueError) as error:
                    failures.append(f"evaluation_contract:{error}")
                try:
                    _validate_internal_invariance_contract(
                        artifact_values["internal_invariance"],
                        formal_capture_path=Path(
                            str(artifacts["formal_capture"].get("path", ""))
                        ),
                        formal_capture_record=artifacts["formal_capture"],
                        formal_capture=artifact_values["formal_capture"],
                        formal_bag_record=observed_bags["formal"],
                        profile=profile,
                    )
                except (
                    ManifestError,
                    OSError,
                    TypeError,
                    ValueError,
                ) as error:
                    failures.append(f"internal_invariance_contract:{error}")
    return failures


def argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=repository)
    parser.add_argument(
        "--contract",
        choices=_stage_b_contract_names(),
        default=DEFAULT_STAGE_B_CONTRACT,
        help=(
            "exact runner-owned Stage-B cohort; DEVELOPMENT_ONLY profiles "
            "cannot generate formal tested-source evidence"
        ),
    )
    parser.add_argument("--installed-binary", type=Path, required=True)
    parser.add_argument("--installed-config", type=Path, required=True)
    parser.add_argument("--stage-b-acceptance", type=Path, required=True)
    parser.add_argument("--formal-capture", type=Path, required=True)
    parser.add_argument("--slow-capture", type=Path, required=True)
    parser.add_argument("--loop-capture", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--replay-audit", type=Path, required=True)
    parser.add_argument("--internal-invariance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Generate, self-verify, and write the tested-source manifest."""

    arguments = argument_parser().parse_args(argv)
    try:
        manifest = build_manifest(
            repository=arguments.repository,
            installed_binary=arguments.installed_binary,
            installed_config=arguments.installed_config,
            stage_b_acceptance_path=arguments.stage_b_acceptance,
            formal_capture_path=arguments.formal_capture,
            slow_capture_path=arguments.slow_capture,
            loop_capture_path=arguments.loop_capture,
            evaluation_path=arguments.evaluation,
            replay_audit_path=arguments.replay_audit,
            internal_invariance_path=arguments.internal_invariance,
            contract_name=arguments.contract,
        )
        failures = verify_manifest(manifest)
        if failures:
            raise ManifestError(
                f"generated manifest failed self-verification: {failures}"
            )
    except (
        ManifestError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"Stage-C tested-source generation failed: {error}", file=sys.stderr)
        return 1
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output.resolve()),
                "source_files": manifest["source"]["file_count"],
                "manifest_sha256": manifest["manifest_sha256"],
                "binary_sha256": manifest["runtime"]["installed_binary"][
                    "sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
