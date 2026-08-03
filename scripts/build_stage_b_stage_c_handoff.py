#!/usr/bin/env python3
"""Build the exact Stage-B checkpoint consumed by a Stage-C replay profile.

The Laguna A/B/C runner records one composed bag.  This adapter does not
rewrite that bag.  It verifies the original composed capture, its canonical
manifest, the archived copy used by Stage C, the Stage-B pose evaluation, and
the independent raw-return observability audit.  It then emits the legacy
schema-2 Stage-B checkpoint shape expected by the fail-closed Stage-C evidence
tools.  Local global/near recall and 3 m pose targets remain project gates;
they are not paper Section V thresholds.  This Stage-B-only adapter therefore
can never claim that complete Section V has been reproduced.

Ground truth is used only here, offline.  The engineering denominator is the
predeclared set of reference-resolved frames with at least three raw returns
inside the target-oriented ROI.  The all-reference Section-V comparison is
retained separately and is never relabelled as a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from run_stage_c_windows import (
    DEFAULT_STAGE_B_CONTRACT,
    PASS_THROUGH_TOPICS,
    STAGE_B_CONTRACT_PROFILES,
    StageBContractProfile,
    stage_b_contract_profile,
    validate_stage_b_contract,
)


SCHEMA_VERSION = 2
ARTIFACT_KIND = "stage_b_stage_c_profile_handoff"
INPUT_TOPIC = "/lidar_detection/vehicle_detections"
RAW_POINT_THRESHOLD = 3
PROJECT_GATE_CHECKS = frozenset(
    {
        "overall_recall",
        "overall_recall_wilson_lower",
        "near_abs_x_le_40_recall",
        "near_recall_wilson_lower",
        "p95_position_error_m",
        "map_p95_position_error_m",
    }
)


class HandoffError(RuntimeError):
    """Raised when the Stage-B handoff evidence is incomplete or stale."""


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HandoffError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise HandoffError(f"JSON root must be an object: {path}")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise HandoffError(f"{label} must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repository: Path, commit: str, label: str) -> str:
    try:
        resolved = subprocess.run(
            ("git", "rev-parse", "--verify", f"{commit}^{{commit}}"),
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except subprocess.SubprocessError as error:
        raise HandoffError(f"{label} is not a repository commit: {commit}") from error
    if resolved != commit:
        raise HandoffError(
            f"{label} must be a full immutable commit: {commit} != {resolved}"
        )
    return resolved


def _require_ancestor(
    repository: Path,
    ancestor: str,
    descendant: str,
    label: str,
) -> None:
    completed = subprocess.run(
        ("git", "merge-base", "--is-ancestor", ancestor, descendant),
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 1:
        raise HandoffError(f"{label} is not an ancestor: {ancestor} -> {descendant}")
    if completed.returncode != 0:
        raise HandoffError(
            f"cannot verify {label} ancestry: {completed.stderr.strip()}"
        )


def _validate_stage_b_checkpoint(
    *,
    profile: StageBContractProfile,
    acceptance_path: Path | None,
    source_capture: Mapping[str, Any],
    repository: Path,
    current_head: str,
) -> dict[str, Any] | None:
    binding = profile.checkpoint_binding
    if binding is None:
        if acceptance_path is not None:
            raise HandoffError(
                "contract profile does not bind a Stage-B acceptance artifact"
            )
        return None
    if acceptance_path is None:
        raise HandoffError(
            "contract profile requires --stage-b-acceptance"
        )

    acceptance_repository_path = binding.acceptance_repository_path
    if (
        acceptance_repository_path.is_absolute()
        or ".." in acceptance_repository_path.parts
    ):
        raise HandoffError("Stage-B acceptance repository path is unsafe")
    expected_acceptance_path = (
        repository / acceptance_repository_path
    ).resolve()
    if acceptance_path.resolve() != expected_acceptance_path:
        raise HandoffError(
            "Stage-B acceptance path is not the checkpoint-bound repository file"
        )

    checkpoint_commit = _git_commit(
        repository,
        binding.checkpoint_commit,
        "Stage-B checkpoint",
    )

    acceptance_sha256 = _sha256(acceptance_path)
    if acceptance_sha256 != binding.acceptance_sha256:
        raise HandoffError("Stage-B acceptance SHA-256 differs")
    try:
        committed_acceptance = subprocess.run(
            (
                "git",
                "show",
                f"{checkpoint_commit}:{acceptance_repository_path.as_posix()}",
            ),
            cwd=repository,
            check=True,
            capture_output=True,
        ).stdout
    except subprocess.SubprocessError as error:
        raise HandoffError(
            "Stage-B checkpoint does not contain the acceptance artifact"
        ) from error
    committed_acceptance_sha256 = hashlib.sha256(
        committed_acceptance
    ).hexdigest()
    if committed_acceptance_sha256 != binding.acceptance_sha256:
        raise HandoffError("committed Stage-B acceptance SHA-256 differs")
    acceptance = _load(acceptance_path)
    if (
        acceptance.get("schema_version") != 5
        or acceptance.get("stage")
        != "B - Vehicle Detection and Pose Estimation"
        or acceptance.get("engineering_verdict") != "PASS"
        or acceptance.get("engineering_checkpoint_passed") is not True
        or acceptance.get("engineering_accepted") is not True
        or acceptance.get("commit_allowed") is not True
        or acceptance.get("blocking_failures") != []
    ):
        raise HandoffError("Stage-B acceptance status differs")

    acceptance_runtime = _mapping(
        acceptance.get("runtime_binding"),
        "stage_b_acceptance.runtime_binding",
    )
    expected_runtime = {
        "required_stage_a_commit": binding.required_stage_a_commit,
        "tested_repository_head": binding.tested_repository_head,
        "segmentation_config_sha256": binding.segmentation_config_sha256,
        "vehicle_detection_config_sha256": (
            binding.vehicle_detection_config_sha256
        ),
        "segmentation_node_sha256": binding.segmentation_node_sha256,
        "vehicle_detection_node_sha256": (
            binding.vehicle_detection_node_sha256
        ),
    }
    if any(
        acceptance_runtime.get(key) != value
        for key, value in expected_runtime.items()
    ):
        raise HandoffError("Stage-B acceptance runtime binding differs")

    online_replay = _mapping(
        acceptance.get("online_replay"),
        "stage_b_acceptance.online_replay",
    )
    dataset = _mapping(
        online_replay.get(binding.acceptance_dataset_key),
        (
            "stage_b_acceptance.online_replay."
            f"{binding.acceptance_dataset_key}"
        ),
    )
    if (
        dataset.get("result_aggregate_sha256") != profile.aggregate_sha256
        or dataset.get("semantic_stamp_sha256")
        != profile.semantic_stamp_sha256
    ):
        raise HandoffError("Stage-B acceptance dataset result binding differs")

    capture_runtime = _mapping(
        source_capture.get("runtime_binding"),
        "source_capture.runtime_binding",
    )
    segmentation_config = _mapping(
        capture_runtime.get("segmentation_config"),
        "source_capture.runtime_binding.segmentation_config",
    )
    detection_config = _mapping(
        capture_runtime.get("vehicle_detection_config"),
        "source_capture.runtime_binding.vehicle_detection_config",
    )
    runtime_package = _mapping(
        capture_runtime.get("runtime_package"),
        "source_capture.runtime_binding.runtime_package",
    )
    executables = _mapping(
        runtime_package.get("executables"),
        "source_capture.runtime_binding.runtime_package.executables",
    )
    segmentation_node = _mapping(
        executables.get("segmentation_node"),
        "source_capture.runtime_binding.runtime_package.executables."
        "segmentation_node",
    )
    detection_node = _mapping(
        executables.get("vehicle_detection_node"),
        "source_capture.runtime_binding.runtime_package.executables."
        "vehicle_detection_node",
    )
    capture_hashes = {
        "segmentation_config_sha256": segmentation_config.get("sha256"),
        "vehicle_detection_config_sha256": detection_config.get("sha256"),
        "segmentation_node_sha256": segmentation_node.get("sha256"),
        "vehicle_detection_node_sha256": detection_node.get("sha256"),
    }
    expected_capture_hashes = {
        key: expected_runtime[key]
        for key in (
            "segmentation_config_sha256",
            "vehicle_detection_config_sha256",
            "segmentation_node_sha256",
            "vehicle_detection_node_sha256",
        )
    }
    if capture_hashes != expected_capture_hashes:
        raise HandoffError("source capture Stage-B runtime binding differs")

    required_stage_a_commit = _git_commit(
        repository,
        binding.required_stage_a_commit,
        "required Stage-A checkpoint",
    )
    tested_repository_head = _git_commit(
        repository,
        binding.tested_repository_head,
        "Stage-B tested repository head",
    )
    _require_ancestor(
        repository,
        required_stage_a_commit,
        checkpoint_commit,
        "required Stage-A checkpoint",
    )
    _require_ancestor(
        repository,
        tested_repository_head,
        checkpoint_commit,
        "Stage-B tested repository head",
    )
    _require_ancestor(
        repository,
        checkpoint_commit,
        current_head,
        "Stage-B checkpoint",
    )

    return {
        "checkpoint_commit": checkpoint_commit,
        "checkpoint_is_ancestor_of_current_head": True,
        "required_stage_a_commit": required_stage_a_commit,
        "required_stage_a_commit_is_ancestor": True,
        "tested_repository_head": tested_repository_head,
        "tested_repository_head_is_precommit_evidence": True,
        "tested_repository_head_is_ancestor": True,
        "acceptance": {
            "path": str(acceptance_path.resolve()),
            "size_bytes": acceptance_path.stat().st_size,
            "sha256": acceptance_sha256,
            "repository_path": acceptance_repository_path.as_posix(),
            "checkpoint_blob_sha256": committed_acceptance_sha256,
            "schema_version": acceptance["schema_version"],
            "engineering_verdict": acceptance["engineering_verdict"],
            "commit_allowed": acceptance["commit_allowed"],
            "dataset_key": binding.acceptance_dataset_key,
        },
        "runtime_binding": expected_runtime,
        "source_capture_runtime_binding_verified": True,
    }


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(float(value) for value in values)
    return {
        "n": len(ordered),
        "median": _percentile(ordered, 0.5),
        "p95": _percentile(ordered, 0.95),
        "maximum": max(ordered) if ordered else None,
    }


def _check_source_capture(
    capture: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    *,
    frames: int,
    windows: int,
    expected_binding: Mapping[str, str],
) -> str:
    common_status_ok = (
        capture.get("schema_version") == 1
        and capture.get("accepted") is True
        and capture.get("capture_completed") is True
        and capture.get("execution_status") == "CAPTURE_COMPLETE"
    )
    composed = (
        common_status_ok
        and capture.get("artifact_kind")
        == "stage_abc_window_replay_capture_report"
        and capture.get("pipeline") == "stage-c"
        and capture.get("execution_mode") == "composed"
        and capture.get("stage_c_accepted") is False
    )
    standalone = (
        common_status_ok
        and capture.get("artifact_kind")
        == "stage_b_window_replay_capture_report"
        and capture.get("pipeline") == "stage-b"
        and capture.get("execution_mode") == "standalone"
        and capture.get("stage_c_accepted") in (None, False)
    )
    if not composed and not standalone:
        raise HandoffError("source Stage-B capture status/mode differs")
    capture_windows = capture.get("windows")
    if not isinstance(capture_windows, list) or len(capture_windows) != windows:
        raise HandoffError("source composed capture window count differs")
    counts = _mapping(capture.get("topic_counts"), "capture.topic_counts")
    required_topics = (
        "/lidar_detection/clustered_non_ground_points",
        "/lidar_detection/segmentation_diagnostics",
        INPUT_TOPIC,
        *PASS_THROUGH_TOPICS,
    )
    if any(counts.get(topic) != frames for topic in required_topics):
        raise HandoffError("source composed Stage-A/Stage-B counts differ")
    if not isinstance(counts.get("/clock"), int) or counts["/clock"] <= 0:
        raise HandoffError("source composed capture lacks /clock")
    source_result = _mapping(
        source_manifest.get("result_bag"), "source_manifest.result_bag"
    )
    if (
        source_manifest.get("schema_version") != 1
        or source_manifest.get("artifact_kind")
        != "stage_b_canonical_result_manifest"
        or source_manifest.get("accepted") is not True
        or source_manifest.get("failures") != []
        or source_manifest.get("result_binding") != expected_binding
        or source_result.get("aggregate_sha256")
        != expected_binding["aggregate_sha256"]
    ):
        raise HandoffError("source manifest result binding differs")
    if Path(str(capture.get("output_bag", ""))).resolve() != Path(
        str(source_result.get("path", ""))
    ).resolve():
        raise HandoffError("source capture/result path differs")
    return "composed" if composed else "standalone"


def build_handoff(
    *,
    contract_name: str,
    source_capture_path: Path,
    source_manifest_path: Path,
    archived_manifest_path: Path,
    evaluation_path: Path,
    raw_observability_path: Path,
    repository: Path,
    stage_b_acceptance_path: Path | None = None,
) -> dict[str, Any]:
    profile = stage_b_contract_profile(contract_name)
    if profile.development_only:
        raise HandoffError("development profile cannot produce a formal handoff")
    expected_binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    source_capture = _load(source_capture_path)
    source_manifest = _load(source_manifest_path)
    manifest = _load(archived_manifest_path)
    evaluation = _load(evaluation_path)
    raw = _load(raw_observability_path)
    git_head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_capture_mode = _check_source_capture(
        source_capture,
        source_manifest,
        frames=profile.frames,
        windows=profile.windows,
        expected_binding=expected_binding,
    )
    checkpoint_provenance = _validate_stage_b_checkpoint(
        profile=profile,
        acceptance_path=stage_b_acceptance_path,
        source_capture=source_capture,
        repository=repository,
        current_head=git_head,
    )
    try:
        frozen = validate_stage_b_contract(
            manifest,
            evaluation,
            contract_name=profile.name,
        )
    except Exception as error:
        raise HandoffError(f"archived Stage-B contract differs: {error}") from error
    if raw.get("result_binding") != expected_binding:
        raise HandoffError("raw-observability result binding differs")
    raw_frames = raw.get("frames")
    evaluation_frames = evaluation.get("frames")
    if (
        not isinstance(raw_frames, list)
        or not isinstance(evaluation_frames, list)
        or len(raw_frames) != profile.frames
        or len(evaluation_frames) != profile.frames
    ):
        raise HandoffError("raw/evaluation frame count differs")

    eligible = 0
    matched = 0
    position_errors: list[float] = []
    yaw_errors_deg: list[float] = []
    eligible_by_window = [0] * profile.windows
    matched_by_window = [0] * profile.windows
    for ordinal, (raw_frame_value, evaluation_frame_value) in enumerate(
        zip(raw_frames, evaluation_frames, strict=True)
    ):
        raw_frame = _mapping(raw_frame_value, "raw frame")
        evaluation_frame = _mapping(evaluation_frame_value, "evaluation frame")
        if int(raw_frame.get("stamp_ns", -1)) != int(
            evaluation_frame.get("stamp_ns", -2)
        ):
            raise HandoffError("raw/evaluation semantic stamps differ")
        reference_resolved = bool(evaluation_frame.get("reference_resolved"))
        if bool(raw_frame.get("S_ref")) != reference_resolved:
            raise HandoffError("raw/evaluation S_ref membership differs")
        raw_points = raw_frame.get("raw_roi_points")
        if (
            not reference_resolved
            or isinstance(raw_points, bool)
            or not isinstance(raw_points, int)
            or raw_points < RAW_POINT_THRESHOLD
        ):
            continue
        window_index = ordinal // profile.frames_per_window
        eligible += 1
        eligible_by_window[window_index] += 1
        association = evaluation_frame.get("association")
        if not isinstance(association, Mapping) or not association.get("matched"):
            continue
        matched += 1
        matched_by_window[window_index] += 1
        if "position_error_m" not in association or "directed_yaw_error_rad" not in association:
            raise HandoffError("matched association lacks planar pose errors")
        position_errors.append(float(association["position_error_m"]))
        yaw_errors_deg.append(
            math.degrees(float(association["directed_yaw_error_rad"]))
        )

    position = _distribution(position_errors)
    yaw = _distribution(yaw_errors_deg)
    recall = matched / eligible if eligible else None
    thresholds = {
        "minimum_raw_observable_scans": 100,
        "minimum_raw_observable_recall": 0.80,
        "maximum_median_position_error_m": 1.5,
        "maximum_p95_position_error_m": 3.0,
        "maximum_median_directed_yaw_error_deg": 15.0,
        "maximum_p95_directed_yaw_error_deg": 45.0,
    }
    checks = {
        "raw_observable_scans": eligible >= thresholds["minimum_raw_observable_scans"],
        "raw_observable_recall": recall is not None and recall >= thresholds["minimum_raw_observable_recall"],
        "median_position_error_m": position["median"] is not None and position["median"] <= thresholds["maximum_median_position_error_m"],
        "p95_position_error_m": position["p95"] is not None and position["p95"] <= thresholds["maximum_p95_position_error_m"],
        "median_directed_yaw_error_deg": yaw["median"] is not None and yaw["median"] <= thresholds["maximum_median_directed_yaw_error_deg"],
        "p95_directed_yaw_error_deg": yaw["p95"] is not None and yaw["p95"] <= thresholds["maximum_p95_directed_yaw_error_deg"],
    }
    failures = sorted(name for name, passed in checks.items() if not passed)
    if failures:
        raise HandoffError(f"raw-observable Stage-B gates failed: {failures}")

    result_bag = _mapping(manifest.get("result_bag"), "manifest.result_bag")
    semantic = _mapping(
        manifest.get("semantic_contract"), "manifest.semantic_contract"
    )
    normalized_capture = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "output_bag": str(Path(str(result_bag["path"])).resolve()),
        "windows": list(semantic["windows"]),
        "topic_counts": dict(source_capture["topic_counts"]),
        "derived_view_of_composed_capture": (
            source_capture_mode == "composed"
        ),
        "source_capture_mode": source_capture_mode,
        "source_artifact_kind": source_capture["artifact_kind"],
        "source_capture_sha256": _sha256(source_capture_path),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "archived_bag_content_identity_unchanged": True,
    }
    section_v_failures = list(
        _mapping(evaluation.get("acceptance"), "evaluation.acceptance").get(
            "failures", []
        )
    )
    project_gate_shortfalls = sorted(
        failure
        for failure in section_v_failures
        if failure in PROJECT_GATE_CHECKS
    )
    unclassified_legacy_failures = sorted(
        failure
        for failure in section_v_failures
        if failure not in PROJECT_GATE_CHECKS
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "stage": "B - Vehicle Detection and Pose Estimation",
        "contract_profile": profile.name,
        "development_only": False,
        "formal_acceptance_eligible": True,
        "engineering_checkpoint_passed": True,
        "commit_allowed": True,
        "blocking_failures": [],
        "section_v_verdict": "NOT_OBSERVABLE",
        "section_v_reproduced": False,
        "project_gates": {
            "scope": "LOCAL_PROJECT_GATES_NOT_PAPER_SECTION_V",
            "affect_stage_b_engineering_commit": False,
            "checks": sorted(PROJECT_GATE_CHECKS),
            "shortfalls": project_gate_shortfalls,
            "status": (
                "PROJECT_GATE_SHORTFALL"
                if project_gate_shortfalls
                else "PROJECT_GATE_PASS"
            ),
        },
        "project_gate_shortfalls": project_gate_shortfalls,
        # Compatibility alias: preserve the exact historical evaluator failure
        # list, but explicitly remove any paper-comparison interpretation.
        "comparison_shortfalls": section_v_failures,
        "comparison_shortfalls_scope": (
            "LEGACY_ALIAS_OF_EVALUATOR_FAILURES_NOT_PAPER_SECTION_V"
        ),
        "unclassified_legacy_evaluator_failures": (
            unclassified_legacy_failures
        ),
        "result_binding": expected_binding,
        "capture_report": normalized_capture,
        "result_manifest": manifest,
        "raw_observable_engineering": {
            "denominator_definition": (
                "S_ref with at least three raw XYZ returns in the fixed "
                "target-oriented ROI; offline evaluation only"
            ),
            "raw_point_threshold": RAW_POINT_THRESHOLD,
            "eligible": eligible,
            "matched": matched,
            "recall": recall,
            "eligible_by_window": eligible_by_window,
            "matched_by_window": matched_by_window,
            "position_error_m": position,
            "directed_yaw_error_deg": yaw,
            "thresholds": thresholds,
            "checks": checks,
            "passed": True,
        },
        "all_reference_comparison": {
            "S_all": frozen["sets"]["S_all"],
            "S_ref": frozen["sets"]["S_ref"],
            "S_meas": frozen["sets"]["S_meas"],
            "failures": section_v_failures,
            "failure_scope": (
                "LEGACY_EVALUATOR_FAILURES_NOT_PAPER_SECTION_V"
            ),
            "raw_observability_does_not_replace_S_ref": True,
        },
        "claim_boundary": {
            "online_ground_truth_used": False,
            "target_count_cap": False,
            "cybertruck_has_ground_truth": False,
            "semantic_false_positive_rate_available": False,
            "stage_b_can_claim_section_v_reproduced": False,
            "global_near_recall_and_3m_pose_are_project_gates": True,
        },
        "provenance": {
            "repository": str(repository.resolve()),
            "pre_stage_c_git_head": git_head,
            "source_capture": str(source_capture_path.resolve()),
            "source_manifest": str(source_manifest_path.resolve()),
            "archived_manifest": str(archived_manifest_path.resolve()),
            "evaluation": str(evaluation_path.resolve()),
            "raw_observability": {
                "path": str(raw_observability_path.resolve()),
                "size_bytes": raw_observability_path.stat().st_size,
                "sha256": _sha256(raw_observability_path),
                "result_binding": expected_binding,
                "frame_count": len(raw_frames),
            },
            "stage_b_checkpoint": checkpoint_provenance,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        choices=tuple(sorted(STAGE_B_CONTRACT_PROFILES)),
        default=DEFAULT_STAGE_B_CONTRACT,
    )
    parser.add_argument("--source-capture", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--archived-manifest", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--raw-observability", type=Path, required=True)
    parser.add_argument("--stage-b-acceptance", type=Path)
    parser.add_argument("--repository", type=Path, default=root)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        report = build_handoff(
            contract_name=arguments.contract,
            source_capture_path=arguments.source_capture.resolve(),
            source_manifest_path=arguments.source_manifest.resolve(),
            archived_manifest_path=arguments.archived_manifest.resolve(),
            evaluation_path=arguments.evaluation.resolve(),
            raw_observability_path=arguments.raw_observability.resolve(),
            repository=arguments.repository.resolve(),
            stage_b_acceptance_path=(
                arguments.stage_b_acceptance.resolve()
                if arguments.stage_b_acceptance is not None
                else None
            ),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (HandoffError, OSError, subprocess.SubprocessError) as error:
        print(f"Stage-B handoff failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "accepted": True,
                "contract_profile": report["contract_profile"],
                "output": str(arguments.output.resolve()),
                "raw_observable_recall": report[
                    "raw_observable_engineering"
                ]["recall"],
                "section_v_verdict": report["section_v_verdict"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
