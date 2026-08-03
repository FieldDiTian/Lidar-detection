#!/usr/bin/env python3
"""Build the exact Stage-B checkpoint consumed by a Stage-C replay profile.

The Laguna A/B/C runner records one composed bag.  This adapter does not
rewrite that bag.  It verifies the original composed capture, its canonical
manifest, the archived copy used by Stage C, the Stage-B pose evaluation, and
the independent raw-return observability audit.  It then emits the legacy
schema-2 Stage-B checkpoint shape expected by the fail-closed Stage-C evidence
tools.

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
    stage_b_contract_profile,
    validate_stage_b_contract,
)


SCHEMA_VERSION = 2
ARTIFACT_KIND = "stage_b_stage_c_profile_handoff"
INPUT_TOPIC = "/lidar_detection/vehicle_detections"
RAW_POINT_THRESHOLD = 3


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
) -> None:
    if (
        capture.get("schema_version") != 1
        or capture.get("artifact_kind")
        != "stage_abc_window_replay_capture_report"
        or capture.get("pipeline") != "stage-c"
        or capture.get("execution_mode") != "composed"
        or capture.get("accepted") is not True
        or capture.get("capture_completed") is not True
        or capture.get("execution_status") != "CAPTURE_COMPLETE"
        or capture.get("stage_c_accepted") is not False
    ):
        raise HandoffError("source composed capture status differs")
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
    if source_manifest.get("result_binding") != expected_binding:
        raise HandoffError("source manifest result binding differs")
    if Path(str(capture.get("output_bag", ""))).resolve() != Path(
        str(source_result.get("path", ""))
    ).resolve():
        raise HandoffError("source capture/result path differs")


def build_handoff(
    *,
    contract_name: str,
    source_capture_path: Path,
    source_manifest_path: Path,
    archived_manifest_path: Path,
    evaluation_path: Path,
    raw_observability_path: Path,
    repository: Path,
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
    _check_source_capture(
        source_capture,
        source_manifest,
        frames=profile.frames,
        windows=profile.windows,
        expected_binding=expected_binding,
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
        "derived_view_of_composed_capture": True,
        "source_artifact_kind": source_capture["artifact_kind"],
        "source_capture_sha256": _sha256(source_capture_path),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "archived_bag_content_identity_unchanged": True,
    }
    git_head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    section_v_failures = list(
        _mapping(evaluation.get("acceptance"), "evaluation.acceptance").get(
            "failures", []
        )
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
        "section_v_verdict": (
            "PASS" if not section_v_failures else "COMPARISON_SHORTFALL"
        ),
        "section_v_reproduced": not section_v_failures,
        "comparison_shortfalls": section_v_failures,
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
            "raw_observability_does_not_replace_S_ref": True,
        },
        "claim_boundary": {
            "online_ground_truth_used": False,
            "target_count_cap": False,
            "cybertruck_has_ground_truth": False,
            "semantic_false_positive_rate_available": False,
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
