from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_stage_b_stage_c_handoff import HandoffError, build_handoff
from run_stage_c_windows import (
    PASS_THROUGH_TOPICS,
    STAGE_B_CONTRACT_PROFILES,
)


def _write(path: Path, value: dict) -> Path:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict, dict]:
    name = "laguna-jul26-run1-blind6-v1"
    template = STAGE_B_CONTRACT_PROFILES[name]
    stamps = [1_700_000_000_000_000_000 + index * 100_000_000 for index in range(120)]
    semantic_hash = hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()
    aggregate_hash = "a" * 64
    profile = replace(
        template,
        aggregate_sha256=aggregate_hash,
        semantic_stamp_sha256=semantic_hash,
        frames=120,
        windows=1,
        frames_per_window=120,
        forward_gap_resets=0,
        s_ref=120,
        s_meas=120,
        s_ref_by_window=(120,),
        s_meas_by_window=(120,),
    )
    monkeypatch.setitem(STAGE_B_CONTRACT_PROFILES, name, profile)
    source_bag = tmp_path / "source_bag"
    archived_bag = tmp_path / "archived_bag"
    source_bag.mkdir()
    archived_bag.mkdir()
    binding = {
        "aggregate_sha256": aggregate_hash,
        "semantic_stamp_sha256": semantic_hash,
    }
    counts = {
        topic: 120
        for topic in (
            "/lidar_detection/clustered_non_ground_points",
            "/lidar_detection/segmentation_diagnostics",
            "/lidar_detection/vehicle_detections",
            *PASS_THROUGH_TOPICS,
        )
    }
    counts["/clock"] = 240
    source_capture = {
        "schema_version": 1,
        "artifact_kind": "stage_abc_window_replay_capture_report",
        "pipeline": "stage-c",
        "execution_mode": "composed",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "stage_c_accepted": False,
        "output_bag": str(source_bag),
        "windows": [{"index": 0}],
        "topic_counts": counts,
    }
    window = {
        "index": 0,
        "start_stamp_ns": stamps[0],
        "end_stamp_ns": stamps[-1],
        "frame_count": 120,
    }

    def manifest(path: Path) -> dict:
        return {
            "schema_version": 1,
            "artifact_kind": "stage_b_canonical_result_manifest",
            "accepted": True,
            "failures": [],
            "result_binding": dict(binding),
            "result_bag": {
                "path": str(path),
                "aggregate_sha256": aggregate_hash,
            },
            "semantic_contract": {
                "accepted": True,
                "failures": [],
                "frame_count": 120,
                "expected_frame_count": 120,
                "expected_window_count": 1,
                "expected_frames_per_window": 120,
                "semantic_stamp_sha256": semantic_hash,
                "windows": [window],
                "topic_counts": counts,
            },
        }

    evaluation_frames = [
        {
            "stamp_ns": stamp,
            "reference_resolved": True,
            "association": {
                "matched": True,
                "position_error_m": 0.5,
                "directed_yaw_error_rad": 0.02,
            },
        }
        for stamp in stamps
    ]
    evaluation = {
        "result_binding": dict(binding),
        "frames": evaluation_frames,
        "scan_sets": {
            "S_all": {"scans": 120},
            "S_ref": {"scans": 120},
        },
        "association": {"matched": 120},
        "acceptance": {"failures": ["overall_recall"]},
    }
    raw = {
        "schema_version": 2,
        "result_binding": dict(binding),
        "aggregate": {"S_all": 120, "S_ref": 120},
        "frames": [
            {
                "S_all": True,
                "stamp_ns": stamp,
                "S_ref": True,
                "raw_roi_points": 3,
            }
            for stamp in stamps
        ],
    }
    paths = {
        "source_capture_path": _write(
            tmp_path / "source_capture.json", source_capture
        ),
        "source_manifest_path": _write(
            tmp_path / "source_manifest.json", manifest(source_bag)
        ),
        "archived_manifest_path": _write(
            tmp_path / "archived_manifest.json", manifest(archived_bag)
        ),
        "evaluation_path": _write(
            tmp_path / "evaluation.json", evaluation
        ),
        "raw_observability_path": _write(tmp_path / "raw.json", raw),
        "repository": ROOT,
    }
    return paths, {"profile": profile, "raw": raw, "counts": counts}


def test_builds_profile_bound_raw_observable_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, fixture = _fixture(tmp_path, monkeypatch)
    report = build_handoff(
        contract_name=fixture["profile"].name, **paths
    )

    assert report["engineering_checkpoint_passed"] is True
    assert report["contract_profile"] == fixture["profile"].name
    assert report["raw_observable_engineering"]["eligible"] == 120
    assert report["raw_observable_engineering"]["recall"] == 1.0
    assert report["section_v_verdict"] == "COMPARISON_SHORTFALL"
    assert report["capture_report"][
        "derived_view_of_composed_capture"
    ] is True
    raw_provenance = report["provenance"]["raw_observability"]
    assert raw_provenance["path"] == str(
        paths["raw_observability_path"].resolve()
    )
    assert raw_provenance["size_bytes"] == paths[
        "raw_observability_path"
    ].stat().st_size
    assert raw_provenance["sha256"] == hashlib.sha256(
        paths["raw_observability_path"].read_bytes()
    ).hexdigest()
    assert raw_provenance["result_binding"] == report["result_binding"]
    assert raw_provenance["frame_count"] == 120


def test_rejects_too_small_raw_observable_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, fixture = _fixture(tmp_path, monkeypatch)
    raw = fixture["raw"]
    for frame in raw["frames"][:21]:
        frame["raw_roi_points"] = 0
    _write(paths["raw_observability_path"], raw)

    with pytest.raises(HandoffError, match="raw-observable Stage-B gates"):
        build_handoff(contract_name=fixture["profile"].name, **paths)


def test_rejects_incomplete_composed_topic_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, fixture = _fixture(tmp_path, monkeypatch)
    capture = json.loads(paths["source_capture_path"].read_text())
    capture["topic_counts"][
        "/lidar_detection/vehicle_detections"
    ] = 119
    _write(paths["source_capture_path"], capture)

    with pytest.raises(HandoffError, match="counts differ"):
        build_handoff(contract_name=fixture["profile"].name, **paths)
