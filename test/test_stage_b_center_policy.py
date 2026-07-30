from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_stage_a_opponent_proxy import Pose2, PoseSample
from evaluate_stage_b_pose import Detection, DetectionFrame
import audit_stage_b_center_policy as policy
from audit_stage_b_center_policy import (
    AuditError,
    audit_pair,
    strong_variance_predicate,
    validate_capture_pair,
)


STAMPS = (1_100_000_000, 2_100_000_000)


def detection(
    *,
    cluster_label: int = 7,
    x: float = 11.248,
    map_x: float = 10.0,
    heading_source: int = 1,
    point_count: int = 100,
    reference_inliers: int = 80,
    variance_inliers: int = 85,
    observed_length: float = 2.0,
    observed_width: float = 1.0,
    measurement_time_offset_s: float = -0.1,
) -> Detection:
    return Detection(
        x=x,
        y=0.0,
        yaw=0.0,
        map_x=map_x,
        map_y=0.0,
        map_yaw=0.0,
        heading_source=heading_source,
        cluster_label=cluster_label,
        point_count=point_count,
        reference_inliers=reference_inliers,
        variance_inliers=variance_inliers,
        variance_score=1.0,
        observed_length=observed_length,
        observed_width=observed_width,
        measurement_time_offset_s=measurement_time_offset_s,
    )


def paired_frames() -> tuple[list[DetectionFrame], list[DetectionFrame]]:
    on = [
        DetectionFrame(
            stamp_ns=STAMPS[0],
            frame_id="base_link",
            detections=(detection(),),
        ),
        DetectionFrame(
            stamp_ns=STAMPS[1],
            frame_id="base_link",
            detections=(detection(x=21.248, map_x=20.0),),
        ),
    ]
    off = [
        DetectionFrame(
            stamp_ns=STAMPS[0],
            frame_id="base_link",
            detections=(detection(x=13.248, map_x=12.0),),
        ),
        DetectionFrame(
            stamp_ns=STAMPS[1],
            frame_id="base_link",
            detections=(detection(x=23.248, map_x=22.0),),
        ),
    ]
    return on, off


def truth_samples() -> tuple[list[PoseSample], list[PoseSample]]:
    target = [
        PoseSample(1_000_000_000, Pose2(10.0, 0.0, 0.0)),
        PoseSample(1_200_000_000, Pose2(30.0, 0.0, 0.0)),
        PoseSample(2_000_000_000, Pose2(20.0, 0.0, 0.0)),
        PoseSample(2_200_000_000, Pose2(40.0, 0.0, 0.0)),
    ]
    ego = [
        PoseSample(STAMPS[0], Pose2(0.0, 0.0, 0.0)),
        PoseSample(STAMPS[1], Pose2(0.0, 0.0, 0.0)),
    ]
    return target, ego


def diagnostic_values(
    *,
    enabled: bool,
    frame_index: int,
    bypass_frame: int,
) -> dict[str, str]:
    cumulative = frame_index + 1
    return {
        "soft_boundary_center_enabled": "true",
        "offline_reference_bias_correction_enabled": "true",
        "strong_variance_bias_bypass_enabled": (
            "true" if enabled else "false"
        ),
        "strong_variance_bias_bypass_minimum_point_count": "100",
        "strong_variance_bias_bypass_minimum_gap_ratio": "0.050000",
        "strong_variance_bias_bypass_minimum_observed_length_m": (
            "2.000000"
        ),
        "strong_variance_bias_bypass_minimum_observed_width_m": (
            "1.000000"
        ),
        "strong_variance_bias_bypasses_frame": str(bypass_frame),
        "strong_variance_bias_bypasses_total": str(
            cumulative if enabled else 0
        ),
        "detections_total": str(cumulative),
        "duplicate_suppression_candidates_frame": "2",
        "duplicate_suppression_candidates_total": str(2 * cumulative),
        "duplicate_suppressed_frame": "1",
        "duplicate_suppressed_total": str(cumulative),
        "ego_footprint_candidates_frame": "1",
        "ego_footprint_candidates_total": str(cumulative),
        "ego_footprint_filtered_frame": "0",
        "ego_footprint_filtered_total": "0",
        "final_pose_duplicate_suppression_candidates_frame": "1",
        "final_pose_duplicate_suppression_candidates_total": str(cumulative),
        "final_pose_duplicate_suppressed_frame": "0",
        "final_pose_duplicate_suppressed_total": "0",
        "soft_boundary_centers_applied_frame": "1",
        "reference_selected_frame": "0",
        "variance_selected_frame": "1",
    }


def diagnostics(enabled: bool) -> list[dict[str, object]]:
    return [
        {
            "header_stamp_ns": stamp,
            "level": 0,
            "values": diagnostic_values(
                enabled=enabled,
                frame_index=index,
                bypass_frame=1 if enabled else 0,
            ),
        }
        for index, stamp in enumerate(STAMPS)
    ]


def capture(
    *,
    output_bag: Path,
    raw_bag: Path,
    decoded_bag: Path,
    config_path: Path,
    vehicle_sha256: str = "1" * 64,
) -> dict[str, object]:
    config_bytes = config_path.read_bytes()
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "execution_mode": "standalone",
        "output_bag": str(output_bag),
        "inputs": {
            "raw_bag": str(raw_bag),
            "decoded_bag": str(decoded_bag),
            "reliable_qos": str(ROOT / "config/reliable.yaml"),
        },
        "runtime_binding": {
            "segmentation_config": {
                "sha256": "4" * 64,
                "size_bytes": 150,
            },
            "runtime_package": {
                "executables": {
                    "segmentation_node": {
                        "sha256": "2" * 64,
                        "size_bytes": 100,
                    },
                    "vehicle_detection_node": {
                        "sha256": vehicle_sha256,
                        "size_bytes": 200,
                    },
                }
            },
            "vehicle_detection_config": {
                "resolved_path": str(config_path.resolve()),
                "sha256": hashlib.sha256(config_bytes).hexdigest(),
                "size_bytes": len(config_bytes),
            },
        },
    }


def write_vehicle_config(
    path: Path,
    *,
    enabled: bool,
    point_count: int = 100,
) -> None:
    path.write_text(
        json.dumps(
            {
                "laguna_vehicle_detection": {
                    "ros__parameters": {
                        "estimator": {
                            "vehicle_length_m": 4.8666334,
                            "strong_variance_bias_bypass_enabled": enabled,
                            "strong_variance_bias_bypass_minimum_point_count": (
                                point_count
                            ),
                            "strong_variance_bias_bypass_minimum_gap_ratio": (
                                0.05
                            ),
                            "strong_variance_bias_bypass_minimum_observed_length_m": (
                                2.0
                            ),
                            "strong_variance_bias_bypass_minimum_observed_width_m": (
                                1.0
                            ),
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def test_gt_free_predicate_uses_exact_inclusive_boundaries() -> None:
    candidate = detection()
    assert strong_variance_predicate(candidate) is True
    assert strong_variance_predicate(
        replace(candidate, heading_source=0)
    ) is False
    assert strong_variance_predicate(
        replace(candidate, point_count=99)
    ) is False
    assert strong_variance_predicate(
        replace(candidate, variance_inliers=84)
    ) is False
    assert strong_variance_predicate(
        replace(candidate, observed_length=1.999)
    ) is False
    assert strong_variance_predicate(
        replace(candidate, observed_width=0.999)
    ) is False


def test_pair_audit_uses_measurement_offset_and_reports_on_off_metrics() -> None:
    on, off = paired_frames()
    target, ego = truth_samples()
    report = audit_pair(
        on,
        off,
        diagnostics(True),
        diagnostics(False),
        target,
        ego,
        minimum_valid_gt_cohort=1,
    )

    cohort = report["predicated_gt_associated_position"]
    assert cohort["base_frame"]["on"]["median"] == pytest.approx(0.0)
    assert cohort["base_frame"]["off"]["median"] == pytest.approx(2.0)
    assert cohort["base_frame"]["on"]["p95"] == pytest.approx(0.0)
    assert cohort["base_frame"]["off"]["p95"] == pytest.approx(2.0)
    assert cohort["samples"][0]["measurement_stamp_ns"] == 1_000_000_000
    assert report["run_metrics"]["on"]["recall"] == pytest.approx(1.0)
    assert report["run_metrics"]["off"]["published_detections"] == 2
    assert (
        report["diagnostics"][
            "on_bypass_count_matches_recomputed_published_predicate"
        ]
        is True
    )
    assert report["diagnostics"]["on"]["reported_bypass_total"] == 2
    assert report["gt_association"]["partition"] == {
        "both": 2,
        "on_only": 0,
        "off_only": 0,
        "neither": 0,
    }


def test_pair_audit_fails_closed_on_diagnostic_or_evidence_drift() -> None:
    on, off = paired_frames()
    target, ego = truth_samples()
    bad_diagnostics = diagnostics(True)
    bad_diagnostics[1]["values"][
        "strong_variance_bias_bypasses_total"
    ] = "1"
    with pytest.raises(AuditError, match="bypass total differs"):
        audit_pair(
            on,
            off,
            bad_diagnostics,
            diagnostics(False),
            target,
            ego,
            minimum_valid_gt_cohort=1,
        )

    changed_off = copy.deepcopy(off)
    changed = replace(changed_off[0].detections[0], variance_inliers=86)
    changed_off[0] = replace(changed_off[0], detections=(changed,))
    with pytest.raises(AuditError, match="predicate evidence"):
        audit_pair(
            on,
            changed_off,
            diagnostics(True),
            diagnostics(False),
            target,
            ego,
            minimum_valid_gt_cohort=1,
        )


def test_pair_audit_counts_measurement_time_gt_gap_as_ineligible() -> None:
    on, off = paired_frames()
    _, ego = truth_samples()
    target = [
        PoseSample(STAMPS[0], Pose2(20.0, 0.0, 0.0)),
        PoseSample(1_200_000_000, Pose2(30.0, 0.0, 0.0)),
        PoseSample(2_000_000_000, Pose2(20.0, 0.0, 0.0)),
        PoseSample(2_200_000_000, Pose2(40.0, 0.0, 0.0)),
    ]

    report = audit_pair(
        on,
        off,
        diagnostics(True),
        diagnostics(False),
        target,
        ego,
        minimum_valid_gt_cohort=1,
    )

    assert report["predicate"][
        "paired_positive_measurement_gt_ineligible_count"
    ] == 1
    assert report["predicate"][
        "paired_positive_measurement_gt_ineligible_reasons"
    ] == {"measurement_target_unbracketed": 1}
    assert report["gt_association"]["union_associated_count"] == 1
    assert report["run_metrics"]["on"][
        "measurement_gt_ineligible_frames"
    ] == 1


def test_capture_pair_requires_same_code_and_inputs_but_distinct_configs(
    tmp_path: Path,
) -> None:
    on_bag = tmp_path / "on"
    off_bag = tmp_path / "off"
    raw = tmp_path / "raw.mcap"
    decoded = tmp_path / "decoded"
    on_config = tmp_path / "on.yaml"
    off_config = tmp_path / "off.yaml"
    write_vehicle_config(on_config, enabled=True)
    write_vehicle_config(off_config, enabled=False)
    on_capture = capture(
        output_bag=on_bag,
        raw_bag=raw,
        decoded_bag=decoded,
        config_path=on_config,
    )
    off_capture = capture(
        output_bag=off_bag,
        raw_bag=raw,
        decoded_bag=decoded,
        config_path=off_config,
    )

    report = validate_capture_pair(
        on_capture,
        off_capture,
        on_bag=on_bag,
        off_bag=off_bag,
        raw_gt=raw,
    )
    assert report["same_executables"] is True
    assert report["same_decoded_bag"] is True

    changed_binary = copy.deepcopy(off_capture)
    changed_binary["runtime_binding"]["runtime_package"]["executables"][
        "vehicle_detection_node"
    ]["sha256"] = "3" * 64
    with pytest.raises(AuditError, match="executables differs"):
        validate_capture_pair(
            on_capture,
            changed_binary,
            on_bag=on_bag,
            off_bag=off_bag,
            raw_gt=raw,
        )

    tampered_config_path = tmp_path / "off_tampered.yaml"
    write_vehicle_config(
        tampered_config_path, enabled=False, point_count=101
    )
    tampered_config = capture(
        output_bag=off_bag,
        raw_bag=raw,
        decoded_bag=decoded,
        config_path=tampered_config_path,
    )
    with pytest.raises(AuditError, match="must differ only"):
        validate_capture_pair(
            on_capture,
            tampered_config,
            on_bag=on_bag,
            off_bag=off_bag,
            raw_gt=raw,
        )


def semantic_digest(stamps: tuple[int, ...]) -> str:
    return hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()


def manifest(
    bag: Path, aggregate: str, identity: dict[str, object]
) -> dict[str, object]:
    semantic = semantic_digest(STAMPS)
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "accepted": True,
        "failures": [],
        "result_bag": {
            **identity,
            "path": str(bag.resolve()),
            "aggregate_sha256": aggregate,
        },
        "semantic_contract": {
            "accepted": True,
            "failures": [],
            "frame_count": len(STAMPS),
            "semantic_stamp_sha256": semantic,
        },
        "result_binding": {
            "aggregate_sha256": aggregate,
            "semantic_stamp_sha256": semantic,
        },
    }


def test_path_orchestration_enforces_scan_end_and_live_hash_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_frames, off_frames = paired_frames()
    target, ego = truth_samples()
    raw = tmp_path / "raw.mcap"
    raw.write_bytes(b"raw")
    decoded = tmp_path / "decoded"
    decoded.mkdir()
    on_bag = tmp_path / "on"
    off_bag = tmp_path / "off"
    on_bag.mkdir()
    off_bag.mkdir()
    identities = {
        on_bag.resolve(): {
            "path": str(on_bag.resolve()),
            "hash_kind": "full-file SHA-256 manifest",
            "file_count": 1,
            "total_size_bytes": 10,
            "aggregate_sha256": "c" * 64,
            "files": [
                {
                    "relative_path": "on.mcap",
                    "size_bytes": 10,
                    "sha256": "d" * 64,
                }
            ],
        },
        off_bag.resolve(): {
            "path": str(off_bag.resolve()),
            "hash_kind": "full-file SHA-256 manifest",
            "file_count": 1,
            "total_size_bytes": 11,
            "aggregate_sha256": "e" * 64,
            "files": [
                {
                    "relative_path": "off.mcap",
                    "size_bytes": 11,
                    "sha256": "f" * 64,
                }
            ],
        },
    }
    on_manifest = tmp_path / "on_manifest.json"
    off_manifest = tmp_path / "off_manifest.json"
    on_manifest.write_text(
        json.dumps(
            manifest(
                on_bag,
                "c" * 64,
                identities[on_bag.resolve()],
            )
        ),
        encoding="utf-8",
    )
    off_manifest.write_text(
        json.dumps(
            manifest(
                off_bag,
                "e" * 64,
                identities[off_bag.resolve()],
            )
        ),
        encoding="utf-8",
    )
    on_capture_path = tmp_path / "on_capture.json"
    off_capture_path = tmp_path / "off_capture.json"
    on_config_path = tmp_path / "paired_on.yaml"
    off_config_path = tmp_path / "paired_off.yaml"
    write_vehicle_config(on_config_path, enabled=True)
    write_vehicle_config(off_config_path, enabled=False)
    on_capture_path.write_text(
        json.dumps(
            capture(
                output_bag=on_bag,
                raw_bag=raw,
                decoded_bag=decoded,
                config_path=on_config_path,
            )
        ),
        encoding="utf-8",
    )
    off_capture_path.write_text(
        json.dumps(
            capture(
                output_bag=off_bag,
                raw_bag=raw,
                decoded_bag=decoded,
                config_path=off_config_path,
            )
        ),
        encoding="utf-8",
    )

    observed_contracts: list[str] = []

    def fake_read_detection_bag(path: Path, temporal_contract: str):
        observed_contracts.append(temporal_contract)
        frames = on_frames if path.resolve() == on_bag.resolve() else off_frames
        run_diagnostics = (
            diagnostics(True)
            if path.resolve() == on_bag.resolve()
            else diagnostics(False)
        )
        return frames, [1.0, 1.0], [2.0, 2.0], run_diagnostics, []

    monkeypatch.setattr(policy, "read_detection_bag", fake_read_detection_bag)
    monkeypatch.setattr(
        policy, "read_truth_samples", lambda *args, **kwargs: (target, ego)
    )
    monkeypatch.setattr(
        policy,
        "directory_identity",
        lambda path: copy.deepcopy(identities[path.resolve()]),
    )

    report = policy.audit_from_paths(
        on_manifest_path=on_manifest,
        off_manifest_path=off_manifest,
        on_capture_path=on_capture_path,
        off_capture_path=off_capture_path,
        raw_gt_path=raw,
        minimum_valid_gt_cohort=1,
    )
    assert report["accepted"] is True
    assert observed_contracts == [
        policy.SCAN_END_TEMPORAL_CONTRACT,
        policy.SCAN_END_TEMPORAL_CONTRACT,
    ]
    assert report["inputs"]["on"]["live_content_matches_manifest"] is True
    assert (
        report["inputs"]["on"]["result_binding"]["semantic_stamp_sha256"]
        == report["inputs"]["off"]["result_binding"][
            "semantic_stamp_sha256"
        ]
    )
