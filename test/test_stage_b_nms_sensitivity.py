from __future__ import annotations

import copy
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_stage_b_nms_sensitivity as nms_sensitivity
from evaluate_stage_b_nms_sensitivity import (
    DEFAULT_THRESHOLDS,
    FrameReference,
    analyze_nms_sensitivity,
    build_report,
    extract_input_online_nms,
    load_frame_references,
    normalize_thresholds,
    recompute_nms_sensitivity_from_witness,
    validate_report_witness,
    write_report_exclusive,
)
from evaluate_stage_b_pose import Detection, DetectionFrame


def detection(
    x: float,
    *,
    y: float = 0.0,
    point_count: int = 10,
    cluster_label: int = 1,
) -> Detection:
    return Detection(
        x=x,
        y=y,
        yaw=0.0,
        map_x=x,
        map_y=y,
        map_yaw=0.0,
        heading_source=0,
        cluster_label=cluster_label,
        point_count=point_count,
        reference_inliers=point_count,
        variance_inliers=max(0, point_count - 1),
        variance_score=0.25,
        measurement_time_offset_s=-0.05,
    )


def evaluation_frame(
    frame: DetectionFrame,
    targets: list[tuple[float, float]] | None,
) -> dict[str, object]:
    if targets is None:
        return {
            "stamp_ns": frame.stamp_ns,
            "detection_count": len(frame.detections),
            "reference_resolved": False,
            "detection_references": [],
        }
    references = []
    for index, (candidate, target) in enumerate(
        zip(frame.detections, targets)
    ):
        target_x, target_y = target
        references.append(
            {
                "detection_index": index,
                "distance_m": math.hypot(
                    candidate.x - target_x, candidate.y - target_y
                ),
                "target_at_measurement": {
                    "x_m": target_x,
                    "y_m": target_y,
                },
            }
        )
    return {
        "stamp_ns": frame.stamp_ns,
        "detection_count": len(frame.detections),
        "reference_resolved": True,
        "detection_references": references,
    }


def evaluation(frames: list[dict[str, object]]) -> dict[str, object]:
    return {
        "temporal_contract": {"name": "scan-end-offset-v1"},
        "frames": frames,
        "result_binding": {
            "aggregate_sha256": "a" * 64,
            "semantic_stamp_sha256": "b" * 64,
        },
    }


def diagnostic(
    stamp_ns: int,
    *,
    threshold: str = "0.010000",
    final_pose_enabled: str | None = "true",
) -> dict[str, object]:
    values: dict[str, str] = {
        "duplicate_oriented_iou_threshold": threshold,
    }
    if final_pose_enabled is not None:
        values["final_pose_duplicate_suppression_enabled"] = (
            final_pose_enabled
        )
    return {
        "header_stamp_ns": stamp_ns,
        "values": values,
    }


def test_required_thresholds_are_always_present_and_deterministic() -> None:
    assert normalize_thresholds() == DEFAULT_THRESHOLDS
    assert normalize_thresholds([0.02, 0.2, 0.2]) == (
        0.2,
        *DEFAULT_THRESHOLDS,
    )
    for invalid in (0.0, -0.1, 1.01, math.inf, math.nan):
        with pytest.raises(ValueError, match="threshold"):
            normalize_thresholds([invalid])


def test_post_final_baseline_and_target_preservation_metrics() -> None:
    first = DetectionFrame(
        stamp_ns=1,
        frame_id="base_link",
        detections=(
            detection(0.0, point_count=20, cluster_label=1),
            detection(0.2, point_count=10, cluster_label=2),
        ),
    )
    second = DetectionFrame(
        stamp_ns=2,
        frame_id="base_link",
        detections=(
            detection(4.9, point_count=10, cluster_label=3),
            detection(5.1, point_count=20, cluster_label=4),
        ),
    )
    unresolved = DetectionFrame(
        stamp_ns=3,
        frame_id="base_link",
        detections=(detection(20.0, cluster_label=5),),
    )
    frames = [first, second, unresolved]
    references = {
        1: FrameReference(1, (0.2, 0.4)),
        2: FrameReference(2, (4.9, 5.1)),
        3: FrameReference(3, None),
    }

    report = analyze_nms_sensitivity(frames, references, [0.10])
    baseline = report["baseline_post_final"]
    assert baseline["total_candidates"] == 5
    assert baseline["retained_candidates"] == 5
    assert baseline["suppressed_candidates"] == 0
    assert baseline["reference_resolved_frames"] == 2
    assert baseline["known_target_5m_matched_frames"] == 2
    assert baseline["target_family_hypotheses"] == 3
    assert baseline["target_family_multiple_frames"] == 1

    scan = next(
        item
        for item in report["threshold_scans"]
        if item["threshold"] == 0.10
    )
    assert scan["total_candidates"] == 5
    assert scan["retained_candidates"] == 3
    assert scan["suppressed_candidates"] == 2
    assert scan["known_target_5m_matched_frames"] == 1
    assert scan["target_family_hypotheses"] == 1
    assert scan["target_family_multiple_frames"] == 0
    assert scan["lost_matched_frames_vs_baseline"] == 1
    assert scan["lost_any_matched_frame_vs_baseline"] is True
    assert scan["lost_matched_frame_stamps_ns"] == [2]
    assert scan["gained_matched_frames_vs_baseline"] == 0

    witness = report["selection_witness"]
    assert witness["frame_count"] == 3
    assert witness["threshold_order"] == list(DEFAULT_THRESHOLDS)
    assert [frame["stamp_ns"] for frame in witness["frames"]] == [1, 2, 3]
    assert witness["frames"][0][
        "known_target_5m_candidate_indices"
    ] == [0, 1]
    assert witness["frames"][2][
        "known_target_5m_candidate_indices"
    ] is None
    recomputed = recompute_nms_sensitivity_from_witness(
        witness, DEFAULT_THRESHOLDS
    )
    assert recomputed["baseline_post_final"] == baseline
    assert recomputed["threshold_scans"] == report["threshold_scans"]


def test_separated_fixed_footprints_are_retained() -> None:
    frame = DetectionFrame(
        stamp_ns=10,
        frame_id="base_link",
        detections=(
            detection(0.0, cluster_label=1),
            detection(10.0, cluster_label=2),
        ),
    )
    report = analyze_nms_sensitivity(
        [frame], {10: FrameReference(10, (0.1, 10.0))}, [0.01]
    )
    scan = next(
        item
        for item in report["threshold_scans"]
        if item["threshold"] == 0.01
    )
    assert scan["retained_candidates"] == 2
    assert scan["suppressed_candidates"] == 0
    assert scan["lost_any_matched_frame_vs_baseline"] is False

    with pytest.raises(ValueError, match="fixed.*5 m"):
        analyze_nms_sensitivity(
            [frame],
            {10: FrameReference(10, (0.1, 10.0))},
            [0.01],
            association_gate_m=3.0,
        )


def test_evaluation_references_are_reproduced_from_bound_detections() -> None:
    resolved = DetectionFrame(
        stamp_ns=100,
        frame_id="base_link",
        detections=(detection(1.0), detection(2.0, cluster_label=2)),
    )
    unresolved = DetectionFrame(
        stamp_ns=200,
        frame_id="base_link",
        detections=(detection(3.0),),
    )
    frozen = evaluation(
        [
            evaluation_frame(resolved, [(0.0, 0.0), (0.0, 0.0)]),
            evaluation_frame(unresolved, None),
        ]
    )

    references = load_frame_references([resolved, unresolved], frozen)
    assert references[100].distances_m == pytest.approx((1.0, 2.0))
    assert references[200].distances_m is None


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda item: item.update(detection_index=9), "index contract"),
        (lambda item: item.update(distance_m=99.0), "does not reproduce"),
    ],
)
def test_malformed_frozen_detection_reference_is_rejected(
    mutation: object, message: str
) -> None:
    frame = DetectionFrame(
        stamp_ns=100,
        frame_id="base_link",
        detections=(detection(1.0),),
    )
    frozen = evaluation([evaluation_frame(frame, [(0.0, 0.0)])])
    reference = frozen["frames"][0]["detection_references"][0]
    mutation(reference)
    with pytest.raises(ValueError, match=message):
        load_frame_references([frame], frozen)


def test_wrong_temporal_contract_and_frame_set_are_rejected() -> None:
    frame = DetectionFrame(
        stamp_ns=100,
        frame_id="base_link",
        detections=(),
    )
    wrong = evaluation([evaluation_frame(frame, [])])
    wrong["temporal_contract"] = {"name": "legacy-header"}
    with pytest.raises(ValueError, match="scan-end-offset-v1"):
        load_frame_references([frame], wrong)

    extra = evaluation(
        [
            evaluation_frame(frame, []),
            {
                "stamp_ns": 200,
                "detection_count": 0,
                "reference_resolved": True,
                "detection_references": [],
            },
        ]
    )
    with pytest.raises(ValueError, match="frame stamps differ"):
        load_frame_references([frame], extra)


def test_report_explicitly_separates_online_features_from_offline_gt() -> None:
    frame = DetectionFrame(
        stamp_ns=100,
        frame_id="base_link",
        detections=(detection(1.0),),
    )
    report = build_report(
        [frame],
        evaluation([evaluation_frame(frame, [(0.0, 0.0)])]),
        [diagnostic(frame.stamp_ns)],
        [],
    )
    assert report["schema_version"] == 3
    assert report["online_not_gt"] is True
    assert report["scope"]["offline_only"] is True
    assert report["scope"]["online_nms_uses_ground_truth"] is False
    assert (
        report["scope"]["unmatched_semantic_false_positive_rate_available"]
        is False
    )
    assert report["scope"]["sensitivity_population"] == (
        "already-published post-final survivor set"
    )
    assert report["scope"][
        "second_nms_pass_over_published_survivors"
    ] is True
    assert report["scope"]["pre_nms_threshold_sweep"] is False
    assert report["scope"]["online_threshold_counterfactual"] is False
    assert report["scope"][
        "can_recover_online_suppressed_candidates"
    ] is False
    limitation = report["scope"]["counterfactual_limitation"]
    assert "cannot recover" in limitation
    assert "different online threshold" in limitation
    assert report["input_online_nms"] == {
        "diagnostic_samples": 1,
        "detection_frames": 1,
        "all_diagnostic_header_stamps_match_detection_frames": True,
        "duplicate_oriented_iou_threshold": 0.01,
        "final_pose_duplicate_suppression_enabled_available": True,
        "final_pose_duplicate_suppression_enabled": True,
    }
    assert report["configuration"]["thresholds"] == list(
        DEFAULT_THRESHOLDS
    )
    assert report["selection_witness"]["threshold_order"] == list(
        DEFAULT_THRESHOLDS
    )
    assert validate_report_witness(report) == {
        "baseline_post_final": report["baseline_post_final"],
        "threshold_scans": report["threshold_scans"],
    }


def _schema3_witness_report() -> dict[str, object]:
    first = DetectionFrame(
        stamp_ns=1,
        frame_id="base_link",
        detections=(
            detection(0.0, point_count=20, cluster_label=1),
            detection(0.2, point_count=10, cluster_label=2),
        ),
    )
    second = DetectionFrame(
        stamp_ns=2,
        frame_id="base_link",
        detections=(
            detection(4.9, point_count=10, cluster_label=3),
            detection(5.1, point_count=20, cluster_label=4),
        ),
    )
    unresolved = DetectionFrame(
        stamp_ns=3,
        frame_id="base_link",
        detections=(detection(20.0, cluster_label=5),),
    )
    frames = [first, second, unresolved]
    return build_report(
        frames,
        evaluation(
            [
                evaluation_frame(first, [(0.2, 0.0), (0.2, 0.0)]),
                evaluation_frame(second, [(0.0, 0.0), (0.0, 0.0)]),
                evaluation_frame(unresolved, None),
            ]
        ),
        [diagnostic(frame.stamp_ns) for frame in frames],
        [],
    )


@pytest.mark.parametrize(
    "mutation",
    (
        lambda report: report["baseline_post_final"].update(
            retained_candidates=0
        ),
        lambda report: next(
            row
            for row in report["threshold_scans"]
            if row["threshold"] == 0.01
        ).update(retained_candidates=0, suppressed_candidates=5),
        lambda report: next(
            row
            for row in report["threshold_scans"]
            if row["threshold"] == 0.01
        ).update(
            known_target_5m_matched_frames=2,
            lost_matched_frames_vs_baseline=0,
            lost_any_matched_frame_vs_baseline=False,
            lost_matched_frame_stamps_ns=[],
        ),
        lambda report: next(
            row
            for row in report["threshold_scans"]
            if row["threshold"] == 0.01
        )["target_family_multiplicity_histogram"].update({"9": 1}),
    ),
)
def test_schema3_validator_rejects_summary_witness_contradictions(
    mutation: object,
) -> None:
    report = _schema3_witness_report()
    mutation(report)

    with pytest.raises(ValueError, match="differs from selection_witness"):
        validate_report_witness(report)


def test_schema3_validator_rejects_mutated_witness_selection() -> None:
    report = _schema3_witness_report()
    witness = report["selection_witness"]
    first_frame = witness["frames"][0]
    row = next(
        selection
        for selection in first_frame["threshold_selections"]
        if selection["threshold"] == 0.01
    )
    row["retained_indices"] = [0, 1]

    with pytest.raises(ValueError, match="threshold_scans differs"):
        validate_report_witness(report)


def test_schema3_validator_binds_every_frame_to_canonical_threshold_order() -> None:
    report = _schema3_witness_report()
    witness = report["selection_witness"]
    witness["frames"][0]["threshold_selections"][0]["threshold"] = 0.09

    with pytest.raises(ValueError, match="differs from canonical order"):
        validate_report_witness(report)


def test_schema3_witness_preserves_all_600_frames() -> None:
    frames = [
        DetectionFrame(1_000_000_000 + index, "base_link", ())
        for index in range(600)
    ]
    reversed_frames = list(reversed(frames))
    report = build_report(
        reversed_frames,
        evaluation([evaluation_frame(frame, []) for frame in frames]),
        [diagnostic(frame.stamp_ns) for frame in reversed_frames],
        [],
    )

    witness = report["selection_witness"]
    assert witness["frame_count"] == 600
    assert len(witness["frames"]) == 600
    assert [frame["stamp_ns"] for frame in witness["frames"]] == [
        frame.stamp_ns for frame in frames
    ]
    for frame in witness["frames"]:
        assert [
            selection["threshold"]
            for selection in frame["threshold_selections"]
        ] == list(DEFAULT_THRESHOLDS)
        assert frame["baseline_retained_indices"] == []
        assert frame["known_target_5m_candidate_indices"] == []
    validate_report_witness(report)


def test_online_nms_diagnostic_contract_fails_closed() -> None:
    frames = [
        DetectionFrame(100, "base_link", ()),
        DetectionFrame(200, "base_link", ()),
    ]
    observed = extract_input_online_nms(
        frames,
        [diagnostic(100), diagnostic(200, threshold="0.010")],
    )
    assert observed["diagnostic_samples"] == 2
    assert observed["duplicate_oriented_iou_threshold"] == 0.01
    assert observed["final_pose_duplicate_suppression_enabled"] is True

    with pytest.raises(ValueError, match="diagnostic count"):
        extract_input_online_nms(frames, [diagnostic(100)])
    missing_threshold = diagnostic(100)
    del missing_threshold["values"]["duplicate_oriented_iou_threshold"]
    with pytest.raises(ValueError, match="missing.*threshold"):
        extract_input_online_nms(
            frames, [missing_threshold, diagnostic(200)]
        )
    with pytest.raises(ValueError, match="inconsistent online NMS"):
        extract_input_online_nms(
            frames,
            [diagnostic(100), diagnostic(200, threshold="0.02")],
        )
    with pytest.raises(ValueError, match="partially available"):
        extract_input_online_nms(
            frames,
            [diagnostic(100), diagnostic(200, final_pose_enabled=None)],
        )
    with pytest.raises(ValueError, match="inconsistent.*final_pose"):
        extract_input_online_nms(
            frames,
            [diagnostic(100), diagnostic(200, final_pose_enabled="false")],
        )
    with pytest.raises(ValueError, match="must be true"):
        extract_input_online_nms(
            frames,
            [
                diagnostic(100, final_pose_enabled="false"),
                diagnostic(200, final_pose_enabled="false"),
            ],
        )


def test_online_nms_diagnostic_allows_uniformly_absent_final_field() -> None:
    frame = DetectionFrame(100, "base_link", ())
    observed = extract_input_online_nms(
        [frame], [diagnostic(100, final_pose_enabled=None)]
    )
    assert (
        observed["final_pose_duplicate_suppression_enabled_available"]
        is False
    )
    assert observed["final_pose_duplicate_suppression_enabled"] is None


def test_exclusive_writer_refuses_to_replace_artifact(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    write_report_exclusive(output, {"value": 1})
    with pytest.raises(FileExistsError):
        write_report_exclusive(output, {"value": 2})
    assert json.loads(output.read_text(encoding="utf-8")) == {"value": 1}


def test_main_uses_existing_reader_and_binds_bag_evaluation_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bag = tmp_path / "result_bag"
    bag.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    frame = DetectionFrame(
        stamp_ns=100,
        frame_id="base_link",
        detections=(detection(1.0),),
    )
    frozen = evaluation([evaluation_frame(frame, [(0.0, 0.0)])])
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text(json.dumps(frozen), encoding="utf-8")
    output = tmp_path / "sensitivity.json"
    arguments = Namespace(
        bag=bag,
        evaluation=evaluation_path,
        manifest=manifest,
        output=output,
        threshold=[0.2],
        vehicle_length_m=4.8666334,
        vehicle_width_m=2.0241857,
    )
    observed: dict[str, object] = {}
    read_calls = 0

    def fake_reader(
        path: Path, temporal_contract: str
    ) -> tuple[list[DetectionFrame], list[float], list[float], list, list]:
        nonlocal read_calls
        read_calls += 1
        assert path == bag.resolve()
        assert temporal_contract == "scan-end-offset-v1"
        return [frame], [1.0], [2.0], [diagnostic(frame.stamp_ns)], []

    def fake_binding(path: Path, **kwargs: object) -> dict[str, str]:
        observed["path"] = path
        observed.update(kwargs)
        return {
            "aggregate_sha256": "a" * 64,
            "semantic_stamp_sha256": "b" * 64,
        }

    monkeypatch.setattr(nms_sensitivity, "parse_arguments", lambda: arguments)
    monkeypatch.setattr(nms_sensitivity, "read_detection_bag", fake_reader)
    monkeypatch.setattr(
        nms_sensitivity, "load_canonical_result_binding", fake_binding
    )

    assert nms_sensitivity.main() == 0
    assert read_calls == 1
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["online_not_gt"] is True
    assert artifact["configuration"]["thresholds"][0] == 0.2
    assert artifact["input_online_nms"][
        "duplicate_oriented_iou_threshold"
    ] == 0.01
    assert artifact["inputs"]["stage_b_latency_samples"] == 1
    assert artifact["inputs"]["stage_b_total_latency_samples"] == 1
    assert observed["path"] == manifest.resolve()
    assert observed["result_bag"] == bag.resolve()
    assert observed["semantic_stamps"] == [100]
    upstream = observed["upstream_reports"]
    assert upstream[0][0] == "evaluation"
    assert upstream[0][1]["result_binding"] == frozen["result_binding"]

    # Refusal happens before a second bag read, so an existing artifact is
    # never silently regenerated or replaced.
    assert nms_sensitivity.main() == 1
    assert read_calls == 1
