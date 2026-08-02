from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_stage_b_center_calibration as calibration
from evaluate_stage_b_center_calibration import (
    BiasModel,
    CalibrationFrame,
    CURRENT_DATASET_CONTRACTS,
    DEVELOPMENT_RESULT_BINDING_WHITELIST,
    LineFit,
    Point2,
    ScenarioData,
    WindowDefinition,
    apply_bias_model,
    build_cross_validation_report,
    deterministic_nms_indices,
    hard_fixed_rectangle_center,
    huber_irls_line,
    robust_size_gate_accepts,
    soft_fixed_rectangle_center,
    split_window_indices,
    validated_development_input_identity,
)


def test_window_split_uses_strict_half_second_gap() -> None:
    stamps = [
        1_000_000_000,
        1_500_000_000,
        2_000_000_001,
        2_100_000_000,
    ]
    assert split_window_indices(stamps) == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        split_window_indices([2, 1])


def test_soft_center_returns_midpoint_when_boundary_evidence_is_equal() -> None:
    # Both axes have equal L2 evidence. The two fixed-corner centers are
    # blended to the observed midpoint (0.5, 0.5).
    center = soft_fixed_rectangle_center(
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        0.0,
        4.0,
        2.0,
    )
    assert center.x == pytest.approx(0.5)
    assert center.y == pytest.approx(0.5)


def test_soft_center_weights_the_boundary_with_smaller_l2_norm() -> None:
    # Three returns lie on the minimum boundary and one on the maximum. The
    # soft center must be closer to the minimum-anchored fixed center.
    center = soft_fixed_rectangle_center(
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        0.0,
        4.0,
        2.0,
    )
    minimum_anchored = 2.0
    maximum_anchored = -1.0
    assert abs(center.x - minimum_anchored) < abs(
        center.x - maximum_anchored
    )
    # A degenerate lateral projection has equal zero norms and therefore stays
    # at the observed y rather than jumping by W/2.
    assert center.y == pytest.approx(0.0)


def test_soft_center_is_rotation_equivariant() -> None:
    original = soft_fixed_rectangle_center(
        [2.0, 2.5, 3.0],
        [-1.0, -0.5, -0.25],
        0.3,
        4.8,
        2.0,
    )
    quarter_turn = 0.5 * math.pi
    x_rotated = [1.0, 0.5, 0.25]
    y_rotated = [2.0, 2.5, 3.0]
    rotated = soft_fixed_rectangle_center(
        x_rotated,
        y_rotated,
        0.3 + quarter_turn,
        4.8,
        2.0,
    )
    assert rotated.x == pytest.approx(-original.y)
    assert rotated.y == pytest.approx(original.x)


def test_hard_center_is_recomputed_from_cluster_and_selected_yaw() -> None:
    center = hard_fixed_rectangle_center(
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        0.0,
        4.0,
        2.0,
    )
    assert center == Point2(2.0, 1.0)


def test_robust_size_gate_keeps_nominal_and_bounded_trimmed_span() -> None:
    assert robust_size_gate_accepts(4.8, 4.7)
    assert robust_size_gate_accepts(5.2, 4.8)
    assert not robust_size_gate_accepts(5.5, 4.8)
    assert not robust_size_gate_accepts(5.2, 4.9)


def test_robust_size_gate_recovers_only_the_bounded_laguna_outlier() -> None:
    nominal_length_m = 4.8666334
    target_raw_span_m = 5.417693000619263
    target_trimmed_span_m = 3.7186989079912465

    assert not robust_size_gate_accepts(
        target_raw_span_m,
        target_trimmed_span_m,
        nominal_length_m=nominal_length_m,
        hard_cap_scale=1.10,
    )
    assert robust_size_gate_accepts(
        target_raw_span_m,
        target_trimmed_span_m,
        nominal_length_m=nominal_length_m,
        hard_cap_scale=1.12,
    )
    assert not robust_size_gate_accepts(
        6.928168301453731,
        3.6082154439441965,
        nominal_length_m=nominal_length_m,
        hard_cap_scale=1.12,
    )


def test_huber_irls_recovers_line_despite_large_outlier() -> None:
    ranges = [float(value) for value in range(10, 31)]
    residuals = [1.5 + 0.02 * value for value in ranges]
    residuals[-1] += 100.0
    fit = huber_irls_line(ranges, residuals)
    assert fit.intercept == pytest.approx(1.5, abs=1.0e-4)
    assert fit.slope == pytest.approx(0.02, abs=1.0e-5)
    assert 1 <= fit.iterations <= 50


def _detection(
    *,
    x: float,
    point_count: int,
    label: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        x=x,
        y=0.0,
        yaw=0.0,
        point_count=point_count,
        reference_inliers=point_count,
        variance_inliers=point_count,
        variance_score=0.0,
        cluster_label=label,
    )


def test_deterministic_nms_keeps_stronger_identical_detection() -> None:
    detections = [
        _detection(x=0.0, point_count=5, label=3),
        _detection(x=0.0, point_count=10, label=8),
        _detection(x=20.0, point_count=1, label=1),
    ]
    assert deterministic_nms_indices(
        detections,
        length_m=4.0,
        width_m=2.0,
        threshold=0.1,
    ) == [1, 2]


def test_deterministic_nms_matches_cpp_selected_inlier_priority() -> None:
    first = _detection(x=0.0, point_count=10, label=1)
    first.reference_inliers = 10
    first.variance_inliers = 10
    second = _detection(x=0.0, point_count=10, label=2)
    second.reference_inliers = 0
    second.variance_inliers = 100
    assert deterministic_nms_indices(
        [first, second],
        length_m=4.0,
        width_m=2.0,
        threshold=0.1,
    ) == [1]


def test_bias_application_is_continuous_and_clamps_fit_range() -> None:
    model = BiasModel(
        radial=LineFit(1.0, 0.0, 1),
        tangential=LineFit(2.0, 0.0, 1),
        minimum_range_m=12.0,
        maximum_range_m=100.0,
        associated_training_frames=10,
        in_domain_training_frames=8,
    )
    below = apply_bias_model(Point2(6.0, 0.0), model)
    # smoothstep(6/12) = 0.5
    assert below.x == pytest.approx(5.5)
    assert below.y == pytest.approx(-1.0)
    corrected = apply_bias_model(Point2(20.0, 0.0), model)
    assert corrected.x == pytest.approx(19.0)
    assert corrected.y == pytest.approx(-2.0)
    above = apply_bias_model(Point2(200.0, 0.0), model)
    assert above.x == pytest.approx(199.0)
    assert above.y == pytest.approx(-2.0)
    assert apply_bias_model(Point2(0.0, 0.0), model) == Point2(0.0, 0.0)


def _frame(
    scenario: str,
    window: int,
    stamp: int,
    range_m: float,
) -> CalibrationFrame:
    # The model's independent variable is the uncorrected soft-center range.
    # Make detector-minus-reference exactly 1 + 0.02*r in that domain.
    bias = 1.0 + 0.02 * range_m
    center = Point2(range_m, 0.0)
    target = Point2(range_m - bias, 0.0)
    return CalibrationFrame(
        scenario=scenario,
        window_index=window,
        stamp_ns=stamp,
        target=target,
        near=range_m <= 40.0,
        hard_centers=(center,),
        soft_centers=(center,),
    )


def _scenario(name: str, start: int) -> ScenarioData:
    frames = tuple(
        _frame(
            name,
            window,
            start + window * 1_000_000_000,
            20.0 + window,
        )
        for window in range(3)
    )
    windows = tuple(
        WindowDefinition(
            scenario=name,
            index=window,
            start_stamp_ns=frame.stamp_ns,
            end_stamp_ns=frame.stamp_ns,
            all_frames=1,
            reference_resolved_frames=1,
        )
        for window, frame in enumerate(frames)
    )
    return ScenarioData(
        scenario=name,
        frames=frames,
        windows=windows,
        candidates_before_nms=3,
        candidates_after_nms=3,
        pre_nms_input=False,
    )


def test_report_has_whole_window_and_scenario_cv_with_frozen_model() -> None:
    input_identity = {
        "development_whitelist_verified": True,
        "scenarios": {
            name: {
                "development_whitelist_verified": True,
                "pipeline_contract": "synthetic_test",
                "pre_nms_input": entry["pre_nms_input"],
                "result_binding": entry["binding"],
                "evaluation": {"sha256": entry["evaluation_sha256"]},
                "manifest": {"sha256": entry["manifest_sha256"]},
            }
            for name, entry in DEVELOPMENT_RESULT_BINDING_WHITELIST.items()
        },
    }
    report = build_cross_validation_report(
        (_scenario("formal", 1_000), _scenario("fresh", 10_000)),
        minimum_range_m=12.0,
        maximum_range_m=100.0,
        input_identity=input_identity,
    )
    assert report["schema_version"] == 1
    assert report["fold_definition"]["whole_window_only"] is True
    assert len(report["leave_one_window_out"]["folds"]) == 6
    assert set(report["leave_one_scenario_out"]) == {"formal", "fresh"}
    model = report["frozen_model"]["model"]
    assert model["radial_detector_minus_reference_m"][
        "intercept"
    ] == pytest.approx(1.0)
    assert model["radial_detector_minus_reference_m"][
        "slope_per_m"
    ] == pytest.approx(0.02)
    assert report["method"]["sequence"][0] == (
        "robust_size_gate_before_pose_estimation"
    )
    assert report["frozen_model"]["config_parameters"][
        "estimator.radial_bias_intercept_m"
    ] == pytest.approx(1.0)
    policy = report["method"]["ground_truth_policy"]
    assert policy["raw_or_decoded_bag_read"] is False
    assert policy["sealed_offsets_read"] == []
    assert "scenario or window identity" in policy[
        "forbidden_online_features"
    ]


def test_current_cross_validation_is_independent_of_cli_slot_order() -> None:
    scenarios = (
        _scenario("laguna_jul26_run1", 1_000),
        _scenario("laguna_jul26_run2", 10_000),
    )
    identity = {
        "development_inputs_verified": True,
        "verification_mode": "canonical_manifest_dataset_time_contract",
        "scenarios": {
            name: {
                "input_contract_verified": True,
                "verification_mode": (
                    "canonical_manifest_dataset_time_contract"
                ),
                "dataset_id": name,
                "fixed_artifact_sha_required": False,
                "pre_nms_input": False,
                "result_binding": {
                    "aggregate_sha256": f"aggregate-{name}",
                    "semantic_stamp_sha256": f"semantic-{name}",
                },
                "window_contract": {"verified": True},
            }
            for name in CURRENT_DATASET_CONTRACTS
        },
    }
    forward = build_cross_validation_report(
        scenarios,
        input_identity=identity,
    )
    reverse = build_cross_validation_report(
        tuple(reversed(scenarios)),
        input_identity=identity,
    )
    assert forward == reverse


def test_sealed_claim_requires_exact_evaluation_and_manifest_hashes() -> None:
    identity = {
        "development_whitelist_verified": True,
        "scenarios": {
            name: {
                "development_whitelist_verified": True,
                "pre_nms_input": entry["pre_nms_input"],
                "result_binding": entry["binding"],
                "evaluation": {"sha256": entry["evaluation_sha256"]},
                "manifest": {"sha256": entry["manifest_sha256"]},
            }
            for name, entry in DEVELOPMENT_RESULT_BINDING_WHITELIST.items()
        },
    }
    assert calibration._development_identity_is_whitelist_verified(identity)
    identity["scenarios"]["fresh"]["evaluation"]["sha256"] = "0" * 64
    assert not calibration._development_identity_is_whitelist_verified(
        identity
    )


def test_cli_has_no_raw_bag_or_offset_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_stage_b_center_calibration.py",
            "--formal-bag",
            "formal",
            "--formal-evaluation",
            "formal.json",
            "--formal-manifest",
            "formal-manifest.json",
            "--fresh-bag",
            "fresh",
            "--fresh-evaluation",
            "fresh.json",
            "--fresh-manifest",
            "fresh-manifest.json",
        ],
    )
    arguments = calibration.parse_arguments()
    assert not hasattr(arguments, "raw_bag")
    assert not hasattr(arguments, "offset")
    assert arguments.formal_pre_nms is False
    assert arguments.fresh_pre_nms is False
    assert calibration._validate_cli(arguments) == 500_000_000

    arguments.formal_pre_nms = True
    with pytest.raises(ValueError, match="frozen development pipeline"):
        calibration._validate_cli(arguments)


def test_development_binding_whitelist_is_exact() -> None:
    assert DEVELOPMENT_RESULT_BINDING_WHITELIST["formal"][
        "evaluation_sha256"
    ] == (
        "d8d6e12a0be0ae5daa3001c8ab59703"
        "c426b5fde9b0e42df40dd149ac2cce2b6"
    )
    assert DEVELOPMENT_RESULT_BINDING_WHITELIST["formal"][
        "manifest_sha256"
    ] == (
        "1173d2a8d46cc2fc81424be4fdae3fa5"
        "7c65e6b0903ba2dcdbd2ac2494e831ca"
    )
    assert DEVELOPMENT_RESULT_BINDING_WHITELIST["formal"]["binding"] == {
        "aggregate_sha256": (
            "29d368d5dcc2547135d3a07a474e894b"
            "defed138877afdebc0dec647a8c5d4b1"
        ),
        "semantic_stamp_sha256": (
            "b6f668ec86369884e2f3179156c80a52"
            "63fcd7476b04baf7d6089bbd1c361d4d"
        ),
    }


def test_read_scenario_recomputes_hard_center_instead_of_using_wire_xy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamp = 1_000_000_000
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(
        (
            '{"frames":[{"stamp_ns":1000000000,'
            '"reference_resolved":true,'
            '"target":{"x_m":0.0,"y_m":0.0}}]}'
        ),
        encoding="utf-8",
    )
    cloud = SimpleNamespace(
        x=np.asarray([0.0, 0.0, 0.0, 1.0]),
        y=np.asarray([0.0, 0.0, 0.0, 0.0]),
        label=np.asarray([7, 7, 7, 7]),
    )
    detection = _detection(x=100.0, point_count=4, label=7)
    dimension_module = importlib.import_module(
        "evaluate_stage_b_dimension_sensitivity"
    )
    monkeypatch.setattr(
        dimension_module,
        "_read_bag_inputs",
        lambda _bag: ({stamp: cloud}, {stamp: [detection]}),
    )
    scenario = calibration.read_scenario(
        scenario="formal",
        bag=tmp_path / "unused-bag",
        evaluation_path=evaluation,
        expected_windows=1,
        pre_nms_input=False,
        length_m=4.0,
        width_m=2.0,
        nms_iou_threshold=0.1,
        window_gap_ns=500_000_000,
        near_absolute_x_m=40.0,
    )
    assert scenario.frames[0].hard_centers == (Point2(2.0, 1.0),)


def test_read_scenario_forwards_scan_end_wire_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamp = 1_000_000_000
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(
        (
            '{"frames":[{"stamp_ns":1000000000,'
            '"reference_resolved":true,'
            '"target":{"x_m":0.0,"y_m":0.0}}]}'
        ),
        encoding="utf-8",
    )
    cloud = SimpleNamespace(
        x=np.asarray([0.0, 0.0, 0.0, 1.0]),
        y=np.asarray([0.0, 0.0, 0.0, 0.0]),
        label=np.asarray([7, 7, 7, 7]),
    )
    detection = _detection(x=100.0, point_count=4, label=7)
    observed_contracts: list[str] = []

    def inputs(_bag: Path, temporal_contract: str):
        observed_contracts.append(temporal_contract)
        return {stamp: cloud}, {stamp: [detection]}

    monkeypatch.setattr(calibration, "_read_calibration_bag_inputs", inputs)
    calibration.read_scenario(
        scenario="laguna_jul26_run2",
        bag=tmp_path / "unused-bag",
        evaluation_path=evaluation,
        expected_windows=1,
        pre_nms_input=False,
        length_m=4.0,
        width_m=2.0,
        nms_iou_threshold=0.1,
        window_gap_ns=500_000_000,
        near_absolute_x_m=40.0,
        temporal_contract="scan-end-offset-v1",
    )
    assert observed_contracts == ["scan-end-offset-v1"]


def test_report_does_not_claim_sealed_offsets_without_binding() -> None:
    report = build_cross_validation_report(
        (_scenario("formal", 1_000), _scenario("fresh", 10_000)),
    )
    assert report["method"]["ground_truth_policy"][
        "sealed_offsets_read"
    ] is None
    assert DEVELOPMENT_RESULT_BINDING_WHITELIST["fresh"][
        "evaluation_sha256"
    ] == (
        "2c810fe70e42603d4e17889a81d17c85"
        "29c551236d914baabe2a41996dd63003"
    )
    assert DEVELOPMENT_RESULT_BINDING_WHITELIST["fresh"][
        "manifest_sha256"
    ] == (
        "b3dbc9fab2b88ff5bacf07e9e44cba6d"
        "194db6ffe248f81bbd6ab511a7d180e9"
    )
    assert DEVELOPMENT_RESULT_BINDING_WHITELIST["fresh"]["binding"] == {
        "aggregate_sha256": (
            "ebc52b7650bcc6806fbe6964fd190c22"
            "742261e40b3d5c226d96e0028571f2a6"
        ),
        "semantic_stamp_sha256": (
            "5f16d3e574a3dd12653908bec189dcbc"
            "5f3ba1e08f4d939237e7608c75c996b7"
        ),
    }


def _semantic_digest(stamps: list[int]) -> str:
    payload = "".join(f"{stamp}\n" for stamp in stamps).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_current_identity_fixture(
    root: Path,
    dataset_id: str,
) -> tuple[Path, Path, Path]:
    contract = CURRENT_DATASET_CONTRACTS[dataset_id]
    bag = root / "result"
    bag.mkdir(parents=True)
    (bag / "result.mcap").write_bytes(b"canonical-result-payload")
    aggregate = calibration.bag_identity(bag)["aggregate_sha256"]

    stamps: list[int] = []
    windows: list[dict[str, int]] = []
    first_start = int(contract["raw_semantic_start_ns"]) + 100_000_000_000
    for index in range(int(contract["expected_windows"])):
        start = first_start + index * 30_000_000_000
        window_stamps = [
            start + frame * 100_000_000
            for frame in range(
                int(contract["expected_frames_per_window"])
            )
        ]
        stamps.extend(window_stamps)
        windows.append(
            {
                "index": index,
                "start_stamp_ns": window_stamps[0],
                "end_stamp_ns": window_stamps[-1],
                "frame_count": len(window_stamps),
            }
        )
    semantic = _semantic_digest(stamps)
    binding = {
        "aggregate_sha256": aggregate,
        "semantic_stamp_sha256": semantic,
    }
    manifest = {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "accepted": True,
        "failures": [],
        "result_bag": {
            "path": str(bag.resolve()),
            "aggregate_sha256": aggregate,
        },
        "semantic_contract": {
            "accepted": True,
            "failures": [],
            "expected_frame_count": len(stamps),
            "frame_count": len(stamps),
            "expected_window_count": len(windows),
            "expected_frames_per_window": int(
                contract["expected_frames_per_window"]
            ),
            "semantic_stamp_sha256": semantic,
            "window_gap_threshold_ns": 1_000_000_000,
            "windows": windows,
        },
        "result_binding": binding,
    }
    evaluation = {
        "schema_version": 2,
        # A calibration input may legitimately fail the pre-calibration
        # engineering metric gates. Its canonical result manifest must pass.
        "accepted": False,
        "result_binding": binding,
        "temporal_contract": {"name": "scan-end-offset-v1"},
        "scan_sets": {"S_all": {"scans": len(stamps)}},
        "frames": [
            {
                "stamp_ns": stamp,
                "all_scan": True,
                "reference_resolved": False,
            }
            for stamp in stamps
        ],
    }
    evaluation_path = root / "evaluation.json"
    manifest_path = root / "manifest.json"
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return bag, evaluation_path, manifest_path


def test_current_manifest_contract_accepts_new_hashes_and_failed_metric_gate(
    tmp_path: Path,
) -> None:
    bag, evaluation_path, manifest_path = _write_current_identity_fixture(
        tmp_path,
        "laguna_jul26_run1",
    )
    # Harmless producer metadata changes both JSON file hashes. Current inputs
    # remain valid because their contents bind the same bag and stamps.
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["producer_note"] = "new evaluation artifact hash"
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["producer_note"] = "new manifest artifact hash"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    identity = validated_development_input_identity(
        scenario="laguna_jul26_run1",
        bag=bag,
        evaluation_path=evaluation_path,
        manifest_path=manifest_path,
        dataset_id="laguna_jul26_run1",
        expected_windows=5,
        expected_frames_per_window=120,
    )
    assert identity["input_contract_verified"] is True
    assert identity["development_whitelist_verified"] is False
    assert identity["fixed_artifact_sha_required"] is False
    assert identity["evaluation"]["engineering_gate_accepted"] is False
    assert identity["window_contract"]["expected_frame_count"] == 600


def test_current_dataset_pair_supports_either_cli_slot_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for formal, fresh in (("run2", "run1"), ("run1", "run2")):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate_stage_b_center_calibration.py",
                "--formal-bag",
                "formal",
                "--formal-evaluation",
                "formal.json",
                "--formal-manifest",
                "formal-manifest.json",
                "--formal-dataset-id",
                formal,
                "--fresh-bag",
                "fresh",
                "--fresh-evaluation",
                "fresh.json",
                "--fresh-manifest",
                "fresh-manifest.json",
                "--fresh-dataset-id",
                fresh,
            ],
        )
        arguments = calibration.parse_arguments()
        assert calibration._validate_cli(arguments) == 500_000_000
        assert {
            arguments.formal_dataset_id,
            arguments.fresh_dataset_id,
        } == set(CURRENT_DATASET_CONTRACTS)
        assert arguments.expected_formal_windows == 5
        assert arguments.expected_fresh_windows == 5
        assert arguments.expected_frames_per_window == 120


def test_current_contract_rejects_wrong_dataset_semantic_interval(
    tmp_path: Path,
) -> None:
    bag, evaluation_path, manifest_path = _write_current_identity_fixture(
        tmp_path,
        "laguna_jul26_run1",
    )
    with pytest.raises(ValueError, match="outside declared dataset"):
        validated_development_input_identity(
            scenario="laguna_jul26_run2",
            bag=bag,
            evaluation_path=evaluation_path,
            manifest_path=manifest_path,
            dataset_id="laguna_jul26_run2",
            expected_windows=5,
        )


def test_current_contract_rejects_semantic_or_window_tampering(
    tmp_path: Path,
) -> None:
    bag, evaluation_path, manifest_path = _write_current_identity_fixture(
        tmp_path,
        "laguna_jul26_run2",
    )
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["frames"][0]["stamp_ns"] += 1
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    with pytest.raises(ValueError, match="semantic stamps differ"):
        validated_development_input_identity(
            scenario="laguna_jul26_run2",
            bag=bag,
            evaluation_path=evaluation_path,
            manifest_path=manifest_path,
            dataset_id="laguna_jul26_run2",
            expected_windows=5,
        )

    bag, evaluation_path, manifest_path = _write_current_identity_fixture(
        tmp_path / "window",
        "laguna_jul26_run2",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["semantic_contract"]["windows"][0]["frame_count"] = 119
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="frame_count"):
        validated_development_input_identity(
            scenario="laguna_jul26_run2",
            bag=bag,
            evaluation_path=evaluation_path,
            manifest_path=manifest_path,
            dataset_id="laguna_jul26_run2",
            expected_windows=5,
        )


def test_current_contract_rejects_live_bag_content_drift(
    tmp_path: Path,
) -> None:
    bag, evaluation_path, manifest_path = _write_current_identity_fixture(
        tmp_path,
        "laguna_jul26_run1",
    )
    (bag / "result.mcap").write_bytes(b"mutated-after-manifest")
    with pytest.raises(ValueError, match="bag content hash differs"):
        validated_development_input_identity(
            scenario="laguna_jul26_run1",
            bag=bag,
            evaluation_path=evaluation_path,
            manifest_path=manifest_path,
            dataset_id="laguna_jul26_run1",
            expected_windows=5,
        )
