from __future__ import annotations

import math
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_stage_b_dimension_sensitivity as dimension_sensitivity
from evaluate_stage_b_dimension_sensitivity import (
    DEFAULT_FROZEN_BIAS_MODEL,
    DimensionVariant,
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
    _population_variance,
    analyze_samples,
    analyze_variant,
    build_sample,
    default_variants,
    frozen_bias_model,
    minimum_bounding_rectangle_yaw,
    operational_fixed_rectangle_fit,
    place_fixed_rectangle,
    strong_variance_bias_bypass_applies,
    trimmed_longest_planar_span,
    variance_vehicle_yaw,
)
from evaluate_stage_b_pose import Detection


def test_population_variance_matches_three_point_cpp_contract() -> None:
    assert math.isinf(_population_variance([]))
    assert _population_variance([3.0]) == 0.0
    assert _population_variance([2.0, 4.0]) == pytest.approx(1.0)


def rotate_and_translate(
    u: float,
    v: float,
    yaw: float,
    center_x: float,
    center_y: float,
) -> tuple[float, float]:
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return (
        center_x + cosine * u - sine * v,
        center_y + sine * u + cosine * v,
    )


def visible_corner(
    *,
    length_m: float,
    width_m: float,
    longitudinal_sign: int,
    lateral_sign: int,
    yaw: float,
    center_x: float,
    center_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    corner_u = 0.5 * length_m * longitudinal_sign
    corner_v = 0.5 * width_m * lateral_sign
    points = []
    for index in range(41):
        fraction = index / 40.0
        u = corner_u + fraction * (-corner_u - corner_u)
        points.append(
            rotate_and_translate(u, corner_v, yaw, center_x, center_y)
        )
    for index in range(1, 25):
        fraction = index / 24.0
        v = corner_v + fraction * (-corner_v - corner_v)
        points.append(
            rotate_and_translate(corner_u, v, yaw, center_x, center_y)
        )
    array = np.asarray(points)
    return array[:, 0], array[:, 1]


def make_sample(
    *,
    stamp_ns: int = 1,
    observed_length_m: float = 4.0,
    observed_width_m: float = 1.8,
    heading_source: int = 0,
    target_x: float = 8.0,
    target_y: float = -3.0,
) -> object:
    length_m = 4.8
    width_m = 2.0
    yaw = 0.37
    x, y = visible_corner(
        length_m=length_m,
        width_m=width_m,
        longitudinal_sign=-1,
        lateral_sign=-1,
        yaw=yaw,
        center_x=target_x,
        center_y=target_y,
    )
    nominal_fit = place_fixed_rectangle(
        x, y, yaw, length_m, width_m
    )
    variance_yaw, _ = variance_vehicle_yaw(
        x, y, math.radians(1.0), yaw
    )
    variance_fit = place_fixed_rectangle(
        x, y, variance_yaw, length_m, width_m
    )
    selected_yaw = yaw if heading_source == 0 else variance_yaw
    selected_fit = operational_fixed_rectangle_fit(
        x,
        y,
        selected_yaw,
        length_m,
        width_m,
    )
    return build_sample(
        stamp_ns=stamp_ns,
        cluster_label=7,
        x=x,
        y=y,
        target_x=target_x,
        target_y=target_y,
        target_yaw=yaw,
        published_x=selected_fit.center_x,
        published_y=selected_fit.center_y,
        selected_yaw=selected_yaw,
        heading_source=heading_source,
        observed_length_m=observed_length_m,
        observed_width_m=observed_width_m,
        online_reference_inliers=nominal_fit.inlier_count,
        online_variance_inliers=variance_fit.inlier_count,
        nominal_length_m=length_m,
        nominal_width_m=width_m,
        variance_search_step_rad=math.radians(1.0),
    )


def test_required_default_variants_are_exact_and_not_truth_fitted() -> None:
    variants = {variant.name: variant for variant in default_variants()}
    assert set(variants) == {
        "nominal",
        "race_common_vehicle_width",
        "width_minus_10pct",
        "length_plus_10pct",
    }
    assert variants["nominal"].length_m == pytest.approx(4.8666334)
    assert variants["nominal"].width_m == pytest.approx(2.0241857)
    assert variants["race_common_vehicle_width"].width_m == 1.9
    assert variants["width_minus_10pct"].width_m == pytest.approx(
        0.9 * 2.0241857
    )
    assert variants["length_plus_10pct"].length_m == pytest.approx(
        1.1 * 4.8666334
    )


@pytest.mark.parametrize("longitudinal_sign", [-1, 1])
@pytest.mark.parametrize("lateral_sign", [-1, 1])
def test_algorithm5_recovers_all_unique_visible_corners(
    longitudinal_sign: int, lateral_sign: int
) -> None:
    yaw = -0.61
    x, y = visible_corner(
        length_m=4.8,
        width_m=2.0,
        longitudinal_sign=longitudinal_sign,
        lateral_sign=lateral_sign,
        yaw=yaw,
        center_x=12.0,
        center_y=-5.0,
    )
    fit = place_fixed_rectangle(x, y, yaw, 4.8, 2.0)
    assert fit.center_x == pytest.approx(12.0, abs=1.0e-9)
    assert fit.center_y == pytest.approx(-5.0, abs=1.0e-9)
    assert fit.inlier_count == len(x)


def test_size_gate_and_pose_report_use_no_fitted_reference_offset() -> None:
    retained = make_sample(stamp_ns=1, observed_length_m=4.0)
    rejected_nominal = make_sample(
        stamp_ns=2, observed_length_m=5.4
    )
    samples = [retained, rejected_nominal]
    variants = [
        DimensionVariant("nominal", 4.8, 2.0),
        DimensionVariant("length_plus_10pct", 5.28, 2.0),
    ]
    report = analyze_samples(
        samples,
        variants,
        nominal_length_m=4.8,
        nominal_width_m=2.0,
    )

    assert report["method"]["reference_offset_fitted"] is False
    nominal = report["variants"]["nominal"]
    expanded = report["variants"]["length_plus_10pct"]
    assert nominal["size_gate"]["retained_samples"] == 1
    assert nominal["size_gate"]["rejected_samples"] == 1
    assert expanded["size_gate"]["retained_samples"] == 2
    assert (
        nominal["selected_heading_fixed_pose"]["position_error_m"][
            "maximum"
        ]
        == pytest.approx(
            math.hypot(
                retained.published_x - retained.target_x,
                retained.published_y - retained.target_y,
            )
        )
    )
    assert report["nominal_online_reproduction"][
        "maximum_center_error_m"
    ] < 1.0e-9


def test_nominal_size_gate_reproduces_robust_runtime_acceptance() -> None:
    sample = make_sample(observed_length_m=5.0)
    observed_yaw = minimum_bounding_rectangle_yaw(sample.x, sample.y)
    trimmed_span = trimmed_longest_planar_span(
        sample.x, sample.y, observed_yaw
    )
    assert trimmed_span <= 4.8

    result = analyze_variant(
        [sample], DimensionVariant("nominal", 4.8, 2.0)
    )
    assert result["size_gate"]["retained_samples"] == 1
    assert result["size_gate"]["rejected_samples"] == 0


def test_nominal_reproduction_uses_post_nms_soft_center_and_frozen_bias() -> None:
    sample = make_sample(target_x=20.0, target_y=-6.0)
    hard_fit = place_fixed_rectangle(
        sample.x,
        sample.y,
        sample.selected_yaw,
        4.8,
        2.0,
    )
    operational_fit = operational_fixed_rectangle_fit(
        sample.x,
        sample.y,
        sample.selected_yaw,
        4.8,
        2.0,
    )

    # This fixture deliberately makes the former hard-center reproduction
    # measurably wrong, while the current post-NMS operational path is exact.
    assert math.hypot(
        hard_fit.center_x - sample.published_x,
        hard_fit.center_y - sample.published_y,
    ) > 0.1
    assert operational_fit.center_x == pytest.approx(sample.published_x)
    assert operational_fit.center_y == pytest.approx(sample.published_y)
    assert sample.nominal_center_reproduction_error_m < 1.0e-9

    # Per-frame truth is not an input to the center pipeline or model choice.
    truth_shifted = build_sample(
        stamp_ns=sample.stamp_ns,
        cluster_label=sample.cluster_label,
        x=sample.x,
        y=sample.y,
        target_x=999.0,
        target_y=-999.0,
        target_yaw=sample.target_yaw,
        published_x=sample.published_x,
        published_y=sample.published_y,
        selected_yaw=sample.selected_yaw,
        heading_source=0 if sample.original_source == "REF" else 1,
        observed_length_m=sample.observed_length_m,
        observed_width_m=sample.observed_width_m,
        online_reference_inliers=sample.online_reference_inliers,
        online_variance_inliers=sample.online_variance_inliers,
        nominal_length_m=4.8,
        nominal_width_m=2.0,
        variance_search_step_rad=math.radians(1.0),
    )
    assert truth_shifted.nominal_center_reproduction_error_m == pytest.approx(
        sample.nominal_center_reproduction_error_m
    )


def test_default_frozen_bias_matches_stage_b_runtime_config() -> None:
    configuration = yaml.safe_load(
        (ROOT / "config" / "laguna_vehicle_detection.yaml").read_text(
            encoding="utf-8"
        )
    )
    estimator = configuration["laguna_vehicle_detection"][
        "ros__parameters"
    ]["estimator"]
    model = DEFAULT_FROZEN_BIAS_MODEL

    assert estimator["soft_boundary_center_enabled"] is True
    assert estimator["offline_reference_bias_correction_enabled"] is True
    assert estimator["robust_size_gate_enabled"] is True
    assert estimator["robust_size_trim_fraction"] == 0.02
    assert estimator["robust_size_hard_cap_scale"] == 1.12
    assert model.minimum_range_m == estimator["center_bias_min_range_m"]
    assert model.maximum_range_m == estimator["center_bias_max_range_m"]
    assert model.radial.intercept == estimator["radial_bias_intercept_m"]
    assert model.radial.slope == estimator["radial_bias_slope"]
    assert (
        model.tangential.intercept
        == estimator["tangential_bias_intercept_m"]
    )
    assert model.tangential.slope == estimator["tangential_bias_slope"]
    assert estimator["strong_variance_bias_bypass_enabled"] is True
    assert (
        estimator["strong_variance_bias_bypass_minimum_point_count"]
        == 100
    )
    assert estimator[
        "strong_variance_bias_bypass_minimum_gap_ratio"
    ] == pytest.approx(0.05)
    assert estimator[
        "strong_variance_bias_bypass_minimum_observed_length_m"
    ] == pytest.approx(2.0)
    assert estimator[
        "strong_variance_bias_bypass_minimum_observed_width_m"
    ] == pytest.approx(1.0)


def test_strong_variance_bias_bypass_matches_production_predicate() -> None:
    assert strong_variance_bias_bypass_applies(
        heading_source=1,
        point_count=418,
        reference_inliers=241,
        variance_inliers=386,
        observed_length_m=4.88,
        observed_width_m=2.0,
    )
    assert not strong_variance_bias_bypass_applies(
        heading_source=0,
        point_count=418,
        reference_inliers=241,
        variance_inliers=386,
        observed_length_m=4.88,
        observed_width_m=2.0,
    )


def test_frozen_bias_model_rejects_invalid_domain_without_truth_input() -> None:
    with pytest.raises(ValueError, match="range domain"):
        frozen_bias_model(minimum_range_m=12.0, maximum_range_m=12.0)


def test_equation5_ties_select_ref_and_var_samples_remain_unresolved() -> None:
    ref_sample = make_sample(stamp_ns=1, heading_source=0)
    ref_sample = replace(
        ref_sample, variance_yaw=ref_sample.reference_yaw
    )
    var_sample = make_sample(stamp_ns=2, heading_source=1)
    variant = DimensionVariant("same_dimensions", 4.8, 2.0)
    result = analyze_variant([ref_sample, var_sample], variant)
    selection = result["ref_var_selection"]

    assert selection["reconstructible_nominal_ref_samples"] == 1
    assert selection["unresolved_nominal_var_samples"] == 1
    assert selection["recomputed_source_counts"]["REF"] == 1
    assert selection["recomputed_source_counts"]["VAR"] == 0
    assert selection["ties_selecting_ref"] == 1
    assert selection["ref_to_var"] == 0


def test_nominal_reproduction_fails_closed_on_wrong_online_center() -> None:
    sample = make_sample()
    tampered = replace(
        sample, nominal_center_reproduction_error_m=0.5
    )
    with pytest.raises(ValueError, match="does not reproduce"):
        analyze_samples(
            [tampered],
            [DimensionVariant("nominal", 4.8, 2.0)],
            nominal_length_m=4.8,
            nominal_width_m=2.0,
            maximum_reproduction_error_m=1.0e-4,
        )


@pytest.mark.parametrize(
    "temporal_contract",
    [LEGACY_TEMPORAL_CONTRACT, SCAN_END_TEMPORAL_CONTRACT],
)
def test_cli_requires_explicit_supported_temporal_contract(
    monkeypatch: pytest.MonkeyPatch, temporal_contract: str
) -> None:
    common = [
        "evaluate_stage_b_dimension_sensitivity.py",
        "--bag",
        "/tmp/result",
        "--evaluation",
        "/tmp/evaluation.json",
        "--result-manifest",
        "/tmp/manifest.json",
    ]
    monkeypatch.setattr(
        sys, "argv", [*common, "--temporal-contract", temporal_contract]
    )
    assert (
        dimension_sensitivity.parse_arguments().temporal_contract
        == temporal_contract
    )

    monkeypatch.setattr(sys, "argv", common)
    with pytest.raises(SystemExit):
        dimension_sensitivity.parse_arguments()


def test_scan_end_offset_is_parsed_but_frozen_reference_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    online = make_sample(stamp_ns=123_000_000_000)
    detection = Detection(
        x=online.published_x,
        y=online.published_y,
        yaw=online.selected_yaw,
        map_x=0.0,
        map_y=0.0,
        map_yaw=0.0,
        heading_source=0,
        cluster_label=online.cluster_label,
        point_count=len(online.x),
        reference_inliers=online.online_reference_inliers,
        variance_inliers=online.online_variance_inliers,
        observed_length=online.observed_length_m,
        observed_width=online.observed_width_m,
        measurement_time_offset_s=-0.075,
    )
    cloud = SimpleNamespace(
        x=online.x,
        y=online.y,
        label=np.full(len(online.x), online.cluster_label, dtype=np.int32),
    )
    observed_contracts: list[str] = []

    def fake_read_bag_inputs(
        _bag: Path, *, temporal_contract: str
    ) -> tuple[dict[int, object], dict[int, tuple[Detection, ...]]]:
        observed_contracts.append(temporal_contract)
        return (
            {online.stamp_ns: cloud},
            {online.stamp_ns: (detection,)},
        )

    monkeypatch.setattr(
        dimension_sensitivity, "_read_bag_inputs", fake_read_bag_inputs
    )
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "stamp_ns": online.stamp_ns,
                        "association": {
                            "matched": True,
                            "detection_index": 0,
                        },
                        # Deliberately differs from the offset-time target. The
                        # dimension audit must retain this frozen frame field.
                        "target": {
                            "x_m": 1234.0,
                            "y_m": -4321.0,
                            "yaw_rad": 0.25,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    samples, counts = dimension_sensitivity.load_samples(
        Path("/tmp/result"),
        evaluation_path,
        nominal_length_m=4.8,
        nominal_width_m=2.0,
        variance_search_step_rad=math.radians(1.0),
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
    )

    assert observed_contracts == [SCAN_END_TEMPORAL_CONTRACT]
    assert samples[0].stamp_ns == online.stamp_ns
    assert samples[0].target_x == 1234.0
    assert samples[0].target_y == -4321.0
    assert samples[0].target_yaw == pytest.approx(0.25)
    assert counts["measurement_time_offset_samples"] == 1
    assert counts["measurement_time_offset_minimum_s"] == pytest.approx(
        -0.075
    )
    assert counts["measurement_time_offset_maximum_s"] == pytest.approx(
        -0.075
    )
    assert "not reapplied" in counts["reference_time_semantics"]


def test_dimension_tool_delegates_schema_without_point_step_inference() -> None:
    source = (
        ROOT / "scripts" / "evaluate_stage_b_dimension_sensitivity.py"
    ).read_text(encoding="utf-8")
    reader_source = source.split("def _read_bag_inputs", maxsplit=1)[1].split(
        "def load_samples", maxsplit=1
    )[0]
    assert "detections_from_cloud(" in reader_source
    assert "message, temporal_contract" in reader_source
    assert ".point_step" not in reader_source
    assert "infer" not in reader_source.lower().replace("never inferred", "")
