from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_stage_b_dimension_sensitivity import (
    DimensionVariant,
    _population_variance,
    analyze_samples,
    analyze_variant,
    build_sample,
    default_variants,
    place_fixed_rectangle,
    variance_vehicle_yaw,
)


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
    selected_fit = (
        nominal_fit if heading_source == 0 else variance_fit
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
        stamp_ns=2, observed_length_m=5.0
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
        < 1.0e-9
    )
    assert report["nominal_online_reproduction"][
        "maximum_center_error_m"
    ] < 1.0e-9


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
