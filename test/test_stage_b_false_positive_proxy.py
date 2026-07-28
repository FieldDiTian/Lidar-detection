from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_false_positive_proxy import (
    CLUSTER_TOPIC,
    DETECTION_TOPIC,
    EGO_ODOM_TOPIC,
    EXPECTED_EGO_CHILD_FRAME_ID,
    EXPECTED_FRAME_ID,
    EXPECTED_MAP_FRAME_ID,
    REFERENCE_TOPIC_TYPES,
    RESULT_TOPIC_TYPES,
    SOURCE_TRANSPONDER,
    TEAM_ODOMETRY_TOPICS,
    TRACKED_OBJECTS_TOPIC,
    TRANSPONDER_TOPIC,
    ClusterFrame,
    EgoObservation,
    Footprint,
    ProxyConfig,
    ReferenceCapture,
    ResultCapture,
    TrackedArrayObservation,
    TrackedObservation,
    TransponderObservation,
    audit_false_positive_proxy,
    argument_parser,
    classify_cluster,
    live_source_bindings,
    source_binding,
)
from evaluate_stage_a_opponent_proxy import Pose2, PoseSample
from evaluate_stage_b_pose import Detection, DetectionFrame


def detection(label: int, points: np.ndarray) -> Detection:
    center = np.mean(points, axis=0)
    return Detection(
        x=float(center[0]),
        y=float(center[1]),
        yaw=0.0,
        map_x=float(center[0]),
        map_y=float(center[1]),
        map_yaw=0.0,
        heading_source=0,
        cluster_label=label,
        point_count=int(points.shape[0]),
        reference_inliers=int(points.shape[0]),
        variance_inliers=int(points.shape[0]),
    )


def result_capture(
    frames: list[tuple[int, dict[int, np.ndarray]]],
) -> ResultCapture:
    detection_frames = []
    cluster_frames = []
    for stamp_ns, clusters in frames:
        normalized = {
            label: np.asarray(points, dtype=np.float64)
            for label, points in clusters.items()
        }
        detection_frames.append(
            DetectionFrame(
                stamp_ns,
                EXPECTED_FRAME_ID,
                tuple(
                    detection(label, points)
                    for label, points in normalized.items()
                ),
            )
        )
        cluster_frames.append(
            ClusterFrame(stamp_ns, EXPECTED_FRAME_ID, normalized)
        )
    return ResultCapture(
        tuple(detection_frames),
        tuple(cluster_frames),
        dict(RESULT_TOPIC_TYPES),
        {
            DETECTION_TOPIC: len(detection_frames),
            CLUSTER_TOPIC: len(cluster_frames),
        },
    )


def reference_capture(
    samples: list[tuple[int, Pose2, Pose2]],
) -> ReferenceCapture:
    transponders = tuple(
        TransponderObservation(stamp, 10, EXPECTED_MAP_FRAME_ID)
        for stamp, _, _ in samples
    )
    tracked = tuple(
        TrackedArrayObservation(
            stamp,
            (
                TrackedObservation(
                    stamp,
                    10,
                    SOURCE_TRANSPONDER,
                    EXPECTED_MAP_FRAME_ID,
                    target,
                ),
            ),
        )
        for stamp, target, _ in samples
    )
    ego = tuple(
        EgoObservation(
            PoseSample(stamp, pose),
            EXPECTED_MAP_FRAME_ID,
            EXPECTED_EGO_CHILD_FRAME_ID,
        )
        for stamp, _, pose in samples
    )
    counts = {topic: 0 for topic in REFERENCE_TOPIC_TYPES}
    counts.update(
        {
            TRANSPONDER_TOPIC: len(transponders),
            TRACKED_OBJECTS_TOPIC: len(tracked),
            EGO_ODOM_TOPIC: len(ego),
            TEAM_ODOMETRY_TOPICS[10]: len(samples),
        }
    )
    return ReferenceCapture(
        transponders,
        tracked,
        ego,
        dict(REFERENCE_TOPIC_TYPES),
        counts,
    )


def with_additional_transponder_car(
    reference: ReferenceCapture,
    stamp_ns: int,
    car_id: int,
    pose: Pose2,
) -> ReferenceCapture:
    transponder = TransponderObservation(
        stamp_ns, car_id, EXPECTED_MAP_FRAME_ID
    )
    tracked = TrackedArrayObservation(
        stamp_ns,
        (
            TrackedObservation(
                stamp_ns,
                car_id,
                SOURCE_TRANSPONDER,
                EXPECTED_MAP_FRAME_ID,
                pose,
            ),
        ),
    )
    counts = dict(reference.topic_counts)
    counts[TRANSPONDER_TOPIC] += 1
    counts[TRACKED_OBJECTS_TOPIC] += 1
    counts[TEAM_ODOMETRY_TOPICS[car_id]] += 1
    return replace(
        reference,
        transponders=(*reference.transponders, transponder),
        tracked_arrays=(*reference.tracked_arrays, tracked),
        topic_counts=counts,
    )


def good_inputs() -> tuple[ResultCapture, ReferenceCapture, ProxyConfig]:
    stamps = [1_000_000_000, 1_100_000_000, 1_200_000_000]
    result = result_capture(
        [
            (
                stamps[0],
                {
                    1: np.array([[9.5, -0.5], [10.5, 0.5]]),
                    2: np.array([[0.0, 0.0], [0.5, 0.2]]),
                    3: np.array([[12.5, 0.0], [13.5, 0.0]]),
                },
            ),
            (
                stamps[1],
                {
                    4: np.array([[9.0, 0.0], [9.5, 0.1]]),
                    5: np.array([[10.5, -0.1], [11.0, 0.0]]),
                },
            ),
            (
                stamps[2],
                {6: np.array([[20.0, 3.0], [20.5, 3.2]])},
            ),
        ]
    )
    reference = reference_capture(
        [(stamp, Pose2(10.0, 0.0, 0.0), Pose2(0.0, 0.0, 0.0))
         for stamp in stamps]
    )
    config = ProxyConfig(
        assume_single_opponent_no_other_on_track_obstacle=True,
        ego_rear_to_cg_x_m=0.0,
        target_reference_to_footprint_center_x_m=0.0,
        vehicle_length_m=4.0,
        vehicle_width_m=2.0,
        longitudinal_inflation_m=1.0,
        lateral_inflation_m=1.0,
        sensitivity_inflation_delta_m=0.5,
    )
    return result, reference, config


@pytest.fixture(scope="module")
def verified_sources() -> dict[str, dict[str, object]]:
    return live_source_bindings()


def audit_good(
    verified_sources: dict[str, dict[str, object]],
) -> dict[str, object]:
    result, reference, config = good_inputs()
    return audit_false_positive_proxy(
        result,
        reference,
        config,
        verified_sources,
        result_identity={"aggregate_sha256": "1" * 64},
        reference_identity={"aggregate_sha256": "2" * 64},
    )


def test_closed_world_partition_and_all_scan_denominator(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    report = audit_good(verified_sources)
    assert report["accepted"], report["failures"]
    nominal = report["nominal"]
    assert nominal["classification_counts"] == {
        "target_fragments": 3,
        "definite_false_positive": 2,
        "ambiguous": 1,
        "unresolved": 0,
        "unresolved_reference": 0,
        "total": 6,
    }
    assert nominal["target_detection"]["events"] == 2
    assert nominal["target_detection"]["oversegmentation_fragments"] == 1
    fp = nominal["false_positive_proxy"]
    assert fp["normalization_denominator_all_output_frames"] == 3
    assert fp["definite_detections_per_all_output_frame"] == pytest.approx(2 / 3)
    assert fp["scan_fraction_with_definite_false_positive"] == pytest.approx(2 / 3)
    assert set(report["sensitivity"]) == {
        "nominal",
        "tighter_inflation",
        "looser_inflation",
        "tracked_pose_as_center",
    }
    assert (
        report["reference_integrity"][
            "physical_scene_independently_verified"
        ]
        is False
    )
    assert report["does_not_establish_section_v_reproduction"] is True


def test_cli_defaults_do_not_apply_target_cg_offset_twice() -> None:
    arguments = argument_parser().parse_args(
        [
            "--stage-b-result-bag",
            "result",
            "--raw-reference-bag",
            "reference",
            "--result-manifest",
            "manifest.json",
            "--output",
            "report.json",
        ]
    )
    assert arguments.ego_rear_to_cg_x_m == pytest.approx(1.248)
    assert arguments.target_reference_to_footprint_center_x_m == pytest.approx(
        0.0
    )
    assert arguments.result_manifest == Path("manifest.json")
    assert (
        arguments.assume_single_opponent_no_other_on_track_obstacle is False
    )
    assert arguments.known_untracked_observation_vehicle_present is False


def test_open_world_default_and_known_tesla_mode_are_unresolved(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    result, reference, closed_world_config = good_inputs()
    default_report = audit_false_positive_proxy(
        result,
        reference,
        replace(
            closed_world_config,
            assume_single_opponent_no_other_on_track_obstacle=False,
        ),
        verified_sources,
    )
    assert default_report["accepted"], default_report["failures"]
    default_counts = default_report["nominal"]["classification_counts"]
    assert default_counts["definite_false_positive"] == 0
    assert default_counts["unresolved"] == 2
    assert (
        default_report["nominal"]["false_positive_proxy"][
            "semantic_false_positive_rate_available"
        ]
        is False
    )
    assert (
        default_report["nominal"]["false_positive_proxy"][
            "definite_detections_per_all_output_frame"
        ]
        is None
    )
    assert {
        item["unresolved_reason"]
        for frame in default_report["nominal"]["frames"]
        for item in frame["classifications"]
        if item["classification"] == "unresolved"
    } == {"scene_not_exhaustively_labeled"}

    known_vehicle_report = audit_false_positive_proxy(
        result,
        reference,
        replace(
            closed_world_config,
            assume_single_opponent_no_other_on_track_obstacle=False,
            known_untracked_observation_vehicle_present=True,
        ),
        verified_sources,
    )
    assert known_vehicle_report["accepted"], known_vehicle_report["failures"]
    assert (
        known_vehicle_report["configuration"]["unresolved_reason"]
        == "known_untracked_observation_vehicle_present"
    )
    assert (
        known_vehicle_report["nominal"]["classification_counts"]["unresolved"]
        == 2
    )


def test_closed_world_and_known_untracked_vehicle_are_mutually_exclusive(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    result, reference, config = good_inputs()
    with pytest.raises(ValueError, match="conflicts"):
        audit_false_positive_proxy(
            result,
            reference,
            replace(
                config,
                known_untracked_observation_vehicle_present=True,
            ),
            verified_sources,
        )


def test_convex_hull_intersection_is_ambiguous() -> None:
    footprint = Footprint("test", 4.0, 2.0, 0.0, 0.0, 0.0)
    target = Pose2(0.0, 0.0, 0.0)
    assert classify_cluster(
        np.array([[-1.0, -0.5], [1.0, 0.5]]),
        target,
        footprint,
        1.0e-9,
    )["classification"] == "target_fragment"
    assert classify_cluster(
        np.array([[-4.0, 0.0], [-3.0, 0.0]]),
        target,
        footprint,
        1.0e-9,
    )["classification"] == "definite_false_positive"
    assert classify_cluster(
        np.array([[-4.0, 0.0], [-3.0, 0.0]]),
        target,
        footprint,
        1.0e-9,
        "unresolved",
    )["classification"] == "unresolved"
    crossing = classify_cluster(
        np.array([[-3.0, 0.0], [3.0, 0.0]]),
        target,
        footprint,
        1.0e-9,
    )
    assert crossing["points_inside"] == 0
    assert crossing["convex_hull_intersects_footprint"] is True
    assert crossing["classification"] == "ambiguous"


def test_interpolation_is_side_gated(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    stamp = 1_050_000_000
    result = result_capture(
        [(stamp, {1: np.array([[10.4, 0.0], [10.6, 0.0]])})]
    )
    reference = reference_capture(
        [
            (
                1_000_000_000,
                Pose2(10.0, 0.0, 0.0),
                Pose2(0.0, 0.0, 0.0),
            ),
            (
                1_100_000_000,
                Pose2(11.0, 0.0, 0.0),
                Pose2(0.0, 0.0, 0.0),
            ),
        ]
    )
    config = ProxyConfig(
        assume_single_opponent_no_other_on_track_obstacle=True,
        ego_rear_to_cg_x_m=0.0,
        target_reference_to_footprint_center_x_m=0.0,
        target_maximum_side_gap_s=0.051,
        ego_maximum_side_gap_s=0.051,
    )
    accepted = audit_false_positive_proxy(
        result, reference, config, verified_sources
    )
    assert accepted["accepted"], accepted["failures"]
    rejected = audit_false_positive_proxy(
        result,
        reference,
        replace(
            config,
            target_maximum_side_gap_s=0.049,
            ego_maximum_side_gap_s=0.049,
        ),
        verified_sources,
    )
    assert not rejected["accepted"]
    assert "reference_resolution:target_side_gap" in rejected["failures"]

    open_world = audit_false_positive_proxy(
        result,
        reference,
        replace(
            config,
            assume_single_opponent_no_other_on_track_obstacle=False,
            known_untracked_observation_vehicle_present=True,
            target_maximum_side_gap_s=0.049,
            ego_maximum_side_gap_s=0.049,
        ),
        verified_sources,
    )
    assert open_world["accepted"], open_world["failures"]
    assert open_world["result_integrity"]["join_failure_counts"] == {}
    assert open_world["result_integrity"][
        "reference_resolution_failure_counts"
    ] == {"target_side_gap": 1}
    assert open_world["result_integrity"]["resolved_reference_frames"] == 0
    counts = open_world["nominal"]["classification_counts"]
    assert counts == {
        "target_fragments": 0,
        "definite_false_positive": 0,
        "ambiguous": 0,
        "unresolved": 0,
        "unresolved_reference": 1,
        "total": 1,
    }
    frame = open_world["nominal"]["frames"][0]
    assert frame["reference_resolved"] is False
    assert frame["reference_rejection_reason"] == "target_side_gap"
    assert frame["unresolved_reference_count"] == 1
    assert len(frame["classifications"]) == 1
    candidate = frame["classifications"][0]
    assert candidate["classification"] == "unresolved_reference"
    assert candidate["unresolved_reason"] == "reference_not_resolved"
    assert candidate["reference_rejection_reason"] == "target_side_gap"
    proxy = open_world["nominal"]["false_positive_proxy"]
    assert proxy["semantic_false_positive_rate_available"] is False
    assert proxy["definite_detection_count"] is None
    assert proxy["unresolved_reference_detection_count"] == 1


def test_both_planar_lever_arms_are_explicit_and_applied(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    stamp = 2_000_000_000
    result = result_capture(
        [(stamp, {1: np.array([[11.45, 0.0], [11.55, 0.0]])})]
    )
    reference = reference_capture(
        [(stamp, Pose2(10.0, 0.0, 0.0), Pose2(0.0, 0.0, 0.0))]
    )
    config = ProxyConfig(
        assume_single_opponent_no_other_on_track_obstacle=True,
        ego_rear_to_cg_x_m=1.0,
        target_reference_to_footprint_center_x_m=0.5,
        vehicle_length_m=0.4,
        vehicle_width_m=0.4,
        longitudinal_inflation_m=0.0,
        lateral_inflation_m=0.0,
        sensitivity_inflation_delta_m=0.05,
    )
    report = audit_false_positive_proxy(
        result, reference, config, verified_sources
    )
    assert report["accepted"], report["failures"]
    assert report["nominal"]["frames"][0]["target"]["x_m"] == pytest.approx(11.0)
    assert report["nominal"]["classification_counts"]["target_fragments"] == 1
    assert report["configuration"]["ego_rear_to_cg_x_m"] == 1.0
    assert (
        report["nominal"]["footprint"]["reference_to_center_x_m"]
        == 0.5
    )


def test_multiple_transponder_ids_are_allowed_but_conversion_is_one_to_one(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    result, reference, config = good_inputs()
    reference = with_additional_transponder_car(
        reference,
        1_150_000_000,
        8,
        Pose2(30.0, 2.0, 0.1),
    )
    report = audit_false_positive_proxy(
        result, reference, config, verified_sources
    )
    assert report["accepted"], report["failures"]
    integrity = report["reference_integrity"]
    assert integrity["transponder"]["car_id_counts"] == {"8": 1, "10": 3}
    assert integrity["transponder_tracked_one_to_one_match"] is True
    assert integrity["other_team_nonzero_counts"] == {"8": 1}

    first_extra = reference.tracked_arrays[-1]
    broken = replace(
        reference,
        tracked_arrays=(
            *reference.tracked_arrays[:-1],
            replace(
                first_extra,
                objects=(
                    replace(first_extra.objects[0], object_id=9),
                ),
            ),
        ),
    )
    rejected = audit_false_positive_proxy(
        result, broken, config, verified_sources
    )
    assert not rejected["accepted"]
    assert (
        "reference_transponder_tracked_one_to_one_mismatch"
        in rejected["failures"]
    )


@pytest.mark.parametrize(
    ("tamper", "failure"),
    [
        (
            lambda result, reference, config: (
                result,
                replace(
                    reference,
                    transponders=(
                        replace(reference.transponders[0], car_id=9),
                        *reference.transponders[1:],
                    ),
                ),
                config,
            ),
            "reference_transponder_tracked_one_to_one_mismatch",
        ),
        (
            lambda result, reference, config: (
                result,
                replace(
                    reference,
                    tracked_arrays=(
                        replace(
                            reference.tracked_arrays[0],
                            objects=(
                                replace(
                                    reference.tracked_arrays[0].objects[0],
                                    source=99,
                                ),
                            ),
                        ),
                        *reference.tracked_arrays[1:],
                    ),
                ),
                config,
            ),
            "reference_transponder_tracked_one_to_one_mismatch",
        ),
        (
            lambda result, reference, config: (
                result,
                replace(
                    reference,
                    ego_observations=(
                        replace(
                            reference.ego_observations[0],
                            frame_id="odom",
                        ),
                        *reference.ego_observations[1:],
                    ),
                ),
                config,
            ),
            "reference_ego_frame_contract_mismatch",
        ),
    ],
)
def test_reference_and_assumption_tampering_is_rejected(
    verified_sources: dict[str, dict[str, object]],
    tamper,
    failure: str,
) -> None:
    result, reference, config = good_inputs()
    result, reference, config = tamper(result, reference, config)
    report = audit_false_positive_proxy(
        result, reference, config, verified_sources
    )
    assert not report["accepted"]
    assert failure in report["failures"]


def test_exact_stamp_and_cluster_label_join_is_fail_closed(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    result, reference, config = good_inputs()
    first_cluster = result.cluster_frames[0]
    missing_label = replace(
        first_cluster,
        clusters_xy={
            label: points
            for label, points in first_cluster.clusters_xy.items()
            if label != 1
        },
    )
    broken = replace(
        result,
        cluster_frames=(missing_label, *result.cluster_frames[1:]),
    )
    report = audit_false_positive_proxy(
        broken, reference, config, verified_sources
    )
    assert not report["accepted"]
    assert "frame_join:missing_cluster_label" in report["failures"]
    assert "classification_partition_not_complete" in report["failures"]

    duplicate = replace(
        result,
        detection_frames=(
            result.detection_frames[0],
            replace(
                result.detection_frames[1],
                stamp_ns=result.detection_frames[0].stamp_ns,
            ),
            result.detection_frames[2],
        ),
    )
    report = audit_false_positive_proxy(
        duplicate, reference, config, verified_sources
    )
    assert not report["accepted"]
    assert "result_duplicate_detection_stamps" in report["failures"]
    assert "result_detection_cluster_stamp_mismatch" in report["failures"]


def test_forged_source_flags_cannot_override_fixed_sha(
    verified_sources: dict[str, dict[str, object]],
) -> None:
    result, reference, config = good_inputs()
    forged = copy.deepcopy(verified_sources)
    entry = forged["stage_b_pose_evaluator"]
    entry["sha256"] = "0" * 64
    entry["expected_sha256"] = "0" * 64
    entry["sha256_matches_expected"] = True
    entry["all_anchor_checks_passed"] = True
    report = audit_false_positive_proxy(result, reference, config, forged)
    assert not report["accepted"]
    assert "source_binding:stage_b_pose_evaluator" in report["failures"]
    check = report["source_binding"]["checks"]["stage_b_pose_evaluator"]
    assert check["sha256_matches_live_file"] is False
    assert check["sha256_matches_fixed_expected"] is False
    assert check["expected_sha256_matches_contract"] is False


def test_same_size_source_tamper_changes_sha_and_anchor(
    tmp_path: Path,
) -> None:
    path = tmp_path / "source.py"
    path.write_text("ANCHOR = True\n", encoding="utf-8")
    original = source_binding(path, {"contract": "ANCHOR"}, None)
    path.write_text("TAMPER = True\n", encoding="utf-8")
    tampered = source_binding(
        path,
        {"contract": "ANCHOR"},
        str(original["sha256"]),
    )
    assert tampered["size_bytes"] == original["size_bytes"]
    assert tampered["sha256"] != original["sha256"]
    assert tampered["sha256_matches_expected"] is False
    assert tampered["all_anchor_checks_passed"] is False
