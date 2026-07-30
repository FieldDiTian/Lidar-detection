from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_stage_a_opponent_proxy import Pose2, PoseSample
import evaluate_stage_b_pose as stage_b
from evaluate_stage_b_pose import (
    DETECTION_TOPIC,
    DIAGNOSTIC_TOPIC,
    LATENCY_TOPIC,
    SEGMENTATION_DIAGNOSTIC_TOPIC,
    TOTAL_LATENCY_TOPIC,
    Detection,
    DetectionFrame,
    Thresholds,
    evaluate,
    interpolate_with_side_gate,
    read_detection_bag,
    ros_uint8,
    target_cg_in_base,
    vehicle_intersects_union_fov,
    wilson_interval,
)


def make_detection(
    *,
    x: float = 11.248,
    y: float = 0.0,
    yaw_deg: float = 0.0,
    map_x: float = 10.0,
    map_y: float = 0.0,
    map_yaw_deg: float = 0.0,
    cluster_label: int = 1,
    measurement_time_offset_s: float = 0.0,
) -> Detection:
    return Detection(
        x=x,
        y=y,
        yaw=math.radians(yaw_deg),
        map_x=map_x,
        map_y=map_y,
        map_yaw=math.radians(map_yaw_deg),
        heading_source=0,
        cluster_label=cluster_label,
        point_count=100,
        reference_inliers=100,
        variance_inliers=100,
        measurement_time_offset_s=measurement_time_offset_s,
    )


def make_detection_cloud(
    temporal_contract: str,
    *,
    measurement_time_offset_s: float = 0.0,
) -> SimpleNamespace:
    scan_end = (
        temporal_contract == stage_b.SCAN_END_TEMPORAL_CONTRACT
    )
    expected_fields = (
        stage_b._SCAN_END_DETECTION_FIELDS
        if scan_end
        else stage_b._LEGACY_DETECTION_FIELDS
    )
    point_step = 84 if scan_end else 80
    data = bytearray(point_step)
    for name, offset, datatype, _ in expected_fields:
        if datatype == 7:
            value = (
                measurement_time_offset_s
                if name == "measurement_time_offset_s"
                else 0.0
            )
            struct.pack_into("<f", data, offset, value)
        elif datatype == 6:
            struct.pack_into("<I", data, offset, 0)
        elif datatype == 5:
            struct.pack_into("<i", data, offset, 0)
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=1, nanosec=0),
            frame_id="base_link",
        ),
        fields=[
            SimpleNamespace(
                name=name,
                offset=offset,
                datatype=datatype,
                count=count,
            )
            for name, offset, datatype, count in expected_fields
        ],
        height=1,
        width=1,
        is_bigendian=False,
        point_step=point_step,
        row_step=point_step,
        data=data,
        is_dense=True,
    )


def evaluate_frames(
    frames: list[DetectionFrame],
    target_samples: list[PoseSample],
    ego_samples: list[PoseSample],
    *,
    diagnostics: list[dict[str, object]] | None = None,
    temporal_contract: str = stage_b.LEGACY_TEMPORAL_CONTRACT,
    thresholds: Thresholds | None = None,
) -> dict[str, object]:
    segmentation_diagnostics = (
        [
            {
                "values": {
                    "motion_compensation_reference_time": "scan_end",
                    "processed_sets": str(len(frames)),
                    "processing_errors": "0",
                    "processing_queue_drops": "0",
                    "sync_drops_total": "0",
                }
            }
        ]
        if temporal_contract == stage_b.SCAN_END_TEMPORAL_CONTRACT
        else []
    )
    return evaluate(
        frames,
        target_samples,
        ego_samples,
        [1.0] * len(frames),
        diagnostics or [],
        thresholds or Thresholds(),
        1.248,
        4.8666334,
        2.0241857,
        segmentation_diagnostics,
        (),
        temporal_contract,
    )


def test_target_cg_is_expressed_from_ego_rear_axle() -> None:
    target = target_cg_in_base(
        Pose2(100.0, 50.0, math.pi / 2.0),
        Pose2(90.0, 60.0, math.pi / 2.0),
        1.248,
    )
    assert math.isclose(target.x, 11.248, abs_tol=1.0e-12)
    assert math.isclose(target.y, 10.0, abs_tol=1.0e-12)
    assert math.isclose(target.yaw, 0.0, abs_tol=1.0e-12)


def test_interpolation_gates_each_side_and_uses_shortest_yaw() -> None:
    samples = [
        PoseSample(0, Pose2(0.0, 0.0, math.radians(179.0))),
        PoseSample(100_000_000, Pose2(10.0, 0.0, math.radians(-179.0))),
    ]
    result = interpolate_with_side_gate(samples, 50_000_000, 0.05)
    assert result.pose is not None
    assert math.isclose(result.pose.x, 5.0)
    assert math.isclose(abs(result.pose.yaw), math.pi, abs_tol=1.0e-12)

    rejected = interpolate_with_side_gate(samples, 50_000_000, 0.049)
    assert rejected.pose is None
    assert rejected.reason == "side_gap"


def test_evaluation_prepares_each_pose_series_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original = stage_b._deduplicate

    def counted(samples):
        nonlocal calls
        calls += 1
        return original(samples)

    monkeypatch.setattr(stage_b, "_deduplicate", counted)
    stamps = [1_000_000_000, 1_100_000_000]
    frames = [
        DetectionFrame(
            stamp_ns=stamp,
            frame_id="base_link",
            detections=(make_detection(cluster_label=index),),
        )
        for index, stamp in enumerate(stamps)
    ]
    target_samples = [
        PoseSample(stamp, Pose2(10.0, 0.0, 0.0)) for stamp in stamps
    ]
    ego_samples = [
        PoseSample(stamp, Pose2(0.0, 0.0, 0.0)) for stamp in stamps
    ]
    evaluate_frames(frames, target_samples, ego_samples)
    assert calls == 2


def test_union_fov_exposes_the_laguna_rear_gap() -> None:
    assert vehicle_intersects_union_fov(
        Pose2(50.0, 0.0, 0.0), 4.8666334, 2.0241857, 100.0
    )
    assert not vehicle_intersects_union_fov(
        Pose2(-80.0, 0.0, 0.0), 4.8666334, 2.0241857, 100.0
    )


def test_wilson_interval_is_not_zero_width_for_zero_events() -> None:
    lower, upper = wilson_interval(0, 94)
    assert lower == 0.0
    assert 0.038 < upper < 0.040


def test_ros_uint8_accepts_jazzy_byte_and_integer_representations() -> None:
    assert ros_uint8(b"\x00") == 0
    assert ros_uint8(bytearray(b"\x02")) == 2
    assert ros_uint8(1) == 1
    with pytest.raises(RuntimeError):
        ros_uint8(b"\x00\x01")


def test_detection_cloud_temporal_contracts_are_exact_and_fail_closed(
) -> None:
    legacy = stage_b.detections_from_cloud(
        make_detection_cloud(stage_b.LEGACY_TEMPORAL_CONTRACT),
        stage_b.LEGACY_TEMPORAL_CONTRACT,
    )
    assert legacy[0].measurement_time_offset_s == 0.0

    scan_end_cloud = make_detection_cloud(
        stage_b.SCAN_END_TEMPORAL_CONTRACT,
        measurement_time_offset_s=-0.075,
    )
    scan_end = stage_b.detections_from_cloud(
        scan_end_cloud,
        stage_b.SCAN_END_TEMPORAL_CONTRACT,
    )
    assert scan_end[0].measurement_time_offset_s == pytest.approx(-0.075)

    with pytest.raises(RuntimeError, match="fields differ"):
        stage_b.detections_from_cloud(
            scan_end_cloud,
            stage_b.LEGACY_TEMPORAL_CONTRACT,
        )

    future = make_detection_cloud(
        stage_b.SCAN_END_TEMPORAL_CONTRACT,
        measurement_time_offset_s=0.001,
    )
    with pytest.raises(RuntimeError, match="future"):
        stage_b.detections_from_cloud(
            future,
            stage_b.SCAN_END_TEMPORAL_CONTRACT,
        )

    too_old = make_detection_cloud(
        stage_b.SCAN_END_TEMPORAL_CONTRACT,
        measurement_time_offset_s=-0.121,
    )
    with pytest.raises(RuntimeError, match="maximum past"):
        stage_b.detections_from_cloud(
            too_old,
            stage_b.SCAN_END_TEMPORAL_CONTRACT,
        )

    wrong_offset = make_detection_cloud(
        stage_b.SCAN_END_TEMPORAL_CONTRACT
    )
    wrong_offset.fields[-1].offset = 76
    with pytest.raises(RuntimeError, match="fields differ"):
        stage_b.detections_from_cloud(
            wrong_offset,
            stage_b.SCAN_END_TEMPORAL_CONTRACT,
        )


def test_detection_bag_allows_missing_segmentation_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stamp = SimpleNamespace(sec=1, nanosec=0)
    cloud = SimpleNamespace(
        header=SimpleNamespace(stamp=stamp, frame_id="base_link")
    )
    records = [
        (DETECTION_TOPIC, cloud, 1_000_000_000),
        (LATENCY_TOPIC, SimpleNamespace(data=1.0), 1_000_000_001),
        (TOTAL_LATENCY_TOPIC, SimpleNamespace(data=2.0), 1_000_000_002),
    ]

    class FakeReader:
        def __init__(self) -> None:
            self.records = list(records)
            self.filtered_topics: list[str] = []

        def set_filter(self, storage_filter: object) -> None:
            self.filtered_topics = list(storage_filter.topics)

        def has_next(self) -> bool:
            return bool(self.records)

        def read_next(self) -> tuple[str, object, int]:
            return self.records.pop(0)

    reader = FakeReader()
    topic_types = {
        DETECTION_TOPIC: "sensor_msgs/msg/PointCloud2",
        DIAGNOSTIC_TOPIC: "diagnostic_msgs/msg/DiagnosticArray",
        LATENCY_TOPIC: "std_msgs/msg/Float64",
        TOTAL_LATENCY_TOPIC: "std_msgs/msg/Float64",
    }
    monkeypatch.setattr(
        stage_b,
        "_open_reader",
        lambda _: (
            reader,
            topic_types,
            lambda message, _: message,
            lambda _: object,
        ),
    )
    monkeypatch.setattr(
        stage_b,
        "_ros_imports",
        lambda: (
            SimpleNamespace(
                StorageFilter=lambda topics: SimpleNamespace(topics=topics)
            ),
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        stage_b, "detections_from_cloud", lambda _cloud, _contract: ()
    )

    frames, latency, total_latency, diagnostics, segmentation = (
        read_detection_bag(tmp_path / "without_segmentation_diagnostics.mcap")
    )

    assert len(frames) == 1
    assert latency == [1.0]
    assert total_latency == [2.0]
    assert diagnostics == []
    assert segmentation == []
    assert SEGMENTATION_DIAGNOSTIC_TOPIC not in reader.filtered_topics


def test_target_family_absorbs_fragments_before_excluded_proxy() -> None:
    stamp = 1_000_000_000
    frame = DetectionFrame(
        stamp_ns=stamp,
        frame_id="base_link",
        detections=(
            make_detection(x=11.248, cluster_label=1),
            make_detection(x=12.0, cluster_label=2),
            make_detection(x=13.0, cluster_label=3),
            make_detection(x=30.0, map_x=30.0, cluster_label=4),
        ),
    )
    report = evaluate_frames(
        [frame],
        [PoseSample(stamp, Pose2(10.0, 0.0, 0.0))],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0))],
    )

    assert report["association"]["matched"] == 1
    assert report["target_family"]["hypotheses"] == 3
    assert report["target_family"]["fragmentation_proxy_count"] == 2
    assert report["target_family"]["scans_with_multiple_hypotheses"] == 1
    assert report["id10_excluded_candidate_proxy"]["detections"] == 1
    assert report["unmatched_detection_proxy"]["detections"] == 1
    assert report["frames"][0]["association"]["detection_index"] == 0
    assert (
        report["signed_x_bins_m"]["[30,40)"]["id10_excluded_candidates"]
        == 1
    )


def test_zero_detection_scan_is_an_all_scan_and_figure11_miss() -> None:
    stamp = 1_000_000_000
    report = evaluate_frames(
        [DetectionFrame(stamp, "base_link", ())],
        [PoseSample(stamp, Pose2(10.0, 0.0, 0.0))],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0))],
    )

    assert report["scan_sets"]["S_all"]["scans"] == 1
    assert report["scan_sets"]["S_ref"]["scans"] == 1
    assert report["association"]["matched"] == 0
    assert report["signed_x_bins_m"]["[10,20)"]["reference_resolved"] == 1
    assert report["signed_x_bins_m"]["[10,20)"]["matched"] == 0
    assert report["signed_x_bins_m"]["[10,20)"]["recall"] == 0.0


def test_scan_end_pose_uses_measurement_target_in_header_ego_frame() -> None:
    measurement_stamp = 900_000_000
    header_stamp = 1_000_000_000
    frame = DetectionFrame(
        stamp_ns=header_stamp,
        frame_id="base_link",
        detections=(
            make_detection(
                # target(t_meas)=10, ego(t_header)=5, plus rear->CG 1.248
                x=6.248,
                map_x=10.0,
                measurement_time_offset_s=-0.1,
            ),
        ),
    )
    report = evaluate_frames(
        [frame],
        [
            PoseSample(measurement_stamp, Pose2(10.0, 0.0, 0.0)),
            PoseSample(header_stamp, Pose2(11.0, 0.0, 0.0)),
        ],
        [
            PoseSample(measurement_stamp, Pose2(4.0, 0.0, 0.0)),
            PoseSample(header_stamp, Pose2(5.0, 0.0, 0.0)),
        ],
        temporal_contract=stage_b.SCAN_END_TEMPORAL_CONTRACT,
    )

    frame_report = report["frames"][0]
    assert frame_report["target"] == frame_report["target_at_header"]
    assert frame_report["target_at_header"]["stamp_ns"] == header_stamp
    assert frame_report["target_at_header"]["map_x_m"] == 11.0
    assert frame_report["target_at_header"]["x_m"] == pytest.approx(7.248)
    reference = frame_report["detection_references"][0]
    assert reference["measurement_stamp_ns"] == measurement_stamp
    assert reference["target_at_measurement"]["map_x_m"] == 10.0
    assert reference["target_at_measurement"]["x_m"] == pytest.approx(6.248)
    association = frame_report["association"]
    assert association["measurement_stamp_ns"] == measurement_stamp
    assert association["position_error_m"] == pytest.approx(0.0)
    assert association["map_position_error_m"] == pytest.approx(0.0)
    assert report["temporal_contract"]["name"] == (
        stage_b.SCAN_END_TEMPORAL_CONTRACT
    )


def test_scan_end_measurement_target_has_independent_sparse_gate() -> None:
    header_stamp = 1_000_000_000
    measurement_stamp = 900_000_000
    frame = DetectionFrame(
        stamp_ns=header_stamp,
        frame_id="base_link",
        detections=(
            make_detection(
                measurement_time_offset_s=-0.1,
            ),
        ),
    )
    report = evaluate_frames(
        [frame],
        [
            PoseSample(590_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(950_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(1_050_000_000, Pose2(10.0, 0.0, 0.0)),
        ],
        [PoseSample(header_stamp, Pose2(0.0, 0.0, 0.0))],
        temporal_contract=stage_b.SCAN_END_TEMPORAL_CONTRACT,
    )

    assert report["scan_sets"]["S_ref"]["scans"] == 1
    temporal = report["temporal_contract"]
    assert temporal["target_header_max_side_gap_s"] == 0.25
    assert temporal["measurement_target_max_side_gap_s"] == 0.4
    interpolation = temporal["measurement_target_interpolation"]
    assert interpolation["samples"] == 1
    assert interpolation["maximum_observed_side_gap_s"] == pytest.approx(
        0.31
    )
    assert interpolation["extended_gate_usage_count"] == 1
    reference = report["frames"][0]["detection_references"][0]
    assert reference["measurement_stamp_ns"] == measurement_stamp
    assert reference["target_interpolation"] == {
        "before_gap_s": pytest.approx(0.31),
        "after_gap_s": pytest.approx(0.05),
        "maximum_side_gap_s": 0.4,
        "used_measurement_time_extended_gate": True,
    }


def test_scan_end_header_gate_remains_strictly_independent() -> None:
    header_stamp = 1_000_000_000
    report = evaluate_frames(
        [DetectionFrame(header_stamp, "base_link", ())],
        [
            PoseSample(700_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(1_300_000_000, Pose2(10.0, 0.0, 0.0)),
        ],
        [PoseSample(header_stamp, Pose2(0.0, 0.0, 0.0))],
        temporal_contract=stage_b.SCAN_END_TEMPORAL_CONTRACT,
    )

    assert report["scan_sets"]["S_ref"]["scans"] == 0
    assert report["eligibility"]["rejection_counts"] == {
        "target_side_gap": 1
    }
    assert report["temporal_contract"]["target_header_max_side_gap_s"] == 0.25


def test_scan_end_measurement_target_fails_closed_beyond_sparse_gate() -> None:
    header_stamp = 1_000_000_000
    frame = DetectionFrame(
        stamp_ns=header_stamp,
        frame_id="base_link",
        detections=(
            make_detection(
                measurement_time_offset_s=-0.1,
            ),
        ),
    )
    with pytest.raises(
        RuntimeError,
        match=(
            r"measurement-time id=10 reference interpolation failed.*"
            r"before_gap_s=0.51.*maximum_side_gap_s=0.4"
        ),
    ):
        evaluate_frames(
            [frame],
            [
                PoseSample(390_000_000, Pose2(10.0, 0.0, 0.0)),
                PoseSample(950_000_000, Pose2(10.0, 0.0, 0.0)),
                PoseSample(1_050_000_000, Pose2(10.0, 0.0, 0.0)),
            ],
            [PoseSample(header_stamp, Pose2(0.0, 0.0, 0.0))],
            temporal_contract=stage_b.SCAN_END_TEMPORAL_CONTRACT,
        )


def test_legacy_evaluation_ignores_measurement_target_gate() -> None:
    header_stamp = 1_000_000_000
    report = evaluate_frames(
        [
            DetectionFrame(
                header_stamp,
                "base_link",
                (make_detection(measurement_time_offset_s=-0.1),),
            )
        ],
        [
            PoseSample(900_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(1_100_000_000, Pose2(10.0, 0.0, 0.0)),
        ],
        [PoseSample(header_stamp, Pose2(0.0, 0.0, 0.0))],
        thresholds=Thresholds(measurement_target_max_side_gap_s=1.0e-6),
    )

    assert report["scan_sets"]["S_ref"]["scans"] == 1
    assert report["association"]["matched"] == 1
    assert (
        report["temporal_contract"]["measurement_target_max_side_gap_s"]
        is None
    )
    assert report["temporal_contract"]["measurement_target_interpolation"][
        "samples"
    ] == 0
    reference = report["frames"][0]["detection_references"][0]
    assert reference["measurement_time_offset_s"] == 0.0
    assert reference["target_interpolation"]["maximum_side_gap_s"] == 0.25
    assert not reference["target_interpolation"][
        "used_measurement_time_extended_gate"
    ]


def test_scan_end_evaluation_requires_matching_stage_a_diagnostic() -> None:
    stamp = 1_000_000_000
    with pytest.raises(
        RuntimeError,
        match="requires Stage A diagnostics",
    ):
        evaluate(
            [
                DetectionFrame(
                    stamp,
                    "base_link",
                    (
                        make_detection(
                            measurement_time_offset_s=-0.05
                        ),
                    ),
                )
            ],
            [
                PoseSample(stamp - 50_000_000, Pose2(10.0, 0.0, 0.0)),
                PoseSample(stamp, Pose2(10.0, 0.0, 0.0)),
            ],
            [
                PoseSample(stamp - 50_000_000, Pose2(0.0, 0.0, 0.0)),
                PoseSample(stamp, Pose2(0.0, 0.0, 0.0)),
            ],
            [1.0],
            [],
            Thresholds(),
            1.248,
            4.8666334,
            2.0241857,
            temporal_contract=stage_b.SCAN_END_TEMPORAL_CONTRACT,
        )


def test_reference_gap_is_unresolved_and_proxy_uses_all_scan_denominator(
) -> None:
    first_stamp = 1_000_000_000
    second_stamp = 2_000_000_000
    frames = [
        DetectionFrame(
            first_stamp,
            "base_link",
            (
                make_detection(cluster_label=1),
                make_detection(x=30.0, map_x=30.0, cluster_label=2),
            ),
        ),
        DetectionFrame(
            second_stamp,
            "base_link",
            (make_detection(x=40.0, map_x=40.0, cluster_label=3),),
        ),
    ]
    report = evaluate_frames(
        frames,
        [PoseSample(first_stamp, Pose2(10.0, 0.0, 0.0))],
        [
            PoseSample(first_stamp, Pose2(0.0, 0.0, 0.0)),
            PoseSample(second_stamp, Pose2(0.0, 0.0, 0.0)),
        ],
    )

    assert report["scan_sets"]["S_all"]["scans"] == 2
    assert report["scan_sets"]["S_ref"]["scans"] == 1
    assert report["id10_excluded_candidate_proxy"]["detections"] == 1
    assert (
        report["id10_excluded_candidate_proxy"]["detections_per_all_scan"]
        == 0.5
    )
    assert report["unresolved_candidates"]["frames"] == 1
    assert report["unresolved_candidates"]["detections"] == 1
    assert report["unresolved_candidates"]["detections_per_all_scan"] == 0.5
    assert report["frames"][1]["rejection_reason"] == "target_unbracketed"


def test_outside_fov_reference_scan_remains_in_figure11_denominator() -> None:
    stamp = 1_000_000_000
    # target_cg_in_base adds 1.248 m, so -81.248 map X gives -80 m base X.
    report = evaluate_frames(
        [DetectionFrame(stamp, "base_link", ())],
        [PoseSample(stamp, Pose2(-81.248, 0.0, 0.0))],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0))],
    )

    assert report["scan_sets"]["S_ref"]["scans"] == 1
    assert report["scan_sets"]["S_geom"]["scans"] == 0
    figure11_bin = report["signed_x_bins_m"]["[-80,-70)"]
    assert figure11_bin["reference_resolved"] == 1
    assert figure11_bin["matched"] == 0
    assert figure11_bin["recall"] == 0.0
    assert figure11_bin["geometric_eligible"] == 0


def test_directed_179_degree_error_is_not_hidden_by_axial_metric() -> None:
    stamp = 1_000_000_000
    report = evaluate_frames(
        [
            DetectionFrame(
                stamp,
                "base_link",
                (
                    make_detection(
                        yaw_deg=179.0,
                        map_yaw_deg=179.0,
                        cluster_label=1,
                    ),
                ),
            )
        ],
        [PoseSample(stamp, Pose2(10.0, 0.0, 0.0))],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0))],
    )

    assert math.isclose(
        report["pose"]["directed_signed_yaw_error_deg"]["median"],
        179.0,
    )
    assert math.isclose(
        report["pose"]["axial_yaw_error_deg"]["median"],
        1.0,
        abs_tol=1.0e-12,
    )
    assert report["pose"]["directed_yaw_flip_rate"] == 1.0
    assert math.isclose(
        report["figure_12"]["map"]["directed_signed_psi_error_deg"][
            "median"
        ],
        179.0,
    )


def test_runtime_completeness_detects_missing_output_frame() -> None:
    stamps = [1_000_000_000, 1_100_000_000]
    frames = [
        DetectionFrame(
            stamp,
            "base_link",
            (make_detection(cluster_label=index),),
        )
        for index, stamp in enumerate(stamps)
    ]
    values = {
        "input_clouds": "2",
        "output_frames": "1",
        "processed_frames": "2",
        "no_pose_frames": "0",
        "no_track_frames": "0",
        "stale_track_frames": "0",
        "ego_outside_track_frames": "0",
        "frame_errors": "0",
        "processing_errors": "0",
        "odometry_wait_timeouts": "0",
        "pending_cloud_overflows": "0",
        "pending_cloud_depth": "0",
        "ros_time_epoch_resets": "0",
        "pending_clouds_discarded_on_epoch_reset": "0",
        "pending_clouds_finalized_on_epoch_reset": "0",
    }
    diagnostics = [
        {"values": values},
        {"values": values},
    ]
    report = evaluate_frames(
        frames,
        [PoseSample(stamp, Pose2(10.0, 0.0, 0.0)) for stamp in stamps],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0)) for stamp in stamps],
        diagnostics=diagnostics,
    )

    completeness = report["acceptance"]["checks"][
        "stage_b_output_completeness"
    ]
    assert not completeness["passed"]
    assert "stage_b_output_completeness" in report["acceptance"]["failures"]


def test_ascending_replay_requires_zero_final_epoch_and_pending_state() -> None:
    stamps = [1_000_000_000, 1_100_000_000]
    frames = [
        DetectionFrame(
            stamp,
            "base_link",
            (make_detection(cluster_label=index),),
        )
        for index, stamp in enumerate(stamps)
    ]

    def values(count: int) -> dict[str, str]:
        result = {
            "input_clouds": str(count),
            "output_frames": str(count),
            "processed_frames": str(count),
            "no_pose_frames": "0",
            "no_track_frames": "0",
            "stale_track_frames": "0",
            "ego_outside_track_frames": "0",
            "frame_errors": "0",
            "processing_errors": "0",
            "odometry_wait_timeouts": "0",
            "pending_cloud_overflows": "0",
            "pending_cloud_depth": "0",
            "ros_time_epoch_resets": "0",
            "pending_clouds_discarded_on_epoch_reset": "0",
            "pending_clouds_finalized_on_epoch_reset": "0",
        }
        return result

    first = values(1)
    final = values(2)
    final.update(
        {
            "pending_cloud_depth": "1",
            "ros_time_epoch_resets": "1",
            "pending_clouds_discarded_on_epoch_reset": "1",
            "pending_clouds_finalized_on_epoch_reset": "1",
        }
    )
    report = evaluate_frames(
        frames,
        [PoseSample(stamp, Pose2(10.0, 0.0, 0.0)) for stamp in stamps],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0)) for stamp in stamps],
        diagnostics=[{"values": first}, {"values": final}],
    )

    for name in (
        "stage_b_pending_cloud_depth",
        "stage_b_ros_time_epoch_resets",
        "stage_b_pending_clouds_discarded_on_epoch_reset",
        "stage_b_pending_clouds_finalized_on_epoch_reset",
    ):
        assert not report["acceptance"]["checks"][name]["passed"]
        assert name in report["acceptance"]["failures"]
    runtime = report["diagnostics"]["runtime_audit"]
    assert runtime["pending_cloud_depth"] == 1
    assert runtime["ros_time_epoch_resets"] == 1
    assert runtime["pending_clouds_discarded_on_epoch_reset"] == 1
    assert runtime["pending_clouds_finalized_on_epoch_reset"] == 1


def test_runtime_counter_decrease_fails_monotonicity_gate() -> None:
    stamps = [1_000_000_000, 1_100_000_000]
    frames = [
        DetectionFrame(
            stamp,
            "base_link",
            (make_detection(cluster_label=index),),
        )
        for index, stamp in enumerate(stamps)
    ]

    def values(count: int, resets: int) -> dict[str, str]:
        return {
            "input_clouds": str(count),
            "output_frames": str(count),
            "processed_frames": str(count),
            "no_pose_frames": "0",
            "no_track_frames": "0",
            "stale_track_frames": "0",
            "ego_outside_track_frames": "0",
            "frame_errors": "0",
            "processing_errors": "0",
            "odometry_wait_timeouts": "0",
            "pending_cloud_overflows": "0",
            "pending_cloud_depth": "0",
            "ros_time_epoch_resets": str(resets),
            "pending_clouds_discarded_on_epoch_reset": "0",
            "pending_clouds_finalized_on_epoch_reset": "0",
        }

    report = evaluate_frames(
        frames,
        [PoseSample(stamp, Pose2(10.0, 0.0, 0.0)) for stamp in stamps],
        [PoseSample(stamp, Pose2(0.0, 0.0, 0.0)) for stamp in stamps],
        diagnostics=[
            {"values": values(1, 1)},
            {"values": values(2, 0)},
        ],
    )

    monotonic = report["acceptance"]["checks"][
        "stage_b_runtime_counters_monotonic"
    ]
    assert not monotonic["passed"]
    assert (
            report["diagnostics"]["runtime_audit"]["counter_monotonic"][
            "ros_time_epoch_resets"
        ]
        is False
    )


def test_excluded_proxy_is_not_a_semantic_acceptance_gate() -> None:
    frames = []
    target_samples = []
    ego_samples = []
    for index in range(60):
        stamp = 1_000_000_000 + index * 100_000_000
        target_samples.append(PoseSample(stamp, Pose2(10.0, 0.0, 0.0)))
        ego_samples.append(PoseSample(stamp, Pose2(0.0, 0.0, 0.0)))
        frames.append(
            DetectionFrame(
                stamp,
                "base_link",
                (
                    make_detection(cluster_label=2 * index),
                    make_detection(
                        x=30.0,
                        map_x=30.0,
                        cluster_label=2 * index + 1,
                    ),
                ),
            )
        )

    report = evaluate_frames(frames, target_samples, ego_samples)

    assert report["accepted"]
    assert report["id10_excluded_candidate_proxy"]["detections"] == 60
    assert not report["id10_excluded_candidate_proxy"]["acceptance_gated"]
    assert not any(
        "unmatched" in failure or "excluded" in failure
        for failure in report["acceptance"]["failures"]
    )


def test_synthetic_2d_pose_evaluation_passes_frozen_engineering_gates(
) -> None:
    frames = []
    target_samples = []
    ego_samples = []
    for index in range(60):
        stamp = 1_000_000_000 + index * 100_000_000
        ego = Pose2(0.0, 0.0, 0.0)
        target = Pose2(10.0, 0.0, 0.0)
        ego_samples.append(PoseSample(stamp, ego))
        target_samples.append(PoseSample(stamp, target))
        frames.append(
            DetectionFrame(
                stamp_ns=stamp,
                frame_id="base_link",
                detections=(
                    Detection(
                        x=11.248,
                        y=0.0,
                        yaw=0.0,
                        map_x=10.0,
                        map_y=0.0,
                        map_yaw=0.0,
                        heading_source=0,
                        cluster_label=index,
                        point_count=100,
                        reference_inliers=100,
                        variance_inliers=100,
                    ),
                ),
            )
        )

    report = evaluate(
        frames,
        target_samples,
        ego_samples,
        [1.0] * len(frames),
        [],
        Thresholds(),
        1.248,
        4.8666334,
        2.0241857,
    )
    assert report["accepted"]
    assert report["association"]["recall"] == 1.0
    assert report["pose"]["position_error_m"]["maximum"] == 0.0
    assert report["pose_map_frame"]["position_error_m"]["maximum"] == 0.0
    assert report["unmatched_detection_proxy"]["detections"] == 0
