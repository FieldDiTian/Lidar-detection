from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_replay_time import (
    CLOCK_TOPIC,
    CLUSTER_INPUT_TOPIC,
    DETECTIONS_TOPIC,
    LATENCY_TOPIC,
    MAP_POSES_TOPIC,
    MARKERS_TOPIC,
    RECOGNIZED_TOPIC_TYPES,
    STAGE_A_DIAGNOSTICS_TOPIC,
    STAGE_A_HARDWARE_ID,
    STAGE_A_STATUS_NAME,
    STAGE_B_DIAGNOSTICS_TOPIC,
    STAGE_B_HARDWARE_ID,
    STAGE_B_OUTPUT_SEQUENCE,
    STAGE_B_STATUS_NAME,
    TOTAL_LATENCY_TOPIC,
    ClockSample,
    DiagnosticSample,
    HeaderSample,
    MarkerArraySample,
    PoseArraySample,
    ReplayCapture,
    ScalarSample,
    audit_replay_time,
    source_binding,
)


def binding(name: str = "source") -> dict[str, object]:
    return {
        "path": f"/tmp/{name}",
        "size_bytes": 10,
        "sha256": "a" * 64,
        "anchor_checks": {"contract": True},
        "all_anchor_checks_passed": True,
    }


def stage_a_diagnostic(
    *,
    record_time_ns: int,
    stamp_ns: int,
    processed_sets: int,
) -> DiagnosticSample:
    return DiagnosticSample(
        record_time_ns=record_time_ns,
        stamp_ns=stamp_ns,
        frame_id="base_link",
        status_name=STAGE_A_STATUS_NAME,
        hardware_id=STAGE_A_HARDWARE_ID,
        level=0,
        message="three-LiDAR set segmented",
        values={"processed_sets": str(processed_sets)},
    )


def stage_b_values(
    *,
    frame_counter: int,
    processed_frames: int,
    resets: int,
    paths: int,
    active_path_stamp_ns: int,
    latency_ms: float,
    total_latency_ms: float,
    wait_ms: float,
    finalized: int = 0,
) -> dict[str, str]:
    values = {
        "input_clouds": str(frame_counter),
        "output_frames": str(frame_counter),
        "processed_frames": str(processed_frames),
        "no_pose_frames": "0",
        "frame_errors": "0",
        "processing_errors": "0",
        "odometry_frame_errors": "0",
        "pending_cloud_depth": "0",
        "maximum_pending_cloud_depth": "2",
        "odometry_wait_timeouts": "0",
        "pending_cloud_overflows": "0",
        "ros_time_epoch_resets": str(resets),
        "pending_clouds_discarded_on_epoch_reset": "0",
        "pending_clouds_finalized_on_epoch_reset": str(finalized),
        "pending_timeout_clock": "ROS_TIME",
        "path_messages": str(paths * 3),
        "path_models_accepted": str(paths),
        "path_models_rejected": str(paths * 2),
        "active_path_stamp_ns": str(active_path_stamp_ns),
        "latency_ms": f"{latency_ms:.6f}",
        "odometry_wait_ms": f"{wait_ms:.6f}",
        "total_latency_ms": f"{total_latency_ms:.6f}",
    }
    return values


def stage_b_diagnostic(
    *,
    record_time_ns: int,
    stamp_ns: int,
    values: dict[str, str],
    message: str,
) -> DiagnosticSample:
    return DiagnosticSample(
        record_time_ns=record_time_ns,
        stamp_ns=stamp_ns,
        frame_id="base_link",
        status_name=STAGE_B_STATUS_NAME,
        hardware_id=STAGE_B_HARDWARE_ID,
        level=0 if message == "processed" else 1,
        message=message,
        values=values,
    )


def make_capture(
    *,
    label: str,
    start_frame_counter: int,
    frames_per_epoch: int,
    epoch_count: int,
    reset_start: int,
    path_start: int,
    processed_start: int,
    record_start_ns: int,
    clock_ros_start_ns: int,
    slow: bool,
) -> ReplayCapture:
    stage_a = []
    cluster_inputs = []
    detections = []
    marker_arrays = []
    map_pose_arrays = []
    latencies = []
    total_latencies = []
    stage_b = []
    clocks = []
    output_events = []
    frame_counter = start_frame_counter
    processed = processed_start
    paths = path_start
    record = record_start_ns

    for epoch in range(epoch_count):
        epoch_ros_start = clock_ros_start_ns
        clock_record_step = 100 if slow else 10
        for tick in range(4):
            clocks.append(
                ClockSample(
                    record_time_ns=record + tick * clock_record_step,
                    ros_time_ns=epoch_ros_start + tick * 10,
                )
            )
        if not slow:
            cleanup_stamp = epoch_ros_start + 30
            cleanup_record = record + 3 * clock_record_step + 1
            marker_arrays.append(
                MarkerArraySample(
                    record_time_ns=cleanup_record,
                    marker_count=1,
                    header_stamps_ns=(cleanup_stamp,),
                    frame_ids=("base_link",),
                    actions=(3,),
                )
            )
            map_pose_arrays.append(
                PoseArraySample(
                    record_time_ns=cleanup_record + 1,
                    stamp_ns=cleanup_stamp,
                    frame_id="map",
                    pose_count=0,
                )
            )
        record += 500 if slow else 50
        for frame_in_epoch in range(frames_per_epoch):
            stamp = epoch_ros_start + frame_in_epoch * 100
            frame_counter += 1
            if frame_in_epoch == 0:
                message = "no timestamp-paired track model"
                active_path = 0
            else:
                if frame_in_epoch == 1:
                    paths += 1
                processed += 1
                message = "processed"
                active_path = epoch_ros_start + 25
            latency = 5.0
            wait = 150.0 if slow and frame_in_epoch == 1 else 0.01
            total = latency + wait
            stage_a.append(
                stage_a_diagnostic(
                    record_time_ns=record,
                    stamp_ns=stamp,
                    processed_sets=frame_counter,
                )
            )
            cluster_inputs.append(
                HeaderSample(
                    record_time_ns=record,
                    stamp_ns=stamp,
                    frame_id="base_link",
                    point_count=20,
                )
            )
            detections.append(
                HeaderSample(
                    record_time_ns=record + 1,
                    stamp_ns=stamp,
                    frame_id="base_link",
                    point_count=1,
                )
            )
            marker_arrays.append(
                MarkerArraySample(
                    record_time_ns=record + 1,
                    marker_count=3,
                    header_stamps_ns=(stamp, stamp, stamp),
                    frame_ids=("base_link",) * 3,
                    actions=(3, 0, 0),
                )
            )
            map_pose_arrays.append(
                PoseArraySample(
                    record_time_ns=record + 1,
                    stamp_ns=stamp,
                    frame_id="map",
                    pose_count=1,
                )
            )
            latencies.append(ScalarSample(record + 2, latency))
            total_latencies.append(ScalarSample(record + 3, total))
            values = stage_b_values(
                frame_counter=frame_counter,
                processed_frames=processed,
                resets=reset_start + epoch,
                paths=paths,
                active_path_stamp_ns=active_path,
                latency_ms=latency,
                total_latency_ms=total,
                wait_ms=wait,
            )
            stage_b.append(
                stage_b_diagnostic(
                    record_time_ns=record + 4,
                    stamp_ns=stamp,
                    values=values,
                    message=message,
                )
            )
            output_events.extend(STAGE_B_OUTPUT_SEQUENCE)
            record += 10

    counts = {
        CLOCK_TOPIC: len(clocks),
        STAGE_A_DIAGNOSTICS_TOPIC: len(stage_a),
        DETECTIONS_TOPIC: len(detections),
        LATENCY_TOPIC: len(latencies),
        TOTAL_LATENCY_TOPIC: len(total_latencies),
        STAGE_B_DIAGNOSTICS_TOPIC: len(stage_b),
        CLUSTER_INPUT_TOPIC: len(cluster_inputs),
        MARKERS_TOPIC: len(marker_arrays),
        MAP_POSES_TOPIC: len(map_pose_arrays),
    }
    return ReplayCapture(
        path=f"/tmp/{label}",
        identity={
            "path": f"/tmp/{label}",
            "files": [],
            "aggregate_sha256": "b" * 64,
        },
        topic_types=dict(RECOGNIZED_TOPIC_TYPES),
        topic_counts=counts,
        output_event_topics=tuple(output_events),
        clocks=tuple(clocks),
        stage_a_diagnostics=tuple(stage_a),
        detections=tuple(detections),
        latencies=tuple(latencies),
        total_latencies=tuple(total_latencies),
        stage_b_diagnostics=tuple(stage_b),
        cluster_inputs=tuple(cluster_inputs),
        marker_arrays=tuple(marker_arrays),
        map_pose_arrays=tuple(map_pose_arrays),
    )


def good_captures() -> tuple[ReplayCapture, ReplayCapture]:
    slow = make_capture(
        label="slow",
        start_frame_counter=10,
        frames_per_epoch=3,
        epoch_count=1,
        reset_start=0,
        path_start=1,
        processed_start=5,
        record_start_ns=1_000,
        clock_ros_start_ns=10_000,
        slow=True,
    )
    slow_last = slow.stage_b_diagnostics[-1].values
    loop = make_capture(
        label="loop",
        start_frame_counter=int(slow_last["output_frames"]),
        frames_per_epoch=3,
        epoch_count=4,
        reset_start=int(slow_last["ros_time_epoch_resets"]) + 1,
        path_start=int(slow_last["path_models_accepted"]),
        processed_start=int(slow_last["processed_frames"]),
        record_start_ns=2_000,
        clock_ros_start_ns=9_000,
        slow=False,
    )
    return slow, loop


def failure_codes(report: dict[str, object]) -> set[str]:
    return {
        str(item["code"])
        for item in report["failures"]  # type: ignore[index]
    }


def run_audit(
    slow: ReplayCapture, loop: ReplayCapture
) -> dict[str, object]:
    return audit_replay_time(
        slow,
        loop,
        source_node_binding=binding("node"),
        epoch_guard_binding=binding("guard"),
    )


def test_accepts_lossless_ros_time_slow_and_four_epoch_loop() -> None:
    slow, loop = good_captures()
    report = run_audit(slow, loop)

    assert report["accepted"] is True
    assert report["failures"] == []
    slow_result = report["slow_replay"]
    assert slow_result["frame_bundles"]["complete_bundle_count"] == 3
    assert slow_result["odometry_wait_exercised"] is True
    loop_result = report["loop_replay"]
    assert loop_result["clock"]["internal_backward_jump_count"] == 3
    assert (
        loop_result["clock"]["backward_jumps_since_slow_baseline"]
        == 4
    )
    assert (
        loop_result["ros_time_epoch_resets"][
            "exactly_matches_clock_backward_jumps"
        ]
        is True
    )
    assert loop_result["all_epochs_reaccepted_path"] is True
    assert loop_result["all_epochs_have_processed_outputs"] is True
    assert (
        loop_result["cluster_input_detection_output_pairing"][
            "exact_ordered_bijection"
        ]
        is True
    )
    assert (
        loop_result["foxglove_epoch_cleanup"][
            "all_resets_have_exactly_one_deleteall_empty_pose_pair"
        ]
        is True
    )


def test_rejects_old_schema_without_finalized_epoch_counter() -> None:
    slow, loop = good_captures()
    first = loop.stage_b_diagnostics[0]
    tampered_values = dict(first.values)
    del tampered_values[
        "pending_clouds_finalized_on_epoch_reset"
    ]
    diagnostics = list(loop.stage_b_diagnostics)
    diagnostics[0] = replace(first, values=tampered_values)
    report = run_audit(
        slow, replace(loop, stage_b_diagnostics=tuple(diagnostics))
    )

    assert report["accepted"] is False
    assert {
        "missing_stage_b_field",
        "missing_finalized_epoch_counter",
    }.issubset(failure_codes(report))


def test_rejects_same_shape_latency_and_reset_counter_tampering() -> None:
    slow, loop = good_captures()
    latencies = list(loop.latencies)
    latencies[3] = replace(latencies[3], value=6.0)
    diagnostic = loop.stage_b_diagnostics[-1]
    values = dict(diagnostic.values)
    # Same character width as the valid reset value.
    values["ros_time_epoch_resets"] = str(
        int(values["ros_time_epoch_resets"]) - 1
    )
    diagnostics = list(loop.stage_b_diagnostics)
    diagnostics[-1] = replace(diagnostic, values=values)
    report = run_audit(
        slow,
        replace(
            loop,
            latencies=tuple(latencies),
            stage_b_diagnostics=tuple(diagnostics),
        ),
    )

    assert report["accepted"] is False
    assert {
        "latency_topic_diagnostic_mismatch",
        "loop_interval_epoch_reset_delta_mismatch",
        "epoch_diagnostic_reset_mismatch",
    }.issubset(failure_codes(report))


def test_rejects_discard_timeout_and_non_ros_timeout_clock() -> None:
    slow, loop = good_captures()
    diagnostic = loop.stage_b_diagnostics[2]
    values = dict(diagnostic.values)
    values["pending_clouds_discarded_on_epoch_reset"] = "1"
    values["odometry_wait_timeouts"] = "1"
    values["pending_timeout_clock"] = "STEADY_TIME"
    diagnostics = list(loop.stage_b_diagnostics)
    diagnostics[2] = replace(diagnostic, values=values)
    report = run_audit(
        slow, replace(loop, stage_b_diagnostics=tuple(diagnostics))
    )

    assert report["accepted"] is False
    assert {
        "unsafe_stage_b_counter",
        "pending_timeout_clock_not_ros_time",
    }.issubset(failure_codes(report))


def test_rejects_epoch_without_new_path_or_processed_output() -> None:
    slow, loop = good_captures()
    diagnostics = list(loop.stage_b_diagnostics)
    # Epoch 2 occupies indices 6..8. Hold both cumulative counters at the
    # previous epoch baseline and remove its active path evidence.
    previous = diagnostics[5].values
    for index in range(6, 9):
        values = dict(diagnostics[index].values)
        values["path_models_accepted"] = previous[
            "path_models_accepted"
        ]
        values["processed_frames"] = previous["processed_frames"]
        values["active_path_stamp_ns"] = "0"
        diagnostics[index] = replace(
            diagnostics[index],
            values=values,
            message="no timestamp-paired track model",
        )
    report = run_audit(
        slow, replace(loop, stage_b_diagnostics=tuple(diagnostics))
    )

    assert report["accepted"] is False
    assert {
        "epoch_path_not_reaccepted",
        "epoch_has_no_processed_outputs",
        "epoch_has_no_active_path",
    }.issubset(failure_codes(report))


def test_rejects_cluster_occurrence_and_cleanup_tampering() -> None:
    slow, loop = good_captures()
    cluster_inputs = list(loop.cluster_inputs)
    cluster_inputs[4] = replace(
        cluster_inputs[4], stamp_ns=cluster_inputs[4].stamp_ns + 1
    )
    # Remove the cleanup MarkerArray for one reset while leaving its empty
    # PoseArray behind.  Normal per-detection DELETEALL markers occur only
    # after that epoch's first detection and cannot satisfy the reset window.
    cleanup_record = (
        loop.marker_arrays[4].record_time_ns
    )
    marker_arrays = tuple(
        marker
        for marker in loop.marker_arrays
        if marker.record_time_ns != cleanup_record
    )
    report = run_audit(
        slow,
        replace(
            loop,
            cluster_inputs=tuple(cluster_inputs),
            marker_arrays=marker_arrays,
        ),
    )

    assert report["accepted"] is False
    assert {
        "loop_cluster_detection_not_bijective",
        "epoch_cleanup_pair_count",
    }.issubset(failure_codes(report))


def test_source_binding_sha_changes_for_same_size_tampering(
    tmp_path: Path,
) -> None:
    path = tmp_path / "node.cpp"
    path.write_text("alpha\n", encoding="utf-8")
    first = source_binding(path, {"anchor": "alpha"})
    path.write_text("bravo\n", encoding="utf-8")
    second = source_binding(path, {"anchor": "alpha"})

    assert first["size_bytes"] == second["size_bytes"]
    assert first["sha256"] != second["sha256"]
    assert first["all_anchor_checks_passed"] is True
    assert second["all_anchor_checks_passed"] is False
