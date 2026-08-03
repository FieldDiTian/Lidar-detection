"""Pure-function tests for the no-result-bag full-live evidence monitor."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "monitor_full_live_evidence.py"
SPEC = importlib.util.spec_from_file_location(
    "monitor_full_live_evidence", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
MONITOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MONITOR
SPEC.loader.exec_module(MONITOR)


def ros_stamp(value_ns: int) -> SimpleNamespace:
    return SimpleNamespace(
        sec=value_ns // 1_000_000_000,
        nanosec=value_ns % 1_000_000_000,
    )


def header(value_ns: int, frame_id: str) -> SimpleNamespace:
    return SimpleNamespace(stamp=ros_stamp(value_ns), frame_id=frame_id)


def fields(specification) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            name=name,
            offset=offset,
            datatype=datatype,
            count=count,
        )
        for name, offset, datatype, count in specification
    ]


def stage_b_cloud(
    *,
    stamp_value_ns: int = 1_000_000_000,
    measurement_offset_s: float = -0.1,
    map_x: float = 9.0,
    map_y: float = 2.0,
    width: int = 1,
) -> SimpleNamespace:
    payload = bytearray(MONITOR.STAGE_B_POINT_STEP * width)
    for index in range(width):
        base = index * MONITOR.STAGE_B_POINT_STEP
        for name, offset, datatype, count in MONITOR.STAGE_B_FIELDS:
            assert count == 1
            if datatype == 7:
                value = 0.0
                if name == "map_x":
                    value = map_x + index
                elif name == "map_y":
                    value = map_y
                elif name == "measurement_time_offset_s":
                    value = measurement_offset_s
                struct.pack_into("<f", payload, base + offset, value)
            elif datatype == 6:
                value = 20 if name == "point_count" else 0
                struct.pack_into("<I", payload, base + offset, value)
            elif datatype == 5:
                struct.pack_into("<i", payload, base + offset, index + 3)
    return SimpleNamespace(
        header=header(stamp_value_ns, "base_link"),
        fields=fields(MONITOR.STAGE_B_FIELDS),
        height=1,
        width=width,
        is_bigendian=False,
        point_step=MONITOR.STAGE_B_POINT_STEP,
        row_step=MONITOR.STAGE_B_POINT_STEP * width,
        data=payload,
        is_dense=True,
    )


def _pack_track(
    payload: bytearray,
    *,
    index: int,
    epoch: int,
    track_id: int,
    x: float,
    y: float,
    speed: float,
    lifecycle: int,
    associated: int,
) -> None:
    base = index * MONITOR.STAGE_C_POINT_STEP
    struct.pack_into("<fff", payload, base, x, y, 0.0)
    struct.pack_into("<II", payload, base + 12, epoch, track_id)
    struct.pack_into("<fff", payload, base + 20, speed, 0.0, 0.0)
    struct.pack_into(
        "<IIIIIIII",
        payload,
        base + 32,
        lifecycle,
        10,
        8,
        6,
        10,
        0,
        associated,
        1 if lifecycle == 1 else 0,
    )
    struct.pack_into("<i", payload, base + 64, 0)
    struct.pack_into("<f", payload, base + 68, 1.0)
    covariance = [0.0] * 25
    for diagonal in range(5):
        covariance[diagonal * 6] = 1.0
    struct.pack_into("<25f", payload, base + 72, *covariance)
    struct.pack_into("<f", payload, base + 172, 2.0)


def stage_c_cloud(
    tracks: list[dict] | None = None,
    *,
    stamp_value_ns: int = 1_000_000_000,
) -> SimpleNamespace:
    tracks = tracks or []
    payload = bytearray(MONITOR.STAGE_C_POINT_STEP * len(tracks))
    for index, values in enumerate(tracks):
        _pack_track(payload, index=index, **values)
    return SimpleNamespace(
        header=header(stamp_value_ns, "map"),
        fields=fields(MONITOR.STAGE_C_FIELDS),
        height=1,
        width=len(tracks),
        is_bigendian=False,
        point_step=MONITOR.STAGE_C_POINT_STEP,
        row_step=MONITOR.STAGE_C_POINT_STEP * len(tracks),
        data=payload,
        is_dense=True,
    )


def gt_message(
    stamp_value_ns: int,
    *,
    x: float,
    y: float = 0.0,
    speed: float = 4.0,
    source=1,
    object_id: int = 10,
) -> SimpleNamespace:
    tracked = SimpleNamespace(
        header=SimpleNamespace(
            id=object_id,
            source=source,
            stamp=ros_stamp(stamp_value_ns),
            frame_id="map",
        ),
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        velocity=SimpleNamespace(
            linear=SimpleNamespace(x=speed, y=0.0, z=0.0)
        ),
    )
    return SimpleNamespace(stamp=ros_stamp(stamp_value_ns), objects=[tracked])


def generic_header_message(stamp_value_ns: int) -> SimpleNamespace:
    return SimpleNamespace(header=header(stamp_value_ns, "map"))


def diagnostic_message(
    stamp_value_ns: int,
    *,
    level=0,
    message: str = "ok",
    values: dict[str, str] | None = None,
) -> SimpleNamespace:
    values = values or {"output_frames": "1"}
    status = SimpleNamespace(
        name="test/status",
        level=level,
        message=message,
        hardware_id="",
        values=[
            SimpleNamespace(key=key, value=value)
            for key, value in values.items()
        ],
    )
    return SimpleNamespace(
        header=header(stamp_value_ns, "base_link"), status=[status]
    )


def marker_message(stamp_value_ns: int) -> SimpleNamespace:
    return SimpleNamespace(
        markers=[SimpleNamespace(header=header(stamp_value_ns, "map"))]
    )


def message_info(
    *,
    source_timestamp: int | None,
    received_timestamp: int | None,
    publication_sequence_number: int | None = None,
    reception_sequence_number: int | None = None,
) -> dict[str, int | None]:
    return {
        "source_timestamp": source_timestamp,
        "received_timestamp": received_timestamp,
        "publication_sequence_number": publication_sequence_number,
        "reception_sequence_number": reception_sequence_number,
    }


def core_message(kind: str, stamp_value_ns: int) -> SimpleNamespace:
    if kind == "diagnostic":
        return diagnostic_message(stamp_value_ns)
    if kind == "latency":
        return SimpleNamespace(data=1.0)
    if kind == "stage_b_cloud":
        return stage_b_cloud(
            stamp_value_ns=stamp_value_ns,
            measurement_offset_s=0.0,
            map_x=10.0,
            map_y=0.0,
        )
    if kind in {"stage_c_confirmed_cloud", "stage_c_all_cloud"}:
        return stage_c_cloud([], stamp_value_ns=stamp_value_ns)
    if kind == "marker_array":
        return marker_message(stamp_value_ns)
    return generic_header_message(stamp_value_ns)


def strict_common_checks(*, diagnostics_zero: bool = False) -> dict[str, bool]:
    return {
        "all_13_core_topic_counts_exact": True,
        "all_stamped_core_sequences_exactly_equal": True,
        "all_stamped_core_sequences_unique_and_ordered": True,
        "all_three_pointcloud_contracts_validated_per_frame": True,
        "all_latency_samples_finite_and_counted": True,
        "all_diagnostic_maximum_levels_zero": diagnostics_zero,
        "all_13_core_rmw_timestamps_valid_positive": True,
        "all_13_core_rmw_timestamps_unique_and_ordered": True,
        "all_13_core_publisher_source_gaps_within_threshold": False,
        "all_13_core_rmw_received_gaps_within_threshold": False,
        "monitor_contract_errors_empty": True,
        "host_suspend_duration_within_50ms": True,
        "runtime_files_unchanged": True,
    }


def source_limited_diagnostic_report(
    *,
    front_received: int = 4,
    unexpected_stage_c_warning: bool = False,
    timeout_ordinal: int = 1,
) -> dict[str, dict]:
    stage_a_values = {
        "synchronized_sets": "3",
        "processed_sets": "3",
        "published_output_sets": "3",
        "motion_compensation_applied_sets": "2",
        "motion_compensation_dropped_sets": "1",
        "odometry_wait_timeouts": "1",
        "processing_queue_drops": "0",
        "processing_errors": "0",
        "processing_queue_abandoned_on_shutdown": "0",
        "processing_queue_rejected_after_stop": "0",
        "odometry_frame_errors": "0",
        "odometry_buffer_epoch_resets": "0",
    }
    for sensor, received in (
        ("front", front_received),
        ("left", 4),
        ("right", 4),
    ):
        stage_a_values.update(
            {
                f"{sensor}.received_messages": str(received),
                f"{sensor}.sync_skew_drops": "1",
                f"{sensor}.sync_queue_overflow_drops": "0",
                f"{sensor}.frame_mismatches": "0",
            }
        )
    stage_b_values = {
        "input_clouds": "3",
        "processed_frames": "2",
        "output_frames": "3",
        "no_pose_frames": "1",
        "odometry_wait_timeouts": "1",
        "no_track_frames": "0",
        "stale_track_frames": "0",
        "ego_outside_track_frames": "0",
        "frame_errors": "0",
        "processing_errors": "0",
        "odometry_frame_errors": "0",
        "pending_cloud_overflows": "0",
        "pending_clouds_discarded_on_epoch_reset": "0",
        "pending_clouds_finalized_on_epoch_reset": "0",
        "pending_cloud_depth": "0",
        "ros_time_epoch_resets": "0",
    }
    stage_c_values = {
        "input_frames": "3",
        "valid_frames": "3",
        "output_frames": "3",
        "adapter_errors": "0",
        "processing_errors": "0",
        "ui_selection_errors": "0",
        "backward_time_resets": "0",
        "large_gap_resets": "0",
    }

    def status(name: str, level: int, message: str) -> dict:
        return {
            "name": name,
            "level": level,
            "message": message,
            "hardware_id": "fixture",
            "critical_counters": {},
        }

    def topic_report(
        name: str,
        values: dict[str, str],
        states: list[tuple[dict, int]],
    ) -> dict:
        return {
            "last_statuses_and_counters": {name: {"values": values}},
            "repeat_runs": {
                "omitted_middle_event_count": 0,
                "head_events": [
                    {
                        "first_ordinal": ordinal,
                        "last_ordinal": ordinal,
                        "count": 1,
                        "state": {"statuses": [state]},
                    }
                    for state, ordinal in states
                ],
                "tail_events": [],
            },
        }

    return {
        MONITOR.STAGE_A_DIAGNOSTIC_TOPIC: topic_report(
            MONITOR.STAGE_A_DIAGNOSTIC_NAME,
            stage_a_values,
            [
                (
                    status(
                        MONITOR.STAGE_A_DIAGNOSTIC_NAME,
                        1,
                        "three-LiDAR synchronization dropped input clouds",
                    ),
                    0,
                ),
                (
                    status(
                        MONITOR.STAGE_A_DIAGNOSTIC_NAME,
                        2,
                        "motion compensation dropped synchronized set: pose_side_gap",
                    ),
                    timeout_ordinal,
                ),
            ],
        ),
        MONITOR.STAGE_B_DIAGNOSTIC_TOPIC: topic_report(
            MONITOR.STAGE_B_DIAGNOSTIC_NAME,
            stage_b_values,
            [
                (
                    status(
                        MONITOR.STAGE_B_DIAGNOSTIC_NAME,
                        1,
                        "ego pose interpolation unavailable",
                    ),
                    timeout_ordinal,
                )
            ],
        ),
        MONITOR.STAGE_C_DIAGNOSTIC_TOPIC: topic_report(
            MONITOR.STAGE_C_DIAGNOSTIC_NAME,
            stage_c_values,
            [
                (
                    status(
                        MONITOR.STAGE_C_DIAGNOSTIC_NAME,
                        1 if unexpected_stage_c_warning else 0,
                        "unexpected degraded state"
                        if unexpected_stage_c_warning
                        else "OK",
                    ),
                    0,
                )
            ],
        ),
    }


def source_limited_transport_metrics(
    *, extra_gap_topic: str | None = None
) -> dict[str, dict[str, list[float]]]:
    result = {}
    for topic in MONITOR.CORE_TOPICS:
        source = [100.0, 200.0]
        received = [100.0, 200.0]
        if topic == extra_gap_topic:
            source = [200.0, 200.0]
        result[topic] = {
            "source_timestamp_gap_ms": source,
            "received_timestamp_gap_ms": received,
        }
    return result


def observe_one_exact_core_frame(
    accumulator: MONITOR.EvidenceAccumulator,
    *,
    stamp_value_ns: int = 1_000_000_000,
) -> None:
    for ordinal, (topic, kind) in enumerate(MONITOR.CORE_TOPIC_KINDS.items()):
        callback_entry_monotonic_ns = 10_000_000 + ordinal * 1_000
        accumulator.observe_core(
            topic,
            core_message(kind, stamp_value_ns),
            callback_entry_monotonic_ns=callback_entry_monotonic_ns,
            callback_entry_wall_time_ns=2_000_000_000 + ordinal * 1_000,
            callback_finished_monotonic_ns=callback_entry_monotonic_ns + 100,
            message_info=message_info(
                source_timestamp=1_900_000_000 + ordinal * 1_000,
                received_timestamp=1_950_000_000 + ordinal * 1_000,
                publication_sequence_number=ordinal + 1,
                reception_sequence_number=ordinal + 1,
            ),
        )


def test_wire_constants_match_formal_evaluator_contracts() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_stage_c_windows as formal

    assert MONITOR.STAGE_B_FIELDS == formal.SCAN_END_DETECTION_POINT_FIELDS
    assert MONITOR.STAGE_B_POINT_STEP == formal.SCAN_END_DETECTION_POINT_STEP
    assert MONITOR.STAGE_C_FIELDS == formal.TRACK_POINT_FIELDS


def test_rmw_runtime_binding_uses_loaded_identifier_and_records_env_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def get_identifier() -> str:
        nonlocal calls
        calls += 1
        return "rmw_actual_cpp"

    monkeypatch.setitem(
        sys.modules,
        "rclpy",
        SimpleNamespace(get_rmw_implementation_identifier=get_identifier),
    )
    monkeypatch.delenv("RMW_IMPLEMENTATION", raising=False)

    unset = MONITOR.capture_rmw_runtime_binding()

    assert unset["actual_implementation_identifier"] == "rmw_actual_cpp"
    assert unset["environment_override"] == {
        "name": "RMW_IMPLEMENTATION",
        "status": "unset",
        "explicitly_set": False,
        "value": None,
        "matches_actual_identifier": None,
    }

    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_requested_cpp")
    explicit = MONITOR.capture_rmw_runtime_binding()

    assert explicit["actual_implementation_identifier"] == "rmw_actual_cpp"
    assert explicit["actual_identifier_source"] == (
        "rclpy.get_rmw_implementation_identifier()"
    )
    assert explicit["environment_override"] == {
        "name": "RMW_IMPLEMENTATION",
        "status": "explicitly_set",
        "explicitly_set": True,
        "value": "rmw_requested_cpp",
        "matches_actual_identifier": False,
    }
    assert calls == 2


def test_capture_start_bindings_places_rmw_under_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    arguments = SimpleNamespace(
        repository=repository,
        map_path=tmp_path / "map.pcd",
        stage_b_config=tmp_path / "stage_b.yaml",
        stage_c_config=tmp_path / "stage_c.yaml",
        segmentation_config=tmp_path / "stage_a.yaml",
        segmentation_component_so=tmp_path / "stage_a.so",
        vehicle_detection_component_so=tmp_path / "stage_b.so",
        target_tracking_component_so=tmp_path / "stage_c.so",
        raw_bag=tmp_path / "raw.mcap",
        decoded_bag=tmp_path / "decoded.mcap",
        run_label="run_2",
        expected_frames=601,
        replay_window="214:60",
        playback_rate=1.0,
    )
    expected_rmw = {
        "actual_implementation_identifier": "rmw_test_cpp",
        "environment_override": {"status": "unset"},
    }
    expected_transport = {
        "name": "FASTDDS_BUILTIN_TRANSPORTS",
        "status": "explicitly_set",
        "explicitly_set": True,
        "value": "LARGE_DATA",
    }
    expected_profiles = {
        "name": "FASTRTPS_DEFAULT_PROFILES_FILE",
        "status": "unset",
        "explicitly_set": False,
        "value": None,
        "absolute_path": None,
        "file_identity": None,
    }
    monkeypatch.setattr(
        MONITOR, "capture_rmw_runtime_binding", lambda: expected_rmw
    )
    monkeypatch.setattr(
        MONITOR,
        "capture_environment_variable_binding",
        lambda name: expected_transport,
    )
    monkeypatch.setattr(
        MONITOR,
        "capture_fastrtps_default_profiles_file_binding",
        lambda: expected_profiles,
    )
    monkeypatch.setattr(
        MONITOR, "git_snapshot", lambda path: {"path": str(path)}
    )
    monkeypatch.setattr(
        MONITOR, "file_identity", lambda path: {"path": str(path)}
    )
    monkeypatch.setattr(
        MONITOR,
        "dataset_artifact_identity",
        lambda path: {"path": str(path)},
    )
    monkeypatch.setattr(
        MONITOR,
        "validate_map_config_binding",
        lambda config, map_path: {
            "config": str(config),
            "map": str(map_path),
        },
    )

    bindings = MONITOR.capture_start_bindings(arguments)

    assert bindings["runtime"]["rmw"] == expected_rmw
    assert bindings["runtime"]["fastrtps_builtin_transports"] == (
        expected_transport
    )
    assert bindings["runtime"]["fastrtps_default_profiles_file"] == (
        expected_profiles
    )


def test_fastrtps_builtin_transports_binding_records_unset_and_raw_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "FASTDDS_BUILTIN_TRANSPORTS"
    monkeypatch.delenv(name, raising=False)

    unset = MONITOR.capture_environment_variable_binding(name)

    assert unset == {
        "name": name,
        "status": "unset",
        "explicitly_set": False,
        "value": None,
    }

    raw_value = "LARGE_DATA;unparsed=value"
    monkeypatch.setenv(name, raw_value)

    explicitly_set = MONITOR.capture_environment_variable_binding(name)

    assert explicitly_set == {
        "name": name,
        "status": "explicitly_set",
        "explicitly_set": True,
        "value": raw_value,
    }


def test_fastrtps_default_profiles_file_binding_records_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FASTRTPS_DEFAULT_PROFILES_FILE", raising=False)

    binding = MONITOR.capture_fastrtps_default_profiles_file_binding()

    assert binding == {
        "name": "FASTRTPS_DEFAULT_PROFILES_FILE",
        "status": "unset",
        "explicitly_set": False,
        "value": None,
        "absolute_path": None,
        "file_identity": None,
    }


def test_fastrtps_default_profiles_file_binding_records_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profiles.xml"
    profile.write_text("<profiles/>", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", profile.name)

    binding = MONITOR.capture_fastrtps_default_profiles_file_binding()

    assert binding["status"] == "explicitly_set"
    assert binding["value"] == "profiles.xml"
    assert binding["absolute_path"] == str(profile)
    assert binding["file_identity"]["resolved_path"] == str(profile)
    assert binding["file_identity"]["size_bytes"] == profile.stat().st_size
    assert binding["file_identity"]["mtime_ns"] == profile.stat().st_mtime_ns
    assert binding["file_identity"]["sha256"] == MONITOR.sha256_file(profile)
    finalized = MONITOR.finalize_fastrtps_default_profiles_file_binding(
        binding
    )
    assert finalized["unchanged_during_monitor"] is True


def test_fastrtps_default_profiles_file_binding_rejects_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_profiles.xml"
    monkeypatch.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", str(missing))

    with pytest.raises(MONITOR.ContractError, match="regular file"):
        MONITOR.capture_fastrtps_default_profiles_file_binding()


def test_finalize_bindings_rejects_fastrtps_profile_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    paths = {
        name: tmp_path / filename
        for name, filename in {
            "map_path": "map.pcd",
            "stage_b_config": "stage_b.yaml",
            "stage_c_config": "stage_c.yaml",
            "segmentation_config": "stage_a.yaml",
            "segmentation_component_so": "stage_a.so",
            "vehicle_detection_component_so": "stage_b.so",
            "target_tracking_component_so": "stage_c.so",
            "raw_bag": "raw.mcap",
            "decoded_bag": "decoded.mcap",
        }.items()
    }
    for name, path in paths.items():
        path.write_text(name, encoding="utf-8")
    profile = tmp_path / "profiles.xml"
    profile.write_text("<profiles/>", encoding="utf-8")
    monkeypatch.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", str(profile))
    monkeypatch.setattr(
        MONITOR,
        "capture_rmw_runtime_binding",
        lambda: {"actual_implementation_identifier": "rmw_test_cpp"},
    )
    monkeypatch.setattr(
        MONITOR, "git_snapshot", lambda path: {"path": str(path)}
    )
    monkeypatch.setattr(
        MONITOR,
        "validate_map_config_binding",
        lambda config, map_path: {"matches_explicit_map": True},
    )
    arguments = SimpleNamespace(
        repository=repository,
        run_label="run_2",
        expected_frames=601,
        replay_window="214:60",
        playback_rate=1.0,
        **paths,
    )
    start = MONITOR.capture_start_bindings(arguments)
    profile.write_text("<profiles><mutated/></profiles>", encoding="utf-8")

    finalized = MONITOR.finalize_bindings(arguments, start)

    profile_binding = finalized["runtime"][
        "fastrtps_default_profiles_file"
    ]
    assert profile_binding["unchanged_during_monitor"] is False
    assert profile_binding["file_identity"]["sha256"] != profile_binding[
        "end_file_identity"
    ]["sha256"]
    assert finalized["runtime_files_unchanged_during_monitor"] is False


def test_stage_b_decoder_applies_measurement_time_offset() -> None:
    stamp_value, detections = MONITOR.decode_stage_b_cloud(
        stage_b_cloud(
            stamp_value_ns=2_000_000_000,
            measurement_offset_s=-0.1,
            map_x=9.0,
            map_y=2.0,
        )
    )

    assert stamp_value == 2_000_000_000
    # Match the formal evaluator exactly: the wire value is FLOAT32, so -0.1
    # is represented as -0.10000000149... and rounds one nanosecond earlier.
    assert detections[0][0] == 1_899_999_999
    assert detections[0][1:3] == pytest.approx([9.0, 2.0])
    assert detections[0][7] == pytest.approx(-0.1)
    assert detections[0][9] == 20


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda value: setattr(value, "is_bigendian", True), "little-endian"),
        (lambda value: setattr(value.header, "frame_id", "map"), "frame must"),
        (
            lambda value: setattr(value, "point_step", 80),
            "point_step must be 84",
        ),
    ),
)
def test_stage_b_decoder_rejects_storage_drift(mutation, message) -> None:
    cloud = stage_b_cloud()
    mutation(cloud)
    with pytest.raises(MONITOR.ContractError, match=message):
        MONITOR.decode_stage_b_cloud(cloud)


def test_stage_b_decoder_rejects_future_measurement_offset() -> None:
    with pytest.raises(MONITOR.ContractError, match="in the future"):
        MONITOR.decode_stage_b_cloud(
            stage_b_cloud(measurement_offset_s=0.001)
        )


def test_stage_c_decoder_parses_composite_id_and_update_state() -> None:
    cloud = stage_c_cloud(
        [
            {
                "epoch": 7,
                "track_id": 12,
                "x": 10.0,
                "y": -2.0,
                "speed": 8.5,
                "lifecycle": 1,
                "associated": 1,
            }
        ]
    )
    stamp_value, tracks = MONITOR.decode_stage_c_cloud(
        cloud,
        topic="/lidar_detection/tracked_vehicles",
        confirmed_only=True,
    )

    assert stamp_value == 1_000_000_000
    assert tracks[0][:7] == pytest.approx([7, 12, 10.0, -2.0, 8.5, 0.0, 0.0])
    assert tracks[0][7:10] == [1, 1, 1]


def test_stage_c_decoder_rejects_duplicate_identity_in_frame() -> None:
    track = {
        "epoch": 1,
        "track_id": 2,
        "x": 0.0,
        "y": 0.0,
        "speed": 0.0,
        "lifecycle": 1,
        "associated": 1,
    }
    with pytest.raises(MONITOR.ContractError, match="duplicate"):
        MONITOR.decode_stage_c_cloud(
            stage_c_cloud([track, track]),
            topic="/lidar_detection/tracked_vehicles",
            confirmed_only=True,
        )


def test_gt_decoder_is_strict_read_only_target_sample() -> None:
    stamp_value, samples = MONITOR.decode_gt_message(
        gt_message(5_000_000_000, x=22.0, source=b"\x01"),
        target_id=10,
        expected_source=1,
    )
    assert stamp_value == 5_000_000_000
    assert samples == [[5_000_000_000, 22.0, 0.0, 0.0, 4.0]]


def test_stamp_analysis_counts_duplicate_reverse_and_gap() -> None:
    report = MONITOR.analyze_stamp_sequence(
        [100_000_000, 200_000_000, 200_000_000, 150_000_000, 400_000_000],
        observed_message_count=5,
        semantic_gap_threshold_ms=150.0,
    )
    assert report["unique_stamp_count"] == 4
    assert report["duplicate_stamp_count"] == 1
    assert report["reversed_transition_count"] == 1
    assert report["semantic_gaps_over_threshold"] == 1


def test_cross_topic_stamp_comparison_reports_first_mismatch() -> None:
    report = MONITOR.compare_stamp_sequences(
        {"reference": [1, 2, 3], "same": [1, 2, 3], "different": [1, 4]},
        "reference",
    )
    assert report["all_sequences_exactly_equal"] is False
    assert report["comparisons"]["same"]["exactly_equal"] is True
    assert report["comparisons"]["different"]["first_mismatch"] == {
        "ordinal": 1,
        "reference_stamp_ns": 2,
        "observed_stamp_ns": 4,
    }


def test_sequence_evaluation_uses_stage_b_measurement_time_not_header() -> None:
    gt = [
        [900_000_000, 9.0, 0.0, 0.0, 5.0],
        [1_000_000_000, 10.0, 0.0, 0.0, 5.0],
    ]
    # This detection is perfect only at header-100 ms.  At header time its
    # radial error would be one metre, proving the offset is actually used.
    detection = [900_000_000, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 1, 20]
    result = MONITOR.evaluate_compact_sequences(
        [[1_000_000_000, [detection]]],
        [],
        gt,
        association_gate_m=5.0,
        maximum_gt_side_gap_s=0.25,
    )
    assert result["stage_b"]["reference_frames"] == 1
    assert result["stage_b"]["matched_frames"] == 1
    assert result["stage_b"]["position_error_m"]["maximum"] == 0.0


def test_sequence_evaluation_counts_track_duplicates_and_fragmentation() -> None:
    gt = [
        [1_000_000_000, 0.0, 0.0, 0.0, 4.0],
        [2_000_000_000, 1.0, 0.0, 0.0, 4.0],
        [3_000_000_000, 2.0, 0.0, 0.0, 4.0],
    ]
    first = [1, 1, 0.0, 0.0, 4.0, 0.0, 0.0, 1, 1, 1, 0, 0, 6, 6]
    duplicate = [1, 2, 0.5, 0.0, 4.0, 0.0, 0.0, 1, 1, 1, 1, 0, 6, 6]
    replacement = [1, 3, 2.0, 0.0, 4.0, 0.0, 0.0, 1, 1, 1, 0, 0, 6, 6]
    result = MONITOR.evaluate_compact_sequences(
        [],
        [
            [1_000_000_000, [first, duplicate]],
            [2_000_000_000, []],
            [3_000_000_000, [replacement]],
        ],
        gt,
        association_gate_m=5.0,
        maximum_gt_side_gap_s=0.25,
    )
    assert result["stage_c"]["duplicate_target_gate_track_proxy"] == 1
    assert result["stage_c"]["fragmentations"] == 1


def test_accumulator_accepts_one_exact_synchronous_frame() -> None:
    stamp_value = 1_000_000_000
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="fixture",
        expected_frames=1,
    )
    for ordinal, (topic, kind) in enumerate(MONITOR.CORE_TOPIC_KINDS.items()):
        message = core_message(kind, stamp_value)
        callback_entry_monotonic_ns = 10_000_000 + ordinal * 1_000
        callback_entry_wall_time_ns = 2_000_000_000 + ordinal * 1_000
        accumulator.observe_core(
            topic,
            message,
            callback_entry_monotonic_ns=callback_entry_monotonic_ns,
            callback_entry_wall_time_ns=callback_entry_wall_time_ns,
            callback_finished_monotonic_ns=callback_entry_monotonic_ns + 100,
            message_info=message_info(
                source_timestamp=1_900_000_000 + ordinal * 1_000,
                received_timestamp=1_950_000_000 + ordinal * 1_000,
                publication_sequence_number=ordinal + 1,
                reception_sequence_number=ordinal + 1,
            ),
        )
    accumulator.observe_gt(
        gt_message(stamp_value, x=10.0),
        callback_entry_monotonic_ns=99_000,
        callback_entry_wall_time_ns=2_100_000_000,
        callback_finished_monotonic_ns=99_100,
    )
    report = accumulator.report(
        bindings={"fixture": True},
        termination={"reason": "test"},
    )

    assert report["accepted_complete_online_evidence"] is True
    assert report["completion_checks"] == {
        "all_13_core_topic_counts_exact": True,
        "all_stamped_core_sequences_exactly_equal": True,
        "all_stamped_core_sequences_unique_and_ordered": True,
        "all_three_pointcloud_contracts_validated_per_frame": True,
        "all_latency_samples_finite_and_counted": True,
        "all_diagnostic_maximum_levels_zero": True,
        "all_13_core_rmw_timestamps_valid_positive": True,
        "all_13_core_rmw_timestamps_unique_and_ordered": True,
        "all_13_core_publisher_source_gaps_within_threshold": True,
        "all_13_core_rmw_received_gaps_within_threshold": True,
        "monitor_contract_errors_empty": True,
        "host_suspend_duration_within_50ms": True,
        "runtime_files_unchanged": True,
    }
    assert report["completion_classification"] == "PASS"
    assert report["strict_complete_online_evidence"] is True
    assert report["source_limited_complete_online_evidence"] is False
    assert report["schema_version"] == 3
    assert report["result_bag_created"] is False
    assert report["observer_contract"]["publishers_created"] == 0
    assert report["diagnostics"][MONITOR.DIAGNOSTIC_TOPICS[0]][
        "last_statuses_and_counters"
    ]["test/status"]["values"]["output_frames"] == "1"


def test_exact_source_limitation_is_classified_without_hiding_strict_facts() -> None:
    timeout_gap_topic = "/lidar_detection/vehicle_detections"
    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(
            extra_gap_topic=timeout_gap_topic
        ),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is True
    assert all(evaluation["checks"].values())
    assert evaluation["blocking_reasons"] == []
    assert evaluation["transport_gap_attribution"][
        "allowed_timeout_diagnostic_ordinals"
    ] == [1]
    assert evaluation["transport_gap_attribution"]["topics"][timeout_gap_topic][
        "allowed_diagnostic_publisher_source_gap_ordinals"
    ] == [1]
    assert evaluation["input_limited_details"] == {
        "stage_a_sync_skew_drops_by_sensor": {
            "front": 1,
            "left": 1,
            "right": 1,
        },
        "stage_a_motion_compensation_dropped_sets": 1,
        "stage_a_odometry_wait_timeouts": 1,
        "stage_b_no_pose_frames": 1,
        "stage_b_odometry_wait_timeouts": 1,
    }
    assert evaluation["source_audit_status"] == (
        "EXTERNAL_RAW_MCAP_CORRELATION_REQUIRED"
    )


def test_source_limited_rejects_unaccounted_sensor_input() -> None:
    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(front_received=3),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"][
        "stage_a_source_input_and_output_accounting_exact"
    ] is False
    assert any("front received 3" in reason for reason in evaluation["blocking_reasons"])


def test_source_limited_rejects_motion_timeout_mismatch() -> None:
    diagnostics = source_limited_diagnostic_report()
    diagnostics[MONITOR.STAGE_A_DIAGNOSTIC_TOPIC][
        "last_statuses_and_counters"
    ][MONITOR.STAGE_A_DIAGNOSTIC_NAME]["values"]["odometry_wait_timeouts"] = "0"

    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=diagnostics,
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert any("motion drop/odometry timeout" in reason for reason in evaluation["blocking_reasons"])


def test_source_limited_rejects_timeout_diagnostic_ordinal_count_mismatch() -> None:
    diagnostics = source_limited_diagnostic_report()
    motion_event = diagnostics[MONITOR.STAGE_A_DIAGNOSTIC_TOPIC]["repeat_runs"][
        "head_events"
    ][1]
    motion_event["last_ordinal"] = 2
    motion_event["count"] = 2

    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=diagnostics,
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"]["all_non_ok_diagnostics_source_attributed"] is False
    assert any(
        "motion-drop diagnostic ordinal count" in reason
        for reason in evaluation["blocking_reasons"]
    )


@pytest.mark.parametrize(
    ("topic", "name", "counter", "check"),
    (
        (
            MONITOR.STAGE_A_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_A_DIAGNOSTIC_NAME,
            "processing_queue_abandoned_on_shutdown",
            "stage_a_source_input_and_output_accounting_exact",
        ),
        (
            MONITOR.STAGE_A_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_A_DIAGNOSTIC_NAME,
            "processing_queue_rejected_after_stop",
            "stage_a_source_input_and_output_accounting_exact",
        ),
        (
            MONITOR.STAGE_A_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_A_DIAGNOSTIC_NAME,
            "odometry_frame_errors",
            "stage_a_source_input_and_output_accounting_exact",
        ),
        (
            MONITOR.STAGE_A_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_A_DIAGNOSTIC_NAME,
            "odometry_buffer_epoch_resets",
            "stage_a_source_input_and_output_accounting_exact",
        ),
        (
            MONITOR.STAGE_B_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_B_DIAGNOSTIC_NAME,
            "ros_time_epoch_resets",
            "stage_b_odometry_limited_accounting_exact",
        ),
        (
            MONITOR.STAGE_C_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_C_DIAGNOSTIC_NAME,
            "backward_time_resets",
            "stage_c_output_accounting_exact",
        ),
        (
            MONITOR.STAGE_C_DIAGNOSTIC_TOPIC,
            MONITOR.STAGE_C_DIAGNOSTIC_NAME,
            "large_gap_resets",
            "stage_c_output_accounting_exact",
        ),
    ),
)
def test_source_limited_rejects_nonzero_optional_hardening_counter(
    topic: str, name: str, counter: str, check: str
) -> None:
    diagnostics = source_limited_diagnostic_report()
    diagnostics[topic]["last_statuses_and_counters"][name]["values"][counter] = "1"

    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=diagnostics,
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"][check] is False
    assert any(
        f"{counter} must be zero" in reason
        for reason in evaluation["blocking_reasons"]
    )


def test_source_limited_rejects_unattributed_diagnostic() -> None:
    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(
            unexpected_stage_c_warning=True
        ),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"]["all_non_ok_diagnostics_source_attributed"] is False
    assert any("unattributed non-OK" in reason for reason in evaluation["blocking_reasons"])


def test_source_limited_rejects_transport_stall_at_normal_semantic_ordinal() -> None:
    topic = "/lidar_detection/vehicle_detections"
    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(timeout_ordinal=2),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(
            extra_gap_topic=topic
        ),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"][
        "all_transport_gaps_semantic_or_allowed_diagnostic_attributed"
    ] is False
    attribution = evaluation["transport_gap_attribution"]["topics"][topic]
    assert attribution["unattributed_publisher_source_gap_ordinals"] == [1]


def test_source_limited_rejects_oversized_stall_at_allowed_ordinal() -> None:
    topic = "/lidar_detection/vehicle_detections"
    transport_metrics = source_limited_transport_metrics()
    transport_metrics[topic]["source_timestamp_gap_ms"][0] = 10_000.0
    transport_metrics[topic]["received_timestamp_gap_ms"][0] = 20_000.0

    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(timeout_ordinal=1),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=transport_metrics,
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"][
        "all_attributed_transport_gaps_within_semantic_plus_slack"
    ] is False
    attribution = evaluation["transport_gap_attribution"]["topics"][topic]
    assert [
        item["ordinal"]
        for item in attribution[
            "oversized_attributed_publisher_source_gaps"
        ]
    ] == [1]
    assert [
        item["ordinal"]
        for item in attribution["oversized_attributed_rmw_received_gaps"]
    ] == [1]
    assert any(
        "same-ordinal semantic gap plus 250.000 ms" in reason
        for reason in evaluation["blocking_reasons"]
    )


def test_source_limited_accepts_exact_transport_excess_boundary() -> None:
    topic = "/lidar_detection/vehicle_detections"
    transport_metrics = source_limited_transport_metrics()
    semantic_gap_ms = 100.0
    boundary_ms = (
        semantic_gap_ms + MONITOR.ATTRIBUTED_TRANSPORT_GAP_SLACK_MS
    )
    transport_metrics[topic]["source_timestamp_gap_ms"][0] = boundary_ms
    transport_metrics[topic]["received_timestamp_gap_ms"][0] = boundary_ms

    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=4,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(timeout_ordinal=1),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=transport_metrics,
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is True
    assert evaluation["checks"][
        "all_attributed_transport_gaps_within_semantic_plus_slack"
    ] is True
    assert evaluation["transport_gap_attribution"][
        "maximum_attributed_transport_excess_ms"
    ] == 250.0


def test_expected_source_frames_is_explicit_opt_in() -> None:
    evaluation = MONITOR.evaluate_source_limited_completion(
        expected_frames=3,
        expected_source_frames=None,
        strict_checks=strict_common_checks(),
        diagnostics=source_limited_diagnostic_report(),
        semantic_stamps={
            MONITOR.STAMP_REFERENCE_TOPIC: [
                100_000_000,
                200_000_000,
                400_000_000,
            ]
        },
        transport_metric_values=source_limited_transport_metrics(),
        semantic_gap_threshold_ms=150.0,
    )

    assert evaluation["complete"] is False
    assert evaluation["checks"]["expected_source_frames_explicit"] is False


def test_host_suspend_over_50ms_is_a_common_hard_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = iter(
        [
            {
                "monotonic_midpoint_ns": 1_000,
                "boottime_ns": 2_000,
                "boottime_minus_monotonic_ns": 1_000,
                "sampling_uncertainty_ns": 10,
            },
            {
                "monotonic_midpoint_ns": 2_000,
                "boottime_ns": 60_003_000,
                "boottime_minus_monotonic_ns": 60_001_000,
                "sampling_uncertainty_ns": 10,
            },
        ]
    )
    monkeypatch.setattr(
        MONITOR, "sample_host_suspend_clock_offset", lambda: next(samples)
    )
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="suspended", expected_frames=1
    )
    observe_one_exact_core_frame(accumulator)

    report = accumulator.report(
        bindings={"runtime_files_unchanged_during_monitor": True},
        termination={"reason": "test"},
    )

    assert report["timing"]["host_suspend_detection"][
        "host_suspend_detected"
    ] is True
    assert report["completion_checks"][
        "host_suspend_duration_within_50ms"
    ] is False
    assert report["accepted_complete_online_evidence"] is False
    assert report["completion_classification"] == "INCOMPLETE"


def test_runtime_file_mutation_blocks_strict_and_source_limited_completion() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="runtime-mutated", expected_frames=1
    )
    observe_one_exact_core_frame(accumulator)

    report = accumulator.report(
        bindings={"runtime_files_unchanged_during_monitor": False},
        termination={"reason": "test"},
    )

    assert report["completion_checks"]["runtime_files_unchanged"] is False
    assert report["strict_complete_online_evidence"] is False
    assert report["source_limited_complete_online_evidence"] is False
    assert report["accepted_complete_online_evidence"] is False


def test_transport_timing_separates_rmw_and_callback_delay_domains() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="transport-domains", expected_frames=2
    )
    topic = "/lidar_detection/vehicle_detection_map_poses"
    accumulator.observe_core(
        topic,
        generic_header_message(1_000_000_000),
        callback_entry_monotonic_ns=100_000_000,
        callback_entry_wall_time_ns=1_020_000_000,
        callback_finished_monotonic_ns=105_000_000,
        message_info=message_info(
            source_timestamp=1_000_000_000,
            received_timestamp=1_010_000_000,
            publication_sequence_number=1,
            reception_sequence_number=11,
        ),
    )
    accumulator.observe_core(
        topic,
        generic_header_message(2_000_000_000),
        callback_entry_monotonic_ns=500_000_000,
        callback_entry_wall_time_ns=1_700_000_000,
        callback_finished_monotonic_ns=660_000_000,
        message_info=message_info(
            source_timestamp=1_100_000_000,
            received_timestamp=1_400_000_000,
            publication_sequence_number=2,
            reception_sequence_number=12,
        ),
    )

    timing = accumulator.report(
        bindings={"fixture": True}, termination={"reason": "test"}
    )["topics"][topic]["transport_timing"]
    metrics = timing["metrics_ms"]
    assert metrics["source_timestamp_gap_ms"]["maximum"] == pytest.approx(100.0)
    assert metrics["received_timestamp_gap_ms"]["maximum"] == pytest.approx(390.0)
    assert metrics["callback_entry_gap_ms"]["maximum"] == pytest.approx(400.0)
    assert metrics["source_to_received_ms"]["maximum"] == pytest.approx(300.0)
    assert metrics["received_to_callback_entry_ms"]["maximum"] == pytest.approx(
        300.0
    )
    assert metrics["callback_work_ms"]["maximum"] == pytest.approx(160.0)
    events = timing["over_threshold_events"]
    assert events["bounded"] is True
    assert events["head_capacity"] == MONITOR.TRANSPORT_TIMING_EVENT_HEAD_CAPACITY
    assert events["tail_capacity"] == MONITOR.TRANSPORT_TIMING_EVENT_TAIL_CAPACITY
    assert events["total_event_count"] == 1
    event = events["head_events"][0]
    assert event["ordinal"] == 1
    assert event["stamp_ns"] == 2_000_000_000
    assert event["reasons"] == [
        "received_timestamp_gap_ms_over_threshold",
        "callback_entry_gap_ms_over_threshold",
        "source_to_received_ms_over_threshold",
        "received_to_callback_entry_ms_over_threshold",
        "callback_work_ms_over_threshold",
    ]
    assert event["previous_sample"]["publication_sequence_number"] == 1
    assert event["current_sample"]["publication_sequence_number"] == 2


def test_core_message_info_missing_or_zero_is_reported_and_fails_closed() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="missing-message-info", expected_frames=1
    )
    topic = "/lidar_detection/vehicle_detection_map_poses"
    accumulator.observe_core(
        topic,
        generic_header_message(1_000_000_000),
        callback_entry_monotonic_ns=10,
        callback_entry_wall_time_ns=20,
        callback_finished_monotonic_ns=11,
        message_info=message_info(
            source_timestamp=0,
            received_timestamp=0,
            publication_sequence_number=None,
            reception_sequence_number=None,
        ),
    )

    report = accumulator.report(
        bindings={"fixture": True}, termination={"reason": "test"}
    )
    timing = report["topics"][topic]["transport_timing"]
    assert timing["message_info"] == {
        "message_count": 1,
        "message_info_supplied_count": 1,
        "message_info_missing_count": 0,
        "source_timestamp_available_count": 0,
        "source_timestamp_unavailable_count": 1,
        "received_timestamp_available_count": 0,
        "received_timestamp_unavailable_count": 1,
        "publication_sequence_number_available_count": 0,
        "reception_sequence_number_available_count": 0,
    }
    assert timing["source_timestamp_complete"] is False
    assert timing["received_timestamp_complete"] is False
    assert (
        report["completion_checks"][
            "all_13_core_rmw_timestamps_valid_positive"
        ]
        is False
    )


def test_callback_entry_stall_is_observer_health_only() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="callback-stall", expected_frames=2
    )
    for frame_index in range(2):
        semantic_stamp = 1_000_000_000 + frame_index * 100_000_000
        for topic_index, (topic, kind) in enumerate(
            MONITOR.CORE_TOPIC_KINDS.items()
        ):
            source = 10_000_000_000 + frame_index * 100_000_000 + topic_index
            received = source + 1_000_000
            entry_monotonic = (
                100_000_000 + frame_index * 300_000_000 + topic_index
            )
            accumulator.observe_core(
                topic,
                core_message(kind, semantic_stamp),
                callback_entry_monotonic_ns=entry_monotonic,
                callback_entry_wall_time_ns=received + 1_000_000,
                callback_finished_monotonic_ns=entry_monotonic + 1_000_000,
                message_info=message_info(
                    source_timestamp=source,
                    received_timestamp=received,
                    publication_sequence_number=frame_index + 1,
                    reception_sequence_number=frame_index + 1,
                ),
            )

    report = accumulator.report(
        bindings={"fixture": True}, termination={"reason": "test"}
    )
    assert report["accepted_complete_online_evidence"] is True
    assert all(report["completion_checks"].values())
    for topic in MONITOR.CORE_TOPICS:
        timing = report["topics"][topic]["transport_timing"]
        assert timing["metrics_ms"]["callback_entry_gap_ms"][
            "over_threshold_count"
        ] == 1
        assert timing["metrics_ms"]["source_timestamp_gap_ms"][
            "over_threshold_count"
        ] == 0
        assert timing["metrics_ms"]["received_timestamp_gap_ms"][
            "over_threshold_count"
        ] == 0


def test_publisher_source_gap_fails_core_completion() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="publisher-gap", expected_frames=2
    )
    for frame_index in range(2):
        semantic_stamp = 1_000_000_000 + frame_index * 100_000_000
        for topic_index, (topic, kind) in enumerate(
            MONITOR.CORE_TOPIC_KINDS.items()
        ):
            source = 10_000_000_000 + frame_index * 200_000_000 + topic_index
            received = 20_000_000_000 + frame_index * 100_000_000 + topic_index
            entry_monotonic = (
                100_000_000 + frame_index * 100_000_000 + topic_index
            )
            accumulator.observe_core(
                topic,
                core_message(kind, semantic_stamp),
                callback_entry_monotonic_ns=entry_monotonic,
                callback_entry_wall_time_ns=received + 1_000_000,
                callback_finished_monotonic_ns=entry_monotonic + 1_000_000,
                message_info=message_info(
                    source_timestamp=source,
                    received_timestamp=received,
                    publication_sequence_number=frame_index + 1,
                    reception_sequence_number=frame_index + 1,
                ),
            )

    report = accumulator.report(
        bindings={"fixture": True}, termination={"reason": "test"}
    )
    assert report["completion_checks"][
        "all_13_core_rmw_timestamps_valid_positive"
    ] is True
    assert report["completion_checks"][
        "all_13_core_rmw_timestamps_unique_and_ordered"
    ] is True
    assert report["completion_checks"][
        "all_13_core_publisher_source_gaps_within_threshold"
    ] is False
    assert report["completion_checks"][
        "all_13_core_rmw_received_gaps_within_threshold"
    ] is True
    assert report["accepted_complete_online_evidence"] is False


def test_accumulator_rejects_nonfinite_latency_without_counting() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="fixture", expected_frames=1
    )
    topic = "/lidar_detection/segmentation_latency_ms"
    with pytest.raises(MONITOR.ContractError, match="finite"):
        accumulator.observe_core(topic, SimpleNamespace(data=math.nan))
    assert accumulator.counts[topic] == 0


def test_repeated_warn_diagnostics_use_one_bounded_rle_run() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="diagnostic-rle", expected_frames=10_000
    )
    topic = "/lidar_detection/segmentation_diagnostics"
    for ordinal in range(10_000):
        accumulator.observe_core(
            topic,
            diagnostic_message(
                1_000_000_000 + ordinal * 100_000_000,
                level=1,
                message="source frame mismatch observed",
                values={
                    "processed_sets": str(ordinal + 1),
                    "front_frame_mismatches": "1",
                },
            ),
            callback_entry_monotonic_ns=ordinal * 100_000_000,
            callback_entry_wall_time_ns=1_000_000_000 + ordinal * 100_000_000,
            callback_finished_monotonic_ns=ordinal * 100_000_000,
        )

    # Construct the diagnostic section directly; a complete report correctly
    # requires all 13 topics and is not the subject of this stress fixture.
    histogram = accumulator.diagnostic_histograms[topic]
    events = accumulator.diagnostic_full_event_logs[topic].report()
    runs = accumulator.diagnostic_run_logs[topic].report(
        additional_event=accumulator.diagnostic_active_runs[topic]
    )
    assert len(accumulator.diagnostic_level_sequences[topic]) == 10_000
    assert histogram == {1: 10_000}
    assert events["total_event_count"] == 1
    assert events["head_events"][0]["reasons"] == ["initial_status"]
    assert runs["total_event_count"] == 1
    assert runs["head_events"][0]["count"] == 10_000
    assert runs["head_events"][0]["first_ordinal"] == 0
    assert runs["head_events"][0]["last_ordinal"] == 9_999
    # Routine processed_sets changes do not duplicate the full status payload.
    encoded = json.dumps(
        {"events": events, "runs": runs}, separators=(",", ":")
    )
    assert len(encoded) < 20_000
    full_report = accumulator.report(
        bindings={"fixture": True}, termination={"reason": "stress-test"}
    )
    # The required 10k-entry level sequence remains, but repeated full WARN
    # statuses no longer inflate the artifact to hundreds of megabytes.
    assert len(json.dumps(full_report, separators=(",", ":"))) < 1_000_000


def test_diagnostic_full_snapshot_reasons_are_semantic_and_counter_driven() -> None:
    accumulator = MONITOR.EvidenceAccumulator(
        run_label="diagnostic-changes", expected_frames=4
    )
    topic = "/lidar_detection/segmentation_diagnostics"
    messages = (
        diagnostic_message(
            1,
            level=0,
            message="ok",
            values={"processed_sets": "1", "front_frame_mismatches": "0"},
        ),
        diagnostic_message(
            2,
            level=1,
            message="source mismatch",
            values={"processed_sets": "2", "front_frame_mismatches": "0"},
        ),
        diagnostic_message(
            3,
            level=1,
            message="source mismatch",
            values={"processed_sets": "3", "front_frame_mismatches": "1"},
        ),
        diagnostic_message(
            4,
            level=1,
            message="source mismatch persists",
            values={"processed_sets": "4", "front_frame_mismatches": "1"},
        ),
    )
    for ordinal, message in enumerate(messages):
        accumulator.observe_core(
            topic,
            message,
            callback_entry_monotonic_ns=ordinal,
            callback_entry_wall_time_ns=1_000_000_000 + ordinal,
            callback_finished_monotonic_ns=ordinal,
        )

    events = accumulator.diagnostic_full_event_logs[topic].report()[
        "head_events"
    ]
    assert [event["reasons"] for event in events] == [
        ["initial_status"],
        ["level_transition", "message_change"],
        ["critical_counter_change"],
        ["message_change"],
    ]
    assert events[2]["full_statuses"][0]["values"] == {
        "front_frame_mismatches": "1",
        "processed_sets": "3",
    }


def test_bounded_event_log_retains_head_tail_and_hashes_omitted_middle() -> None:
    log = MONITOR.BoundedEventLog(head_capacity=2, tail_capacity=2)
    for ordinal in range(10):
        log.append(
            {
                "ordinal": ordinal,
                "stamp_ns": ordinal * 100,
                "reasons": ["critical_counter_change"],
                "signature_sha256": f"{ordinal:064x}",
                "full_statuses": [{"counter": ordinal}],
            }
        )
    report = log.report()

    assert report["bounded"] is True
    assert report["total_event_count"] == 10
    assert report["stored_event_count"] == 4
    assert report["omitted_middle_event_count"] == 6
    assert [event["ordinal"] for event in report["head_events"]] == [0, 1]
    assert [event["ordinal"] for event in report["tail_events"]] == [8, 9]
    assert report["first_omitted_middle_event"]["ordinal"] == 2
    assert report["last_omitted_middle_event"]["ordinal"] == 7
    assert len(report["canonical_event_stream_sha256"]) == 64
    assert report["reason_histogram"] == {"critical_counter_change": 10}


def test_atomic_json_write_has_no_partial_file(tmp_path: Path) -> None:
    output = tmp_path / "evidence.json"
    MONITOR.atomic_write_json(output, {"complete": True, "frames": [1, 2]})

    assert json.loads(output.read_text(encoding="utf-8")) == {
        "complete": True,
        "frames": [1, 2],
    }
    assert list(tmp_path.glob(".*.tmp")) == []


def test_ros_node_keeps_subscription_references_off_read_only_property() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "self.subscriptions =" not in source
    assert "self._evidence_subscriptions = []" in source
    assert source.count("self._evidence_subscriptions.append(") == 2
    assert "self.make_core_callback(topic)" in source
    assert "def callback(message: Any, message_info: Mapping[str, Any])" in source
    assert "lambda message, message_info" not in source
    assert "def observe_gt(\n            self, message: Any, message_info:" in source
    assert source.count(
        "callback_entry_monotonic_ns, callback_entry_wall_time_ns = ("
    ) == 2
    assert "rclpy.spin(node)" in source
    assert "MultiThreadedExecutor" not in source
