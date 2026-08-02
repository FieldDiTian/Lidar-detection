import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.run_stage_b_windows as runner
from scripts.run_stage_b_windows import (
    BagSummary,
    BagTopicSummary,
    EPOCH_CLEANUP_TOPICS,
    OUTPUT_TOPICS,
    RAW_TOPICS,
    REVIEW_RAW_TOPICS,
    STAGE_C_OUTPUT_TOPICS,
    Window,
    _build_replay_plan,
    _capture_report,
    _confirm_decoded_player_resumed,
    _decoded_endpoints_ready,
    _pipeline_endpoints_ready,
    _pipeline_launch_command,
    _pipeline_output_topics,
    _runtime_package_provenance,
    _requires_backward_clock_observation,
    _segmentation_config_provenance,
    _stage_c_endpoints_ready,
    _stage_b_launch_command,
    _target_tracking_config_provenance,
    _vehicle_detection_config_provenance,
    _verify_result_counts,
    argument_parser,
    main,
    parse_window,
)


RUN1_RAW_START_NS = 1_785_083_352_701_183_774
RUN1_RAW_DURATION_NS = 1_663_152_001_242
RUN1_DECODED_START_NS = 1_785_083_375_421_596_000
RUN1_DECODED_DURATION_NS = 1_647_280_357_143


def _input_summary(
    uri: str,
    start_ns: int,
    duration_ns: int,
    *,
    decoded_count: int | None = None,
) -> BagSummary:
    if decoded_count is None:
        topics = {
            topic: BagTopicSummary(message_type, 100, "cdr")
            for topic, message_type in runner.RAW_TOPIC_TYPES.items()
        }
    else:
        topics = {
            topic: BagTopicSummary(
                runner.POINTCLOUD2_TYPE, decoded_count, "cdr"
            )
            for topic in runner.DECODED_TOPICS
        }
    return BagSummary(
        uri=uri,
        storage_identifier="mcap",
        start_ns=start_ns,
        duration_ns=duration_ns,
        message_count=sum(topic.message_count for topic in topics.values()),
        topics=topics,
    )


def _run1_plan(*windows: Window) -> runner.ReplayPlan:
    return _build_replay_plan(
        _input_summary(
            "/bags/run_1/raw.mcap",
            RUN1_RAW_START_NS,
            RUN1_RAW_DURATION_NS,
        ),
        _input_summary(
            "/bags/run_1/decoded",
            RUN1_DECODED_START_NS,
            RUN1_DECODED_DURATION_NS,
            decoded_count=16_474,
        ),
        windows,
    )


def _runtime_package_fixture(
    tmp_path: Path, *, include_stage_c: bool = False
) -> dict:
    prefix = tmp_path / "install" / "lidar_detection"
    binary_directory = prefix / "lib" / "lidar_detection"
    binary_directory.mkdir(parents=True)
    executables = {}
    payloads = [
        ("segmentation_node", b"segmentation"),
        ("vehicle_detection_node", b"vehicle detection"),
    ]
    if include_stage_c:
        payloads.append(("target_tracking_node", b"target tracking"))
    for name, payload in payloads:
        path = binary_directory / name
        path.write_bytes(payload)
        executables[name] = {
            "invoked_path": str(path),
            "resolved_path": str(path),
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "hash_kind": "full-file SHA-256",
        }
    return {
        "package": "lidar_detection",
        "package_prefix": str(prefix),
        "resolution_command": [
            "ros2",
            "pkg",
            "prefix",
            "lidar_detection",
        ],
        "executables": executables,
    }


def test_runtime_package_provenance_hashes_resolved_executables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _runtime_package_fixture(tmp_path)

    def fake_run(command, **kwargs):
        assert command == ["ros2", "pkg", "prefix", "lidar_detection"]
        assert kwargs == {
            "check": True,
            "capture_output": True,
            "text": True,
        }
        return SimpleNamespace(
            stdout=expected["package_prefix"] + "\n"
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert _runtime_package_provenance() == expected


def test_stage_c_runtime_provenance_adds_exact_tracker_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _runtime_package_fixture(tmp_path, include_stage_c=True)

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda command, **kwargs: SimpleNamespace(
            stdout=expected["package_prefix"] + "\n"
        ),
    )

    assert _runtime_package_provenance("stage-c") == expected


def test_run1_metadata_preserves_ready160_time_contract() -> None:
    plan = _run1_plan(parse_window("1261.08:16.0"))
    window = plan.windows[0]
    assert window.raw_offset_s == pytest.approx(1271.0)
    assert window.decoded_nominal_start_ns == 1_785_084_636_501_596_000
    assert window.pause_clock_ns == 1_785_084_636_626_596_000
    assert window.raw_duration_s == pytest.approx(31.0, abs=1.0e-6)
    assert window.expected_frames == 160
    raw_start = RUN1_RAW_START_NS / 1.0e9 + window.raw_offset_s
    decoded_start = (
        RUN1_DECODED_START_NS / 1.0e9 + window.decoded_offset_s
    )
    assert decoded_start - raw_start == pytest.approx(12.800412, abs=1.0e-6)
    ready120 = _run1_plan(parse_window("1261.98:12.0")).windows[0]
    assert ready120.raw_duration_s == pytest.approx(
        27.0, abs=1.0e-6
    )
    assert ready120.expected_frames == 120


def test_run2_epoch_is_resolved_even_when_decoded_starts_before_raw() -> None:
    raw = _input_summary(
        "/bags/run_2/raw.mcap",
        1_785_088_977_420_039_891,
        1_550_039_076_930,
    )
    decoded = _input_summary(
        "/bags/run_2/decoded",
        1_785_088_901_505_710_000,
        1_600_000_000_000,
        decoded_count=16_001,
    )
    plan = _build_replay_plan(raw, decoded, [parse_window("100:12")])
    window = plan.windows[0]

    assert decoded.start_ns < raw.start_ns
    assert plan.overlap_fraction > 0.98
    assert window.raw_offset_s == pytest.approx(11.285258109)
    assert window.decoded_nominal_start_ns == 1_785_089_001_505_710_000
    assert window.raw_duration_s == pytest.approx(27.0)
    assert window.expected_frames == 120


def test_window_requires_raw_prefill_and_postroll_coverage() -> None:
    raw = _input_summary(
        "/bags/run_2/raw.mcap",
        1_785_088_977_420_039_891,
        1_550_039_076_930,
    )
    decoded = _input_summary(
        "/bags/run_2/decoded",
        1_785_088_901_505_710_000,
        1_600_000_000_000,
        decoded_count=16_001,
    )
    with pytest.raises(RuntimeError, match="lacks raw prefill/postroll"):
        _build_replay_plan(raw, decoded, [parse_window("80:12")])


@pytest.mark.parametrize(
    "value",
    ["bad", "-1:2", "1:0", "nan:1", "1:nan"],
)
def test_invalid_windows_fail_closed(value: str) -> None:
    with pytest.raises(Exception):
        parse_window(value)


def test_window_range_is_checked_against_supplied_decoded_metadata() -> None:
    with pytest.raises(RuntimeError, match="extends beyond decoded bag"):
        _run1_plan(parse_window("2000:1"))


def test_replay_plan_rejects_nonoverlapping_or_obviously_mismatched_bags() -> None:
    raw = _input_summary("/bags/raw", 1_000_000_000_000, 1_000_000_000_000)
    no_overlap = _input_summary(
        "/bags/decoded-future",
        3_000_000_000_000,
        1_000_000_000_000,
        decoded_count=10_001,
    )
    with pytest.raises(RuntimeError, match="no timestamp overlap"):
        _build_replay_plan(raw, no_overlap, [parse_window("20:12")])

    ten_percent_overlap = _input_summary(
        "/bags/decoded-wrong-run",
        1_900_000_000_000,
        1_000_000_000_000,
        decoded_count=10_001,
    )
    with pytest.raises(RuntimeError, match="obviously mismatched"):
        _build_replay_plan(raw, ten_percent_overlap, [parse_window("20:12")])


def test_replay_plan_rejects_three_lidar_type_and_count_drift() -> None:
    raw = _input_summary("/bags/raw", 1_000_000_000_000, 1_000_000_000_000)
    decoded = _input_summary(
        "/bags/decoded",
        1_010_000_000_000,
        980_000_000_000,
        decoded_count=9_801,
    )
    wrong_type_topics = dict(decoded.topics)
    wrong_type_topics[runner.DECODED_TOPICS[0]] = BagTopicSummary(
        "sensor_msgs/msg/LaserScan", 9_801, "cdr"
    )
    wrong_type = replace(decoded, topics=wrong_type_topics)
    with pytest.raises(RuntimeError, match="wrong_types"):
        _build_replay_plan(raw, wrong_type, [parse_window("20:12")])

    unequal_topics = dict(decoded.topics)
    unequal_topics[runner.DECODED_TOPICS[-1]] = BagTopicSummary(
        runner.POINTCLOUD2_TYPE, 9_800, "cdr"
    )
    unequal = replace(decoded, topics=unequal_topics)
    with pytest.raises(RuntimeError, match="message counts differ"):
        _build_replay_plan(raw, unequal, [parse_window("20:12")])

    missing_topics = dict(decoded.topics)
    missing_topics.pop(runner.DECODED_TOPICS[1])
    missing = replace(decoded, topics=missing_topics)
    with pytest.raises(RuntimeError, match="missing"):
        _build_replay_plan(raw, missing, [parse_window("20:12")])

    extra_topics = dict(decoded.topics)
    extra_topics["/clock"] = BagTopicSummary(
        "rosgraph_msgs/msg/Clock", 9_801, "cdr"
    )
    extra = replace(decoded, topics=extra_topics)
    with pytest.raises(RuntimeError, match="unexpected"):
        _build_replay_plan(raw, extra, [parse_window("20:12")])


def _metadata(count: int) -> dict:
    topic_counts = [
        {
            "topic_metadata": {"name": topic},
            "message_count": count,
        }
        for topic in OUTPUT_TOPICS
    ]
    topic_counts.append(
        {
            "topic_metadata": {"name": "/clock"},
            "message_count": 100,
        }
    )
    return {
        "rosbag2_bagfile_information": {
            "topics_with_message_count": topic_counts
        }
    }


def test_result_accounting_requires_every_output_topic(
    tmp_path: Path,
) -> None:
    output = tmp_path / "result"
    output.mkdir()
    import yaml

    (output / "metadata.yaml").write_text(
        yaml.safe_dump(_metadata(160)), encoding="utf-8"
    )
    counts = _verify_result_counts(output, 160)
    assert all(counts[topic] == 160 for topic in OUTPUT_TOPICS)

    document = _metadata(160)
    document["rosbag2_bagfile_information"][
        "topics_with_message_count"
    ][0]["message_count"] = 159
    (output / "metadata.yaml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="topic accounting"):
        _verify_result_counts(output, 160)


class _LostReply:
    def done(self) -> bool:
        return False


class _PlayerState:
    def __init__(self, paused: bool) -> None:
        self.paused = paused


class _Controller:
    def __init__(self, paused: bool) -> None:
        self.paused = paused

    def call(self, service_name, service_type, timeout_s):
        assert service_name == "/stage_b_lidar_player/is_paused"
        assert timeout_s == pytest.approx(5.0)
        return _PlayerState(self.paused)


def test_lost_resume_reply_is_accepted_only_when_player_is_running(
    tmp_path: Path,
) -> None:
    log = tmp_path / "decoded.log"
    log.write_text("no resume evidence\n", encoding="utf-8")
    _confirm_decoded_player_resumed(_Controller(False), _LostReply(), log)

    with pytest.raises(RuntimeError, match="failed to resume"):
        _confirm_decoded_player_resumed(_Controller(True), _LostReply(), log)


class _Endpoint:
    def __init__(self, node_name: str, node_namespace: str = "/") -> None:
        self.node_name = node_name
        self.node_namespace = node_namespace


class _Graph:
    def __init__(
        self,
        missing_publisher_topic: str | None = None,
        missing_subscription_topic: str | None = None,
    ) -> None:
        self.missing_publisher_topic = missing_publisher_topic
        self.missing_subscription_topic = missing_subscription_topic

    def get_publishers_info_by_topic(self, topic: str):
        if topic == self.missing_publisher_topic:
            return []
        return [_Endpoint("stage_b_lidar_player")]

    def get_subscriptions_info_by_topic(self, topic: str):
        if topic == self.missing_subscription_topic:
            return []
        return [_Endpoint("laguna_segmentation")]


def test_decoded_endpoint_readiness_requires_every_player_publisher() -> None:
    assert _decoded_endpoints_ready(_Graph())
    assert not _decoded_endpoints_ready(
        _Graph(missing_publisher_topic="/luminar_right/points")
    )
    assert not _decoded_endpoints_ready(
        _Graph(missing_subscription_topic="/luminar_left/points")
    )


class _StageCGraph:
    def __init__(self, missing_node: str | None = None) -> None:
        self.missing_node = missing_node

    def get_publishers_info_by_topic(self, topic: str):
        names = {
            "/lidar_detection/clustered_non_ground_points": [
                "laguna_segmentation"
            ],
            "/lidar_detection/vehicle_detections": [
                "laguna_vehicle_detection"
            ],
        }
        return [
            _Endpoint(name)
            for name in names.get(topic, [])
            if name != self.missing_node
        ]

    def get_subscriptions_info_by_topic(self, topic: str):
        names = {
            "/lidar_detection/clustered_non_ground_points": [
                "laguna_vehicle_detection"
            ],
            "/lidar_detection/vehicle_detections": [
                "laguna_target_tracking"
            ],
        }
        return [
            _Endpoint(name)
            for name in names.get(topic, [])
            if name != self.missing_node
        ]


def test_stage_c_readiness_requires_complete_a_to_b_to_c_graph() -> None:
    assert _stage_c_endpoints_ready(_StageCGraph())
    for missing in (
        "laguna_segmentation",
        "laguna_vehicle_detection",
        "laguna_target_tracking",
    ):
        assert not _stage_c_endpoints_ready(_StageCGraph(missing))
    assert _pipeline_endpoints_ready(_Graph(), "stage-b")
    assert not _pipeline_endpoints_ready(_Graph(), "stage-c")


def test_default_cli_preserves_exact_installed_launch_command() -> None:
    arguments = argument_parser().parse_args(
        [
            "--raw-bag",
            "raw",
            "--decoded-bag",
            "decoded",
            "--output",
            "output",
            "--window",
            "214:12",
        ]
    )
    assert arguments.segmentation_config is None
    assert arguments.stage_b_config is None
    assert arguments.stage_c_config is None
    assert arguments.minimum_ground_pair_distance_m_override is None
    assert arguments.pipeline == "stage-b"
    assert arguments.execution_mode == "standalone"
    assert arguments.output_report is None
    assert arguments.log_directory is None
    assert arguments.active_replay_rate == 1.0
    assert arguments.decoded_head_start_wall_s == 0.0
    assert arguments.expected_epoch_resets == 0
    assert arguments.live_only is False
    assert arguments.include_review_topics is False
    assert _stage_b_launch_command(
        _segmentation_config_provenance(None)
    ) == (
        "ros2",
        "launch",
        "lidar_detection",
        "laguna_detection.launch.py",
        "use_sim_time:=true",
    )


@pytest.mark.parametrize("value", ("0", "-0.1", "nan", "inf", "bad"))
def test_active_replay_rate_rejects_non_positive_or_non_finite(
    value: str,
) -> None:
    with pytest.raises(SystemExit):
        argument_parser().parse_args(
            [
                "--raw-bag",
                "raw",
                "--decoded-bag",
                "decoded",
                "--output",
                "output",
                "--window",
                "214:12",
                "--active-replay-rate",
                value,
            ]
        )


@pytest.mark.parametrize("value", ("-0.1", "nan", "inf", "bad"))
def test_decoded_head_start_rejects_negative_or_non_finite(
    value: str,
) -> None:
    with pytest.raises(SystemExit):
        argument_parser().parse_args(
            [
                "--raw-bag",
                "raw",
                "--decoded-bag",
                "decoded",
                "--output",
                "output",
                "--window",
                "214:12",
                "--decoded-head-start-wall-s",
                value,
            ]
        )


def test_expected_epoch_resets_accepts_non_negative_integer() -> None:
    arguments = argument_parser().parse_args(
        [
            "--raw-bag",
            "raw",
            "--decoded-bag",
            "decoded",
            "--output",
            "output",
            "--window",
            "214:12",
            "--expected-epoch-resets",
            "3",
        ]
    )
    assert arguments.expected_epoch_resets == 3


@pytest.mark.parametrize("value", ("-1", "1.0", "+1", "bad"))
def test_expected_epoch_resets_rejects_non_integer(value: str) -> None:
    with pytest.raises(SystemExit):
        argument_parser().parse_args(
            [
                "--raw-bag",
                "raw",
                "--decoded-bag",
                "decoded",
                "--output",
                "output",
                "--window",
                "214:12",
                "--expected-epoch-resets",
                value,
            ]
        )


def test_repeated_epoch_accounting_allows_only_cleanup_samples(
    tmp_path: Path,
) -> None:
    output = tmp_path / "result"
    output.mkdir()
    import yaml

    document = _metadata(40)
    topic_counts = document["rosbag2_bagfile_information"][
        "topics_with_message_count"
    ]
    by_topic = {
        item["topic_metadata"]["name"]: item for item in topic_counts
    }
    for topic in EPOCH_CLEANUP_TOPICS:
        by_topic[topic]["message_count"] = 43
    (output / "metadata.yaml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )

    counts = _verify_result_counts(
        output, 40, expected_epoch_resets=3
    )
    assert all(counts[topic] == 43 for topic in EPOCH_CLEANUP_TOPICS)
    with pytest.raises(RuntimeError, match="topic accounting"):
        _verify_result_counts(output, 40)

    by_topic[OUTPUT_TOPICS[0]]["message_count"] = 43
    (output / "metadata.yaml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="topic accounting"):
        _verify_result_counts(
            output, 40, expected_epoch_resets=3
        )


def test_decoded_player_uses_explicit_active_replay_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    class FakeManagedProcess:
        def __init__(self, command, log_path, environment):
            captured["command"] = tuple(command)

    monkeypatch.setattr(runner, "ManagedProcess", FakeManagedProcess)
    window = _run1_plan(parse_window("214:1")).windows[0]
    runner._start_decoded_player(
        window,
        tmp_path / "decoded",
        tmp_path / "qos.yaml",
        tmp_path / "decoded.log",
        {"ROS_DOMAIN_ID": "181"},
        0.05,
    )

    command = captured["command"]
    rate_index = command.index("--rate")
    assert command[rate_index + 1] == "0.05"


def test_default_rate_does_not_require_raw_player_set_rate_service() -> None:
    source = (ROOT / "scripts" / "run_stage_b_windows.py").read_text(
        encoding="utf-8"
    )
    assert "if active_replay_rate != 1.0:" in source
    assert source.index("if active_replay_rate != 1.0:") < source.index(
        'controller.set_player_rate(\n'
        '                    "/stage_b_raw_player/set_rate"'
    )


def test_repeated_or_earlier_window_waits_for_new_clock_epoch() -> None:
    assert _requires_backward_clock_observation(2_000, 1_000)
    assert _requires_backward_clock_observation(2_000, 2_000)
    assert not _requires_backward_clock_observation(1_000, 2_000)
    assert not _requires_backward_clock_observation(None, 2_000)


@pytest.mark.parametrize("value", ("-0.001", "nan", "inf", "-inf", "bad"))
def test_ground_pair_override_cli_rejects_non_finite_or_negative(
    value: str,
) -> None:
    with pytest.raises(SystemExit):
        argument_parser().parse_args(
            [
                "--raw-bag",
                "raw",
                "--decoded-bag",
                "decoded",
                "--output",
                "output",
                "--window",
                "214:12",
                "--minimum-ground-pair-distance-m-override",
                value,
            ]
        )


@pytest.mark.parametrize("value", ("0", "0.005", "5"))
def test_ground_pair_override_cli_accepts_finite_non_negative(
    value: str,
) -> None:
    arguments = argument_parser().parse_args(
        [
            "--raw-bag",
            "raw",
            "--decoded-bag",
            "decoded",
            "--output",
            "output",
            "--window",
            "214:12",
            "--minimum-ground-pair-distance-m-override",
            value,
        ]
    )

    assert arguments.minimum_ground_pair_distance_m_override == pytest.approx(
        float(value)
    )


def test_ground_pair_override_is_launched_and_bound_in_capture_report(
    tmp_path: Path,
) -> None:
    stage_a_config = tmp_path / "stage_a.yaml"
    stage_b_config = tmp_path / "stage_b.yaml"
    stage_a_config.write_text("stage_a\n", encoding="utf-8")
    stage_b_config.write_text("stage_b\n", encoding="utf-8")
    stage_a = _segmentation_config_provenance(stage_a_config)
    stage_b = _vehicle_detection_config_provenance(stage_b_config)
    arguments = SimpleNamespace(
        repository=tmp_path / "repo",
        output=tmp_path / "capture",
        raw_bag=tmp_path / "raw",
        decoded_bag=tmp_path / "decoded",
        window=[parse_window("214:12")],
        minimum_ground_pair_distance_m_override=0.005,
    )

    report = _capture_report(
        arguments,
        stage_a,
        stage_b,
        runtime_package=_runtime_package_fixture(tmp_path),
    )

    assert report["runtime_binding"]["segmentation_config"] == stage_a
    assert report["runtime_binding"]["stage_a_parameter_overrides"] == {
        runner.GROUND_PAIR_DISTANCE_PARAMETER: pytest.approx(0.005)
    }
    assert report["runtime_binding"]["launch_command"][-1] == (
        "minimum_ground_pair_distance_m_override:=0.005"
    )
    assert _stage_b_launch_command(stage_a, stage_b, 0.0)[-1] == (
        "minimum_ground_pair_distance_m_override:=0.0"
    )


def _load_segmentation_launch_module():
    path = ROOT / "launch" / "laguna_segmentation.launch.py"
    specification = importlib.util.spec_from_file_location(
        "laguna_segmentation_override_launch", path
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class _LaunchValue:
    def __init__(self, value: str) -> None:
        self.value = value

    def perform(self, context) -> str:
        del context
        return self.value


def test_segmentation_launch_appends_typed_override_after_canonical_yaml() -> None:
    launch_module = _load_segmentation_launch_module()

    default_parameters = launch_module._segmentation_parameters(
        object(), "canonical.yaml", "true", _LaunchValue("")
    )
    guarded_parameters = launch_module._segmentation_parameters(
        object(), "canonical.yaml", "true", _LaunchValue("0.005")
    )

    assert default_parameters == [
        "canonical.yaml",
        {"use_sim_time": "true"},
    ]
    assert guarded_parameters[:2] == default_parameters
    override = guarded_parameters[2]
    assert set(override) == {launch_module.GROUND_PAIR_DISTANCE_PARAMETER}
    parameter_value = override[launch_module.GROUND_PAIR_DISTANCE_PARAMETER]
    assert parameter_value.value_type is float
    assert parameter_value.value == pytest.approx(0.005)
    declared_arguments = {
        action.name
        for action in launch_module.generate_launch_description().entities
        if action.__class__.__name__ == "DeclareLaunchArgument"
    }
    assert "minimum_ground_pair_distance_m_override" in declared_arguments


@pytest.mark.parametrize("value", ("-0.001", "nan", "inf", "bad"))
def test_segmentation_launch_rejects_invalid_direct_override(value: str) -> None:
    launch_module = _load_segmentation_launch_module()

    with pytest.raises(ValueError, match="finite, non-negative"):
        launch_module._segmentation_parameters(
            object(), "canonical.yaml", "true", _LaunchValue(value)
        )


def test_live_only_cli_needs_no_result_bag_path() -> None:
    arguments = argument_parser().parse_args(
        [
            "--raw-bag",
            "raw",
            "--decoded-bag",
            "decoded",
            "--log-directory",
            "/tmp/laguna-live-test",
            "--window",
            "526:60",
            "--live-only",
            "--include-review-topics",
        ]
    )

    assert arguments.output is None
    assert arguments.log_directory == Path("/tmp/laguna-live-test")
    assert arguments.live_only is True
    assert arguments.include_review_topics is True


def test_review_raw_player_uses_existing_transient_local_qos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    class FakeManagedProcess:
        def __init__(self, command, log_path, environment):
            captured["command"] = tuple(command)
            captured["log_path"] = log_path
            captured["environment"] = environment

    monkeypatch.setattr(runner, "ManagedProcess", FakeManagedProcess)
    qos_path = tmp_path / "replay_qos.yaml"
    window = _run1_plan(parse_window("526:60")).windows[0]
    runner._start_raw_player(
        window,
        tmp_path / "raw.mcap",
        tmp_path / "raw.log",
        {"ROS_DOMAIN_ID": "181"},
        RAW_TOPICS + REVIEW_RAW_TOPICS,
        qos_path,
    )

    command = captured["command"]
    qos_index = command.index("--qos-profile-overrides-path")
    assert command[qos_index + 1] == str(qos_path)
    topics_index = command.index("--topics")
    assert command[topics_index + 1 : topics_index + 1 + len(RAW_TOPICS)] == (
        RAW_TOPICS
    )
    assert set(REVIEW_RAW_TOPICS).issubset(command[topics_index + 1 :])


def test_explicit_segmentation_config_is_resolved_hashed_and_launched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_config = tmp_path / "real params.yaml"
    payload = b"laguna_segmentation:\\n  ros__parameters: {}\\n"
    real_config.write_bytes(payload)
    link = tmp_path / "candidate.yaml"
    link.symlink_to(real_config)
    monkeypatch.chdir(tmp_path)

    provenance = _segmentation_config_provenance(
        Path("candidate.yaml")
    )
    assert provenance == {
        "selection": "explicit_override",
        "original_path": "candidate.yaml",
        "resolved_path": str(real_config.resolve()),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "hash_kind": "full-file SHA-256",
    }
    assert _stage_b_launch_command(provenance) == (
        "ros2",
        "launch",
        "lidar_detection",
        "laguna_detection.launch.py",
        "use_sim_time:=true",
        f"stage_a_params_file:={real_config.resolve()}",
    )


def test_explicit_stage_b_config_is_resolved_hashed_and_launched(
    tmp_path: Path,
) -> None:
    stage_b_config = tmp_path / "stage b params.yaml"
    payload = (
        b"laguna_vehicle_detection:\\n  ros__parameters:\\n"
        b"    postprocess:\\n      oriented_iou_threshold: 0.1\\n"
    )
    stage_b_config.write_bytes(payload)
    segmentation = _segmentation_config_provenance(None)
    provenance = _vehicle_detection_config_provenance(stage_b_config)

    assert provenance["resolved_path"] == str(stage_b_config.resolve())
    assert provenance["sha256"] == hashlib.sha256(payload).hexdigest()
    assert _stage_b_launch_command(segmentation, provenance)[-1] == (
        f"stage_b_params_file:={stage_b_config.resolve()}"
    )


def test_stage_c_pipeline_uses_integrated_launch_and_all_hashed_configs(
    tmp_path: Path,
) -> None:
    paths = [
        tmp_path / "stage_a.yaml",
        tmp_path / "stage_b.yaml",
        tmp_path / "stage_c.yaml",
    ]
    for path in paths:
        path.write_text("parameters\n", encoding="utf-8")
    stage_a = _segmentation_config_provenance(paths[0])
    stage_b = _vehicle_detection_config_provenance(paths[1])
    stage_c = _target_tracking_config_provenance(paths[2])

    assert _pipeline_launch_command(
        "stage-c", stage_a, stage_b, stage_c
    ) == (
        "ros2",
        "launch",
        "lidar_detection",
        "laguna_tracking.launch.py",
        "use_sim_time:=true",
        f"stage_a_params_file:={paths[0].resolve()}",
        f"stage_b_params_file:={paths[1].resolve()}",
        f"stage_c_params_file:={paths[2].resolve()}",
    )
    assert _pipeline_output_topics("stage-c") == (
        OUTPUT_TOPICS + STAGE_C_OUTPUT_TOPICS
    )
    forbidden = {
        "/lidar_detection/tracked_vehicles_prediction",
        "/lidar_detection/primary_track_odometry",
        "/lidar_detection/tracked_vehicles_low_latency",
        "/lidar_detection/tracked_vehicles_ui_selected",
    }
    assert forbidden.isdisjoint(_pipeline_output_topics("stage-c"))


def test_stage_c_composed_launch_is_explicit_and_preserves_all_parameters(
    tmp_path: Path,
) -> None:
    paths = [
        tmp_path / "stage_a.yaml",
        tmp_path / "stage_b.yaml",
        tmp_path / "stage_c.yaml",
    ]
    for path in paths:
        path.write_text("parameters\n", encoding="utf-8")
    stage_a = _segmentation_config_provenance(paths[0])
    stage_b = _vehicle_detection_config_provenance(paths[1])
    stage_c = _target_tracking_config_provenance(paths[2])

    assert _pipeline_launch_command(
        "stage-c", stage_a, stage_b, stage_c, "composed"
    ) == (
        "ros2",
        "launch",
        "lidar_detection",
        "laguna_tracking_composed.launch.py",
        "use_sim_time:=true",
        f"stage_a_params_file:={paths[0].resolve()}",
        f"stage_b_params_file:={paths[1].resolve()}",
        f"stage_c_params_file:={paths[2].resolve()}",
    )
    with pytest.raises(
        ValueError, match="composed execution requires --pipeline stage-c"
    ):
        _pipeline_launch_command(
            "stage-b", stage_a, stage_b, stage_c, "composed"
        )


def test_composed_runtime_provenance_hashes_components_and_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "install" / "lidar_detection"
    library_directory = prefix / "lib"
    launch_directory = prefix / "share" / "lidar_detection" / "launch"
    registry_directory = (
        prefix
        / "share"
        / "ament_index"
        / "resource_index"
        / "rclcpp_components"
    )
    container_prefix = tmp_path / "install" / "rclcpp_components"
    container_directory = (
        container_prefix / "lib" / "rclcpp_components"
    )
    library_directory.mkdir(parents=True)
    launch_directory.mkdir(parents=True)
    registry_directory.mkdir(parents=True)
    container_directory.mkdir(parents=True)
    payloads = {
        "segmentation_component": b"segmentation component",
        "vehicle_detection_component": b"vehicle detection component",
        "target_tracking_component": b"target tracking component",
    }
    for name, payload in payloads.items():
        (library_directory / f"lib{name}.so").write_bytes(payload)
    launch_payload = b"composed launch"
    launch_path = launch_directory / "laguna_tracking_composed.launch.py"
    launch_path.write_bytes(launch_payload)
    registry_payload = (
        b"lidar_detection::LagunaSegmentationNode;"
        b"lib/libsegmentation_component.so\n"
        b"lidar_detection::VehicleDetectionNode;"
        b"lib/libvehicle_detection_component.so\n"
        b"lidar_detection::TargetTrackingNode;"
        b"lib/libtarget_tracking_component.so\n"
    )
    registry_path = registry_directory / "lidar_detection"
    registry_path.write_bytes(registry_payload)
    container_payload = b"component container mt"
    container_path = container_directory / "component_container_mt"
    container_path.write_bytes(container_payload)

    def fake_package_prefix(command, **kwargs):
        assert kwargs == {
            "check": True,
            "capture_output": True,
            "text": True,
        }
        if command[-1] == "lidar_detection":
            return SimpleNamespace(stdout=str(prefix) + "\n")
        assert command[-1] == "rclcpp_components"
        return SimpleNamespace(stdout=str(container_prefix) + "\n")

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        fake_package_prefix,
    )
    provenance = _runtime_package_provenance("stage-c", "composed")

    assert provenance["executables"] == {}
    container = provenance["component_container"]
    assert container["package"] == "rclcpp_components"
    assert container["executable"] == "component_container_mt"
    assert container["name"] == "laguna_detection_pipeline_mt"
    assert container["executable_identity"]["sha256"] == hashlib.sha256(
        container_payload
    ).hexdigest()
    assert set(provenance["components"]) == set(payloads)
    for name, payload in payloads.items():
        identity = provenance["components"][name]
        assert identity["sha256"] == hashlib.sha256(payload).hexdigest()
        assert identity["plugin"] == runner.COMPONENT_PLUGINS[name]
        assert identity["registry_library"] == f"lib/lib{name}.so"
    registry = provenance["component_registry"]
    assert registry["sha256"] == hashlib.sha256(
        registry_payload
    ).hexdigest()
    assert registry["mappings"] == {
        plugin: f"lib/lib{name}.so"
        for name, plugin in runner.COMPONENT_PLUGINS.items()
    }
    launch_identity = provenance["launch_files"][
        "laguna_tracking_composed.launch.py"
    ]
    assert launch_identity["sha256"] == hashlib.sha256(
        launch_payload
    ).hexdigest()


def test_composed_runtime_provenance_rejects_registry_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "install" / "lidar_detection"
    registry = (
        prefix
        / "share"
        / "ament_index"
        / "resource_index"
        / "rclcpp_components"
        / "lidar_detection"
    )
    registry.parent.mkdir(parents=True)
    registry.write_text(
        "lidar_detection::LagunaSegmentationNode;"
        "lib/libwrong_component.so\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda command, **kwargs: SimpleNamespace(stdout=str(prefix) + "\n"),
    )

    with pytest.raises(
        RuntimeError, match="component registry does not match"
    ):
        _runtime_package_provenance("stage-c", "composed")


def test_composed_capture_report_records_transport_contract(
    tmp_path: Path,
) -> None:
    configs = [
        tmp_path / "stage_a.yaml",
        tmp_path / "stage_b.yaml",
        tmp_path / "stage_c.yaml",
    ]
    for config in configs:
        config.write_text("parameters\n", encoding="utf-8")
    arguments = SimpleNamespace(
        pipeline="stage-c",
        execution_mode="composed",
        repository=tmp_path / "repo",
        output=tmp_path / "capture",
        raw_bag=tmp_path / "raw",
        decoded_bag=tmp_path / "decoded",
        window=[parse_window("214:12")],
    )
    runtime_package = {
        "components": {
            name: {"plugin": plugin}
            for name, plugin in runner.COMPONENT_PLUGINS.items()
        }
    }
    report = _capture_report(
        arguments,
        _segmentation_config_provenance(configs[0]),
        _vehicle_detection_config_provenance(configs[1]),
        _target_tracking_config_provenance(configs[2]),
        runtime_package,
    )

    binding = report["runtime_binding"]
    assert report["execution_mode"] == "composed"
    assert binding["launch_command"][3] == (
        "laguna_tracking_composed.launch.py"
    )
    assert binding["inter_stage_transport"] == "rclcpp_intra_process"
    assert "A->B PointCloud2 and B->C PointCloud2" in (
        binding["inter_stage_transport_contract"]
    )
    assert binding["runtime_package"] == runtime_package


def test_stage_c_result_accounting_requires_all_abc_frame_topics(
    tmp_path: Path,
) -> None:
    output = tmp_path / "result"
    output.mkdir()
    import yaml

    document = _metadata(120)
    topic_counts = document["rosbag2_bagfile_information"][
        "topics_with_message_count"
    ]
    topic_counts.extend(
        {
            "topic_metadata": {"name": topic},
            "message_count": 120,
        }
        for topic in STAGE_C_OUTPUT_TOPICS
    )
    (output / "metadata.yaml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    topics = _pipeline_output_topics("stage-c")
    counts = _verify_result_counts(output, 120, topics)
    assert all(counts[topic] == 120 for topic in topics)

    topic_counts[-1]["message_count"] = 119
    (output / "metadata.yaml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="topic accounting"):
        _verify_result_counts(output, 120, topics)


def test_capture_report_records_exact_config_command_and_windows(
    tmp_path: Path,
) -> None:
    config = tmp_path / "params.yaml"
    config.write_text("parameters\\n", encoding="utf-8")
    provenance = _segmentation_config_provenance(config)
    arguments = SimpleNamespace(
        repository=tmp_path / "repo",
        output=tmp_path / "capture",
        raw_bag=tmp_path / "raw",
        decoded_bag=tmp_path / "decoded",
        window=[parse_window("214:12"), parse_window("257:12")],
    )
    runtime_package = _runtime_package_fixture(tmp_path)
    report = _capture_report(
        arguments, provenance, runtime_package=runtime_package
    )

    assert report["runtime_binding"]["segmentation_config"] == provenance
    assert report["runtime_binding"]["vehicle_detection_config"][
        "selection"
    ] == "installed_launch_default"
    assert report["runtime_binding"]["runtime_package"] == runtime_package
    assert report["runtime_binding"]["stage_a_parameter_overrides"] == {}
    assert report["runtime_binding"]["launch_command"][-1] == (
        f"stage_a_params_file:={config.resolve()}"
    )
    assert "segmentation_node --ros-args --params-file" in (
        report["runtime_binding"]["parameter_transport"]
    )
    assert report["runtime_binding"]["replay_clock_headroom_s"] == (
        runner.PREFILL_CLOCK_HEADROOM_S
    )
    assert report["runtime_binding"]["decoded_endpoint_stability_s"] == (
        runner.DECODED_ENDPOINT_STABILITY_S
    )
    assert runner.DECODED_ENDPOINT_STABILITY_S >= 2.5
    assert report["runtime_binding"]["recorder_cache_size_bytes"] == (
        runner.RECORDER_CACHE_SIZE_BYTES
    )
    assert runner.RECORDER_CACHE_SIZE_BYTES >= 2 * 1024 * 1024 * 1024
    assert "mid-window rosbag2 cache flush" in report["runtime_binding"][
        "recorder_cache_contract"
    ]
    assert report["runtime_binding"]["replayed_raw_topics"] == list(RAW_TOPICS)
    assert "no subscriber edge into Stage A, B, or C" in report[
        "runtime_binding"
    ]["review_topic_contract"]
    assert report["runtime_binding"]["recorded_visualization_topics"] == list(
        runner.VISUALIZATION_TOPICS
    )
    assert [
        window["decoded_offset_s"] for window in report["windows"]
    ] == [214.0, 257.0]
    assert report["windows"][0]["duration_s"] == 12.0


def test_review_topics_are_explicit_opt_in_and_never_replace_core_inputs(
    tmp_path: Path,
) -> None:
    arguments = argument_parser().parse_args(
        [
            "--raw-bag",
            "raw",
            "--decoded-bag",
            "decoded",
            "--output",
            "output",
            "--window",
            "214:12",
            "--include-review-topics",
        ]
    )
    arguments.repository = tmp_path / "repo"
    report = _capture_report(
        arguments,
        _segmentation_config_provenance(None),
        runtime_package=_runtime_package_fixture(tmp_path),
    )

    replayed = report["runtime_binding"]["replayed_raw_topics"]
    assert replayed == [*RAW_TOPICS, *REVIEW_RAW_TOPICS]
    assert set(RAW_TOPICS).issubset(replayed)
    assert set(REVIEW_RAW_TOPICS).isdisjoint(
        {
            "/luminar_front/points",
            "/luminar_left/points",
            "/luminar_right/points",
            "/lidar_detection/clustered_non_ground_points",
            "/lidar_detection/vehicle_detections",
        }
    )


def test_stage_c_capture_report_binds_online_abc_runtime(
    tmp_path: Path,
) -> None:
    configs = [
        tmp_path / "stage_a.yaml",
        tmp_path / "stage_b.yaml",
        tmp_path / "stage_c.yaml",
    ]
    for config in configs:
        config.write_text("parameters\n", encoding="utf-8")
    arguments = SimpleNamespace(
        pipeline="stage-c",
        repository=tmp_path / "repo",
        output=tmp_path / "capture",
        raw_bag=tmp_path / "raw",
        decoded_bag=tmp_path / "decoded",
        window=[parse_window("214:12")],
    )
    report = _capture_report(
        arguments,
        _segmentation_config_provenance(configs[0]),
        _vehicle_detection_config_provenance(configs[1]),
        _target_tracking_config_provenance(configs[2]),
        _runtime_package_fixture(tmp_path, include_stage_c=True),
    )

    assert report["artifact_kind"] == (
        runner.STAGE_C_REPORT_ARTIFACT_KIND
    )
    assert report["pipeline"] == "stage-c"
    assert report["runtime_binding"]["launch_command"][3] == (
        "laguna_tracking.launch.py"
    )
    assert report["runtime_binding"]["target_tracking_config"][
        "resolved_path"
    ] == str(configs[2].resolve())
    assert "target_tracking_node" in report["runtime_binding"][
        "runtime_package"
    ]["executables"]
    assert report["runtime_binding"]["recorded_output_topics"] == list(
        OUTPUT_TOPICS + STAGE_C_OUTPUT_TOPICS
    )
    assert report["runtime_binding"]["recorded_visualization_topics"] == []
    assert "every required A/B/C publisher/subscriber edge" in report[
        "runtime_binding"
    ]["decoded_endpoint_stability_contract"]


def test_main_atomically_writes_success_report_with_config_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "params.yaml"
    config.write_text("parameters\\n", encoding="utf-8")
    stage_b_config = tmp_path / "stage_b.yaml"
    stage_b_config.write_text("parameters\\n", encoding="utf-8")
    output_report = tmp_path / "reports" / "capture.json"
    counts = {topic: 120 for topic in OUTPUT_TOPICS}
    monkeypatch.setattr(runner, "run", lambda *args, **kwargs: counts)
    replay_plan = _run1_plan(parse_window("214:12"))
    monkeypatch.setattr(
        runner,
        "_prepare_replay_plan",
        lambda raw, decoded, windows: replay_plan,
    )
    runtime_package = _runtime_package_fixture(tmp_path)
    monkeypatch.setattr(
        runner,
        "_runtime_package_provenance",
        lambda: runtime_package,
    )

    code = main(
        [
            "--raw-bag",
            str(tmp_path / "raw"),
            "--decoded-bag",
            str(tmp_path / "decoded"),
            "--output",
            str(tmp_path / "output"),
            "--window",
            "214:12",
            "--segmentation-config",
            str(config),
            "--stage-b-config",
            str(stage_b_config),
            "--output-report",
            str(output_report),
        ]
    )

    assert code == 0
    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert report["execution_status"] == "CAPTURE_COMPLETE"
    assert report["capture_completed"] is True
    binding = report["runtime_binding"]["segmentation_config"]
    assert binding["original_path"] == str(config)
    assert binding["resolved_path"] == str(config.resolve())
    assert len(binding["sha256"]) == 64
    stage_b_binding = report["runtime_binding"][
        "vehicle_detection_config"
    ]
    assert stage_b_binding["resolved_path"] == str(stage_b_config.resolve())
    assert report["runtime_binding"]["launch_command"][-1] == (
        f"stage_b_params_file:={stage_b_config.resolve()}"
    )
    assert report["runtime_binding"]["runtime_package"] == runtime_package
    timing = report["inputs"]["timing_contract"]
    assert timing["source"] == "rosbag2 MCAP metadata"
    assert timing["expected_frames"] == 120
    assert timing["raw_prefill_s"] == pytest.approx(runner.RAW_PREFILL_S)
    assert report["topic_counts"] == counts
    assert not list(output_report.parent.glob(".*.tmp"))


def test_main_requires_hashed_stage_c_config_before_online_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_a_config = tmp_path / "stage_a.yaml"
    stage_a_config.write_text("parameters\n", encoding="utf-8")
    stage_b_config = tmp_path / "stage_b.yaml"
    stage_b_config.write_text("parameters\n", encoding="utf-8")
    output_report = tmp_path / "missing_stage_c_config.json"

    def unexpected_run(*args, **kwargs):
        raise AssertionError("run must not start without a hashed Stage C config")

    monkeypatch.setattr(runner, "run", unexpected_run)
    code = main(
        [
            "--pipeline",
            "stage-c",
            "--raw-bag",
            str(tmp_path / "raw"),
            "--decoded-bag",
            str(tmp_path / "decoded"),
            "--output",
            str(tmp_path / "output"),
            "--window",
            "214:12",
            "--segmentation-config",
            str(stage_a_config),
            "--stage-b-config",
            str(stage_b_config),
            "--output-report",
            str(output_report),
        ]
    )

    assert code == 1
    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert report["artifact_kind"] == runner.STAGE_C_REPORT_ARTIFACT_KIND
    assert report["pipeline"] == "stage-c"
    assert report["execution_status"] == "PREFLIGHT_FAILED"
    assert "--stage-c-config is required" in report["failure"]["message"]


def test_main_requires_hashed_stage_a_config_for_stage_c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_b_config = tmp_path / "stage_b.yaml"
    stage_c_config = tmp_path / "stage_c.yaml"
    stage_b_config.write_text("parameters\n", encoding="utf-8")
    stage_c_config.write_text("parameters\n", encoding="utf-8")
    output_report = tmp_path / "missing_stage_a_config.json"
    monkeypatch.setattr(
        runner,
        "run",
        lambda *args, **kwargs: pytest.fail("run must not start"),
    )

    code = main(
        [
            "--pipeline",
            "stage-c",
            "--raw-bag",
            str(tmp_path / "raw"),
            "--decoded-bag",
            str(tmp_path / "decoded"),
            "--output",
            str(tmp_path / "output"),
            "--window",
            "214:12",
            "--stage-b-config",
            str(stage_b_config),
            "--stage-c-config",
            str(stage_c_config),
            "--output-report",
            str(output_report),
        ]
    )

    assert code == 1
    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert "--segmentation-config is required" in report["failure"]["message"]


def test_main_requires_hashed_canonical_config_for_ground_pair_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_b_config = tmp_path / "stage_b.yaml"
    stage_b_config.write_text("parameters\n", encoding="utf-8")
    output_report = tmp_path / "missing_stage_a_config.json"
    monkeypatch.setattr(
        runner,
        "run",
        lambda *args, **kwargs: pytest.fail("run must not start"),
    )

    code = main(
        [
            "--raw-bag",
            str(tmp_path / "raw"),
            "--decoded-bag",
            str(tmp_path / "decoded"),
            "--output",
            str(tmp_path / "output"),
            "--window",
            "214:12",
            "--stage-b-config",
            str(stage_b_config),
            "--minimum-ground-pair-distance-m-override",
            "0",
            "--output-report",
            str(output_report),
        ]
    )

    assert code == 1
    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert report["execution_status"] == "PREFLIGHT_FAILED"
    assert "--segmentation-config is required" in report["failure"]["message"]


def test_main_refuses_unhashed_installed_stage_b_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_run(*args, **kwargs):
        raise AssertionError("run must not start without a hashed Stage B config")

    monkeypatch.setattr(runner, "run", unexpected_run)
    output_report = tmp_path / "missing_stage_b_config.json"
    code = main(
        [
            "--raw-bag",
            str(tmp_path / "raw"),
            "--decoded-bag",
            str(tmp_path / "decoded"),
            "--output",
            str(tmp_path / "output"),
            "--window",
            "214:12",
            "--output-report",
            str(output_report),
        ]
    )

    assert code == 1
    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert report["execution_status"] == "PREFLIGHT_FAILED"
    assert report["accepted"] is False
    assert report["failure"]["type"] == "ValueError"
    assert "--stage-b-config is required" in report["failure"]["message"]


def test_missing_segmentation_config_fails_before_run_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_run(*args, **kwargs):
        raise AssertionError("run must not start after failed preflight")

    monkeypatch.setattr(runner, "run", unexpected_run)
    output_report = tmp_path / "failure.json"
    missing = tmp_path / "missing.yaml"
    code = main(
        [
            "--raw-bag",
            str(tmp_path / "raw"),
            "--decoded-bag",
            str(tmp_path / "decoded"),
            "--output",
            str(tmp_path / "output"),
            "--window",
            "214:12",
            "--segmentation-config",
            str(missing),
            "--output-report",
            str(output_report),
        ]
    )

    assert code == 1
    report = json.loads(output_report.read_text(encoding="utf-8"))
    assert report["execution_status"] == "PREFLIGHT_FAILED"
    assert report["capture_completed"] is False
    assert report["segmentation_config_original_path"] == str(missing)
    assert report["failure"]["type"] == "FileNotFoundError"
