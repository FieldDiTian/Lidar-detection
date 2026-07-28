from pathlib import Path

import pytest

from scripts.run_stage_b_windows import (
    DECODED_START_NS,
    OUTPUT_TOPICS,
    RAW_START_NS,
    Window,
    _confirm_decoded_player_resumed,
    _decoded_endpoints_ready,
    _verify_result_counts,
    parse_window,
)


def test_ready160_time_contract() -> None:
    window = parse_window("1261.08:16.0")
    assert window.raw_offset_s == pytest.approx(1271.0)
    assert window.decoded_nominal_start_ns == 1_785_084_636_501_596_000
    assert window.pause_clock_ns == 1_785_084_637_000_000_000
    assert window.raw_duration_s == pytest.approx(31.0, abs=1.0e-6)
    raw_start = RAW_START_NS / 1.0e9 + window.raw_offset_s
    decoded_start = DECODED_START_NS / 1.0e9 + window.decoded_offset_s
    assert decoded_start - raw_start == pytest.approx(12.800412, abs=1.0e-6)
    assert parse_window("1261.98:12.0").raw_duration_s == pytest.approx(
        27.0, abs=1.0e-6
    )


@pytest.mark.parametrize(
    "value",
    ["bad", "-1:2", "1:0", "2000:1"],
)
def test_invalid_windows_fail_closed(value: str) -> None:
    with pytest.raises(Exception):
        parse_window(value)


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
