from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
EXPECTED_PCAP = (
    "/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/"
    "lidar_bridge_%Y%m%d_%H%M%S.pcap"
)
EXPECTED_OUTPUT_DIR = "/media/roar/data1/rosbags/Laguna/prep_bag"


def _load(name: str) -> dict:
    with (CONFIG / name).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _assert_shared_contract(document: dict) -> dict:
    assert document["enable_pcap"] is True
    assert document["enable_can"] is False
    assert document["input_bag"]["path"] == ""
    assert document["output"]["dir"] == EXPECTED_OUTPUT_DIR
    assert document["output"]["compression"] == "zstd_fast"
    assert document["output"]["parallel"] is True

    groups = document["sensor_groups"]
    assert len(groups) == 1
    group = groups[0]
    assert group["type"] == "luminar_iris"
    assert group["pcap"] == EXPECTED_PCAP
    assert group["lines_per_frame"] == 64
    assert group["rays_per_line"] == 1100
    assert group["return_filter"] == "STRONGEST"
    assert group["drop_empty_rays"] is False
    assert group["sensors"] == [
        {
            "ip": "10.42.37.20",
            "sensor_id": 20,
            "topic": "/luminar_front/points",
            "frame_id": "luminar_front",
        },
        {
            "ip": "10.42.37.21",
            "sensor_id": 21,
            "topic": "/luminar_right/points",
            "frame_id": "luminar_right",
        },
        {
            "ip": "10.42.37.22",
            "sensor_id": 22,
            "topic": "/luminar_left/points",
            "frame_id": "luminar_left",
        },
    ]
    return group


def test_probe_is_bounded_and_cannot_overwrite_run1_or_full_decode():
    document = _load("laguna_jul26_chasing_run2_3lidar_probe60s.yaml")
    group = _assert_shared_contract(document)

    assert group["max_decode_seconds"] == 60
    assert document["output"]["bag_name"] == (
        "ls_jul_26_chasing_run_2_3lidar_probe60s"
    )
    assert document["output"]["bag_name"] != "ls_jul_26_3lidar_decoded"


def test_full_decode_is_unbounded_and_uses_a_run2_specific_output():
    document = _load("laguna_jul26_chasing_run2_3lidar_full.yaml")
    group = _assert_shared_contract(document)

    assert "max_decode_seconds" not in group
    assert document["output"]["bag_name"] == (
        "ls_jul_26_chasing_run_2_3lidar_decoded"
    )
    assert document["output"]["bag_name"] != "ls_jul_26_3lidar_decoded"
