import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "launch" / "laguna_foxglove_online.launch.py"
LAYOUT = (
    ROOT
    / "config"
    / "foxglove"
    / "laguna_lidar_detection_online.json"
)


def test_online_launch_is_frontend_only_and_pointcloud_free() -> None:
    source = LAUNCH.read_text(encoding="utf-8")
    assert "laguna_gt_overlay_node.py" in source
    assert "laguna_track_box_overlay_node.py" in source
    assert 'package="foxglove_bridge"' in source
    for forbidden in (
        "ros2 bag play",
        "ExecuteProcess",
        "laguna_tracking",
        "target_tracking_node",
        "segmentation_node",
        "vehicle_detection_node",
        "robot_state_publisher",
        "pcl_ros",
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
        "PointCloud2$",
    ):
        assert forbidden not in source
    assert "topic_whitelist" in source
    assert "^/tf$" in source
    assert "^/tf_static$" in source
    assert '"service_whitelist": []' not in source
    assert '"param_whitelist": []' not in source
    assert '"client_topic_whitelist": []' not in source
    assert '"capabilities": ["connectionGraph"]' in source


def test_layout_follows_ego_and_has_only_review_marker_layers() -> None:
    document = json.loads(LAYOUT.read_text(encoding="utf-8"))
    panel = document["configById"]["3D!laguna_online_review"]
    assert panel["fixedFrame"] == "map"
    assert panel["followMode"] == "follow-pose"
    assert panel["followTf"] == "base_link"
    # The accepted Laguna window contains canonical tracks about 100 m from
    # ego.  Keep the ego-follow view wide enough to show them at the same time.
    assert panel["cameraState"]["distance"] == 240
    assert panel["synchronize"] is False
    topics = panel["topics"]
    for required in (
        "/lidar_detection/ego_vehicle_markers",
        "/reference/id10_markers",
        "/lidar_detection/frontend/canonical_track_boxes",
        "/lidar_detection/tracked_vehicle_markers",
    ):
        assert topics[required]["visible"] is True
    serialized = json.dumps(document, sort_keys=True)
    for forbidden in (
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
        "/lidar_detection/segmented_points",
        "/lidar_detection/non_ground_points",
        "/lidar_detection/vehicle_detection_markers",
        "/lidar_detection/tracked_vehicle_ui_selected_markers",
        "/robot_description",
        "top-two",
        "capped",
    ):
        assert forbidden not in serialized
    assert "no target-count cap" in serialized
    assert "GT never enters Stage A, B, C" in serialized


def test_position_plot_uses_semantic_header_time() -> None:
    document = json.loads(LAYOUT.read_text(encoding="utf-8"))
    paths = document["configById"]["Plot!canonical_positions"]["paths"]
    assert paths
    assert {path["timestampMethod"] for path in paths} == {"headerStamp"}
