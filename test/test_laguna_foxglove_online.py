import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "launch" / "laguna_foxglove_online.launch.py"
README = ROOT / "README.md"
RUNBOOK = ROOT / "docs" / "laguna_online_review.md"
ARCHIVE = ROOT / "docs" / "foxglove_acceptance.md"
GT_OVERLAY = ROOT / "scripts" / "laguna_gt_overlay_node.py"
TRACK_OVERLAY = ROOT / "scripts" / "laguna_track_box_overlay_node.py"
LAYOUT = (
    ROOT
    / "config"
    / "foxglove"
    / "laguna_3lidar_detection_online.json"
)


def test_online_launch_is_frontend_only_and_exposes_only_sensor_clouds() -> None:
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
        "/lidar_detection/segmented_points",
        "/lidar_detection/non_ground_points",
        "/lidar_detection/clustered_non_ground_points",
        "/lidar_detection/vehicle_detections",
        "/lidar_detection/tracked_vehicles",
    ):
        assert forbidden not in source
    assert "topic_whitelist" in source
    assert '"^/luminar_(front|left|right)/points$"' in source
    assert 'default_value="200000000"' in source
    assert "^/tf$" in source
    assert "^/tf_static$" in source
    assert "^/lidar_detection/ego_vehicle_markers$" not in source
    assert "^/lidar_detection/tracked_vehicle_markers$" not in source
    assert '"service_whitelist": []' not in source
    assert '"param_whitelist": []' not in source
    assert '"client_topic_whitelist": []' not in source
    assert '"capabilities": ["connectionGraph"]' in source


def test_layout_combines_three_sensor_clouds_and_review_markers() -> None:
    document = json.loads(LAYOUT.read_text(encoding="utf-8"))
    three_d_panels = [
        config
        for panel_id, config in document["configById"].items()
        if panel_id.startswith("3D!")
    ]
    assert len(three_d_panels) == 1
    panel = three_d_panels[0]
    assert panel["fixedFrame"] == "map"
    assert panel["followMode"] == "follow-pose"
    assert panel["followTf"] == "base_link"
    # The accepted Laguna window contains canonical tracks about 100 m from
    # ego.  Keep the ego-follow view wide enough to show them at the same time.
    assert panel["cameraState"]["distance"] == 240
    assert panel["synchronize"] is False
    topics = panel["topics"]
    for required in (
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
        "/reference/id10_markers",
        "/lidar_detection/frontend/canonical_track_boxes",
    ):
        assert topics[required]["visible"] is True
    assert {
        topic for topic in topics if topic.startswith("/luminar_")
    } == {
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
    }
    for topic in (
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
    ):
        assert topics[topic]["pointSize"] == 1
        assert topics[topic]["decayTime"] == 0.1
    tabs = document["configById"][
        "Tab!laguna_3lidar_detection_live"
    ]["tabs"]
    assert len(tabs) == 1
    combined_layout = json.dumps(tabs[0]["layout"], sort_keys=True)
    for panel_id in (
        "3D!laguna_3lidar_detection_live",
        "Plot!canonical_positions_live",
        "Plot!pipeline_latency_live",
        "RawMessages!tracking_status_live",
    ):
        assert panel_id in combined_layout
    assert "/lidar_detection/ego_vehicle_markers" not in topics
    assert "/lidar_detection/tracked_vehicle_markers" not in topics
    frontend_namespaces = topics[
        "/lidar_detection/frontend/canonical_track_boxes"
    ]["namespaces"]
    assert {
        "canonical_track_ego_box",
        "canonical_track_body_box",
        "canonical_track_position_fallback",
        "canonical_track_velocity",
        "canonical_track_box_label",
    }.issubset(frontend_namespaces)
    assert all(
        frontend_namespaces[namespace]["visible"] is True
        for namespace in frontend_namespaces
    )
    serialized = json.dumps(document, sort_keys=True)
    for forbidden in (
        "/lidar_detection/segmented_points",
        "/lidar_detection/non_ground_points",
        "/lidar_detection/clustered_non_ground_points",
        "/lidar_detection/vehicle_detections",
        "/lidar_detection/tracked_vehicles",
        "/lidar_detection/vehicle_detection_markers",
        "/lidar_detection/tracked_vehicle_ui_selected_markers",
        "/robot_description",
        "top-two",
        "capped",
    ):
        assert forbidden not in serialized
    assert "no target-count cap" in serialized
    assert "GT never enters Stage A, B, C" in serialized
    assert "frontend-owned stable cyan base_link ego box" in serialized
    assert "yaw-unknown tracks retain" in serialized


def test_status_and_plots_use_the_live_detection_topics() -> None:
    document = json.loads(LAYOUT.read_text(encoding="utf-8"))
    paths = document["configById"]["Plot!canonical_positions_live"]["paths"]
    assert paths
    assert {path["timestampMethod"] for path in paths} == {"headerStamp"}
    latency_paths = document["configById"][
        "Plot!pipeline_latency_live"
    ]["paths"]
    assert {path["value"] for path in latency_paths} == {
        "/lidar_detection/segmentation_latency_ms.data",
        "/lidar_detection/vehicle_detection_latency_ms.data",
        "/lidar_detection/target_tracking_latency_ms.data",
    }
    assert document["configById"][
        "RawMessages!tracking_status_live"
    ]["topicPath"] == "/lidar_detection/target_tracking_diagnostics"


def test_current_docs_route_only_to_the_dual_mcap_online_entrypoint() -> None:
    readme = README.read_text(encoding="utf-8")
    runbook = RUNBOOK.read_text(encoding="utf-8")
    archive = ARCHIVE.read_text(encoding="utf-8")

    for text in (readme, runbook):
        assert "laguna_foxglove_online.launch.py" in text
        assert "laguna_3lidar_detection_online.json" in text
        assert "laguna_lidar_detection_online.json" not in text
        for topic in (
            "/luminar_front/points",
            "/luminar_left/points",
            "/luminar_right/points",
        ):
            assert topic in text
        assert "--live-only" in text
        assert "--include-review-topics" in text
        assert "jul_26(chasing)/run_1" in text
    assert "--raw-bag" in runbook
    assert "--decoded-bag" in runbook
    assert "--active-replay-rate 1.0" in runbook
    assert "result bag" in runbook
    assert "ARCHIVED V9 DEMO EVIDENCE" in archive
    assert "laguna_online_review.md" in archive


def test_frontend_nodes_treat_launch_sigint_as_clean_shutdown() -> None:
    for path in (GT_OVERLAY, TRACK_OVERLAY):
        source = path.read_text(encoding="utf-8")
        assert "except KeyboardInterrupt:" in source
        assert "if rclpy.ok():" in source
