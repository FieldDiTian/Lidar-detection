import ast
from pathlib import Path
import re

import pytest
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPOSITORY_ROOT / "config" / "laguna_vehicle_detection.yaml"
LAUNCH_PATH = REPOSITORY_ROOT / "launch" / "laguna_detection.launch.py"
NODE_PATH = REPOSITORY_ROOT / "src" / "vehicle_detection_node.cpp"
ESTIMATOR_PATH = REPOSITORY_ROOT / "src" / "vehicle_pose_estimator.cpp"
ESTIMATOR_HEADER_PATH = (
    REPOSITORY_ROOT / "include" / "lidar_detection" /
    "vehicle_pose_estimator.hpp"
)
EXACT_MAP_PATH = (
    "/media/roar/data1/rosbags/Laguna/maps/"
    "laguna26_master_consistent.pcd"
)
EXACT_MAP_SHA256 = (
    "6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9"
)


@pytest.fixture(scope="module")
def parameters():
    document = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return document["laguna_vehicle_detection"]["ros__parameters"]


@pytest.fixture(scope="module")
def node_source():
    return NODE_PATH.read_text(encoding="utf-8")


def _nested_keys(mapping, prefix=""):
    keys = []
    for key, value in mapping.items():
        qualified = f"{prefix}.{key}" if prefix else str(key)
        keys.append(qualified)
        if isinstance(value, dict):
            keys.extend(_nested_keys(value, qualified))
    return keys


def _declared_cpp_parameters(source):
    pattern = re.compile(
        r'declare_parameter(?:<[^>]+>)?\s*\(\s*"([^"]+)"'
    )
    return set(pattern.findall(source))


def _assignment_call(tree, variable_name):
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == variable_name
            for target in statement.targets
        ):
            continue
        assert isinstance(statement.value, ast.Call)
        return statement.value
    raise AssertionError(f"{variable_name} assignment was not found")


def _function_assignment_call(function, variable_name):
    for statement in function.body:
        if not isinstance(statement, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == variable_name
            for target in statement.targets
        ):
            continue
        assert isinstance(statement.value, ast.Call)
        return statement.value
    raise AssertionError(f"{variable_name} assignment was not found")


def _call_name(call):
    assert isinstance(call.func, ast.Name)
    return call.func.id


def _keyword_literal(call, keyword_name):
    keyword = next(
        item for item in call.keywords if item.arg == keyword_name
    )
    return ast.literal_eval(keyword.value)


def test_fixed_laguna_map_has_identity_frame_contract(
    parameters, node_source
):
    assert parameters["map"]["path"] == EXACT_MAP_PATH
    assert parameters["map"]["sha256"] == EXACT_MAP_SHA256
    assert EXACT_MAP_SHA256 in node_source

    # The verified master map is already in the Laguna TTL/map frame. Reanchor
    # must not become a configurable or silently enabled code path.
    assert not any(
        "reanchor" in key.lower() for key in _nested_keys(parameters)
    )
    assert re.search(
        r'add_value\s*\(\s*status\s*,\s*"map_reanchor_applied"\s*,'
        r'\s*"false"\s*\)',
        node_source,
    )


def test_vehicle_pose_estimator_is_planar(parameters, node_source):
    estimator = parameters["estimator"]
    assert estimator["vehicle_length_m"] > 0.0
    assert estimator["vehicle_width_m"] > 0.0
    assert estimator["fixed_rectangle_inlier_margin_m"] == pytest.approx(0.0)
    assert estimator["robust_size_gate_enabled"] is True
    assert estimator["robust_size_trim_fraction"] == pytest.approx(0.02)
    assert estimator["robust_size_hard_cap_scale"] == pytest.approx(1.12)
    assert "minimum_cluster_points" not in estimator

    # Observed Z span may remain a diagnostic, but it must never be a
    # configurable vehicle classification gate in the paper-aligned Stage B.
    # The paper also does not define a semantic minimum-return gate.
    assert not any("height" in key.lower() for key in estimator)
    declared = _declared_cpp_parameters(node_source)
    assert not any("height" in name.lower() for name in declared)
    assert "estimator.minimum_cluster_points" not in declared
    assert re.search(
        r'add_value\s*\(\s*status\s*,\s*"output_is_2d"\s*,'
        r'\s*"true"\s*\)',
        node_source,
    )
    assert '"observed_height"' not in node_source
    assert re.search(
        r'write_value\s*\(\s*point\s*,\s*8U\s*,\s*0\.0F\s*\)',
        node_source,
    )
    assert "visualization_msgs::msg::Marker::LINE_STRIP" in node_source
    assert "visualization_msgs::msg::Marker::CUBE" not in node_source
    declared = _declared_cpp_parameters(node_source)
    assert {
        "estimator.robust_size_gate_enabled",
        "estimator.robust_size_trim_fraction",
        "estimator.robust_size_hard_cap_scale",
    }.issubset(declared)
    assert '"robust_size_quantile_method", "linear"' in node_source


def test_laguna_operating_range_gate_is_radial_early_and_auditable(
    parameters, node_source
):
    estimator = parameters["estimator"]
    assert estimator["maximum_operating_range_m"] == pytest.approx(100.0)
    assert (
        "estimator.maximum_operating_range_m"
        in _declared_cpp_parameters(node_source)
    )
    assert '"operating_range_gate_origin"' in node_source
    assert '"laguna_adapter_not_paper_native"' in node_source
    assert '"raw_cluster_xy_centroid_radial_symmetric"' in node_source
    assert '"rejected_operating_range_frame"' in node_source
    assert '"rejected_operating_range_total"' in node_source
    assert (
        "estimator_config_.maximum_operating_range_m};" in node_source
    )

    estimator_source = ESTIMATOR_PATH.read_text(encoding="utf-8")
    estimator_header = ESTIMATOR_HEADER_PATH.read_text(encoding="utf-8")
    estimate_source = estimator_source.split(
        "VehiclePoseEstimator::estimate", maxsplit=1
    )[1]
    centroid_position = estimate_source.index(
        "std::hypot(centroid.x, centroid.y)"
    )
    range_position = estimate_source.index(
        "centroid_range_m > config_.maximum_operating_range_m"
    )
    track_position = estimate_source.index("track_surface_->project")
    mbr_position = estimate_source.index(
        "const auto observed = minimum_bounding_rectangle"
    )
    variance_position = estimate_source.index(
        "variance_minimizing_heading"
    )
    assert (
        centroid_position < range_position < track_position <
        mbr_position < variance_position
    )
    assert "rejected_operating_range" in estimator_header
    assert "!track.valid || !track.inside" in estimate_source
    assert "observed.width > config_.vehicle_width_m" not in estimate_source

    # A radial operating envelope must never become a front/rear quota or a
    # shortcut that limits how many simultaneously valid vehicles survive.
    forbidden_count_keys = (
        "maximum_detections",
        "max_detection_count",
        "maximum_targets",
        "target_count_cap",
        "top_n",
    )
    assert not any(
        forbidden in key.lower()
        for key in _nested_keys(parameters)
        for forbidden in forbidden_count_keys
    )


def test_duplicate_suppression_is_planar_and_ground_truth_free(
    parameters, node_source
):
    postprocess = parameters["postprocess"]
    assert postprocess["oriented_iou_nms_enabled"] is True
    assert postprocess["oriented_iou_threshold"] == pytest.approx(0.10)
    assert 0.0 < postprocess["oriented_iou_threshold"] <= 1.0
    assert postprocess["final_pose_oriented_iou_nms_enabled"] is True
    assert postprocess["ego_footprint_filter_enabled"] is True
    assert postprocess["ego_footprint_iou_threshold"] == pytest.approx(0.01)
    assert 0.0 <= postprocess["ego_footprint_iou_threshold"] < 1.0

    declared = _declared_cpp_parameters(node_source)
    assert {
        "postprocess.oriented_iou_nms_enabled",
        "postprocess.oriented_iou_threshold",
        "postprocess.final_pose_oriented_iou_nms_enabled",
        "postprocess.ego_footprint_filter_enabled",
        "postprocess.ego_footprint_iou_threshold",
    }.issubset(declared)
    assert '"fixed_planar_oriented_iou"' in node_source
    assert '"fixed_planar_oriented_iou_after_final_pose"' in node_source
    assert '"fixed_base_link_vehicle_footprint"' in node_source
    assert "transponder" not in node_source.lower()
    assert not any(
        forbidden in key.lower()
        for key in _nested_keys(parameters)
        for forbidden in (
            "maximum_detections",
            "max_detection_count",
            "maximum_targets",
            "target_count_cap",
            "top_n",
        )
    )


def test_ego_visualization_has_a_dedicated_stable_marker_topic(
    parameters, node_source
):
    assert (
        parameters["outputs"]["ego_markers_topic"]
        == "/lidar_detection/ego_vehicle_markers"
    )
    assert "outputs.ego_markers_topic" in _declared_cpp_parameters(node_source)
    assert "ego_markers_publisher_" in node_source
    assert "make_ego_markers" in node_source


def test_offline_reference_center_calibration_is_frozen_and_runtime_gt_free(
    parameters, node_source
):
    estimator = parameters["estimator"]
    assert estimator["soft_boundary_center_enabled"] is True
    assert estimator[
        "offline_reference_bias_correction_enabled"
    ] is True
    assert estimator["center_bias_min_range_m"] == pytest.approx(12.0)
    assert estimator["center_bias_max_range_m"] == pytest.approx(100.0)
    assert estimator["radial_bias_intercept_m"] == pytest.approx(
        -0.9048396155951788
    )
    assert estimator["radial_bias_slope"] == pytest.approx(
        0.007439964410256283
    )
    assert estimator["tangential_bias_intercept_m"] == pytest.approx(
        -0.11638297193265519
    )
    assert estimator["tangential_bias_slope"] == pytest.approx(
        0.02439289343425735
    )
    assert estimator["strong_variance_bias_bypass_enabled"] is True
    assert (
        estimator["strong_variance_bias_bypass_minimum_point_count"] == 100
    )
    assert estimator[
        "strong_variance_bias_bypass_minimum_gap_ratio"
    ] == pytest.approx(0.05)
    assert estimator[
        "strong_variance_bias_bypass_minimum_observed_length_m"
    ] == pytest.approx(2.0)
    assert estimator[
        "strong_variance_bias_bypass_minimum_observed_width_m"
    ] == pytest.approx(1.0)

    declared = _declared_cpp_parameters(node_source)
    assert {
        "estimator.soft_boundary_center_enabled",
        "estimator.offline_reference_bias_correction_enabled",
        "estimator.center_bias_min_range_m",
        "estimator.center_bias_max_range_m",
        "estimator.radial_bias_intercept_m",
        "estimator.radial_bias_slope",
        "estimator.tangential_bias_intercept_m",
        "estimator.tangential_bias_slope",
        "estimator.strong_variance_bias_bypass_enabled",
        "estimator.strong_variance_bias_bypass_minimum_point_count",
        "estimator.strong_variance_bias_bypass_minimum_gap_ratio",
        "estimator.strong_variance_bias_bypass_minimum_observed_length_m",
        "estimator.strong_variance_bias_bypass_minimum_observed_width_m",
    }.issubset(declared)
    assert "/transponder/in" not in node_source
    assert "target_id" not in node_source


def test_causal_odometry_pending_queue_is_configured(
    parameters, node_source
):
    timing = parameters["timing"]
    assert timing["odom_maximum_side_gap_s"] == pytest.approx(0.020)
    assert timing["odom_wait_timeout_s"] >= (
        timing["odom_maximum_side_gap_s"]
    )
    assert timing["odom_buffer_s"] > timing["odom_wait_timeout_s"]
    assert isinstance(timing["pending_cloud_queue_size"], int)
    assert timing["pending_cloud_queue_size"] >= 2

    declared = _declared_cpp_parameters(node_source)
    assert {
        "timing.odom_maximum_side_gap_s",
        "timing.odom_buffer_s",
        "timing.odom_wait_timeout_s",
        "timing.pending_cloud_queue_size",
    }.issubset(declared)
    assert "std::deque<PendingCloud> pending_clouds_" in node_source
    assert "create_wall_timer" not in node_source
    assert "create_timer(std::chrono::milliseconds(2)" in node_source
    assert '"pending_timeout_clock", "ROS_TIME"' in node_source
    assert "pending_clouds_.clear();" in node_source
    assert "odometry_buffer_.clear();" in node_source
    assert "pending_paths_.clear();" in node_source
    assert "track_models_.clear();" in node_source
    assert "pending_clouds_finalized_on_epoch_reset" in node_source
    assert "publish_epoch_reset_cleanup();" in node_source
    assert re.search(
        r"rclcpp::QoS\(rclcpp::KeepLast\(1000U\)\)\.reliable\(\)",
        node_source,
    )
    drain_source = node_source.split(
        "drain_pending_clouds(bool force)", 1
    )[1].split("std::int64_t observe_ros_time()", 1)[0]
    assert "odometry_buffer_.back().stamp_ns >= cloud_stamp_ns" not in (
        drain_source
    )
    assert "interpolated_ego(cloud_stamp_ns" in drain_source
    assert "pending_cloud_action(" in drain_source
    assert drain_source.count("pending_clouds_.pop_front();") == 1
    assert drain_source.count(
        "process_cloud(*ready.cloud, ready.received_at);"
    ) == 1
    assert (
        "action == PendingCloudAction::kProcessTimedOutWithoutPose"
        in drain_source
    )
    assert "drain_pending_clouds(true)" in node_source
    assert "create_service<std_srvs::srv::Trigger>" in node_source
    assert (
        '"/laguna_vehicle_detection/finalize_replay_window"'
        in node_source
    )
    finalize_source = node_source.split(
        "void finalize_replay_window(", 1
    )[1].split("void receive_odometry", 1)[0]
    assert "kFinalizeQuietPeriod" in finalize_source
    assert "finalized_replay_window_state_.has_value()" in finalize_source
    assert finalize_source.count("drain_pending_clouds(true)") == 1
    assert "state.closed = state.quiet && state.pending_after == 0U" in (
        finalize_source
    )


def test_track_paths_match_race_common_latched_qos(node_source):
    assert re.search(
        r"rclcpp::QoS\(10U\)\.reliable\(\)\.transient_local\(\)",
        node_source,
    )


def test_core_and_total_latency_topics_are_distinct(parameters, node_source):
    outputs = parameters["outputs"]
    assert outputs["latency_topic"] == (
        "/lidar_detection/vehicle_detection_latency_ms"
    )
    assert outputs["total_latency_topic"] == (
        "/lidar_detection/vehicle_detection_total_latency_ms"
    )
    assert outputs["latency_topic"] != outputs["total_latency_topic"]

    declared = _declared_cpp_parameters(node_source)
    assert {
        "outputs.latency_topic",
        "outputs.total_latency_topic",
    }.issubset(declared)


def test_integrated_launch_starts_stage_a_and_stage_b():
    tree = ast.parse(
        LAUNCH_PATH.read_text(encoding="utf-8"),
        filename=str(LAUNCH_PATH),
    )
    generate = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "generate_launch_description"
    )

    stage_a = _function_assignment_call(generate, "stage_a")
    assert _call_name(stage_a) == "IncludeLaunchDescription"
    assert any(
        isinstance(node, ast.Constant)
        and node.value == "laguna_segmentation.launch.py"
        for node in ast.walk(stage_a)
    )
    launch_arguments_keyword = next(
        keyword
        for keyword in stage_a.keywords
        if keyword.arg == "launch_arguments"
    )
    assert isinstance(launch_arguments_keyword.value, ast.Call)
    assert isinstance(launch_arguments_keyword.value.func, ast.Attribute)
    launch_arguments = launch_arguments_keyword.value.func.value
    assert isinstance(launch_arguments, ast.Dict)
    launch_argument_names = {
        ast.literal_eval(key) for key in launch_arguments.keys
    }
    assert "minimum_ground_pair_distance_m_override" in launch_argument_names

    stage_b = _function_assignment_call(generate, "stage_b")
    assert _call_name(stage_b) == "Node"
    assert _keyword_literal(stage_b, "package") == "lidar_detection"
    assert _keyword_literal(stage_b, "executable") == (
        "vehicle_detection_node"
    )
    assert _keyword_literal(stage_b, "name") == "laguna_vehicle_detection"

    returned = next(
        statement
        for statement in generate.body
        if isinstance(statement, ast.Return)
    )
    assert isinstance(returned.value, ast.Call)
    assert _call_name(returned.value) == "LaunchDescription"
    actions = returned.value.args[0]
    assert isinstance(actions, ast.List)
    launched_names = {
        element.id
        for element in actions.elts
        if isinstance(element, ast.Name)
    }
    assert {"stage_a", "stage_b"}.issubset(launched_names)
    declared_argument_names = {
        node.args[0].value
        for node in ast.walk(generate)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DeclareLaunchArgument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }
    assert "minimum_ground_pair_distance_m_override" in (
        declared_argument_names
    )


def test_replay_defaults_to_simulated_time(parameters):
    assert parameters["use_sim_time"] is True
