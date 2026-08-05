import ast
import importlib.util
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "laguna_segmentation.yaml"
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPOSITORY_ROOT / "scripts" / "audit_laguna_assumptions.py"
LAUNCH_PATH = REPOSITORY_ROOT / "launch" / "laguna_segmentation.launch.py"
FAST_DDS_PROFILE_PATH = (
    REPOSITORY_ROOT
    / "config"
    / "fastdds_laguna_large_pointcloud.xml"
)
FAST_DDS_NAMESPACE_URI = (
    "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"
)
FAST_DDS_NS = {"fd": FAST_DDS_NAMESPACE_URI}


def _load_audit_module():
    specification = importlib.util.spec_from_file_location(
        "laguna_assumption_audit", AUDIT_PATH
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def _literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise AssertionError(f"{name} was not found in {path}")


def _launch_lidar_transforms():
    tree = ast.parse(
        LAUNCH_PATH.read_text(encoding="utf-8"),
        filename=str(LAUNCH_PATH),
    )
    transforms = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "_static_lidar_transform":
            continue
        assert len(node.args) == 4
        child = ast.literal_eval(node.args[1])
        xyz = ast.literal_eval(node.args[2])
        yaw = ast.literal_eval(node.args[3])
        transforms[child] = (xyz, (0.0, 0.0, yaw))
    return transforms


@pytest.fixture(scope="module")
def parameters():
    document = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return document["laguna_segmentation"]["ros__parameters"]


def test_laguna_topics_and_output_contract(parameters):
    sensors = parameters["sensors"]
    assert sensors["front"]["topic"] == "/luminar_front/points"
    assert sensors["left"]["topic"] == "/luminar_left/points"
    assert sensors["right"]["topic"] == "/luminar_right/points"
    assert {sensors[name]["sensor_id"] for name in ("front", "left", "right")} == {
        0,
        1,
        2,
    }
    assert parameters["output_frame"] == "base_link"

    outputs = parameters["outputs"]
    assert outputs == {
        "segmented_points_topic": "/lidar_detection/segmented_points",
        "non_ground_points_topic": "/lidar_detection/non_ground_points",
        "clustered_non_ground_points_topic": (
            "/lidar_detection/clustered_non_ground_points"
        ),
        "cluster_markers_topic": "/lidar_detection/cluster_markers",
        "diagnostics_topic": "/lidar_detection/segmentation_diagnostics",
        "latency_topic": "/lidar_detection/segmentation_latency_ms",
    }


def test_race_common_av24_extrinsics(parameters):
    sensors = parameters["sensors"]
    expected = {
        "front": [2.222, 0.005, 0.448, 0.0, 0.0, 0.0],
        "left": [1.564, 0.149, 0.535, 0.0, 0.0, math.radians(112.5)],
        "right": [1.574, -0.153, 0.535, 0.0, 0.0, math.radians(-112.5)],
    }
    for name, xyz_rpy in expected.items():
        assert sensors[name]["extrinsic_xyz_rpy"] == pytest.approx(
            xyz_rpy, abs=1.0e-12
        )


def test_launch_yaml_and_audit_extrinsics_are_consistent(parameters):
    launch_transforms = _launch_lidar_transforms()
    audit_transforms = _literal_assignment(
        AUDIT_PATH, "EXPECTED_TRANSFORMS"
    )
    sensor_names = ("front", "left", "right")
    assert set(launch_transforms) == {
        f"luminar_{name}" for name in sensor_names
    }
    assert set(audit_transforms) == {
        f"luminar_{name}_joint" for name in sensor_names
    }

    for name in sensor_names:
        sensor = parameters["sensors"][name]
        yaml_transform = sensor["extrinsic_xyz_rpy"]
        launch_xyz, launch_rpy = launch_transforms[sensor["frame_id"]]
        audit_xyz, audit_rpy = audit_transforms[
            f"{sensor['frame_id']}_joint"
        ]
        assert launch_xyz == pytest.approx(
            yaml_transform[:3], abs=1.0e-12
        )
        assert launch_rpy == pytest.approx(
            yaml_transform[3:], abs=1.0e-12
        )
        assert audit_xyz == pytest.approx(
            yaml_transform[:3], abs=1.0e-12
        )
        assert audit_rpy == pytest.approx(
            yaml_transform[3:], abs=1.0e-12
        )

    launch_tree = ast.parse(
        LAUNCH_PATH.read_text(encoding="utf-8"),
        filename=str(LAUNCH_PATH),
    )
    helper = next(
        node
        for node in launch_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_static_lidar_transform"
    )
    string_literals = {
        node.value
        for node in ast.walk(helper)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
    }
    assert "--frame-id" in string_literals
    assert "base_link" in string_literals
    assert parameters["output_frame"] == "base_link"


def test_laguna_range_image_and_paper_parameters(parameters):
    assert parameters["input_adapter"] == {
        "minimum_existence_probability_uint8": 128
    }

    segmentation = parameters["segmentation"]
    assert segmentation["max_rows"] >= 64
    assert segmentation["columns"] == 1100
    assert segmentation["min_azimuth_rad"] == pytest.approx(-1.11)
    assert segmentation["max_azimuth_rad"] == pytest.approx(1.11)
    assert segmentation["wrap_azimuth"] is False
    assert segmentation["collect_debug_images"] is False

    assert segmentation["savitzky_golay_window"] == 5
    assert segmentation["ground_slope_threshold_rad"] == pytest.approx(
        math.radians(20.0)
    )
    # Dataset/sensor observability adapter; this is deliberately separate from
    # the paper's 20-degree semantic threshold.
    assert segmentation["minimum_ground_pair_distance_m"] == pytest.approx(
        0.005
    )
    assert segmentation["segment_beta_threshold_rad"] == pytest.approx(
        math.radians(2.5)
    )
    assert segmentation["ngrir_window"] == 9
    assert segmentation["ngrir_max_range_difference_m"] == pytest.approx(5.0)
    assert segmentation["ngrir_observed_recovery"] == {
        "enabled": True,
        "max_range_delta_m": pytest.approx(5.0),
        "max_same_label_3d_distance_m": pytest.approx(1.0),
    }

    merge = parameters["merge"]
    assert merge["maximum_point_distance_m"] == pytest.approx(1.8)
    assert merge["vertical_ground_cleanup"] == {
        "enabled": True,
        "minimum_vertical_span_m": pytest.approx(0.03),
        "maximum_ground_height_m": pytest.approx(0.40),
        "minimum_elevated_cluster_points": 3,
    }
    assert merge["front_left"] == {
        "enabled": True,
        "front_side": "maximum",
        "left_side": "minimum",
    }
    assert merge["front_right"] == {
        "enabled": True,
        "front_side": "minimum",
        "right_side": "maximum",
    }
    assert merge["rear"] == {
        "enabled": True,
        "left_side": "maximum",
        "right_side": "minimum",
    }


def test_one_millisecond_nearest_stamp_synchronization(parameters):
    synchronization = parameters["synchronization"]
    assert synchronization["tolerance_ms"] == pytest.approx(1.0)
    # At 10 Hz this is a 6.4 s application-level transport reorder horizon.
    # Bind the subscription history to the same capacity so DDS cannot become
    # a smaller hidden queue in front of the tested synchronizer.
    assert synchronization["queue_size"] == 64
    assert synchronization["qos_depth"] == synchronization["queue_size"]
    assert (
        synchronization["processing_queue_size"]
        == synchronization["queue_size"]
    )
    assert synchronization["input_reliability"] == "reliable"
    assert synchronization["strict_input_frame_id"] is True

    qos_path = REPOSITORY_ROOT / "config" / "laguna_replay_reliable_qos.yaml"
    qos = yaml.safe_load(qos_path.read_text(encoding="utf-8"))
    lidar_topics = {
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
    }
    # The backend replay contract is the three reliable LiDAR inputs.  A
    # transient-local /tf_static override may be present for late-joining GUI
    # clients, but it is deliberately optional for a backend-only checkout.
    assert lidar_topics <= set(qos)
    assert set(qos) <= lidar_topics | {"/tf_static"}
    for topic in lidar_topics:
        profile = qos[topic]
        assert profile["reliability"] == "reliable"
        assert profile["durability"] == "volatile"
        assert profile["depth"] == synchronization["qos_depth"]
        assert profile["depth"] >= synchronization["queue_size"]
    if "/tf_static" in qos:
        assert qos["/tf_static"] == {
            "reliability": "reliable",
            "durability": "transient_local",
            "history": "keep_last",
            "depth": 100,
        }

    visualization = parameters["visualization"]
    assert visualization["enabled"] is True
    assert visualization["marker_minimum_points"] > 0
    assert visualization["publish_every_n_sets"] == 5


def test_stage_a_unconfigured_runtime_keeps_transport_reorder_horizon():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    assert '"synchronization.queue_size", 64)' in source
    assert '"synchronization.qos_depth", 64)' in source
    assert '"synchronization.processing_queue_size", 64)' in source
    assert '"motion_compensation.odom_buffer_s", 15.0)' in source
    assert "std::size_t sync_queue_size_{64U};" in source
    assert "std::size_t input_qos_depth_{64U};" in source
    assert "std::size_t processing_queue_size_{64U};" in source
    assert "double odometry_buffer_s_{15.0};" in source


def test_stage_a_composed_callbacks_and_queue_handoff_are_thread_safe():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    assert "lidar_callback_groups_[index] =" in source
    assert (
        "options.callback_group = lidar_callback_groups_[index];" in source
    )
    assert "odometry_callback_group_ =" in source
    assert "options.callback_group = odometry_callback_group_;" in source
    # One call site in the three-sensor loop plus one odometry call site.
    assert source.count("rclcpp::CallbackGroupType::MutuallyExclusive") == 2
    assert "queue_mutex_ -> processing_queue_mutex_" in source
    assert (
        "synchronized.enqueued_steady_time = std::chrono::steady_clock::now();"
        in source
    )
    receive = source[
        source.index("void receive_cloud(") : source.index(
            "\n  void processing_loop()", source.index("void receive_cloud(")
        )
    ]
    assert receive.index("callback_arrival_steady_time") < receive.index(
        "std::lock_guard<std::mutex> lock(queue_mutex_)"
    )
    assert (
        "synchronizer_->push(sensor_index, stamp_ns, std::move(cloud),"
        in receive
    )
    assert "callback_arrival_steady_time);" in receive


def test_stage_a_input_transport_timing_uses_jazzy_message_info_and_is_bounded(
    parameters,
):
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    header = (
        REPOSITORY_ROOT
        / "include"
        / "lidar_detection"
        / "input_transport_timing.hpp"
    ).read_text(encoding="utf-8")

    assert parameters["diagnostics"][
        "input_transport_gap_warning_ms"
    ] == pytest.approx(150.0)
    assert "const rclcpp::MessageInfo &message_info" in source
    assert "message_info.get_rmw_message_info()" in source
    assert "rmw_message_info.source_timestamp" in source
    assert "rmw_message_info.received_timestamp" in source
    receive = source[
        source.index("void receive_cloud(") : source.index(
            "\n  void processing_loop()", source.index("void receive_cloud(")
        )
    ]
    assert receive.index("callback_arrival_steady_time = SteadyClock::now()") < (
        receive.index("ReceiveCallbackActivity callback_activity")
    )
    assert receive.index("callback_arrival_steady_time = SteadyClock::now()") < (
        receive.index("std::lock_guard<std::mutex> lock(queue_mutex_)")
    )
    assert "input_transport_timing[sensor_index].observe(" in receive

    for sensor in ("front", "left", "right"):
        assert sensor in source
    for timing_layer in (
        "publisher_source_timestamp_",
        "rmw_received_timestamp_",
        "callback_entry_steady_",
    ):
        assert f'prefix + "{timing_layer}"' in source
    for scalar_suffix in (
        "last_gap_ms",
        "maximum_gap_ms",
        "gaps_over_threshold",
        "non_positive_timestamps",
        "non_strict_order_transitions",
    ):
        assert f'prefix + "{scalar_suffix}"' in source
    assert "std::vector" not in header
    assert "std::deque" not in header


def test_stage_a_finalize_service_is_poll_stable_reopenable_and_drains_eof():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    header = (
        REPOSITORY_ROOT
        / "include"
        / "lidar_detection"
        / "segmentation_finalize_state.hpp"
    ).read_text(encoding="utf-8")
    cmake = (REPOSITORY_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    package = (REPOSITORY_ROOT / "package.xml").read_text(encoding="utf-8")

    service_name = "/laguna_segmentation/finalize_replay_window"
    assert f'"{service_name}"' in source
    assert service_name in header
    assert "create_service<std_srvs::srv::Trigger>" in source
    assert "find_package(std_srvs REQUIRED)" in cmake
    assert cmake.count("  std_srvs") >= 2
    assert "<depend>std_srvs</depend>" in package

    finalize_start = source.index("void finalize_replay_window(")
    finalize_end = source.index("\n  void receive_odometry", finalize_start)
    finalize = source[finalize_start:finalize_end]
    assert finalize.index("finalize_state_mutex_") < finalize.index(
        "queue_mutex_"
    ) < finalize.index("processing_queue_mutex_")
    assert finalize.index("if (state.quiet)") < finalize.index(
        "synchronizer_->flush_unmatched()"
    )
    assert "if (flush.total_skew_drops() > 0U)" in finalize
    assert "++counters_.eof_flush_events;" in finalize
    assert "state.processing_active_sets = active_processing_sets_;" in finalize
    assert "state.published_output_sets = counters_.published_output_sets;" in finalize
    assert "response.success = state.closed;" in finalize
    assert "segmentation_finalize_state_json(state)" in finalize
    assert "publish_diagnostics" not in finalize
    assert "odometry_condition_.notify_all();" in finalize

    begin_start = source.index("void begin_receive_callback(")
    begin_end = source.index("\n  void finish_receive_callback", begin_start)
    begin = source[begin_start:begin_end]
    assert "eof_finalization_requested_.store(false);" in begin
    assert "eof_finalization_requested_.store(true);" in finalize
    assert "eof_finalization_requested_.load()" in source

    for forbidden in ("request_count", "quiet_age", "steady_timestamp"):
        assert forbidden not in header
    for required in (
        "received",
        "sync_skew_drops",
        "sync_queue_overflow_drops",
        "frame_mismatches",
        "sync_queue_depths",
        "eof_flush",
        "synchronized_sets",
        "processed_sets",
        "published_output_sets",
        "processing_errors",
        "processing_queue",
        "motion_compensation_dropped_sets",
        "odometry_wait_timeouts",
        "last_output_header_stamp_ns",
    ):
        assert required in header


def test_stage_a_queue_wait_is_separate_from_paper_compute_latency():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    for diagnostic_key in (
        "sync_queue_dwell_ms",
        "maximum_sync_queue_dwell_ms",
        "processing_queue_wait_ms",
        "maximum_processing_queue_wait_ms",
        "post_sync_wall_latency_ms",
        "maximum_post_sync_wall_latency_ms",
        "application_end_to_end_wall_latency_ms",
        "maximum_application_end_to_end_wall_latency_ms",
        "latency_scope_contract",
        "application_latency_boundary",
    ):
        assert f'"{diagnostic_key}"' in source
    assert "processing_start - synchronized.enqueued_steady_time" in source
    assert "output_finish - synchronized.enqueued_steady_time" in source
    assert (
        "output_finish -\n"
        "                  synchronized.earliest_callback_arrival_steady_time"
        in source
    )
    worker = source[
        source.index("void processing_loop()") : source.index(
            "\n  std::size_t processing_queue_depth",
            source.index("void processing_loop()"),
        )
    ]
    assert worker.index("processing_queue_.pop_front();") < worker.index(
        "processing_start = SteadyClock::now();"
    )
    assert worker.index("processing_start = SteadyClock::now();") < worker.index(
        "++active_processing_sets_;"
    )
    assert "process_synchronized_set(synchronized, processing_start," in worker
    assert (
        "latency_ms_and_total_latency_ms_exclude_sync_and_processing_" in source
    )
    assert "starts_at_earliest_lidar_subscription_callback_arrival" in source
    # The old name implied an end-to-end scope despite omitting sync dwell.
    assert '"end_to_end_wall_latency_ms"' not in source
    assert '"maximum_end_to_end_wall_latency_ms"' not in source


def test_laguna_motion_compensation_contract(parameters):
    motion = parameters["motion_compensation"]
    synchronization = parameters["synchronization"]
    assert motion["enabled"] is True
    assert motion["ego_odometry_topic"] == "/localization/global/odom"
    assert motion["map_frame"] == "map"
    assert motion["ego_child_frame"] == "cg"
    assert motion["ego_rear_to_cg_x_m"] == pytest.approx(1.248)
    assert motion["odom_maximum_side_gap_s"] == pytest.approx(0.020)
    assert motion["bucket_width_s"] == pytest.approx(0.005)
    assert motion["reference_time"] == "scan_end"
    assert motion["odom_buffer_s"] == pytest.approx(15.0)
    canonical_required_horizon_s = (
        2.0 * synchronization["queue_size"] / 10.0
        + motion["maximum_capture_span_s"]
    )
    assert canonical_required_horizon_s == pytest.approx(12.92)
    assert motion["odom_buffer_s"] >= 15.0
    assert motion["odom_buffer_s"] >= canonical_required_horizon_s
    assert motion["odom_wait_timeout_s"] == pytest.approx(0.100)


def test_stage_a_odometry_buffer_diagnostic_states_validation_boundary():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    for diagnostic_key in (
        "odometry_buffer_s",
        "odometry_buffer_coverage_contract",
        "odometry_buffer_runtime_invariant",
        "odometry_subscription_qos_depth",
        "odometry_subscription_qos_coverage_contract",
    ):
        assert f'"{diagnostic_key}"' in source
    assert "canonical_15.0s_exceeds_two_64_frame_queues_at_10hz" in source
    assert "scan_span_equals_12.92s" in source
    assert "static constexpr std::size_t kOdometryQosDepth = 4000U;" in source
    assert "rclcpp::QoS(rclcpp::KeepLast(kOdometryQosDepth))" in source
    assert "4000_samples_covers_20s_at_approximately_200hz" in source
    assert (
        "static_cast<double>(sync_queue_size_) +\n"
        "         static_cast<double>(processing_queue_size_)"
        in source
    )


def test_stage_a_odometry_buffer_resets_only_from_ros_clock_epoch():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    helper = (
        REPOSITORY_ROOT
        / "include"
        / "lidar_detection"
        / "odometry_replay_epoch.hpp"
    ).read_text(encoding="utf-8")
    receive = source[
        source.index("void receive_odometry(") : source.index(
            "\n  void receive_cloud(", source.index("void receive_odometry(")
        )
    ]

    assert receive.index("now().nanoseconds()") < receive.index(
        "stamp_nanoseconds(message.header.stamp)"
    )
    assert "observe_odometry_replay_epoch(" in receive
    assert "odometry_replay_epoch_guard_" in receive
    assert "odometry_buffer_" in receive
    assert "message.header.stamp" not in receive[
        : receive.index("observe_odometry_replay_epoch(")
    ]
    assert "pose_buffer.clear();" in helper
    assert "ReplayTimeObservation::kBackwardJump" in helper
    for diagnostic_key in (
        "odometry_buffer_epoch_resets",
        "odometry_samples_discarded_on_epoch_reset",
        "odometry_epoch_reset_clock",
    ):
        assert f'"{diagnostic_key}"' in source
    assert (
        'add_value(status, "odometry_epoch_reset_clock", "ROS_TIME")'
        in source
    )


def test_stage_a_shutdown_abandons_pending_work_for_both_motion_modes():
    source = (REPOSITORY_ROOT / "src" / "segmentation_node.cpp").read_text(
        encoding="utf-8"
    )
    destructor_start = source.index("~LagunaSegmentationNode() override")
    destructor_end = source.index("\nprivate:", destructor_start)
    destructor = source[destructor_start:destructor_end]
    assert destructor.index("publish_gate_mutex_") < destructor.index(
        "stop_processing_.store(true)"
    )
    assert destructor.index("stop_processing_.store(true)") < destructor.index(
        "processing_queue_mutex_"
    )
    assert destructor.index("processing_queue_mutex_") < destructor.index(
        "processing_queue_.swap(abandoned)"
    )
    assert "processing_queue_condition_.notify_all();" in destructor

    receive_start = source.index("void receive_cloud(")
    receive_end = source.index("\n  void processing_loop()", receive_start)
    receive = source[receive_start:receive_end]
    assert receive.index("processing_lock(processing_queue_mutex_)") < receive.index(
        "if (stop_processing_.load())"
    )
    assert receive.index("if (stop_processing_.load())") < receive.index(
        "processing_queue_.push_back"
    )

    worker_start = source.index("void processing_loop()")
    worker_end = source.index("\n  std::size_t processing_queue_depth", worker_start)
    worker = source[worker_start:worker_end]
    assert "if (stop_processing_.load()) {\n          return;" in worker
    assert "stop_processing_.load() && processing_queue_.empty()" not in worker

    common_stop = source.index(
        "Applies to both motion-enabled and motion-disabled processing paths"
    )
    motion_branch = source.index(
        "if (motion_compensation_enabled_)", common_stop
    )
    assert common_stop < source.index("if (stop_processing_.load())", common_stop)
    assert source.index("if (stop_processing_.load())", common_stop) < motion_branch
    process_end = source.index("\n  Cloud make_cloud", common_stop)
    process = source[common_stop:process_end]
    assert process.count("publish_gate_mutex_") == 3
    for call in (
        "clustered_non_ground_publisher_->publish",
        "latency_publisher_->publish",
        "publish_motion_compensation_drop_diagnostic",
        "publish_diagnostics",
        "publish_error_diagnostic",
    ):
        assert call in process
    assert "++counters_.published_output_sets;" in process
    for diagnostic_key in (
        "processing_queue_abandoned_on_shutdown",
        "processing_queue_rejected_after_stop",
        "processing_shutdown_contract",
    ):
        assert f'"{diagnostic_key}"' in source


def test_reuses_perception_ws_decoder_contract_without_duplicate_decoder(parameters):
    assert "decoder" not in parameters
    assert not (
        REPOSITORY_ROOT
        / "include"
        / "lidar_detection"
        / "pointcloud2_decoder.hpp"
    ).exists()
    assert not (REPOSITORY_ROOT / "src" / "pointcloud2_decoder.cpp").exists()

    cmake = (REPOSITORY_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "PERCEPTION_WS_ROOT" in cmake
    assert "src/perception_ws_luminar_adapter.cpp" in cmake
    assert "src/pointcloud2_decoder.cpp" not in cmake


def test_release_metadata_and_workspace_dependency_contract():
    package = ET.parse(REPOSITORY_ROOT / "package.xml").getroot()
    assert (REPOSITORY_ROOT / "LICENSE").is_file()
    assert package.findtext("license") == "Apache-2.0"
    assert package.findtext("maintainer") == "FieldDiTian"
    assert package.findtext("maintainer").strip()
    assert any(
        element.text == "small_gicp" for element in package.findall("depend")
    )

    cmake = (REPOSITORY_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "LIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE" in cmake
    assert "LIDAR_DETECTION_LUMINAR_SDK_ROOT" in cmake
    assert "LIDAR_DETECTION_SMALL_GICP_PREFIX" in cmake
    assert 'find_package(small_gicp 1.0.0 CONFIG REQUIRED' in cmake


def test_installed_script_runtime_dependencies_are_declared():
    package = ET.parse(REPOSITORY_ROOT / "package.xml").getroot()
    declared = {
        element.text
        for tag in ("depend", "exec_depend")
        for element in package.findall(tag)
        if element.text is not None
    }
    assert {
        "nav_msgs",
        "python3-numpy",
        "python3-scipy",
        "python3-yaml",
        "race_msgs",
        "rclpy",
        "rmw_fastrtps_cpp",
        "rosbag2_py",
        "rosbag2_storage_mcap",
        "rosidl_runtime_py",
        "sensor_msgs_py",
        "std_srvs",
    } <= declared


def test_fastdds_large_pointcloud_profile_is_explicit_and_bounded():
    root = ET.parse(FAST_DDS_PROFILE_PATH).getroot()
    qualified = f"{{{FAST_DDS_NAMESPACE_URI}}}"
    assert root.tag == f"{qualified}dds"

    profiles = root.find("./fd:profiles", FAST_DDS_NS)
    assert profiles is not None
    descriptors = root.findall(
        "./fd:profiles/fd:transport_descriptors/fd:transport_descriptor",
        FAST_DDS_NS,
    )
    assert len(descriptors) == 2

    by_id = {}
    for descriptor in descriptors:
        transport_id = descriptor.findtext("fd:transport_id", namespaces=FAST_DDS_NS)
        transport_type = descriptor.findtext("fd:type", namespaces=FAST_DDS_NS)
        assert transport_id is not None
        assert transport_type is not None
        by_id[transport_id] = (transport_type, descriptor)
    assert set(by_id) == {"laguna_udp_v4", "laguna_shm_32m"}
    assert by_id["laguna_udp_v4"][0] == "UDPv4"
    assert by_id["laguna_shm_32m"][0] == "SHM"

    shared_memory = by_id["laguna_shm_32m"][1]
    assert shared_memory.findtext(
        "fd:segment_size", namespaces=FAST_DDS_NS
    ) == "33554432"
    assert shared_memory.findtext(
        "fd:port_queue_capacity", namespaces=FAST_DDS_NS
    ) == "1024"

    participants = root.findall("./fd:profiles/fd:participant", FAST_DDS_NS)
    assert len(participants) == 1
    participant = participants[0]
    assert participant.attrib == {
        "profile_name": "laguna_large_pointcloud_transport",
        "is_default_profile": "true",
    }
    assert [
        node.text
        for node in participant.findall(
            "./fd:rtps/fd:userTransports/fd:transport_id", FAST_DDS_NS
        )
    ] == ["laguna_udp_v4", "laguna_shm_32m"]
    assert participant.findtext(
        "./fd:rtps/fd:useBuiltinTransports", namespaces=FAST_DDS_NS
    ) == "false"


def test_map_audit_is_reported_but_does_not_gate_stage_a(tmp_path):
    audit = _load_audit_module()
    missing_map = audit.audit_map(tmp_path / "missing_map.pcd")
    assert missing_map["failures"] == ["map file is missing"]
    assert missing_map["stage_scope"] == "Stage B and later"
    assert missing_map["affects_stage_a_verdict"] is False

    report = {
        "perception_ws": {"failures": []},
        "urdf": {"failures": []},
        "bag": {"failures": []},
        "map": missing_map,
    }
    result = audit.apply_stage_gates(report)

    assert result["passed"] is True
    assert result["stage_a_passed"] is True
    assert result["verdict"] == "PASS"
    assert result["stage_gates"]["stage_a"]["passed"] is True
    assert result["stage_gates"]["stage_b_and_later"]["passed"] is False
    assert result["stage_gates"]["stage_b_and_later"]["verdict"] == "FAIL"


def test_stage_a_audit_failure_still_fails_top_level_verdict():
    audit = _load_audit_module()
    report = {
        "perception_ws": {"failures": ["decoder contract changed"]},
        "urdf": {"failures": []},
        "bag": {"failures": []},
        "map": {"failures": []},
    }

    result = audit.apply_stage_gates(report)

    assert result["passed"] is False
    assert result["stage_a_passed"] is False
    assert result["verdict"] == "FAIL"
    assert result["stage_gates"]["stage_a"]["failures_by_audit"] == {
        "perception_ws": ["decoder contract changed"]
    }
    assert result["stage_gates"]["stage_b_and_later"]["passed"] is True


def test_assumption_audit_accepts_an_explicit_per_dataset_decode_config(
    tmp_path, monkeypatch
):
    audit = _load_audit_module()
    repository = tmp_path / "perception-ws"
    decoder = (
        repository
        / "src/pcap/src/decoders/luminar_iris_decoder.cpp"
    )
    codec = (
        repository
        / "src/pcap/thirdparty/luminar_sdk/lib/"
        "lum_drivers_lidar_iris_codecs/include/"
        "lum_drivers_lidar_iris_codecs/combined_layer_codec.h"
    )
    decoder.parent.mkdir(parents=True)
    codec.parent.mkdir(parents=True)
    decoder.write_text(
        "\n".join(
            (
                "field.datatype = sensor_msgs::msg::PointField::FLOAT64",
                "const double rel_sec = 0.0;",
                "UnstructuredCombinedLayer",
            )
        )
    )
    codec.write_text("// sdk codec\n")
    dataset_config = tmp_path / "run2_decode.yaml"
    dataset_config.write_text("sensor_groups: []\n")
    monkeypatch.setattr(audit, "EXPECTED_DECODER_SHA256", audit._sha256(decoder))
    monkeypatch.setattr(audit, "git_state", lambda _: {"head": "test"})

    report = audit.audit_perception_ws(repository, dataset_config)

    assert report["failures"] == []
    assert report["decode_config_path"] == str(dataset_config.resolve())
    assert report["decode_config_sha256"] == audit._sha256(dataset_config)


def test_assumption_audit_cli_preserves_explicit_decode_config():
    audit = _load_audit_module()
    arguments = audit.parse_arguments(
        [
            "--bag",
            "/tmp/decoded",
            "--decode-config",
            "/tmp/run2_decode.yaml",
        ]
    )

    assert arguments.bag == Path("/tmp/decoded")
    assert arguments.decode_config == Path("/tmp/run2_decode.yaml")
