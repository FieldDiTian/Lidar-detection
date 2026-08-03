from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
COMPOSED_LAUNCH = (
    ROOT / "launch" / "laguna_tracking_composed.launch.py"
).read_text(encoding="utf-8")

NODE_SOURCES = {
    "LagunaSegmentationNode": (
        ROOT / "src" / "segmentation_node.cpp"
    ).read_text(encoding="utf-8"),
    "VehicleDetectionNode": (
        ROOT / "src" / "vehicle_detection_node.cpp"
    ).read_text(encoding="utf-8"),
    "TargetTrackingNode": (
        ROOT / "src" / "target_tracking_node.cpp"
    ).read_text(encoding="utf-8"),
}


def test_each_node_source_retains_main_and_registers_a_component():
    for class_name, source in NODE_SOURCES.items():
        assert (
            f"explicit {class_name}(\n"
            "      const rclcpp::NodeOptions &options = rclcpp::NodeOptions())"
        ) in source
        assert f'RCLCPP_COMPONENTS_REGISTER_NODE(lidar_detection::{class_name})' in source
        assert "#ifdef LIDAR_DETECTION_COMPONENT_BUILD" in source
        assert "#else\nint main(int argc, char **argv)" in source


def test_stage_a_standalone_uses_explicit_five_thread_executor():
    source = NODE_SOURCES["LagunaSegmentationNode"]
    standalone_start = source.rindex("#else\nint main(int argc, char **argv)")
    standalone = source[standalone_start:]

    assert "rclcpp::spin(" not in standalone
    assert "rclcpp::executors::MultiThreadedExecutor executor(" in standalone
    assert "rclcpp::ExecutorOptions{},\n" in standalone
    assert "5U);" in standalone
    assert "executor.add_node(node);" in standalone
    assert "executor.spin();" in standalone
    assert "executor.remove_node(node);" in standalone
    assert standalone.index("executor.add_node(node);") < standalone.index(
        "executor.spin();"
    )


def test_cmake_builds_and_registers_three_shared_components():
    assert "find_package(rclcpp_components REQUIRED)" in CMAKE
    expected = {
        "segmentation_component": "LagunaSegmentationNode",
        "vehicle_detection_component": "VehicleDetectionNode",
        "target_tracking_component": "TargetTrackingNode",
    }
    for library, class_name in expected.items():
        assert f"add_library({library} SHARED" in CMAKE
        assert re.search(
            rf"rclcpp_components_register_nodes\({library}\s+"
            rf'"lidar_detection::{class_name}"',
            CMAKE,
        )
    assert CMAKE.count("LIDAR_DETECTION_COMPONENT_BUILD=1") == 3
    assert CMAKE.count("POSITION_INDEPENDENT_CODE ON") >= 2


def test_composed_launch_uses_one_mt_container_and_intra_process_for_abc():
    assert 'executable="component_container_mt"' in COMPOSED_LAUNCH
    assert 'name="laguna_detection_pipeline_mt"' in COMPOSED_LAUNCH
    for class_name in NODE_SOURCES:
        assert f'plugin="lidar_detection::{class_name}"' in COMPOSED_LAUNCH
    assert COMPOSED_LAUNCH.count(
        "extra_arguments=intra_process"
    ) == 3
    assert 'intra_process = [{"use_intra_process_comms": True}]' in (
        COMPOSED_LAUNCH
    )


def test_composed_launch_preserves_parameters_names_and_topic_contract():
    for argument_name in (
        "stage_a_params_file",
        "stage_b_params_file",
        "stage_c_params_file",
    ):
        assert argument_name in COMPOSED_LAUNCH
    for node_name in (
        "laguna_segmentation",
        "laguna_vehicle_detection",
        "laguna_target_tracking",
    ):
        assert f'name="{node_name}"' in COMPOSED_LAUNCH
    assert "remappings=" not in COMPOSED_LAUNCH
    assert 'namespace=""' in COMPOSED_LAUNCH
    assert '"visualization.enabled": False' in COMPOSED_LAUNCH


def test_composed_only_disables_stage_a_heavy_visualization_branch():
    segmentation = NODE_SOURCES["LagunaSegmentationNode"]
    canonical_config = (
        ROOT / "config" / "laguna_segmentation.yaml"
    ).read_text(encoding="utf-8")
    assert (
        'declare_parameter<bool>("visualization.enabled", true)'
        in segmentation
    )
    assert segmentation.count(
        "const bool publish_visualization ="
    ) == 2
    assert segmentation.count(
        "visualization_enabled_ &&"
    ) == 2
    assert (
        'add_value(status, "visualization_enabled",'
        in segmentation
    )
    assert "visualization:\n      enabled: true" in canonical_config
