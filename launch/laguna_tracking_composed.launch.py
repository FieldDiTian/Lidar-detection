"""Launch Laguna Stage A/B/C in one multi-threaded component container."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare


def _static_lidar_transform(name, child_frame, xyz, yaw):
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=name,
        output="screen",
        arguments=[
            "--x",
            str(xyz[0]),
            "--y",
            str(xyz[1]),
            "--z",
            str(xyz[2]),
            "--roll",
            "0.0",
            "--pitch",
            "0.0",
            "--yaw",
            str(yaw),
            "--frame-id",
            "base_link",
            "--child-frame-id",
            child_frame,
        ],
    )


def generate_launch_description():
    package_share = FindPackageShare("lidar_detection")
    stage_a_params_file = LaunchConfiguration("stage_a_params_file")
    stage_b_params_file = LaunchConfiguration("stage_b_params_file")
    stage_c_params_file = LaunchConfiguration("stage_c_params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")
    intra_process = [{"use_intra_process_comms": True}]

    pipeline = ComposableNodeContainer(
        package="rclcpp_components",
        executable="component_container_mt",
        name="laguna_detection_pipeline_mt",
        namespace="",
        output="screen",
        composable_node_descriptions=[
            ComposableNode(
                package="lidar_detection",
                plugin="lidar_detection::LagunaSegmentationNode",
                name="laguna_segmentation",
                parameters=[
                    stage_a_params_file,
                    {
                        "use_sim_time": use_sim_time,
                        "visualization.enabled": False,
                    },
                ],
                extra_arguments=intra_process,
            ),
            ComposableNode(
                package="lidar_detection",
                plugin="lidar_detection::VehicleDetectionNode",
                name="laguna_vehicle_detection",
                parameters=[
                    stage_b_params_file,
                    {"use_sim_time": use_sim_time},
                ],
                extra_arguments=intra_process,
            ),
            ComposableNode(
                package="lidar_detection",
                plugin="lidar_detection::TargetTrackingNode",
                name="laguna_target_tracking",
                parameters=[
                    stage_c_params_file,
                    {"use_sim_time": use_sim_time},
                ],
                extra_arguments=intra_process,
            ),
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "stage_a_params_file",
                default_value=PathJoinSubstitution(
                    [
                        package_share,
                        "config",
                        "laguna_segmentation.yaml",
                    ]
                ),
                description="Stage A Laguna segmentation parameter file",
            ),
            DeclareLaunchArgument(
                "stage_b_params_file",
                default_value=PathJoinSubstitution(
                    [
                        package_share,
                        "config",
                        "laguna_vehicle_detection.yaml",
                    ]
                ),
                description="Stage B Laguna planar detection parameter file",
            ),
            DeclareLaunchArgument(
                "stage_c_params_file",
                default_value=PathJoinSubstitution(
                    [
                        package_share,
                        "config",
                        "laguna_target_tracking.yaml",
                    ]
                ),
                description="Stage C Laguna CVTR tracking parameter file",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use /clock while replaying Laguna rosbags",
            ),
            _static_lidar_transform(
                "base_to_luminar_front",
                "luminar_front",
                (2.222, 0.005, 0.448),
                0.0,
            ),
            _static_lidar_transform(
                "base_to_luminar_left",
                "luminar_left",
                (1.564, 0.149, 0.535),
                1.9634954084936207,
            ),
            _static_lidar_transform(
                "base_to_luminar_right",
                "luminar_right",
                (1.574, -0.153, 0.535),
                -1.9634954084936207,
            ),
            pipeline,
        ]
    )
