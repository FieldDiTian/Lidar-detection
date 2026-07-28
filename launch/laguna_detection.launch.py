"""Launch paper-aligned Stage A segmentation and Stage B 2D detection."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("lidar_detection")
    stage_a_params_file = LaunchConfiguration("stage_a_params_file")
    stage_b_params_file = LaunchConfiguration("stage_b_params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")

    stage_a = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    package_share,
                    "launch",
                    "laguna_segmentation.launch.py",
                ]
            )
        ),
        launch_arguments={
            "params_file": stage_a_params_file,
            "use_sim_time": use_sim_time,
        }.items(),
    )

    stage_b = Node(
        package="lidar_detection",
        executable="vehicle_detection_node",
        name="laguna_vehicle_detection",
        output="screen",
        parameters=[
            stage_b_params_file,
            {"use_sim_time": use_sim_time},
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
                description="Stage B Laguna 2D detection parameter file",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use /clock while replaying Laguna rosbags",
            ),
            stage_a,
            stage_b,
        ]
    )
