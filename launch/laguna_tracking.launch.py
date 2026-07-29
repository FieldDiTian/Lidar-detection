"""Launch paper-aligned Laguna Stage A, Stage B, and Stage C tracking."""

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
    stage_c_params_file = LaunchConfiguration("stage_c_params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")

    stages_a_b = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    package_share,
                    "launch",
                    "laguna_detection.launch.py",
                ]
            )
        ),
        launch_arguments={
            "stage_a_params_file": stage_a_params_file,
            "stage_b_params_file": stage_b_params_file,
            "use_sim_time": use_sim_time,
        }.items(),
    )

    stage_c = Node(
        package="lidar_detection",
        executable="target_tracking_node",
        name="laguna_target_tracking",
        output="screen",
        parameters=[
            stage_c_params_file,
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
            stages_a_b,
            stage_c,
        ]
    )
