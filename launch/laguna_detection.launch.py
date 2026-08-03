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
    ground_pair_distance_override = LaunchConfiguration(
        "minimum_ground_pair_distance_m_override"
    )
    vertical_ground_cleanup_enabled_override = LaunchConfiguration(
        "vertical_ground_cleanup_enabled_override"
    )
    vertical_ground_cleanup_maximum_height_override = LaunchConfiguration(
        "vertical_ground_cleanup_maximum_height_m_override"
    )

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
            "minimum_ground_pair_distance_m_override": (
                ground_pair_distance_override
            ),
            "vertical_ground_cleanup_enabled_override": (
                vertical_ground_cleanup_enabled_override
            ),
            "vertical_ground_cleanup_maximum_height_m_override": (
                vertical_ground_cleanup_maximum_height_override
            ),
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
            DeclareLaunchArgument(
                "minimum_ground_pair_distance_m_override",
                default_value="",
                description=(
                    "Optional finite non-negative Stage-A ground-pair "
                    "distance override; empty preserves stage_a_params_file"
                ),
            ),
            DeclareLaunchArgument(
                "vertical_ground_cleanup_enabled_override",
                default_value="",
                description=(
                    "Optional exact true/false Stage-A vertical-ground-cleanup "
                    "override; empty preserves stage_a_params_file"
                ),
            ),
            DeclareLaunchArgument(
                "vertical_ground_cleanup_maximum_height_m_override",
                default_value="",
                description=(
                    "Optional finite signed Stage-A base_link maximum ground "
                    "height override; empty preserves stage_a_params_file"
                ),
            ),
            stage_a,
            stage_b,
        ]
    )
