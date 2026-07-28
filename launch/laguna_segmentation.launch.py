"""Launch Stage A segmentation with the race_common AV-24 LiDAR transforms."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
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
    params_file = LaunchConfiguration("params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("lidar_detection"),
                        "config",
                        "laguna_segmentation.yaml",
                    ]
                ),
                description="Stage A Laguna parameter file",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use /clock while replaying the decoded Laguna rosbag",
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
            Node(
                package="lidar_detection",
                executable="segmentation_node",
                name="laguna_segmentation",
                output="screen",
                parameters=[
                    params_file,
                    {"use_sim_time": use_sim_time},
                ],
            ),
        ]
    )
