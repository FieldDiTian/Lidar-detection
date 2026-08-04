#!/usr/bin/env python3

"""Start the only supported independent Laguna online review frontend.

This launch file deliberately owns no rosbag player and no perception node.
The online Stage A/B/C pipeline and its two immutable input bags are started
separately.  The frontend can therefore be stopped or restarted without
changing detector/tracker state.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


BRIDGE_TOPIC_WHITELIST = [
    "^/clock$",
    "^/tf$",
    "^/tf_static$",
    "^/bmp/(actual_path|left_boundary|right_boundary)$",
    # These are the only PointCloud2 topics exposed to Foxglove.  They are
    # the already-decoded perception-ws sensor inputs, not Stage A/B/C
    # intermediate or result clouds.
    "^/luminar_(front|left|right)/points$",
    "^/lidar_detection/frontend/canonical_track_boxes$",
    "^/lidar_detection/tracked_vehicle_poses$",
    "^/lidar_detection/(segmentation|vehicle_detection|"
    "vehicle_detection_total|target_tracking)_latency_ms$",
    "^/lidar_detection/(segmentation|vehicle_detection|"
    "target_tracking)_diagnostics$",
    "^/reference/id10_markers$",
]


def generate_launch_description() -> LaunchDescription:
    use_sim_time = ParameterValue(
        LaunchConfiguration("use_sim_time"), value_type=bool
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("address", default_value="127.0.0.1"),
            DeclareLaunchArgument("port", default_value="8765"),
            DeclareLaunchArgument(
                "send_buffer_limit",
                default_value="200000000",
                description=(
                    "Headroom for the three decoded Luminar PointCloud2 "
                    "streams plus markers, paths, TF, diagnostics, and plots"
                ),
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            Node(
                package="lidar_detection",
                executable="laguna_gt_overlay_node.py",
                name="laguna_gt_overlay",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time}],
            ),
            Node(
                package="lidar_detection",
                executable="laguna_track_box_overlay_node.py",
                name="laguna_track_box_overlay",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time}],
            ),
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="laguna_foxglove_bridge",
                output="screen",
                parameters=[
                    {
                        "address": LaunchConfiguration("address"),
                        "port": ParameterValue(
                            LaunchConfiguration("port"), value_type=int
                        ),
                        "send_buffer_limit": ParameterValue(
                            LaunchConfiguration("send_buffer_limit"),
                            value_type=int,
                        ),
                        "topic_whitelist": BRIDGE_TOPIC_WHITELIST,
                        # ROS launch cannot infer the element type of an empty
                        # parameter array.  An anchored expression matching no
                        # legal ROS name keeps these surfaces disabled.
                        "service_whitelist": ["^$"],
                        "param_whitelist": ["^$"],
                        "client_topic_whitelist": ["^$"],
                        "asset_uri_allowlist": ["^$"],
                        "capabilities": ["connectionGraph"],
                        "include_hidden": False,
                        "publish_client_count": True,
                        "use_sim_time": use_sim_time,
                    }
                ],
            ),
        ]
    )
