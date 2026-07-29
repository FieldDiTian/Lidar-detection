#!/usr/bin/env python3

"""Start the local-only Foxglove bridge and the audited Laguna demo bag."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _actions(context):
    bag_argument = LaunchConfiguration("bag").perform(context).strip()
    if not bag_argument:
        raise RuntimeError(
            "bag is required; pass bag:=/absolute/path/to/demo_bag"
        )
    bag = Path(bag_argument).expanduser()
    if not bag.exists():
        raise RuntimeError(f"Foxglove demo bag does not exist: {bag}")
    rate = float(LaunchConfiguration("rate").perform(context))
    if not rate > 0.0:
        raise RuntimeError("rate must be positive")
    read_ahead_queue_size = int(
        LaunchConfiguration("read_ahead_queue_size").perform(context)
    )
    if read_ahead_queue_size <= 0:
        raise RuntimeError("read_ahead_queue_size must be positive")
    loop = LaunchConfiguration("loop").perform(context).lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    command = [
        "ros2",
        "bag",
        "play",
        str(bag.resolve()),
        "--rate",
        str(rate),
        "--read-ahead-queue-size",
        str(read_ahead_queue_size),
    ]
    if loop:
        command.append("--loop")

    from launch.actions import ExecuteProcess

    return [
        Node(
            package="foxglove_bridge",
            executable="foxglove_bridge",
            name="foxglove_bridge",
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
                    "publish_client_count": True,
                }
            ],
        ),
        ExecuteProcess(
            cmd=command,
            output="screen",
            emulate_tty=True,
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "bag",
                default_value="",
                description=(
                    "Required absolute path to the audited self-contained "
                    "Foxglove demo MCAP bag"
                ),
            ),
            DeclareLaunchArgument(
                "address",
                default_value="127.0.0.1",
                description="Local-only bridge address; do not expose by default",
            ),
            DeclareLaunchArgument("port", default_value="8765"),
            DeclareLaunchArgument(
                "send_buffer_limit",
                default_value="100000000",
            ),
            DeclareLaunchArgument(
                "read_ahead_queue_size", default_value="10000"
            ),
            DeclareLaunchArgument("rate", default_value="0.1"),
            DeclareLaunchArgument("loop", default_value="true"),
            OpaqueFunction(function=_actions),
        ]
    )
