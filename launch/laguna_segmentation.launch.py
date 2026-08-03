"""Launch Stage A segmentation with the race_common AV-24 LiDAR transforms."""

import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


GROUND_PAIR_DISTANCE_PARAMETER = (
    "segmentation.minimum_ground_pair_distance_m"
)
VERTICAL_GROUND_CLEANUP_ENABLED_PARAMETER = (
    "merge.vertical_ground_cleanup.enabled"
)
VERTICAL_GROUND_CLEANUP_MAXIMUM_HEIGHT_PARAMETER = (
    "merge.vertical_ground_cleanup.maximum_ground_height_m"
)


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


def _ground_pair_override_parameters(value_text):
    """Return an opt-in, typed parameter mapping applied after the YAML."""

    stripped = str(value_text).strip()
    if not stripped:
        return []
    try:
        value = float(stripped)
    except ValueError as error:
        raise ValueError(
            "minimum_ground_pair_distance_m_override must be a finite, "
            "non-negative number"
        ) from error
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            "minimum_ground_pair_distance_m_override must be a finite, "
            "non-negative number"
        )
    return [
        {
            GROUND_PAIR_DISTANCE_PARAMETER: ParameterValue(
                value, value_type=float
            )
        }
    ]


def _vertical_ground_cleanup_override_parameters(value_text):
    """Return an opt-in, typed bool mapping applied after the YAML."""

    value = str(value_text)
    if not value:
        return []
    if value not in ("true", "false"):
        raise ValueError(
            "vertical_ground_cleanup_enabled_override must be exactly "
            "'true' or 'false'"
        )
    return [
        {
            VERTICAL_GROUND_CLEANUP_ENABLED_PARAMETER: ParameterValue(
                value == "true", value_type=bool
            )
        }
    ]


def _vertical_ground_cleanup_maximum_height_override_parameters(value_text):
    """Return an opt-in signed finite base_link-height override."""

    stripped = str(value_text).strip()
    if not stripped:
        return []
    try:
        value = float(stripped)
    except ValueError as error:
        raise ValueError(
            "vertical_ground_cleanup_maximum_height_m_override must be a "
            "finite number"
        ) from error
    if not math.isfinite(value):
        raise ValueError(
            "vertical_ground_cleanup_maximum_height_m_override must be a "
            "finite number"
        )
    return [
        {
            VERTICAL_GROUND_CLEANUP_MAXIMUM_HEIGHT_PARAMETER: ParameterValue(
                value, value_type=float
            )
        }
    ]


def _segmentation_parameters(
    context,
    params_file,
    use_sim_time,
    ground_pair_distance_override,
    vertical_ground_cleanup_enabled_override,
    vertical_ground_cleanup_maximum_height_override,
):
    parameters = [params_file, {"use_sim_time": use_sim_time}]
    parameters.extend(
        _ground_pair_override_parameters(
            ground_pair_distance_override.perform(context)
        )
    )
    parameters.extend(
        _vertical_ground_cleanup_override_parameters(
            vertical_ground_cleanup_enabled_override.perform(context)
        )
    )
    parameters.extend(
        _vertical_ground_cleanup_maximum_height_override_parameters(
            vertical_ground_cleanup_maximum_height_override.perform(context)
        )
    )
    return parameters


def _launch_segmentation_node(
    context,
    params_file,
    use_sim_time,
    ground_pair_distance_override,
    vertical_ground_cleanup_enabled_override,
    vertical_ground_cleanup_maximum_height_override,
):
    return [
        Node(
            package="lidar_detection",
            executable="segmentation_node",
            name="laguna_segmentation",
            output="screen",
            parameters=_segmentation_parameters(
                context,
                params_file,
                use_sim_time,
                ground_pair_distance_override,
                vertical_ground_cleanup_enabled_override,
                vertical_ground_cleanup_maximum_height_override,
            ),
        )
    ]


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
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
            DeclareLaunchArgument(
                "minimum_ground_pair_distance_m_override",
                default_value="",
                description=(
                    "Optional finite non-negative Stage-A ground-pair "
                    "distance override; empty preserves params_file"
                ),
            ),
            DeclareLaunchArgument(
                "vertical_ground_cleanup_enabled_override",
                default_value="",
                description=(
                    "Optional exact true/false Stage-A vertical-ground-cleanup "
                    "override; empty preserves params_file"
                ),
            ),
            DeclareLaunchArgument(
                "vertical_ground_cleanup_maximum_height_m_override",
                default_value="",
                description=(
                    "Optional finite signed Stage-A base_link maximum ground "
                    "height override; empty preserves params_file"
                ),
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
            OpaqueFunction(
                function=_launch_segmentation_node,
                args=[
                    params_file,
                    use_sim_time,
                    ground_pair_distance_override,
                    vertical_ground_cleanup_enabled_override,
                    vertical_ground_cleanup_maximum_height_override,
                ],
            ),
        ]
    )
