#!/usr/bin/env python3
"""Publish a Foxglove-only Laguna id=10 ground-truth overlay.

The node subscribes only to ``/perception/tracked_objects`` and accepts only
the transponder-derived object with ``source=1`` and ``id=10``.  It publishes
only ``/reference/id10_markers``.  It is deliberately outside the Stage A/B/C
data path and never invents a reference for an uninstrumented vehicle such as
the Cybertruck.

The marker construction below is ROS-independent so its selection, geometry,
and fail-closed behavior can be tested without starting a ROS graph.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence


INPUT_TOPIC = "/perception/tracked_objects"
OUTPUT_TOPIC = "/reference/id10_markers"
MAP_FRAME = "map"
TRANSPONDER_SOURCE = 1
TARGET_ID = 10


@dataclass(frozen=True)
class TrackedObjectSample:
    """ROS-independent subset of one ``race_msgs/TrackedObject``."""

    source: int
    object_id: int
    sequence_number: int
    stamp_ns: int
    frame_id: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    body_velocity: tuple[float, float, float]


@dataclass(frozen=True)
class OverlayGeometry:
    """Vehicle dimensions and display-only marker sizing."""

    vehicle_length_m: float = 4.8666334
    vehicle_width_m: float = 2.0241857
    vehicle_height_m: float = 1.2
    # Preserve /perception/tracked_objects pose coordinates by default.  This
    # matches the existing offline id=10 reference overlay exactly; a different
    # reference-point convention may opt into a positive display-only offset.
    rear_axle_to_center_m: float = 0.0
    velocity_arrow_seconds: float = 0.35
    minimum_arrow_length_m: float = 0.15


@dataclass(frozen=True)
class MarkerSpec:
    """Minimal, middleware-independent representation of one ROS marker."""

    action: str
    marker_type: str
    namespace: str
    marker_id: int
    frame_id: str
    stamp_ns: int
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    points: tuple[tuple[float, float, float], ...] = ()
    text: str = ""


def _all_finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(value) for value in values)


def _valid_geometry(geometry: OverlayGeometry) -> bool:
    values = (
        geometry.vehicle_length_m,
        geometry.vehicle_width_m,
        geometry.vehicle_height_m,
        geometry.rear_axle_to_center_m,
        geometry.velocity_arrow_seconds,
        geometry.minimum_arrow_length_m,
    )
    return (
        _all_finite(values)
        and geometry.vehicle_length_m > 0.0
        and geometry.vehicle_width_m > 0.0
        and geometry.vehicle_height_m > 0.0
        and geometry.rear_axle_to_center_m >= 0.0
        and geometry.velocity_arrow_seconds > 0.0
        and geometry.minimum_arrow_length_m > 0.0
    )


def _valid_reference(sample: TrackedObjectSample) -> bool:
    quaternion_norm = math.sqrt(
        sum(component * component for component in sample.orientation)
    )
    return (
        sample.source == TRANSPONDER_SOURCE
        and sample.object_id == TARGET_ID
        and sample.frame_id == MAP_FRAME
        and sample.stamp_ns >= 0
        and _all_finite(
            (
                *sample.position,
                *sample.orientation,
                *sample.body_velocity,
            )
        )
        and quaternion_norm > 1.0e-9
    )


def select_reference(
    samples: Sequence[TrackedObjectSample],
) -> TrackedObjectSample | None:
    """Select only the newest valid transponder id=10 sample.

    A perception-sourced id=10 is intentionally ignored, as is every
    transponder object with another ID.  This prevents an uninstrumented object
    from being presented as ground truth.
    """

    candidates = [sample for sample in samples if _valid_reference(sample)]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda sample: (sample.stamp_ns, sample.sequence_number),
    )


def quaternion_to_yaw(
    orientation: tuple[float, float, float, float],
) -> float:
    """Return planar yaw from a finite, non-zero quaternion."""

    x, y, z, w = orientation
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm <= 1.0e-9:
        raise ValueError("orientation quaternion must be finite and non-zero")
    x /= norm
    y /= norm
    z /= norm
    w /= norm
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Construct a normalized planar quaternion."""

    if not math.isfinite(yaw):
        raise ValueError("yaw must be finite")
    half_yaw = 0.5 * yaw
    return (0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw))


def wire_box_points(
    length_m: float,
    width_m: float,
    height_m: float,
) -> tuple[tuple[float, float, float], ...]:
    """Return LINE_LIST points for a local-frame 3-D vehicle wire box."""

    if (
        not _all_finite((length_m, width_m, height_m))
        or length_m <= 0.0
        or width_m <= 0.0
        or height_m <= 0.0
    ):
        raise ValueError("wire-box dimensions must be finite and positive")
    half_length = 0.5 * length_m
    half_width = 0.5 * width_m
    corners = (
        (half_length, half_width, 0.0),
        (half_length, -half_width, 0.0),
        (-half_length, -half_width, 0.0),
        (-half_length, half_width, 0.0),
        (half_length, half_width, height_m),
        (half_length, -half_width, height_m),
        (-half_length, -half_width, height_m),
        (-half_length, half_width, height_m),
    )
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    return tuple(corners[index] for edge in edges for index in edge)


def _clear_spec(stamp_ns: int) -> MarkerSpec:
    return MarkerSpec(
        action="delete_all",
        marker_type="none",
        namespace="",
        marker_id=0,
        frame_id=MAP_FRAME,
        stamp_ns=max(0, stamp_ns),
    )


def build_marker_specs(
    samples: Sequence[TrackedObjectSample],
    *,
    array_stamp_ns: int = 0,
    geometry: OverlayGeometry = OverlayGeometry(),
) -> tuple[MarkerSpec, ...]:
    """Build one DELETEALL plus the valid id=10 map-frame overlay.

    When no valid reference is present the result contains DELETEALL only, so a
    stale box can never be mistaken for a Cybertruck or another vehicle.
    """

    if not _valid_geometry(geometry):
        raise ValueError("overlay geometry is invalid")
    reference = select_reference(samples)
    if reference is None:
        return (_clear_spec(array_stamp_ns),)

    stamp_ns = reference.stamp_ns
    yaw = quaternion_to_yaw(reference.orientation)
    body_vx, body_vy, _ = reference.body_velocity
    speed_mps = math.hypot(body_vx, body_vy)
    velocity_yaw = (
        yaw + math.atan2(body_vy, body_vx)
        if speed_mps > 1.0e-9
        else yaw
    )
    rear_x, rear_y, rear_z = reference.position
    center_x = rear_x + geometry.rear_axle_to_center_m * math.cos(yaw)
    center_y = rear_y + geometry.rear_axle_to_center_m * math.sin(yaw)
    center_z = rear_z

    yellow = (1.0, 0.90, 0.05, 1.0)
    box_pose = (center_x, center_y, center_z)
    box_orientation = yaw_quaternion(yaw)
    clear = _clear_spec(stamp_ns)
    box = MarkerSpec(
        action="add",
        marker_type="line_list",
        namespace="reference_id10_transponder_box",
        marker_id=TARGET_ID,
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        position=box_pose,
        orientation=box_orientation,
        scale=(0.16, 0.0, 0.0),
        color=yellow,
        points=wire_box_points(
            geometry.vehicle_length_m,
            geometry.vehicle_width_m,
            geometry.vehicle_height_m,
        ),
    )
    heading = MarkerSpec(
        action="add",
        marker_type="arrow",
        namespace="reference_id10_body_heading",
        marker_id=TARGET_ID,
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        position=(
            center_x,
            center_y,
            center_z + 0.5 * geometry.vehicle_height_m,
        ),
        orientation=box_orientation,
        scale=(0.5 * geometry.vehicle_length_m, 0.22, 0.22),
        color=yellow,
    )
    velocity = MarkerSpec(
        action="add",
        marker_type="arrow",
        namespace="reference_id10_velocity",
        marker_id=TARGET_ID,
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        position=(
            center_x,
            center_y,
            center_z + 0.75 * geometry.vehicle_height_m,
        ),
        orientation=yaw_quaternion(velocity_yaw),
        scale=(
            max(
                geometry.minimum_arrow_length_m,
                speed_mps * geometry.velocity_arrow_seconds,
            ),
            0.30,
            0.30,
        ),
        color=yellow,
    )
    label = MarkerSpec(
        action="add",
        marker_type="text",
        namespace="reference_id10_label",
        marker_id=TARGET_ID,
        frame_id=MAP_FRAME,
        stamp_ns=stamp_ns,
        position=(
            center_x,
            center_y,
            center_z + geometry.vehicle_height_m + 0.8,
        ),
        scale=(0.0, 0.0, 0.55),
        color=yellow,
        text=(
            f"GT id=10 | pos=({rear_x:.2f}, {rear_y:.2f}) m"
            f" | speed={speed_mps:.2f} m/s"
            f" ({speed_mps * 3.6:.1f} km/h)"
        ),
    )
    return (clear, box, heading, velocity, label)


def _create_ros_node_class():
    """Import ROS lazily so pure-function tests need no ROS graph."""

    import rclpy
    from geometry_msgs.msg import Point
    from race_msgs.msg import TrackedObjectArray
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
        qos_profile_sensor_data,
    )
    from visualization_msgs.msg import Marker, MarkerArray

    marker_types = {
        "arrow": Marker.ARROW,
        "line_list": Marker.LINE_LIST,
        "text": Marker.TEXT_VIEW_FACING,
    }

    def sample_from_message(message) -> TrackedObjectSample:
        header = message.header
        return TrackedObjectSample(
            source=int(header.source),
            object_id=int(header.id),
            sequence_number=int(header.sequence_number),
            stamp_ns=(
                int(header.stamp.sec) * 1_000_000_000
                + int(header.stamp.nanosec)
            ),
            frame_id=str(header.frame_id),
            position=(
                float(message.pose.position.x),
                float(message.pose.position.y),
                float(message.pose.position.z),
            ),
            orientation=(
                float(message.pose.orientation.x),
                float(message.pose.orientation.y),
                float(message.pose.orientation.z),
                float(message.pose.orientation.w),
            ),
            body_velocity=(
                float(message.velocity.linear.x),
                float(message.velocity.linear.y),
                float(message.velocity.linear.z),
            ),
        )

    def marker_from_spec(spec: MarkerSpec):
        marker = Marker()
        marker.header.frame_id = spec.frame_id
        marker.header.stamp.sec = spec.stamp_ns // 1_000_000_000
        marker.header.stamp.nanosec = spec.stamp_ns % 1_000_000_000
        marker.ns = spec.namespace
        marker.id = spec.marker_id
        marker.action = (
            Marker.DELETEALL if spec.action == "delete_all" else Marker.ADD
        )
        marker.type = marker_types.get(spec.marker_type, Marker.CUBE)
        marker.pose.position.x = spec.position[0]
        marker.pose.position.y = spec.position[1]
        marker.pose.position.z = spec.position[2]
        marker.pose.orientation.x = spec.orientation[0]
        marker.pose.orientation.y = spec.orientation[1]
        marker.pose.orientation.z = spec.orientation[2]
        marker.pose.orientation.w = spec.orientation[3]
        marker.scale.x = spec.scale[0]
        marker.scale.y = spec.scale[1]
        marker.scale.z = spec.scale[2]
        marker.color.r = spec.color[0]
        marker.color.g = spec.color[1]
        marker.color.b = spec.color[2]
        marker.color.a = spec.color[3]
        marker.text = spec.text
        marker.points = [
            Point(x=point[0], y=point[1], z=point[2])
            for point in spec.points
        ]
        return marker

    class LagunaGtOverlayNode(Node):
        """One-way transponder-reference-to-Foxglove adapter."""

        def __init__(self) -> None:
            super().__init__("laguna_gt_overlay")
            geometry = OverlayGeometry(
                vehicle_length_m=float(
                    self.declare_parameter(
                        "vehicle_length_m", 4.8666334
                    ).value
                ),
                vehicle_width_m=float(
                    self.declare_parameter(
                        "vehicle_width_m", 2.0241857
                    ).value
                ),
                vehicle_height_m=float(
                    self.declare_parameter("vehicle_height_m", 1.2).value
                ),
                rear_axle_to_center_m=float(
                    self.declare_parameter(
                        "rear_axle_to_center_m", 0.0
                    ).value
                ),
                velocity_arrow_seconds=float(
                    self.declare_parameter(
                        "velocity_arrow_seconds", 0.35
                    ).value
                ),
            )
            if not _valid_geometry(geometry):
                raise ValueError("Laguna GT overlay geometry is invalid")
            self._geometry = geometry
            output_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self._publisher = self.create_publisher(
                MarkerArray, OUTPUT_TOPIC, output_qos
            )
            self._subscription = self.create_subscription(
                TrackedObjectArray,
                INPUT_TOPIC,
                self._tracked_objects_callback,
                qos_profile_sensor_data,
            )
            self.get_logger().info(
                "Foxglove-only GT overlay: "
                f"{INPUT_TOPIC} source={TRANSPONDER_SOURCE} id={TARGET_ID} "
                f"-> {OUTPUT_TOPIC}"
            )

        def _tracked_objects_callback(self, message) -> None:
            samples = tuple(
                sample_from_message(obj) for obj in message.objects
            )
            array_stamp_ns = (
                int(message.stamp.sec) * 1_000_000_000
                + int(message.stamp.nanosec)
            )
            specs = build_marker_specs(
                samples,
                array_stamp_ns=array_stamp_ns,
                geometry=self._geometry,
            )
            marker_array = MarkerArray()
            marker_array.markers = [
                marker_from_spec(spec) for spec in specs
            ]
            self._publisher.publish(marker_array)

    return rclpy, LagunaGtOverlayNode


def main(args: Sequence[str] | None = None) -> None:
    """Run the front-end-only ROS adapter."""

    rclpy, node_class = _create_ros_node_class()
    rclpy.init(args=args)
    node = node_class()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
