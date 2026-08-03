#!/usr/bin/env python3
"""Publish a stable display-only overlay for canonical Stage-C tracks.

Stage C estimates planar motion course, not vehicle body heading.  Using course
to orient a rectangular vehicle model is therefore geometrically wrong.  This
frontend-only adapter reuses the Stage-C track's own ``source_index`` to retain
the last Stage-B body yaw and dimensions associated with each composite
``(track_epoch, track_id)``.  If body yaw is unavailable, it renders a
non-directional position glyph instead of hiding the canonical track.  It also
publishes a fixed ``base_link`` ego wire box on every track callback.  It never
filters, caps, or republishes canonical tracks and it has no output edge back
into Stage A, B, or C.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import struct
from typing import Any, Iterable, MutableMapping, Sequence


DETECTION_TOPIC = "/lidar_detection/vehicle_detections"
TRACK_TOPIC = "/lidar_detection/tracked_vehicles"
OUTPUT_TOPIC = "/lidar_detection/frontend/canonical_track_boxes"

MAP_FRAME = "map"
EGO_FRAME = "base_link"
DEFAULT_MARKER_LIFETIME_S = 0.5
DEFAULT_EGO_LENGTH_M = 4.8666334
DEFAULT_EGO_WIDTH_M = 2.0241857
DEFAULT_EGO_HEIGHT_M = 1.2
DEFAULT_EGO_REAR_TO_CG_X_M = 1.248
DEFAULT_FALLBACK_RADIUS_M = 1.25
VELOCITY_HORIZON_S = 0.5
MAX_VELOCITY_ARROW_LENGTH_M = 20.0

MARKER_ADD = "add"
MARKER_DELETE_ALL = "delete_all"
MARKER_LINE_LIST = "line_list"
MARKER_LINE_STRIP = "line_strip"
MARKER_ARROW = "arrow"
MARKER_TEXT = "text"

DETECTION_POINT_STEP = 84
DETECTION_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("yaw", 12, 7, 1),
    ("length", 16, 7, 1),
    ("width", 20, 7, 1),
    ("map_x", 24, 7, 1),
    ("map_y", 28, 7, 1),
    ("map_yaw", 32, 7, 1),
    ("heading_source", 36, 6, 1),
    ("cluster_label", 40, 5, 1),
    ("point_count", 44, 6, 1),
    ("reference_inliers", 48, 6, 1),
    ("variance_inliers", 52, 6, 1),
    ("variance_score", 56, 7, 1),
    ("observed_length", 60, 7, 1),
    ("observed_width", 64, 7, 1),
    ("map_support_distance", 68, 7, 1),
    ("track_lateral", 72, 7, 1),
    ("track_half_width", 76, 7, 1),
    ("measurement_time_offset_s", 80, 7, 1),
)

TRACK_POINT_STEP = 176
TRACK_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("track_epoch", 12, 6, 1),
    ("track_id", 16, 6, 1),
    ("speed_mps", 20, 7, 1),
    ("course_rad", 24, 7, 1),
    ("yaw_rate_radps", 28, 7, 1),
    ("lifecycle", 32, 6, 1),
    ("age_iterations", 36, 6, 1),
    ("total_hits", 40, 6, 1),
    ("hits_in_window", 44, 6, 1),
    ("history_size", 48, 6, 1),
    ("consecutive_misses", 52, 6, 1),
    ("associated", 56, 6, 1),
    ("kinematics_initialized", 60, 6, 1),
    ("source_index", 64, 5, 1),
    ("innovation_squared", 68, 7, 1),
    ("covariance", 72, 7, 25),
    ("position_covariance_trace", 172, 7, 1),
)


@dataclass(frozen=True)
class DetectionBody:
    map_x_m: float
    map_y_m: float
    body_yaw_rad: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class CanonicalTrack:
    epoch: int
    track_id: int
    map_x_m: float
    map_y_m: float
    speed_mps: float
    course_rad: float
    associated: bool
    source_index: int

    @property
    def uid(self) -> tuple[int, int]:
        return (self.epoch, self.track_id)


@dataclass(frozen=True)
class CachedBody:
    body_yaw_rad: float
    length_m: float
    width_m: float
    last_update_stamp_ns: int


@dataclass(frozen=True)
class TrackBox:
    epoch: int
    track_id: int
    map_x_m: float
    map_y_m: float
    speed_mps: float
    body_yaw_rad: float
    length_m: float
    width_m: float

    @property
    def uid(self) -> tuple[int, int]:
        return (self.epoch, self.track_id)


@dataclass(frozen=True)
class MarkerSpec:
    """ROS-independent marker description used by the frontend and tests."""

    action: str
    frame_id: str
    namespace: str
    marker_id: int
    marker_type: str = ""
    points: tuple[tuple[float, float, float], ...] = ()
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    text: str = ""
    lifetime_s: float = 0.0
    frame_locked: bool = False


def _field_contract(message: Any) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(
        (
            str(field.name),
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    )


def _validate_cloud(
    message: Any,
    *,
    expected_fields: Sequence[tuple[str, int, int, int]],
    expected_point_step: int,
    expected_frame: str,
) -> bytes:
    if _field_contract(message) != tuple(expected_fields):
        raise ValueError("PointCloud2 field contract differs")
    if str(message.header.frame_id) != expected_frame:
        raise ValueError(
            f"PointCloud2 frame must be {expected_frame!r}, got "
            f"{message.header.frame_id!r}"
        )
    if bool(message.is_bigendian):
        raise ValueError("big-endian PointCloud2 is unsupported")
    if int(message.height) != 1:
        raise ValueError("PointCloud2 height must be one")
    if int(message.point_step) != expected_point_step:
        raise ValueError("PointCloud2 point_step differs")
    if int(message.row_step) != int(message.width) * expected_point_step:
        raise ValueError("PointCloud2 row_step is not tightly packed")
    raw = bytes(message.data)
    if len(raw) != int(message.row_step):
        raise ValueError("PointCloud2 byte count differs")
    if not bool(message.is_dense):
        raise ValueError("PointCloud2 must be dense")
    return raw


def decode_detection_cloud(message: Any) -> tuple[DetectionBody, ...]:
    raw = _validate_cloud(
        message,
        expected_fields=DETECTION_FIELDS,
        expected_point_step=DETECTION_POINT_STEP,
        expected_frame="base_link",
    )
    output: list[DetectionBody] = []
    for index in range(int(message.width)):
        offset = index * DETECTION_POINT_STEP
        length_m, width_m = struct.unpack_from("<ff", raw, offset + 16)
        map_x_m, map_y_m, body_yaw_rad = struct.unpack_from(
            "<fff", raw, offset + 24
        )
        values = (map_x_m, map_y_m, body_yaw_rad, length_m, width_m)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("detection body contains non-finite data")
        if length_m <= 0.0 or width_m <= 0.0:
            raise ValueError("detection body dimensions must be positive")
        output.append(
            DetectionBody(
                map_x_m=map_x_m,
                map_y_m=map_y_m,
                body_yaw_rad=body_yaw_rad,
                length_m=length_m,
                width_m=width_m,
            )
        )
    return tuple(output)


def decode_track_cloud(message: Any) -> tuple[CanonicalTrack, ...]:
    raw = _validate_cloud(
        message,
        expected_fields=TRACK_FIELDS,
        expected_point_step=TRACK_POINT_STEP,
        expected_frame="map",
    )
    output: list[CanonicalTrack] = []
    identities: set[tuple[int, int]] = set()
    for index in range(int(message.width)):
        offset = index * TRACK_POINT_STEP
        map_x_m, map_y_m, z_m = struct.unpack_from("<fff", raw, offset)
        epoch, track_id = struct.unpack_from("<II", raw, offset + 12)
        speed_mps, course_rad = struct.unpack_from("<ff", raw, offset + 20)
        lifecycle = struct.unpack_from("<I", raw, offset + 32)[0]
        associated = struct.unpack_from("<I", raw, offset + 56)[0]
        source_index = struct.unpack_from("<i", raw, offset + 64)[0]
        values = (map_x_m, map_y_m, z_m, speed_mps, course_rad)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("canonical track contains non-finite data")
        if abs(z_m) > 1.0e-6:
            raise ValueError("canonical track must be planar")
        if lifecycle != 1:
            raise ValueError("canonical track cloud contains tentative track")
        if associated not in (0, 1):
            raise ValueError("canonical track associated field is not boolean")
        uid = (int(epoch), int(track_id))
        if track_id == 0 or uid in identities:
            raise ValueError("canonical track identity is invalid or duplicate")
        identities.add(uid)
        output.append(
            CanonicalTrack(
                epoch=int(epoch),
                track_id=int(track_id),
                map_x_m=map_x_m,
                map_y_m=map_y_m,
                speed_mps=speed_mps,
                course_rad=course_rad,
                associated=bool(associated),
                source_index=int(source_index),
            )
        )
    return tuple(output)


def select_track_boxes(
    tracks: Sequence[CanonicalTrack],
    detections: Sequence[DetectionBody],
    body_cache: MutableMapping[tuple[int, int], CachedBody],
    *,
    stamp_ns: int,
    association_gate_m: float,
    cache_timeout_s: float,
) -> tuple[TrackBox, ...]:
    """Return one display box per canonical track whenever body yaw is known.

    ``source_index`` is the online Stage-C association result.  The display
    adapter only validates that association geometrically before caching body
    yaw; it never performs truth matching or target selection.
    """

    if not math.isfinite(association_gate_m) or association_gate_m <= 0.0:
        raise ValueError("association_gate_m must be positive and finite")
    if not math.isfinite(cache_timeout_s) or cache_timeout_s <= 0.0:
        raise ValueError("cache_timeout_s must be positive and finite")
    maximum_age_ns = round(cache_timeout_s * 1.0e9)
    for uid, cached in list(body_cache.items()):
        cached_geometry = (
            cached.body_yaw_rad,
            cached.length_m,
            cached.width_m,
        )
        if (
            not all(math.isfinite(value) for value in cached_geometry)
            or cached.length_m <= 0.0
            or cached.width_m <= 0.0
        ):
            del body_cache[uid]
        elif stamp_ns < cached.last_update_stamp_ns:
            del body_cache[uid]
        elif stamp_ns - cached.last_update_stamp_ns > maximum_age_ns:
            del body_cache[uid]

    boxes: list[TrackBox] = []
    for track in tracks:
        if (
            track.associated
            and 0 <= track.source_index < len(detections)
        ):
            detection = detections[track.source_index]
            distance = math.hypot(
                track.map_x_m - detection.map_x_m,
                track.map_y_m - detection.map_y_m,
            )
            if distance <= association_gate_m:
                body_cache[track.uid] = CachedBody(
                    body_yaw_rad=detection.body_yaw_rad,
                    length_m=detection.length_m,
                    width_m=detection.width_m,
                    last_update_stamp_ns=stamp_ns,
                )
        cached = body_cache.get(track.uid)
        if cached is None:
            continue
        boxes.append(
            TrackBox(
                epoch=track.epoch,
                track_id=track.track_id,
                map_x_m=track.map_x_m,
                map_y_m=track.map_y_m,
                speed_mps=track.speed_mps,
                body_yaw_rad=cached.body_yaw_rad,
                length_m=cached.length_m,
                width_m=cached.width_m,
            )
        )
    return tuple(boxes)


def rectangle_vertices(box: TrackBox) -> tuple[tuple[float, float], ...]:
    half_length = 0.5 * box.length_m
    half_width = 0.5 * box.width_m
    cosine = math.cos(box.body_yaw_rad)
    sine = math.sin(box.body_yaw_rad)
    vertices: list[tuple[float, float]] = []
    for local_x, local_y in (
        (half_length, half_width),
        (half_length, -half_width),
        (-half_length, -half_width),
        (-half_length, half_width),
        (half_length, half_width),
    ):
        vertices.append(
            (
                box.map_x_m + cosine * local_x - sine * local_y,
                box.map_y_m + sine * local_x + cosine * local_y,
            )
        )
    return tuple(vertices)


def _wire_box_vertices(
    *,
    center_x_m: float,
    length_m: float,
    width_m: float,
    height_m: float,
) -> tuple[tuple[float, float, float], ...]:
    """Return endpoint pairs for the 12 edges of a local 3-D wire box."""

    half_length = 0.5 * length_m
    half_width = 0.5 * width_m
    x_rear = center_x_m - half_length
    x_front = center_x_m + half_length
    y_right = -half_width
    y_left = half_width
    corners = (
        (x_rear, y_right, 0.0),
        (x_front, y_right, 0.0),
        (x_front, y_left, 0.0),
        (x_rear, y_left, 0.0),
        (x_rear, y_right, height_m),
        (x_front, y_right, height_m),
        (x_front, y_left, height_m),
        (x_rear, y_left, height_m),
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


def _position_ring_vertices(
    map_x_m: float,
    map_y_m: float,
    *,
    radius_m: float,
    segments: int = 24,
) -> tuple[tuple[float, float, float], ...]:
    """Return a rotation-invariant glyph that makes no body-yaw claim."""

    return tuple(
        (
            map_x_m + radius_m * math.cos(2.0 * math.pi * step / segments),
            map_y_m + radius_m * math.sin(2.0 * math.pi * step / segments),
            0.35,
        )
        for step in range(segments + 1)
    )


def build_frontend_marker_specs(
    tracks: Sequence[CanonicalTrack],
    boxes: Sequence[TrackBox],
    *,
    marker_lifetime_s: float = DEFAULT_MARKER_LIFETIME_S,
) -> tuple[MarkerSpec, ...]:
    """Build markers without inventing body yaw or suppressing valid tracks.

    A reliable ``TrackBox`` can only come from the Stage-B yaw cache.  Tracks
    without one remain visible as a circular fallback glyph.  CVTR course is
    consumed exclusively by the velocity arrow.
    """

    if not math.isfinite(marker_lifetime_s) or marker_lifetime_s <= 0.0:
        raise ValueError("marker_lifetime_s must be positive and finite")

    reliable_boxes = {box.uid: box for box in boxes}
    specs: list[MarkerSpec] = [
        MarkerSpec(
            action=MARKER_DELETE_ALL,
            frame_id=MAP_FRAME,
            namespace="",
            marker_id=0,
        ),
        MarkerSpec(
            action=MARKER_ADD,
            frame_id=EGO_FRAME,
            namespace="canonical_track_ego_box",
            marker_id=0,
            marker_type=MARKER_LINE_LIST,
            points=_wire_box_vertices(
                center_x_m=DEFAULT_EGO_REAR_TO_CG_X_M,
                length_m=DEFAULT_EGO_LENGTH_M,
                width_m=DEFAULT_EGO_WIDTH_M,
                height_m=DEFAULT_EGO_HEIGHT_M,
            ),
            scale=(0.14, 0.0, 0.0),
            color=(0.0, 0.95, 1.0, 1.0),
            lifetime_s=marker_lifetime_s,
            frame_locked=True,
        ),
    ]

    for track in tracks:
        marker_id = _marker_id(track.epoch, track.track_id)
        box = reliable_boxes.get(track.uid)
        if box is None:
            specs.append(
                MarkerSpec(
                    action=MARKER_ADD,
                    frame_id=MAP_FRAME,
                    namespace="canonical_track_position_fallback",
                    marker_id=marker_id,
                    marker_type=MARKER_LINE_STRIP,
                    points=_position_ring_vertices(
                        track.map_x_m,
                        track.map_y_m,
                        radius_m=DEFAULT_FALLBACK_RADIUS_M,
                    ),
                    scale=(0.16, 0.0, 0.0),
                    color=(0.74, 0.27, 1.0, 1.0),
                    lifetime_s=marker_lifetime_s,
                )
            )
            yaw_label = "yaw=unknown"
        else:
            specs.append(
                MarkerSpec(
                    action=MARKER_ADD,
                    frame_id=MAP_FRAME,
                    namespace="canonical_track_body_box",
                    marker_id=marker_id,
                    marker_type=MARKER_LINE_STRIP,
                    points=tuple(
                        (x, y, 0.35) for x, y in rectangle_vertices(box)
                    ),
                    scale=(0.12, 0.0, 0.0),
                    color=(0.74, 0.27, 1.0, 1.0),
                    lifetime_s=marker_lifetime_s,
                )
            )
            yaw_label = "yaw=stage_b"

        arrow_length_m = min(
            abs(track.speed_mps) * VELOCITY_HORIZON_S,
            MAX_VELOCITY_ARROW_LENGTH_M,
        )
        specs.append(
            MarkerSpec(
                action=MARKER_ADD,
                frame_id=MAP_FRAME,
                namespace="canonical_track_velocity",
                marker_id=marker_id,
                marker_type=MARKER_ARROW,
                points=(
                    (track.map_x_m, track.map_y_m, 0.55),
                    (
                        track.map_x_m
                        + arrow_length_m * math.cos(track.course_rad),
                        track.map_y_m
                        + arrow_length_m * math.sin(track.course_rad),
                        0.55,
                    ),
                ),
                scale=(0.16, 0.4, 0.55),
                color=(0.82, 0.48, 1.0, 1.0),
                lifetime_s=marker_lifetime_s,
            )
        )
        specs.append(
            MarkerSpec(
                action=MARKER_ADD,
                frame_id=MAP_FRAME,
                namespace="canonical_track_box_label",
                marker_id=marker_id,
                marker_type=MARKER_TEXT,
                position=(track.map_x_m, track.map_y_m, 1.8),
                scale=(0.0, 0.0, 0.55),
                color=(0.9, 0.75, 1.0, 1.0),
                text=(
                    f"DET E{track.epoch}:ID{track.track_id} "
                    f"x={track.map_x_m:.1f} y={track.map_y_m:.1f} "
                    f"v={track.speed_mps:.1f} m/s {yaw_label}"
                ),
                lifetime_s=marker_lifetime_s,
            )
        )

    return tuple(specs)


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _marker_id(epoch: int, track_id: int) -> int:
    return int((epoch * 1_000_003 + track_id) & 0x7FFFFFFF)


class LagunaTrackBoxOverlayNode:
    def __init__(self) -> None:
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from visualization_msgs.msg import MarkerArray

        class _Node(Node):
            pass

        self._node = _Node("laguna_track_box_overlay")
        self._association_gate_m = float(
            self._node.declare_parameter("association_gate_m", 5.0).value
        )
        self._cache_timeout_s = float(
            self._node.declare_parameter("cache_timeout_s", 5.0).value
        )
        self._marker_lifetime_s = float(
            self._node.declare_parameter(
                "marker_lifetime_s", DEFAULT_MARKER_LIFETIME_S
            ).value
        )
        self._detections_topic = str(
            self._node.declare_parameter(
                "detections_topic", DETECTION_TOPIC
            ).value
        )
        self._tracks_topic = str(
            self._node.declare_parameter("tracks_topic", TRACK_TOPIC).value
        )
        self._output_topic = str(
            self._node.declare_parameter("output_topic", OUTPUT_TOPIC).value
        )
        if not self._detections_topic or not self._tracks_topic:
            raise ValueError("input topic names must not be empty")
        if not self._output_topic:
            raise ValueError("output topic name must not be empty")
        # Reuse the pure-function validation for parameter bounds.
        select_track_boxes(
            (), (),
            {},
            stamp_ns=0,
            association_gate_m=self._association_gate_m,
            cache_timeout_s=self._cache_timeout_s,
        )
        build_frontend_marker_specs(
            (), (), marker_lifetime_s=self._marker_lifetime_s
        )
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        from sensor_msgs.msg import PointCloud2

        self._publisher = self._node.create_publisher(
            MarkerArray, self._output_topic, qos
        )
        self._node.create_subscription(
            PointCloud2,
            self._detections_topic,
            self._on_detections,
            qos,
        )
        self._node.create_subscription(
            PointCloud2,
            self._tracks_topic,
            self._on_tracks,
            qos,
        )
        self._detections_by_stamp: OrderedDict[
            int, tuple[DetectionBody, ...]
        ] = OrderedDict()
        self._body_cache: dict[tuple[int, int], CachedBody] = {}
        self._node.get_logger().info(
            "frontend-only canonical body boxes ready; no target-count cap"
        )

    @property
    def node(self) -> Any:
        return self._node

    def _on_detections(self, message: Any) -> None:
        try:
            detections = decode_detection_cloud(message)
        except ValueError as error:
            self._node.get_logger().error(f"detection wire rejected: {error}")
            return
        stamp_ns = _stamp_ns(message.header.stamp)
        self._detections_by_stamp[stamp_ns] = detections
        self._detections_by_stamp.move_to_end(stamp_ns)
        while len(self._detections_by_stamp) > 64:
            self._detections_by_stamp.popitem(last=False)

    def _on_tracks(self, message: Any) -> None:
        from builtin_interfaces.msg import Duration
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker, MarkerArray

        try:
            tracks = decode_track_cloud(message)
        except ValueError as error:
            self._node.get_logger().error(f"track wire rejected: {error}")
            return
        stamp_ns = _stamp_ns(message.header.stamp)
        detections = self._detections_by_stamp.get(stamp_ns, ())
        boxes = select_track_boxes(
            tracks,
            detections,
            self._body_cache,
            stamp_ns=stamp_ns,
            association_gate_m=self._association_gate_m,
            cache_timeout_s=self._cache_timeout_s,
        )

        specs = build_frontend_marker_specs(
            tracks,
            boxes,
            marker_lifetime_s=self._marker_lifetime_s,
        )
        marker_types = {
            MARKER_LINE_LIST: Marker.LINE_LIST,
            MARKER_LINE_STRIP: Marker.LINE_STRIP,
            MARKER_ARROW: Marker.ARROW,
            MARKER_TEXT: Marker.TEXT_VIEW_FACING,
        }
        markers = MarkerArray()
        for spec in specs:
            marker = Marker()
            marker.header.stamp = message.header.stamp
            marker.header.frame_id = spec.frame_id
            marker.ns = spec.namespace
            marker.id = spec.marker_id
            if spec.action == MARKER_DELETE_ALL:
                marker.action = Marker.DELETEALL
                markers.markers.append(marker)
                continue

            marker.action = Marker.ADD
            marker.type = marker_types[spec.marker_type]
            marker.pose.position.x = spec.position[0]
            marker.pose.position.y = spec.position[1]
            marker.pose.position.z = spec.position[2]
            marker.pose.orientation.w = 1.0
            marker.scale.x = spec.scale[0]
            marker.scale.y = spec.scale[1]
            marker.scale.z = spec.scale[2]
            marker.color.r = spec.color[0]
            marker.color.g = spec.color[1]
            marker.color.b = spec.color[2]
            marker.color.a = spec.color[3]
            marker.frame_locked = spec.frame_locked
            marker.text = spec.text
            marker.points = [Point(x=x, y=y, z=z) for x, y, z in spec.points]
            lifetime_ns = round(spec.lifetime_s * 1.0e9)
            marker.lifetime = Duration(
                sec=lifetime_ns // 1_000_000_000,
                nanosec=lifetime_ns % 1_000_000_000,
            )
            markers.markers.append(marker)
        self._publisher.publish(markers)


def main(args: Iterable[str] | None = None) -> None:
    import rclpy

    rclpy.init(args=list(args) if args is not None else None)
    wrapper: LagunaTrackBoxOverlayNode | None = None
    try:
        wrapper = LagunaTrackBoxOverlayNode()
        rclpy.spin(wrapper.node)
    except KeyboardInterrupt:
        pass
    finally:
        if wrapper is not None:
            wrapper.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
