"""Pure-function tests for the Laguna Foxglove GT overlay."""

import importlib.util
import math
from pathlib import Path
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPOSITORY / "scripts" / "laguna_gt_overlay_node.py"
SPEC = importlib.util.spec_from_file_location(
    "laguna_gt_overlay_node", SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
OVERLAY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = OVERLAY
SPEC.loader.exec_module(OVERLAY)


def sample(
    *,
    source=1,
    object_id=10,
    sequence_number=1,
    stamp_ns=1_000_000_000,
    frame_id="map",
    position=(10.0, 20.0, 0.0),
    yaw=0.0,
    body_velocity=(3.0, 4.0, 0.0),
):
    return OVERLAY.TrackedObjectSample(
        source=source,
        object_id=object_id,
        sequence_number=sequence_number,
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        position=position,
        orientation=OVERLAY.yaw_quaternion(yaw),
        body_velocity=body_velocity,
    )


def marker_by_namespace(markers, namespace):
    return next(marker for marker in markers if marker.namespace == namespace)


def test_selection_is_strictly_transponder_source_one_id_ten():
    cybertruck = sample(
        source=2,
        object_id=10,
        stamp_ns=9_000_000_000,
    )
    other_transponder = sample(
        source=1,
        object_id=11,
        stamp_ns=10_000_000_000,
    )
    older_target = sample(sequence_number=8, stamp_ns=2_000_000_000)
    newest_target = sample(sequence_number=9, stamp_ns=3_000_000_000)

    selected = OVERLAY.select_reference(
        (
            cybertruck,
            other_transponder,
            older_target,
            newest_target,
        )
    )

    assert selected == newest_target
    assert selected.source == 1
    assert selected.object_id == 10


def test_no_matching_gt_publishes_delete_all_only():
    specs = OVERLAY.build_marker_specs(
        (
            sample(source=2, object_id=10),
            sample(source=1, object_id=12),
        ),
        array_stamp_ns=7_000_000_123,
    )

    assert len(specs) == 1
    assert specs[0].action == "delete_all"
    assert specs[0].frame_id == "map"
    assert specs[0].stamp_ns == 7_000_000_123


@pytest.mark.parametrize(
    "invalid_sample",
    (
        sample(frame_id="base_link"),
        OVERLAY.TrackedObjectSample(
            source=1,
            object_id=10,
            sequence_number=1,
            stamp_ns=1,
            frame_id="map",
            position=(math.nan, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 1.0),
            body_velocity=(0.0, 0.0, 0.0),
        ),
        OVERLAY.TrackedObjectSample(
            source=1,
            object_id=10,
            sequence_number=1,
            stamp_ns=1,
            frame_id="map",
            position=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 0.0),
            body_velocity=(0.0, 0.0, 0.0),
        ),
    ),
)
def test_invalid_or_non_map_reference_fails_closed(invalid_sample):
    specs = OVERLAY.build_marker_specs(
        (invalid_sample,),
        array_stamp_ns=123,
    )
    assert [spec.action for spec in specs] == ["delete_all"]


def test_overlay_has_box_heading_velocity_and_position_speed_text():
    reference = sample(
        stamp_ns=4_000_000_500,
        position=(10.0, 20.0, 0.25),
        yaw=math.pi / 2.0,
        body_velocity=(3.0, 4.0, 0.0),
    )

    specs = OVERLAY.build_marker_specs((reference,))

    assert [spec.action for spec in specs] == [
        "delete_all",
        "add",
        "add",
        "add",
        "add",
    ]
    assert all(spec.frame_id == "map" for spec in specs)
    assert all(spec.stamp_ns == reference.stamp_ns for spec in specs)

    box = marker_by_namespace(
        specs, "reference_id10_transponder_box"
    )
    heading = marker_by_namespace(
        specs, "reference_id10_body_heading"
    )
    velocity = marker_by_namespace(specs, "reference_id10_velocity")
    label = marker_by_namespace(specs, "reference_id10_label")

    assert box.marker_type == "line_list"
    assert len(box.points) == 24
    assert box.position == pytest.approx((10.0, 20.0, 0.25))
    assert heading.orientation == pytest.approx(
        OVERLAY.yaw_quaternion(math.pi / 2.0)
    )

    expected_velocity_yaw = math.pi / 2.0 + math.atan2(4.0, 3.0)
    assert velocity.orientation == pytest.approx(
        OVERLAY.yaw_quaternion(expected_velocity_yaw)
    )
    assert velocity.scale[0] == pytest.approx(5.0 * 0.35)
    assert velocity.color == pytest.approx(box.color)
    assert label.color == pytest.approx(box.color)
    assert "GT id=10" in label.text
    assert "pos=(10.00, 20.00) m" in label.text
    assert "speed=5.00 m/s" in label.text
    assert "(18.0 km/h)" in label.text


def test_wire_box_matches_configured_vehicle_dimensions():
    geometry = OVERLAY.OverlayGeometry(
        vehicle_length_m=6.0,
        vehicle_width_m=2.0,
        vehicle_height_m=1.5,
        rear_axle_to_center_m=0.0,
    )
    specs = OVERLAY.build_marker_specs(
        (sample(body_velocity=(0.0, 0.0, 0.0)),),
        geometry=geometry,
    )
    box = marker_by_namespace(
        specs, "reference_id10_transponder_box"
    )

    xs = [point[0] for point in box.points]
    ys = [point[1] for point in box.points]
    zs = [point[2] for point in box.points]
    assert min(xs) == pytest.approx(-3.0)
    assert max(xs) == pytest.approx(3.0)
    assert min(ys) == pytest.approx(-1.0)
    assert max(ys) == pytest.approx(1.0)
    assert min(zs) == pytest.approx(0.0)
    assert max(zs) == pytest.approx(1.5)


def test_script_declares_only_reference_output_and_no_abc_topics():
    source = SCRIPT_PATH.read_text(encoding="utf-8")

    assert OVERLAY.INPUT_TOPIC == "/perception/tracked_objects"
    assert OVERLAY.OUTPUT_TOPIC == "/reference/id10_markers"
    assert "/lidar_detection/vehicle_detections" not in source
    assert "/lidar_detection/clustered_non_ground_points" not in source
    assert "/lidar_detection/tracked_vehicles" not in source
