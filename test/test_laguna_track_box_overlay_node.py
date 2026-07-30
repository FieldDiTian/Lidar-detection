import math

import pytest

from scripts.laguna_track_box_overlay_node import (
    CachedBody,
    CanonicalTrack,
    DetectionBody,
    rectangle_vertices,
    select_track_boxes,
)


def detection(
    index: int,
    *,
    yaw: float | None = None,
) -> DetectionBody:
    return DetectionBody(
        map_x_m=float(index * 20),
        map_y_m=1.0,
        body_yaw_rad=float(index) if yaw is None else yaw,
        length_m=5.0,
        width_m=2.0,
    )


def track(
    index: int,
    *,
    associated: bool = True,
    course: float = -2.5,
) -> CanonicalTrack:
    return CanonicalTrack(
        epoch=3,
        track_id=index + 1,
        map_x_m=float(index * 20) + 0.2,
        map_y_m=1.1,
        speed_mps=30.0 + index,
        course_rad=course,
        associated=associated,
        source_index=index if associated else -1,
    )


def test_every_canonical_track_gets_a_box_without_a_count_cap() -> None:
    cache: dict[tuple[int, int], CachedBody] = {}
    boxes = select_track_boxes(
        [track(index) for index in range(4)],
        [detection(index) for index in range(4)],
        cache,
        stamp_ns=1_000_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert len(boxes) == 4
    assert [box.track_id for box in boxes] == [1, 2, 3, 4]
    assert len(cache) == 4


def test_body_box_uses_stage_b_yaw_and_never_cvtr_course() -> None:
    measured_body_yaw = math.pi / 2.0
    cvtr_course = -0.25
    boxes = select_track_boxes(
        [track(0, course=cvtr_course)],
        [detection(0, yaw=measured_body_yaw)],
        {},
        stamp_ns=2_000_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert boxes[0].body_yaw_rad == pytest.approx(measured_body_yaw)
    assert boxes[0].body_yaw_rad != pytest.approx(cvtr_course)
    vertices = rectangle_vertices(boxes[0])
    # A 5 m long body at pi/2 extends predominantly in map Y.
    assert max(y for _, y in vertices) - min(y for _, y in vertices) == (
        pytest.approx(5.0)
    )
    assert max(x for x, _ in vertices) - min(x for x, _ in vertices) == (
        pytest.approx(2.0)
    )


def test_coasting_track_retains_its_last_measured_body_yaw() -> None:
    cache: dict[tuple[int, int], CachedBody] = {}
    first = select_track_boxes(
        [track(0)],
        [detection(0, yaw=0.7)],
        cache,
        stamp_ns=3_000_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )
    coasting = select_track_boxes(
        [track(0, associated=False, course=-1.2)],
        [],
        cache,
        stamp_ns=3_100_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert first[0].body_yaw_rad == pytest.approx(0.7)
    assert coasting[0].body_yaw_rad == pytest.approx(0.7)


def test_invalid_source_index_does_not_invent_a_body_heading() -> None:
    orphan = CanonicalTrack(
        epoch=7,
        track_id=9,
        map_x_m=0.0,
        map_y_m=0.0,
        speed_mps=10.0,
        course_rad=1.5,
        associated=True,
        source_index=42,
    )
    boxes = select_track_boxes(
        [orphan],
        [detection(0)],
        {},
        stamp_ns=4_000_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert boxes == ()


def test_geometrically_inconsistent_source_index_is_rejected() -> None:
    inconsistent = CanonicalTrack(
        epoch=8,
        track_id=1,
        map_x_m=100.0,
        map_y_m=100.0,
        speed_mps=5.0,
        course_rad=0.0,
        associated=True,
        source_index=0,
    )
    assert select_track_boxes(
        [inconsistent],
        [detection(0)],
        {},
        stamp_ns=5_000_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    ) == ()


def test_expired_cache_is_not_rendered() -> None:
    cached = {
        (3, 1): CachedBody(
            body_yaw_rad=0.4,
            length_m=5.0,
            width_m=2.0,
            last_update_stamp_ns=1_000_000_000,
        )
    }
    boxes = select_track_boxes(
        [track(0, associated=False)],
        [],
        cached,
        stamp_ns=7_000_000_001,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert boxes == ()
    assert cached == {}
