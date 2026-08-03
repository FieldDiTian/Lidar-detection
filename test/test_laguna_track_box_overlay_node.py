import math

import pytest

from scripts.laguna_track_box_overlay_node import (
    CachedBody,
    CanonicalTrack,
    DEFAULT_MARKER_LIFETIME_S,
    DetectionBody,
    EGO_FRAME,
    MARKER_ADD,
    MARKER_ARROW,
    MARKER_DELETE_ALL,
    MARKER_LINE_LIST,
    MAP_FRAME,
    VELOCITY_HORIZON_S,
    build_frontend_marker_specs,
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


def marker_with_namespace(specs, namespace: str):
    matches = [spec for spec in specs if spec.namespace == namespace]
    assert len(matches) == 1
    return matches[0]


def test_default_lifetime_covers_the_audited_run2_publish_gap() -> None:
    # The measured worst publisher gap was 305.069295 ms.  The frontend-only
    # hold must bridge it without altering the online Stage A/B/C cadence.
    assert DEFAULT_MARKER_LIFETIME_S == pytest.approx(0.5)
    assert DEFAULT_MARKER_LIFETIME_S > 0.305069295

    specs = build_frontend_marker_specs([track(0)], [])
    add_markers = [spec for spec in specs if spec.action == MARKER_ADD]
    assert add_markers
    assert all(
        spec.lifetime_s == pytest.approx(DEFAULT_MARKER_LIFETIME_S)
        for spec in add_markers
    )


def test_empty_track_frame_clears_targets_but_readds_stable_ego() -> None:
    previous = build_frontend_marker_specs([track(0)], [])
    assert marker_with_namespace(
        previous, "canonical_track_position_fallback"
    )

    current = build_frontend_marker_specs([], [])

    assert current[0].action == MARKER_DELETE_ALL
    assert current[0].namespace == ""
    assert len(current) == 2
    ego = marker_with_namespace(current, "canonical_track_ego_box")
    assert ego.action == MARKER_ADD
    assert ego.frame_id == EGO_FRAME
    assert ego.marker_type == MARKER_LINE_LIST
    assert ego.frame_locked is True
    assert len(ego.points) == 24
    assert ego.color == pytest.approx((0.0, 0.95, 1.0, 1.0))
    assert not any("fallback" in spec.namespace for spec in current)
    assert not any("label" in spec.namespace for spec in current)
    assert all(
        spec.frame_locked is False
        for spec in current
        if spec.namespace != "canonical_track_ego_box"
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

    specs = build_frontend_marker_specs(
        [track(0, course=cvtr_course)], boxes
    )
    body = marker_with_namespace(specs, "canonical_track_body_box")
    arrow = marker_with_namespace(specs, "canonical_track_velocity")
    label = marker_with_namespace(specs, "canonical_track_box_label")
    body_x = [point[0] for point in body.points]
    body_y = [point[1] for point in body.points]
    assert max(body_y) - min(body_y) == pytest.approx(5.0)
    assert max(body_x) - min(body_x) == pytest.approx(2.0)
    assert arrow.marker_type == MARKER_ARROW
    assert arrow.points[1][0] - arrow.points[0][0] == pytest.approx(
        30.0 * VELOCITY_HORIZON_S * math.cos(cvtr_course)
    )
    assert arrow.points[1][1] - arrow.points[0][1] == pytest.approx(
        30.0 * VELOCITY_HORIZON_S * math.sin(cvtr_course)
    )
    assert "yaw=stage_b" in label.text
    assert "yaw=unknown" not in label.text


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
    specs = build_frontend_marker_specs([orphan], boxes)
    fallback = marker_with_namespace(
        specs, "canonical_track_position_fallback"
    )
    label = marker_with_namespace(specs, "canonical_track_box_label")
    assert fallback.frame_id == MAP_FRAME
    assert fallback.color == pytest.approx((0.74, 0.27, 1.0, 1.0))
    assert "x=0.0 y=0.0 v=10.0 m/s" in label.text
    assert "yaw=unknown" in label.text
    assert not any(
        spec.namespace == "canonical_track_body_box" for spec in specs
    )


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
    specs = build_frontend_marker_specs(
        [track(0, associated=False)], boxes
    )
    assert marker_with_namespace(
        specs, "canonical_track_position_fallback"
    )
    assert "yaw=unknown" in marker_with_namespace(
        specs, "canonical_track_box_label"
    ).text


def test_invalid_cached_yaw_degrades_to_unknown_glyph() -> None:
    cached = {
        (3, 1): CachedBody(
            body_yaw_rad=math.nan,
            length_m=5.0,
            width_m=2.0,
            last_update_stamp_ns=8_000_000_000,
        )
    }
    canonical = track(0, associated=False)
    boxes = select_track_boxes(
        [canonical],
        [],
        cached,
        stamp_ns=8_100_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert boxes == ()
    assert cached == {}
    specs = build_frontend_marker_specs([canonical], boxes)
    assert marker_with_namespace(
        specs, "canonical_track_position_fallback"
    )
    assert "yaw=unknown" in marker_with_namespace(
        specs, "canonical_track_box_label"
    ).text


def test_cache_survives_the_305ms_run2_gap() -> None:
    cache: dict[tuple[int, int], CachedBody] = {}
    select_track_boxes(
        [track(0)],
        [detection(0, yaw=0.8)],
        cache,
        stamp_ns=9_000_000_000,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )
    boxes = select_track_boxes(
        [track(0, associated=False)],
        [],
        cache,
        stamp_ns=9_305_069_295,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert boxes[0].body_yaw_rad == pytest.approx(0.8)
    specs = build_frontend_marker_specs(
        [track(0, associated=False)], boxes
    )
    assert marker_with_namespace(specs, "canonical_track_body_box")
    assert not any("fallback" in spec.namespace for spec in specs)


def test_time_rollback_drops_stale_yaw_but_not_the_track_glyph() -> None:
    cache = {
        (3, 1): CachedBody(
            body_yaw_rad=0.4,
            length_m=5.0,
            width_m=2.0,
            last_update_stamp_ns=12_000_000_000,
        )
    }
    rolled_back_track = track(0, associated=False)
    boxes = select_track_boxes(
        [rolled_back_track],
        [],
        cache,
        stamp_ns=11_999_999_999,
        association_gate_m=5.0,
        cache_timeout_s=5.0,
    )

    assert boxes == ()
    assert cache == {}
    specs = build_frontend_marker_specs([rolled_back_track], boxes)
    assert marker_with_namespace(
        specs, "canonical_track_position_fallback"
    )
    assert "yaw=unknown" in marker_with_namespace(
        specs, "canonical_track_box_label"
    ).text
