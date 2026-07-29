#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))

from capture_foxglove_gui_evidence import (  # noqa: E402,I100,I101
    ARTIFACT_KIND,
    DEFAULT_DETECTION_MARKER_TOPIC,
    DEFAULT_MARKER_LABEL_REGEX,
    DEFAULT_MARKER_NAMESPACE,
    DEFAULT_MARKER_TOPIC,
    CAPTURE_COMPLETE,
    BagTopicMessageIndex,
    CdpClient,
    ContractError,
    TopicRateRequirement,
    _canonical_json_sha256,
    _requirements,
    _runtime_document_digest,
    bind_live_marker_array,
    build_runtime_document,
    choose_cdp_page_target,
    foxglove_demo_bag_identity,
    normalize_canvas_evidence,
    page_snapshot_failures,
    parse_topic_rate,
    screenshot_trigger_evidence,
    select_strict_state_label_marker,
    summarize_bag_topic_bindings,
    summarize_ros_observations,
    validate_layout_marker_view,
    validate_runtime_bindings,
    validate_runtime_document,
    write_runtime_outputs_atomic,
)


def png(width: int = 64, height: int = 32) -> bytes:
    # The collector validates the PNG signature and IHDR dimensions.  A full
    # deflate stream is unnecessary for these contract-focused unit tests.
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", width, height)
        + b"\x08\x06\x00\x00\x00"
    )


def identity_fixture(tmp_path: Path):
    layout = tmp_path / "layout.json"
    layout.write_text(
        json.dumps({"layout": "Tab!laguna", "configById": {}}),
        encoding="utf-8",
    )
    bag = tmp_path / "demo"
    bag.mkdir()
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information:\n")
    (bag / "demo_0.mcap").write_bytes(b"real-mcap-evidence")
    bag_identity = foxglove_demo_bag_identity(bag)
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "schema_version": 4,
                "artifact_kind": "laguna_foxglove_abc_demo_bag",
                "accepted": True,
                "failures": [],
                "layout": {
                    "path": str(layout.resolve()),
                    "sha256": hashlib.sha256(
                        layout.read_bytes()
                    ).hexdigest(),
                    "fixed_frame": "map",
                },
                "output_bag": bag_identity,
            }
        ),
        encoding="utf-8",
    )
    return layout, report, bag


def endpoint(node_name: str) -> dict:
    return {
        "node_name": node_name.strip("/"),
        "node_namespace": "/",
        "topic_type": "visualization_msgs/msg/MarkerArray",
        "endpoint_type": "SUBSCRIPTION",
        "endpoint_gid": "01",
        "qos": {},
    }


def marker_array(
    *,
    stamp_ns: int = 1_000_000_000,
    text: str = (
        "CONFIRMED E0:ID4 speed=14.2 m/s course=1.0 deg"
    ),
    action: int = 0,
    marker_type: int = 9,
    frame_id: str = "map",
    x: float = 542.0,
    y: float = -708.0,
    z: float = 1.0,
):
    stamp = SimpleNamespace(
        sec=stamp_ns // 1_000_000_000,
        nanosec=stamp_ns % 1_000_000_000,
    )
    header = SimpleNamespace(stamp=stamp, frame_id=frame_id)
    marker = SimpleNamespace(
        header=header,
        ns=DEFAULT_MARKER_NAMESPACE,
        id=4,
        type=marker_type,
        action=action,
        text=text,
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=z),
        ),
    )
    return SimpleNamespace(markers=[marker])


def bag_index(
    topic: str,
    transport_raw_payload: bytes,
    stamp_ns: int = 1_000_000_000,
):
    transport_raw_digest = hashlib.sha256(
        transport_raw_payload
    ).hexdigest()
    transport_raw_sequence = hashlib.sha256(
        len(transport_raw_payload).to_bytes(8, byteorder="little")
        + transport_raw_payload
    ).hexdigest()
    remainder = len(transport_raw_payload) % 4
    padding_bytes = 0 if remainder == 0 else 4 - remainder
    padded_pairs = frozenset()
    if padding_bytes:
        padded = transport_raw_payload + (b"\x00" * padding_bytes)
        padded_pairs = frozenset(
            {(stamp_ns, hashlib.sha256(padded).hexdigest())}
        )
    stamp_digest = hashlib.sha256(
        stamp_ns.to_bytes(8, byteorder="little", signed=True)
    ).hexdigest()
    return BagTopicMessageIndex(
        topic=topic,
        message_type="visualization_msgs/msg/MarkerArray",
        message_count=1,
        transport_raw_cdr_sequence_sha256=transport_raw_sequence,
        stamp_sequence_sha256=stamp_digest,
        transport_raw_pairs=frozenset(
            {(stamp_ns, transport_raw_digest)}
        ),
        rmw_zero_padded_transport_pairs=padded_pairs,
        transport_raw_size_by_stamp={
            stamp_ns: len(transport_raw_payload)
        },
        transport_raw_sha256_by_stamp={
            stamp_ns: transport_raw_digest
        },
        rmw_zero_padding_bytes_by_stamp={
            stamp_ns: padding_bytes
        },
        stamps=frozenset({stamp_ns}),
    )


def layout_view(maximum_distance_m: float = 25.0) -> dict:
    return {
        "panel_id": "3D!laguna_abc",
        "marker_topic": DEFAULT_MARKER_TOPIC,
        "marker_namespace": DEFAULT_MARKER_NAMESPACE,
        "topic_visible": True,
        "namespace_visible": True,
        "camera_target": {"x": 540.0, "y": -710.0, "z": 0.0},
        "camera_target_source": "cameraState.target+targetOffset",
        "maximum_marker_distance_m": maximum_distance_m,
    }


def passing_marker_match() -> dict:
    payload = b"state-marker-cdr"
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=payload,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, payload),
    )
    selected = select_strict_state_label_marker(
        message=marker_array(),
        binding=binding,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
        layout_view=layout_view(),
    )
    assert selected is not None
    return selected


def passing_bag_binding() -> dict:
    marker_payload = b"state-marker-cdr"
    detection_payload = b"detection-marker-cdr"
    indexes = {
        DEFAULT_MARKER_TOPIC: bag_index(
            DEFAULT_MARKER_TOPIC, marker_payload
        ),
        DEFAULT_DETECTION_MARKER_TOPIC: bag_index(
            DEFAULT_DETECTION_MARKER_TOPIC, detection_payload
        ),
    }
    observations = {
        DEFAULT_MARKER_TOPIC: [
            bind_live_marker_array(
                topic=DEFAULT_MARKER_TOPIC,
                message=marker_array(),
                serialized=marker_payload,
                receive_monotonic_ns=1_000_000_000,
                index=indexes[DEFAULT_MARKER_TOPIC],
            )
        ],
        DEFAULT_DETECTION_MARKER_TOPIC: [
            bind_live_marker_array(
                topic=DEFAULT_DETECTION_MARKER_TOPIC,
                message=marker_array(),
                serialized=detection_payload,
                receive_monotonic_ns=1_010_000_000,
                index=indexes[DEFAULT_DETECTION_MARKER_TOPIC],
            )
        ],
    }
    return summarize_bag_topic_bindings(
        indexes=indexes,
        observations=observations,
        failures=[],
    )


def passing_screenshot_trigger() -> dict:
    return screenshot_trigger_evidence(
        marker_match=passing_marker_match(),
        screenshot_requested_monotonic_ns=1_050_000_000,
        screenshot_completed_monotonic_ns=1_100_000_000,
        maximum_delta_s=0.5,
    )


def passing_capture_contract() -> dict:
    return {
        "process_control": "FORBIDDEN",
        "marker_topic": DEFAULT_MARKER_TOPIC,
        "detection_marker_topic": DEFAULT_DETECTION_MARKER_TOPIC,
        "marker_camera_max_distance_m": 25.0,
        "screenshot_max_delta_s": 0.5,
    }


def passing_ros_evidence() -> dict:
    marker_topic = DEFAULT_MARKER_TOPIC
    detection_topic = DEFAULT_DETECTION_MARKER_TOPIC
    requirements = [
        TopicRateRequirement(marker_topic, 0.5),
        TopicRateRequirement(detection_topic, 0.5),
    ]
    graph = {
        marker_topic: {
            "publishers": [endpoint("/rosbag2_player")],
            "subscribers": [endpoint("/foxglove_bridge")],
        },
        detection_topic: {
            "publishers": [endpoint("/rosbag2_player")],
            "subscribers": [endpoint("/foxglove_bridge")],
        },
    }
    return summarize_ros_observations(
        domain_id=94,
        capture_node="capture",
        bridge_node="/foxglove_bridge",
        client_count_topic="/foxglove_bridge/client_count",
        expected_client_count=1,
        client_values=[1],
        clock_topic="/clock",
        clock_values_ns=[100, 200, 300],
        requirements=requirements,
        receive_times_ns={
            marker_topic: [1_000_000_000, 2_000_000_000],
            detection_topic: [1_000_000_000, 2_000_000_000],
        },
        graph=graph,
        marker_topic=marker_topic,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
        marker_match=passing_marker_match(),
        bag_binding=passing_bag_binding(),
        screenshot_trigger=passing_screenshot_trigger(),
        layout_view=layout_view(),
        sample_duration_s=2.0,
    )


def passing_foxglove_evidence(screenshot: bytes) -> dict:
    return {
        "cdp": {
            "host": "127.0.0.1",
            "port": 9223,
            "target_id": "page",
            "target_type": "page",
        },
        "title": "ws://127.0.0.1:8765 | Foxglove",
        "url": (
            "file:///opt/Foxglove/resources/app.asar/renderer/app.html"
            "#/view?ds=foxglove-websocket"
        ),
        "ready_state": "complete",
        "viewport": {
            "inner_width": 1200,
            "inner_height": 800,
            "device_pixel_ratio": 1.0,
        },
        "dom": {
            "body_inner_text": "Live detection & tracking",
            "body_inner_text_sha256": hashlib.sha256(
                b"Live detection & tracking"
            ).hexdigest(),
            "document_element_outer_html": "<html><body>live</body></html>",
            "document_element_outer_html_sha256": hashlib.sha256(
                b"<html><body>live</body></html>"
            ).hexdigest(),
            "required_text": ["Live detection & tracking"],
        },
        "canvases": [
            {
                "index": 0,
                "visible": True,
                "pixel_capture": {
                    "captured": True,
                    "size_bytes": len(png()),
                    "sha256": hashlib.sha256(png()).hexdigest(),
                    "width": 64,
                    "height": 32,
                },
            }
        ],
        "visible_canvas_count": 1,
        "captured_visible_canvas_count": 1,
        "screenshot_capture": {
            "size_bytes": len(screenshot),
            "sha256": hashlib.sha256(screenshot).hexdigest(),
            "width": 64,
            "height": 32,
            "requested_monotonic_ns": 1_050_000_000,
            "completed_monotonic_ns": 1_100_000_000,
        },
    }


def test_foxglove_bag_identity_matches_builder_order(tmp_path):
    bag = tmp_path / "bag"
    bag.mkdir()
    (bag / "metadata.yaml").write_bytes(b"metadata")
    (bag / "z_0.mcap").write_bytes(b"mcap")

    observed = foxglove_demo_bag_identity(bag)

    assert [item["path"] for item in observed["files"]] == [
        "metadata.yaml",
        "z_0.mcap",
    ]
    canonical = json.dumps(
        observed["files"],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert observed["aggregate_sha256"] == hashlib.sha256(
        canonical
    ).hexdigest()


def test_runtime_bindings_accept_exact_layout_report_and_bag(tmp_path):
    layout, report, bag = identity_fixture(tmp_path)

    observed = validate_runtime_bindings(
        layout_path=layout,
        demo_report_path=report,
        demo_bag_path=bag,
    )

    assert observed["layout"]["sha256"] == json.loads(
        report.read_text()
    )["layout"]["sha256"]
    assert observed["demo_report"]["accepted"] is True
    assert observed["demo_bag"]["aggregate_sha256"] == json.loads(
        report.read_text()
    )["output_bag"]["aggregate_sha256"]


def test_runtime_bindings_fail_after_mcap_byte_change(tmp_path):
    layout, report, bag = identity_fixture(tmp_path)
    (bag / "demo_0.mcap").write_bytes(b"changed-real-mcap-evidence")

    with pytest.raises(
        ContractError,
        match="aggregate SHA-256 differs",
    ):
        validate_runtime_bindings(
            layout_path=layout,
            demo_report_path=report,
            demo_bag_path=bag,
        )


def test_choose_cdp_page_target_is_fail_closed():
    target = {
        "id": "foxglove",
        "type": "page",
        "url": "file:///app.asar/renderer/app.html#/view",
        "webSocketDebuggerUrl": "ws://127.0.0.1/page",
    }
    assert choose_cdp_page_target(
        [target],
        url_substrings=["app.asar/renderer/app.html"],
    )["id"] == "foxglove"

    with pytest.raises(ContractError, match="multiple matching"):
        choose_cdp_page_target(
            [target, {**target, "id": "second"}],
            url_substrings=["app.asar/renderer/app.html"],
        )
    with pytest.raises(ContractError, match="no matching"):
        choose_cdp_page_target(
            [target],
            url_substrings=["not-present"],
        )


class FakeWebSocket:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def send(self, value):
        self.sent.append(json.loads(value))

    def recv(self):
        return json.dumps(self.responses.pop(0))

    def settimeout(self, _):
        pass

    def close(self):
        pass


def test_cdp_client_ignores_event_before_matching_reply():
    websocket = FakeWebSocket(
        [
            {"method": "Page.lifecycleEvent", "params": {}},
            {"id": 1, "result": {"data": "ok"}},
        ]
    )
    client = CdpClient(websocket, timeout_s=1.0)

    assert client.call("Page.captureScreenshot") == {"data": "ok"}
    assert websocket.sent == [
        {"id": 1, "method": "Page.captureScreenshot"}
    ]


def test_page_snapshot_requires_url_dom_and_visible_canvas():
    snapshot = {
        "readyState": "complete",
        "url": "file:///app.asar/renderer/app.html?ds=foxglove-websocket",
        "title": "Foxglove",
        "bodyInnerText": "Live detection & tracking",
        "canvases": [{"clientWidth": 100, "clientHeight": 50}],
    }
    assert page_snapshot_failures(
        snapshot,
        url_substrings=["app.asar", "foxglove-websocket"],
        title_substring="Foxglove",
        required_dom_text=["Live detection & tracking"],
        minimum_canvas_count=1,
    ) == []

    changed = deepcopy(snapshot)
    changed["bodyInnerText"] = ""
    changed["canvases"] = []
    failures = page_snapshot_failures(
        changed,
        url_substrings=["app.asar", "foxglove-websocket"],
        title_substring="Foxglove",
        required_dom_text=["Live detection & tracking"],
        minimum_canvas_count=1,
    )
    assert any("DOM text lacks" in value for value in failures)
    assert any("visible canvas count" in value for value in failures)


def test_canvas_pixels_are_reduced_to_sha_identity():
    pixels = png(80, 40)
    canvases = normalize_canvas_evidence(
        [
            {
                "index": 0,
                "clientWidth": 80,
                "clientHeight": 40,
                "pixelDataUrl": (
                    "data:image/png;base64,"
                    + base64.b64encode(pixels).decode()
                ),
                "pixelCaptureError": None,
            }
        ]
    )

    assert canvases[0]["visible"] is True
    assert canvases[0]["pixel_capture"] == {
        "captured": True,
        "size_bytes": len(pixels),
        "sha256": hashlib.sha256(pixels).hexdigest(),
        "width": 80,
        "height": 40,
    }
    assert "pixelDataUrl" not in canvases[0]


def test_ros_summary_binds_client_clock_rate_bridge_and_marker():
    evidence = passing_ros_evidence()

    assert evidence["accepted"] is True
    assert evidence["failures"] == []
    assert all(evidence["checks"].values())
    assert evidence["client_count"]["latest"] == 1
    assert evidence["clock"]["advanced"] is True
    assert evidence["topics"][DEFAULT_MARKER_TOPIC]["rate"][
        "observed_rate_hz"
    ] == pytest.approx(1.0)
    assert evidence["topics"][DEFAULT_MARKER_TOPIC][
        "bridge_subscription_observed"
    ] is True
    assert evidence["marker"]["match"]["text"].startswith("CONFIRMED")


@pytest.mark.parametrize(
    "mutation,expected_failure",
    [
        ("client", "latest value"),
        ("clock", "did not advance"),
        ("rate", "live-rate contract"),
        ("subscription", "no /foxglove_bridge subscription"),
        ("marker", "yielded no real"),
    ],
)
def test_ros_summary_rejects_missing_runtime_evidence(
    mutation,
    expected_failure,
):
    marker_topic = DEFAULT_MARKER_TOPIC
    detection_topic = DEFAULT_DETECTION_MARKER_TOPIC
    graph = {
        marker_topic: {
            "publishers": [endpoint("/rosbag2_player")],
            "subscribers": [endpoint("/foxglove_bridge")],
        },
        detection_topic: {
            "publishers": [endpoint("/rosbag2_player")],
            "subscribers": [endpoint("/foxglove_bridge")],
        },
    }
    client_values = [1]
    clock_values = [100, 200]
    receive_times = {
        marker_topic: [1_000_000_000, 2_000_000_000],
        detection_topic: [1_000_000_000, 2_000_000_000],
    }
    marker_match = passing_marker_match()
    if mutation == "client":
        client_values = [0]
    elif mutation == "clock":
        clock_values = [200, 100]
    elif mutation == "rate":
        receive_times = {marker_topic: [1_000_000_000]}
    elif mutation == "subscription":
        graph[marker_topic]["subscribers"] = [endpoint("/capture")]
    elif mutation == "marker":
        marker_match = None

    evidence = summarize_ros_observations(
        domain_id=94,
        capture_node="/capture",
        bridge_node="/foxglove_bridge",
        client_count_topic="/client_count",
        expected_client_count=1,
        client_values=client_values,
        clock_topic="/clock",
        clock_values_ns=clock_values,
        requirements=[
            TopicRateRequirement(marker_topic, 0.5),
            TopicRateRequirement(detection_topic, 0.5),
        ],
        receive_times_ns=receive_times,
        graph=graph,
        marker_topic=marker_topic,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
        marker_match=marker_match,
        bag_binding=passing_bag_binding(),
        screenshot_trigger=passing_screenshot_trigger(),
        layout_view=layout_view(),
        sample_duration_s=2.0,
    )

    assert evidence["accepted"] is False
    assert any(expected_failure in value for value in evidence["failures"])


def test_live_marker_binding_accepts_exact_bag_cdr():
    bag_raw = b"bag-cdr0"
    index = bag_index(DEFAULT_MARKER_TOPIC, bag_raw)
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=bag_raw,
        receive_monotonic_ns=1_000_000_000,
        index=index,
    )

    assert binding["demo_bag_transport_cdr_match"] is True
    assert binding["match_kind"] == "EXACT_BAG_CDR"
    assert binding["bag_transport_raw_cdr_size_bytes"] == len(bag_raw)
    assert binding["live_transport_raw_cdr_size_bytes"] == len(bag_raw)
    assert (
        binding["bag_transport_raw_cdr_sha256"]
        == binding["live_transport_raw_cdr_sha256"]
    )
    assert binding["allowed_rmw_zero_padding_bytes"] == 0
    assert binding["applied_rmw_zero_padding_bytes"] == 0


@pytest.mark.parametrize(
    "bag_raw,expected_padding_bytes",
    [
        (b"12345", 3),
        (b"123456", 2),
        (b"1234567", 1),
    ],
)
def test_live_marker_binding_accepts_unique_rmw_zero_padding(
    bag_raw,
    expected_padding_bytes,
):
    live_raw = bag_raw + (b"\x00" * expected_padding_bytes)
    index = bag_index(DEFAULT_MARKER_TOPIC, bag_raw)
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=live_raw,
        receive_monotonic_ns=1_000_000_000,
        index=index,
    )

    assert binding["demo_bag_transport_cdr_match"] is True
    assert binding["match_kind"] == "RMW_ZERO_PADDED_BAG_CDR"
    assert (
        binding["allowed_rmw_zero_padding_bytes"]
        == expected_padding_bytes
    )
    assert (
        binding["applied_rmw_zero_padding_bytes"]
        == expected_padding_bytes
    )
    assert binding["bag_transport_raw_cdr_size_bytes"] == len(bag_raw)
    assert binding["live_transport_raw_cdr_size_bytes"] == len(live_raw)


def test_transport_padding_match_keeps_bag_binding_accepted():
    bag_raw = b"12345"
    index = bag_index(DEFAULT_MARKER_TOPIC, bag_raw)
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=bag_raw + b"\x00\x00\x00",
        receive_monotonic_ns=1_000_000_000,
        index=index,
    )
    detection_payload = b"detection-marker-cdr"
    detection_index = bag_index(
        DEFAULT_DETECTION_MARKER_TOPIC,
        detection_payload,
    )
    detection_binding = bind_live_marker_array(
        topic=DEFAULT_DETECTION_MARKER_TOPIC,
        message=marker_array(),
        serialized=detection_payload,
        receive_monotonic_ns=1_010_000_000,
        index=detection_index,
    )
    summary = summarize_bag_topic_bindings(
        indexes={
            DEFAULT_MARKER_TOPIC: index,
            DEFAULT_DETECTION_MARKER_TOPIC: detection_index,
        },
        observations={
            DEFAULT_MARKER_TOPIC: [binding],
            DEFAULT_DETECTION_MARKER_TOPIC: [detection_binding],
        },
        failures=[],
    )
    assert summary["accepted"] is True
    assert summary["checks"][
        "all_received_transport_compatible_cdr_and_stamps_match_demo_bag"
    ] is True


def test_live_marker_binding_rejects_nonzero_alignment_byte():
    expected = b"1234567"
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=expected + b"\x01",
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, expected),
    )

    assert binding["demo_bag_transport_cdr_match"] is False
    assert binding["match_kind"] is None


@pytest.mark.parametrize(
    "expected,live_raw",
    [
        (b"12345", b"12345\x00\x00"),
        (b"12345", b"12345\x00\x00\x00\x00"),
        (b"12345678", b"12345678\x00"),
    ],
)
def test_live_marker_binding_rejects_arbitrary_zero_extension(
    expected,
    live_raw,
):
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=live_raw,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, expected),
    )

    assert binding["demo_bag_transport_cdr_match"] is False
    assert binding["match_kind"] is None


def test_live_marker_binding_rejects_field_mutation():
    expected = b"same-size-field"
    changed = b"same-size-fielo"
    assert len(expected) == len(changed)
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(),
        serialized=changed,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, expected),
    )

    assert binding["demo_bag_transport_cdr_match"] is False


def test_live_marker_binding_rejects_same_stamp_spoof():
    expected = b"expected-bag-cdr"
    spoof = b"same-stamp-spoof"
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=marker_array(stamp_ns=1_000_000_000),
        serialized=spoof,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(
            DEFAULT_MARKER_TOPIC,
            expected,
            stamp_ns=1_000_000_000,
        ),
    )

    assert binding["stamp_ns"] == 1_000_000_000
    assert binding["demo_bag_transport_cdr_match"] is False


def test_live_marker_binding_rejects_malformed_marker_array():
    expected = b"expected-state-marker-cdr"
    with pytest.raises(ContractError, match="MarkerArray is empty"):
        bind_live_marker_array(
            topic=DEFAULT_MARKER_TOPIC,
            message=SimpleNamespace(markers=[]),
            serialized=expected,
            receive_monotonic_ns=1_000_000_000,
            index=bag_index(DEFAULT_MARKER_TOPIC, expected),
        )


@pytest.mark.parametrize(
    "message,expected",
    [
        (marker_array(action=2), "action is not ADD"),
        (marker_array(marker_type=0), "TEXT_VIEW_FACING"),
        (marker_array(frame_id="odom"), "frame_id is not map"),
        (marker_array(x=float("nan")), "position is non-finite"),
    ],
)
def test_strict_marker_rejects_residual_or_bad_geometry(
    message,
    expected,
):
    payload = b"strict-marker-cdr"
    binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=message,
        serialized=payload,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, payload),
    )
    with pytest.raises(ContractError, match=expected):
        select_strict_state_label_marker(
            message=message,
            binding=binding,
            marker_namespace=DEFAULT_MARKER_NAMESPACE,
            marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
            layout_view=layout_view(),
        )


def test_default_marker_contract_rejects_pending_label():
    pending = marker_array(text="TENTATIVE speed=pending")
    payload = b"pending-marker-cdr"
    pending_binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=pending,
        serialized=payload,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, payload),
    )
    assert select_strict_state_label_marker(
        message=pending,
        binding=pending_binding,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
        layout_view=layout_view(),
    ) is None


def test_outside_marker_skips_without_polluting_bag_then_in_view_selects():
    outside = marker_array(x=900.0, y=-100.0)
    outside_payload = b"outside-marker-cdr"
    outside_binding = bind_live_marker_array(
        topic=DEFAULT_MARKER_TOPIC,
        message=outside,
        serialized=outside_payload,
        receive_monotonic_ns=1_000_000_000,
        index=bag_index(DEFAULT_MARKER_TOPIC, outside_payload),
    )
    assert outside_binding["demo_bag_transport_cdr_match"] is True
    assert select_strict_state_label_marker(
        message=outside,
        binding=outside_binding,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
        layout_view=layout_view(),
    ) is None

    later_in_view = marker_array(x=542.0, y=-708.0)
    selected = select_strict_state_label_marker(
        message=later_in_view,
        binding=outside_binding,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        marker_label_regex=DEFAULT_MARKER_LABEL_REGEX,
        layout_view=layout_view(),
    )
    assert selected is not None
    assert selected["demo_bag_transport_cdr_match"] is True


def test_stale_or_pretrigger_screenshot_fails_closed():
    marker = passing_marker_match()
    with pytest.raises(ContractError, match="stale"):
        screenshot_trigger_evidence(
            marker_match=marker,
            screenshot_requested_monotonic_ns=1_100_000_000,
            screenshot_completed_monotonic_ns=2_000_000_000,
            maximum_delta_s=0.5,
        )
    with pytest.raises(ContractError, match="ordering"):
        screenshot_trigger_evidence(
            marker_match=marker,
            screenshot_requested_monotonic_ns=900_000_000,
            screenshot_completed_monotonic_ns=1_100_000_000,
            maximum_delta_s=0.5,
        )


def test_committed_layout_exposes_marker_near_camera_target():
    view = validate_layout_marker_view(
        layout_path=(
            REPOSITORY
            / "config/foxglove/laguna_lidar_detection_abc.json"
        ),
        marker_topic=DEFAULT_MARKER_TOPIC,
        marker_namespace=DEFAULT_MARKER_NAMESPACE,
        maximum_distance_m=25.0,
    )
    assert view["topic_visible"] is True
    assert view["namespace_visible"] is True
    assert view["camera_target"] == {
        "x": 540.0,
        "y": -710.0,
        "z": 0.0,
    }


def test_runtime_document_self_hash_and_screenshot_binding(tmp_path):
    layout, report, bag = identity_fixture(tmp_path)
    bindings = validate_runtime_bindings(
        layout_path=layout,
        demo_report_path=report,
        demo_bag_path=bag,
    )
    bindings["layout"]["marker_view"] = layout_view()
    screenshot = png()
    document = build_runtime_document(
        bindings=bindings,
        foxglove=passing_foxglove_evidence(screenshot),
        ros=passing_ros_evidence(),
        screenshot_path=tmp_path / "capture.png",
        screenshot=screenshot,
        capture_contract=passing_capture_contract(),
    )

    assert document["artifact_kind"] == ARTIFACT_KIND
    assert document["execution_status"] == CAPTURE_COMPLETE
    assert document["document_sha256"] == _runtime_document_digest(
        document
    )
    validate_runtime_document(document, screenshot=screenshot)

    changed = deepcopy(document)
    changed["ros"]["clock"]["advanced"] = False
    with pytest.raises(ContractError, match="clock did not advance"):
        validate_runtime_document(changed, screenshot=screenshot)


def test_atomic_writer_refuses_existing_evidence(tmp_path):
    layout, report, bag = identity_fixture(tmp_path)
    screenshot = png()
    bindings = validate_runtime_bindings(
        layout_path=layout,
        demo_report_path=report,
        demo_bag_path=bag,
    )
    bindings["layout"]["marker_view"] = layout_view()
    document = build_runtime_document(
        bindings=bindings,
        foxglove=passing_foxglove_evidence(screenshot),
        ros=passing_ros_evidence(),
        screenshot_path=tmp_path / "capture.png",
        screenshot=screenshot,
        capture_contract=passing_capture_contract(),
    )
    runtime = tmp_path / "runtime.json"
    output_png = tmp_path / "capture.png"

    write_runtime_outputs_atomic(
        runtime_path=runtime,
        screenshot_path=output_png,
        document=document,
        screenshot=screenshot,
    )

    assert json.loads(runtime.read_text()) == document
    assert output_png.read_bytes() == screenshot
    assert list(tmp_path.glob(".*.tmp")) == []
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_runtime_outputs_atomic(
            runtime_path=runtime,
            screenshot_path=output_png,
            document=document,
            screenshot=screenshot,
        )


def test_topic_rate_parser_and_marker_requirement():
    parsed = parse_topic_rate("/detections=2.5")
    assert parsed == TopicRateRequirement("/detections", 2.5)
    requirements = _requirements(
        [parsed],
        marker_topic="/markers",
        marker_minimum_rate_hz=0.25,
        detection_marker_topic="/detection_markers",
        detection_marker_minimum_rate_hz=0.5,
    )
    assert requirements == (
        TopicRateRequirement("/detection_markers", 0.5),
        TopicRateRequirement("/detections", 2.5),
        TopicRateRequirement("/markers", 0.25),
    )
    with pytest.raises(argparse.ArgumentTypeError):
        parse_topic_rate("relative=1")
    with pytest.raises(ContractError, match="duplicate"):
        _requirements(
            [parsed, parsed],
            marker_topic="/markers",
            marker_minimum_rate_hz=0.25,
        )


def test_collector_has_no_external_process_control_surface():
    source = (
        REPOSITORY / "scripts/capture_foxglove_gui_evidence.py"
    ).read_text(encoding="utf-8")
    forbidden = (
        "import subprocess",
        "from subprocess",
        "Popen(",
        "os.kill(",
        "killpg(",
        "SIGINT",
        "SIGTERM",
    )
    for fragment in forbidden:
        assert fragment not in source
    assert "SingleThreadedExecutor(context=context)" in source
    assert "rclpy.spin_once(" not in source
    assert "history=QoSHistoryPolicy.KEEP_LAST" in source
