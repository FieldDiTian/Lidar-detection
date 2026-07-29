#!/usr/bin/env python3
"""Capture fail-closed Foxglove GUI evidence from already-running services.

This tool is deliberately not a launcher.  It never starts, stops, or signals
Foxglove, ``foxglove_bridge``, or rosbag playback.  It connects to an existing
Electron DevTools endpoint, creates a temporary ROS 2 observation node in the
selected domain, and accepts evidence only when all of the following are true:

* the layout, demo report, and demo bag identities agree exactly;
* the selected Foxglove renderer has the required URL, DOM text, and canvases;
* the bridge reports the expected GUI client count;
* ROS time advances during the observation;
* every required topic has a live rate and a real bridge subscription; and
* a real ``MarkerArray`` contains a matching state label.

The PNG and runtime JSON are written only after all checks pass.  Existing
outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.error import URLError
from urllib.request import urlopen


SCHEMA_VERSION = 1
ARTIFACT_KIND = "laguna_foxglove_gui_runtime_evidence"
CAPTURE_COMPLETE = "CAPTURE_COMPLETE"
DEFAULT_CDP_HOST = "127.0.0.1"
DEFAULT_CDP_PORT = 9223
DEFAULT_BRIDGE_NODE = "/foxglove_bridge"
DEFAULT_CLIENT_COUNT_TOPIC = "/foxglove_bridge/client_count"
DEFAULT_CLOCK_TOPIC = "/clock"
DEFAULT_MARKER_TOPIC = (
    "/lidar_detection/tracked_vehicle_low_latency_markers"
)
DEFAULT_DETECTION_MARKER_TOPIC = (
    "/lidar_detection/visualization/detection_markers_map"
)
DEFAULT_MARKER_NAMESPACE = "stage_c_low_latency_state_label"
DEFAULT_MARKER_LABEL_REGEX = (
    r"(?:TENTATIVE|CONFIRMED) E\d+:ID\d+ "
    r"speed=[+-]?\d+\.\d m/s course=[+-]?\d+\.\d deg"
)
DEFAULT_MARKER_CAMERA_MAX_DISTANCE_M = 25.0
DEFAULT_SCREENSHOT_MAX_DELTA_S = 1.0
DEFAULT_SCREENSHOT_SETTLE_S = 0.10
DEFAULT_PAGE_URL_SUBSTRINGS = (
    "app.asar/renderer/app.html",
    "layoutId=lay_0eLagunaABC2026",
    "ds=foxglove-websocket",
)
DEFAULT_REQUIRED_DOM_TEXT = (
    "Live detection & tracking",
    "Laguna LIVE — fresh associated tracks; pending speed is explicit",
)
EXPECTED_REPORT_ARTIFACT_KIND = "laguna_foxglove_abc_demo_bag"
UINT32_TYPE = "std_msgs/msg/UInt32"
CLOCK_TYPE = "rosgraph_msgs/msg/Clock"
MARKER_ARRAY_TYPE = "visualization_msgs/msg/MarkerArray"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


class ContractError(RuntimeError):
    """A capture precondition or runtime evidence contract failed."""


@dataclass(frozen=True)
class TopicRateRequirement:
    """A topic which must be live and subscribed by Foxglove bridge."""

    topic: str
    minimum_rate_hz: float


@dataclass(frozen=True)
class BagTopicMessageIndex:
    """Exact bag CDR identities and their sole permitted RMW padding."""

    topic: str
    message_type: str
    message_count: int
    transport_raw_cdr_sequence_sha256: str
    stamp_sequence_sha256: str
    transport_raw_pairs: frozenset[tuple[int, str]]
    rmw_zero_padded_transport_pairs: frozenset[tuple[int, str]]
    transport_raw_size_by_stamp: Mapping[int, int]
    transport_raw_sha256_by_stamp: Mapping[int, str]
    rmw_zero_padding_bytes_by_stamp: Mapping[int, int]
    stamps: frozenset[int]

    def evidence_record(self) -> dict[str, Any]:
        ordered_stamps = sorted(self.stamps)
        return {
            "topic": self.topic,
            "message_type": self.message_type,
            "message_count": self.message_count,
            "unique_stamp_count": len(self.stamps),
            "unique_stamp_transport_raw_cdr_pair_count": len(
                self.transport_raw_pairs
            ),
            "unique_stamp_rmw_zero_padded_transport_cdr_pair_count": len(
                self.rmw_zero_padded_transport_pairs
            ),
            "transport_raw_cdr_sequence_sha256":
                self.transport_raw_cdr_sequence_sha256,
            "stamp_sequence_sha256": self.stamp_sequence_sha256,
            "first_stamp_ns": ordered_stamps[0] if ordered_stamps else None,
            "last_stamp_ns": ordered_stamps[-1] if ordered_stamps else None,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON root is not an object: {path}")
    return value


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise ContractError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractError(
            f"value is not canonical-JSON encodable: {error}"
        ) from error
    return _sha256_bytes(encoded)


def _file_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ContractError(f"required file does not exist: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256_file(resolved),
    }


def foxglove_demo_bag_identity(path: Path) -> dict[str, Any]:
    """Return the exact identity used by ``build_foxglove_demo_bag.py``.

    Do not substitute the similarly-shaped Stage-C tested-source identity:
    its file ordering differs and therefore produces a different aggregate.
    """

    resolved = path.resolve()
    if resolved.is_file():
        files = (resolved,)
        root = resolved.parent
    elif resolved.is_dir():
        files = tuple(
            sorted(
                (
                    item
                    for item in resolved.iterdir()
                    if item.is_file()
                    and (
                        item.name == "metadata.yaml"
                        or item.suffix == ".mcap"
                    )
                ),
                key=lambda item: item.name,
            )
        )
        root = resolved
    else:
        raise ContractError(f"bag path does not exist: {resolved}")
    if not files or not any(item.suffix == ".mcap" for item in files):
        raise ContractError(f"bag has no MCAP file: {resolved}")
    records = [
        {
            "path": item.relative_to(root).as_posix(),
            "size_bytes": item.stat().st_size,
            "sha256": _sha256_file(item),
        }
        for item in files
    ]
    canonical = json.dumps(
        records,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "path": str(resolved),
        "files": records,
        "total_size_bytes": sum(
            int(record["size_bytes"]) for record in records
        ),
        "aggregate_sha256": _sha256_bytes(canonical),
    }


def _serialized_sequence_sha256(messages: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for message in messages:
        digest.update(len(message).to_bytes(8, byteorder="little"))
        digest.update(message)
    return digest.hexdigest()


def _stamp_sequence_sha256(stamps_ns: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for stamp_ns in stamps_ns:
        digest.update(
            int(stamp_ns).to_bytes(8, byteorder="little", signed=True)
        )
    return digest.hexdigest()


def _marker_array_stamp_ns(message: Any) -> int:
    markers = getattr(message, "markers", None)
    if not markers:
        raise ContractError("MarkerArray is empty")
    stamps = {
        int(marker.header.stamp.sec) * 1_000_000_000
        + int(marker.header.stamp.nanosec)
        for marker in markers
    }
    if len(stamps) != 1:
        raise ContractError("MarkerArray contains inconsistent header stamps")
    stamp_ns = next(iter(stamps))
    if stamp_ns <= 0:
        raise ContractError("MarkerArray stamp must be positive")
    return stamp_ns


def build_demo_bag_marker_indexes(
    demo_bag_path: Path,
    *,
    topics: Sequence[str],
) -> dict[str, BagTopicMessageIndex]:
    """Index bag CDR and only its unique 4-byte RMW-aligned variant."""

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from visualization_msgs.msg import MarkerArray
    except ImportError as error:
        raise ContractError(
            f"ROS 2 bag/message runtime is unavailable: {error}"
        ) from error

    requested = tuple(dict.fromkeys(str(topic) for topic in topics))
    if not requested or any(
        not topic.startswith("/") or topic == "/" for topic in requested
    ):
        raise ContractError("demo bag marker topics must be absolute")

    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(
            rosbag2_py.StorageOptions(
                uri=str(demo_bag_path.resolve()),
                storage_id="mcap",
            ),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
    except Exception as error:
        raise ContractError(
            f"cannot open demo bag marker index: {error}"
        ) from error
    observed_types = {
        str(item.name): str(item.type)
        for item in reader.get_all_topics_and_types()
    }
    wrong_types = {
        topic: observed_types.get(topic)
        for topic in requested
        if observed_types.get(topic) != MARKER_ARRAY_TYPE
    }
    if wrong_types:
        raise ContractError(
            f"demo bag marker topic/type contract differs: {wrong_types}"
        )
    reader.set_filter(
        rosbag2_py.StorageFilter(topics=list(requested))
    )

    transport_raw_by_topic: dict[str, list[bytes]] = {
        topic: [] for topic in requested
    }
    stamps_by_topic: dict[str, list[int]] = {
        topic: [] for topic in requested
    }
    transport_raw_pairs_by_topic: dict[
        str, set[tuple[int, str]]
    ] = {
        topic: set() for topic in requested
    }
    rmw_zero_padded_pairs_by_topic: dict[
        str, set[tuple[int, str]]
    ] = {
        topic: set() for topic in requested
    }
    transport_raw_size_by_topic_stamp: dict[str, dict[int, int]] = {
        topic: {} for topic in requested
    }
    transport_raw_sha256_by_topic_stamp: dict[
        str, dict[int, str]
    ] = {
        topic: {} for topic in requested
    }
    rmw_zero_padding_bytes_by_topic_stamp: dict[
        str, dict[int, int]
    ] = {
        topic: {} for topic in requested
    }
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        payload = bytes(serialized)
        try:
            message = deserialize_message(payload, MarkerArray)
            stamp_ns = _marker_array_stamp_ns(message)
        except Exception as error:
            if isinstance(error, ContractError):
                raise
            raise ContractError(
                f"cannot decode demo bag MarkerArray {topic}: {error}"
            ) from error
        if stamp_ns in stamps_by_topic[topic]:
            raise ContractError(
                f"demo bag has duplicate marker stamp {topic}:{stamp_ns}"
            )
        transport_raw_by_topic[topic].append(payload)
        stamps_by_topic[topic].append(stamp_ns)
        raw_digest = _sha256_bytes(payload)
        transport_raw_pairs_by_topic[topic].add(
            (stamp_ns, raw_digest)
        )
        transport_raw_size_by_topic_stamp[topic][stamp_ns] = len(
            payload
        )
        transport_raw_sha256_by_topic_stamp[topic][stamp_ns] = (
            raw_digest
        )
        remainder = len(payload) % 4
        padding_bytes = 0 if remainder == 0 else 4 - remainder
        rmw_zero_padding_bytes_by_topic_stamp[topic][stamp_ns] = (
            padding_bytes
        )
        if padding_bytes:
            padded = payload + (b"\x00" * padding_bytes)
            rmw_zero_padded_pairs_by_topic[topic].add(
                (stamp_ns, _sha256_bytes(padded))
            )

    indexes: dict[str, BagTopicMessageIndex] = {}
    for topic in requested:
        transport_raw_payloads = transport_raw_by_topic[topic]
        stamps = stamps_by_topic[topic]
        if not transport_raw_payloads:
            raise ContractError(
                f"demo bag marker topic has no messages: {topic}"
            )
        indexes[topic] = BagTopicMessageIndex(
            topic=topic,
            message_type=MARKER_ARRAY_TYPE,
            message_count=len(transport_raw_payloads),
            transport_raw_cdr_sequence_sha256=(
                _serialized_sequence_sha256(transport_raw_payloads)
            ),
            stamp_sequence_sha256=_stamp_sequence_sha256(stamps),
            transport_raw_pairs=frozenset(
                transport_raw_pairs_by_topic[topic]
            ),
            rmw_zero_padded_transport_pairs=frozenset(
                rmw_zero_padded_pairs_by_topic[topic]
            ),
            transport_raw_size_by_stamp=dict(
                transport_raw_size_by_topic_stamp[topic]
            ),
            transport_raw_sha256_by_stamp=dict(
                transport_raw_sha256_by_topic_stamp[topic]
            ),
            rmw_zero_padding_bytes_by_stamp=dict(
                rmw_zero_padding_bytes_by_topic_stamp[topic]
            ),
            stamps=frozenset(stamps),
        )
    return indexes


def validate_layout_marker_view(
    *,
    layout_path: Path,
    marker_topic: str,
    marker_namespace: str,
    maximum_distance_m: float,
) -> dict[str, Any]:
    """Require a visible low-latency marker layer near the camera target."""

    if not math.isfinite(maximum_distance_m) or maximum_distance_m <= 0.0:
        raise ContractError("marker camera maximum distance must be positive")
    layout = _load_json(layout_path.resolve())
    configs = layout.get("configById")
    if not isinstance(configs, Mapping):
        raise ContractError("layout configById is missing")

    matches: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for panel_id, value in configs.items():
        if not isinstance(value, Mapping):
            continue
        topics = value.get("topics")
        if not isinstance(topics, Mapping):
            continue
        topic_config = topics.get(marker_topic)
        if (
            isinstance(topic_config, Mapping)
            and topic_config.get("visible") is True
        ):
            matches.append((str(panel_id), value, topic_config))
    if len(matches) != 1:
        raise ContractError(
            "layout must contain exactly one visible low-latency marker "
            f"topic {marker_topic!r}; observed={len(matches)}"
        )
    panel_id, panel, topic_config = matches[0]
    namespaces = topic_config.get("namespaces")
    if (
        not isinstance(namespaces, Mapping)
        or not isinstance(namespaces.get(marker_namespace), Mapping)
        or namespaces[marker_namespace].get("visible") is not True
    ):
        raise ContractError(
            f"layout marker namespace {marker_namespace!r} is not visible"
        )
    camera = panel.get("cameraState")
    if not isinstance(camera, Mapping):
        raise ContractError("layout visible marker panel has no cameraState")

    def vector(name: str) -> tuple[float, float, float]:
        value = camera.get(name)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ContractError(f"layout camera {name} is not a vector")
        if len(value) < 3:
            raise ContractError(
                f"layout camera {name} has fewer than 3 values"
            )
        result = tuple(float(value[index]) for index in range(3))
        if not all(math.isfinite(component) for component in result):
            raise ContractError(f"layout camera {name} is non-finite")
        return result

    target = vector("target")
    offset = vector("targetOffset")
    effective = tuple(
        target[index] + offset[index] for index in range(3)
    )
    return {
        "panel_id": panel_id,
        "marker_topic": marker_topic,
        "marker_namespace": marker_namespace,
        "topic_visible": True,
        "namespace_visible": True,
        "camera_target": {
            "x": effective[0],
            "y": effective[1],
            "z": effective[2],
        },
        "camera_target_source": "cameraState.target+targetOffset",
        "maximum_marker_distance_m": float(maximum_distance_m),
    }


def validate_runtime_bindings(
    *,
    layout_path: Path,
    demo_report_path: Path,
    demo_bag_path: Path,
) -> dict[str, Any]:
    """Validate and return immutable layout/report/bag identities."""

    layout = _file_identity(layout_path)
    report_identity = _file_identity(demo_report_path)
    report = _load_json(demo_report_path.resolve())
    bag = foxglove_demo_bag_identity(demo_bag_path)

    if report.get("artifact_kind") != EXPECTED_REPORT_ARTIFACT_KIND:
        raise ContractError(
            "demo report artifact_kind is not "
            f"{EXPECTED_REPORT_ARTIFACT_KIND!r}"
        )
    if report.get("accepted") is not True:
        raise ContractError("demo report is not accepted")
    if report.get("failures") != []:
        raise ContractError("accepted demo report has non-empty failures")

    report_layout = report.get("layout")
    report_bag = report.get("output_bag")
    if not isinstance(report_layout, dict):
        raise ContractError("demo report has no layout binding")
    if not isinstance(report_bag, dict):
        raise ContractError("demo report has no output_bag binding")
    if report_layout.get("sha256") != layout["sha256"]:
        raise ContractError(
            "layout SHA-256 differs from the demo report binding"
        )
    if report_bag.get("aggregate_sha256") != bag["aggregate_sha256"]:
        raise ContractError(
            "demo bag aggregate SHA-256 differs from the report binding"
        )

    try:
        report_layout_path = Path(str(report_layout["path"])).resolve()
        report_bag_path = Path(str(report_bag["path"])).resolve()
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError(
            "demo report paths are missing or malformed"
        ) from error
    if report_layout_path != layout_path.resolve():
        raise ContractError(
            "layout path differs from the demo report binding"
        )
    if report_bag_path != demo_bag_path.resolve():
        raise ContractError(
            "demo bag path differs from the demo report binding"
        )

    report_identity.update(
        {
            "artifact_kind": report["artifact_kind"],
            "schema_version": report.get("schema_version"),
            "accepted": True,
            "bindings": {
                "layout_sha256": report_layout["sha256"],
                "bag_aggregate_sha256": report_bag[
                    "aggregate_sha256"
                ],
            },
        }
    )
    layout.update(
        {
            "fixed_frame": report_layout.get("fixed_frame"),
        }
    )
    return {
        "layout": layout,
        "demo_report": report_identity,
        "demo_bag": bag,
    }


def discover_cdp_targets(
    host: str,
    port: int,
    *,
    timeout_s: float,
) -> list[dict[str, Any]]:
    """Read Electron's existing target list without changing the browser."""

    endpoint = f"http://{host}:{port}/json/list"
    try:
        with urlopen(endpoint, timeout=timeout_s) as response:
            payload = response.read()
    except (OSError, TimeoutError, URLError) as error:
        raise ContractError(
            f"cannot read Electron CDP target list {endpoint}: {error}"
        ) from error
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ContractError(
            f"Electron CDP target list is not JSON: {error}"
        ) from error
    if not isinstance(value, list):
        raise ContractError("Electron CDP target list is not an array")
    return [item for item in value if isinstance(item, dict)]


def choose_cdp_page_target(
    targets: Sequence[Mapping[str, Any]],
    *,
    url_substrings: Sequence[str],
    target_id: str | None = None,
) -> dict[str, Any]:
    """Select exactly one Foxglove renderer target."""

    matches: list[dict[str, Any]] = []
    for item in targets:
        if item.get("type") != "page":
            continue
        if target_id is not None and item.get("id") != target_id:
            continue
        url = item.get("url")
        websocket_url = item.get("webSocketDebuggerUrl")
        if not isinstance(url, str) or not isinstance(
            websocket_url, str
        ):
            continue
        if not all(fragment in url for fragment in url_substrings):
            continue
        matches.append(dict(item))
    if not matches:
        qualifier = (
            f" target_id={target_id!r}" if target_id is not None else ""
        )
        raise ContractError(
            "no matching Foxglove Electron page target"
            f"{qualifier}; required URL fragments={list(url_substrings)!r}"
        )
    if len(matches) != 1:
        identifiers = [str(item.get("id")) for item in matches]
        raise ContractError(
            "multiple matching Foxglove Electron page targets; "
            f"pass --target-id to disambiguate: {identifiers}"
        )
    return matches[0]


class CdpClient:
    """Small synchronous Chrome DevTools Protocol client."""

    def __init__(self, websocket: Any, *, timeout_s: float):
        self._websocket = websocket
        self._timeout_s = timeout_s
        self._next_id = 0

    @classmethod
    def connect(
        cls,
        websocket_url: str,
        *,
        timeout_s: float,
    ) -> "CdpClient":
        try:
            import websocket
        except ImportError as error:
            raise ContractError(
                "Python websocket-client is required for Electron CDP"
            ) from error
        try:
            connection = websocket.create_connection(
                websocket_url,
                timeout=timeout_s,
                suppress_origin=True,
            )
        except Exception as error:
            raise ContractError(
                f"cannot connect to Electron CDP WebSocket: {error}"
            ) from error
        return cls(connection, timeout_s=timeout_s)

    def close(self) -> None:
        try:
            self._websocket.close()
        except Exception:
            pass

    def __enter__(self) -> "CdpClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        request: dict[str, Any] = {
            "id": request_id,
            "method": method,
        }
        if params is not None:
            request["params"] = dict(params)
        try:
            self._websocket.send(
                json.dumps(request, separators=(",", ":"))
            )
        except Exception as error:
            raise ContractError(
                f"Electron CDP send failed for {method}: {error}"
            ) from error

        deadline = time.monotonic() + self._timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise ContractError(
                    f"Electron CDP timed out waiting for {method}"
                )
            try:
                if hasattr(self._websocket, "settimeout"):
                    self._websocket.settimeout(remaining)
                raw = self._websocket.recv()
            except Exception as error:
                raise ContractError(
                    f"Electron CDP receive failed for {method}: {error}"
                ) from error
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            try:
                response = json.loads(raw)
            except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(response, dict):
                continue
            if response.get("id") != request_id:
                # CDP events and replies for no-longer-relevant calls may be
                # interleaved with the requested response.
                continue
            if "error" in response:
                raise ContractError(
                    f"Electron CDP {method} failed: {response['error']}"
                )
            result = response.get("result")
            if not isinstance(result, dict):
                raise ContractError(
                    f"Electron CDP {method} returned no result object"
                )
            return result


def _snapshot_expression(*, capture_canvas_pixels: bool) -> str:
    capture_literal = "true" if capture_canvas_pixels else "false"
    return f"""
(() => {{
  const capturePixels = {capture_literal};
  const canvases = Array.from(document.querySelectorAll("canvas")).map(
    (canvas, index) => {{
      const rect = canvas.getBoundingClientRect();
      let pixelDataUrl = null;
      let pixelCaptureError = null;
      if (capturePixels) {{
        try {{
          pixelDataUrl = canvas.toDataURL("image/png");
        }} catch (error) {{
          pixelCaptureError = String(error);
        }}
      }}
      return {{
        index,
        width: canvas.width,
        height: canvas.height,
        clientWidth: canvas.clientWidth,
        clientHeight: canvas.clientHeight,
        rect: {{
          x: rect.x,
          y: rect.y,
          width: rect.width,
          height: rect.height
        }},
        pixelDataUrl,
        pixelCaptureError
      }};
    }}
  );
  return {{
    readyState: document.readyState,
    title: document.title,
    url: window.location.href,
    bodyInnerText: document.body ? document.body.innerText : "",
    documentElementOuterHTML:
      document.documentElement ? document.documentElement.outerHTML : "",
    devicePixelRatio: window.devicePixelRatio,
    innerWidth: window.innerWidth,
    innerHeight: window.innerHeight,
    canvases
  }};
}})()
"""


def _evaluate_value(
    client: CdpClient,
    expression: str,
) -> Any:
    result = client.call(
        "Runtime.evaluate",
        {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": True,
        },
    )
    if result.get("exceptionDetails") is not None:
        raise ContractError(
            "Foxglove renderer JavaScript evaluation failed: "
            f"{result['exceptionDetails']}"
        )
    remote = result.get("result")
    if not isinstance(remote, dict) or "value" not in remote:
        raise ContractError(
            "Foxglove renderer evaluation returned no by-value result"
        )
    return remote["value"]


def page_snapshot_failures(
    snapshot: Mapping[str, Any],
    *,
    url_substrings: Sequence[str],
    title_substring: str,
    required_dom_text: Sequence[str],
    minimum_canvas_count: int,
) -> list[str]:
    """Return deterministic readiness failures for a renderer snapshot."""

    failures: list[str] = []
    if snapshot.get("readyState") != "complete":
        failures.append("document.readyState is not complete")
    url = snapshot.get("url")
    if not isinstance(url, str):
        failures.append("renderer URL is missing")
    else:
        for fragment in url_substrings:
            if fragment not in url:
                failures.append(
                    f"renderer URL lacks required fragment {fragment!r}"
                )
    title = snapshot.get("title")
    if not isinstance(title, str) or title_substring not in title:
        failures.append(
            f"renderer title lacks {title_substring!r}"
        )
    text = snapshot.get("bodyInnerText")
    if not isinstance(text, str):
        failures.append("document.body.innerText is missing")
    else:
        for required in required_dom_text:
            if required not in text:
                failures.append(
                    f"DOM text lacks required value {required!r}"
                )
    canvases = snapshot.get("canvases")
    if not isinstance(canvases, list):
        failures.append("canvas inventory is missing")
    else:
        visible = [
            canvas
            for canvas in canvases
            if isinstance(canvas, dict)
            and float(canvas.get("clientWidth", 0.0)) > 0.0
            and float(canvas.get("clientHeight", 0.0)) > 0.0
        ]
        if len(visible) < minimum_canvas_count:
            failures.append(
                "visible canvas count "
                f"{len(visible)} is below {minimum_canvas_count}"
            )
    return failures


def wait_for_page_snapshot(
    client: CdpClient,
    *,
    url_substrings: Sequence[str],
    title_substring: str,
    required_dom_text: Sequence[str],
    minimum_canvas_count: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Wait for an already-open page to satisfy the capture contract."""

    deadline = time.monotonic() + timeout_s
    latest_failures: list[str] = ["no page snapshot received"]
    while True:
        value = _evaluate_value(
            client,
            _snapshot_expression(capture_canvas_pixels=False),
        )
        if not isinstance(value, dict):
            raise ContractError(
                "Foxglove renderer snapshot is not an object"
            )
        latest_failures = page_snapshot_failures(
            value,
            url_substrings=url_substrings,
            title_substring=title_substring,
            required_dom_text=required_dom_text,
            minimum_canvas_count=minimum_canvas_count,
        )
        if not latest_failures:
            return value
        if time.monotonic() >= deadline:
            raise ContractError(
                "Foxglove page did not become capture-ready: "
                + "; ".join(latest_failures)
            )
        time.sleep(0.1)


def _png_dimensions(payload: bytes) -> tuple[int, int]:
    if (
        len(payload) < 24
        or not payload.startswith(PNG_SIGNATURE)
        or payload[12:16] != b"IHDR"
    ):
        raise ContractError("captured image is not a PNG with an IHDR")
    width, height = struct.unpack(">II", payload[16:24])
    if width <= 0 or height <= 0:
        raise ContractError("captured PNG has zero dimensions")
    return int(width), int(height)


def _decode_canvas_data_url(value: Any) -> bytes:
    prefix = "data:image/png;base64,"
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ContractError("canvas pixel capture is not a PNG data URL")
    try:
        return base64.b64decode(value[len(prefix):], validate=True)
    except (ValueError, TypeError) as error:
        raise ContractError(
            f"canvas PNG base64 is invalid: {error}"
        ) from error


def normalize_canvas_evidence(
    canvases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Replace canvas pixel payloads with stable identities."""

    normalized: list[dict[str, Any]] = []
    for item in canvases:
        record = dict(item)
        data_url = record.pop("pixelDataUrl", None)
        visible = (
            float(record.get("clientWidth", 0.0)) > 0.0
            and float(record.get("clientHeight", 0.0)) > 0.0
        )
        if data_url is not None:
            pixels = _decode_canvas_data_url(data_url)
            width, height = _png_dimensions(pixels)
            record["pixel_capture"] = {
                "captured": True,
                "size_bytes": len(pixels),
                "sha256": _sha256_bytes(pixels),
                "width": width,
                "height": height,
            }
        else:
            record["pixel_capture"] = {
                "captured": False,
                "error": record.get("pixelCaptureError"),
            }
        record["visible"] = visible
        normalized.append(record)
    return normalized


def capture_foxglove_page(
    client: CdpClient,
    *,
    target: Mapping[str, Any],
    cdp_host: str,
    cdp_port: int,
    url_substrings: Sequence[str],
    title_substring: str,
    required_dom_text: Sequence[str],
    minimum_canvas_count: int,
    page_timeout_s: float,
) -> tuple[dict[str, Any], bytes, int, int]:
    """Capture DOM, canvas identities, and a renderer screenshot."""

    client.call("Page.enable")
    client.call("Runtime.enable")
    wait_for_page_snapshot(
        client,
        url_substrings=url_substrings,
        title_substring=title_substring,
        required_dom_text=required_dom_text,
        minimum_canvas_count=minimum_canvas_count,
        timeout_s=page_timeout_s,
    )
    screenshot_requested_monotonic_ns = time.monotonic_ns()
    screenshot_result = client.call(
        "Page.captureScreenshot",
        {
            "format": "png",
            "fromSurface": True,
            "captureBeyondViewport": False,
        },
    )
    screenshot_completed_monotonic_ns = time.monotonic_ns()
    encoded = screenshot_result.get("data")
    if not isinstance(encoded, str):
        raise ContractError("CDP screenshot result has no PNG data")
    try:
        screenshot = base64.b64decode(encoded, validate=True)
    except (TypeError, ValueError) as error:
        raise ContractError(
            f"CDP screenshot base64 is invalid: {error}"
        ) from error
    screenshot_width, screenshot_height = _png_dimensions(screenshot)

    value = _evaluate_value(
        client,
        _snapshot_expression(capture_canvas_pixels=True),
    )
    if not isinstance(value, dict):
        raise ContractError("final Foxglove page snapshot is not an object")
    failures = page_snapshot_failures(
        value,
        url_substrings=url_substrings,
        title_substring=title_substring,
        required_dom_text=required_dom_text,
        minimum_canvas_count=minimum_canvas_count,
    )
    if failures:
        raise ContractError(
            "Foxglove page changed before capture: "
            + "; ".join(failures)
        )
    raw_canvases = value.get("canvases")
    if not isinstance(raw_canvases, list) or not all(
        isinstance(item, dict) for item in raw_canvases
    ):
        raise ContractError("final Foxglove canvas inventory is malformed")
    canvases = normalize_canvas_evidence(raw_canvases)
    visible = [item for item in canvases if item["visible"]]
    captured_visible = [
        item
        for item in visible
        if item["pixel_capture"].get("captured") is True
    ]
    if len(captured_visible) < minimum_canvas_count:
        raise ContractError(
            "fewer than the minimum visible canvases yielded pixel captures"
        )

    body_text = str(value["bodyInnerText"])
    outer_html = str(value["documentElementOuterHTML"])
    return (
        {
            "cdp": {
                "host": cdp_host,
                "port": cdp_port,
                "target_id": target.get("id"),
                "target_type": target.get("type"),
            },
            "title": str(value["title"]),
            "url": str(value["url"]),
            "ready_state": str(value["readyState"]),
            "viewport": {
                "inner_width": int(value["innerWidth"]),
                "inner_height": int(value["innerHeight"]),
                "device_pixel_ratio": float(value["devicePixelRatio"]),
            },
            "dom": {
                "body_inner_text": body_text,
                "body_inner_text_sha256": _sha256_bytes(
                    body_text.encode("utf-8")
                ),
                "document_element_outer_html": outer_html,
                "document_element_outer_html_sha256": _sha256_bytes(
                    outer_html.encode("utf-8")
                ),
                "required_text": list(required_dom_text),
            },
            "canvases": canvases,
            "visible_canvas_count": len(visible),
            "captured_visible_canvas_count": len(captured_visible),
            "screenshot_capture": {
                "size_bytes": len(screenshot),
                "sha256": _sha256_bytes(screenshot),
                "width": screenshot_width,
                "height": screenshot_height,
                "requested_monotonic_ns":
                    screenshot_requested_monotonic_ns,
                "completed_monotonic_ns":
                    screenshot_completed_monotonic_ns,
            },
        },
        screenshot,
        screenshot_requested_monotonic_ns,
        screenshot_completed_monotonic_ns,
    )


def _normalize_node_name(name: str) -> str:
    normalized = "/" + name.strip("/")
    return normalized if normalized != "" else "/"


def _endpoint_full_node_name(endpoint: Mapping[str, Any]) -> str:
    namespace = str(endpoint.get("node_namespace", "/")).strip("/")
    name = str(endpoint.get("node_name", "")).strip("/")
    components = [value for value in (namespace, name) if value]
    return "/" + "/".join(components)


def _enum_name(value: Any) -> str:
    name = getattr(value, "name", None)
    return str(name if name is not None else value)


def _endpoint_record(endpoint: Any) -> dict[str, Any]:
    gid_value = getattr(endpoint, "endpoint_gid", b"")
    try:
        gid = bytes(gid_value).hex()
    except (TypeError, ValueError):
        gid = str(gid_value)
    qos = getattr(endpoint, "qos_profile", None)
    qos_record: dict[str, Any] | None = None
    if qos is not None:
        qos_record = {
            "history": _enum_name(getattr(qos, "history", "")),
            "depth": int(getattr(qos, "depth", 0)),
            "reliability": _enum_name(
                getattr(qos, "reliability", "")
            ),
            "durability": _enum_name(
                getattr(qos, "durability", "")
            ),
        }
    return {
        "node_name": str(getattr(endpoint, "node_name", "")),
        "node_namespace": str(
            getattr(endpoint, "node_namespace", "")
        ),
        "topic_type": str(getattr(endpoint, "topic_type", "")),
        "endpoint_type": _enum_name(
            getattr(endpoint, "endpoint_type", "")
        ),
        "endpoint_gid": gid,
        "qos": qos_record,
    }


def _marker_record(marker: Any) -> dict[str, Any]:
    header = marker.header
    stamp_ns = (
        int(header.stamp.sec) * 1_000_000_000
        + int(header.stamp.nanosec)
    )
    return {
        "namespace": str(marker.ns),
        "id": int(marker.id),
        "type": int(marker.type),
        "action": int(marker.action),
        "text": str(marker.text),
        "frame_id": str(header.frame_id),
        "stamp_ns": stamp_ns,
        "position": {
            "x": float(marker.pose.position.x),
            "y": float(marker.pose.position.y),
            "z": float(marker.pose.position.z),
        },
    }


def bind_live_marker_array(
    *,
    topic: str,
    message: Any,
    serialized: bytes,
    receive_monotonic_ns: int,
    index: BagTopicMessageIndex,
) -> dict[str, Any]:
    """Match exact bag CDR or its sole required 4-byte RMW padding."""

    if topic != index.topic:
        raise ContractError(
            f"live topic/index mismatch: {topic!r} != {index.topic!r}"
        )
    stamp_ns = _marker_array_stamp_ns(message)
    live_transport_raw = bytes(serialized)
    if not live_transport_raw:
        raise ContractError("live MarkerArray transport raw CDR is empty")
    live_size = len(live_transport_raw)
    live_digest = _sha256_bytes(live_transport_raw)
    bag_size = index.transport_raw_size_by_stamp.get(stamp_ns)
    bag_digest = index.transport_raw_sha256_by_stamp.get(stamp_ns)
    allowed_padding_bytes = (
        index.rmw_zero_padding_bytes_by_stamp.get(stamp_ns)
    )
    exact_matched = (
        bag_size is not None
        and live_size == bag_size
        and (
            stamp_ns,
            live_digest,
        )
        in index.transport_raw_pairs
    )
    padded_matched = (
        bag_size is not None
        and allowed_padding_bytes is not None
        and allowed_padding_bytes > 0
        and live_size == bag_size + allowed_padding_bytes
        and (
            stamp_ns,
            live_digest,
        )
        in index.rmw_zero_padded_transport_pairs
    )
    if exact_matched:
        match_kind = "EXACT_BAG_CDR"
        applied_padding_bytes: int | None = 0
    elif padded_matched:
        match_kind = "RMW_ZERO_PADDED_BAG_CDR"
        applied_padding_bytes = allowed_padding_bytes
    else:
        match_kind = None
        applied_padding_bytes = None
    matched = match_kind is not None
    return {
        "topic": topic,
        "stamp_ns": stamp_ns,
        "bag_transport_raw_cdr_size_bytes": bag_size,
        "live_transport_raw_cdr_size_bytes": live_size,
        "bag_transport_raw_cdr_sha256": bag_digest,
        "live_transport_raw_cdr_sha256": live_digest,
        "allowed_rmw_zero_padding_bytes": allowed_padding_bytes,
        "applied_rmw_zero_padding_bytes": applied_padding_bytes,
        "match_kind": match_kind,
        "receive_monotonic_ns": int(receive_monotonic_ns),
        "demo_bag_transport_cdr_match": matched,
    }


def select_strict_state_label_marker(
    *,
    message: Any,
    binding: Mapping[str, Any],
    marker_namespace: str,
    marker_label_regex: str,
    layout_view: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Select a visible, initialized, bag-bound state label or fail closed."""

    if binding.get("demo_bag_transport_cdr_match") is not True:
        raise ContractError("state-label MarkerArray is not bound to demo bag")
    array_stamp_ns = _marker_array_stamp_ns(message)
    if int(binding.get("stamp_ns", -1)) != array_stamp_ns:
        raise ContractError("state-label binding stamp differs")
    try:
        pattern = re.compile(marker_label_regex)
    except re.error as error:
        raise ContractError(
            f"marker label regex is invalid: {error}"
        ) from error
    if (
        pattern.fullmatch("TENTATIVE speed=pending") is not None
        or pattern.fullmatch(
            "CONFIRMED E0:ID1 speed=1.0 m/s course=1.0 deg"
        )
        is None
    ):
        raise ContractError(
            "marker label regex is not strict initialized speed/course"
        )

    target = layout_view.get("camera_target")
    if not isinstance(target, Mapping):
        raise ContractError("layout camera target is missing")
    target_x = float(target.get("x", math.nan))
    target_y = float(target.get("y", math.nan))
    maximum_distance_m = float(
        layout_view.get("maximum_marker_distance_m", math.nan)
    )
    if (
        not math.isfinite(target_x)
        or not math.isfinite(target_y)
        or not math.isfinite(maximum_distance_m)
        or maximum_distance_m <= 0.0
    ):
        raise ContractError("layout camera target contract is invalid")

    candidates: list[dict[str, Any]] = []
    for marker in getattr(message, "markers", ()):
        if str(marker.ns) != marker_namespace:
            continue
        text = str(marker.text)
        if pattern.fullmatch(text) is None:
            continue
        if int(marker.action) != 0:
            raise ContractError("state-label marker action is not ADD")
        if int(marker.type) != 9:
            raise ContractError(
                "state-label marker type is not TEXT_VIEW_FACING"
            )
        if str(marker.header.frame_id) != "map":
            raise ContractError("state-label marker frame_id is not map")
        marker_stamp_ns = (
            int(marker.header.stamp.sec) * 1_000_000_000
            + int(marker.header.stamp.nanosec)
        )
        if marker_stamp_ns <= 0 or marker_stamp_ns != array_stamp_ns:
            raise ContractError("state-label marker stamp is invalid")
        position = (
            float(marker.pose.position.x),
            float(marker.pose.position.y),
            float(marker.pose.position.z),
        )
        if not all(math.isfinite(value) for value in position):
            raise ContractError("state-label marker position is non-finite")
        distance_m = math.hypot(
            position[0] - target_x,
            position[1] - target_y,
        )
        if distance_m > maximum_distance_m:
            continue
        record = _marker_record(marker)
        record.update(
            {
                "camera_target_distance_m": distance_m,
                "bag_transport_raw_cdr_size_bytes": int(
                    binding["bag_transport_raw_cdr_size_bytes"]
                ),
                "live_transport_raw_cdr_size_bytes": int(
                    binding["live_transport_raw_cdr_size_bytes"]
                ),
                "bag_transport_raw_cdr_sha256": str(
                    binding["bag_transport_raw_cdr_sha256"]
                ),
                "live_transport_raw_cdr_sha256": str(
                    binding["live_transport_raw_cdr_sha256"]
                ),
                "allowed_rmw_zero_padding_bytes": int(
                    binding["allowed_rmw_zero_padding_bytes"]
                ),
                "applied_rmw_zero_padding_bytes": int(
                    binding["applied_rmw_zero_padding_bytes"]
                ),
                "match_kind": str(binding["match_kind"]),
                "receive_monotonic_ns": int(
                    binding["receive_monotonic_ns"]
                ),
                "demo_bag_transport_cdr_match": True,
            }
        )
        candidates.append(record)
    if not candidates:
        return None
    selected = min(
        candidates,
        key=lambda record: (
            float(record["camera_target_distance_m"]),
            int(record["id"]),
        ),
    )
    selected["camera_maximum_distance_m"] = maximum_distance_m
    return selected


def summarize_bag_topic_bindings(
    *,
    indexes: Mapping[str, BagTopicMessageIndex],
    observations: Mapping[str, Sequence[Mapping[str, Any]]],
    failures: Sequence[str],
) -> dict[str, Any]:
    """Require exact or uniquely RMW-padded bag transport CDR."""

    topic_records: dict[str, Any] = {}
    all_matched = not failures
    for topic, index in sorted(indexes.items()):
        records = [dict(value) for value in observations.get(topic, ())]
        transport_matched = [
            value
            for value in records
            if value.get("demo_bag_transport_cdr_match") is True
        ]
        topic_passed = (
            bool(records) and len(records) == len(transport_matched)
        )
        if not topic_passed:
            all_matched = False
        topic_records[topic] = {
            "index": index.evidence_record(),
            "received_message_count": len(records),
            "transport_matched_message_count": len(transport_matched),
            "all_received_transport_compatible_cdr_and_stamps_match_demo_bag":
                topic_passed,
            "observations": records,
        }
    failure_list = [str(value) for value in failures]
    if failure_list:
        all_matched = False
    both_topics_observed = (
        len(topic_records) == 2
        and all(
            record["received_message_count"] > 0
            for record in topic_records.values()
        )
    )
    accepted = all_matched and both_topics_observed
    return {
        "accepted": accepted,
        "failures": failure_list,
        "checks": {
            "both_topics_observed": both_topics_observed,
            "all_received_transport_compatible_cdr_and_stamps_match_demo_bag":
                all_matched,
        },
        "topics": topic_records,
    }


def screenshot_trigger_evidence(
    *,
    marker_match: Mapping[str, Any],
    screenshot_requested_monotonic_ns: int,
    screenshot_completed_monotonic_ns: int,
    maximum_delta_s: float,
) -> dict[str, Any]:
    """Bind screenshot completion tightly to the selected live marker."""

    marker_receive_ns = int(marker_match.get("receive_monotonic_ns", -1))
    requested_ns = int(screenshot_requested_monotonic_ns)
    completed_ns = int(screenshot_completed_monotonic_ns)
    if marker_receive_ns <= 0:
        raise ContractError(
            "screenshot trigger marker receive time is invalid"
        )
    if requested_ns < marker_receive_ns or completed_ns < requested_ns:
        raise ContractError("screenshot trigger monotonic ordering is invalid")
    if not math.isfinite(maximum_delta_s) or maximum_delta_s <= 0.0:
        raise ContractError("screenshot maximum delta must be positive")
    delta_s = (completed_ns - marker_receive_ns) / 1_000_000_000.0
    if delta_s > maximum_delta_s:
        raise ContractError(
            "Foxglove screenshot is stale relative to its marker trigger: "
            f"{delta_s:.6f}s > {maximum_delta_s:.6f}s"
        )
    return {
        "accepted": True,
        "marker": dict(marker_match),
        "marker_receive_monotonic_ns": marker_receive_ns,
        "screenshot_requested_monotonic_ns": requested_ns,
        "screenshot_completed_monotonic_ns": completed_ns,
        "marker_to_screenshot_delta_s": delta_s,
        "maximum_delta_s": float(maximum_delta_s),
    }


def _rate_summary(
    receive_times_ns: Sequence[int],
    *,
    minimum_rate_hz: float,
) -> dict[str, Any]:
    count = len(receive_times_ns)
    span_s = 0.0
    observed_rate_hz = 0.0
    if count >= 2:
        span_s = (
            int(receive_times_ns[-1]) - int(receive_times_ns[0])
        ) / 1_000_000_000.0
        if span_s > 0.0:
            observed_rate_hz = (count - 1) / span_s
    passed = (
        count >= 2
        and math.isfinite(observed_rate_hz)
        and observed_rate_hz >= minimum_rate_hz
    )
    return {
        "message_count": count,
        "first_receive_monotonic_ns": (
            int(receive_times_ns[0]) if receive_times_ns else None
        ),
        "last_receive_monotonic_ns": (
            int(receive_times_ns[-1]) if receive_times_ns else None
        ),
        "sample_span_s": span_s,
        "observed_rate_hz": observed_rate_hz,
        "minimum_rate_hz": minimum_rate_hz,
        "passed": passed,
    }


def summarize_ros_observations(
    *,
    domain_id: int,
    capture_node: str,
    bridge_node: str,
    client_count_topic: str,
    expected_client_count: int,
    client_values: Sequence[int],
    clock_topic: str,
    clock_values_ns: Sequence[int],
    requirements: Sequence[TopicRateRequirement],
    receive_times_ns: Mapping[str, Sequence[int]],
    graph: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    marker_topic: str,
    marker_namespace: str,
    marker_label_regex: str,
    marker_match: Mapping[str, Any] | None,
    bag_binding: Mapping[str, Any],
    screenshot_trigger: Mapping[str, Any] | None,
    layout_view: Mapping[str, Any],
    sample_duration_s: float,
) -> dict[str, Any]:
    """Build and evaluate ROS runtime evidence from plain observations."""

    normalized_bridge = _normalize_node_name(bridge_node)
    failures: list[str] = []
    latest_client_count = (
        int(client_values[-1]) if client_values else None
    )
    client_count_passed = (
        latest_client_count == expected_client_count
    )
    if not client_count_passed:
        failures.append(
            f"{client_count_topic} latest value "
            f"{latest_client_count!r} != {expected_client_count}"
        )

    forward_steps = sum(
        1
        for first, second in zip(
            clock_values_ns,
            clock_values_ns[1:],
        )
        if int(second) > int(first)
    )
    backward_steps = sum(
        1
        for first, second in zip(
            clock_values_ns,
            clock_values_ns[1:],
        )
        if int(second) < int(first)
    )
    clock_advanced = len(clock_values_ns) >= 2 and forward_steps > 0
    if not clock_advanced:
        failures.append(f"{clock_topic} did not advance")

    topics: dict[str, Any] = {}
    rates_passed = True
    subscriptions_passed = True
    for requirement in requirements:
        topic_graph = graph.get(requirement.topic, {})
        publishers = list(topic_graph.get("publishers", ()))
        subscribers = list(topic_graph.get("subscribers", ()))
        bridge_subscribers = [
            endpoint
            for endpoint in subscribers
            if _endpoint_full_node_name(endpoint) == normalized_bridge
        ]
        rate = _rate_summary(
            receive_times_ns.get(requirement.topic, ()),
            minimum_rate_hz=requirement.minimum_rate_hz,
        )
        has_bridge_subscription = bool(bridge_subscribers)
        has_publisher = bool(publishers)
        if not rate["passed"] or not has_publisher:
            rates_passed = False
            failures.append(
                f"{requirement.topic} did not meet live-rate contract"
            )
        if not has_bridge_subscription:
            subscriptions_passed = False
            failures.append(
                f"{requirement.topic} has no {normalized_bridge} "
                "subscription"
            )
        topics[requirement.topic] = {
            "rate": rate,
            "publishers": publishers,
            "subscribers": subscribers,
            "bridge_subscription_observed": has_bridge_subscription,
        }

    marker_passed = marker_match is not None
    if not marker_passed:
        failures.append(
            f"{marker_topic} yielded no real {marker_namespace!r} "
            "label matching the required regex"
        )
    bag_binding_passed = (
        bag_binding.get("accepted") is True
        and bag_binding.get("failures") == []
        and all(
            value is True
            for value in bag_binding.get("checks", {}).values()
        )
    )
    if not bag_binding_passed:
        failures.append("live marker topics do not exactly match demo bag")
    screenshot_trigger_passed = (
        isinstance(screenshot_trigger, Mapping)
        and screenshot_trigger.get("accepted") is True
    )
    if not screenshot_trigger_passed:
        failures.append("Foxglove screenshot was not marker-triggered")
    marker_view_passed = (
        marker_passed
        and float(
            marker_match.get("camera_target_distance_m", math.inf)
        )
        <= float(
            layout_view.get("maximum_marker_distance_m", -math.inf)
        )
    )
    if not marker_view_passed:
        failures.append("selected marker is outside the layout camera view")

    checks = {
        "bridge_client_count": client_count_passed,
        "clock_advanced": clock_advanced,
        "required_topic_rates": rates_passed,
        "bridge_subscriptions": subscriptions_passed,
        "real_marker_array_label": marker_passed,
        "live_topics_transport_compatible_cdr_match_demo_bag":
            bag_binding_passed,
        "marker_triggered_screenshot": screenshot_trigger_passed,
        "marker_inside_layout_camera_view": marker_view_passed,
    }
    return {
        "accepted": not failures and all(checks.values()),
        "failures": failures,
        "checks": checks,
        "domain_id": int(domain_id),
        "capture_node": _normalize_node_name(capture_node),
        "bridge_node": normalized_bridge,
        "sample_duration_s": float(sample_duration_s),
        "client_count": {
            "topic": client_count_topic,
            "expected": expected_client_count,
            "values": [int(value) for value in client_values],
            "latest": latest_client_count,
        },
        "clock": {
            "topic": clock_topic,
            "values_ns": [int(value) for value in clock_values_ns],
            "first_ns": (
                int(clock_values_ns[0]) if clock_values_ns else None
            ),
            "last_ns": (
                int(clock_values_ns[-1]) if clock_values_ns else None
            ),
            "minimum_ns": (
                min(int(value) for value in clock_values_ns)
                if clock_values_ns
                else None
            ),
            "maximum_ns": (
                max(int(value) for value in clock_values_ns)
                if clock_values_ns
                else None
            ),
            "forward_steps": forward_steps,
            "backward_steps": backward_steps,
            "advanced": clock_advanced,
        },
        "topics": topics,
        "marker": {
            "topic": marker_topic,
            "namespace": marker_namespace,
            "label_regex": marker_label_regex,
            "match": dict(marker_match) if marker_match else None,
        },
        "demo_bag_topic_binding": deepcopy(dict(bag_binding)),
        "screenshot_trigger": (
            deepcopy(dict(screenshot_trigger))
            if isinstance(screenshot_trigger, Mapping)
            else None
        ),
        "layout_marker_view": deepcopy(dict(layout_view)),
    }


def collect_ros_runtime_evidence(
    *,
    domain_id: int,
    bridge_node: str,
    client_count_topic: str,
    expected_client_count: int,
    clock_topic: str,
    requirements: Sequence[TopicRateRequirement],
    marker_topic: str,
    detection_marker_topic: str,
    marker_namespace: str,
    marker_label_regex: str,
    bag_topic_indexes: Mapping[str, BagTopicMessageIndex],
    layout_view: Mapping[str, Any],
    screenshot_capture: Callable[
        [Mapping[str, Any]],
        tuple[dict[str, Any], bytes, int, int],
    ],
    screenshot_max_delta_s: float,
    graph_timeout_s: float,
    sample_duration_s: float,
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    """Observe bound live ROS messages and trigger one timely screenshot."""

    try:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSHistoryPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
        )
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ContractError(
            f"ROS 2 Python runtime is unavailable: {error}"
        ) from error

    if not requirements:
        raise ContractError("at least one required topic rate is needed")
    expected_bag_topics = {marker_topic, detection_marker_topic}
    if set(bag_topic_indexes) != expected_bag_topics:
        raise ContractError(
            "demo bag topic index set differs: "
            f"{sorted(bag_topic_indexes)} != {sorted(expected_bag_topics)}"
        )
    topics = {
        client_count_topic: UINT32_TYPE,
        clock_topic: CLOCK_TYPE,
        marker_topic: MARKER_ARRAY_TYPE,
        detection_marker_topic: MARKER_ARRAY_TYPE,
    }
    for requirement in requirements:
        topics.setdefault(requirement.topic, None)

    context = Context()
    node = None
    executor = None
    capture_node_name = f"foxglove_gui_evidence_{os.getpid()}"
    receive_times: dict[str, list[int]] = {
        topic: [] for topic in topics
    }
    client_values: list[int] = []
    clock_values: list[int] = []
    marker_matches: list[dict[str, Any]] = []
    bag_observations: dict[str, list[dict[str, Any]]] = {
        topic: [] for topic in bag_topic_indexes
    }
    bag_binding_failures: list[str] = []
    screenshot_trigger: dict[str, Any] | None = None
    captured_foxglove: dict[str, Any] | None = None
    captured_screenshot: bytes | None = None

    try:
        rclpy.init(context=context, domain_id=domain_id)
        node = rclpy.create_node(
            capture_node_name,
            context=context,
            enable_rosout=False,
            start_parameter_services=False,
        )
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        graph_deadline = time.monotonic() + graph_timeout_s
        raw_graph: dict[str, dict[str, Any]] = {}
        while True:
            raw_graph = {}
            graph_failures: list[str] = []
            for topic, expected_type in topics.items():
                publishers = node.get_publishers_info_by_topic(topic)
                subscribers = node.get_subscriptions_info_by_topic(topic)
                raw_graph[topic] = {
                    "publishers": publishers,
                    "subscribers": subscribers,
                }
                publisher_types = {
                    str(endpoint.topic_type) for endpoint in publishers
                }
                if not publishers:
                    graph_failures.append(f"{topic}:no publisher")
                elif len(publisher_types) != 1:
                    graph_failures.append(
                        f"{topic}:publisher types={publisher_types}"
                    )
                elif expected_type is not None and publisher_types != {
                    expected_type
                }:
                    graph_failures.append(
                        f"{topic}:type {publisher_types} != "
                        f"{expected_type}"
                    )
                if any(
                    requirement.topic == topic
                    for requirement in requirements
                ):
                    bridge_found = any(
                        _endpoint_full_node_name(
                            _endpoint_record(endpoint)
                        )
                        == _normalize_node_name(bridge_node)
                        for endpoint in subscribers
                    )
                    if not bridge_found:
                        graph_failures.append(
                            f"{topic}:no bridge subscription"
                        )
            if not graph_failures:
                break
            if time.monotonic() >= graph_deadline:
                raise ContractError(
                    "ROS graph did not become capture-ready: "
                    + "; ".join(graph_failures)
                )
            executor.spin_once(timeout_sec=0.1)

        subscriptions: list[Any] = []

        def callback_for(
            topic: str,
            message_type: Any,
            *,
            raw: bool,
        ) -> Any:
            def callback(received: Any) -> None:
                received_ns = time.monotonic_ns()
                receive_times[topic].append(received_ns)
                if raw:
                    serialized = bytes(received)
                    try:
                        message = deserialize_message(
                            serialized, message_type
                        )
                    except Exception as error:
                        bag_binding_failures.append(
                            f"{topic}:cannot deserialize raw CDR: {error}"
                        )
                        return
                else:
                    message = received
                if topic == client_count_topic:
                    client_values.append(int(message.data))
                elif topic == clock_topic:
                    clock_values.append(
                        int(message.clock.sec) * 1_000_000_000
                        + int(message.clock.nanosec)
                    )
                if topic not in bag_topic_indexes:
                    return
                try:
                    binding = bind_live_marker_array(
                        topic=topic,
                        message=message,
                        serialized=serialized,
                        receive_monotonic_ns=received_ns,
                        index=bag_topic_indexes[topic],
                    )
                    bag_observations[topic].append(binding)
                    if (
                        binding["demo_bag_transport_cdr_match"]
                        is not True
                    ):
                        bag_binding_failures.append(
                            f"{topic}:{binding['stamp_ns']}:"
                            "raw CDR is neither exact bag payload nor "
                            "its unique RMW zero-padded form"
                        )
                        return
                    if topic == marker_topic and not marker_matches:
                        selected = select_strict_state_label_marker(
                            message=message,
                            binding=binding,
                            marker_namespace=marker_namespace,
                            marker_label_regex=marker_label_regex,
                            layout_view=layout_view,
                        )
                        if selected is not None:
                            selected["marker_count_in_array"] = len(
                                message.markers
                            )
                            marker_matches.append(selected)
                except ContractError as error:
                    bag_binding_failures.append(f"{topic}:{error}")

            return callback

        for topic, expected_type in topics.items():
            publishers = raw_graph[topic]["publishers"]
            publisher_types = {
                str(endpoint.topic_type) for endpoint in publishers
            }
            topic_type = expected_type or next(iter(publisher_types))
            try:
                message_type = get_message(topic_type)
            except (AttributeError, ImportError, ValueError) as error:
                raise ContractError(
                    f"cannot load ROS message type {topic_type}: {error}"
                ) from error
            offered_qos = publishers[0].qos_profile
            reliability = offered_qos.reliability
            if reliability not in (
                QoSReliabilityPolicy.RELIABLE,
                QoSReliabilityPolicy.BEST_EFFORT,
            ):
                reliability = QoSReliabilityPolicy.BEST_EFFORT
            durability = offered_qos.durability
            if durability not in (
                QoSDurabilityPolicy.TRANSIENT_LOCAL,
                QoSDurabilityPolicy.VOLATILE,
            ):
                durability = QoSDurabilityPolicy.VOLATILE
            # rosbag2 and foxglove_bridge expose UNKNOWN history/depth in
            # Jazzy's graph API.  That endpoint description is valid for
            # introspection but cannot be passed back into create_subscription.
            # Preserve the offered reliability/durability while selecting a
            # concrete bounded reader history.
            qos = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=max(int(offered_qos.depth), 100),
                reliability=reliability,
                durability=durability,
            )
            subscriptions.append(
                node.create_subscription(
                    message_type,
                    topic,
                    callback_for(
                        topic,
                        message_type,
                        raw=topic in bag_topic_indexes,
                    ),
                    qos,
                    raw=topic in bag_topic_indexes,
                )
            )

        start = time.monotonic()
        deadline = start + sample_duration_s
        while time.monotonic() < deadline:
            executor.spin_once(
                timeout_sec=min(0.1, deadline - time.monotonic()),
            )
            if marker_matches and captured_foxglove is None:
                (
                    captured_foxglove,
                    captured_screenshot,
                    screenshot_requested_ns,
                    screenshot_completed_ns,
                ) = screenshot_capture(marker_matches[0])
                screenshot_trigger = screenshot_trigger_evidence(
                    marker_match=marker_matches[0],
                    screenshot_requested_monotonic_ns=(
                        screenshot_requested_ns
                    ),
                    screenshot_completed_monotonic_ns=(
                        screenshot_completed_ns
                    ),
                    maximum_delta_s=screenshot_max_delta_s,
                )
        elapsed = time.monotonic() - start

        graph: dict[str, Any] = {}
        for topic in topics:
            graph[topic] = {
                "publishers": [
                    _endpoint_record(endpoint)
                    for endpoint in node.get_publishers_info_by_topic(topic)
                ],
                "subscribers": [
                    _endpoint_record(endpoint)
                    for endpoint in node.get_subscriptions_info_by_topic(
                        topic
                    )
                ],
            }
        bag_binding = summarize_bag_topic_bindings(
            indexes=bag_topic_indexes,
            observations=bag_observations,
            failures=bag_binding_failures,
        )
        evidence = summarize_ros_observations(
            domain_id=domain_id,
            capture_node=capture_node_name,
            bridge_node=bridge_node,
            client_count_topic=client_count_topic,
            expected_client_count=expected_client_count,
            client_values=client_values,
            clock_topic=clock_topic,
            clock_values_ns=clock_values,
            requirements=requirements,
            receive_times_ns=receive_times,
            graph=graph,
            marker_topic=marker_topic,
            marker_namespace=marker_namespace,
            marker_label_regex=marker_label_regex,
            marker_match=(
                marker_matches[0] if marker_matches else None
            ),
            bag_binding=bag_binding,
            screenshot_trigger=screenshot_trigger,
            layout_view=layout_view,
            sample_duration_s=elapsed,
        )
        if not evidence["accepted"]:
            raise ContractError(
                "ROS runtime evidence failed: "
                + "; ".join(evidence["failures"])
            )
        if captured_foxglove is None or captured_screenshot is None:
            raise ContractError("marker-triggered screenshot was not captured")
        return evidence, captured_foxglove, captured_screenshot
    finally:
        if executor is not None:
            if node is not None:
                executor.remove_node(node)
            executor.shutdown(timeout_sec=1.0)
        if node is not None:
            node.destroy_node()
        if context.ok():
            rclpy.shutdown(context=context)


def _runtime_document_digest(document: Mapping[str, Any]) -> str:
    unsigned = deepcopy(dict(document))
    unsigned.pop("document_sha256", None)
    return _canonical_json_sha256(unsigned)


def build_runtime_document(
    *,
    bindings: Mapping[str, Any],
    foxglove: Mapping[str, Any],
    ros: Mapping[str, Any],
    screenshot_path: Path,
    screenshot: bytes,
    capture_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a self-hashed accepted runtime document."""

    screenshot_width, screenshot_height = _png_dimensions(screenshot)
    screenshot_identity = {
        "path": str(screenshot_path.resolve()),
        "size_bytes": len(screenshot),
        "sha256": _sha256_bytes(screenshot),
        "width": screenshot_width,
        "height": screenshot_height,
    }
    if (
        foxglove.get("screenshot_capture", {}).get("sha256")
        != screenshot_identity["sha256"]
    ):
        raise ContractError(
            "Foxglove screenshot capture identity changed in memory"
        )
    ros_checks = ros.get("checks")
    if not isinstance(ros_checks, dict):
        raise ContractError("ROS evidence has no checks")
    checks = {
        "layout_report_bag_identity": True,
        "foxglove_page_ready": (
            foxglove.get("ready_state") == "complete"
        ),
        "foxglove_dom_captured": bool(
            foxglove.get("dom", {}).get(
                "document_element_outer_html"
            )
        ),
        "foxglove_canvas_pixels_captured": (
            int(foxglove.get("captured_visible_canvas_count", 0)) > 0
        ),
        "foxglove_screenshot_captured": True,
        **{str(key): bool(value) for key, value in ros_checks.items()},
    }
    if not all(checks.values()) or ros.get("accepted") is not True:
        raise ContractError("cannot build accepted runtime from failed checks")

    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "execution_status": CAPTURE_COMPLETE,
        "capture_completed": True,
        "accepted": True,
        "failures": [],
        "captured_at_utc": _utc_now(),
        "runtime_binding": deepcopy(dict(bindings)),
        "capture_contract": deepcopy(dict(capture_contract)),
        "foxglove": deepcopy(dict(foxglove)),
        "ros": deepcopy(dict(ros)),
        "output_evidence": {
            "screenshot": screenshot_identity,
        },
        "validation": {
            "checks": checks,
            "all_checks_passed": True,
        },
    }
    document["document_sha256"] = _runtime_document_digest(document)
    validate_runtime_document(document, screenshot=screenshot)
    return document


def validate_runtime_document(
    document: Mapping[str, Any],
    *,
    screenshot: bytes | None = None,
) -> None:
    """Fail closed if a runtime document is internally inconsistent."""

    if document.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("runtime schema_version differs")
    if document.get("artifact_kind") != ARTIFACT_KIND:
        raise ContractError("runtime artifact_kind differs")
    if document.get("execution_status") != CAPTURE_COMPLETE:
        raise ContractError("runtime execution_status is not complete")
    if document.get("capture_completed") is not True:
        raise ContractError("runtime capture_completed is not true")
    if document.get("accepted") is not True:
        raise ContractError("runtime evidence is not accepted")
    if document.get("failures") != []:
        raise ContractError("accepted runtime has non-empty failures")

    validation = document.get("validation")
    if not isinstance(validation, dict):
        raise ContractError("runtime validation object is missing")
    checks = validation.get("checks")
    if not isinstance(checks, dict) or not checks:
        raise ContractError("runtime validation checks are missing")
    if (
        validation.get("all_checks_passed") is not True
        or not all(value is True for value in checks.values())
    ):
        raise ContractError("runtime validation checks did not all pass")

    binding = document.get("runtime_binding")
    if not isinstance(binding, dict):
        raise ContractError("runtime_binding is missing")
    layout = binding.get("layout")
    report = binding.get("demo_report")
    bag = binding.get("demo_bag")
    if not all(isinstance(value, dict) for value in (layout, report, bag)):
        raise ContractError("runtime identity bindings are malformed")
    if (
        report["bindings"]["layout_sha256"] != layout["sha256"]
        or report["bindings"]["bag_aggregate_sha256"]
        != bag["aggregate_sha256"]
    ):
        raise ContractError("runtime identity cross-binding differs")
    for digest in (
        layout["sha256"],
        report["sha256"],
        bag["aggregate_sha256"],
    ):
        if not isinstance(digest, str) or HEX_SHA256.fullmatch(
            digest
        ) is None:
            raise ContractError("runtime contains a malformed SHA-256")
    marker_view = layout.get("marker_view")
    if (
        not isinstance(marker_view, dict)
        or marker_view.get("topic_visible") is not True
        or marker_view.get("namespace_visible") is not True
    ):
        raise ContractError("runtime layout marker view binding is missing")

    foxglove = document.get("foxglove")
    if not isinstance(foxglove, dict):
        raise ContractError("runtime Foxglove evidence is missing")
    if foxglove.get("ready_state") != "complete":
        raise ContractError("runtime Foxglove document is not complete")
    if int(foxglove.get("captured_visible_canvas_count", 0)) <= 0:
        raise ContractError("runtime has no captured visible canvas")
    dom = foxglove.get("dom")
    if not isinstance(dom, dict):
        raise ContractError("runtime DOM evidence is missing")
    body_text = dom.get("body_inner_text")
    outer_html = dom.get("document_element_outer_html")
    if not isinstance(body_text, str) or not isinstance(outer_html, str):
        raise ContractError("runtime DOM strings are missing")
    if dom.get("body_inner_text_sha256") != _sha256_bytes(
        body_text.encode("utf-8")
    ):
        raise ContractError("runtime body text SHA-256 differs")
    if dom.get(
        "document_element_outer_html_sha256"
    ) != _sha256_bytes(outer_html.encode("utf-8")):
        raise ContractError("runtime outer HTML SHA-256 differs")

    ros = document.get("ros")
    if not isinstance(ros, dict) or ros.get("accepted") is not True:
        raise ContractError("runtime ROS evidence is not accepted")
    if ros.get("failures") != []:
        raise ContractError("accepted ROS evidence has failures")
    if ros.get("clock", {}).get("advanced") is not True:
        raise ContractError("runtime clock did not advance")
    if ros.get("marker", {}).get("match") is None:
        raise ContractError("runtime has no real MarkerArray label")
    marker_match = ros["marker"]["match"]
    marker_position = marker_match.get("position", {})
    if (
        marker_match.get("action") != 0
        or marker_match.get("type") != 9
        or marker_match.get("frame_id") != "map"
        or int(marker_match.get("stamp_ns", -1)) <= 0
        or marker_match.get("demo_bag_transport_cdr_match") is not True
        or not all(
            math.isfinite(float(marker_position.get(axis, math.nan)))
            for axis in ("x", "y", "z")
        )
        or float(
            marker_match.get("camera_target_distance_m", math.inf)
        )
        > float(marker_view.get("maximum_marker_distance_m", -math.inf))
    ):
        raise ContractError("runtime strict state-label marker differs")
    for topic in ros.get("topics", {}).values():
        if (
            topic.get("rate", {}).get("passed") is not True
            or topic.get("bridge_subscription_observed") is not True
        ):
            raise ContractError(
                "runtime topic rate/subscription evidence differs"
            )
    bag_binding = ros.get("demo_bag_topic_binding")
    if (
        not isinstance(bag_binding, dict)
        or bag_binding.get("accepted") is not True
        or bag_binding.get("failures") != []
        or not all(
            value is True
            for value in bag_binding.get("checks", {}).values()
        )
        or len(bag_binding.get("topics", {})) != 2
    ):
        raise ContractError("runtime live demo-bag topic binding differs")
    for topic_name, topic_binding in bag_binding["topics"].items():
        if (
            topic_binding.get(
                "all_received_transport_compatible_cdr_and_stamps_match_demo_bag"
            )
            is not True
            or int(topic_binding.get("received_message_count", 0)) <= 0
            or topic_binding.get("received_message_count")
            != topic_binding.get("transport_matched_message_count")
        ):
            raise ContractError(
                f"runtime demo-bag binding differs for {topic_name}"
            )
    marker_topic = str(ros["marker"].get("topic", ""))
    marker_topic_binding = bag_binding["topics"].get(marker_topic)
    if not isinstance(marker_topic_binding, dict) or not any(
        observation.get("demo_bag_transport_cdr_match") is True
        and observation.get("stamp_ns") == marker_match.get("stamp_ns")
        and observation.get("match_kind")
        == marker_match.get("match_kind")
        and observation.get("live_transport_raw_cdr_sha256")
        == marker_match.get("live_transport_raw_cdr_sha256")
        and observation.get("bag_transport_raw_cdr_sha256")
        == marker_match.get("bag_transport_raw_cdr_sha256")
        for observation in marker_topic_binding.get("observations", ())
    ):
        raise ContractError(
            "runtime selected marker is not in bag observations"
        )

    trigger = ros.get("screenshot_trigger")
    screenshot_capture = foxglove.get("screenshot_capture")
    if (
        not isinstance(trigger, dict)
        or trigger.get("accepted") is not True
        or not isinstance(screenshot_capture, dict)
        or trigger.get("marker") != marker_match
        or trigger.get("screenshot_requested_monotonic_ns")
        != screenshot_capture.get("requested_monotonic_ns")
        or trigger.get("screenshot_completed_monotonic_ns")
        != screenshot_capture.get("completed_monotonic_ns")
        or float(trigger.get("marker_to_screenshot_delta_s", math.inf))
        > float(trigger.get("maximum_delta_s", -math.inf))
    ):
        raise ContractError(
            "runtime marker-triggered screenshot binding differs"
        )
    capture_contract = document.get("capture_contract")
    if (
        not isinstance(capture_contract, dict)
        or capture_contract.get("marker_topic") != marker_topic
        or capture_contract.get("detection_marker_topic")
        not in bag_binding["topics"]
        or float(
            capture_contract.get("screenshot_max_delta_s", math.nan)
        )
        != float(trigger.get("maximum_delta_s", math.nan))
        or float(
            capture_contract.get(
                "marker_camera_max_distance_m", math.nan
            )
        )
        != float(marker_view.get("maximum_marker_distance_m", math.nan))
    ):
        raise ContractError("runtime capture contract cross-binding differs")

    output = document.get("output_evidence")
    if not isinstance(output, dict):
        raise ContractError("runtime output_evidence is missing")
    screenshot_identity = output.get("screenshot")
    if not isinstance(screenshot_identity, dict):
        raise ContractError("runtime screenshot identity is missing")
    if screenshot is not None:
        width, height = _png_dimensions(screenshot)
        if (
            screenshot_identity.get("sha256")
            != _sha256_bytes(screenshot)
            or screenshot_identity.get("size_bytes") != len(screenshot)
            or screenshot_identity.get("width") != width
            or screenshot_identity.get("height") != height
        ):
            raise ContractError("runtime screenshot identity differs")

    expected_digest = _runtime_document_digest(document)
    if document.get("document_sha256") != expected_digest:
        raise ContractError("runtime document self SHA-256 differs")


def _ensure_new_outputs(*paths: Path) -> None:
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ContractError("runtime JSON and screenshot paths must differ")
    for path in resolved:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite output: {path}")


def write_runtime_outputs_atomic(
    *,
    runtime_path: Path,
    screenshot_path: Path,
    document: Mapping[str, Any],
    screenshot: bytes,
) -> None:
    """Write a new PNG/JSON pair without overwriting existing evidence."""

    _ensure_new_outputs(runtime_path, screenshot_path)
    validate_runtime_document(document, screenshot=screenshot)
    runtime_path = runtime_path.resolve()
    screenshot_path = screenshot_path.resolve()
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    screenshot_temporary: Path | None = None
    runtime_temporary: Path | None = None
    screenshot_committed = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{screenshot_path.name}.",
            suffix=".tmp",
            dir=screenshot_path.parent,
            delete=False,
        ) as stream:
            stream.write(screenshot)
            stream.flush()
            os.fsync(stream.fileno())
            screenshot_temporary = Path(stream.name)
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix=f".{runtime_path.name}.",
            suffix=".tmp",
            dir=runtime_path.parent,
            encoding="utf-8",
            delete=False,
        ) as stream:
            stream.write(
                json.dumps(document, indent=2, sort_keys=True) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
            runtime_temporary = Path(stream.name)
        _ensure_new_outputs(runtime_path, screenshot_path)
        os.replace(screenshot_temporary, screenshot_path)
        screenshot_temporary = None
        screenshot_committed = True
        os.replace(runtime_temporary, runtime_path)
        runtime_temporary = None
    except Exception:
        if screenshot_temporary is not None:
            screenshot_temporary.unlink(missing_ok=True)
        if runtime_temporary is not None:
            runtime_temporary.unlink(missing_ok=True)
        if screenshot_committed and not runtime_path.exists():
            screenshot_path.unlink(missing_ok=True)
        raise


def parse_topic_rate(value: str) -> TopicRateRequirement:
    try:
        topic, rate_text = value.rsplit("=", 1)
        rate = float(rate_text)
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(
            "topic rate must be TOPIC=MINIMUM_HZ"
        ) from error
    topic = topic.strip()
    if not topic.startswith("/") or topic == "/":
        raise argparse.ArgumentTypeError(
            "required topic must be an absolute ROS topic"
        )
    if not math.isfinite(rate) or rate <= 0.0:
        raise argparse.ArgumentTypeError(
            "minimum topic rate must be finite and positive"
        )
    return TopicRateRequirement(topic=topic, minimum_rate_hz=rate)


def _requirements(
    requested: Sequence[TopicRateRequirement],
    *,
    marker_topic: str,
    marker_minimum_rate_hz: float,
    detection_marker_topic: str | None = None,
    detection_marker_minimum_rate_hz: float | None = None,
) -> tuple[TopicRateRequirement, ...]:
    by_topic: dict[str, TopicRateRequirement] = {}
    for requirement in requested:
        if requirement.topic in by_topic:
            raise ContractError(
                f"duplicate required topic rate: {requirement.topic}"
            )
        by_topic[requirement.topic] = requirement
    if marker_topic not in by_topic:
        by_topic[marker_topic] = TopicRateRequirement(
            topic=marker_topic,
            minimum_rate_hz=marker_minimum_rate_hz,
        )
    if detection_marker_topic is not None:
        if detection_marker_topic == marker_topic:
            raise ContractError(
                "state and detection marker topics must differ"
            )
        if detection_marker_topic not in by_topic:
            if detection_marker_minimum_rate_hz is None:
                raise ContractError(
                    "detection marker minimum rate is missing"
                )
            by_topic[detection_marker_topic] = TopicRateRequirement(
                topic=detection_marker_topic,
                minimum_rate_hz=detection_marker_minimum_rate_hz,
            )
    return tuple(by_topic[topic] for topic in sorted(by_topic))


def capture_runtime_evidence(
    arguments: argparse.Namespace,
) -> tuple[dict[str, Any], bytes]:
    """Orchestrate read-only capture against external GUI/ROS runtimes."""

    bindings = validate_runtime_bindings(
        layout_path=arguments.layout,
        demo_report_path=arguments.demo_report,
        demo_bag_path=arguments.demo_bag,
    )
    layout_view = validate_layout_marker_view(
        layout_path=arguments.layout,
        marker_topic=arguments.marker_topic,
        marker_namespace=arguments.marker_namespace,
        maximum_distance_m=arguments.marker_camera_max_distance_m,
    )
    bindings["layout"]["marker_view"] = deepcopy(layout_view)
    bag_topic_indexes = build_demo_bag_marker_indexes(
        arguments.demo_bag,
        topics=(
            arguments.marker_topic,
            arguments.detection_marker_topic,
        ),
    )
    requirements = _requirements(
        arguments.required_topic_rate,
        marker_topic=arguments.marker_topic,
        marker_minimum_rate_hz=arguments.marker_minimum_rate_hz,
        detection_marker_topic=arguments.detection_marker_topic,
        detection_marker_minimum_rate_hz=(
            arguments.detection_marker_minimum_rate_hz
        ),
    )
    url_substrings = tuple(
        DEFAULT_PAGE_URL_SUBSTRINGS
    ) + tuple(arguments.page_url_contains)
    required_dom_text = tuple(
        DEFAULT_REQUIRED_DOM_TEXT
    ) + tuple(arguments.required_dom_text)
    targets = discover_cdp_targets(
        arguments.cdp_host,
        arguments.cdp_port,
        timeout_s=arguments.cdp_timeout,
    )
    target = choose_cdp_page_target(
        targets,
        url_substrings=url_substrings,
        target_id=arguments.target_id,
    )
    with CdpClient.connect(
        str(target["webSocketDebuggerUrl"]),
        timeout_s=arguments.cdp_timeout,
    ) as client:
        client.call("Page.enable")
        client.call("Runtime.enable")
        wait_for_page_snapshot(
            client,
            url_substrings=url_substrings,
            title_substring=arguments.title_contains,
            required_dom_text=required_dom_text,
            minimum_canvas_count=arguments.minimum_canvas_count,
            timeout_s=arguments.page_timeout,
        )

        def capture_from_marker(
            _: Mapping[str, Any],
        ) -> tuple[dict[str, Any], bytes, int, int]:
            if arguments.screenshot_settle_s > 0.0:
                time.sleep(arguments.screenshot_settle_s)
            return capture_foxglove_page(
                client,
                target=target,
                cdp_host=arguments.cdp_host,
                cdp_port=arguments.cdp_port,
                url_substrings=url_substrings,
                title_substring=arguments.title_contains,
                required_dom_text=required_dom_text,
                minimum_canvas_count=arguments.minimum_canvas_count,
                page_timeout_s=arguments.page_timeout,
            )

        ros, foxglove, screenshot = collect_ros_runtime_evidence(
            domain_id=arguments.ros_domain_id,
            bridge_node=arguments.bridge_node,
            client_count_topic=arguments.client_count_topic,
            expected_client_count=arguments.expected_client_count,
            clock_topic=arguments.clock_topic,
            requirements=requirements,
            marker_topic=arguments.marker_topic,
            detection_marker_topic=arguments.detection_marker_topic,
            marker_namespace=arguments.marker_namespace,
            marker_label_regex=arguments.marker_label_regex,
            bag_topic_indexes=bag_topic_indexes,
            layout_view=layout_view,
            screenshot_capture=capture_from_marker,
            screenshot_max_delta_s=arguments.screenshot_max_delta_s,
            graph_timeout_s=arguments.graph_timeout,
            sample_duration_s=arguments.sample_duration,
        )

    final_bindings = validate_runtime_bindings(
        layout_path=arguments.layout,
        demo_report_path=arguments.demo_report,
        demo_bag_path=arguments.demo_bag,
    )
    final_bindings["layout"]["marker_view"] = (
        validate_layout_marker_view(
            layout_path=arguments.layout,
            marker_topic=arguments.marker_topic,
            marker_namespace=arguments.marker_namespace,
            maximum_distance_m=arguments.marker_camera_max_distance_m,
        )
    )
    if _canonical_json_sha256(final_bindings) != _canonical_json_sha256(
        bindings
    ):
        raise ContractError(
            "layout/report/bag identity changed during GUI capture"
        )

    contract = {
        "ros_domain_id": arguments.ros_domain_id,
        "bridge_node": _normalize_node_name(arguments.bridge_node),
        "expected_client_count": arguments.expected_client_count,
        "clock_topic": arguments.clock_topic,
        "required_topic_rates": [
            {
                "topic": requirement.topic,
                "minimum_rate_hz": requirement.minimum_rate_hz,
            }
            for requirement in requirements
        ],
        "marker_topic": arguments.marker_topic,
        "detection_marker_topic": arguments.detection_marker_topic,
        "marker_namespace": arguments.marker_namespace,
        "marker_label_regex": arguments.marker_label_regex,
        "marker_camera_max_distance_m":
            arguments.marker_camera_max_distance_m,
        "screenshot_max_delta_s": arguments.screenshot_max_delta_s,
        "screenshot_settle_s": arguments.screenshot_settle_s,
        "demo_bag_marker_indexes": {
            topic: index.evidence_record()
            for topic, index in sorted(bag_topic_indexes.items())
        },
        "page_url_substrings": list(url_substrings),
        "title_substring": arguments.title_contains,
        "required_dom_text": list(required_dom_text),
        "minimum_canvas_count": arguments.minimum_canvas_count,
        "process_control": "FORBIDDEN_EXTERNAL_RUNTIME_ONLY",
    }
    document = build_runtime_document(
        bindings=bindings,
        foxglove=foxglove,
        ros=ros,
        screenshot_path=arguments.output_screenshot,
        screenshot=screenshot,
        capture_contract=contract,
    )
    return document, screenshot


def _default_ros_domain_id() -> int:
    raw = os.environ.get("ROS_DOMAIN_ID", "0")
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError(
            f"ROS_DOMAIN_ID is not an integer: {raw!r}"
        ) from error
    if value < 0 or value > 232:
        raise RuntimeError(f"ROS_DOMAIN_ID is out of range: {value}")
    return value


def argument_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout",
        type=Path,
        default=(
            repository
            / "config/foxglove/laguna_lidar_detection_abc.json"
        ),
    )
    parser.add_argument("--demo-report", type=Path, required=True)
    parser.add_argument("--demo-bag", type=Path, required=True)
    parser.add_argument("--output-runtime", type=Path, required=True)
    parser.add_argument("--output-screenshot", type=Path, required=True)
    parser.add_argument("--cdp-host", default=DEFAULT_CDP_HOST)
    parser.add_argument("--cdp-port", type=int, default=DEFAULT_CDP_PORT)
    parser.add_argument("--target-id")
    parser.add_argument(
        "--page-url-contains",
        action="append",
        default=[],
        help="Additional required renderer URL substring; repeatable",
    )
    parser.add_argument(
        "--title-contains",
        default="Foxglove",
    )
    parser.add_argument(
        "--required-dom-text",
        action="append",
        default=[],
        help="Additional required document.body.innerText value; repeatable",
    )
    parser.add_argument("--minimum-canvas-count", type=int, default=1)
    parser.add_argument("--cdp-timeout", type=float, default=10.0)
    parser.add_argument("--page-timeout", type=float, default=30.0)
    parser.add_argument(
        "--ros-domain-id",
        type=int,
        default=_default_ros_domain_id(),
    )
    parser.add_argument("--bridge-node", default=DEFAULT_BRIDGE_NODE)
    parser.add_argument(
        "--client-count-topic",
        default=DEFAULT_CLIENT_COUNT_TOPIC,
    )
    parser.add_argument("--expected-client-count", type=int, default=1)
    parser.add_argument("--clock-topic", default=DEFAULT_CLOCK_TOPIC)
    parser.add_argument(
        "--required-topic-rate",
        action="append",
        type=parse_topic_rate,
        default=[],
        help="Required live bridge subscription as TOPIC=MINIMUM_HZ",
    )
    parser.add_argument(
        "--marker-topic",
        default=DEFAULT_MARKER_TOPIC,
    )
    parser.add_argument(
        "--marker-minimum-rate-hz",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--detection-marker-topic",
        default=DEFAULT_DETECTION_MARKER_TOPIC,
    )
    parser.add_argument(
        "--detection-marker-minimum-rate-hz",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--marker-namespace",
        default=DEFAULT_MARKER_NAMESPACE,
    )
    parser.add_argument(
        "--marker-label-regex",
        default=DEFAULT_MARKER_LABEL_REGEX,
    )
    parser.add_argument(
        "--marker-camera-max-distance-m",
        type=float,
        default=DEFAULT_MARKER_CAMERA_MAX_DISTANCE_M,
    )
    parser.add_argument(
        "--screenshot-max-delta-s",
        type=float,
        default=DEFAULT_SCREENSHOT_MAX_DELTA_S,
    )
    parser.add_argument(
        "--screenshot-settle-s",
        type=float,
        default=DEFAULT_SCREENSHOT_SETTLE_S,
    )
    parser.add_argument("--graph-timeout", type=float, default=20.0)
    parser.add_argument("--sample-duration", type=float, default=5.0)
    return parser


def _validate_arguments(arguments: argparse.Namespace) -> None:
    if not 1 <= arguments.cdp_port <= 65535:
        raise ContractError("CDP port is out of range")
    if not 0 <= arguments.ros_domain_id <= 232:
        raise ContractError("ROS domain ID is out of range")
    if arguments.expected_client_count < 1:
        raise ContractError("expected client count must be positive")
    if arguments.minimum_canvas_count < 1:
        raise ContractError("minimum canvas count must be positive")
    for name in (
        "cdp_timeout",
        "page_timeout",
        "graph_timeout",
        "sample_duration",
        "marker_minimum_rate_hz",
        "detection_marker_minimum_rate_hz",
        "marker_camera_max_distance_m",
        "screenshot_max_delta_s",
    ):
        value = float(getattr(arguments, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ContractError(f"{name} must be finite and positive")
    if (
        not math.isfinite(arguments.screenshot_settle_s)
        or arguments.screenshot_settle_s < 0.0
        or arguments.screenshot_settle_s
        >= arguments.screenshot_max_delta_s
    ):
        raise ContractError(
            "screenshot_settle_s must be finite, non-negative, and less "
            "than screenshot_max_delta_s"
        )
    try:
        marker_pattern = re.compile(arguments.marker_label_regex)
    except re.error as error:
        raise ContractError(
            f"marker label regex is invalid: {error}"
        ) from error
    if (
        marker_pattern.fullmatch("TENTATIVE speed=pending") is not None
        or marker_pattern.fullmatch(
            "CONFIRMED E0:ID1 speed=1.0 m/s course=1.0 deg"
        )
        is None
    ):
        raise ContractError(
            "marker label regex must reject pending speed and accept the "
            "initialized speed/course label contract"
        )
    for topic in (
        arguments.client_count_topic,
        arguments.clock_topic,
        arguments.marker_topic,
        arguments.detection_marker_topic,
    ):
        if not topic.startswith("/") or topic == "/":
            raise ContractError(
                f"ROS topic must be absolute and non-root: {topic!r}"
            )
    if len(
        {
            arguments.client_count_topic,
            arguments.clock_topic,
            arguments.marker_topic,
            arguments.detection_marker_topic,
        }
    ) != 4:
        raise ContractError(
            "client-count, clock, state-marker, and detection-marker "
            "topics must be distinct"
        )
    _ensure_new_outputs(
        arguments.output_runtime,
        arguments.output_screenshot,
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = argument_parser().parse_args(argv)
        _validate_arguments(arguments)
        document, screenshot = capture_runtime_evidence(arguments)
        write_runtime_outputs_atomic(
            runtime_path=arguments.output_runtime,
            screenshot_path=arguments.output_screenshot,
            document=document,
            screenshot=screenshot,
        )
    except (
        ContractError,
        FileExistsError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        print(f"Foxglove GUI evidence capture failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "accepted": True,
                "runtime": str(arguments.output_runtime.resolve()),
                "screenshot": str(
                    arguments.output_screenshot.resolve()
                ),
                "document_sha256": document["document_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
