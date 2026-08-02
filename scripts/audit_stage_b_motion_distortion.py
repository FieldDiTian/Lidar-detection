#!/usr/bin/env python3
"""Audit target-motion residuals on the formal deskewed Laguna Stage-B scans.

The paper leaves motion distortion uncorrected because it assumes a small
relative vehicle speed. Laguna Stage A is different: it deskews EGO motion
and currently publishes every three-LiDAR set at the global maximum capture
instant under the ``scan_end`` contract. The physical interval still uses the
global minimum/maximum of all finite adapter-emitted ray timestamps before
return filtering. This audit binds those exact bounds from raw-observability
instead of reconstructing a nominal interval from one median scan duration.
The former ``deskew_midpoint`` contract remains an explicit legacy mode.

For every evaluator ``S_ref`` stamp, the script interpolates raw Laguna EGO
and target poses at the bound minimum and maximum capture instants.  It keeps
three quantities deliberately separate:

* map-frame relative translational velocity of the target and EGO CGs;
* target-CG map displacement, labelled as the target-motion residual proxy
  left after EGO-only deskew;
* target-CG displacement in moving EGO ``base_link`` coordinates, labelled
  only as a pre-deskew counterfactual.

Non-``S_ref`` frames remain in the evidence for exact semantic-stamp binding,
but have no capture interval, interpolation, or motion sample.  The target
pose is the transponder-derived ``SOURCE_TRANSPONDER,id=10`` race-stack proxy,
not independent perception ground truth.  No numerical paper threshold is
invented and no result is an automatic Stage-B acceptance gate.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from evaluate_stage_a_opponent_proxy import (
    EGO_ODOM_TOPIC,
    SOURCE_TRANSPONDER,
    TARGET_TOPIC,
    Pose2,
    PoseSample,
    read_truth_samples,
    wrap_angle,
)
from build_stage_b_result_manifest import load_canonical_result_binding


DEFAULT_TARGET_ID = 10
DEFAULT_TARGET_MAX_SIDE_GAP_S = 0.25
DEFAULT_EGO_MAX_SIDE_GAP_S = 0.020
DEFAULT_EGO_REAR_TO_CG_X_M = 1.248
DEFAULT_WINDOW_GAP_S = 0.20
DEFAULT_COMPLETE_SCAN_MINIMUM_SPAN_S = 0.095
SCAN_END_TEMPORAL_CONTRACT = "scan_end"
LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT = "deskew_midpoint"
TEMPORAL_CONTRACTS = (
    SCAN_END_TEMPORAL_CONTRACT,
    LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT,
)
FINITE_EMITTED_RAY_INTERVAL_SOURCE = (
    "ALL_FINITE_EMITTED_RAY_TIMESTAMPS_BEFORE_RETURN_FILTERING"
)


@dataclass(frozen=True)
class ScanWindow:
    """One contiguous sequence of Stage-B scan header stamps."""

    index: int
    stamps_ns: tuple[int, ...]

    @property
    def start_ns(self) -> int:
        return self.stamps_ns[0]

    @property
    def end_ns(self) -> int:
        return self.stamps_ns[-1]


@dataclass(frozen=True)
class ScanCaptureInterval:
    """Raw-observability capture bounds for one evaluator ``S_ref`` scan."""

    semantic_stamp_ns: int
    minimum_capture_stamp_ns: int
    maximum_capture_stamp_ns: int
    sensors: tuple[str, ...]
    temporal_contract: str = LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT

    @property
    def duration_ns(self) -> int:
        return self.maximum_capture_stamp_ns - self.minimum_capture_stamp_ns

    @property
    def midpoint_ns(self) -> int:
        return self.minimum_capture_stamp_ns + self.duration_ns // 2

    @property
    def expected_semantic_stamp_ns(self) -> int:
        if self.temporal_contract == SCAN_END_TEMPORAL_CONTRACT:
            return self.maximum_capture_stamp_ns
        if (
            self.temporal_contract
            == LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT
        ):
            return self.midpoint_ns
        if self.temporal_contract == "fixed_duration_unit_helper":
            return self.semantic_stamp_ns
        raise ValueError(
            f"unsupported capture temporal contract "
            f"{self.temporal_contract!r}"
        )


@dataclass(frozen=True)
class PoseInterpolation:
    """One bracketed pose query with explicit side gaps."""

    pose: Pose2 | None
    before_gap_s: float | None
    after_gap_s: float | None
    reason: str | None


class PoseSeries:
    """Sorted, de-duplicated pose samples with O(log n) interpolation."""

    def __init__(self, samples: Sequence[PoseSample]) -> None:
        by_stamp = {int(sample.stamp_ns): sample for sample in samples}
        self.samples = tuple(by_stamp[stamp] for stamp in sorted(by_stamp))
        self.stamps = tuple(sample.stamp_ns for sample in self.samples)

    def interpolate(
        self, stamp_ns: int, maximum_side_gap_s: float
    ) -> PoseInterpolation:
        """Interpolate XY/shortest-yaw and gate each bracket side."""

        if maximum_side_gap_s <= 0.0:
            raise ValueError("maximum_side_gap_s must be positive")
        if not self.samples:
            return PoseInterpolation(None, None, None, "no_samples")

        index = bisect.bisect_left(self.stamps, int(stamp_ns))
        if (
            index < len(self.samples)
            and self.samples[index].stamp_ns == stamp_ns
        ):
            return PoseInterpolation(
                self.samples[index].pose, 0.0, 0.0, None
            )
        if index == 0:
            after_gap_s = (
                self.samples[0].stamp_ns - int(stamp_ns)
            ) / 1.0e9
            return PoseInterpolation(
                None, None, after_gap_s, "unbracketed_before"
            )
        if index == len(self.samples):
            before_gap_s = (
                int(stamp_ns) - self.samples[-1].stamp_ns
            ) / 1.0e9
            return PoseInterpolation(
                None, before_gap_s, None, "unbracketed_after"
            )

        before = self.samples[index - 1]
        after = self.samples[index]
        bracket_ns = after.stamp_ns - before.stamp_ns
        if bracket_ns <= 0:
            return PoseInterpolation(
                None, None, None, "non_positive_bracket"
            )
        before_gap_s = (int(stamp_ns) - before.stamp_ns) / 1.0e9
        after_gap_s = (after.stamp_ns - int(stamp_ns)) / 1.0e9
        if (
            before_gap_s > maximum_side_gap_s
            or after_gap_s > maximum_side_gap_s
        ):
            return PoseInterpolation(
                None, before_gap_s, after_gap_s, "side_gap"
            )

        fraction = (int(stamp_ns) - before.stamp_ns) / bracket_ns
        yaw_delta = wrap_angle(after.pose.yaw - before.pose.yaw)
        return PoseInterpolation(
            Pose2(
                x=before.pose.x
                + fraction * (after.pose.x - before.pose.x),
                y=before.pose.y
                + fraction * (after.pose.y - before.pose.y),
                yaw=wrap_angle(before.pose.yaw + fraction * yaw_delta),
            ),
            before_gap_s,
            after_gap_s,
            None,
        )


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile."""

    if not values:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    """JSON-ready distribution with the requested median/p95/maximum."""

    finite = [float(value) for value in values if math.isfinite(value)]
    if not finite:
        return {
            "n": 0,
            "minimum": None,
            "median": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }
    return {
        "n": len(finite),
        "minimum": min(finite),
        "median": percentile(finite, 0.50),
        "p95": percentile(finite, 0.95),
        "maximum": max(finite),
        "mean": statistics.fmean(finite),
    }


def split_scan_windows(
    stamps_ns: Sequence[int], maximum_contiguous_gap_s: float
) -> list[ScanWindow]:
    """Split unique sorted stamps; never bridge replay-window gaps."""

    if maximum_contiguous_gap_s <= 0.0:
        raise ValueError("maximum_contiguous_gap_s must be positive")
    ordered = sorted({int(stamp) for stamp in stamps_ns})
    if not ordered:
        return []
    threshold_ns = int(round(maximum_contiguous_gap_s * 1.0e9))
    groups: list[list[int]] = [[ordered[0]]]
    for stamp in ordered[1:]:
        if stamp - groups[-1][-1] > threshold_ns:
            groups.append([stamp])
        else:
            groups[-1].append(stamp)
    return [
        ScanWindow(index=index, stamps_ns=tuple(group))
        for index, group in enumerate(groups)
    ]


def scan_period_report(
    windows: Sequence[ScanWindow],
    capture_intervals: (
        Mapping[int, ScanCaptureInterval | None] | int
    ),
) -> dict[str, Any]:
    """Summarize header periods and bound ``S_ref`` capture intervals."""

    if isinstance(capture_intervals, int):
        if capture_intervals <= 0:
            raise ValueError("fixed scan duration must be positive")
        interval_by_stamp: Mapping[
            int, ScanCaptureInterval | None
        ] = {
            stamp: ScanCaptureInterval(
                semantic_stamp_ns=stamp,
                minimum_capture_stamp_ns=stamp,
                maximum_capture_stamp_ns=stamp + capture_intervals,
                sensors=(),
            )
            for window in windows
            for stamp in window.stamps_ns
        }
    else:
        interval_by_stamp = capture_intervals

    within_periods_s: list[float] = []
    discontinuities_s: list[float] = []
    window_reports: list[dict[str, Any]] = []
    previous_end_ns: int | None = None
    for window in windows:
        deltas = [
            (second - first) / 1.0e9
            for first, second in zip(
                window.stamps_ns[:-1], window.stamps_ns[1:]
            )
        ]
        within_periods_s.extend(deltas)
        if previous_end_ns is not None:
            discontinuities_s.append(
                (window.start_ns - previous_end_ns) / 1.0e9
            )
        previous_end_ns = window.end_ns
        intervals = [
            interval_by_stamp[stamp]
            for stamp in window.stamps_ns
            if interval_by_stamp.get(stamp) is not None
        ]
        bound_intervals = [
            interval
            for interval in intervals
            if interval is not None
        ]
        window_reports.append(
            {
                "index": window.index,
                "scan_count": len(window.stamps_ns),
                "S_ref_scan_count": len(bound_intervals),
                "first_semantic_stamp_ns": window.start_ns,
                "last_semantic_stamp_ns": window.end_ns,
                "first_S_ref_minimum_capture_stamp_ns": (
                    min(
                        interval.minimum_capture_stamp_ns
                        for interval in bound_intervals
                    )
                    if bound_intervals
                    else None
                ),
                "last_S_ref_maximum_capture_stamp_ns": (
                    max(
                        interval.maximum_capture_stamp_ns
                        for interval in bound_intervals
                    )
                    if bound_intervals
                    else None
                ),
                "header_span_s": (
                    window.end_ns - window.start_ns
                )
                / 1.0e9,
                "within_window_period_s": distribution(deltas),
                "S_ref_capture_span_s": distribution(
                    interval.duration_ns / 1.0e9
                    for interval in bound_intervals
                ),
            }
        )
    return {
        "window_count": len(windows),
        "windows": window_reports,
        "within_window_header_period_s": distribution(within_periods_s),
        "inter_window_discontinuity_s": {
            **distribution(discontinuities_s),
            "values": discontinuities_s,
        },
    }


def measured_scan_span(
    assumption_audit: dict[str, Any],
    minimum_complete_span_s: float,
) -> dict[str, Any]:
    """Derive the Laguna scan span from decoded per-point timestamps."""

    if minimum_complete_span_s <= 0.0:
        raise ValueError("minimum_complete_span_s must be positive")
    samples_by_topic = assumption_audit.get("bag", {}).get("samples")
    if not isinstance(samples_by_topic, dict):
        raise ValueError("assumption audit has no bag.samples object")

    complete: list[float] = []
    partial: list[float] = []
    topic_reports: dict[str, Any] = {}
    for topic, samples in sorted(samples_by_topic.items()):
        topic_complete: list[float] = []
        topic_partial: list[float] = []
        for sample in samples:
            span = float(sample["point_time_span_s"])
            if not math.isfinite(span) or span < 0.0:
                raise ValueError(f"{topic} contains an invalid point span")
            if span >= minimum_complete_span_s:
                complete.append(span)
                topic_complete.append(span)
            else:
                partial.append(span)
                topic_partial.append(span)
        topic_reports[str(topic)] = {
            "complete": distribution(topic_complete),
            "partial": distribution(topic_partial),
        }
    if not complete:
        raise ValueError("assumption audit has no complete decoded scans")

    selected_s = float(statistics.median(complete))
    return {
        "selected_scan_acquisition_span_s": selected_s,
        "selected_scan_acquisition_span_ns": int(
            round(selected_s * 1.0e9)
        ),
        "selection": (
            "median point_time_span_s of audited decoded samples with "
            f"span >= {minimum_complete_span_s:.9f} s"
        ),
        "complete_sample_minimum_span_s": minimum_complete_span_s,
        "complete_samples": distribution(complete),
        "excluded_partial_samples": distribution(partial),
        "topics": topic_reports,
    }


def load_stage_b_scan_stamps(
    evaluation_path: Path,
) -> tuple[list[int], set[int], dict[str, Any], dict[str, Any]]:
    """Read every S_all stamp from a Stage-B evaluation JSON."""

    report = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Stage-B evaluation root must be an object")
    frames = report.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Stage-B evaluation has no frames")
    stamps: list[int] = []
    reference_stamps: set[int] = set()
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"evaluation frame {index} is not an object")
        if frame.get("all_scan") is not True:
            raise ValueError(f"frame {index} is not marked all_scan")
        stamp_ns = _required_integer(
            frame.get("stamp_ns"),
            f"evaluation frame {index} stamp_ns",
        )
        stamps.append(stamp_ns)
        if frame.get("reference_resolved") is True:
            reference_stamps.add(stamp_ns)
    unique = sorted(set(stamps))
    if len(unique) != len(stamps):
        raise ValueError("Stage-B evaluation contains duplicate scan stamps")
    scan_sets = report.get("scan_sets")
    if not isinstance(scan_sets, dict):
        raise ValueError("Stage-B evaluation has no scan_sets object")
    reported_all = scan_sets.get("S_all")
    reported_ref = scan_sets.get("S_ref")
    if not isinstance(reported_all, dict) or not isinstance(
        reported_ref, dict
    ):
        raise ValueError("Stage-B evaluation lacks S_all/S_ref scan sets")
    if reported_all.get("scans") != len(unique):
        raise ValueError("evaluation S_all count differs from frame sequence")
    if reported_ref.get("scans") != len(reference_stamps):
        raise ValueError("evaluation S_ref count differs from frame flags")
    return unique, reference_stamps, {
        "schema_version": report.get("schema_version"),
        "formal_evaluation_verdict": report.get("verdict"),
        "formal_evaluation_accepted": report.get("accepted"),
        "scan_count": len(unique),
        "S_ref_count": len(reference_stamps),
        "scan_set_definition": reported_all,
        "reference_set_definition": reported_ref,
    }, report


def _required_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _raw_observability_temporal_configuration(
    raw_observability: Mapping[str, Any], temporal_contract: str
) -> tuple[Mapping[str, Any], int]:
    if temporal_contract not in TEMPORAL_CONTRACTS:
        raise ValueError(
            f"unsupported raw-observability temporal contract "
            f"{temporal_contract!r}"
        )
    configuration = raw_observability.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError("raw observability has no configuration object")
    timestamp_alignment = configuration.get("timestamp_alignment")
    if not isinstance(timestamp_alignment, Mapping):
        raise ValueError(
            "raw observability has no configuration.timestamp_alignment"
        )
    observed_contract = timestamp_alignment.get("stage_a_stamp_mode")
    if observed_contract != temporal_contract:
        raise ValueError(
            "raw-observability stage_a_stamp_mode differs from explicit "
            f"temporal contract: {observed_contract!r} != "
            f"{temporal_contract!r}"
        )
    interval_source = timestamp_alignment.get("reference_interval_source")
    if interval_source != FINITE_EMITTED_RAY_INTERVAL_SOURCE:
        raise ValueError(
            "raw-observability capture interval is not sourced from all "
            "finite emitted-ray timestamps before return filtering"
        )
    maximum_capture_span_ns = _required_integer(
        timestamp_alignment.get("maximum_capture_span_ns"),
        "raw-observability maximum_capture_span_ns",
    )
    if maximum_capture_span_ns <= 0:
        raise ValueError(
            "raw-observability maximum_capture_span_ns must be positive"
        )
    return timestamp_alignment, maximum_capture_span_ns


def raw_observability_capture_intervals(
    evaluation_report: Mapping[str, Any],
    raw_observability: Mapping[str, Any],
    temporal_contract: str,
) -> tuple[dict[int, ScanCaptureInterval | None], dict[str, Any]]:
    """Bind exact raw-observability capture bounds to evaluator ``S_ref``.

    Every evaluator and raw-observability frame must share one semantic stamp
    and one ``S_ref`` membership decision.  A reference frame fails closed
    unless all three sensors provide the explicitly selected Stage A temporal
    contract with zero semantic delta. ``scan_end`` requires the frame stamp
    to equal the global finite emitted-ray maximum; legacy
    ``deskew_midpoint`` requires the integer midpoint. Both use the actual
    global finite emitted-ray minimum/maximum capture bounds.
    """

    (
        timestamp_configuration,
        maximum_capture_span_ns,
    ) = _raw_observability_temporal_configuration(
        raw_observability, temporal_contract
    )

    evaluation_binding = evaluation_report.get("result_binding")
    raw_binding = raw_observability.get("result_binding")
    if not isinstance(evaluation_binding, Mapping):
        raise ValueError("Stage-B evaluation has no result_binding")
    if not isinstance(raw_binding, Mapping):
        raise ValueError("raw observability has no result_binding")
    if dict(raw_binding) != dict(evaluation_binding):
        raise ValueError(
            "raw-observability result_binding differs from evaluation"
        )

    evaluation_frames = evaluation_report.get("frames")
    raw_frames = raw_observability.get("frames")
    if not isinstance(evaluation_frames, list) or not evaluation_frames:
        raise ValueError("Stage-B evaluation has no frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError("raw observability has no frames")

    evaluation_by_stamp: dict[int, Mapping[str, Any]] = {}
    for index, frame in enumerate(evaluation_frames):
        if not isinstance(frame, Mapping):
            raise ValueError(f"evaluation frame {index} is not an object")
        stamp = _required_integer(
            frame.get("stamp_ns"),
            f"evaluation frame {index} stamp_ns",
        )
        if stamp in evaluation_by_stamp:
            raise ValueError(
                f"duplicate evaluation semantic stamp {stamp}"
            )
        evaluation_by_stamp[stamp] = frame

    raw_by_stamp: dict[int, Mapping[str, Any]] = {}
    for index, frame in enumerate(raw_frames):
        if not isinstance(frame, Mapping):
            raise ValueError(
                f"raw-observability frame {index} is not an object"
            )
        stamp = _required_integer(
            frame.get("stamp_ns"),
            f"raw-observability frame {index} stamp_ns",
        )
        if stamp in raw_by_stamp:
            raise ValueError(
                f"duplicate raw-observability semantic stamp {stamp}"
            )
        raw_by_stamp[stamp] = frame

    if set(evaluation_by_stamp) != set(raw_by_stamp):
        raise ValueError(
            "raw-observability semantic stamps differ from evaluation"
        )

    required_sensors = ("front", "left", "right")
    intervals: dict[int, ScanCaptureInterval | None] = {}
    reference_stamps: list[int] = []
    capture_spans_s: list[float] = []
    capture_spans_ns: list[int] = []
    semantic_from_minimum_s: list[float] = []
    maximum_from_semantic_s: list[float] = []
    for stamp in sorted(evaluation_by_stamp):
        evaluation_frame = evaluation_by_stamp[stamp]
        raw_frame = raw_by_stamp[stamp]
        evaluation_is_ref = (
            evaluation_frame.get("reference_resolved") is True
        )
        raw_is_ref = raw_frame.get("S_ref") is True
        if evaluation_is_ref != raw_is_ref:
            raise ValueError(
                f"S_ref membership differs at semantic stamp {stamp}"
            )
        if not evaluation_is_ref:
            intervals[stamp] = None
            continue

        reference_stamps.append(stamp)
        if raw_frame.get("S_decoded_complete") is not True:
            raise ValueError(
                f"S_ref frame {stamp} is not decoded-complete"
            )
        sensors = raw_frame.get("sensors")
        if not isinstance(sensors, Mapping):
            raise ValueError(f"S_ref frame {stamp} has no sensors object")
        if set(sensors) != set(required_sensors):
            raise ValueError(
                f"S_ref frame {stamp} does not contain exactly "
                f"{required_sensors}"
            )

        minimum_candidates: list[int] = []
        maximum_candidates: list[int] = []
        for sensor_name in required_sensors:
            sensor = sensors.get(sensor_name)
            if not isinstance(sensor, Mapping):
                raise ValueError(
                    f"S_ref frame {stamp} sensor {sensor_name} is invalid"
                )
            if sensor.get("timestamp_alignment_mode") != temporal_contract:
                raise ValueError(
                    f"S_ref frame {stamp} sensor {sensor_name} does not "
                    f"use explicit {temporal_contract} contract"
                )
            finite_xyz_points = _required_integer(
                sensor.get("finite_xyz_points"),
                (
                    f"S_ref frame {stamp} sensor {sensor_name} "
                    "finite_xyz_points"
                ),
            )
            if finite_xyz_points <= 0:
                raise ValueError(
                    f"S_ref frame {stamp} sensor {sensor_name} has no "
                    "finite emitted rays"
                )
            reference_stamp = _required_integer(
                sensor.get("scan_reference_stamp_ns"),
                (
                    f"S_ref frame {stamp} sensor {sensor_name} "
                    "scan_reference_stamp_ns"
                ),
            )
            reference_delta = _required_integer(
                sensor.get("scan_reference_delta_ns"),
                (
                    f"S_ref frame {stamp} sensor {sensor_name} "
                    "scan_reference_delta_ns"
                ),
            )
            if reference_stamp != stamp or reference_delta != 0:
                raise ValueError(
                    f"S_ref frame {stamp} sensor {sensor_name} has "
                    "non-zero semantic reference delta"
                )
            minimum = _required_integer(
                sensor.get("minimum_capture_stamp_ns"),
                (
                    f"S_ref frame {stamp} sensor {sensor_name} "
                    "minimum_capture_stamp_ns"
                ),
            )
            maximum = _required_integer(
                sensor.get("maximum_capture_stamp_ns"),
                (
                    f"S_ref frame {stamp} sensor {sensor_name} "
                    "maximum_capture_stamp_ns"
                ),
            )
            if maximum < minimum:
                raise ValueError(
                    f"S_ref frame {stamp} sensor {sensor_name} has "
                    "inverted capture bounds"
                )
            minimum_candidates.append(minimum)
            maximum_candidates.append(maximum)

        minimum_capture_stamp_ns = min(minimum_candidates)
        maximum_capture_stamp_ns = max(maximum_candidates)
        interval = ScanCaptureInterval(
            semantic_stamp_ns=stamp,
            minimum_capture_stamp_ns=minimum_capture_stamp_ns,
            maximum_capture_stamp_ns=maximum_capture_stamp_ns,
            sensors=required_sensors,
            temporal_contract=temporal_contract,
        )
        if interval.duration_ns <= 0:
            raise ValueError(
                f"S_ref frame {stamp} has a non-positive capture span"
            )
        if interval.duration_ns > maximum_capture_span_ns:
            raise ValueError(
                f"S_ref frame {stamp} exceeds configured global finite "
                "emitted-ray capture span"
            )
        if interval.expected_semantic_stamp_ns != stamp:
            required_reference = (
                "global maximum capture stamp"
                if temporal_contract == SCAN_END_TEMPORAL_CONTRACT
                else "integer midpoint of global capture bounds"
            )
            raise ValueError(
                f"S_ref frame {stamp} is not the {required_reference}"
            )
        intervals[stamp] = interval
        capture_spans_s.append(interval.duration_ns / 1.0e9)
        capture_spans_ns.append(interval.duration_ns)
        semantic_from_minimum_s.append(
            (stamp - interval.minimum_capture_stamp_ns) / 1.0e9
        )
        maximum_from_semantic_s.append(
            (interval.maximum_capture_stamp_ns - stamp) / 1.0e9
        )

    aggregate = raw_observability.get("aggregate")
    if not isinstance(aggregate, Mapping):
        raise ValueError("raw observability has no aggregate object")
    if aggregate.get("S_all") != len(intervals):
        raise ValueError(
            "raw-observability aggregate S_all differs from frames"
        )
    if aggregate.get("S_ref") != len(reference_stamps):
        raise ValueError(
            "raw-observability aggregate S_ref differs from frames"
        )
    aggregate_alignment = aggregate.get("timestamp_alignment")
    if not isinstance(aggregate_alignment, Mapping):
        raise ValueError(
            "raw-observability aggregate has no timestamp_alignment"
        )
    if aggregate_alignment.get("modes") != {
        temporal_contract: len(reference_stamps)
    }:
        raise ValueError(
            "raw-observability aggregate temporal modes differ from "
            "explicit contract"
        )
    aggregate_spans = aggregate_alignment.get(
        "three_sensor_capture_span_ns"
    )
    if not isinstance(aggregate_spans, Mapping):
        raise ValueError(
            "raw-observability aggregate has no global capture spans"
        )
    expected_span_extrema = {
        "count": len(capture_spans_ns),
        "minimum": min(capture_spans_ns),
        "maximum": max(capture_spans_ns),
    }
    for name, expected in expected_span_extrema.items():
        if aggregate_spans.get(name) != expected:
            raise ValueError(
                "raw-observability aggregate global capture span "
                f"{name} differs from per-frame finite emitted-ray bounds"
            )

    return intervals, {
        "result_binding_matches_evaluation": True,
        "semantic_stamps_match_evaluation": True,
        "S_ref_stamps_match_evaluation": True,
        "frame_count": len(intervals),
        "S_ref_count": len(reference_stamps),
        "non_S_ref_count": len(intervals) - len(reference_stamps),
        "required_sensors": list(required_sensors),
        "timestamp_alignment_mode": temporal_contract,
        "raw_observability_stage_a_stamp_mode": (
            timestamp_configuration.get("stage_a_stamp_mode")
        ),
        "capture_interval_source": FINITE_EMITTED_RAY_INTERVAL_SOURCE,
        "semantic_reference_rule": (
            "global_finite_emitted_ray_maximum"
            if temporal_contract == SCAN_END_TEMPORAL_CONTRACT
            else "global_finite_emitted_ray_integer_midpoint"
        ),
        "semantic_reference_delta_ns": 0,
        "all_S_ref_capture_intervals_complete": True,
        "all_S_ref_semantic_stamps_match_contract": True,
        "all_S_ref_semantic_stamps_are_integer_midpoints": (
            temporal_contract
            == LEGACY_DESKEW_MIDPOINT_TEMPORAL_CONTRACT
        ),
        "all_S_ref_semantic_stamps_are_global_maximum": (
            temporal_contract == SCAN_END_TEMPORAL_CONTRACT
        ),
        "S_ref_capture_span_s": distribution(capture_spans_s),
        "semantic_from_global_minimum_s": distribution(
            semantic_from_minimum_s
        ),
        "global_maximum_from_semantic_s": distribution(
            maximum_from_semantic_s
        ),
        "evaluation_result_binding": dict(evaluation_binding),
        "raw_observability_result_binding": dict(raw_binding),
    }


def ego_deskew_diagnostic_evidence(
    evaluation_report: Mapping[str, Any],
    expected_scan_count: int,
) -> dict[str, Any]:
    """Fail closed unless evaluator diagnostics prove all-set EGO deskew."""

    diagnostics = evaluation_report.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise ValueError("Stage-B evaluation has no diagnostics object")
    segmentation_final = diagnostics.get("segmentation_final")
    if not isinstance(segmentation_final, Mapping):
        raise ValueError(
            "Stage-B evaluation has no final segmentation diagnostic"
        )
    values = segmentation_final.get("values")
    if not isinstance(values, Mapping):
        raise ValueError(
            "final segmentation diagnostic has no values object"
        )

    def diagnostic_count(name: str) -> int:
        value = values.get(name)
        try:
            parsed = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"segmentation diagnostic {name} is not an integer"
            ) from error
        if str(parsed) != str(value):
            raise ValueError(
                f"segmentation diagnostic {name} is not canonical"
            )
        return parsed

    sample_count = diagnostics.get("segmentation_samples")
    all_diagnostic_samples = diagnostics.get("samples")
    if sample_count != expected_scan_count:
        raise ValueError(
            "segmentation diagnostic sample count does not cover S_all"
        )
    if all_diagnostic_samples != expected_scan_count:
        raise ValueError(
            "Stage-B diagnostic sample count does not cover S_all"
        )
    applied_sets = diagnostic_count("motion_compensation_applied_sets")
    dropped_sets = diagnostic_count("motion_compensation_dropped_sets")
    processed_sets = diagnostic_count("processed_sets")
    synchronized_sets = diagnostic_count("synchronized_sets")
    if values.get("motion_compensation_enabled") != "true":
        raise ValueError("EGO motion compensation was not enabled")
    if values.get("motion_compensation_applied") != "true":
        raise ValueError("EGO motion compensation was not applied")
    if values.get("motion_compensation_drop") != "false":
        raise ValueError("final EGO motion compensation set was dropped")
    if values.get("motion_compensation_failure") != "none":
        raise ValueError("EGO motion compensation reports a failure")
    if (
        segmentation_final.get("message")
        != "three-LiDAR set segmented and deskewed"
    ):
        raise ValueError(
            "final segmentation diagnostic does not declare deskewed output"
        )
    if applied_sets != expected_scan_count:
        raise ValueError(
            "EGO deskew applied-set count does not cover S_all"
        )
    if processed_sets != expected_scan_count:
        raise ValueError(
            "segmentation processed-set count does not cover S_all"
        )
    if synchronized_sets != expected_scan_count:
        raise ValueError(
            "segmentation synchronized-set count does not cover S_all"
        )
    if dropped_sets != 0:
        raise ValueError("EGO deskew dropped one or more scan sets")

    return {
        "deskew_applied": True,
        "scope": "ego_motion_only",
        "target_motion_compensated": False,
        "S_all_scans": expected_scan_count,
        "diagnostic_samples": int(all_diagnostic_samples),
        "segmentation_diagnostic_samples": int(sample_count),
        "synchronized_sets": synchronized_sets,
        "processed_sets": processed_sets,
        "ego_deskew_applied_sets": applied_sets,
        "ego_deskew_dropped_sets": dropped_sets,
        "all_S_all_sets_ego_deskewed": True,
        "diagnostic_message": segmentation_final.get("message"),
    }


def _deduplicate_pose_samples(
    samples: Iterable[PoseSample],
) -> list[PoseSample]:
    by_stamp = {int(sample.stamp_ns): sample for sample in samples}
    return [by_stamp[stamp] for stamp in sorted(by_stamp)]


def read_windowed_pose_references(
    reference_bag: Path,
    windows: Sequence[ScanWindow],
    capture_intervals: Mapping[int, ScanCaptureInterval | None],
    target_id: int,
) -> tuple[list[PoseSample], list[PoseSample]]:
    """Read only the disjoint raw-bag regions used by the formal replay."""

    target_samples: list[PoseSample] = []
    ego_samples: list[PoseSample] = []
    for window in windows:
        bound_intervals = [
            capture_intervals[stamp]
            for stamp in window.stamps_ns
            if capture_intervals.get(stamp) is not None
        ]
        intervals = [
            interval
            for interval in bound_intervals
            if interval is not None
        ]
        if not intervals:
            continue
        target_window, ego_window = read_truth_samples(
            reference_bag,
            min(
                interval.minimum_capture_stamp_ns
                for interval in intervals
            ),
            max(
                interval.maximum_capture_stamp_ns
                for interval in intervals
            ),
            target_id,
        )
        target_samples.extend(target_window)
        ego_samples.extend(ego_window)
    return (
        _deduplicate_pose_samples(target_samples),
        _deduplicate_pose_samples(ego_samples),
    )


def target_cg_in_ego_base(
    ego_cg: Pose2,
    target_cg: Pose2,
    ego_rear_to_cg_x_m: float,
) -> Pose2:
    """Express the target CG from the EGO rear-axle/base origin."""

    delta_x = target_cg.x - ego_cg.x
    delta_y = target_cg.y - ego_cg.y
    cosine = math.cos(ego_cg.yaw)
    sine = math.sin(ego_cg.yaw)
    return Pose2(
        x=cosine * delta_x + sine * delta_y + ego_rear_to_cg_x_m,
        y=-sine * delta_x + cosine * delta_y,
        yaw=wrap_angle(target_cg.yaw - ego_cg.yaw),
    )


def _interpolation_json(
    interpolation: PoseInterpolation,
) -> dict[str, Any]:
    before = interpolation.before_gap_s
    after = interpolation.after_gap_s
    return {
        "resolved": interpolation.pose is not None,
        "reason": interpolation.reason,
        "before_gap_s": before,
        "after_gap_s": after,
        "bracket_gap_s": (
            before + after
            if before is not None and after is not None
            else None
        ),
    }


def _vector_json(x: float, y: float) -> dict[str, float]:
    return {"x": x, "y": y, "magnitude": math.hypot(x, y)}


def evaluate_motion_frames(
    stamps_ns: Sequence[int],
    windows: Sequence[ScanWindow],
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    capture_intervals: (
        Mapping[int, ScanCaptureInterval | None] | int
    ),
    target_max_side_gap_s: float,
    ego_max_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate exact ``S_ref`` capture intervals without extrapolation.

    An integer fixed duration is retained only as a unit-helper compatibility
    path.  Production passes the per-stamp mapping constructed from bound raw
    observability.
    """

    ordered_stamps = [int(stamp) for stamp in stamps_ns]
    if len(set(ordered_stamps)) != len(ordered_stamps):
        raise ValueError("motion evaluation contains duplicate scan stamps")
    if isinstance(capture_intervals, int):
        if capture_intervals <= 0:
            raise ValueError("fixed scan duration must be positive")
        interval_by_stamp: dict[int, ScanCaptureInterval | None] = {
            stamp: ScanCaptureInterval(
                semantic_stamp_ns=stamp,
                minimum_capture_stamp_ns=stamp,
                maximum_capture_stamp_ns=stamp + capture_intervals,
                sensors=(),
                temporal_contract="fixed_duration_unit_helper",
            )
            for stamp in ordered_stamps
        }
    else:
        interval_by_stamp = dict(capture_intervals)
        if set(interval_by_stamp) != set(ordered_stamps):
            raise ValueError(
                "capture-interval stamps differ from motion scan stamps"
            )

    target_series = PoseSeries(target_samples)
    ego_series = PoseSeries(ego_samples)
    window_by_stamp = {
        stamp: window.index
        for window in windows
        for stamp in window.stamps_ns
    }
    endpoint_names = (
        "target_start",
        "target_end",
        "ego_start",
        "ego_end",
    )
    query_rows: dict[str, list[PoseInterpolation]] = {
        name: [] for name in endpoint_names
    }
    rejection_counts: Counter[str] = Counter()
    frame_reports: list[dict[str, Any]] = []

    for stamp_ns in ordered_stamps:
        if stamp_ns not in window_by_stamp:
            raise ValueError(
                f"scan stamp {stamp_ns} is not assigned to a window"
            )
        interval = interval_by_stamp[stamp_ns]
        if interval is None:
            frame_reports.append(
                {
                    "stamp_ns": stamp_ns,
                    "window_index": window_by_stamp[stamp_ns],
                    "S_ref": False,
                    "reference_resolved": False,
                    "motion_distribution_member": False,
                    "capture_interval": None,
                    "rejection_reasons": ["not_S_ref"],
                    "interpolation": None,
                    "measurements": None,
                }
            )
            continue

        start_ns = interval.minimum_capture_stamp_ns
        end_ns = interval.maximum_capture_stamp_ns
        duration_ns = interval.duration_ns
        if duration_ns <= 0:
            raise ValueError(
                f"S_ref frame {stamp_ns} has non-positive capture span"
            )
        duration_s = duration_ns / 1.0e9
        if interval.expected_semantic_stamp_ns != stamp_ns:
            raise ValueError(
                f"S_ref frame {stamp_ns} does not match its explicit "
                f"{interval.temporal_contract} semantic reference"
            )
        start_offset_s = abs(stamp_ns - start_ns) / 1.0e9
        end_offset_s = abs(end_ns - stamp_ns) / 1.0e9
        endpoint_maximum_side_gaps_s = {
            "target_start": target_max_side_gap_s + start_offset_s,
            "target_end": target_max_side_gap_s + end_offset_s,
            "ego_start": ego_max_side_gap_s + start_offset_s,
            "ego_end": ego_max_side_gap_s + end_offset_s,
        }
        queries = {
            "target_start": target_series.interpolate(
                start_ns,
                endpoint_maximum_side_gaps_s["target_start"],
            ),
            "target_end": target_series.interpolate(
                end_ns,
                endpoint_maximum_side_gaps_s["target_end"],
            ),
            "ego_start": ego_series.interpolate(
                start_ns,
                endpoint_maximum_side_gaps_s["ego_start"],
            ),
            "ego_end": ego_series.interpolate(
                end_ns,
                endpoint_maximum_side_gaps_s["ego_end"],
            ),
        }
        for name, query in queries.items():
            query_rows[name].append(query)

        reasons = [
            f"{name}_{query.reason}"
            for name, query in queries.items()
            if query.pose is None
        ]
        rejection_counts.update(reasons)
        if reasons:
            raise ValueError(
                f"S_ref frame {stamp_ns} has unresolved capture endpoint: "
                + ", ".join(reasons)
            )

        semantic_delta_ns = (
            stamp_ns - interval.expected_semantic_stamp_ns
        )
        frame_report: dict[str, Any] = {
            "stamp_ns": stamp_ns,
            "window_index": window_by_stamp[stamp_ns],
            "S_ref": True,
            "reference_resolved": True,
            "motion_distribution_member": True,
            "capture_interval": {
                "minimum_capture_stamp_ns": start_ns,
                "maximum_capture_stamp_ns": end_ns,
                "acquisition_span_ns": duration_ns,
                "acquisition_span_s": duration_s,
                "semantic_stamp_ns": stamp_ns,
                "integer_midpoint_ns": interval.midpoint_ns,
                "semantic_stamp_delta_ns": semantic_delta_ns,
                "semantic_to_integer_midpoint_delta_ns": (
                    stamp_ns - interval.midpoint_ns
                ),
                "timestamp_alignment_mode": (
                    interval.temporal_contract
                ),
                "source_sensors": list(interval.sensors),
                "endpoint_maximum_side_gap_s": (
                    endpoint_maximum_side_gaps_s
                ),
            },
            "deskew": {
                "applied": True,
                "scope": "ego_motion_only",
                "target_motion_compensated": False,
            },
            "rejection_reasons": [],
            "interpolation": {
                name: _interpolation_json(query)
                for name, query in queries.items()
            },
            "measurements": None,
        }

        target_start = queries["target_start"].pose
        target_end = queries["target_end"].pose
        ego_start = queries["ego_start"].pose
        ego_end = queries["ego_end"].pose
        assert target_start is not None
        assert target_end is not None
        assert ego_start is not None
        assert ego_end is not None

        target_map_dx = target_end.x - target_start.x
        target_map_dy = target_end.y - target_start.y
        ego_map_dx = ego_end.x - ego_start.x
        ego_map_dy = ego_end.y - ego_start.y
        relative_map_vx = (target_map_dx - ego_map_dx) / duration_s
        relative_map_vy = (target_map_dy - ego_map_dy) / duration_s

        target_base_start = target_cg_in_ego_base(
            ego_start, target_start, ego_rear_to_cg_x_m
        )
        target_base_end = target_cg_in_ego_base(
            ego_end, target_end, ego_rear_to_cg_x_m
        )
        apparent_dx = target_base_end.x - target_base_start.x
        apparent_dy = target_base_end.y - target_base_start.y
        apparent_vx = apparent_dx / duration_s
        apparent_vy = apparent_dy / duration_s

        frame_report["measurements"] = {
            (
                "deskewed_ego_frame_uncompensated_target_motion_"
                "residual_m"
            ): {
                **_vector_json(target_map_dx, target_map_dy),
                "coordinate_frame": "map",
                "status": (
                    "POST_EGO_DESKEW_UNCOMPENSATED_TARGET_MOTION_RESIDUAL"
                ),
            },
            "ego_cg_map_displacement_m": {
                **_vector_json(ego_map_dx, ego_map_dy),
                "status": "REMOVED_BY_EGO_DESKEW",
            },
            "map_relative_velocity_mps": _vector_json(
                relative_map_vx, relative_map_vy
            ),
            "target_cg_in_ego_base_at_capture_start_m": {
                "x": target_base_start.x,
                "y": target_base_start.y,
            },
            "target_cg_in_ego_base_at_capture_end_m": {
                "x": target_base_end.x,
                "y": target_base_end.y,
            },
            (
                "pre_deskew_ego_fixed_apparent_velocity_"
                "counterfactual_mps"
            ): {
                **_vector_json(apparent_vx, apparent_vy),
                "status": "PRE_DESKEW_COUNTERFACTUAL",
            },
            (
                "pre_deskew_ego_fixed_target_cg_displacement_"
                "counterfactual_m"
            ): {
                **_vector_json(apparent_dx, apparent_dy),
                "status": "PRE_DESKEW_COUNTERFACTUAL",
            },
        }
        frame_reports.append(frame_report)

    resolved = [
        frame["measurements"]
        for frame in frame_reports
        if frame["motion_distribution_member"] is True
    ]
    reference_count = sum(
        interval is not None for interval in interval_by_stamp.values()
    )
    if len(resolved) != reference_count:
        raise ValueError(
            "not every S_ref frame contributed one motion measurement"
        )

    def magnitudes(field: str) -> list[float]:
        return [
            float(measurement[field]["magnitude"])
            for measurement in resolved
        ]

    interpolation_report: dict[str, Any] = {}
    for name, rows in query_rows.items():
        reasons = Counter(
            row.reason for row in rows if row.pose is None
        )
        before = [
            row.before_gap_s
            for row in rows
            if row.before_gap_s is not None
        ]
        after = [
            row.after_gap_s
            for row in rows
            if row.after_gap_s is not None
        ]
        brackets = [
            row.before_gap_s + row.after_gap_s
            for row in rows
            if row.before_gap_s is not None
            and row.after_gap_s is not None
        ]
        interpolation_report[name] = {
            "queries": len(rows),
            "resolved": sum(row.pose is not None for row in rows),
            "unresolved": sum(row.pose is None for row in rows),
            "unresolved_reasons": dict(sorted(reasons.items())),
            "before_gap_s": distribution(before),
            "after_gap_s": distribution(after),
            "bracket_gap_s": distribution(brackets),
        }

    actual_capture_spans_s = [
        interval.duration_ns / 1.0e9
        for interval in interval_by_stamp.values()
        if interval is not None
    ]
    summary = {
        "scan_count": len(frame_reports),
        "S_ref_scans": reference_count,
        "non_S_ref_scans": len(frame_reports) - reference_count,
        "reference_resolved_scans": len(resolved),
        "motion_distribution_scans": len(resolved),
        "reference_resolved_fraction_per_S_ref": (
            len(resolved) / reference_count
            if reference_count
            else None
        ),
        "scans_with_any_unresolved_endpoint": 0,
        "all_S_ref_capture_intervals_valid": True,
        "all_S_ref_endpoint_interpolations_resolved": True,
        "endpoint_rejection_counts": dict(sorted(rejection_counts.items())),
        "S_ref_capture_span_s": distribution(actual_capture_spans_s),
        "interpolation": interpolation_report,
        "map_relative_speed_mps": distribution(
            magnitudes("map_relative_velocity_mps")
        ),
        (
            "pre_deskew_ego_fixed_apparent_speed_"
            "counterfactual_mps"
        ): distribution(
            magnitudes(
                "pre_deskew_ego_fixed_apparent_velocity_"
                "counterfactual_mps"
            )
        ),
        (
            "deskewed_ego_frame_uncompensated_target_motion_"
            "residual_m"
        ): distribution(
            magnitudes(
                "deskewed_ego_frame_uncompensated_target_motion_"
                "residual_m"
            )
        ),
        "ego_cg_map_displacement_removed_by_deskew_m": distribution(
            magnitudes("ego_cg_map_displacement_m")
        ),
        (
            "pre_deskew_ego_fixed_target_cg_displacement_"
            "counterfactual_m"
        ): distribution(
            magnitudes(
                "pre_deskew_ego_fixed_target_cg_displacement_"
                "counterfactual_m"
            )
        ),
    }
    return frame_reports, summary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path, include_sha256: bool) -> dict[str, Any]:
    resolved = path.resolve()
    status = resolved.stat()
    result: dict[str, Any] = {
        "path": str(resolved),
        "size_bytes": status.st_size,
        "mtime_ns": status.st_mtime_ns,
    }
    if include_sha256:
        result["sha256"] = sha256_file(resolved)
    return result


def artifact_identity(
    path: Path, include_large_file_sha256: bool
) -> dict[str, Any]:
    """Identify a file or rosbag directory without hiding hash omissions."""

    resolved = path.resolve()
    if resolved.is_file():
        return {
            "kind": "file",
            **file_identity(resolved, include_large_file_sha256),
            "sha256_included": include_large_file_sha256,
        }
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    files = []
    for child in sorted(item for item in resolved.rglob("*") if item.is_file()):
        relative = child.relative_to(resolved)
        hash_child = (
            include_large_file_sha256 or child.name == "metadata.yaml"
        )
        identity = file_identity(child, hash_child)
        identity["relative_path"] = str(relative)
        identity["sha256_included"] = hash_child
        identity.pop("path")
        files.append(identity)
    return {
        "kind": "directory",
        "path": str(resolved),
        "files": files,
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "large_file_sha256_included": include_large_file_sha256,
    }


def git_state(repository: Path) -> dict[str, Any]:
    """Capture the exact working-tree state without modifying it."""

    def run(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout.strip()

    try:
        return {
            "repository": str(repository.resolve()),
            "head": run("rev-parse", "HEAD"),
            "branch": run("branch", "--show-current"),
            "status_porcelain": run("status", "--porcelain"),
        }
    except (OSError, subprocess.CalledProcessError) as error:
        return {
            "repository": str(repository.resolve()),
            "error": str(error),
        }


def build_report(
    *,
    evaluation_path: Path,
    evaluation_metadata: dict[str, Any],
    raw_observability_path: Path,
    raw_observability: Mapping[str, Any],
    capture_interval_evidence: dict[str, Any],
    ego_deskew_evidence: dict[str, Any],
    reference_bag: Path,
    assumption_audit_path: Path,
    assumption_audit: dict[str, Any],
    paper_path: Path,
    stage_b_bag: Path | None,
    scan_span: dict[str, Any],
    timing: dict[str, Any],
    target_samples: Sequence[PoseSample],
    ego_samples: Sequence[PoseSample],
    frames: list[dict[str, Any]],
    summary: dict[str, Any],
    target_id: int,
    target_max_side_gap_s: float,
    ego_max_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
    include_stage_b_bag_sha256: bool,
    include_reference_bag_sha256: bool,
) -> dict[str, Any]:
    """Assemble the complete evidence and provenance document."""

    decoder = assumption_audit.get("perception_ws", {})
    decoder_path_value = decoder.get("decoder_path")
    decoder_current_identity: dict[str, Any] | None = None
    if decoder_path_value:
        decoder_path = Path(str(decoder_path_value))
        if decoder_path.is_file():
            decoder_current_identity = file_identity(
                decoder_path, include_sha256=True
            )
            decoder_current_identity["matches_audited_sha256"] = (
                decoder_current_identity["sha256"]
                == decoder.get("decoder_sha256")
            )

    source_root = Path(__file__).resolve().parents[1]
    provenance: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {
            **file_identity(Path(__file__), include_sha256=True),
            "python": sys.version,
            "ros_distro": os.environ.get("ROS_DISTRO"),
        },
        "repository": git_state(source_root),
        "paper": {
            **file_identity(paper_path, include_sha256=True),
            "relevant_contract": {
                "methodology": (
                    "motion distortion was not addressed because the paper "
                    "assumes small relative speed between vehicles"
                ),
                "experimental_setup": (
                    "paper LiDAR configured at 20 Hz, with 50 ms scan latency"
                ),
            },
        },
        "decoded_scan_assumption_audit": {
            **file_identity(assumption_audit_path, include_sha256=True),
            "decoded_bag_uri": assumption_audit.get("bag", {}).get("uri"),
            "decoder_path": decoder.get("decoder_path"),
            "decoder_audited_sha256": decoder.get("decoder_sha256"),
            "decoder_current_identity": decoder_current_identity,
            "decode_config_path": decoder.get("decode_config_path"),
            "decode_config_audited_sha256": decoder.get(
                "decode_config_sha256"
            ),
        },
        "stage_b_evaluation": {
            **file_identity(evaluation_path, include_sha256=True),
            **evaluation_metadata,
        },
        "raw_observability": {
            **file_identity(
                raw_observability_path, include_sha256=True
            ),
            "result_binding": raw_observability.get("result_binding"),
            "frame_count": capture_interval_evidence["frame_count"],
            "S_ref_count": capture_interval_evidence["S_ref_count"],
        },
        "stage_b_bag": (
            artifact_identity(
                stage_b_bag, include_stage_b_bag_sha256
            )
            if stage_b_bag is not None
            else None
        ),
        "reference_bag": {
            **artifact_identity(
                reference_bag,
                include_large_file_sha256=include_reference_bag_sha256,
            ),
            "identity_note": (
                "raw reference bag content SHA-256 is included"
                if include_reference_bag_sha256
                else (
                    "large raw reference bag is identified by resolved path, "
                    "size, and mtime; content SHA-256 was intentionally not "
                    "read"
                )
            ),
        },
        "reference_topics": {
            "ego": {
                "topic": EGO_ODOM_TOPIC,
                "semantic_pose": "map -> ego CG",
                "samples_loaded_across_replay_windows": len(ego_samples),
            },
            "target": {
                "topic": TARGET_TOPIC,
                "filter": {
                    "source": SOURCE_TRANSPONDER,
                    "source_name": "SOURCE_TRANSPONDER",
                    "id": target_id,
                },
                "semantic_pose": "map -> target CG",
                "samples_loaded_across_replay_windows": len(
                    target_samples
                ),
                "independent_perception_ground_truth": False,
                "label": "transponder-derived pose proxy",
            },
        },
    }

    target_motion_residual = summary[
        "deskewed_ego_frame_uncompensated_target_motion_residual_m"
    ]
    pre_deskew_counterfactual = summary[
        "pre_deskew_ego_fixed_target_cg_displacement_counterfactual_m"
    ]
    relative_speed = summary["map_relative_speed_mps"]
    capture_span = summary["S_ref_capture_span_s"]
    temporal_contract = capture_interval_evidence[
        "timestamp_alignment_mode"
    ]
    scan_header_semantics = (
        "Stage A output semantic stamp is the synchronized set's global "
        "finite emitted-ray maximum capture instant"
        if temporal_contract == SCAN_END_TEMPORAL_CONTRACT
        else (
            "Stage A output semantic stamp is the integer midpoint of the "
            "synchronized set's global finite emitted-ray capture bounds"
        )
    )
    return {
        "schema_version": 1,
        "artifact": "stage_b_motion_distortion_evidence",
        "planar_only": True,
        "acceptance_gated": False,
        "paper_alignment": {
            "paper_frame_period_s": 0.050,
            "paper_scan_frequency_hz": 20.0,
            "laguna_scan_acquisition_span_s": capture_span["median"],
            "laguna_scan_acquisition_span_source": (
                "per-S_ref raw-observability global finite emitted-ray "
                "minimum/maximum capture bounds before return filtering"
            ),
            "laguna_frame_period_source": (
                "formal Stage-B S_all header stamps"
            ),
            "important_distinction": (
                "about 0.099 s is the Laguna decoded per-point acquisition "
                "span; "
                "the paper uses 0.050 s and the Laguna header-to-header "
                "period is about 0.100 s"
            ),
            "scan_header_temporal_contract": temporal_contract,
            "scan_header_semantics": scan_header_semantics,
            "deskew_applied": True,
            "deskew_scope": "ego_motion_only",
            "target_motion_compensated": False,
            "paper_assumption_supported": False,
            "assessment": (
                "EGO motion is deskewed, but the blanket negligible target-"
                "motion assumption is not supported over evaluator S_ref"
            ),
            "assessment_basis": {
                "map_relative_speed_p95_mps": relative_speed["p95"],
                "map_relative_speed_maximum_mps": relative_speed["maximum"],
                (
                    "deskewed_ego_frame_uncompensated_target_motion_"
                    "residual_p95_m"
                ): target_motion_residual["p95"],
                (
                    "deskewed_ego_frame_uncompensated_target_motion_"
                    "residual_maximum_m"
                ): target_motion_residual["maximum"],
                (
                    "pre_deskew_ego_fixed_displacement_"
                    "counterfactual_p95_m"
                ): pre_deskew_counterfactual["p95"],
            },
            "qualification": (
                "the paper defines no numeric negligible-distortion "
                "threshold; this evidence does not create one and is not an "
                "automatic Stage-B pass/fail gate"
            ),
        },
        "deskew_evidence": ego_deskew_evidence,
        "evidence_binding": capture_interval_evidence,
        "timing": {
            "scan_acquisition_span": {
                "source": (
                    "raw_observability per-S_ref global finite emitted-ray "
                    "capture bounds before return filtering"
                ),
                "S_ref_count": summary["S_ref_scans"],
                "S_ref_capture_span_s": capture_span,
            },
            "decoded_assumption_audit_context": scan_span,
            **timing,
            "per_frame_interval": (
                "[minimum_capture_stamp_ns, maximum_capture_stamp_ns] from "
                "raw-observability for each S_ref; non-S_ref has no interval"
            ),
        },
        "reference": {
            "target": (
                "transponder-derived SOURCE_TRANSPONDER id=10 target-CG "
                "pose proxy"
            ),
            "ego": "/localization/global/odom map -> ego CG",
            "independent_perception_ground_truth": False,
            "coordinate_contract": (
                "pose interpolation and map relative velocity use the Laguna "
                "TTL-native map frame; the target-motion residual proxy is "
                "target-CG map displacement after EGO-only deskew; moving-EGO "
                "base_link displacement is counterfactual only"
            ),
            "target_maximum_side_gap_s": target_max_side_gap_s,
            "ego_maximum_side_gap_s": ego_max_side_gap_s,
            "endpoint_side_gap_policy": (
                "the configured limits are relative to the evaluator's "
                "validated semantic reference under the explicit temporal "
                "contract; each capture endpoint adds only its absolute time "
                "offset from that reference, preserving the same cohort "
                "without extrapolation"
            ),
            "ego_rear_to_cg_x_m": ego_rear_to_cg_x_m,
            "extrapolation_allowed": False,
        },
        "measurement_definitions": {
            "map_relative_velocity_mps": (
                "(target CG map displacement - ego CG map displacement) / "
                "scan acquisition span"
            ),
            (
                "pre_deskew_ego_fixed_apparent_velocity_"
                "counterfactual_mps"
            ): (
                "change of target-CG coordinates in EGO base_link between "
                "capture endpoints / acquisition span; explicitly a "
                "pre-deskew counterfactual that includes apparent motion "
                "from EGO heading change"
            ),
            (
                "deskewed_ego_frame_uncompensated_target_motion_"
                "residual_m"
            ): (
                "target-CG displacement in the fixed map frame over the "
                "actual capture interval; target-motion residual proxy after "
                "EGO-only deskew, not a full pointwise target-body bound"
            ),
            (
                "pre_deskew_ego_fixed_target_cg_displacement_"
                "counterfactual_m"
            ): (
                "change of target-CG coordinates in EGO base_link over one "
                "capture interval; retained only as the pre-deskew "
                "counterfactual and never interpreted as the actual "
                "post-deskew residual"
            ),
        },
        "summary": summary,
        "frames": frames,
        "limitations": [
            (
                "target reference is transponder-derived and is not "
                "independent LiDAR perception ground truth"
            ),
            (
                "every evaluator S_ref must have a complete capture interval "
                "matching the explicit Stage A temporal contract and four "
                "resolved pose endpoint queries; the audit fails closed "
                "otherwise"
            ),
            (
                "the post-EGO-deskew residual proxy follows target CG "
                "translation only; target body rotation and pointwise return "
                "geometry are not target-motion compensated or bounded"
            ),
            (
                "non-S_ref semantic frames remain bound in frames but carry "
                "no capture interval and do not enter motion distributions"
            ),
            (
                "the bound Stage B replay contains disjoint time windows; "
                "header-period statistics and reference reads do not bridge "
                "those gaps"
            ),
        ],
        "provenance": provenance,
    }


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_b_evaluation", type=Path)
    parser.add_argument("reference_bag", type=Path)
    parser.add_argument("assumption_audit", type=Path)
    parser.add_argument(
        "--result-manifest",
        type=Path,
        required=True,
        help="accepted canonical manifest for the Stage-B evaluation",
    )
    parser.add_argument(
        "--raw-observability",
        type=Path,
        required=True,
        help=(
            "bound Stage-B raw-observability JSON carrying exact per-sensor "
            "capture bounds"
        ),
    )
    parser.add_argument(
        "--temporal-contract",
        choices=TEMPORAL_CONTRACTS,
        required=True,
        help=(
            "explicit raw-observability Stage A stamp contract; current "
            "Laguna uses scan_end and deskew_midpoint is legacy only"
        ),
    )
    parser.add_argument("--paper", type=Path, default=Path("2501.14502v1.pdf"))
    parser.add_argument("--stage-b-bag", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target-id", type=int, default=DEFAULT_TARGET_ID)
    parser.add_argument(
        "--target-max-side-gap-s",
        type=float,
        default=DEFAULT_TARGET_MAX_SIDE_GAP_S,
    )
    parser.add_argument(
        "--ego-max-side-gap-s",
        type=float,
        default=DEFAULT_EGO_MAX_SIDE_GAP_S,
    )
    parser.add_argument(
        "--ego-rear-to-cg-x-m",
        type=float,
        default=DEFAULT_EGO_REAR_TO_CG_X_M,
    )
    parser.add_argument(
        "--window-gap-s", type=float, default=DEFAULT_WINDOW_GAP_S
    )
    parser.add_argument(
        "--complete-scan-minimum-span-s",
        type=float,
        default=DEFAULT_COMPLETE_SCAN_MINIMUM_SPAN_S,
    )
    parser.add_argument(
        "--hash-stage-b-bag",
        action="store_true",
        help="also SHA-256 the large Stage-B MCAP, not only metadata.yaml",
    )
    parser.add_argument(
        "--hash-reference-bag",
        action="store_true",
        help="also SHA-256 the large raw pose-reference MCAP",
    )
    return parser.parse_args(argv)


def main() -> int:
    arguments = parse_arguments()
    try:
        evaluation_path = arguments.stage_b_evaluation.resolve(strict=True)
        raw_observability_path = arguments.raw_observability.resolve(
            strict=True
        )
        reference_bag = arguments.reference_bag.resolve(strict=True)
        assumption_audit_path = arguments.assumption_audit.resolve(
            strict=True
        )
        paper_path = arguments.paper.resolve(strict=True)
        stage_b_bag = (
            arguments.stage_b_bag.resolve(strict=True)
            if arguments.stage_b_bag is not None
            else None
        )
        (
            stamps,
            reference_stamps,
            evaluation_metadata,
            evaluation_report,
        ) = load_stage_b_scan_stamps(evaluation_path)
        raw_observability = json.loads(
            raw_observability_path.read_text(encoding="utf-8")
        )
        if not isinstance(raw_observability, dict):
            raise ValueError("raw-observability root must be an object")
        canonical_binding = load_canonical_result_binding(
            arguments.result_manifest,
            result_bag=stage_b_bag,
            semantic_stamps=stamps,
            upstream_reports=(
                ("evaluation", evaluation_report),
                ("raw_observability", raw_observability),
            ),
        )
        (
            capture_intervals,
            capture_interval_evidence,
        ) = raw_observability_capture_intervals(
            evaluation_report,
            raw_observability,
            arguments.temporal_contract,
        )
        bound_reference_stamps = {
            stamp
            for stamp, interval in capture_intervals.items()
            if interval is not None
        }
        if bound_reference_stamps != reference_stamps:
            raise ValueError(
                "not every evaluator S_ref has one raw capture interval"
            )
        ego_deskew_evidence = ego_deskew_diagnostic_evidence(
            evaluation_report, len(stamps)
        )
        assumption_audit = json.loads(
            assumption_audit_path.read_text(encoding="utf-8")
        )
        scan_span = measured_scan_span(
            assumption_audit,
            arguments.complete_scan_minimum_span_s,
        )
        windows = split_scan_windows(stamps, arguments.window_gap_s)
        timing = scan_period_report(windows, capture_intervals)
        timing["maximum_contiguous_gap_s"] = arguments.window_gap_s
        target_samples, ego_samples = read_windowed_pose_references(
            reference_bag,
            windows,
            capture_intervals,
            arguments.target_id,
        )
        frames, summary = evaluate_motion_frames(
            stamps,
            windows,
            target_samples,
            ego_samples,
            capture_intervals,
            arguments.target_max_side_gap_s,
            arguments.ego_max_side_gap_s,
            arguments.ego_rear_to_cg_x_m,
        )
        report = build_report(
            evaluation_path=evaluation_path,
            evaluation_metadata=evaluation_metadata,
            raw_observability_path=raw_observability_path,
            raw_observability=raw_observability,
            capture_interval_evidence=capture_interval_evidence,
            ego_deskew_evidence=ego_deskew_evidence,
            reference_bag=reference_bag,
            assumption_audit_path=assumption_audit_path,
            assumption_audit=assumption_audit,
            paper_path=paper_path,
            stage_b_bag=stage_b_bag,
            scan_span=scan_span,
            timing=timing,
            target_samples=target_samples,
            ego_samples=ego_samples,
            frames=frames,
            summary=summary,
            target_id=arguments.target_id,
            target_max_side_gap_s=arguments.target_max_side_gap_s,
            ego_max_side_gap_s=arguments.ego_max_side_gap_s,
            ego_rear_to_cg_x_m=arguments.ego_rear_to_cg_x_m,
            include_stage_b_bag_sha256=arguments.hash_stage_b_bag,
            include_reference_bag_sha256=arguments.hash_reference_bag,
        )
        report["result_binding"] = canonical_binding
    except Exception as error:
        print(
            f"Stage B motion-distortion audit failed: {error}",
            file=sys.stderr,
        )
        return 1

    encoded = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
