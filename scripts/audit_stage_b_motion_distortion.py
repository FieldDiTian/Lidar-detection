#!/usr/bin/env python3
"""Audit the paper's no-deskew assumption on the formal Laguna Stage-B scans.

The paper uses 20 Hz LiDAR scans and leaves motion distortion uncorrected
because it assumes a small relative vehicle speed.  Laguna is a different
timing regime: the decoded clouds arrive at about 10 Hz and their per-point
relative timestamps span about 0.099 s.  This script measures, rather than
inherits, that assumption for a Stage-B evaluation artifact.

For every Stage-B scan header stamp, the script interpolates the raw Laguna
EGO and target poses at both the first-point time and the measured last-point
time.  It reports three deliberately separate quantities:

* map-frame relative translational velocity of the target and EGO CGs;
* apparent target-CG velocity in the moving EGO ``base_link`` coordinates;
* target-CG planar displacement in those EGO coordinates over one scan,
  used as the motion-distortion estimate.

The target pose is the transponder-derived ``SOURCE_TRANSPONDER,id=10`` race
stack proxy.  It is not independent perception ground truth.  No result in
this report is an automatic Stage-B acceptance gate.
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
from typing import Any, Iterable, Sequence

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
    scan_duration_ns: int,
) -> dict[str, Any]:
    """Summarize within-window periods separately from discontinuities."""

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
        window_reports.append(
            {
                "index": window.index,
                "scan_count": len(window.stamps_ns),
                "first_header_stamp_ns": window.start_ns,
                "last_header_stamp_ns": window.end_ns,
                "last_point_stamp_ns": window.end_ns + scan_duration_ns,
                "header_span_s": (
                    window.end_ns - window.start_ns
                )
                / 1.0e9,
                "within_window_period_s": distribution(deltas),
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
) -> tuple[list[int], dict[str, Any]]:
    """Read every S_all stamp from a Stage-B evaluation JSON."""

    report = json.loads(evaluation_path.read_text(encoding="utf-8"))
    frames = report.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Stage-B evaluation has no frames")
    stamps = []
    for index, frame in enumerate(frames):
        if not bool(frame.get("all_scan", False)):
            raise ValueError(f"frame {index} is not marked all_scan")
        stamps.append(int(frame["stamp_ns"]))
    unique = sorted(set(stamps))
    if len(unique) != len(stamps):
        raise ValueError("Stage-B evaluation contains duplicate scan stamps")
    return unique, {
        "schema_version": report.get("schema_version"),
        "formal_evaluation_verdict": report.get("verdict"),
        "formal_evaluation_accepted": report.get("accepted"),
        "scan_count": len(unique),
        "scan_set_definition": report.get("scan_sets", {}).get("S_all"),
    }


def _deduplicate_pose_samples(
    samples: Iterable[PoseSample],
) -> list[PoseSample]:
    by_stamp = {int(sample.stamp_ns): sample for sample in samples}
    return [by_stamp[stamp] for stamp in sorted(by_stamp)]


def read_windowed_pose_references(
    reference_bag: Path,
    windows: Sequence[ScanWindow],
    scan_duration_ns: int,
    target_id: int,
) -> tuple[list[PoseSample], list[PoseSample]]:
    """Read only the disjoint raw-bag regions used by the formal replay."""

    target_samples: list[PoseSample] = []
    ego_samples: list[PoseSample] = []
    for window in windows:
        target_window, ego_window = read_truth_samples(
            reference_bag,
            window.start_ns,
            window.end_ns + scan_duration_ns,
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
    scan_duration_ns: int,
    target_max_side_gap_s: float,
    ego_max_side_gap_s: float,
    ego_rear_to_cg_x_m: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate endpoint motion for every scan without extrapolation."""

    if scan_duration_ns <= 0:
        raise ValueError("scan_duration_ns must be positive")
    duration_s = scan_duration_ns / 1.0e9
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

    for stamp_ns in stamps_ns:
        end_ns = int(stamp_ns) + scan_duration_ns
        queries = {
            "target_start": target_series.interpolate(
                stamp_ns, target_max_side_gap_s
            ),
            "target_end": target_series.interpolate(
                end_ns, target_max_side_gap_s
            ),
            "ego_start": ego_series.interpolate(
                stamp_ns, ego_max_side_gap_s
            ),
            "ego_end": ego_series.interpolate(
                end_ns, ego_max_side_gap_s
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
        frame_report: dict[str, Any] = {
            "stamp_ns": int(stamp_ns),
            "scan_end_ns": end_ns,
            "window_index": window_by_stamp[int(stamp_ns)],
            "reference_resolved": not reasons,
            "rejection_reasons": reasons,
            "interpolation": {
                name: _interpolation_json(query)
                for name, query in queries.items()
            },
            "measurements": None,
        }
        if reasons:
            frame_reports.append(frame_report)
            continue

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
            "target_cg_map_displacement_m": _vector_json(
                target_map_dx, target_map_dy
            ),
            "ego_cg_map_displacement_m": _vector_json(
                ego_map_dx, ego_map_dy
            ),
            "map_relative_velocity_mps": _vector_json(
                relative_map_vx, relative_map_vy
            ),
            "target_cg_in_ego_base_at_scan_start_m": {
                "x": target_base_start.x,
                "y": target_base_start.y,
            },
            "target_cg_in_ego_base_at_scan_end_m": {
                "x": target_base_end.x,
                "y": target_base_end.y,
            },
            "ego_fixed_apparent_velocity_mps": _vector_json(
                apparent_vx, apparent_vy
            ),
            "target_cg_ego_fixed_planar_distortion_m": _vector_json(
                apparent_dx, apparent_dy
            ),
        }
        frame_reports.append(frame_report)

    resolved = [
        frame["measurements"]
        for frame in frame_reports
        if frame["measurements"] is not None
    ]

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

    summary = {
        "scan_count": len(frame_reports),
        "reference_resolved_scans": len(resolved),
        "reference_resolved_fraction": (
            len(resolved) / len(frame_reports) if frame_reports else None
        ),
        "scans_with_any_unresolved_endpoint": (
            len(frame_reports) - len(resolved)
        ),
        "endpoint_rejection_counts": dict(sorted(rejection_counts.items())),
        "interpolation": interpolation_report,
        "map_relative_speed_mps": distribution(
            magnitudes("map_relative_velocity_mps")
        ),
        "ego_fixed_apparent_speed_mps": distribution(
            magnitudes("ego_fixed_apparent_velocity_mps")
        ),
        "target_cg_map_displacement_m": distribution(
            magnitudes("target_cg_map_displacement_m")
        ),
        "ego_cg_map_displacement_m": distribution(
            magnitudes("ego_cg_map_displacement_m")
        ),
        "target_cg_ego_fixed_planar_distortion_m": distribution(
            magnitudes("target_cg_ego_fixed_planar_distortion_m")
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

    distortion = summary[
        "target_cg_ego_fixed_planar_distortion_m"
    ]
    relative_speed = summary["map_relative_speed_mps"]
    return {
        "schema_version": 1,
        "artifact": "stage_b_motion_distortion_evidence",
        "planar_only": True,
        "acceptance_gated": False,
        "paper_alignment": {
            "paper_frame_period_s": 0.050,
            "paper_scan_frequency_hz": 20.0,
            "laguna_scan_acquisition_span_s": scan_span[
                "selected_scan_acquisition_span_s"
            ],
            "laguna_frame_period_source": (
                "formal Stage-B S_all header stamps"
            ),
            "important_distinction": (
                "0.099 s is the Laguna decoded per-point acquisition span; "
                "the paper uses 0.050 s and the Laguna header-to-header "
                "period is about 0.100 s"
            ),
            "scan_header_semantics": (
                "decoded cloud header is the first emitted point time; each "
                "point absolute time is header.stamp + relative timestamp"
            ),
            "deskew_applied": False,
            "paper_assumption_supported": False,
            "assessment": (
                "the blanket negligible-motion assumption is not supported "
                "over the reference-resolved bound Stage B result subset"
            ),
            "assessment_basis": {
                "map_relative_speed_p95_mps": relative_speed["p95"],
                "map_relative_speed_maximum_mps": relative_speed["maximum"],
                "target_cg_planar_distortion_p95_m": distortion["p95"],
                "target_cg_planar_distortion_maximum_m": distortion[
                    "maximum"
                ],
            },
            "qualification": (
                "the paper defines no numeric negligible-distortion "
                "threshold; this evidence does not create one and is not an "
                "automatic Stage-B pass/fail gate"
            ),
        },
        "timing": {
            "scan_acquisition_span": scan_span,
            **timing,
            "per_frame_interval": (
                "[scan header stamp, scan header stamp + measured decoded "
                "per-point acquisition span]"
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
                "TTL-native map frame; apparent displacement uses EGO "
                "base_link coordinates at each endpoint"
            ),
            "target_maximum_side_gap_s": target_max_side_gap_s,
            "ego_maximum_side_gap_s": ego_max_side_gap_s,
            "ego_rear_to_cg_x_m": ego_rear_to_cg_x_m,
            "extrapolation_allowed": False,
        },
        "measurement_definitions": {
            "map_relative_velocity_mps": (
                "(target CG map displacement - ego CG map displacement) / "
                "scan acquisition span"
            ),
            "ego_fixed_apparent_velocity_mps": (
                "change of target-CG coordinates in EGO base_link between "
                "scan endpoints / scan acquisition span; includes apparent "
                "motion from EGO heading change"
            ),
            "target_cg_map_displacement_m": (
                "target CG displacement in the fixed map frame over one scan"
            ),
            "target_cg_ego_fixed_planar_distortion_m": (
                "change of target-CG coordinates in EGO base_link over one "
                "scan; center-motion estimate, not a pointwise body/corner "
                "deskew residual or a full-cloud bound"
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
                "only frames with valid pose interpolation at both scan "
                "endpoints contribute to motion distributions"
            ),
            (
                "the distortion metric follows target CG only; target body "
                "rotation, individual return time, and pointwise range "
                "geometry are not deskewed or bounded"
            ),
            (
                "the bound Stage B replay contains disjoint time windows; "
                "header-period statistics and reference reads do not bridge "
                "those gaps"
            ),
        ],
        "provenance": provenance,
    }


def parse_arguments() -> argparse.Namespace:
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
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        evaluation_path = arguments.stage_b_evaluation.resolve(strict=True)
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
        stamps, evaluation_metadata = load_stage_b_scan_stamps(
            evaluation_path
        )
        assumption_audit = json.loads(
            assumption_audit_path.read_text(encoding="utf-8")
        )
        scan_span = measured_scan_span(
            assumption_audit,
            arguments.complete_scan_minimum_span_s,
        )
        scan_duration_ns = int(
            scan_span["selected_scan_acquisition_span_ns"]
        )
        windows = split_scan_windows(stamps, arguments.window_gap_s)
        timing = scan_period_report(windows, scan_duration_ns)
        timing["maximum_contiguous_gap_s"] = arguments.window_gap_s
        target_samples, ego_samples = read_windowed_pose_references(
            reference_bag,
            windows,
            scan_duration_ns,
            arguments.target_id,
        )
        frames, summary = evaluate_motion_frames(
            stamps,
            windows,
            target_samples,
            ego_samples,
            scan_duration_ns,
            arguments.target_max_side_gap_s,
            arguments.ego_max_side_gap_s,
            arguments.ego_rear_to_cg_x_m,
        )
        report = build_report(
            evaluation_path=evaluation_path,
            evaluation_metadata=evaluation_metadata,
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
        evaluation_report = json.loads(
            evaluation_path.read_text(encoding="utf-8")
        )
        if not isinstance(evaluation_report, dict):
            raise ValueError("Stage-B evaluation root must be an object")
        report["result_binding"] = load_canonical_result_binding(
            arguments.result_manifest,
            result_bag=stage_b_bag,
            semantic_stamps=stamps,
            upstream_reports=(("evaluation", evaluation_report),),
        )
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
