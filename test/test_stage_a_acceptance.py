from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "assess_stage_a_acceptance.py"
SPEC = importlib.util.spec_from_file_location("stage_a_acceptance", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
stage_a_acceptance = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stage_a_acceptance
SPEC.loader.exec_module(stage_a_acceptance)


def vertical_cleanup_report(frames: int) -> dict:
    candidate_clusters = frames * 10
    reclassified_clusters = frames * 2
    return {
        "all_verified": True,
        "policy": stage_a_acceptance.VERTICAL_GROUND_CLEANUP_POLICY,
        "enabled": True,
        "minimum_vertical_span_m": 0.03,
        "maximum_ground_height_m": 0.40,
        "minimum_elevated_cluster_points": 3,
        "diagnostic_frames": frames,
        "policy_verified_frames": frames,
        "accounting_verified_frames": frames,
        "candidate_clusters_total": candidate_clusters,
        "output_clusters_total": (
            candidate_clusters - reclassified_clusters
        ),
        "reclassified_clusters_total": reclassified_clusters,
        "reclassified_points_total": reclassified_clusters * 12,
        "activated": True,
        "failures": [],
    }


def ngrir_recovery_report(frames: int) -> dict:
    per_sensor = {
        name: {
            "repaired_observed_pixels_total": 200,
            "range_rejected_pixels_total": 100,
            "no_same_label_support_pixels_total": 20,
            "distance_rejected_pixels_total": 30,
            "recovered_observed_pixels_total": 50,
            "hash_voxels_total": 200,
            "hash_voxels_maximum": 20,
            "exact_distance_checks_total": 300,
            "exact_distance_checks_maximum": 30,
        }
        for name in ("front", "left", "right")
    }
    return {
        "all_verified": True,
        "failures": [],
        "policy": stage_a_acceptance.NGRIR_OBSERVED_RECOVERY_POLICY,
        "enabled": True,
        "max_range_delta_m": 5.0,
        "max_same_label_3d_distance_m": 1.0,
        "diagnostic_frames": frames,
        "policy_verified_frames": frames,
        "sensor_accounting_verified_frames": frames,
        "merge_accounting_verified_frames": frames,
        "recovered_observed_pixels_total": 150,
        "hash_voxels_total": 600,
        "hash_voxels_maximum": 20,
        "exact_distance_checks_total": 900,
        "exact_distance_checks_maximum": 30,
        "merged_recovered_input_points_total": 150,
        "cleanup_retained_recovered_points_total": 140,
        "cleanup_reclassified_recovered_points_total": 10,
        "activated": True,
        "per_sensor": per_sensor,
    }


def replay_report() -> dict:
    return {
        "schema_version": stage_a_acceptance.STAGE_A_SUMMARY_SCHEMA_VERSION,
        "accepted": True,
        "vertical_ground_cleanup": vertical_cleanup_report(100),
        "input_adapter": {
            "all_verified": True,
            "input_existence_probability_policy": (
                "sdk_existence_probability_minimum_uint8"
            ),
            "minimum_existence_probability_uint8": 128,
            "diagnostic_frames": 100,
            "policy_verified_frames": 100,
            "accounting_verified_frames": 100,
            "rejected_existence_probability_points_total": 3000,
            "rejection_activated": True,
        },
        "paper_semantics": {
            "all_verified": True,
            "pixel_collision_policy": (
                "highest_reflectance_unique_return"
            ),
            "column_hole_fill_policy": (
                "nearest_same_column_non_empty_arithmetic_mean"
            ),
            "ground_pair_observability_policy": (
                "minimum_3d_connecting_vector_distance"
            ),
            "minimum_ground_pair_distance_m": 0.005,
            "diagnostic_frames": 100,
            "observability_verified_frames": 100,
            "observed_ground_pairs_below_minimum_distance_total": 9000,
            "observed_ground_pair_guard_fraction_p95": 0.003,
            "observed_ground_pair_guard_fraction_maximum": 0.005,
            "ground_guard_zero_support_observed_pixels_total": 0,
        },
        "acceptance_scope": {
            "perception_quality_ground_truth_evaluated": False
        },
    }


def broad_replay_report(source: str = "/tmp/broad") -> dict:
    return {
        "schema_version": stage_a_acceptance.STAGE_A_SUMMARY_SCHEMA_VERSION,
        "accepted": True,
        "source_bag": {
            "path": source,
            "storage_identifier": "mcap",
        },
        "data_flow": {
            "diagnostic_observations_deserialized": 600,
            "processed_sets": 600,
            "processing_errors": 0,
            "processing_queue_drops": 0,
            "error_diagnostic_messages": 0,
        },
        "topic_counts": {
            "all_recorded_topics": {
                "/lidar_detection/clustered_non_ground_points": 600,
                "/lidar_detection/segmentation_diagnostics": 600,
            }
        },
        "vertical_ground_cleanup": vertical_cleanup_report(600),
        "ngrir_observed_recovery": ngrir_recovery_report(600),
        "input_adapter": {
            "all_verified": True,
            "input_existence_probability_policy": (
                "sdk_existence_probability_minimum_uint8"
            ),
            "minimum_existence_probability_uint8": 128,
            "diagnostic_frames": 600,
            "policy_verified_frames": 600,
            "accounting_verified_frames": 600,
            "rejected_existence_probability_points_total": 15000,
            "rejection_activated": True,
        },
        "paper_semantics": {
            "all_verified": True,
            "pixel_collision_policy": (
                "highest_reflectance_unique_return"
            ),
            "column_hole_fill_policy": (
                "nearest_same_column_non_empty_arithmetic_mean"
            ),
            "accounting_verified_frames": 600,
            "diagnostic_frames": 600,
            "observability_verified_frames": 600,
            "ground_pair_observability_policy": (
                "minimum_3d_connecting_vector_distance"
            ),
            "minimum_ground_pair_distance_m": 0.005,
            "observed_ground_pairs_below_minimum_distance_total": 190000,
            "observed_ground_pair_guard_fraction_p95": 0.0097,
            "observed_ground_pair_guard_fraction_maximum": 0.0171,
            "ground_guard_zero_support_observed_pixels_total": 0,
        },
        "acceptance_scope": {
            "perception_quality_ground_truth_evaluated": False
        },
        "failures": [],
    }


def input_bag_metadata_summary(path: str, *, decoded: bool) -> dict:
    if decoded:
        start_ns = 20_000_000_000
        duration_ns = 1_632_600_000_000
        topics = {
            topic: {
                "message_count": 16_327,
                "message_type": "sensor_msgs/msg/PointCloud2",
                "serialization_format": "cdr",
            }
            for topic in stage_a_acceptance.LIDAR_TOPICS.values()
        }
        message_count = 48_981
    else:
        start_ns = 0
        duration_ns = 2_000_000_000_000
        topic_types = {
            "/localization/global/odom": "nav_msgs/msg/Odometry",
            "/bmp/actual_path": "nav_msgs/msg/Path",
            "/bmp/left_boundary": "nav_msgs/msg/Path",
            "/bmp/right_boundary": "nav_msgs/msg/Path",
        }
        topics = {
            topic: {
                "message_count": 10_000,
                "message_type": message_type,
                "serialization_format": "cdr",
            }
            for topic, message_type in topic_types.items()
        }
        message_count = 40_000
    return {
        "uri": str(Path(path).resolve()),
        "storage_identifier": "mcap",
        "start_ns": start_ns,
        "duration_ns": duration_ns,
        "end_ns": start_ns + duration_ns,
        "message_count": message_count,
        "topics": topics,
    }


def resolved_timing_fixture(
    raw: str,
    decoded: str,
    windows: list[dict],
) -> tuple[dict, list[dict]]:
    result = stage_a_acceptance._recompute_capture_timing(
        input_bag_metadata_summary(raw, decoded=False),
        input_bag_metadata_summary(decoded, decoded=True),
        windows,
    )
    assert result is not None
    return result


def capture_report(
    *,
    source: str,
    raw: str,
    decoded: str,
    config_path: str,
    config_sha256: str,
) -> dict:
    windows = [
        {
            "decoded_offset_s": float(index * 100),
            "duration_s": 12.0,
        }
        for index in range(5)
    ]
    timing_contract, resolved_windows = resolved_timing_fixture(
        raw, decoded, windows
    )
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "accepted": True,
        "output_bag": source,
        "windows": resolved_windows,
        "inputs": {
            "raw_bag": raw,
            "decoded_bag": decoded,
            "timing_contract": timing_contract,
        },
        "topic_counts": {
            "/lidar_detection/clustered_non_ground_points": 600,
            "/lidar_detection/segmentation_diagnostics": 600,
            "/lidar_detection/segmentation_latency_ms": 600,
            "/lidar_detection/segmented_points": 120,
            "/lidar_detection/non_ground_points": 120,
            "/lidar_detection/cluster_markers": 120,
        },
        "runtime_binding": {
            "stage_a_parameter_overrides": {},
            "segmentation_config": {
                "selection": "explicit_override",
                "resolved_path": config_path,
                "sha256": config_sha256,
            },
            "vehicle_detection_config": {
                "selection": "installed_launch_default",
                "resolved_path": None,
            },
            "runtime_package": {
                "executables": {
                    "segmentation_node": {
                        "resolved_path": "/tmp/segmentation_node",
                        "sha256": "c" * 64,
                    }
                }
            },
            "launch_command": [
                "ros2",
                "launch",
                "lidar_detection",
                "laguna_detection.launch.py",
                "use_sim_time:=true",
                f"stage_a_params_file:={Path(config_path).resolve()}",
            ],
        },
    }


def ground_capture_report(
    role: str,
    *,
    source_bag: str,
    executable_path: str,
    executable_sha256: str,
    config_path: str,
    config_sha256: str,
    raw_bag: str = "/tmp/run2-raw.mcap",
    output_bag: str | None = None,
) -> dict:
    override = 0.005 if role == "guarded" else 0.0
    windows = [{"decoded_offset_s": 214.0, "duration_s": 4.0}]
    timing_contract, resolved_windows = resolved_timing_fixture(
        raw_bag, source_bag, windows
    )
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "accepted": True,
        "output_bag": output_bag or f"/tmp/ground-pair-{role}",
        "inputs": {
            "raw_bag": raw_bag,
            "decoded_bag": source_bag,
            "timing_contract": timing_contract,
        },
        "windows": resolved_windows,
        "runtime_binding": {
            "segmentation_config": {
                "selection": "explicit_override",
                "resolved_path": config_path,
                "sha256": config_sha256,
            },
            "vehicle_detection_config": {
                "selection": "installed_launch_default",
                "resolved_path": None,
            },
            "stage_a_parameter_overrides": {
                "segmentation.minimum_ground_pair_distance_m": override,
            },
            "runtime_package": {
                "executables": {
                    "segmentation_node": {
                        "resolved_path": executable_path,
                        "sha256": executable_sha256,
                    }
                }
            },
            "launch_command": [
                "ros2",
                "launch",
                "lidar_detection",
                "laguna_detection.launch.py",
                "use_sim_time:=true",
                f"stage_a_params_file:={Path(config_path).resolve()}",
                f"minimum_ground_pair_distance_m_override:={override!r}",
            ],
        },
    }


def ground_pair_report(
    *,
    source_bag: str = "/tmp/run2-decoded",
    executable_path: str = "/tmp/segmentation_node",
    executable_sha256: str = "c" * 64,
    config_path: str | None = None,
    config_sha256: str = "d" * 64,
    artifact_hashes: dict[str, str] | None = None,
    capture_hashes: dict[str, str] | None = None,
    raw_bag: str = "/tmp/run2-raw.mcap",
) -> dict:
    baseline_hash = "a" * 64
    config_path = config_path or str(
        (ROOT / "config" / "laguna_segmentation.yaml").resolve()
    )
    artifact_hashes = artifact_hashes or {
        "zero_threshold_reference": "6" * 64,
        "baseline": "7" * 64,
        "guarded": "8" * 64,
    }
    capture_hashes = capture_hashes or {
        "zero_threshold_reference": "1" * 64,
        "baseline": "2" * 64,
        "guarded": "3" * 64,
    }
    cohort_capture = ground_capture_report(
        "baseline",
        source_bag=source_bag,
        executable_path=executable_path,
        executable_sha256=executable_sha256,
        config_path=config_path,
        config_sha256=config_sha256,
        raw_bag=raw_bag,
    )
    cohort_payload = {
        "raw_bag": cohort_capture["inputs"]["raw_bag"],
        "decoded_bag": cohort_capture["inputs"]["decoded_bag"],
        "window": cohort_capture["windows"][0],
        "timing_contract": cohort_capture["inputs"]["timing_contract"],
    }
    cohort_sha256 = hashlib.sha256(
        json.dumps(
            cohort_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    qos_path = (
        ROOT / "config" / "laguna_replay_reliable_qos.yaml"
    ).resolve()
    return {
        "schema_version": 2,
        "artifact_kind": "stage_a_ground_pair_observability_ab",
        "accepted": True,
        "paired_frames": 40,
        "first_stamp_ns": 100,
        "last_stamp_ns": 4000,
        "temporal_contract": copy.deepcopy(
            stage_a_acceptance.GROUND_PAIR_TEMPORAL_CONTRACT
        ),
        "source_window": {
            "source_bag": source_bag,
            "start_offset_s": 214.0,
            "duration_s": 4.0,
            "metadata_sha256": "4" * 64,
            "mcap_files": [
                {"name": "decoded.mcap", "size_bytes": 123}
            ],
            "qos_profile": str(qos_path),
            "qos_profile_sha256": hashlib.sha256(
                qos_path.read_bytes()
            ).hexdigest(),
            "topics": list(stage_a_acceptance.LIDAR_TOPICS.values()),
        },
        "runtime_provenance": {
            "segmentation_executable": {
                "path": executable_path,
                "sha256": executable_sha256,
            },
            "canonical_config": {
                "path": config_path,
                "sha256": config_sha256,
            },
            "artifacts": {
                name: {
                    "path": f"/tmp/ground-pair-{name}",
                    "manifest_sha256": digest,
                    "ground_pair_distance_m_override": (
                        0.005 if name == "guarded" else 0.0
                    ),
                }
                for name, digest in artifact_hashes.items()
            },
            "capture_reports": {
                "cohort_sha256": cohort_sha256,
                "raw_bag": raw_bag,
                "decoded_bag": source_bag,
                "start_offset_s": 214.0,
                "duration_s": 4.0,
                "reports": {
                    role: {
                        "path": f"/tmp/ground-pair-{role}-capture.json",
                        "sha256": capture_hashes[role],
                        "output_bag": f"/tmp/ground-pair-{role}",
                        "ground_pair_distance_m_override": (
                            0.005 if role == "guarded" else 0.0
                        ),
                    }
                    for role in (
                        "zero_threshold_reference",
                        "baseline",
                        "guarded",
                    )
                },
            },
        },
        "thresholds": {
            "minimum_frames": 40,
            "baseline_distance_m": 0.0,
            "guarded_distance_m": 0.005,
            "maximum_guard_p95_fraction": 0.01,
            "maximum_guard_fraction": 0.02,
            "maximum_changed_xyz_p95_fraction": 0.01,
            "maximum_changed_xyz_fraction": 0.02,
            "maximum_zero_support_pixels": 0,
        },
        "metrics": {
            "guard_fraction_p95": 0.003,
            "guard_fraction_maximum": 0.006,
            "changed_xyz_fraction_p95": 0.004,
            "changed_xyz_fraction_maximum": 0.007,
            "zero_support_pixels": 0,
            "per_sensor": {
                "front": {
                    "observed_guarded_pairs": 10,
                    "zero_support_pixels": 0,
                },
                "left": {
                    "observed_guarded_pairs": 5,
                    "zero_support_pixels": 0,
                },
                "right": {
                    "observed_guarded_pairs": 20,
                    "zero_support_pixels": 0,
                },
            },
        },
        "cloud_data_sequence_sha256": {
            "baseline": baseline_hash,
            "guarded": "b" * 64,
        },
        "zero_threshold_repeatability": {
            "accepted": True,
            "paired_frames": 40,
            "same_semantic_stamp_cohort": True,
            "bit_for_bit_cloud_data_identical": True,
            "mismatched_cloud_stamps": [],
            "cloud_data_sequence_sha256": {
                "reference": baseline_hash,
                "current": baseline_hash,
            },
            "failures": [],
        },
        "checks": {
            "zero_threshold_bit_for_bit_repeatability": True,
            "same_semantic_stamp_cohort": True,
            "minimum_paired_frames": True,
            "guard_p95_fraction": True,
            "guard_maximum_fraction": True,
            "changed_xyz_p95_fraction": True,
            "changed_xyz_maximum_fraction": True,
            "zero_support_pixels": True,
            "diagnostic_contract": True,
        },
        "failures": [],
    }


def frozen_normal_parameters(
    variant: str = "default", *, query_workers: int = 4
) -> dict:
    return {
        **copy.deepcopy(
            stage_a_acceptance.NORMAL_SENSITIVITY_SEMANTIC_PARAMETERS[variant]
        ),
        "query_batch_size": 20_000,
        "query_workers": query_workers,
    }


def normal_report(
    *,
    coverage: float = 0.93,
    tpr: float = 0.78,
    ppv: float = 0.92,
    f1: float = 0.84,
    source: str = "/tmp/broad",
    variant: str | None = None,
    frames: int = 100,
    parameters: dict | None = None,
) -> dict:
    def score(multiplier: int = 1) -> dict:
        tp = 780 * multiplier
        fn = 220 * multiplier
        fp = 68 * multiplier
        tn = 932 * multiplier
        evaluated = tp + fn + fp + tn
        eligible = 2_151 * multiplier
        return {
            "eligible_points": eligible,
            "evaluated_points": evaluated,
            "reference_ground_points": tn + fp,
            "reference_non_ground_points": tp + fn,
            "predicted_invalid_points": 0,
            "confusion": {
                "true_positive": tp,
                "false_negative": fn,
                "false_positive": fp,
                "true_negative": tn,
            },
            "coverage": evaluated / eligible,
            "positive_class": "non_ground",
            "ppv": tp / (tp + fp),
            "tpr": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }

    frames_report = []
    for index in range(frames):
        by_sensor = {sensor: score() for sensor in ("0", "1", "2")}
        frames_report.append(
            {
                "stamp_ns": 1_000_000_000 + index * 100_000_000,
                "by_sensor": by_sensor,
                "overall": score(3),
            }
        )
    overall = score(frames * 3)
    by_sensor_aggregate = {
        sensor: score(frames) for sensor in ("0", "1", "2")
    }
    if coverage != 0.93:
        overall["coverage"] = coverage
    if tpr != 0.78:
        overall["tpr"] = tpr
    if ppv != 0.92:
        overall["ppv"] = ppv
    if f1 != 0.84:
        overall["f1"] = f1
    return {
        "schema_version": 1,
        "source_bag": {
            "evaluated_messages": frames,
            "path": source,
        },
        "parameters": parameters
        if parameters is not None
        else {"variant": variant if variant is not None else f"f1-{f1:.6f}"},
        "method": {
            "is_human_labelled_ground_truth": False,
            "uses_prediction_to_construct_reference": False,
            "ignored_prediction_fields": ["label"],
        },
        "aggregate": {
            "overall": overall,
            "by_sensor": by_sensor_aggregate,
        },
        "frames": frames_report,
    }


def opponent_frame(index: int, *, usable: bool) -> dict:
    roi_points = 1_000 if usable else 50
    non_ground_roi_points = 800 if usable else 40
    return {
        "stamp_ns": 1_000_000_000 + index * 100_000_000,
        "stamp_s": 1.0 + index * 0.1,
        "frame_id": "base_link",
        "point_time_alignment": {
            "total_points": 1_000,
            "valid_relative_time_points": 1_000,
            "invalid_relative_time_points": 0,
            "non_finite_relative_time_points": 0,
            "future_relative_time_points": 0,
            "too_old_relative_time_points": 0,
            "timestamp_overflow_points": 0,
            "target_reference_aligned_points": 1_000,
            "target_reference_rejected_points": 0,
            "target_no_samples_points": 0,
            "target_unbracketed_points": 0,
            "target_bracket_gap_points": 0,
            "target_non_positive_bracket_points": 0,
            "target_invalid_pose_points": 0,
            "ego_reference_unavailable_points": 0,
            "target_reference_alignment_fraction_all_points": 1.0,
            "target_reference_alignment_fraction_valid_timestamps": 1.0,
            "maximum_accepted_target_bracket_gap_s": 0.1,
            "minimum_relative_time_s": -0.1,
            "maximum_relative_time_s": 0.0,
        },
        "geometry": {
            "total_points": 1_000,
            "finite_xyz_points": 1_000,
            "non_finite_xyz_points": 0,
        },
        "metrics": (
            {
                "usable": True,
                "unusable_reason": None,
                "eligible_points": 1_000,
                "excluded_target_unaligned_points": 0,
                "roi_points": roi_points,
                "non_ground_roi_points": non_ground_roi_points,
                "non_ground_coverage": 0.8,
                "significant_cluster_point_threshold": 40,
                "dominant_share": 0.8,
                "significant_vehicle_cluster_count": 2,
                "dominant_label": 7,
                "dominant_roi_points": 640,
                "dominant_cluster_total_points": 650,
                "dominant_cluster_extent_x_m": 4.0,
                "dominant_cluster_extent_y_m": 2.0,
                "dominant_cluster_outside_inflated_prism_fraction": 0.05,
                "probable_mix": False,
                "probable_mix_reasons": [],
            }
            if usable
            else {
                "usable": False,
                "unusable_reason": "insufficient_roi_points",
                "eligible_points": 1_000,
                "excluded_target_unaligned_points": 0,
                "roi_points": roi_points,
                "non_ground_roi_points": non_ground_roi_points,
                "non_ground_coverage": 0.8,
                "significant_vehicle_cluster_count": 0,
                "significant_cluster_point_threshold": None,
                "dominant_label": None,
                "dominant_roi_points": 0,
                "dominant_share": None,
                "dominant_cluster_total_points": 0,
                "dominant_cluster_extent_x_m": None,
                "dominant_cluster_extent_y_m": None,
                "dominant_cluster_outside_inflated_prism_fraction": None,
                "probable_mix": False,
                "probable_mix_reasons": [],
            }
        ),
        "usable": usable,
        "rejection_reason": None if usable else "insufficient_roi_points",
    }


def opponent_report(
    *,
    source: str = "/tmp/broad",
    raw: str = "/tmp/raw",
    frame_count: int = 100,
) -> dict:
    usable_count = frame_count // 2 + 1
    frames = [
        opponent_frame(index, usable=index < usable_count)
        for index in range(frame_count)
    ]
    total_points = frame_count * 1_000
    rejected_frames = frame_count - usable_count
    hard_checks = {
        "invalid_point_timestamps": {
            "actual": 0,
            "operator": "<=",
            "threshold": 0,
            "passed": True,
        },
        "invalid_point_geometry": {
            "actual": 0,
            "operator": "<=",
            "threshold": 0,
            "passed": True,
        },
        "reference_alignment_fraction": {
            "actual": 1.0,
            "operator": ">=",
            "threshold": 0.5,
            "passed": True,
        },
        "usable_frames": {
            "actual": usable_count,
            "operator": ">=",
            "threshold": 10,
            "passed": True,
        },
        "median_non_ground_coverage": {
            "actual": 0.8,
            "operator": ">=",
            "threshold": 0.5,
            "passed": True,
        },
        "p90_significant_vehicle_clusters": {
            "actual": 2.0,
            "operator": "<=",
            "threshold": 3.0,
            "passed": True,
        },
        "maximum_dominant_extent_x_m": {
            "actual": 4.0,
            "operator": "<=",
            "threshold": 8.0,
            "passed": True,
        },
        "maximum_dominant_extent_y_m": {
            "actual": 2.0,
            "operator": "<=",
            "threshold": 4.0,
            "passed": True,
        },
        "maximum_dominant_outside_fraction": {
            "actual": 0.05,
            "operator": "<=",
            "threshold": 0.1,
            "passed": True,
        },
        "probable_mix_frames": {
            "actual": 0,
            "operator": "<=",
            "threshold": 0,
            "passed": True,
        },
    }
    return {
        "schema_version": stage_a_acceptance.OPPONENT_PROXY_SCHEMA_VERSION,
        "verdict": "PASS",
        "proxy_not_point_ground_truth": True,
        "methodology": {
            "target_reference_usage": (
                stage_a_acceptance.OPPONENT_TARGET_REFERENCE_USAGE
            )
        },
        "inputs": {
            "stage_a_bag": source,
            "raw_bag": raw,
            "stage_a_topic": "/lidar_detection/segmented_points",
            "target_topic": "/perception/tracked_objects",
            "ego_odom_topic": "/localization/global/odom",
        },
        "acceptance": {
            "passed": True,
            "checks": hard_checks,
            "failures": [],
        },
        "aggregate": {
            "total_stage_a_frames": frame_count,
            "reference_aligned_frames": frame_count,
            "reference_alignment_fraction": 1.0,
            "usable_frames": usable_count,
            "rejected_frames": rejected_frames,
            "rejection_counts": {
                "insufficient_roi_points": rejected_frames
            },
            "reference_aligned_frame_definition": (
                stage_a_acceptance.OPPONENT_REFERENCE_ALIGNED_FRAME_DEFINITION
            ),
            "point_time_alignment": {
                "total_points": total_points,
                "valid_relative_time_points": total_points,
                "invalid_relative_time_points": 0,
                "non_finite_relative_time_points": 0,
                "future_relative_time_points": 0,
                "too_old_relative_time_points": 0,
                "timestamp_overflow_points": 0,
                "target_reference_aligned_points": total_points,
                "target_reference_rejected_points": 0,
                "target_no_samples_points": 0,
                "target_unbracketed_points": 0,
                "target_bracket_gap_points": 0,
                "target_non_positive_bracket_points": 0,
                "target_invalid_pose_points": 0,
                "ego_reference_unavailable_points": 0,
                "target_reference_alignment_fraction_all_points": 1.0,
                "target_reference_alignment_fraction_valid_timestamps": 1.0,
                "maximum_accepted_target_bracket_gap_s": 0.1,
                "minimum_relative_time_s": -0.1,
                "maximum_relative_time_s": 0.0,
            },
            "geometry": {
                "total_points": total_points,
                "finite_xyz_points": total_points,
                "non_finite_xyz_points": 0,
            },
            "probable_mix_frames": 0,
            "non_ground_coverage": {
                "median": 0.8,
                "p10": 0.8,
                "minimum": 0.8,
            },
            "dominant_share": {
                "acceptance_role": "advisory_only",
                "median": 0.8,
                "p10": 0.8,
                "minimum": 0.8,
            },
            "significant_vehicle_cluster_count": {
                "median": 2.0,
                "p90": 2.0,
                "maximum": 2.0,
            },
            "dominant_cluster_extent_x_m": {
                "median": 4.0,
                "p90": 4.0,
                "maximum": 4.0,
            },
            "dominant_cluster_extent_y_m": {
                "median": 2.0,
                "p90": 2.0,
                "maximum": 2.0,
            },
            "dominant_cluster_outside_inflated_prism_fraction": {
                "median": 0.05,
                "p90": 0.05,
                "maximum": 0.05,
            },
        },
        "configuration": {
            "target_id": 10,
            "cg_offset_x_m": 1.248,
            "maximum_capture_span_s": 0.120,
            "prism": dict(stage_a_acceptance.OPPONENT_EXPECTED_PRISM),
            "thresholds": dict(
                stage_a_acceptance.OPPONENT_EXPECTED_THRESHOLDS
            ),
        },
        "frames": frames,
    }


def accepted_report(
    *,
    ground_pair: dict | None = None,
    replay: dict | None = None,
    broad_replay: dict | None = None,
    opponent: dict | None = None,
    **normal_overrides,
) -> dict:
    primary = normal_report(**normal_overrides)
    return stage_a_acceptance.assess(
        {
            "stage_a_passed": True,
            # A missing/bad Stage B map must not contaminate the Stage A gate.
            "map": {"failures": ["not relevant to Stage A"]},
        },
        replay if replay is not None else replay_report(),
        (
            broad_replay
            if broad_replay is not None
            else broad_replay_report()
        ),
        primary,
        [
            normal_report(variant=f"sensitivity-{index}")
            for index in range(5)
        ],
        opponent if opponent is not None else opponent_report(),
        ground_pair if ground_pair is not None else ground_pair_report(),
    )


def assumption_report(decoded_bag: str) -> dict:
    dataset_id = (
        "laguna_jul26_run2"
        if "run2" in decoded_bag
        else "laguna_jul26_run1"
    )
    topics = {}
    samples = {}
    fields = {
        name: {"offset": index, "datatype": 7, "count": 1}
        for index, name in enumerate(
            stage_a_acceptance.ASSUMPTION_REQUIRED_FIELDS
        )
    }
    for sensor, topic in stage_a_acceptance.LIDAR_TOPICS.items():
        topics[topic] = {
            "message_count": 16_327,
            "type": "sensor_msgs/msg/PointCloud2",
        }
        samples[topic] = [
            {
                "frame_id": f"luminar_{sensor}",
                "field_layout": copy.deepcopy(fields),
                "schema_failures": [],
            }
        ]
    return {
        "contract": "Laguna Jul26 Stage A three-LiDAR",
        "stage_a_passed": True,
        "passed": True,
        "verdict": "PASS",
        "stage_gates": {
            "stage_a": {
                "required_audits": ["perception_ws", "urdf", "bag"],
                "excluded_later_stage_audits": ["map"],
                "passed": True,
                "verdict": "PASS",
                "failures_by_audit": {},
            }
        },
        "bag": {
            "uri": decoded_bag,
            "message_count": 48_981,
            "failures": [],
            "topics": topics,
            "samples": samples,
        },
        "perception_ws": {
            "decoder_path": str(
                stage_a_acceptance.EXPECTED_PERCEPTION_WS_DECODER_PATH
            ),
            "decoder_sha256": (
                stage_a_acceptance.EXPECTED_PERCEPTION_WS_DECODER_SHA256
            ),
            "decode_config_path": str(
                stage_a_acceptance.EXPECTED_DECODE_CONFIG_PATHS[dataset_id]
            ),
            "decode_config_sha256": "8" * 64,
            "failures": [],
        },
        "urdf": {
            "path": str(stage_a_acceptance.EXPECTED_AV24_URDF_PATH),
            "sha256": "7" * 64,
            "failures": [],
            "joints": {
                "luminar_front_joint": {
                    "xyz": [2.222, 0.005, 0.448],
                    "rpy": [0.0, 0.0, 0.0],
                },
                "luminar_left_joint": {
                    "xyz": [1.564, 0.149, 0.535],
                    "rpy": [0.0, 0.0, 1.9634954],
                },
                "luminar_right_joint": {
                    "xyz": [1.574, -0.153, 0.535],
                    "rpy": [0.0, 0.0, -1.9634954],
                },
            }
        },
    }


def cross_dataset_manifest_and_evidence() -> tuple[dict, dict]:
    config_path = str((ROOT / "config" / "laguna_segmentation.yaml").resolve())
    config_hash = "d" * 64
    manifest = {
        "schema_version": stage_a_acceptance.ACCEPTANCE_MANIFEST_SCHEMA_VERSION,
        "artifact_kind": (
            "stage_a_laguna_cross_dataset_acceptance_manifest"
        ),
        "cohort": {
            "version": "laguna_jul26_run2_run1_v1",
            "replay_frames_per_dataset": 600,
            "visualization_frames_per_dataset": 120,
            "windows_per_dataset": 5,
            "frames_per_window": 120,
            "window_duration_s": 12.0,
        },
        "canonical_config": {
            "path": config_path,
            "sha256": config_hash,
        },
        "ngrir_observed_recovery": {
            "enabled": True,
            "max_range_delta_m": 5.0,
            "max_same_label_3d_distance_m": 1.0,
        },
        "vertical_ground_cleanup": {
            "enabled": True,
            "minimum_vertical_span_m": 0.03,
            "maximum_ground_height_m": 0.40,
            "minimum_elevated_cluster_points": 3,
        },
        "tooling": {
            name: {
                "path": str((ROOT / relative_path).resolve()),
                "sha256": "e" * 64,
            }
            for name, relative_path in (
                stage_a_acceptance.REQUIRED_TOOLING_PATHS.items()
            )
        },
        "shared_evidence": {
            "ground_pair_audit": {
                "path": "/tmp/ground-pair",
                "sha256": "b" * 64,
            },
            "ground_pair_dataset_id": "laguna_jul26_run2",
        },
        "datasets": [],
    }
    evidence = {
        "canonical_config_values": {
            "enabled": True,
            "max_range_delta_m": 5.0,
            "max_same_label_3d_distance_m": 1.0,
        },
        "canonical_vertical_ground_cleanup": {
            "enabled": True,
            "minimum_vertical_span_m": 0.03,
            "maximum_ground_height_m": 0.40,
            "minimum_elevated_cluster_points": 3,
        },
        "canonical_extrinsics": {
            "front": {
                "xyz": [2.222, 0.005, 0.448],
                "rpy": [0.0, 0.0, 0.0],
            },
            "left": {
                "xyz": [1.564, 0.149, 0.535],
                "rpy": [0.0, 0.0, 1.9634954084936207],
            },
            "right": {
                "xyz": [1.574, -0.153, 0.535],
                "rpy": [0.0, 0.0, -1.9634954084936207],
            },
        },
        "ground_artifact_manifest_hashes": {
            "zero_threshold_reference": "6" * 64,
            "baseline": "7" * 64,
            "guarded": "8" * 64,
        },
        "ground_capture_report_hashes": {
            "zero_threshold_reference": "1" * 64,
            "baseline": "2" * 64,
            "guarded": "3" * 64,
        },
        "ground_capture_reports": {},
        "ground_source_window_observed": {
            "source_bag": "/tmp/run2-decoded",
            "metadata_sha256": "4" * 64,
            "mcap_files": [
                {"name": "decoded.mcap", "size_bytes": 123}
            ],
            "qos_profile": str(
                (
                    ROOT
                    / "config"
                    / "laguna_replay_reliable_qos.yaml"
                ).resolve()
            ),
            "qos_profile_sha256": hashlib.sha256(
                (
                    ROOT
                    / "config"
                    / "laguna_replay_reliable_qos.yaml"
                ).read_bytes()
            ).hexdigest(),
            "topics": list(stage_a_acceptance.LIDAR_TOPICS.values()),
        },
        "runtime_executable_hashes": {
            "laguna_jul26_run2": "c" * 64,
            "laguna_jul26_run1": "c" * 64,
        },
        "ground_executable_hash": "c" * 64,
        "bag_artifact_manifest_hashes": {},
        "input_bag_metadata_summaries": {},
        "assumption_source_hashes": {},
        "output_bag_semantic_stamps": {},
        "datasets": {},
    }
    sensitivity_parameters = [
        {"variant": name}
        for name in ("default", "looser", "strict", "n16_r2", "n32_r3")
    ]
    for dataset_id, suffix in (
        ("laguna_jul26_run2", "run2"),
        ("laguna_jul26_run1", "run1"),
    ):
        source = f"/tmp/{suffix}-stage-a"
        raw = f"/tmp/{suffix}-raw.mcap"
        decoded = f"/tmp/{suffix}-decoded"
        manifest["datasets"].append(
            {
                "dataset_id": dataset_id,
                "expected_raw_bag": raw,
                "expected_decoded_bag": decoded,
                "bag_artifacts": {
                    "raw": {
                        "path": raw,
                        "manifest_sha256": "9" * 64,
                    },
                    "decoded": {
                        "path": decoded,
                        "manifest_sha256": "a" * 64,
                    },
                    "output": {
                        "path": source,
                        "manifest_sha256": "f" * 64,
                    },
                },
                "assumptions": {
                    "path": f"/tmp/{suffix}-assumptions.json",
                    "sha256": "0" * 64,
                },
                "capture_report": {
                    "path": f"/tmp/{suffix}-capture.json",
                    "sha256": "1" * 64,
                },
                "summary": {
                    "path": f"/tmp/{suffix}-summary.json",
                    "sha256": "2" * 64,
                },
                "normal_primary": {
                    "path": f"/tmp/{suffix}-normal.json",
                    "sha256": "3" * 64,
                },
                "normal_sensitivity": [
                    {
                        "path": f"/tmp/{suffix}-sensitivity-{index}.json",
                        "sha256": "4" * 64,
                    }
                    for index in range(5)
                ],
                "opponent": {
                    "path": f"/tmp/{suffix}-opponent.json",
                    "sha256": "5" * 64,
                },
            }
        )
        evidence["bag_artifact_manifest_hashes"][dataset_id] = {
            "raw": "9" * 64,
            "decoded": "a" * 64,
            "output": "f" * 64,
        }
        evidence["input_bag_metadata_summaries"][dataset_id] = {
            "raw": input_bag_metadata_summary(raw, decoded=False),
            "decoded": input_bag_metadata_summary(decoded, decoded=True),
        }
        evidence["assumption_source_hashes"][dataset_id] = {
            "decoder": (
                stage_a_acceptance.EXPECTED_PERCEPTION_WS_DECODER_SHA256
            ),
            "decode_config": "8" * 64,
            "urdf": "7" * 64,
        }
        evidence["output_bag_semantic_stamps"][dataset_id] = [
            1_000_000_000 + index * 100_000_000
            for index in range(120)
        ]
        evidence["datasets"][dataset_id] = {
            "assumptions": assumption_report(decoded),
            "capture_report": capture_report(
                source=source,
                raw=raw,
                decoded=decoded,
                config_path=config_path,
                config_sha256=config_hash,
            ),
            "summary": broad_replay_report(source),
            "normal_primary": normal_report(
                source=source,
                frames=120,
                parameters=frozen_normal_parameters(
                    "default", query_workers=-1
                ),
            ),
            "normal_sensitivity": [
                normal_report(
                    source=source,
                    frames=120,
                    parameters=frozen_normal_parameters(
                        parameters["variant"], query_workers=4
                    ),
                )
                for parameters in sensitivity_parameters
            ],
            "opponent": opponent_report(
                source=source, raw=raw, frame_count=120
            ),
        }
    evidence["ground_pair_audit"] = ground_pair_report(
        source_bag="/tmp/run2-decoded",
        executable_path="/tmp/segmentation_node",
        executable_sha256="c" * 64,
        config_path=config_path,
        config_sha256=config_hash,
        artifact_hashes=evidence["ground_artifact_manifest_hashes"],
        capture_hashes=evidence["ground_capture_report_hashes"],
    )
    evidence["ground_capture_reports"] = {
        role: ground_capture_report(
            role,
            source_bag="/tmp/run2-decoded",
            executable_path="/tmp/segmentation_node",
            executable_sha256="c" * 64,
            config_path=config_path,
            config_sha256=config_hash,
        )
        for role in (
            "zero_threshold_reference",
            "baseline",
            "guarded",
        )
    }
    return manifest, evidence


def test_all_independent_evidence_passes_without_stage_b_map():
    report = accepted_report()

    assert (
        report["schema_version"]
        == stage_a_acceptance.SINGLE_DATASET_ACCEPTANCE_SCHEMA_VERSION
    )
    assert report["accepted"] is True
    assert report["failures"] == []
    assert report["evidence_scope"]["human_labelled_ground_truth_available"] is False
    assert report["checks"]["stage_a_input_contract"]["passed"] is True
    assert report["checks"]["normal_sensor_count"]["actual"] == 3
    assert (
        report["checks"][
            "ground_pair_zero_threshold_bit_for_bit_cloud_data"
        ]["passed"]
        is True
    )
    assert (
        report["checks"]["ground_pair_guard_p95_fraction"]["passed"]
        is True
    )


def test_versioned_run2_run1_cross_dataset_cohort_passes():
    manifest, evidence = cross_dataset_manifest_and_evidence()

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert (
        report["schema_version"]
        == stage_a_acceptance.CROSS_DATASET_ACCEPTANCE_SCHEMA_VERSION
    )
    assert report["accepted"] is True
    assert set(report["datasets"]) == {
        "laguna_jul26_run2",
        "laguna_jul26_run1",
    }
    assert all(dataset["accepted"] for dataset in report["datasets"].values())


@pytest.mark.parametrize(
    ("mutation", "failed_check"),
    [
        (
            lambda manifest, evidence: evidence["datasets"][
                "laguna_jul26_run2"
            ]["capture_report"]["inputs"].__setitem__(
                "raw_bag", "relative/run2-raw.mcap"
            ),
            "laguna_jul26_run2.capture_raw_bag_absolute",
        ),
        (
            lambda manifest, evidence: evidence["datasets"][
                "laguna_jul26_run2"
            ]["capture_report"]["inputs"].__setitem__(
                "decoded_bag", "relative/run2-decoded"
            ),
            "laguna_jul26_run2.capture_decoded_bag_absolute",
        ),
        (
            lambda manifest, evidence: evidence["datasets"][
                "laguna_jul26_run1"
            ]["capture_report"]["inputs"]["timing_contract"][
                "raw"
            ].__setitem__("uri", "/tmp/wrong-raw.mcap"),
            "laguna_jul26_run1.capture_raw_bag_matches_timing_contract",
        ),
        (
            lambda manifest, evidence: next(
                entry
                for entry in manifest["datasets"]
                if entry["dataset_id"] == "laguna_jul26_run1"
            ).__setitem__("expected_decoded_bag", "/tmp/wrong-decoded"),
            "laguna_jul26_run1.capture_matches_manifest_decoded_bag",
        ),
    ],
)
def test_dataset_bag_paths_are_absolute_and_manifest_bound(
    mutation, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    mutation(manifest, evidence)

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def _forge_capture_raw_epoch_and_matching_offsets(capture: dict) -> None:
    timing = capture["inputs"]["timing_contract"]
    timing["raw"]["start_ns"] += 1_000_000_000
    timing["raw"]["end_ns"] += 1_000_000_000
    for window in capture["windows"]:
        window["raw_offset_s"] -= 1.0


def test_main_capture_rejects_synchronized_timing_and_raw_offset_forgery():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    capture = evidence["datasets"]["laguna_jul26_run2"]["capture_report"]
    _forge_capture_raw_epoch_and_matching_offsets(capture)

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.capture_timing_contract_recomputed"
    ]["passed"] is False
    assert report["checks"][
        "laguna_jul26_run2.capture_windows_recomputed"
    ]["passed"] is False


def test_cross_dataset_decoded_bags_must_be_distinct():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    run2_entry = next(
        entry
        for entry in manifest["datasets"]
        if entry["dataset_id"] == "laguna_jul26_run2"
    )
    run1_entry = next(
        entry
        for entry in manifest["datasets"]
        if entry["dataset_id"] == "laguna_jul26_run1"
    )
    shared_decoded = run2_entry["expected_decoded_bag"]
    run1_entry["expected_decoded_bag"] = shared_decoded
    run1_entry["bag_artifacts"]["decoded"]["path"] = shared_decoded
    run1 = evidence["datasets"]["laguna_jul26_run1"]
    run1["capture_report"]["inputs"]["decoded_bag"] = shared_decoded
    run1["capture_report"]["inputs"]["timing_contract"]["decoded"][
        "uri"
    ] = shared_decoded
    run1["assumptions"]["bag"]["uri"] = shared_decoded

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"]["cross_dataset_decoded_bags_distinct"][
        "passed"
    ] is False


def test_dataset_bag_content_manifest_hash_must_match_live_evidence():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["bag_artifact_manifest_hashes"]["laguna_jul26_run2"][
        "decoded"
    ] = "0" * 64

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.decoded_bag_artifact_hash_recomputed"
    ]["passed"] is False


def test_normal_predicted_invalid_count_cannot_exceed_evaluated_points():
    primary = normal_report()
    primary["frames"][0]["by_sensor"]["0"][
        "predicted_invalid_points"
    ] = 1_000_000

    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        primary,
        [normal_report(variant=f"sensitivity-{index}") for index in range(5)],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["normal_primary_frames_recompute_valid"][
        "passed"
    ] is False


def test_normal_primary_frames_and_stamps_are_independent_evidence():
    primary = normal_report()
    primary["frames"][0]["overall"]["confusion"]["true_positive"] -= 1
    primary["frames"][0]["overall"]["confusion"]["false_negative"] += 1

    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        primary,
        [normal_report(variant=f"sensitivity-{index}") for index in range(5)],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["normal_primary_frames_recompute_valid"][
        "passed"
    ] is False


def test_normal_primary_duplicate_frame_stamp_fails_closed():
    primary = normal_report()
    primary["frames"][1]["stamp_ns"] = primary["frames"][0]["stamp_ns"]

    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        primary,
        [normal_report(variant=f"sensitivity-{index}") for index in range(5)],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["normal_primary_frames_recompute_valid"][
        "passed"
    ] is False


def test_normal_sensitivity_aggregate_cannot_self_certify():
    sensitivity = [
        normal_report(variant=f"sensitivity-{index}") for index in range(5)
    ]
    sensitivity[2]["aggregate"]["overall"]["f1"] = 1.0

    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        sensitivity,
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"][
        "normal_sensitivity_2_recomputed_overall"
    ]["passed"] is False


def test_normal_sensitivity_must_use_primary_semantic_stamp_cohort():
    sensitivity = [
        normal_report(variant=f"sensitivity-{index}") for index in range(5)
    ]
    for frame in sensitivity[2]["frames"]:
        frame["stamp_ns"] += 1_000_000_000

    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        sensitivity,
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"][
        "normal_primary_and_sensitivity_same_stamp_cohort"
    ]["passed"] is False


def test_report_stamp_cohort_must_exist_in_hashed_output_bag():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    dataset = evidence["datasets"]["laguna_jul26_run2"]
    reports = [
        dataset["normal_primary"],
        *dataset["normal_sensitivity"],
    ]
    for report in reports:
        for frame in report["frames"]:
            frame["stamp_ns"] += 1
    for frame in dataset["opponent"]["frames"]:
        frame["stamp_ns"] += 1
        frame["stamp_s"] = frame["stamp_ns"] / 1.0e9

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.normal_primary_matches_frozen_output_stamps"
    ]["passed"] is False
    assert report["checks"][
        "laguna_jul26_run2.opponent_matches_frozen_output_stamps"
    ]["passed"] is False


def test_each_dataset_normal_and_sensor_gates_are_independent():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["datasets"]["laguna_jul26_run2"]["normal_primary"][
        "aggregate"
    ]["by_sensor"]["1"]["f1"] = 0.79

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.normal_minimum_sensor_f1"
    ]["passed"] is False
    assert report["checks"][
        "laguna_jul26_run1.normal_minimum_sensor_f1"
    ]["passed"] is True


def test_each_dataset_requires_its_own_five_report_sensitivity_gate():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["datasets"]["laguna_jul26_run1"]["normal_sensitivity"].pop()

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run1.normal_sensitivity_report_count"
    ]["passed"] is False


def test_sensitivity_parameter_grid_must_match_across_datasets():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["datasets"]["laguna_jul26_run1"]["normal_sensitivity"][0][
        "parameters"
    ] = {"variant": "different-grid"}

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "cross_dataset_sensitivity_parameter_sets_identical"
    ]["passed"] is False


def test_sensitivity_execution_parameters_do_not_change_semantic_identity():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    run1 = evidence["datasets"]["laguna_jul26_run1"]
    for index, report in enumerate(run1["normal_sensitivity"]):
        report["parameters"]["query_workers"] = index + 1
        report["parameters"]["query_batch_size"] = 10_000 + index

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is True


def test_sensitivity_semantic_parameter_substitution_fails_closed():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["datasets"]["laguna_jul26_run2"]["normal_sensitivity"][0][
        "parameters"
    ]["knn_neighbors"] = 13

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.normal_sensitivity_frozen_semantic_set"
    ]["passed"] is False


def test_primary_normal_report_must_be_frozen_default_semantics():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["datasets"]["laguna_jul26_run1"]["normal_primary"][
        "parameters"
    ] = frozen_normal_parameters("looser")

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run1.normal_primary_is_frozen_default"
    ]["passed"] is False


@pytest.mark.parametrize(
    ("mutate", "failed_check"),
    [
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run1"][
                "assumptions"
            ]["bag"].__setitem__("uri", "/tmp/wrong-decoded"),
            "laguna_jul26_run1.assumption_matches_decoded_bag",
        ),
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run1"][
                "assumptions"
            ]["bag"]["samples"]["/luminar_left/points"][0].__setitem__(
                "schema_failures", ["bad field layout"]
            ),
            "laguna_jul26_run1.assumption_schema_contract",
        ),
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run1"][
                "assumptions"
            ]["perception_ws"].__setitem__(
                "failures", ["decoder provenance failed"]
            ),
            "laguna_jul26_run1.assumption_schema_contract",
        ),
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run2"][
                "assumptions"
            ]["urdf"].__setitem__("failures", ["extrinsic mismatch"]),
            "laguna_jul26_run2.assumption_schema_contract",
        ),
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run1"][
                "assumptions"
            ]["perception_ws"].__setitem__("decoder_sha256", "a" * 64),
            "cross_dataset_decoder_hash_identical",
        ),
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run1"][
                "assumptions"
            ]["urdf"]["joints"]["luminar_right_joint"].__setitem__(
                "xyz", [1.0, 2.0, 3.0]
            ),
            "cross_dataset_urdf_extrinsics_identical",
        ),
        (
            lambda evidence: evidence["datasets"]["laguna_jul26_run2"][
                "capture_report"
            ]["inputs"]["timing_contract"]["decoded"].__setitem__(
                "message_count", 1
            ),
            "laguna_jul26_run2.assumption_matches_decoded_message_count",
        ),
    ],
)
def test_per_dataset_assumption_and_decoded_contract_fail_closed(
    mutate, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    mutate(evidence)

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_canonical_extrinsic_must_match_audited_urdf():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["canonical_extrinsics"]["left"]["rpy"][2] = 1.0

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "canonical_config_extrinsics_match_assumptions"
    ]["passed"] is False


def test_main_capture_rejects_noncanonical_stage_a_launch_argument():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["datasets"]["laguna_jul26_run2"]["capture_report"][
        "runtime_binding"
    ]["launch_command"].append("stage_a_params_file:=/tmp/evil.yaml")

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.capture_launch_command_exact"
    ]["passed"] is False


def test_visualization_stamp_cohort_rejects_replay_frame_count():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["output_bag_semantic_stamps"]["laguna_jul26_run2"] = [
        1_000_000_000 + index * 100_000_000
        for index in range(600)
    ]

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "laguna_jul26_run2.output_bag_semantic_stamp_count"
    ]["passed"] is False


@pytest.mark.parametrize(
    ("mutate", "failed_check"),
    [
        (
            lambda manifest, evidence: manifest["shared_evidence"].__setitem__(
                "ground_pair_dataset_id", "not-a-dataset"
            ),
            "ground_pair_dataset_id_valid",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "source_window"
            ].__setitem__("source_bag", "/tmp/wrong-source"),
            "ground_pair_source_matches_declared_dataset",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "temporal_contract"
            ].__setitem__("name", "legacy-header"),
            "ground_pair_temporal_contract",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "source_window"
            ].__setitem__("metadata_sha256", "f" * 64),
            "ground_pair_source_window_metadata_sha256_recomputed",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "runtime_provenance"
            ]["segmentation_executable"].__setitem__("sha256", "a" * 64),
            "ground_pair_executable_sha256",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "runtime_provenance"
            ]["artifacts"]["guarded"].__setitem__(
                "path", "/tmp/ground-pair-baseline"
            ),
            "ground_pair_artifact_paths_distinct",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "runtime_provenance"
            ]["artifacts"]["baseline"].__setitem__(
                "manifest_sha256", "f" * 64
            ),
            "ground_pair_baseline_manifest_sha256_recomputed",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "runtime_provenance"
            ]["artifacts"]["zero_threshold_reference"].__setitem__(
                "ground_pair_distance_m_override", 0.005
            ),
            "ground_pair_zero_threshold_reference_distance_override",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "runtime_provenance"
            ]["artifacts"]["baseline"].__setitem__(
                "ground_pair_distance_m_override", 0.005
            ),
            "ground_pair_baseline_distance_override",
        ),
        (
            lambda manifest, evidence: evidence["ground_pair_audit"][
                "runtime_provenance"
            ]["artifacts"]["guarded"].__setitem__(
                "ground_pair_distance_m_override", 0.0
            ),
            "ground_pair_guarded_distance_override",
        ),
    ],
)
def test_ground_pair_runtime_provenance_fails_closed(mutate, failed_check):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    mutate(manifest, evidence)

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_ground_capture_rejects_noncanonical_stage_a_launch_argument():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    evidence["ground_capture_reports"]["baseline"]["runtime_binding"][
        "launch_command"
    ].append("stage_a_params_file:=/tmp/evil.yaml")

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "ground_pair_baseline_capture_report_launch_exact"
    ]["passed"] is False


def test_all_ground_captures_reject_synchronized_timing_forgery():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    captures = evidence["ground_capture_reports"]
    for capture in captures.values():
        _forge_capture_raw_epoch_and_matching_offsets(capture)
    first_capture = captures["baseline"]
    cohort_payload = {
        "raw_bag": first_capture["inputs"]["raw_bag"],
        "decoded_bag": first_capture["inputs"]["decoded_bag"],
        "window": first_capture["windows"][0],
        "timing_contract": first_capture["inputs"]["timing_contract"],
    }
    evidence["ground_pair_audit"]["runtime_provenance"][
        "capture_reports"
    ]["cohort_sha256"] = hashlib.sha256(
        json.dumps(
            cohort_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][
        "ground_pair_capture_report_cohort_identical"
    ]["passed"] is True
    for role in ("zero_threshold_reference", "baseline", "guarded"):
        assert report["checks"][
            f"ground_pair_{role}_capture_timing_contract_recomputed"
        ]["passed"] is False
        assert report["checks"][
            f"ground_pair_{role}_capture_windows_recomputed"
        ]["passed"] is False


def test_manifest_can_bind_a_bounded_recovery_range_delta_without_code_change():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["ngrir_observed_recovery"]["max_range_delta_m"] = 4.0
    evidence["canonical_config_values"]["max_range_delta_m"] = 4.0
    for dataset in evidence["datasets"].values():
        dataset["summary"]["ngrir_observed_recovery"][
            "max_range_delta_m"
        ] = 4.0

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is True


@pytest.mark.parametrize(
    ("manifest_value", "config_value", "failed_check"),
    [
        (
            5.1,
            5.1,
            "manifest_ngrir_observed_recovery_range_delta_bounded",
        ),
        (
            2.5,
            3.0,
            "canonical_config_ngrir_observed_recovery",
        ),
    ],
)
def test_manifest_recovery_parameter_is_bounded_and_matches_config(
    manifest_value, config_value, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["ngrir_observed_recovery"][
        "max_range_delta_m"
    ] = manifest_value
    evidence["canonical_config_values"]["max_range_delta_m"] = config_value

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_manifest_can_bind_smaller_vertical_cleanup_span_without_code_change():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["vertical_ground_cleanup"]["minimum_vertical_span_m"] = 0.02
    evidence["canonical_vertical_ground_cleanup"][
        "minimum_vertical_span_m"
    ] = 0.02
    for dataset in evidence["datasets"].values():
        dataset["summary"]["vertical_ground_cleanup"][
            "minimum_vertical_span_m"
        ] = 0.02

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is True


@pytest.mark.parametrize(
    ("manifest_value", "config_value", "failed_check"),
    [
        (
            0.051,
            0.051,
            "manifest_vertical_ground_cleanup_span_bounded",
        ),
        (
            0.04,
            0.03,
            "canonical_config_vertical_ground_cleanup",
        ),
    ],
)
def test_vertical_cleanup_span_is_bounded_and_matches_config(
    manifest_value, config_value, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["vertical_ground_cleanup"][
        "minimum_vertical_span_m"
    ] = manifest_value
    evidence["canonical_vertical_ground_cleanup"][
        "minimum_vertical_span_m"
    ] = config_value

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


@pytest.mark.parametrize(
    ("manifest_value", "config_value", "failed_check"),
    [
        (
            0.39,
            0.39,
            "manifest_vertical_ground_cleanup_maximum_ground_height_m",
        ),
        (
            0.40,
            0.39,
            "canonical_config_vertical_ground_cleanup",
        ),
    ],
)
def test_vertical_cleanup_maximum_height_is_frozen_and_matches_config(
    manifest_value, config_value, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["vertical_ground_cleanup"][
        "maximum_ground_height_m"
    ] = manifest_value
    evidence["canonical_vertical_ground_cleanup"][
        "maximum_ground_height_m"
    ] = config_value

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


@pytest.mark.parametrize(
    ("manifest_value", "config_value", "failed_check"),
    [
        (
            2,
            2,
            "manifest_vertical_ground_cleanup_minimum_elevated_cluster_points",
        ),
        (
            3,
            2,
            "canonical_config_vertical_ground_cleanup",
        ),
    ],
)
def test_vertical_cleanup_minimum_elevated_points_is_frozen_and_matches_config(
    manifest_value, config_value, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["vertical_ground_cleanup"][
        "minimum_elevated_cluster_points"
    ] = manifest_value
    evidence["canonical_vertical_ground_cleanup"][
        "minimum_elevated_cluster_points"
    ] = config_value

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_previous_manifest_schema_fails_closed():
    manifest, evidence = cross_dataset_manifest_and_evidence()
    manifest["schema_version"] = 2

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"]["manifest_schema_version"]["passed"] is False


def test_resolved_path_accepts_absolute_paths_and_preserves_distinction():
    first = stage_a_acceptance._resolved_path("/tmp/a")
    second = stage_a_acceptance._resolved_path("/tmp/b")

    assert first == "/tmp/a"
    assert second == "/tmp/b"
    assert first != second
    assert stage_a_acceptance._resolved_path("") is None
    assert stage_a_acceptance._resolved_path(None) is None


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (
            ("capture_report", "inputs", "timing_contract", "expected_frames"),
            500,
            "capture_timing_expected_frames",
        ),
        (
            (
                "capture_report",
                "topic_counts",
                "/lidar_detection/segmented_points",
            ),
            600,
            "capture_visualization_topic_segmented_points",
        ),
        (
            (
                "capture_report",
                "runtime_binding",
                "segmentation_config",
                "sha256",
            ),
            "f" * 64,
            "capture_canonical_config_sha256",
        ),
        (
            ("summary", "ngrir_observed_recovery", "policy"),
            "unbound_recovery",
            "broad_replay_ngrir_observed_recovery_policy",
        ),
        (
            (
                "summary",
                "ngrir_observed_recovery",
                "sensor_accounting_verified_frames",
            ),
            599,
            "broad_replay_ngrir_observed_recovery_sensor_accounting_verified_frames",
        ),
    ],
)
def test_capture_summary_config_and_ngrir_contracts_fail_closed(
    path, value, failed_check
):
    manifest, evidence = cross_dataset_manifest_and_evidence()
    _replace_nested(evidence["datasets"]["laguna_jul26_run2"], path, value)

    report = stage_a_acceptance.assess_cross_dataset(manifest, evidence)

    assert report["accepted"] is False
    assert report["checks"][f"laguna_jul26_run2.{failed_check}"][
        "passed"
    ] is False


def test_missing_or_weak_normal_metric_fails_closed():
    report = accepted_report(ppv=0.89)

    assert report["accepted"] is False
    assert report["checks"]["normal_non_ground_ppv"]["passed"] is False
    assert any("normal_non_ground_ppv" in failure for failure in report["failures"])


def _replace_nested(report: dict, path: tuple[str, ...], value) -> None:
    cursor = report
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def test_opponent_v1_is_not_compatibly_accepted():
    opponent = opponent_report()
    opponent["schema_version"] = 1

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"]["opponent_proxy_schema"] == {
        "actual": 1,
        "operator": "==",
        "threshold": 2,
        "passed": False,
    }


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (
            ("methodology", "target_reference_usage"),
            "runtime_perception_input",
            "opponent_target_reference_offline_only",
        ),
        (
            ("aggregate", "point_time_alignment"),
            {},
            "opponent_point_time_alignment_fields",
        ),
        (
            ("aggregate", "reference_aligned_frame_definition"),
            "scan_end_ego_pose_and_at_least_one_target_point",
            "opponent_reference_aligned_frame_definition",
        ),
        (
            (
                "acceptance",
                "checks",
                "invalid_point_timestamps",
                "passed",
            ),
            False,
            "opponent_invalid_point_timestamps_check_passed",
        ),
        (
            (
                "acceptance",
                "checks",
                "invalid_point_timestamps",
                "actual",
            ),
            1,
            "opponent_invalid_point_timestamps_actual",
        ),
        (
            (
                "acceptance",
                "checks",
                "invalid_point_timestamps",
                "operator",
            ),
            "==",
            "opponent_invalid_point_timestamps_operator",
        ),
        (
            (
                "acceptance",
                "checks",
                "invalid_point_timestamps",
                "threshold",
            ),
            1,
            "opponent_invalid_point_timestamps_threshold",
        ),
        (
            (
                "aggregate",
                "point_time_alignment",
                "invalid_relative_time_points",
            ),
            1,
            "opponent_invalid_point_timestamps_aggregate",
        ),
        (
            ("aggregate", "geometry", "non_finite_xyz_points"),
            1,
            "opponent_invalid_point_geometry_aggregate",
        ),
        (
            (
                "aggregate",
                "point_time_alignment",
                "total_points",
            ),
            "1000",
            "opponent_point_time_alignment_consistent",
        ),
        (
            (
                "aggregate",
                "point_time_alignment",
                "valid_relative_time_points",
            ),
            1,
            "opponent_point_time_alignment_consistent",
        ),
        (
            (
                "aggregate",
                "point_time_alignment",
                "target_reference_rejected_points",
            ),
            1,
            "opponent_point_time_alignment_consistent",
        ),
        (
            (
                "aggregate",
                "point_time_alignment",
                "target_reference_alignment_fraction_all_points",
            ),
            0.5,
            "opponent_point_time_alignment_consistent",
        ),
        (
            ("aggregate", "reference_aligned_frames"),
            50,
            "opponent_reference_frame_alignment_consistent",
        ),
    ],
)
def test_opponent_capture_time_contract_fails_closed(
    path, value, failed_check
):
    opponent = opponent_report()
    _replace_nested(opponent, path, value)

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


@pytest.mark.parametrize("frames", [None, {}, []])
def test_opponent_frames_are_required_for_independent_recomputation(frames):
    opponent = opponent_report()
    opponent["frames"] = frames

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"]["opponent_frames_recompute_valid"]["passed"] is False


def test_opponent_partial_frame_cannot_hide_behind_self_consistent_aggregate():
    opponent = opponent_report()
    frame = opponent["frames"][0]
    alignment = frame["point_time_alignment"]
    alignment["target_reference_aligned_points"] = 999
    alignment["target_reference_rejected_points"] = 1
    alignment["target_unbracketed_points"] = 1
    alignment["target_reference_alignment_fraction_all_points"] = 0.999
    alignment["target_reference_alignment_fraction_valid_timestamps"] = 0.999
    frame["usable"] = False
    frame["metrics"] = None
    frame["rejection_reason"] = "incomplete_target_point_alignment"

    # Keep aggregate count identities internally valid while falsely claiming
    # that all 100 frames were completely aligned.
    aggregate_alignment = opponent["aggregate"]["point_time_alignment"]
    aggregate_alignment["target_reference_aligned_points"] = 99_999
    aggregate_alignment["target_reference_rejected_points"] = 1
    aggregate_alignment["target_unbracketed_points"] = 1
    aggregate_alignment["target_reference_alignment_fraction_all_points"] = 0.99999
    aggregate_alignment[
        "target_reference_alignment_fraction_valid_timestamps"
    ] = 0.99999

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"]["opponent_frames_recompute_valid"]["passed"] is True
    assert report["checks"][
        "opponent_aggregate_recomputed_reference_aligned_frames"
    ]["passed"] is False


def test_opponent_duplicate_frame_stamp_is_not_independent_evidence():
    opponent = opponent_report()
    opponent["frames"][1]["stamp_ns"] = opponent["frames"][0]["stamp_ns"]
    opponent["frames"][1]["stamp_s"] = opponent["frames"][0]["stamp_s"]

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"]["opponent_frames_recompute_valid"]["passed"] is False


def test_opponent_frame_coverage_must_equal_non_ground_over_roi():
    opponent = opponent_report()
    metrics = opponent["frames"][0]["metrics"]
    metrics["roi_points"] = 1_000
    metrics["non_ground_roi_points"] = 1
    metrics["non_ground_coverage"] = 0.8

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"]["opponent_frames_recompute_valid"]["passed"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("maximum_accepted_target_bracket_gap_s", 100.0),
        ("minimum_relative_time_s", -100.0),
        ("maximum_relative_time_s", 0.001),
    ],
)
def test_opponent_frame_temporal_bounds_are_frozen(field, value):
    opponent = opponent_report()
    opponent["frames"][0]["point_time_alignment"][field] = value

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"]["opponent_frames_recompute_valid"]["passed"] is False


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (
            ("configuration", "target_id"),
            11,
            "opponent_configuration_target_id",
        ),
        (
            ("configuration", "cg_offset_x_m"),
            1.0,
            "opponent_configuration_cg_offset_x_m",
        ),
        (
            ("configuration", "maximum_capture_span_s"),
            10.0,
            "opponent_configuration_maximum_capture_span_s",
        ),
    ]
    + [
        (
            ("configuration", "prism", field_name),
            float(expected) + 1.0,
            f"opponent_configuration_prism_{field_name}",
        )
        for field_name, expected in stage_a_acceptance.OPPONENT_EXPECTED_PRISM.items()
    ]
    + [
        (
            ("configuration", "thresholds", field_name),
            float(expected) + 1.0,
            f"opponent_configuration_threshold_{field_name}",
        )
        for field_name, expected in (
            stage_a_acceptance.OPPONENT_EXPECTED_THRESHOLDS.items()
        )
    ],
)
def test_opponent_frozen_configuration_cannot_be_weakened(
    path, value, failed_check
):
    opponent = opponent_report()
    _replace_nested(opponent, path, value)

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


@pytest.mark.parametrize(
    ("raw_bag", "failed_check"),
    [
        ("", "opponent_raw_bag_absolute"),
        ("relative/raw.mcap", "opponent_raw_bag_absolute"),
        ("/tmp/broad", "opponent_raw_bag_differs_from_stage_a_bag"),
    ],
)
def test_opponent_raw_bag_provenance_fails_closed(raw_bag, failed_check):
    opponent = opponent_report()
    opponent["inputs"]["raw_bag"] = raw_bag

    report = accepted_report(opponent=opponent)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (("schema_version",), 1, "ground_pair_audit_schema"),
        (("artifact_kind",), "wrong", "ground_pair_audit_kind"),
        (("accepted",), False, "ground_pair_audit_accepted"),
        (("paired_frames",), 39, "ground_pair_audit_paired_frames"),
        (
            ("checks", "same_semantic_stamp_cohort"),
            False,
            "ground_pair_same_semantic_stamp_cohort",
        ),
        (
            ("thresholds", "baseline_distance_m"),
            0.001,
            "ground_pair_baseline_distance_m",
        ),
        (
            ("thresholds", "guarded_distance_m"),
            0.01,
            "ground_pair_guarded_distance_m",
        ),
        (
            ("thresholds", "maximum_guard_p95_fraction"),
            0.02,
            "ground_pair_audit_guard_p95_gate",
        ),
        (
            ("metrics", "guard_fraction_p95"),
            0.0101,
            "ground_pair_guard_p95_fraction",
        ),
        (
            ("metrics", "guard_fraction_maximum"),
            0.0201,
            "ground_pair_guard_maximum_fraction",
        ),
        (
            ("metrics", "changed_xyz_fraction_p95"),
            0.0101,
            "ground_pair_changed_xyz_p95_fraction",
        ),
        (
            ("metrics", "changed_xyz_fraction_maximum"),
            0.0201,
            "ground_pair_changed_xyz_maximum_fraction",
        ),
        (
            ("metrics", "zero_support_pixels"),
            1,
            "ground_pair_zero_support_pixels",
        ),
        (
            (
                "zero_threshold_repeatability",
                "bit_for_bit_cloud_data_identical",
            ),
            False,
            "ground_pair_zero_threshold_bit_for_bit_cloud_data",
        ),
        (
            (
                "zero_threshold_repeatability",
                "cloud_data_sequence_sha256",
                "current",
            ),
            "c" * 64,
            "ground_pair_zero_threshold_sequence_hashes_identical",
        ),
        (
            ("cloud_data_sequence_sha256", "baseline"),
            "not-a-digest",
            "ground_pair_cloud_hashes_well_formed",
        ),
    ],
)
def test_ground_pair_audit_contract_fails_closed(path, value, failed_check):
    audit = ground_pair_report()
    _replace_nested(audit, path, value)

    report = accepted_report(ground_pair=audit)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_replay_must_prove_the_same_ground_pair_policy_and_scope():
    replay = replay_report()
    replay["paper_semantics"]["minimum_ground_pair_distance_m"] = 0.01
    replay["paper_semantics"][
        "observed_ground_pair_guard_fraction_p95"
    ] = 0.011

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert report["checks"]["replay_ground_pair_distance_m"]["passed"] is False
    assert (
        report["checks"]["replay_ground_pair_guard_p95_fraction"]["passed"]
        is False
    )


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (
            ("schema_version",),
            2,
            "replay_schema_with_strict_paper_semantics",
        ),
        (
            ("input_adapter", "minimum_existence_probability_uint8"),
            127,
            "replay_input_adapter_threshold_uint8",
        ),
        (
            ("input_adapter", "minimum_existence_probability_uint8"),
            129,
            "replay_input_adapter_threshold_uint8",
        ),
        (
            ("input_adapter", "policy_verified_frames"),
            99,
            "replay_input_adapter_policy_covers_all_diagnostics",
        ),
        (
            ("input_adapter", "accounting_verified_frames"),
            99,
            "replay_input_adapter_accounting_covers_all_diagnostics",
        ),
        (
            (
                "input_adapter",
                "rejected_existence_probability_points_total",
            ),
            0,
            "replay_input_adapter_rejected_points",
        ),
        (
            ("input_adapter", "rejection_activated"),
            False,
            "replay_input_adapter_rejection_activated",
        ),
    ],
)
def test_formal_replay_input_adapter_contract_fails_closed(
    path,
    value,
    failed_check,
):
    replay = replay_report()
    _replace_nested(replay, path, value)

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_formal_replay_missing_input_adapter_field_fails_closed():
    replay = replay_report()
    del replay["input_adapter"]["input_existence_probability_policy"]

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert report["checks"]["replay_input_adapter_policy"]["passed"] is False


def test_formal_input_adapter_must_cover_paper_diagnostic_cohort():
    replay = replay_report()
    replay["input_adapter"]["diagnostic_frames"] = 99
    replay["input_adapter"]["policy_verified_frames"] = 99
    replay["input_adapter"]["accounting_verified_frames"] = 99

    report = accepted_report(replay=replay)

    assert report["accepted"] is False
    assert (
        report["checks"][
            "replay_input_adapter_covers_paper_diagnostic_cohort"
        ]["passed"]
        is False
    )


@pytest.mark.parametrize("report_kind", ("replay", "broad"))
@pytest.mark.parametrize(
    ("failure_kind", "failed_suffix"),
    (
        ("missing", "verified"),
        ("disabled", "enabled"),
        ("threshold", "minimum_span_m"),
        ("minimum_points", "minimum_elevated_cluster_points"),
        ("accounting", "accounting_frames"),
        ("cluster_accounting", "cluster_accounting"),
        ("no_trigger", "reclassified_clusters"),
    ),
)
def test_vertical_ground_cleanup_reports_fail_closed(
    report_kind,
    failure_kind,
    failed_suffix,
):
    is_broad = report_kind == "broad"
    evidence = broad_replay_report() if is_broad else replay_report()
    cleanup = evidence["vertical_ground_cleanup"]
    if failure_kind == "missing":
        del evidence["vertical_ground_cleanup"]
    elif failure_kind == "disabled":
        cleanup["enabled"] = False
    elif failure_kind == "threshold":
        cleanup["minimum_vertical_span_m"] = 0.049
    elif failure_kind == "minimum_points":
        cleanup["minimum_elevated_cluster_points"] = 2
    elif failure_kind == "accounting":
        cleanup["accounting_verified_frames"] -= 1
    elif failure_kind == "cluster_accounting":
        cleanup["candidate_clusters_total"] += 1
    else:
        cleanup["candidate_clusters_total"] = cleanup[
            "output_clusters_total"
        ]
        cleanup["reclassified_clusters_total"] = 0
        cleanup["reclassified_points_total"] = 0
        cleanup["activated"] = False

    report = accepted_report(
        broad_replay=evidence if is_broad else None,
        replay=evidence if not is_broad else None,
    )
    prefix = (
        "broad_replay_vertical_ground_cleanup"
        if is_broad
        else "replay_vertical_ground_cleanup"
    )

    assert report["accepted"] is False
    assert report["checks"][f"{prefix}_{failed_suffix}"]["passed"] is False


@pytest.mark.parametrize(
    ("path", "value", "failed_check"),
    [
        (("accepted",), False, "broad_replay_accepted"),
        (
            ("paper_semantics", "diagnostic_frames"),
            499,
            "broad_replay_diagnostic_frames",
        ),
        (
            ("data_flow", "processed_sets"),
            499,
            "broad_replay_processed_sets",
        ),
        (
            ("paper_semantics", "minimum_ground_pair_distance_m"),
            0.01,
            "broad_replay_ground_pair_distance_m",
        ),
        (
            (
                "paper_semantics",
                "observed_ground_pair_guard_fraction_p95",
            ),
            0.0101,
            "broad_replay_ground_pair_guard_p95_fraction",
        ),
        (
            (
                "paper_semantics",
                "observed_ground_pair_guard_fraction_maximum",
            ),
            0.0201,
            "broad_replay_ground_pair_guard_maximum_fraction",
        ),
        (
            (
                "paper_semantics",
                "ground_guard_zero_support_observed_pixels_total",
            ),
            1,
            "broad_replay_ground_pair_zero_support_pixels",
        ),
        (
            ("data_flow", "processing_errors"),
            1,
            "broad_replay_processing_errors",
        ),
        (
            ("data_flow", "processing_queue_drops"),
            1,
            "broad_replay_processing_queue_drops",
        ),
        (
            ("schema_version",),
            2,
            "broad_replay_schema",
        ),
        (
            ("input_adapter", "minimum_existence_probability_uint8"),
            127,
            "broad_replay_input_adapter_threshold_uint8",
        ),
        (
            ("input_adapter", "policy_verified_frames"),
            499,
            "broad_replay_input_adapter_policy_frames",
        ),
        (
            ("input_adapter", "accounting_verified_frames"),
            499,
            "broad_replay_input_adapter_accounting_frames",
        ),
        (
            (
                "input_adapter",
                "rejected_existence_probability_points_total",
            ),
            0,
            "broad_replay_input_adapter_rejected_points",
        ),
    ],
)
def test_broad_replay_ground_pair_scope_fails_closed(
    path,
    value,
    failed_check,
):
    broad = broad_replay_report()
    _replace_nested(broad, path, value)

    report = accepted_report(broad_replay=broad)

    assert report["accepted"] is False
    assert report["checks"][failed_check]["passed"] is False


def test_broad_replay_missing_input_adapter_field_fails_closed():
    broad = broad_replay_report()
    del broad["input_adapter"]["accounting_verified_frames"]

    report = accepted_report(broad_replay=broad)

    assert report["accepted"] is False
    assert (
        report["checks"]["broad_replay_input_adapter_accounting_frames"][
            "passed"
        ]
        is False
    )


def test_quality_proxies_must_match_the_broad_replay_source():
    report = accepted_report(
        broad_replay=broad_replay_report("/tmp/a-different-broad-bag")
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["normal_primary_matches_broad_replay_source"][
            "passed"
        ]
        is False
    )
    assert (
        report["checks"]["opponent_matches_broad_replay_source"]["passed"]
        is False
    )


def test_proxy_must_not_be_presented_as_human_ground_truth():
    primary = normal_report()
    primary["method"]["is_human_labelled_ground_truth"] = True
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        primary,
        [normal_report() for _ in range(5)],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["normal_reference_not_human_ground_truth"]["passed"]
        is False
    )


def test_sensitivity_instability_is_rejected():
    reports = [normal_report(f1=value) for value in (0.81, 0.82, 0.83, 0.84, 0.85)]
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        reports,
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["sensitivity_f1_span"]["passed"] is False


def test_opponent_evidence_must_use_at_least_one_hundred_roi_points():
    opponent = opponent_report()
    opponent["configuration"]["thresholds"]["minimum_roi_points"] = 20
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        [normal_report() for _ in range(5)],
        opponent,
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert report["checks"]["opponent_minimum_roi_points"]["passed"] is False


def test_sensitivity_reports_must_have_unique_parameters_and_same_bag():
    duplicates = [
        normal_report(variant="same"),
        normal_report(variant="same"),
        normal_report(variant="same"),
        normal_report(variant="same"),
        normal_report(variant="same", source="/tmp/different"),
    ]
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        duplicates,
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["normal_sensitivity_unique_parameter_sets"]["passed"]
        is False
    )
    assert (
        report["checks"]["normal_sensitivity_same_source_bag"]["passed"]
        is False
    )


@pytest.mark.parametrize(
    "missing_check",
    [
        "maximum_dominant_extent_x_m",
        "invalid_point_timestamps",
        "invalid_point_geometry",
    ],
)
def test_opponent_report_must_expose_every_hard_check(missing_check):
    opponent = opponent_report()
    del opponent["acceptance"]["checks"][missing_check]
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        replay_report(),
        broad_replay_report(),
        normal_report(),
        [
            normal_report(variant=f"variant-{index}")
            for index in range(5)
        ],
        opponent,
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["opponent_required_hard_checks_present"]["passed"]
        is False
    )


def test_old_replay_without_strict_paper_semantics_cannot_be_reused():
    report = stage_a_acceptance.assess(
        {"stage_a_passed": True},
        {
            "schema_version": 1,
            "accepted": True,
            "acceptance_scope": {
                "perception_quality_ground_truth_evaluated": False
            },
        },
        broad_replay_report(),
        normal_report(),
        [
            normal_report(variant=f"variant-{index}")
            for index in range(5)
        ],
        opponent_report(),
        ground_pair_report(),
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["replay_schema_with_strict_paper_semantics"][
            "passed"
        ]
        is False
    )
    assert report["checks"]["strict_paper_semantics_verified"]["passed"] is False


def test_cli_requires_versioned_manifest_and_hashes_every_input(
    tmp_path, capsys, monkeypatch
):
    metadata_reads: list[str] = []

    def read_input_metadata(path: Path) -> dict:
        metadata_reads.append(str(path.resolve()))
        return input_bag_metadata_summary(
            str(path), decoded="decoded" in path.name
        )

    monkeypatch.setattr(
        stage_a_acceptance,
        "_read_output_bag_semantic_stamps",
        lambda _path: [
            1_000_000_000 + index * 100_000_000
            for index in range(120)
        ],
    )
    monkeypatch.setattr(
        stage_a_acceptance,
        "_read_input_bag_metadata_summary",
        read_input_metadata,
    )
    parser = stage_a_acceptance.argument_parser()
    required_destinations = {
        action.dest
        for action in parser._actions
        if action.required
    }
    assert required_destinations == {"evidence_manifest"}

    # Keep this manifest-integrity test self-contained. The production
    # constants intentionally bind the accepted Laguna evidence to exact
    # external repository paths, but a source release must be testable without
    # recreating the maintainer's /home/roar checkout layout.
    external_root = (tmp_path / "external-contracts").resolve()
    external_root.mkdir()
    decoder_path = external_root / "luminar_iris_decoder.cpp"
    decoder_path.write_text("// test decoder contract\n", encoding="utf-8")
    run1_config_path = external_root / "run1_decode.yaml"
    run1_config_path.write_text("label: run1\n", encoding="utf-8")
    run2_config_path = external_root / "run2_decode.yaml"
    run2_config_path.write_text("label: run2\n", encoding="utf-8")
    urdf_path = external_root / "av24.urdf"
    urdf_path.write_text("<robot name=\"av24\"/>\n", encoding="utf-8")
    monkeypatch.setattr(
        stage_a_acceptance,
        "EXPECTED_PERCEPTION_WS_DECODER_PATH",
        decoder_path,
    )
    monkeypatch.setattr(
        stage_a_acceptance,
        "EXPECTED_PERCEPTION_WS_DECODER_SHA256",
        hashlib.sha256(decoder_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        stage_a_acceptance,
        "EXPECTED_DECODE_CONFIG_PATHS",
        {
            "laguna_jul26_run1": run1_config_path,
            "laguna_jul26_run2": run2_config_path,
        },
    )
    monkeypatch.setattr(
        stage_a_acceptance,
        "EXPECTED_AV24_URDF_PATH",
        urdf_path,
    )

    manifest, evidence = cross_dataset_manifest_and_evidence()

    def replace_exact_paths(value, replacements):
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = replace_exact_paths(item, replacements)
            return value
        if isinstance(value, list):
            return [replace_exact_paths(item, replacements) for item in value]
        if isinstance(value, str):
            return replacements.get(value, value)
        return value

    def write_bag_directory(path: Path, payload: bytes) -> Path:
        path.mkdir()
        (path / "metadata.yaml").write_text(
            "rosbag2_bagfile_information: {}\n", encoding="utf-8"
        )
        mcap_path = path / f"{path.name}.mcap"
        mcap_path.write_bytes(payload)
        return mcap_path

    def write_reference(name: str, report: dict) -> dict:
        path = (tmp_path / f"{name}.json").resolve()
        path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    config_path = (ROOT / "config" / "laguna_segmentation.yaml").resolve()
    manifest["canonical_config"] = {
        "path": str(config_path),
        "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }
    config_document = stage_a_acceptance.yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )
    config_parameters = config_document["laguna_segmentation"][
        "ros__parameters"
    ]
    config_recovery = config_parameters["segmentation"][
        "ngrir_observed_recovery"
    ]
    manifest["ngrir_observed_recovery"] = {
        key: config_recovery[key]
        for key in (
            "enabled",
            "max_range_delta_m",
            "max_same_label_3d_distance_m",
        )
    }
    config_vertical_cleanup = config_parameters["merge"][
        "vertical_ground_cleanup"
    ]
    manifest["vertical_ground_cleanup"] = {
        key: config_vertical_cleanup[key]
        for key in (
            "enabled",
            "minimum_vertical_span_m",
            "maximum_ground_height_m",
            "minimum_elevated_cluster_points",
        )
    }
    for dataset in evidence["datasets"].values():
        dataset["summary"]["ngrir_observed_recovery"].update(
            manifest["ngrir_observed_recovery"]
        )
        dataset["summary"]["vertical_ground_cleanup"].update(
            manifest["vertical_ground_cleanup"]
        )
    manifest["tooling"] = {}
    for name, relative_path in stage_a_acceptance.REQUIRED_TOOLING_PATHS.items():
        path = (ROOT / relative_path).resolve()
        manifest["tooling"][name] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    executable_path = SCRIPT.resolve()
    executable_hash = hashlib.sha256(executable_path.read_bytes()).hexdigest()
    artifact_hashes = {}
    artifact_paths = {}
    for artifact_name in ("zero_threshold_reference", "baseline", "guarded"):
        artifact_path = (tmp_path / artifact_name).resolve()
        artifact_path.mkdir()
        (artifact_path / "metadata.yaml").write_text(
            "rosbag2_bagfile_information: {}\n", encoding="utf-8"
        )
        (artifact_path / f"{artifact_name}.mcap").write_bytes(
            artifact_name.encode("ascii")
        )
        artifact_paths[artifact_name] = artifact_path
        artifact_hashes[artifact_name] = (
            stage_a_acceptance._bag_manifest_sha256(artifact_path)
        )
    dataset_entries = []
    normal_path_to_tamper = None
    bag_file_to_tamper = None
    run2_decoded_path = None
    run2_raw_path = None
    for dataset_id in sorted(stage_a_acceptance.ACCEPTANCE_DATASET_IDS):
        dataset = evidence["datasets"][dataset_id]
        suffix = dataset_id.rsplit("_", 1)[-1]
        old_raw = dataset["capture_report"]["inputs"]["raw_bag"]
        old_decoded = dataset["capture_report"]["inputs"]["decoded_bag"]
        old_output = dataset["capture_report"]["output_bag"]
        raw_path = (tmp_path / f"{suffix}-raw.mcap").resolve()
        raw_path.write_bytes(f"{suffix}-raw".encode("ascii"))
        decoded_path = (tmp_path / f"{suffix}-decoded").resolve()
        write_bag_directory(
            decoded_path, f"{suffix}-decoded".encode("ascii")
        )
        output_path = (tmp_path / f"{suffix}-stage-a").resolve()
        output_mcap = write_bag_directory(
            output_path, f"{suffix}-output".encode("ascii")
        )
        replace_exact_paths(
            dataset,
            {
                old_raw: str(raw_path),
                old_decoded: str(decoded_path),
                old_output: str(output_path),
            },
        )
        assumption = dataset["assumptions"]
        perception_ws = assumption["perception_ws"]
        perception_ws["decoder_sha256"] = hashlib.sha256(
            Path(perception_ws["decoder_path"]).read_bytes()
        ).hexdigest()
        perception_ws["decode_config_sha256"] = hashlib.sha256(
            Path(perception_ws["decode_config_path"]).read_bytes()
        ).hexdigest()
        assumption["urdf"]["sha256"] = hashlib.sha256(
            Path(assumption["urdf"]["path"]).read_bytes()
        ).hexdigest()
        evidence["bag_artifact_manifest_hashes"][dataset_id] = {
            "raw": stage_a_acceptance._bag_manifest_sha256(raw_path),
            "decoded": stage_a_acceptance._bag_manifest_sha256(decoded_path),
            "output": stage_a_acceptance._bag_manifest_sha256(output_path),
        }
        if dataset_id == "laguna_jul26_run2":
            bag_file_to_tamper = output_mcap
            run2_decoded_path = decoded_path
            run2_raw_path = raw_path
        dataset["capture_report"]["runtime_binding"]["segmentation_config"][
            "sha256"
        ] = manifest["canonical_config"]["sha256"]
        segmentation_node = dataset["capture_report"]["runtime_binding"][
            "runtime_package"
        ]["executables"]["segmentation_node"]
        segmentation_node["resolved_path"] = str(executable_path)
        segmentation_node["sha256"] = executable_hash
        normal_reference = write_reference(
            f"{suffix}-normal", dataset["normal_primary"]
        )
        if dataset_id == "laguna_jul26_run2":
            normal_path_to_tamper = Path(normal_reference["path"])
        dataset_entries.append(
            {
                "dataset_id": dataset_id,
                "expected_raw_bag": dataset["capture_report"]["inputs"][
                    "raw_bag"
                ],
                "expected_decoded_bag": dataset["capture_report"]["inputs"][
                    "decoded_bag"
                ],
                "bag_artifacts": {
                    role: {
                        "path": (
                            dataset["capture_report"]["inputs"]["raw_bag"]
                            if role == "raw"
                            else dataset["capture_report"]["inputs"][
                                "decoded_bag"
                            ]
                            if role == "decoded"
                            else dataset["capture_report"]["output_bag"]
                        ),
                        "manifest_sha256": evidence[
                            "bag_artifact_manifest_hashes"
                        ][dataset_id][role],
                    }
                    for role in ("raw", "decoded", "output")
                },
                "assumptions": write_reference(
                    f"{suffix}-assumptions", dataset["assumptions"]
                ),
                "capture_report": write_reference(
                    f"{suffix}-capture", dataset["capture_report"]
                ),
                "summary": write_reference(
                    f"{suffix}-summary", dataset["summary"]
                ),
                "normal_primary": normal_reference,
                "normal_sensitivity": [
                    write_reference(f"{suffix}-sensitivity-{index}", report)
                    for index, report in enumerate(dataset["normal_sensitivity"])
                ],
                "opponent": write_reference(
                    f"{suffix}-opponent", dataset["opponent"]
                ),
            }
        )
    manifest["datasets"] = dataset_entries
    assert run2_decoded_path is not None
    assert run2_raw_path is not None
    ground_capture_references = {}
    evidence["ground_capture_reports"] = {}
    for role in ("zero_threshold_reference", "baseline", "guarded"):
        capture_document = ground_capture_report(
            role,
            source_bag=str(run2_decoded_path),
            raw_bag=str(run2_raw_path),
            output_bag=str(artifact_paths[role]),
            executable_path=str(executable_path),
            executable_sha256=executable_hash,
            config_path=str(config_path),
            config_sha256=manifest["canonical_config"]["sha256"],
        )
        evidence["ground_capture_reports"][role] = capture_document
        ground_capture_references[role] = write_reference(
            f"ground-pair-{role}-capture", capture_document
        )
    evidence["ground_pair_audit"] = ground_pair_report(
        source_bag=str(run2_decoded_path),
        raw_bag=str(run2_raw_path),
        executable_path=str(executable_path),
        executable_sha256=executable_hash,
        config_path=str(config_path),
        config_sha256=manifest["canonical_config"]["sha256"],
        artifact_hashes=artifact_hashes,
        capture_hashes={
            role: reference["sha256"]
            for role, reference in ground_capture_references.items()
        },
    )
    ground_source_window = evidence["ground_pair_audit"]["source_window"]
    ground_source_window["metadata_sha256"] = hashlib.sha256(
        (run2_decoded_path / "metadata.yaml").read_bytes()
    ).hexdigest()
    ground_source_window["mcap_files"] = [
        {"name": path.name, "size_bytes": path.stat().st_size}
        for path in sorted(run2_decoded_path.glob("*.mcap"))
    ]
    ground_runtime = evidence["ground_pair_audit"]["runtime_provenance"]
    for role, artifact_path in artifact_paths.items():
        ground_runtime["artifacts"][role]["path"] = str(artifact_path)
        ground_runtime["capture_reports"]["reports"][role].update(
            {
                "path": ground_capture_references[role]["path"],
                "output_bag": str(artifact_path),
            }
        )
    manifest["shared_evidence"] = {
        "ground_pair_audit": write_reference(
            "ground-pair", evidence["ground_pair_audit"]
        ),
        "ground_pair_dataset_id": "laguna_jul26_run2",
    }

    manifest_path = (tmp_path / "manifest.json").resolve()
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    output = tmp_path / "acceptance.json"
    arguments = [
        "--evidence-manifest",
        str(manifest_path),
        "--output",
        str(output),
    ]

    assert stage_a_acceptance.main(arguments) == 0
    capsys.readouterr()
    assert set(metadata_reads) == {
        str(Path(entry[bag_key]).resolve())
        for entry in manifest["datasets"]
        for bag_key in ("expected_raw_bag", "expected_decoded_bag")
    }
    assert len(metadata_reads) == 4
    combined = json.loads(output.read_text(encoding="utf-8"))
    assert combined["accepted"] is True
    assert all(
        item["sha256"] == hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
        for item in combined["inputs"]
    )
    assert {
        item["role"]
        for item in combined["inputs"]
        if item["role"].startswith("ground_pair_capture_report.")
    } == {
        "ground_pair_capture_report.zero_threshold_reference",
        "ground_pair_capture_report.baseline",
        "ground_pair_capture_report.guarded",
    }

    assert bag_file_to_tamper is not None
    original_bag_bytes = bag_file_to_tamper.read_bytes()
    bag_file_to_tamper.write_bytes(original_bag_bytes + b"tamper")
    assert stage_a_acceptance.main(arguments) == 2
    capsys.readouterr()
    rejected = json.loads(output.read_text(encoding="utf-8"))
    assert rejected["accepted"] is False
    assert rejected["checks"][
        "laguna_jul26_run2.output_bag_artifact_hash_recomputed"
    ]["passed"] is False
    bag_file_to_tamper.write_bytes(original_bag_bytes)
    assert stage_a_acceptance.main(arguments) == 0
    capsys.readouterr()

    assert normal_path_to_tamper is not None
    normal_path_to_tamper.write_text("{}\n", encoding="utf-8")
    assert stage_a_acceptance.main(arguments) == 1
    assert "hash mismatch" in capsys.readouterr().err
