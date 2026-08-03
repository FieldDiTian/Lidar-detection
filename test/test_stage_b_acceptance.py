from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SEGMENTATION_CONFIG_SHA256 = (
    "b5fdcb88f32517525023d299b8e1925c16d118ea2a84bc4a68529a3b0d1a718f"
)
# Byte-for-byte snapshot of 08335ba:config/laguna_vehicle_detection.yaml.
# V1 tests must never follow the mutable checkout config: the sealed V1 bag,
# calibration, 80-byte wire, and source manifest all bind this exact file.
HISTORICAL_V1_CONFIG_ROOT = (
    ROOT / "test/fixtures/stage_b_v1"
)
HISTORICAL_V1_CONFIG_PATH = (
    HISTORICAL_V1_CONFIG_ROOT
    / "config/laguna_vehicle_detection.yaml"
)
HISTORICAL_V1_CONFIG_SHA256 = (
    "0bb026f5ed9ced93896ba2fe088c83e9dd722454cc8e140eddd3983139e12554"
)
HISTORICAL_V1_CONFIG_SIZE_BYTES = 6030
HISTORICAL_V1_ACCEPTANCE_PATH = (
    ROOT / "docs/stage_b_acceptance_historical_v1.json"
)

# These timestamps are fixed ordering witnesses for the sealed-evidence
# chronology contract.  They are deliberately independent of checkout mtimes;
# config drift is guarded by the content identity above.
LAUNCH_FIXTURE_LOCAL_STAMP = "2026-07-29-04-43-32-154203"
LAUNCH_FIXTURE_WALL_START_NS = 1_785_325_412_154_203_000
HISTORICAL_V1_CONFIG_FIXTURE_MTIME_NS = (
    LAUNCH_FIXTURE_WALL_START_NS - 2_000_000_000
)
CALIBRATION_FIXTURE_MTIME_NS = (
    LAUNCH_FIXTURE_WALL_START_NS - 1_000_000_000
)
LAUNCH_FIXTURE_MTIME_NS = LAUNCH_FIXTURE_WALL_START_NS + 100_000_000
CAPTURE_FIXTURE_MTIME_NS = LAUNCH_FIXTURE_WALL_START_NS + 200_000_000

import assess_stage_b_acceptance as acceptance_module
from assess_stage_b_acceptance import (
    EXTERNAL_PROVENANCE_CONTRACT,
    REQUIRED_STAGE_A_COMMIT,
    argument_parser,
    assess as assess_raw,
    assess_current_dual_dataset,
    build_observable_cross_tab,
    main,
    wilson_95,
)


def evaluator_check(value, threshold, passed, operator="<="):
    return {
        "operator": operator,
        "passed": passed,
        "threshold": threshold,
        "value": value,
    }


def reports():
    stamps = [100, 200, 300, 400]
    raw_points = [0, 5, 10, 50]
    matched = [False, True, True, True]
    evaluation_frames = []
    raw_frames = []
    for index, stamp in enumerate(stamps):
        evaluation_frames.append(
            {
                "stamp_ns": stamp,
                "reference_resolved": True,
                "association": {"matched": matched[index]},
            }
        )
        raw_frames.append(
            {
                "stamp_ns": stamp,
                "S_ref": True,
                "S_geom": True,
                "S_decoded_complete": True,
                "S_raw": raw_points[index] >= 1,
                "raw_roi_points": raw_points[index],
                "sensors": {
                    sensor: {
                        "minimum_capture_stamp_ns": stamp - 50,
                        "maximum_capture_stamp_ns": stamp + 50,
                        "scan_reference_stamp_ns": stamp,
                        "scan_reference_delta_ns": 0,
                        "timestamp_alignment_mode": "deskew_midpoint",
                    }
                    for sensor in ("front", "left", "right")
                },
                "target": {
                    "signed_x_bin_m": (
                        "[10,20)" if index < 2 else "[20,30)"
                    )
                },
            }
        )

    checks = {
        "eligible_scans": evaluator_check(4, 1, True, ">="),
        "associated_scans": evaluator_check(3, 1, True, ">="),
        "stage_b_output_completeness": evaluator_check(
            {"input_clouds": 4, "output_frames": 4},
            True,
            True,
            "all_equal",
        ),
        "latency_p95_ms": evaluator_check(10.0, 20.0, True),
        "overall_recall": evaluator_check(0.75, 0.80, False, ">="),
        "overall_recall_wilson_lower": evaluator_check(
            0.30, 0.55, False, ">="
        ),
        "near_abs_x_le_40_recall": evaluator_check(
            0.75, 0.80, False, ">="
        ),
        "near_recall_wilson_lower": evaluator_check(
            0.30, 0.60, False, ">="
        ),
        "p95_position_error_m": evaluator_check(3.8, 3.0, False),
        "map_p95_position_error_m": evaluator_check(3.8, 3.0, False),
    }
    evaluation = {
        "schema_version": 2,
        "verdict": "FAIL",
        "accepted": False,
        "independent_ground_truth": False,
        "reference": {"planar_only": True},
        "association": {
            "denominator": "S_ref",
            "eligible": 4,
            "matched": 3,
            "recall": 0.75,
            "wilson_95": wilson_95(3, 4),
        },
        "near_abs_x_le_40_m": {
            "denominator": "S_ref with abs(target_x)<=40m",
            "eligible": 4,
            "matched": 3,
            "recall": 0.75,
        },
        "scan_sets": {
            "S_all": {"scans": 4},
            "S_ref": {"scans": 4},
            "S_geom": {"scans": 4},
            "S_pose": {"scans": 3},
        },
        "eligibility": {
            "reference_resolved_scans": 4,
            "rejection_counts": {},
        },
        "unresolved_candidates": {
            "detections": 0,
            "frames": 0,
        },
        "signed_x_bins_m": {
            "[80,90)": {
                "eligible": 2,
                "section_v_comparable_denominator": False,
            },
            "[90,100)": {
                "eligible": 1,
                "section_v_comparable_denominator": False,
            },
            "[-90,-80)": {
                "eligible": 1,
                "section_v_comparable_denominator": False,
            },
        },
        "acceptance": {
            "checks": checks,
            "failures": [
                name for name, check in checks.items() if not check["passed"]
            ],
        },
        "diagnostics": {
            "samples": 4,
            "segmentation_samples": 4,
            "final": {
                "values": {
                    "map_sha256": (
                        "6d038d9fe1e99c1ae1f838ce4f1811b6"
                        "ea8545682c22e22a02c76b47ceac1ea9"
                    ),
                    "map_reanchor_applied": "false",
                    "output_is_2d": "true",
                    "path_models_accepted": "2",
                    "path_models_rejected": "0",
                    "pending_cloud_depth": "0",
                    "ros_time_epoch_resets": "0",
                    "pending_clouds_discarded_on_epoch_reset": "0",
                    "pending_clouds_finalized_on_epoch_reset": "0",
                }
            },
            "segmentation_final": {
                "message": "three-LiDAR set segmented and deskewed",
                "values": {
                    "motion_compensation_enabled": "true",
                    "motion_compensation_applied": "true",
                    "motion_compensation_applied_sets": "4",
                    "motion_compensation_dropped_sets": "0",
                    "motion_compensation_drop": "false",
                    "motion_compensation_failure": "none",
                    "processed_sets": "4",
                    "synchronized_sets": "4",
                },
            },
        },
        "frames": evaluation_frames,
        "pose": {"position_error_m": {"p95": 3.8}},
        "pose_map_frame": {"position_error_m": {"p95": 3.8}},
        "figure_12": {"matched_scans": 3},
        "latency_ms": {"p95": 10.0},
        "total_latency_ms": {"p95": 10.1},
    }
    raw = {
        "schema_version": 1,
        "aggregate": {
            "S_all": 4,
            "S_ref": 4,
            "S_geom": 4,
            "S_decoded_complete": 4,
            "S_raw": 3,
        },
        "methodology_alignment": {
            "figure_11_primary_denominator": "S_ref",
            "input_dimensionality": (
                "3D decoded XYZ; target ROI is a 3D oriented prism"
            ),
            "stage_b_state": (
                "planar target {x,y,yaw}; signed-x/FOV analysis is 2D"
            ),
        },
        "configuration": {
            "race_common_extrinsics": {
                "/luminar_front/points": {},
                "/luminar_left/points": {},
                "/luminar_right/points": {},
            }
        },
        "limitations": ["raw ROI is not semantic truth"],
        "frames": raw_frames,
    }
    dimension = {
        "schema_version": 1,
        "inputs": {
            "evaluation_frames": 4,
            "bag_detection_frames": 4,
            "matched_frames": 3,
        },
        "variants": {
            name: {
                "selected_heading_fixed_pose": {
                    "samples": 3,
                    "position_error_m": {"p95": 3.8},
                }
            }
            for name in (
                "nominal",
                "race_common_vehicle_width",
                "width_minus_10pct",
                "length_plus_10pct",
            )
        },
    }
    return evaluation, raw, dimension


def _artifact_identity(
    path: str,
    artifacts: list[dict[str, object]],
) -> dict[str, object]:
    entries = []
    root = Path(path)
    for artifact in sorted(
        artifacts, key=lambda item: Path(str(item["path"])).name
    ):
        artifact_path = Path(str(artifact["path"]))
        entries.append(
            {
                "path": str(artifact_path),
                "relative_path": artifact_path.name,
                "size_bytes": artifact["size_bytes"],
                "sha256": artifact["sha256"],
            }
        )
    manifest = "".join(
        f"{item['relative_path']}\0{item['size_bytes']}\0"
        f"{item['sha256']}\n"
        for item in entries
    ).encode("utf-8")
    return {
        "path": str(root),
        "files": entries,
        "file_count": len(entries),
        "total_size_bytes": sum(
            int(item["size_bytes"]) for item in entries
        ),
        "aggregate_sha256": hashlib.sha256(manifest).hexdigest(),
        "hash_kind": "full-file SHA-256 manifest",
    }


def _false_positive_proxy_local_hashes() -> dict[str, str]:
    return {
        "audit_script": "9" * 64,
        "stage_a_opponent_proxy": (
            "d6de9c6194318618f94855cf3aaa4267"
            "28088caad56ecf76dcbaf30d42553025"
        ),
        "stage_b_pose_evaluator": (
            "acb6770f7dbace57d85062703e962417"
            "6197bd909ef1dfb11846724ad1c69604"
        ),
    }


def false_positive_proxy():
    external = EXTERNAL_PROVENANCE_CONTRACT
    result_root = Path("/evidence/fresh_stage_b_result")
    result_mcap = {
        "path": str(result_root / "fresh_stage_b_result_0.mcap"),
        "size_bytes": 1000,
        "sha256": "1" * 64,
    }
    result_metadata = {
        "path": str(result_root / "metadata.yaml"),
        "size_bytes": 200,
        "sha256": "2" * 64,
    }
    raw_bag = external["data_artifacts"]["raw_vehicle_mcap"]
    repository = ROOT

    source_definitions = {
        "audit_script": {
            "path": str(
                repository
                / "scripts/audit_stage_b_false_positive_proxy.py"
            ),
            "sha256": _false_positive_proxy_local_hashes()[
                "audit_script"
            ],
            "expected_sha256": None,
        },
        "stage_a_opponent_proxy": {
            "path": str(
                repository / "scripts/evaluate_stage_a_opponent_proxy.py"
            ),
            "sha256": _false_positive_proxy_local_hashes()[
                "stage_a_opponent_proxy"
            ],
            "expected_sha256": _false_positive_proxy_local_hashes()[
                "stage_a_opponent_proxy"
            ],
        },
        "stage_b_pose_evaluator": {
            "path": str(
                repository / "scripts/evaluate_stage_b_pose.py"
            ),
            "sha256": _false_positive_proxy_local_hashes()[
                "stage_b_pose_evaluator"
            ],
            "expected_sha256": _false_positive_proxy_local_hashes()[
                "stage_b_pose_evaluator"
            ],
        },
        "race_common_transponder_converter": {
            "path": (
                "/home/roar/Documents/race_common/src/external/interfaces/"
                "transponder_interface/src/cast_transponder_interface/src/"
                "cast_transponder_interface_node.cpp"
            ),
            "sha256": (
                "a64d2e068e79d2bfb49af3c94b0e6ae"
                "173ad74c8c1bc6c60fe1e50493f858844"
            ),
            "expected_sha256": (
                "a64d2e068e79d2bfb49af3c94b0e6ae"
                "173ad74c8c1bc6c60fe1e50493f858844"
            ),
        },
        "race_common_iac_transponder_launch": {
            "path": (
                "/home/roar/Documents/race_common/src/launch/iac_launch/"
                "launch/transponder_launch/transponders.launch.py"
            ),
            "sha256": (
                "f0d3bedb1d74cf5613f50c971058e7ae"
                "e691efc610e0ec02c5c6a94bfae39dfa"
            ),
            "expected_sha256": (
                "f0d3bedb1d74cf5613f50c971058e7ae"
                "e691efc610e0ec02c5c6a94bfae39dfa"
            ),
        },
        "race_common_transponder_params": {
            "path": (
                "/home/roar/Documents/race_common/src/launch/iac_launch/"
                "param/transponder_param/"
                "cast_transponder_interface.param.yaml"
            ),
            "sha256": (
                "a141a79793b7261b980496d1626925012"
                "a45fb545b95ed4860b191a130700eaf"
            ),
            "expected_sha256": (
                "a141a79793b7261b980496d1626925012"
                "a45fb545b95ed4860b191a130700eaf"
            ),
        },
    }
    source_files = {
        name: {
            **definition,
            "size_bytes": 100,
            "sha256_matches_expected": True,
            "anchor_checks": {"contract": True},
            "all_anchor_checks_passed": True,
        }
        for name, definition in source_definitions.items()
    }
    source_check = {
        "sha256_valid": True,
        "path_matches_contract": True,
        "live_file_exists": True,
        "sha256_matches_live_file": True,
        "sha256_matches_fixed_expected": True,
        "expected_sha256_matches_contract": True,
        "anchors_match_live_file": True,
        "passed": True,
    }

    frame_classifications = [
        [
            {"classification": "target_fragment"},
            {
                "classification": "unresolved",
                "unresolved_reason": (
                    "known_untracked_observation_vehicle_present"
                ),
            },
            {"classification": "ambiguous"},
        ],
        [
            {"classification": "target_fragment"},
            {
                "classification": "unresolved",
                "unresolved_reason": (
                    "known_untracked_observation_vehicle_present"
                ),
            },
        ],
        [{"classification": "target_fragment"}],
        [],
    ]
    frames = [
        {
            "stamp_ns": stamp,
            "reference_resolved": True,
            "target_detection_event": any(
                item["classification"] == "target_fragment"
                for item in classifications
            ),
            "classifications": classifications,
        }
        for stamp, classifications in zip(
            (100, 200, 300, 400), frame_classifications
        )
    ]
    counts = {
        "target_fragments": 3,
        "definite_false_positive": 0,
        "ambiguous": 1,
        "unresolved": 2,
        "unresolved_reference": 0,
        "total": 6,
    }
    sensitivity = {
        name: {
            "classification_counts": dict(counts),
            "definite_detections_per_all_output_frame": None,
            "target_detection_events": 3,
        }
        for name in (
            "nominal",
            "tighter_inflation",
            "looser_inflation",
            "tracked_pose_as_center",
        )
    }
    result_identity = _artifact_identity(
        str(Path(result_mcap["path"]).parent),
        [result_mcap, result_metadata],
    )
    raw_identity = _artifact_identity(raw_bag["path"], [raw_bag])
    return {
        "schema_version": 2,
        "artifact_kind": "stage_b_false_positive_proxy_audit",
        "accepted": True,
        "failures": [],
        "verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
        "does_not_authorize_stage_b_commit": True,
        "does_not_establish_section_v_reproduction": True,
        "contract": {
            "paper_comparison": (
                "Figure-11-comparable conditional proxy, not exact "
                "paper-labeler reproduction"
            ),
            "reference": (
                "transponder-derived id=10 planar pose; not independent "
                "semantic ground truth"
            ),
            "assumption": (
                "closed-world single-opponent labeling is optional and "
                "never inferred from telemetry cardinality"
            ),
            "classification_partition": [
                "target_fragment",
                "definite_false_positive",
                "ambiguous",
                "unresolved",
                "unresolved_reference",
            ],
            "target_event_rule": (
                "at most one event per frame; additional fully-inside "
                "clusters are over-segmentation"
            ),
            "false_positive_denominator": "all Stage-B output frames",
            "online_classifier_changed": False,
            "minimum_return_gate_added": False,
            "height_gate_added": False,
            "pcd_distance_gate_added": False,
        },
        "configuration": {
            "assume_single_opponent_no_other_on_track_obstacle": False,
            "known_untracked_observation_vehicle_present": True,
            "outside_id10_classification": "unresolved",
            "unresolved_reason": (
                "known_untracked_observation_vehicle_present"
            ),
            "planar_only": True,
        },
        "inputs": {
            "stage_b_result_bag": result_identity,
            "raw_reference_bag": raw_identity,
        },
        "source_binding": {
            "files": source_files,
            "checks": {
                name: dict(source_check) for name in source_definitions
            },
            "all_verified": True,
        },
        "result_integrity": {
            "detection_frames": 4,
            "cluster_frames": 4,
            "detection_duplicate_stamps": 0,
            "cluster_duplicate_stamps": 0,
            "exact_stamp_multiset_join": True,
            "topic_counts": {
                "/lidar_detection/vehicle_detections": 4,
                "/lidar_detection/clustered_non_ground_points": 4,
            },
            "candidate_detections": 6,
            "resolved_reference_frames": 4,
            "reference_resolution_fraction": 1.0,
            "join_failure_counts": {},
            "reference_resolution_failure_counts": {},
        },
        "reference_integrity": {
            "scene_label_policy": "open_world_unresolved_outside_target",
            "closed_world_assumption_explicitly_declared": False,
            "known_untracked_observation_vehicle_present": True,
            "physical_scene_independently_verified": False,
            "telemetry_is_not_exhaustive_semantic_truth": True,
        },
        "nominal": {
            "classification_counts": counts,
            "target_detection": {
                "events": 3,
                "event_rule": "at least one fully-inside target fragment",
                "at_most_one_event_per_output_frame": True,
                "oversegmentation_fragments": 0,
            },
            "false_positive_proxy": {
                "semantic_false_positive_rate_available": False,
                "unavailable_reason": (
                    "outside-id10 candidates are not exhaustively labeled"
                ),
                "definite_detection_count": None,
                "normalization_denominator_all_output_frames": 4,
                "definite_detections_per_all_output_frame": None,
                "scans_with_definite_false_positive": None,
                "scan_fraction_with_definite_false_positive": None,
                "ambiguous_detection_count": 1,
                "scans_with_ambiguous": 1,
                "unresolved_detection_count": 2,
                "scans_with_unresolved": 2,
                "unresolved_reason": (
                    "known_untracked_observation_vehicle_present"
                ),
                "unresolved_reference_detection_count": 0,
                "scans_with_unresolved_reference": 0,
                "unresolved_reference_reason": "reference_not_resolved",
                "lower_bound_is_definite_only": None,
                "upper_bound_definite_plus_ambiguous_per_frame": None,
                "by_detection_relative_x_bin_m": {},
            },
            "frames": frames,
        },
        "sensitivity": sensitivity,
        "limitations": [
            (
                "The synchronized transponder pose is not point-level "
                "semantic ground truth."
            )
        ],
    }


def provenance():
    result = copy.deepcopy(EXTERNAL_PROVENANCE_CONTRACT)
    verification = {}

    def exact(name, value):
        verification[name] = {
            "actual": value,
            "expected": value,
            "passed": True,
        }

    exact("race_common_head", result["race_common"]["head"])
    exact(
        "race_common_boundary_publisher_sha256",
        result["race_common"]["boundary_publisher"]["sha256"],
    )
    exact("race_metadata_head", result["race_metadata"]["head"])
    exact("perception_ws_head", result["perception_ws"]["head"])
    exact(
        "extrinsics_urdf_sha256",
        result["race_metadata"]["extrinsics_urdf"]["sha256"],
    )
    mesh = result["race_metadata"]["visual_envelope_mesh"]
    exact("visual_envelope_mesh_sha256", mesh["sha256"])
    exact(
        "visual_mesh_triangle_count",
        mesh["binary_stl_triangles"],
    )
    exact("visual_mesh_raw_span_x", mesh["raw_span_x"])
    exact("visual_mesh_raw_span_z", mesh["raw_span_z"])
    exact(
        "visual_mesh_derived_planar_width_m",
        mesh["derived_planar_width_m"],
    )
    exact(
        "visual_mesh_derived_planar_length_m",
        mesh["derived_planar_length_m"],
    )
    exact(
        "perception_decoder_sha256",
        result["perception_ws"]["decoder"]["sha256"],
    )
    exact(
        "perception_decode_config_sha256",
        result["perception_ws"]["decode_config"]["sha256"],
    )
    small = result["perception_ws"]["small_gicp"]
    exact(
        "small_gicp_parent_gitlink_head",
        small["parent_gitlink_head"],
    )
    exact("small_gicp_checkout_head", small["checkout_head"])
    exact("small_gicp_checkout_clean", small["checkout_clean"])
    exact("small_gicp_consumer_dir", small["consumer"]["dir"])
    exact(
        "small_gicp_consumer_build_type",
        small["consumer"]["build_type"],
    )
    exact(
        "small_gicp_consumer_include_dir",
        small["consumer"]["include_dir"],
    )
    exact(
        "small_gicp_consumer_library_path",
        small["consumer"]["library_path"],
    )
    for name, verification_name in (
        ("config", "small_gicp_config_sha256"),
        ("config_version", "small_gicp_config_version_sha256"),
        ("targets", "small_gicp_targets_sha256"),
        ("targets_release", "small_gicp_targets_release_sha256"),
        (
            "targets_relwithdebinfo",
            "small_gicp_targets_relwithdebinfo_sha256",
        ),
    ):
        exact(
            verification_name,
            small["config_files"][name]["sha256"],
        )
    exact(
        "small_gicp_installed_header_file_count",
        small["installed_headers"]["file_count"],
    )
    exact(
        "small_gicp_installed_headers_manifest_sha256",
        small["installed_headers"]["manifest_sha256"],
    )
    exact(
        "small_gicp_source_headers_manifest_sha256",
        small["source_headers"]["manifest_sha256"],
    )
    exact("small_gicp_source_install_headers_match", True)
    exact(
        "small_gicp_library_size_bytes",
        small["library"]["size_bytes"],
    )
    exact(
        "small_gicp_library_sha256",
        small["library"]["sha256"],
    )
    exact(
        "small_gicp_producer_source_dir",
        small["producer"]["source_dir"],
    )
    exact(
        "small_gicp_producer_install_prefix",
        small["producer"]["install_prefix"],
    )
    exact(
        "small_gicp_producer_build_type",
        small["producer"]["build_type"],
    )
    exact(
        "small_gicp_producer_openmp",
        small["producer"]["openmp"],
    )
    for artifact_name, artifact in result["data_artifacts"].items():
        exact(f"{artifact_name}_size_bytes", artifact["size_bytes"])
        exact(f"{artifact_name}_sha256", artifact["sha256"])
    result["verification"] = verification
    result["all_verified"] = True
    return result


def wire():
    return {
        "schema_version": 1,
        "accepted": True,
        "failures": [],
        "topics": {
            "detections": {
                "frames": 4,
                "unique_header_stamps": 4,
                "points": 12,
                "maximum_absolute_z_m": 0.0,
            },
            "markers": {
                "frames": 4,
                "unique_header_stamps": 4,
                "line_strip_add": 12,
                "arrow_add": 12,
                "cube_any_action": 0,
                "other": 0,
                "maximum_absolute_geometry_z_m": 0.0,
            },
            "map_poses": {
                "frames": 4,
                "unique_header_stamps": 4,
                "poses": 12,
                "maximum_absolute_z_m": 0.0,
                "maximum_absolute_qx_qy": 0.0,
                "maximum_quaternion_norm_error": 0.0,
            },
        },
        "cross_topic": {
            "shared_unique_header_stamps": 4,
            "detection_map_pose_shared_unique_header_stamps": 4,
        },
    }


def motion():
    stamps = [100, 200, 300, 400]
    residuals = [0.1, 0.3, 0.8, 1.2]
    interpolation = {
        endpoint: {
            "queries": 4,
            "resolved": 4,
            "unresolved": 0,
            "bracket_gap_s": {"n": 4},
        }
        for endpoint in (
            "ego_start",
            "ego_end",
            "target_start",
            "target_end",
        )
    }
    return {
        "schema_version": 1,
        "artifact": "stage_b_motion_distortion_evidence",
        "planar_only": True,
        "acceptance_gated": False,
        "summary": {
            "scan_count": 4,
            "S_ref_scans": 4,
            "non_S_ref_scans": 0,
            "reference_resolved_scans": 4,
            "motion_distribution_scans": 4,
            "scans_with_any_unresolved_endpoint": 0,
            "all_S_ref_capture_intervals_valid": True,
            "all_S_ref_endpoint_interpolations_resolved": True,
            (
                "deskewed_ego_frame_uncompensated_target_motion_"
                "residual_m"
            ): {"n": 4},
            "interpolation": interpolation,
        },
        "timing": {
            "window_count": 1,
            "windows": [{"scan_count": 4}],
            "scan_acquisition_span": {
                "S_ref_count": 4,
                "S_ref_capture_span_s": {
                    "n": 4,
                    "minimum": 0.0000001,
                    "median": 0.0000001,
                    "p95": 0.0000001,
                    "maximum": 0.0000001,
                    "mean": 0.0000001,
                },
            },
        },
        "deskew_evidence": {
            "deskew_applied": True,
            "scope": "ego_motion_only",
            "target_motion_compensated": False,
            "S_all_scans": 4,
            "diagnostic_samples": 4,
            "segmentation_diagnostic_samples": 4,
            "synchronized_sets": 4,
            "processed_sets": 4,
            "ego_deskew_applied_sets": 4,
            "ego_deskew_dropped_sets": 0,
            "all_S_all_sets_ego_deskewed": True,
            "diagnostic_message": (
                "three-LiDAR set segmented and deskewed"
            ),
        },
        "evidence_binding": {
            "result_binding_matches_evaluation": True,
            "semantic_stamps_match_evaluation": True,
            "S_ref_stamps_match_evaluation": True,
            "frame_count": 4,
            "S_ref_count": 4,
            "non_S_ref_count": 0,
            "required_sensors": ["front", "left", "right"],
            "timestamp_alignment_mode": "deskew_midpoint",
            "semantic_reference_delta_ns": 0,
            "all_S_ref_capture_intervals_complete": True,
            "all_S_ref_semantic_stamps_are_integer_midpoints": True,
            "S_ref_capture_span_s": {"n": 4},
            "evaluation_result_binding": {},
            "raw_observability_result_binding": {},
        },
        "paper_alignment": {
            "paper_assumption_supported": False,
            "deskew_applied": True,
            "deskew_scope": "ego_motion_only",
            "target_motion_compensated": False,
            "laguna_scan_acquisition_span_s": 0.0000001,
            "qualification": (
                "the paper defines no numeric negligible-distortion "
                "threshold; this is advisory"
            ),
        },
        "frames": [
            {
                "stamp_ns": stamp,
                "S_ref": True,
                "reference_resolved": True,
                "motion_distribution_member": True,
                "capture_interval": {
                    "minimum_capture_stamp_ns": stamp - 50,
                    "maximum_capture_stamp_ns": stamp + 50,
                    "acquisition_span_ns": 100,
                    "acquisition_span_s": 0.0000001,
                    "semantic_stamp_ns": stamp,
                    "integer_midpoint_ns": stamp,
                    "semantic_stamp_delta_ns": 0,
                    "timestamp_alignment_mode": "deskew_midpoint",
                    "source_sensors": ["front", "left", "right"],
                },
                "deskew": {
                    "applied": True,
                    "scope": "ego_motion_only",
                    "target_motion_compensated": False,
                },
                "measurements": {
                    (
                        "deskewed_ego_frame_uncompensated_target_motion_"
                        "residual_m"
                    ): {
                        "magnitude": residual,
                        "status": (
                            "POST_EGO_DESKEW_UNCOMPENSATED_TARGET_MOTION_"
                            "RESIDUAL"
                        ),
                    },
                    (
                        "pre_deskew_ego_fixed_target_cg_displacement_"
                        "counterfactual_m"
                    ): {
                        "magnitude": residual,
                        "status": "PRE_DESKEW_COUNTERFACTUAL",
                    },
                },
            }
            for stamp, residual in zip(stamps, residuals)
        ],
    }


def replay_time():
    repository = Path(__file__).resolve().parents[1]
    safety = {
        name: {"all_zero": True, "observed_values": [0]}
        for name in (
            "frame_errors",
            "no_pose_frames",
            "odometry_frame_errors",
            "odometry_wait_timeouts",
            "pending_cloud_overflows",
            "pending_clouds_discarded_on_epoch_reset",
            "processing_errors",
        )
    }
    safety["pending_clouds_finalized_on_epoch_reset"] = {
        "field_present_on_every_diagnostic": True,
        "initial": 0,
        "final": 0,
    }
    bundle_contract = {
        "complete_bundle_count": 4,
        "processed_output_bundles": 3,
        "exact_stage_b_output_publish_order": True,
        "header_stamp_sequences_match": True,
        "latency_topic_matches_diagnostic": True,
        "stage_a_processed_sets_matches_stage_b_input_and_output": True,
        "total_latency_topic_matches_diagnostic": True,
    }
    epochs = [
        {
            "reset_contract_passed": True,
            "path_reaccepted": True,
            "processed_outputs_present": True,
            "active_path_after_reaccept": True,
            "first_active_path_stamp_ns": 0,
        }
        for _ in range(4)
    ]
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_replay_time_audit",
        "accepted": True,
        "failures": [],
        "requirements": {
            "minimum_slow_odometry_wait_ms_strictly_greater_than": 100.0,
            "minimum_loop_internal_backward_jumps": 3,
            "pending_timeout_clock": "ROS_TIME",
            "lossless_epoch_reset": {
                "pending_clouds_discarded_on_epoch_reset": 0,
                (
                    "pending_clouds_finalized_on_epoch_reset_"
                    "field_required"
                ): True,
            },
        },
        "source_binding": {
            "vehicle_detection_node": {
                "path": str(
                    repository / "src/vehicle_detection_node.cpp"
                ),
                "sha256": "e" * 64,
                "anchor_checks": {"timeout_clock_is_ros_time": True},
                "all_anchor_checks_passed": True,
            },
            "replay_epoch_guard": {
                "path": str(
                    repository
                    / "include/lidar_detection/replay_epoch_guard.hpp"
                ),
                "sha256": "f" * 64,
                "anchor_checks": {"strict_backward_comparison": True},
                "all_anchor_checks_passed": True,
            },
        },
        "slow_replay": {
            "frame_bundles": {
                **bundle_contract,
                "odometry_wait_ms": {"maximum": 150.0},
            },
            "clock": {
                "internal_backward_jump_count": 0,
                "record_to_net_ros_elapsed_ratio": 10.0,
            },
            "safety_counters": copy.deepcopy(safety),
            "processed_outputs_present": True,
            "temporal_counters_all_zero": True,
            "final_pending_cloud_depth": 0,
            "odometry_wait_exercised": True,
        },
        "loop_replay": {
            "frame_bundles": dict(bundle_contract),
            "cluster_input_detection_output_pairing": {
                "cluster_inputs": 4,
                "detection_outputs": 4,
                "exact_ordered_bijection": True,
            },
            "clock": {"internal_backward_jump_count": 3},
            "safety_counters": copy.deepcopy(safety),
            "final_pending_cloud_depth": 0,
            "ros_time_epoch_resets": {
                "loop_interval_delta": 3,
                "loop_interval_exactly_matches_internal_jumps": True,
            },
            "pending_clouds_finalized_on_epoch_reset": {
                "field_present_and_monotonic": True,
            },
            "epochs": epochs,
            "all_epochs_reaccepted_path": True,
            "all_epochs_have_processed_outputs": True,
            "foxglove_epoch_cleanup": {
                (
                    "all_resets_have_exactly_one_deleteall_"
                    "empty_pose_pair"
                ): True,
                "reset_events": [{}, {}, {}],
            },
        },
        "cross_capture_continuity": {
            "reported_only_not_acceptance_gated": True,
        },
    }


def source_manifest():
    return {
        "repository_head": REQUIRED_STAGE_A_COMMIT,
        "_live_recomputed_match": True,
        "file_count": (
            len(acceptance_module.STAGE_B_CORE_PATHS)
            + len(acceptance_module.STAGE_B_CPP_TEST_PATHS)
            + len(acceptance_module.STAGE_B_PYTHON_TEST_PATHS)
        ),
        "manifest_sha256": "a" * 64,
        "files": [
            {
                "path": (
                    "include/lidar_detection/segmentation_types.hpp"
                ),
                "sha256": "3" * 64,
            },
            {
                "path": "src/range_image_segmenter.cpp",
                "sha256": "4" * 64,
            },
            {
                "path": "src/segmentation_node.cpp",
                "sha256": "5" * 64,
            },
            {
                "path": "config/laguna_segmentation.yaml",
                "sha256": SEGMENTATION_CONFIG_SHA256,
            },
            {
                "path": "config/laguna_vehicle_detection.yaml",
                "sha256": HISTORICAL_V1_CONFIG_SHA256,
            },
            {
                "path": (
                    "include/lidar_detection/"
                    "perception_ws_luminar_adapter.hpp"
                ),
                "sha256": "7" * 64,
            },
            {
                "path": "src/perception_ws_luminar_adapter.cpp",
                "sha256": "8" * 64,
            },
            {
                "path": "src/vehicle_pose_estimator.cpp",
                "sha256": "d" * 64,
            },
            {
                "path": "src/vehicle_detection_node.cpp",
                "sha256": "e" * 64,
            },
            {
                "path": (
                    "include/lidar_detection/replay_epoch_guard.hpp"
                ),
                "sha256": "f" * 64,
            },
            {
                "path": "scripts/audit_stage_b_false_positive_proxy.py",
                "sha256": _false_positive_proxy_local_hashes()[
                    "audit_script"
                ],
            },
            {
                "path": "scripts/evaluate_stage_a_opponent_proxy.py",
                "sha256": _false_positive_proxy_local_hashes()[
                    "stage_a_opponent_proxy"
                ],
            },
            {
                "path": "scripts/evaluate_stage_b_pose.py",
                "sha256": _false_positive_proxy_local_hashes()[
                    "stage_b_pose_evaluator"
                ],
            },
        ],
    }


def canonical_result_manifest(
    proxy,
    *,
    expected_frames: int = 960,
    expected_windows: int = 8,
    expected_frames_per_window: int = 120,
):
    identity = copy.deepcopy(proxy["inputs"]["stage_b_result_bag"])
    identity["path"] = str(Path(identity["path"]).resolve())
    digest = "7" * 64
    topics = {
        f"/lidar_detection/topic_{index}": expected_frames
        for index in range(9)
    }
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "accepted": True,
        "failures": [],
        "_live_recomputed_match": True,
        "_requested_result_bag_path": identity["path"],
        "result_bag": identity,
        "semantic_contract": {
            "expected_frame_count": expected_frames,
            "expected_window_count": expected_windows,
            "expected_frames_per_window": expected_frames_per_window,
            "frame_count": expected_frames,
            "topic_counts": topics,
            "semantic_stamp_sha256": digest,
            "topic_semantic_stamp_sha256": {
                topic: digest for topic in topics
            },
            "windows": [
                {
                    "index": index,
                    "frame_count": expected_frames_per_window,
                }
                for index in range(expected_windows)
            ],
        },
        "result_binding": {
            "aggregate_sha256": identity["aggregate_sha256"],
            "semantic_stamp_sha256": digest,
        },
    }


def frozen_config_parameters():
    return {
        "estimator.soft_boundary_center_enabled": True,
        "estimator.offline_reference_bias_correction_enabled": True,
        "estimator.center_bias_min_range_m": 12.0,
        "estimator.center_bias_max_range_m": 100.0,
        "estimator.radial_bias_intercept_m": -0.9048396155951788,
        "estimator.radial_bias_slope": 0.007439964410256283,
        "estimator.tangential_bias_intercept_m": -0.11638297193265519,
        "estimator.tangential_bias_slope": 0.02439289343425735,
    }


def accepted_vehicle_detection_config_evidence():
    evidence = acceptance_module._vehicle_detection_config_evidence(
        HISTORICAL_V1_CONFIG_ROOT
    )
    identity = evidence["identity"]
    assert identity["sha256"] == HISTORICAL_V1_CONFIG_SHA256
    assert identity["size_bytes"] == HISTORICAL_V1_CONFIG_SIZE_BYTES
    assert evidence["config_parameters"] == frozen_config_parameters()
    return evidence


def test_historical_v1_config_fixture_matches_acceptance_golden():
    evidence = accepted_vehicle_detection_config_evidence()
    assert Path(evidence["identity"]["path"]) == (
        HISTORICAL_V1_CONFIG_PATH.resolve()
    )
    summary = json.loads(
        HISTORICAL_V1_ACCEPTANCE_PATH.read_text(
            encoding="utf-8"
        )
    )
    assert (
        summary["runtime_binding"]["vehicle_detection_config_sha256"]
        == HISTORICAL_V1_CONFIG_SHA256
    )


def capture_report(manifest):
    contract = manifest["semantic_contract"]
    layout = (
        contract["expected_frame_count"],
        contract["expected_window_count"],
        contract["expected_frames_per_window"],
    )
    offsets = (
        list(acceptance_module.SEALED_DECODED_OFFSETS_S)
        if layout == acceptance_module.SEALED_RESULT_LAYOUT
        else [493.0, 646.0, 751.0, 903.0, 938.0, 1218.0, 1262.0, 1528.0]
    )
    output_bag = manifest["result_bag"]["path"]
    output_path = Path(output_bag)
    launch_path = (
        output_path.parent / f"{output_path.name}_run_logs" / "launch.log"
    )
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "output_bag": output_bag,
        "runtime_binding": {
            "segmentation_config": {
                "sha256": SEGMENTATION_CONFIG_SHA256,
            },
            "vehicle_detection_config": {
                "sha256": HISTORICAL_V1_CONFIG_SHA256,
            },
        },
        "topic_counts": copy.deepcopy(contract["topic_counts"]),
        "windows": [
            {"decoded_offset_s": offset, "duration_s": 12.0}
            for offset in offsets
        ],
        "_file_identity": {
            "path": "/evidence/capture.json",
            "size_bytes": 100,
            "mtime_ns": CAPTURE_FIXTURE_MTIME_NS,
            "sha256": "1" * 64,
        },
        "_launch_log_evidence": {
            "identity": {
                "path": str(launch_path),
                "size_bytes": 100,
                "mtime_ns": LAUNCH_FIXTURE_MTIME_NS,
                "sha256": "2" * 64,
            },
            "wall_start_ns": LAUNCH_FIXTURE_WALL_START_NS,
            "evidence_kind": (
                "ros2_launch_log_directory_wall_timestamp"
            ),
        },
    }


def center_calibration_report():
    window_keys = list(acceptance_module.DEVELOPMENT_WINDOW_KEYS)
    parameters = frozen_config_parameters()
    windows = [
        {
            "key": key,
            "scenario": key.split(":")[0],
            "index": int(key.split(":")[1]),
            "all_frames": 120,
        }
        for key in window_keys
    ]
    folds = [
        {
            "held_out_window": copy.deepcopy(window),
            "training_window_keys": [
                key for key in window_keys if key != window["key"]
            ],
        }
        for window in windows
    ]
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_center_calibration_development_cv",
        "inputs": {
            "development_whitelist_verified": True,
            "scenarios": {
                name: {
                    "development_whitelist_verified": True,
                    "pre_nms_input": False,
                }
                for name in ("formal", "fresh")
            },
        },
        "method": {
            "ground_truth_policy": {
                "sealed_offsets_read": [],
                "raw_or_decoded_bag_read": False,
            },
        },
        "fold_definition": {
            "strategy": "leave_one_contiguous_window_out",
            "whole_window_only": True,
            "ordered_window_keys": window_keys,
            "windows": windows,
        },
        "leave_one_window_out": {"folds": folds},
        "frozen_model": {
            "config_parameters": copy.deepcopy(parameters),
            "model": {
                "range_domain_m": {
                    "minimum": parameters[
                        "estimator.center_bias_min_range_m"
                    ],
                    "maximum": parameters[
                        "estimator.center_bias_max_range_m"
                    ],
                },
                "radial_detector_minus_reference_m": {
                    "intercept": parameters[
                        "estimator.radial_bias_intercept_m"
                    ],
                    "slope_per_m": parameters[
                        "estimator.radial_bias_slope"
                    ],
                },
                "tangential_detector_minus_reference_m": {
                    "intercept": parameters[
                        "estimator.tangential_bias_intercept_m"
                    ],
                    "slope_per_m": parameters[
                        "estimator.tangential_bias_slope"
                    ],
                },
            },
        },
        "_file_identity": {
            "path": "/evidence/center_calibration.json",
            "size_bytes": 100,
            "mtime_ns": CALIBRATION_FIXTURE_MTIME_NS,
            "sha256": "3" * 64,
        },
        "_live_vehicle_detection_config": {
            "identity": {
                "path": str(
                    HISTORICAL_V1_CONFIG_PATH.resolve()
                ),
                "size_bytes": HISTORICAL_V1_CONFIG_SIZE_BYTES,
                "mtime_ns": (
                    HISTORICAL_V1_CONFIG_FIXTURE_MTIME_NS
                ),
                "sha256": HISTORICAL_V1_CONFIG_SHA256,
            },
            "config_parameters": copy.deepcopy(parameters),
        },
    }


def stage_a_acceptance(source):
    files = {item["path"]: item["sha256"] for item in source["files"]}
    return {
        "schema_version": 2,
        "stage": "A - Point Cloud Segmentation",
        "accepted": True,
        "failures": [],
        "_required_commit": REQUIRED_STAGE_A_COMMIT,
        "_required_commit_is_ancestor": True,
        "artifact_sha256": {
            "segmentation_types_source": files[
                "include/lidar_detection/segmentation_types.hpp"
            ],
            "range_image_segmenter_source": files[
                "src/range_image_segmenter.cpp"
            ],
            "segmentation_node_source": files["src/segmentation_node.cpp"],
            "laguna_segmentation_config": files[
                "config/laguna_segmentation.yaml"
            ],
            "perception_ws_adapter_header": files[
                "include/lidar_detection/"
                "perception_ws_luminar_adapter.hpp"
            ],
            "perception_ws_adapter_source": files[
                "src/perception_ws_luminar_adapter.cpp"
            ],
        },
    }


def test_tested_source_scope_closes_shared_stage_a_runtime() -> None:
    assert {
        "include/lidar_detection/multi_sensor_merger.hpp",
        "include/lidar_detection/perception_ws_luminar_adapter.hpp",
        "src/multi_sensor_merger.cpp",
        "src/perception_ws_luminar_adapter.cpp",
        "scripts/evaluate_stage_a_opponent_proxy.py",
    }.issubset(acceptance_module.STAGE_B_CORE_PATHS)
    assert acceptance_module.STAGE_B_PYTHON_TEST_PATHS == (
        "test/test_laguna_config.py",
    )


def test_tested_source_producer_emits_consumer_mtime_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "CMakeLists.txt"
    source.write_text("project(source_identity_fixture)\n", encoding="utf-8")
    monkeypatch.setattr(
        acceptance_module, "STAGE_B_CORE_PATHS", ("CMakeLists.txt",)
    )
    monkeypatch.setattr(acceptance_module, "STAGE_B_CPP_TEST_PATHS", ())
    monkeypatch.setattr(acceptance_module, "STAGE_B_PYTHON_TEST_PATHS", ())
    monkeypatch.setattr(
        acceptance_module, "_git_head", lambda repository: "1" * 40
    )

    manifest = acceptance_module.audit_tested_source(tmp_path)

    assert manifest["file_count"] == 1
    assert manifest["files"][0]["mtime_ns"] == source.stat().st_mtime_ns
    assert isinstance(manifest["files"][0]["mtime_ns"], int)


def assess(
    evaluation,
    raw_observability,
    false_positive,
    dimension_sensitivity,
    wire_audit,
    motion_distortion,
    replay,
    track,
    test_evidence,
    external_provenance,
    tested_source,
):
    manifest = canonical_result_manifest(false_positive)
    for report in (
        evaluation,
        raw_observability,
        false_positive,
        dimension_sensitivity,
        wire_audit,
        motion_distortion,
    ):
        report["result_binding"] = copy.deepcopy(
            manifest["result_binding"]
        )
    motion_distortion["evidence_binding"][
        "evaluation_result_binding"
    ] = copy.deepcopy(manifest["result_binding"])
    motion_distortion["evidence_binding"][
        "raw_observability_result_binding"
    ] = copy.deepcopy(manifest["result_binding"])
    return assess_raw(
        evaluation,
        raw_observability,
        false_positive,
        dimension_sensitivity,
        wire_audit,
        motion_distortion,
        replay,
        track,
        test_evidence,
        external_provenance,
        tested_source,
        manifest,
        stage_a_acceptance(tested_source),
        capture_report(manifest),
        center_calibration_report(),
    )


def track_reference():
    def triplet(index: int, occurrence_count: int):
        distances = {
            entity: {
                "minimum": 0.0,
                "median": 0.5,
                "p95": 5.0,
                "maximum": 6.0,
            }
            for entity in ("actual", "midpoint", "left", "right")
        }
        closures = {
            entity: {"closed": True}
            for entity in ("actual", "midpoint", "left", "right")
        }
        return {
            "signature_sha256": str(index + 1) * 64,
            "occurrence_count": occurrence_count,
            "equal_point_counts": True,
            "finite_xy": True,
            "all_paths_closed": True,
            "boundary_width_strictly_positive": True,
            "boundary_width_m": {"minimum": 3.0},
            "point_counts": {
                "actual": 100,
                "left": 100,
                "right": 100,
            },
            "closure": closures,
            "map_raw_xy_nearest_distance_m": distances,
        }

    repository = Path(__file__).resolve().parents[1]
    external = EXTERNAL_PROVENANCE_CONTRACT
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_track_reference_audit",
        "accepted": True,
        "failures": [],
        "contract": {
            "paper_ref_definition": "track center line",
            "ref_source": "paired_boundary_midpoint",
            "ref_dimensionality": "planar_xy_tangent",
            "actual_path_role": (
                "semantic_stamp_pairing_and_fixed_map_identity_probe"
            ),
            "actual_path_drives_ref": False,
            "path_pose_quaternions_used_for_heading": False,
            "path_order_defines_directed_tangent": True,
            "map_query_role": "identity_and_frame_conformance_only",
        },
        "thresholds": {
            "expected_complete_stamps": 168,
            "expected_unique_triplets": 3,
            "map_raw_xy_median_max_m": 2.0,
            "map_raw_xy_p95_max_m": 10.0,
        },
        "bag_pairing": {
            "topics": [
                "/bmp/actual_path",
                "/bmp/left_boundary",
                "/bmp/right_boundary",
            ],
            "topic_message_counts": {
                "/bmp/actual_path": 168,
                "/bmp/left_boundary": 168,
                "/bmp/right_boundary": 168,
            },
            "semantic_header_stamps": 168,
            "complete_triplets": 168,
            "unique_triplets": 3,
            "incomplete_triplets": {},
            "duplicate_topics": [],
            "frame_errors": [],
        },
        "actual_and_midpoint_are_interchangeable": False,
        "map_conformance": {
            "all_unique_triplets_within_thresholds": True,
            "gated_entities": ["actual", "midpoint", "left", "right"],
        },
        "provenance": {
            "raw_bag": {
                "path": external["data_artifacts"]["raw_vehicle_mcap"][
                    "path"
                ],
                "size_bytes": external["data_artifacts"][
                    "raw_vehicle_mcap"
                ]["size_bytes"],
            },
            "fixed_map": {
                "path": (
                    "/media/roar/data1/rosbags/Laguna/maps/"
                    "laguna26_master_consistent.pcd"
                ),
                "sha256": (
                    "6d038d9fe1e99c1ae1f838ce4f1811b6"
                    "ea8545682c22e22a02c76b47ceac1ea9"
                ),
                "point_count": 32_494_754,
            },
            "source_contract": {
                "passed": True,
                "checks": {
                    "publisher_selects_current_ego_ttl": True,
                    "left_is_waypoint_left_bound": True,
                    "right_is_waypoint_right_bound": True,
                    "actual_is_waypoint_location": True,
                    "actual_is_published_by_selected_ttl": True,
                    "ref_x_is_boundary_midpoint": True,
                    "ref_y_is_boundary_midpoint": True,
                    "estimator_receives_only_boundaries": True,
                    "actual_is_map_identity_probe": True,
                },
                "files": {
                    "race_common_boundary_publisher": {
                        "path": external["race_common"][
                            "boundary_publisher"
                        ]["path"],
                        "sha256": external["race_common"][
                            "boundary_publisher"
                        ]["sha256"],
                    },
                    "local_vehicle_pose_estimator": {
                        "path": str(
                            repository
                            / "src/vehicle_pose_estimator.cpp"
                        ),
                        "sha256": "d" * 64,
                    },
                    "local_vehicle_detection_node": {
                        "path": str(
                            repository
                            / "src/vehicle_detection_node.cpp"
                        ),
                        "sha256": "e" * 64,
                    },
                },
            },
        },
        "unique_triplets": [
            triplet(0, 50),
            triplet(1, 40),
            triplet(2, 78),
        ],
    }


def evidence_fixture():
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_test_evidence",
        "accepted": True,
        "failures": [],
        "counts": {
            "default": {
                "registered_suites": 10,
                "result_files": 10,
                "tests": 100,
                "passed": 99,
                "failures": 0,
                "errors": 0,
                "skipped": 1,
                "disabled": 0,
            },
            "opt_in": {
                "registered_suites": 1,
                "result_files": 1,
                "tests": 1,
                "passed": 1,
                "failures": 0,
                "errors": 0,
                "skipped": 0,
                "disabled": 0,
            },
        },
        "tested_source": {
            "manifest_artifact_sha256": "c" * 64,
            "manifest_sha256": "a" * 64,
            "file_count": (
                len(acceptance_module.STAGE_B_CORE_PATHS)
                + len(acceptance_module.STAGE_B_CPP_TEST_PATHS)
                + len(acceptance_module.STAGE_B_PYTHON_TEST_PATHS)
            ),
            "files_verified": True,
            "latest_scoped_source_mtime_ns": 100,
            "latest_scoped_source_paths": [
                "scripts/assess_stage_b_acceptance.py"
            ],
        },
        "build_evidence": {
            "compiled_gtest_binary_count": 2,
            "runtime_binary_count": 4,
            "binary_count": 6,
            "all_binaries_exist": True,
            "all_binaries_fresh_vs_source": True,
            "binaries": [
                {
                    "path": f"binary-{index}",
                    "role": (
                        "compiled_gtest"
                        if index < 2
                        else (
                            "build_runtime"
                            if index < 4
                            else "installed_runtime"
                        )
                    ),
                    "exists": True,
                    "size_bytes": 1024,
                    "fresh_vs_source": True,
                    "sha256": "b" * 64,
                    "mtime_ns": 200,
                }
                for index in range(6)
            ],
        },
        "commands": {
            "build": "colcon build --cmake-clean-first",
            "default_full_suite": (
                "colcon test --packages-select lidar_detection"
            ),
            "opt_in_real_map": (
                "LIDAR_DETECTION_REAL_MAP=/fixed/map "
                "test_map_surface_index "
                "--gtest_filter=*OptInExactLagunaMasterRuntimeAudit"
            ),
        },
        "map": {
            "path": "map.pcd",
            "expected_sha256": (
                "6d038d9fe1e99c1ae1f838ce4f1811b6"
                "ea8545682c22e22a02c76b47ceac1ea9"
            ),
            "actual_sha256": (
                "6d038d9fe1e99c1ae1f838ce4f1811b6"
                "ea8545682c22e22a02c76b47ceac1ea9"
            ),
            "sha256_matches": True,
        },
        "default_suite": {
            "missing_suites": [],
            "unexpected_result_files": [],
            "stage_b_skip_contract_passed": True,
            "unexpected_skipped_test_names": [],
            "invalid_stage_c_optional_skip_suites": [],
            "only_expected_real_map_skip": True,
        },
        "real_map_opt_in": {
            "default_status": "skipped",
            "dedicated_status": "passed",
            "dedicated_execution_completed": True,
        },
    }


def test_observable_cross_tab_never_replaces_S_ref() -> None:
    evaluation, raw, _ = reports()
    result = build_observable_cross_tab(evaluation, raw)

    assert result["figure_11_primary"] == {
        "denominator": "S_ref",
        "eligible": 4,
        "matched": 3,
        "missed": 1,
        "recall": 0.75,
        "wilson_95": wilson_95(3, 4),
    }
    ten = result["raw_return_capability_diagnostics"]["strata"]["10"]
    assert ten["observable"]["eligible"] == 2
    assert ten["observable"]["matched"] == 2
    assert ten["observable"]["recall"] == 1.0
    assert not ten["figure_11_primary"]
    assert not ten["classifier_minimum_return_gate"]
    assert not ten["acceptance_gated"]


def test_project_gate_shortfalls_do_not_become_paper_shortfalls() -> None:
    evaluation, raw, dimension = reports()
    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "PASS"
    assert report["schema_version"] == 2
    assert report["engineering_accepted"]
    assert report["engineering_checkpoint_passed"], report[
        "blocking_failures"
    ]
    assert report["commit_allowed"]
    assert not report["final_pipeline_acceptance_passed"]
    assert report["section_v_verdict"] == "NOT_OBSERVABLE"
    assert not report["section_v_reproduced"]
    assert report["blocking_failures"] == []
    assert report["legacy_evaluator"]["accepted"] is False
    assert report["project_gates"]["status"] == (
        "PROJECT_GATE_SHORTFALL"
    )
    assert set(report["project_gates"]["shortfalls"]) == {
        "overall_recall",
        "overall_recall_wilson_lower",
        "near_abs_x_le_40_recall",
        "near_recall_wilson_lower",
        "p95_position_error_m",
        "map_p95_position_error_m",
    }
    assert report["comparison_shortfalls"] == report[
        "project_gate_shortfalls"
    ]
    assert report["comparison_shortfalls_scope"] == (
        "LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V"
    )
    assert report["section_v"]["status"] == "NOT_OBSERVABLE"
    for check in report["project_gates"]["checks"].values():
        assert check["scope"] == (
            "LOCAL_PROJECT_GATE_NOT_PAPER_SECTION_V"
        )
        assert check["engineering_gated"] is False
    assert (
        report["section_v"]["figure_12"][
            "legacy_project_threshold_checks"
        ]["p95_position_error_m"]["value"]
        == 3.8
    )
    assert (
        report["section_v"]["figure_12"][
            "legacy_project_threshold_checks"
        ]["p95_position_error_m"]["passed"]
        is False
    )
    assert (
        report["section_v"]["figure_12"][
            "project_gate_checks"
        ]["p95_position_error_m"]["status"]
        == "PROJECT_GATE_SHORTFALL"
    )
    assert report["section_v"]["figure_12"]["radial_position_error"][
        "must_not_be_compared_to_paper_figure_12"
    ]
    motion_report = report["motion_distortion_advisory"]
    assert not motion_report["acceptance_gated"]
    assert not motion_report["may_filter_figure_11_denominator"]
    assert (
        motion_report[
            "disjoint_target_motion_residual_bins_m"
        ][">1.0"]["motion_resolved_frames"]
        == 1
    )
    proxy = report["section_v"]["figure_11"][
        "conditional_false_positive_proxy"
    ]
    assert proxy["status"] == "EVIDENCE_ACCEPTED"
    assert proxy["verdict_scope"] == "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT"
    assert proxy["independent_semantic_ground_truth"] is False
    assert proxy["semantic_false_positive_probability_established"] is False
    assert proxy["rate_acceptance_threshold"] is None
    assert proxy["rate_is_engineering_gate"] is False
    assert proxy["denominator"] == "all Stage-B output frames"
    assert (
        proxy["false_positive_proxy"][
            "definite_detections_per_all_output_frame"
        ]
        is None
    )
    assert (
        proxy["false_positive_proxy"]["unresolved_detection_count"]
        == 2
    )
    assert any(
        claim["claim"] == "semantic_false_positive_probability"
        and claim["status"] == "NOT_OBSERVABLE"
        for claim in report["section_v"]["not_observable"]
    )


def test_not_observable_section_v_claims_defer_final_gate_not_stage_b() -> None:
    evaluation, raw, dimension = reports()
    for name in (
        "overall_recall",
        "overall_recall_wilson_lower",
        "near_abs_x_le_40_recall",
        "near_recall_wilson_lower",
        "p95_position_error_m",
        "map_p95_position_error_m",
    ):
        evaluation["acceptance"]["checks"][name]["passed"] = True
    evaluation["acceptance"]["failures"] = [
        name
        for name, check in evaluation["acceptance"]["checks"].items()
        if not check["passed"]
    ]

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_checkpoint_passed"]
    assert report["section_v_verdict"] == "NOT_OBSERVABLE"
    assert not report["section_v_reproduced"]
    assert report["project_gates"]["status"] == "PROJECT_GATE_PASS"
    assert report["project_gate_shortfalls"] == []
    assert report["comparison_shortfalls"] == []
    assert report["commit_allowed"]
    assert not report["final_pipeline_acceptance_passed"]
    contract = report["verdict_contract"]
    assert contract["not_observable_is_not_pass"]
    assert contract["section_v_final_acceptance_deferred_to_stage_c"]
    assert contract["stage_b_can_claim_section_v_reproduced"] is False
    semantic_fp = next(
        claim
        for claim in report["not_observable"]
        if claim["claim"] == "semantic_false_positive_probability"
    )
    assert semantic_fp["open_world_scene"]
    assert semantic_fp["known_untracked_observation_vehicle"] == (
        "Tesla Cybertruck"
    )


def test_known_cybertruck_open_world_contract_fails_closed_if_removed() -> None:
    evaluation, raw, dimension = reports()
    proxy = false_positive_proxy()
    proxy["configuration"][
        "known_untracked_observation_vehicle_present"
    ] = False
    proxy["reference_integrity"][
        "known_untracked_observation_vehicle_present"
    ] = False
    # Preserve producer success fields to exercise independent consumer checks.
    proxy["accepted"] = True
    proxy["failures"] = []

    report = assess(
        evaluation,
        raw,
        proxy,
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert not report["engineering_checkpoint_passed"]
    assert not report["commit_allowed"]
    assert {
        "evidence:false_positive_proxy_known_untracked_vehicle_declared",
        "evidence:false_positive_proxy_known_untracked_vehicle_mode",
        "evidence:false_positive_proxy_reference_known_untracked_vehicle",
    }.issubset(report["blocking_failures"])


def test_open_world_reference_gap_is_a_partition_not_a_blocker() -> None:
    evaluation, raw, dimension = reports()
    unresolved_stamp = 100
    evaluation_frame = next(
        frame
        for frame in evaluation["frames"]
        if frame["stamp_ns"] == unresolved_stamp
    )
    evaluation_frame.update(
        {
            "reference_resolved": False,
            "rejection_reason": "target_side_gap",
            "association": None,
        }
    )
    evaluation["scan_sets"]["S_ref"]["scans"] = 3
    evaluation["eligibility"] = {
        "reference_resolved_scans": 3,
        "rejection_counts": {"target_side_gap": 1},
    }
    evaluation["unresolved_candidates"] = {
        "detections": 3,
        "frames": 1,
    }
    evaluation["association"].update(
        {
            "eligible": 3,
            "matched": 3,
            "recall": 1.0,
            "wilson_95": wilson_95(3, 3),
        }
    )
    evaluation["near_abs_x_le_40_m"].update(
        {"eligible": 3, "matched": 3, "recall": 1.0}
    )
    evaluation["acceptance"]["checks"]["eligible_scans"]["value"] = 3
    raw_frame = next(
        frame
        for frame in raw["frames"]
        if frame["stamp_ns"] == unresolved_stamp
    )
    raw_frame["S_ref"] = False
    raw_frame["S_geom"] = False
    raw["aggregate"]["S_ref"] = 3
    raw["aggregate"]["S_geom"] = 3

    proxy = false_positive_proxy()
    proxy_frame = next(
        frame
        for frame in proxy["nominal"]["frames"]
        if frame["stamp_ns"] == unresolved_stamp
    )
    proxy_frame.update(
        {
            "reference_resolved": False,
            "reference_rejection_reason": "target_side_gap",
            "target_detection_event": False,
            "classifications": [
                {
                    "classification": "unresolved_reference",
                    "unresolved_reason": "reference_not_resolved",
                    "reference_rejection_reason": "target_side_gap",
                }
                for _ in proxy_frame["classifications"]
            ],
        }
    )
    proxy["result_integrity"].update(
        {
            "resolved_reference_frames": 3,
            "reference_resolution_fraction": 0.75,
            "reference_resolution_failure_counts": {
                "target_side_gap": 1
            },
        }
    )
    revised_counts = {
        "target_fragments": 2,
        "definite_false_positive": 0,
        "ambiguous": 0,
        "unresolved": 1,
        "unresolved_reference": 3,
        "total": 6,
    }
    proxy["nominal"]["classification_counts"] = revised_counts
    proxy_fp = proxy["nominal"]["false_positive_proxy"]
    proxy_fp.update(
        {
            "ambiguous_detection_count": 0,
            "scans_with_ambiguous": 0,
            "unresolved_detection_count": 1,
            "scans_with_unresolved": 1,
            "unresolved_reference_detection_count": 3,
            "scans_with_unresolved_reference": 1,
        }
    )
    for variant in proxy["sensitivity"].values():
        variant["classification_counts"] = dict(revised_counts)
    motion_report = motion()
    motion_report["summary"].update(
        {
            "S_ref_scans": 3,
            "non_S_ref_scans": 1,
            "reference_resolved_scans": 3,
            "motion_distribution_scans": 3,
            "scans_with_any_unresolved_endpoint": 0,
        }
    )
    motion_report["summary"][
        "deskewed_ego_frame_uncompensated_target_motion_residual_m"
    ]["n"] = 3
    for endpoint in motion_report["summary"]["interpolation"].values():
        endpoint.update(
            {
                "queries": 3,
                "resolved": 3,
                "unresolved": 0,
                "bracket_gap_s": {"n": 3},
            }
        )
    motion_report["timing"]["scan_acquisition_span"][
        "S_ref_count"
    ] = 3
    motion_report["timing"]["scan_acquisition_span"][
        "S_ref_capture_span_s"
    ]["n"] = 3
    motion_report["evidence_binding"].update(
        {"S_ref_count": 3, "non_S_ref_count": 1}
    )
    motion_report["evidence_binding"]["S_ref_capture_span_s"][
        "n"
    ] = 3
    motion_frame = next(
        frame
        for frame in motion_report["frames"]
        if frame["stamp_ns"] == unresolved_stamp
    )
    motion_frame.update(
        {
            "S_ref": False,
            "reference_resolved": False,
            "motion_distribution_member": False,
            "capture_interval": None,
            "interpolation": None,
            "measurements": None,
        }
    )

    report = assess(
        evaluation,
        raw,
        proxy,
        dimension,
        wire(),
        motion_report,
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_checkpoint_passed"], report[
        "blocking_failures"
    ]
    assert report["commit_allowed"]
    assert report["blocking_failures"] == []


def test_unknown_failed_evaluator_check_remains_blocking() -> None:
    evaluation, raw, dimension = reports()
    evaluation["acceptance"]["checks"]["future_runtime_gate"] = (
        evaluator_check(1, 0, False, "==")
    )
    evaluation["acceptance"]["failures"].append("future_runtime_gate")

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert not report["commit_allowed"]
    assert "evaluator:future_runtime_gate" in report["blocking_failures"]


def test_frame_or_denominator_mismatch_is_rejected() -> None:
    evaluation, raw, _ = reports()
    raw["methodology_alignment"]["figure_11_primary_denominator"] = "S_raw"
    with pytest.raises(ValueError, match="denominator S_ref"):
        build_observable_cross_tab(evaluation, raw)

    evaluation, raw, _ = reports()
    raw["frames"][0]["stamp_ns"] = 999
    with pytest.raises(ValueError, match="frame stamps differ"):
        build_observable_cross_tab(evaluation, raw)


def test_dimension_evidence_mismatch_blocks_acceptance() -> None:
    evaluation, raw, dimension = reports()
    dimension["inputs"]["matched_frames"] = 2

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert "evidence:dimension_matched_frames" in report[
        "blocking_failures"
    ]


def test_same_size_different_content_hash_blocks_provenance() -> None:
    evaluation, raw, dimension = reports()
    external = provenance()
    item = external["verification"]["decoded_three_lidar_mcap_sha256"]
    item["actual"] = "0" * 64
    # A pre-audited JSON cannot bypass comparison by forging its boolean.
    item["passed"] = True

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        external,
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "evidence:external_verification_"
        "decoded_three_lidar_mcap_sha256"
        in report["blocking_failures"]
    )


@pytest.mark.parametrize(
    ("section", "field", "blocking_check"),
    (
        (None, "checkout_head", "small_gicp_contract_checkout_head"),
        ("consumer", "dir", "small_gicp_contract_consumer"),
        (
            "installed_headers",
            "manifest_sha256",
            "small_gicp_contract_installed_headers",
        ),
        ("library", "sha256", "small_gicp_contract_library"),
    ),
)
def test_small_gicp_contract_mutations_block_acceptance(
    section: str | None,
    field: str,
    blocking_check: str,
) -> None:
    evaluation, raw, dimension = reports()
    external = provenance()
    small = external["perception_ws"]["small_gicp"]
    target = small if section is None else small[section]
    target[field] = "0" * 64

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        external,
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert f"evidence:{blocking_check}" in report["blocking_failures"]


def test_stale_track_reference_source_binding_blocks_acceptance() -> None:
    evaluation, raw, dimension = reports()
    track = track_reference()
    track["provenance"]["source_contract"]["files"][
        "local_vehicle_detection_node"
    ]["sha256"] = "0" * 64
    # Preserve the producer's top-level success to exercise the consumer gate.
    track["accepted"] = True
    track["failures"] = []

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track,
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "evidence:track_reference_local_vehicle_detection_node_sha256"
        in report["blocking_failures"]
    )


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            "epoch_guard_sha",
            "replay_time_replay_epoch_guard_sha256",
        ),
        (
            "slow_wait",
            "replay_time_slow_wait_exercised",
        ),
        (
            "loop_reset",
            "replay_time_loop_reset_matches_internal_jumps",
        ),
        (
            "foxglove_cleanup",
            "replay_time_foxglove_cleanup_exact",
        ),
    ),
)
def test_forged_replay_time_success_cannot_bypass_independent_checks(
    mutation: str,
    blocking_check: str,
) -> None:
    evaluation, raw, dimension = reports()
    replay = replay_time()
    if mutation == "epoch_guard_sha":
        replay["source_binding"]["replay_epoch_guard"]["sha256"] = "0" * 64
    elif mutation == "slow_wait":
        replay["slow_replay"]["odometry_wait_exercised"] = False
    elif mutation == "loop_reset":
        replay["loop_replay"]["ros_time_epoch_resets"][
            "loop_interval_exactly_matches_internal_jumps"
        ] = False
    elif mutation == "foxglove_cleanup":
        replay["loop_replay"]["foxglove_epoch_cleanup"][
            "all_resets_have_exactly_one_deleteall_empty_pose_pair"
        ] = False
    else:  # pragma: no cover - parametrization is exhaustive.
        raise AssertionError(mutation)
    replay["accepted"] = True
    replay["failures"] = []

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay,
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert f"evidence:{blocking_check}" in report["blocking_failures"]


def test_forged_test_evidence_cannot_hide_stale_binaries() -> None:
    evaluation, raw, dimension = reports()
    tests = evidence_fixture()
    tests["build_evidence"]["all_binaries_fresh_vs_source"] = False
    tests["build_evidence"]["binaries"][0]["fresh_vs_source"] = False
    # Preserve the top-level success fields to exercise independent rechecks.
    tests["accepted"] = True
    tests["failures"] = []

    report = assess(
        evaluation,
        raw,
        false_positive_proxy(),
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        tests,
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert "evidence:test_evidence_all_binaries_fresh" in report[
        "blocking_failures"
    ]
    assert "evidence:test_evidence_binary_0_fresh" in report[
        "blocking_failures"
    ]


def test_rejected_false_positive_proxy_blocks_engineering_evidence() -> None:
    evaluation, raw, dimension = reports()
    proxy = false_positive_proxy()
    proxy["accepted"] = False
    proxy["failures"] = ["historical_proxy_evidence_rejected"]

    report = assess(
        evaluation,
        raw,
        proxy,
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert not report["engineering_checkpoint_passed"]
    assert not report["commit_allowed"]
    assert "evidence:false_positive_proxy_accepted" in report[
        "blocking_failures"
    ]
    assert "evidence:false_positive_proxy_failures" in report[
        "blocking_failures"
    ]
    assert (
        report["section_v"]["figure_11"][
            "conditional_false_positive_proxy"
        ]["status"]
        == "EVIDENCE_REJECTED"
    )


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            "result_bag_hash",
            (
                "false_positive_proxy_result_bag_"
                "self_consistent_aggregate"
            ),
        ),
        ("raw_bag_hash", "false_positive_proxy_raw_bag_sha256"),
        (
            "source_hash",
            "false_positive_proxy_source_audit_script_sha256",
        ),
        ("frame_count", "false_positive_proxy_detection_frames"),
        (
            "candidate_partition",
            "false_positive_proxy_candidate_partition_total",
        ),
        (
            "all_frame_denominator",
            "false_positive_proxy_all_output_frame_denominator",
        ),
        (
            "reported_rate",
            "false_positive_proxy_definite_rate_not_claimed",
        ),
        (
            "classification_label",
            "false_positive_proxy_frame_0_candidate_0_label",
        ),
    ),
)
def test_false_positive_proxy_consumer_rechecks_evidence_chain(
    mutation: str,
    blocking_check: str,
) -> None:
    evaluation, raw, dimension = reports()
    proxy = false_positive_proxy()
    if mutation == "result_bag_hash":
        proxy["inputs"]["stage_b_result_bag"]["files"][0][
            "sha256"
        ] = "0" * 64
    elif mutation == "raw_bag_hash":
        proxy["inputs"]["raw_reference_bag"]["files"][0][
            "sha256"
        ] = "0" * 64
    elif mutation == "source_hash":
        proxy["source_binding"]["files"]["audit_script"][
            "sha256"
        ] = "0" * 64
    elif mutation == "frame_count":
        proxy["result_integrity"]["detection_frames"] = 3
    elif mutation == "candidate_partition":
        proxy["nominal"]["classification_counts"]["total"] = 7
    elif mutation == "all_frame_denominator":
        proxy["nominal"]["false_positive_proxy"][
            "normalization_denominator_all_output_frames"
        ] = 3
    elif mutation == "reported_rate":
        proxy["nominal"]["false_positive_proxy"][
            "definite_detections_per_all_output_frame"
        ] = 0.0
    elif mutation == "classification_label":
        proxy["nominal"]["frames"][0]["classifications"][0][
            "classification"
        ] = "semantic_ground_truth"
    else:  # pragma: no cover - parametrization is exhaustive.
        raise AssertionError(mutation)
    # Preserve producer success fields to exercise the consumer rechecks.
    proxy["accepted"] = True
    proxy["failures"] = []

    report = assess(
        evaluation,
        raw,
        proxy,
        dimension,
        wire(),
        motion(),
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source_manifest(),
    )

    assert report["engineering_verdict"] == "FAIL"
    assert f"evidence:{blocking_check}" in report["blocking_failures"]


def direct_assessment_inputs():
    evaluation, raw, dimension = reports()
    proxy = false_positive_proxy()
    wire_report = wire()
    motion_report = motion()
    source = source_manifest()
    manifest = canonical_result_manifest(proxy)
    for report in (
        evaluation,
        raw,
        proxy,
        dimension,
        wire_report,
        motion_report,
    ):
        report["result_binding"] = copy.deepcopy(
            manifest["result_binding"]
        )
    motion_report["evidence_binding"][
        "evaluation_result_binding"
    ] = copy.deepcopy(manifest["result_binding"])
    motion_report["evidence_binding"][
        "raw_observability_result_binding"
    ] = copy.deepcopy(manifest["result_binding"])
    return [
        evaluation,
        raw,
        proxy,
        dimension,
        wire_report,
        motion_report,
        replay_time(),
        track_reference(),
        evidence_fixture(),
        provenance(),
        source,
        manifest,
        stage_a_acceptance(source),
        capture_report(manifest),
        center_calibration_report(),
    ]


def test_result_stamp_binding_mismatch_fails_closed() -> None:
    inputs = direct_assessment_inputs()
    inputs[3]["result_binding"]["semantic_stamp_sha256"] = "0" * 64

    report = assess_raw(*inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "evidence:dimension_sensitivity_semantic_stamp_binding"
        in report["blocking_failures"]
    )
    assert report["commit_allowed"] is False


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda inputs: inputs[1]["frames"][0]["sensors"]["front"].update(
                timestamp_alignment_mode="front_header"
            ),
            (
                "motion_all_raw_S_ref_intervals_are_exact_"
                "deskew_midpoints"
            ),
        ),
        (
            lambda inputs: inputs[5]["evidence_binding"][
                "raw_observability_result_binding"
            ].update(semantic_stamp_sha256="0" * 64),
            "motion_evidence_raw_result_binding",
        ),
        (
            lambda inputs: inputs[0]["diagnostics"][
                "segmentation_final"
            ]["values"].update(
                motion_compensation_applied_sets="3"
            ),
            "motion_evaluation_deskew_applied_sets",
        ),
        (
            lambda inputs: inputs[5]["paper_alignment"].update(
                deskew_applied=False
            ),
            "motion_deskew_is_proven",
        ),
        (
            lambda inputs: inputs[5]["frames"][0][
                "capture_interval"
            ].update(semantic_stamp_delta_ns=1),
            "motion_all_S_ref_intervals_match_raw_observability",
        ),
        (
            lambda inputs: inputs[5]["frames"][0]["measurements"][
                (
                    "pre_deskew_ego_fixed_target_cg_displacement_"
                    "counterfactual_m"
                )
            ].update(status="POST_DESKEW_RESIDUAL"),
            "motion_all_S_ref_measurements_have_post_deskew_labels",
        ),
    ),
)
def test_motion_evidence_tampering_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = direct_assessment_inputs()
    mutation(inputs)

    report = assess_raw(*inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        f"evidence:{blocking_check}" in report["blocking_failures"]
    )
    assert report["commit_allowed"] is False


def test_stage_a_prerequisite_is_latest_accepted_commit() -> None:
    assert (
        REQUIRED_STAGE_A_COMMIT
        == "7103943143562dc3948acdd3ee33bd92849936da"
    )


def test_stage_a_config_identity_mismatch_fails_closed() -> None:
    inputs = direct_assessment_inputs()
    inputs[12]["artifact_sha256"]["laguna_segmentation_config"] = "0" * 64

    report = assess_raw(*inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "evidence:stage_a_laguna_segmentation_config_"
        "matches_tested_source"
        in report["blocking_failures"]
    )


@pytest.mark.parametrize(
    ("artifact_name", "failure_name"),
    (
        (
            "perception_ws_adapter_header",
            "evidence:stage_a_perception_ws_adapter_header_"
            "matches_tested_source",
        ),
        (
            "perception_ws_adapter_source",
            "evidence:stage_a_perception_ws_adapter_source_"
            "matches_tested_source",
        ),
    ),
)
def test_stage_a_adapter_identity_mismatch_fails_closed(
    artifact_name: str, failure_name: str
) -> None:
    inputs = direct_assessment_inputs()
    inputs[12]["artifact_sha256"][artifact_name] = "0" * 64

    report = assess_raw(*inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert failure_name in report["blocking_failures"]


def test_stage_a_commit_must_be_ancestor_not_equal_to_head() -> None:
    inputs = direct_assessment_inputs()
    inputs[12]["_required_commit_is_ancestor"] = False

    report = assess_raw(*inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert "evidence:stage_a_commit_is_ancestor" in report[
        "blocking_failures"
    ]


def test_live_result_and_tested_source_rechecks_are_blocking() -> None:
    inputs = direct_assessment_inputs()
    inputs[10]["_live_recomputed_match"] = False
    inputs[11]["_live_recomputed_match"] = False

    report = assess_raw(*inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert "evidence:tested_source_matches_live_files" in report[
        "blocking_failures"
    ]
    assert "evidence:result_manifest_matches_live_result_bag" in report[
        "blocking_failures"
    ]


def test_cli_parser_requires_canonical_identity_inputs() -> None:
    with pytest.raises(SystemExit):
        argument_parser().parse_args(
            [
                "--evaluation",
                "evaluation.json",
                "--raw-observability",
                "raw.json",
                "--dimension-sensitivity",
                "dimension.json",
                "--wire-audit",
                "wire.json",
                "--motion-distortion",
                "motion.json",
                "--replay-time",
                "replay.json",
                "--track-reference",
                "track.json",
                "--test-evidence",
                "tests.json",
            ]
        )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param(
            lambda contract: contract.pop("expected_frame_count"),
            id="missing",
        ),
        pytest.param(
            lambda contract: contract.update(expected_frame_count=True),
            id="boolean",
        ),
        pytest.param(
            lambda contract: contract.update(expected_window_count=0),
            id="zero",
        ),
        pytest.param(
            lambda contract: contract.update(expected_frame_count=601),
            id="inconsistent-product",
        ),
    ),
)
def test_result_manifest_layout_rejects_invalid_explicit_contract(
    mutation,
) -> None:
    manifest = canonical_result_manifest(false_positive_proxy())
    mutation(manifest["semantic_contract"])

    with pytest.raises(ValueError):
        acceptance_module._result_manifest_layout(manifest)


def test_cli_invalid_result_manifest_layout_returns_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    generic_report = tmp_path / "generic.json"
    generic_report.write_text("{}\n", encoding="utf-8")
    manifest = canonical_result_manifest(false_positive_proxy())
    manifest["semantic_contract"].pop("expected_frame_count")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result_bag = tmp_path / "result_bag"
    result_bag.mkdir()

    assert (
        main(
            [
                "--evaluation",
                str(generic_report),
                "--raw-observability",
                str(generic_report),
                "--false-positive-proxy",
                str(generic_report),
                "--dimension-sensitivity",
                str(generic_report),
                "--wire-audit",
                str(generic_report),
                "--motion-distortion",
                str(generic_report),
                "--replay-time",
                str(generic_report),
                "--track-reference",
                str(generic_report),
                "--test-evidence",
                str(generic_report),
                "--capture-report",
                str(generic_report),
                "--center-calibration",
                str(generic_report),
                "--result-bag",
                str(result_bag),
                "--result-manifest",
                str(manifest_path),
                "--stage-a-acceptance",
                str(generic_report),
                "--external-provenance",
                str(generic_report),
                "--tested-source",
                str(generic_report),
            ]
        )
        == 1
    )
    assert "expected_frame_count must be a positive integer" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    (
        "expected_frames",
        "expected_windows",
        "expected_frames_per_window",
    ),
    (
        (960, 8, 120),
        (600, 5, 120),
    ),
)
def test_cli_exit_codes_and_evidence_hashes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    expected_frames: int,
    expected_windows: int,
    expected_frames_per_window: int,
) -> None:
    evaluation, raw, dimension = reports()
    proxy = false_positive_proxy()
    result_manifest = canonical_result_manifest(
        proxy,
        expected_frames=expected_frames,
        expected_windows=expected_windows,
        expected_frames_per_window=expected_frames_per_window,
    )
    result_bag = tmp_path / "result_bag"
    result_bag.mkdir()
    result_manifest["result_bag"]["path"] = str(result_bag.resolve())
    proxy["inputs"]["stage_b_result_bag"]["path"] = str(
        result_bag.resolve()
    )
    result_manifest["_requested_result_bag_path"] = str(result_bag.resolve())
    result_manifest.pop("_live_recomputed_match")
    result_manifest.pop("_requested_result_bag_path")
    binding = result_manifest["result_binding"]
    reports_bound_to_result = (
        evaluation,
        raw,
        proxy,
        dimension,
        wire(),
        motion(),
    )
    for report in reports_bound_to_result:
        report["result_binding"] = copy.deepcopy(binding)
    reports_bound_to_result[5]["evidence_binding"][
        "evaluation_result_binding"
    ] = copy.deepcopy(binding)
    reports_bound_to_result[5]["evidence_binding"][
        "raw_observability_result_binding"
    ] = copy.deepcopy(binding)
    source = source_manifest()
    source.pop("_live_recomputed_match")
    stage_a = stage_a_acceptance(source)
    stage_a.pop("_required_commit")
    stage_a.pop("_required_commit_is_ancestor")
    capture = capture_report(result_manifest)
    calibration = center_calibration_report()

    live_build_calls = []

    def fake_build_result_manifest(path, **kwargs):
        live_build_calls.append((path, kwargs))
        return copy.deepcopy(result_manifest)

    monkeypatch.setattr(
        acceptance_module,
        "build_result_manifest",
        fake_build_result_manifest,
    )
    monkeypatch.setattr(
        acceptance_module,
        "audit_tested_source",
        lambda repository: copy.deepcopy(source),
    )
    monkeypatch.setattr(
        acceptance_module,
        "_git_head",
        lambda repository: REQUIRED_STAGE_A_COMMIT,
    )
    monkeypatch.setattr(
        acceptance_module,
        "_git_is_ancestor",
        lambda repository, ancestor, descendant: True,
    )
    config_evidence = accepted_vehicle_detection_config_evidence()
    config_evidence["identity"]["mtime_ns"] = (
        HISTORICAL_V1_CONFIG_FIXTURE_MTIME_NS
    )
    monkeypatch.setattr(
        acceptance_module,
        "_vehicle_detection_config_evidence",
        lambda repository: copy.deepcopy(config_evidence),
    )

    paths = []
    for name, report in (
        ("evaluation", evaluation),
        ("raw", raw),
        ("false_positive_proxy", proxy),
        ("dimension", dimension),
        ("wire", reports_bound_to_result[4]),
        ("motion", reports_bound_to_result[5]),
        ("replay_time", replay_time()),
        ("track", track_reference()),
        ("test_evidence", evidence_fixture()),
        ("provenance", provenance()),
        ("source", source),
        ("result_manifest", result_manifest),
        ("stage_a", stage_a),
        ("capture", capture),
        ("calibration", calibration),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(path)
    os.utime(
        paths[14],
        ns=(
            CALIBRATION_FIXTURE_MTIME_NS,
            CALIBRATION_FIXTURE_MTIME_NS,
        ),
    )
    launch_log = (
        result_bag.parent
        / f"{result_bag.name}_run_logs"
        / "launch.log"
    )
    launch_log.parent.mkdir()
    launch_log.write_text(
        (
            "[INFO] [launch]: All log files can be found below "
            "/home/roar/.ros/log/"
            f"{LAUNCH_FIXTURE_LOCAL_STAMP}-fixture-host-1\n"
        ),
        encoding="utf-8",
    )
    os.utime(
        launch_log,
        ns=(LAUNCH_FIXTURE_MTIME_NS, LAUNCH_FIXTURE_MTIME_NS),
    )
    os.utime(
        paths[13],
        ns=(CAPTURE_FIXTURE_MTIME_NS, CAPTURE_FIXTURE_MTIME_NS),
    )
    output = tmp_path / "combined.json"

    assert (
        main(
            [
                "--evaluation",
                str(paths[0]),
                "--raw-observability",
                str(paths[1]),
                "--false-positive-proxy",
                str(paths[2]),
                "--dimension-sensitivity",
                str(paths[3]),
                "--wire-audit",
                str(paths[4]),
                "--motion-distortion",
                str(paths[5]),
                "--replay-time",
                str(paths[6]),
                "--track-reference",
                str(paths[7]),
                "--test-evidence",
                str(paths[8]),
                "--capture-report",
                str(paths[13]),
                "--center-calibration",
                str(paths[14]),
                "--result-bag",
                str(result_bag),
                "--result-manifest",
                str(paths[11]),
                "--stage-a-acceptance",
                str(paths[12]),
                "--external-provenance",
                str(paths[9]),
                "--tested-source",
                str(paths[10]),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    rendered = json.loads(output.read_text(encoding="utf-8"))
    assert live_build_calls == [
        (
            result_bag,
            {
                "expected_frames": expected_frames,
                "expected_windows": expected_windows,
                "expected_frames_per_window": (
                    expected_frames_per_window
                ),
            },
        )
    ]
    assert len(rendered["evidence_files"]) == 16
    assert all(len(item["sha256"]) == 64 for item in rendered["evidence_files"])
    concise = json.loads(capsys.readouterr().out)
    assert concise["output"] == str(output.resolve())
    assert concise["engineering_verdict"] == "PASS"
    assert concise["commit_allowed"]
    assert "motion_distortion" not in concise

    broken = copy.deepcopy(evaluation)
    broken["acceptance"]["checks"]["latency_p95_ms"]["passed"] = False
    paths[0].write_text(json.dumps(broken), encoding="utf-8")
    assert (
        main(
            [
                "--evaluation",
                str(paths[0]),
                "--raw-observability",
                str(paths[1]),
                "--false-positive-proxy",
                str(paths[2]),
                "--dimension-sensitivity",
                str(paths[3]),
                "--wire-audit",
                str(paths[4]),
                "--motion-distortion",
                str(paths[5]),
                "--replay-time",
                str(paths[6]),
                "--track-reference",
                str(paths[7]),
                "--test-evidence",
                str(paths[8]),
                "--capture-report",
                str(paths[13]),
                "--center-calibration",
                str(paths[14]),
                "--result-bag",
                str(result_bag),
                "--result-manifest",
                str(paths[11]),
                "--stage-a-acceptance",
                str(paths[12]),
                "--external-provenance",
                str(paths[9]),
                "--tested-source",
                str(paths[10]),
            ]
        )
        == 2
    )
    assert live_build_calls[-1] == (
        result_bag,
        {
            "expected_frames": expected_frames,
            "expected_windows": expected_windows,
            "expected_frames_per_window": expected_frames_per_window,
        },
    )


CURRENT_BASELINES = {
    "laguna_jul26_run1": {
        "S_ref": 588,
        "matched": 262,
        "total_candidates": 1768,
        "raw_ge3_eligible": 290,
        "raw_ge3_matched": 261,
        "near_eligible": 298,
        "near_matched": 201,
        "authentic_complete": 576,
        "visible": 280,
        "a_label": 258,
        "b_family": 249,
    },
    "laguna_jul26_run2": {
        "S_ref": 590,
        "matched": 431,
        "total_candidates": 1072,
        "raw_ge3_eligible": 335,
        "raw_ge3_matched": 311,
        "near_eligible": 579,
        "near_matched": 420,
        "authentic_complete": 579,
        "visible": 314,
        "a_label": 299,
        "b_family": 287,
    },
}


def _current_evaluator_checks(baseline):
    checks = {
        name: evaluator_check(1, 1, True)
        for name in acceptance_module.CURRENT_REQUIRED_EVALUATOR_ENGINEERING_CHECKS
    }
    overall_recall = baseline["matched"] / baseline["S_ref"]
    overall_wilson_lower = wilson_95(
        baseline["matched"], baseline["S_ref"]
    )[0]
    near_recall = baseline["near_matched"] / baseline["near_eligible"]
    near_wilson_lower = wilson_95(
        baseline["near_matched"], baseline["near_eligible"]
    )[0]
    checks.update(
        {
            "overall_recall": evaluator_check(
                overall_recall,
                0.70,
                overall_recall >= 0.70,
                ">=",
            ),
            "overall_recall_wilson_lower": evaluator_check(
                overall_wilson_lower,
                0.55,
                overall_wilson_lower >= 0.55,
                ">=",
            ),
            "near_abs_x_le_40_recall": evaluator_check(
                near_recall,
                0.75,
                near_recall >= 0.75,
                ">=",
            ),
            "near_recall_wilson_lower": evaluator_check(
                near_wilson_lower,
                0.60,
                near_wilson_lower >= 0.60,
                ">=",
            ),
        }
    )
    return checks


def _current_result_manifest(dataset_id):
    result_path = f"/evidence/current/{dataset_id}/result"
    manifest_path = f"/evidence/current/{dataset_id}/manifest.json"
    topics = {
        f"/lidar_detection/current_topic_{index}": 600
        for index in range(9)
    }
    binding = {
        "aggregate_sha256": (
            "1" * 64 if dataset_id.endswith("run1") else "2" * 64
        ),
        "semantic_stamp_sha256": (
            "a" * 64 if dataset_id.endswith("run1") else "b" * 64
        ),
    }
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "accepted": True,
        "failures": [],
        "_live_recomputed_match": True,
        "_requested_result_bag_path": result_path,
        "_evidence_file_identity": {
            "path": manifest_path,
            "size_bytes": 100,
            "mtime_ns": 1,
            "sha256": "5" * 64,
        },
        "result_bag": {"path": result_path},
        "semantic_contract": {
            "expected_frame_count": 600,
            "expected_window_count": 5,
            "expected_frames_per_window": 120,
            "frame_count": 600,
            "topic_counts": topics,
            "windows": [
                {"index": index, "frame_count": 120}
                for index in range(5)
            ],
        },
        "result_binding": binding,
    }


def _current_dataset_bundle(dataset_id, external_dataset):
    baseline = CURRENT_BASELINES[dataset_id]
    raw_eligible = baseline["raw_ge3_eligible"]
    raw_matched = baseline["raw_ge3_matched"]
    total_matched = baseline["matched"]
    matched_indices = set(range(raw_matched))
    matched_indices.update(
        range(raw_eligible, raw_eligible + total_matched - raw_matched)
    )
    evaluation_frames = []
    raw_frames = []
    candidates_per_frame, candidate_remainder = divmod(
        baseline["total_candidates"], 600
    )
    for index in range(600):
        stamp_ns = 1_000_000_000 + index
        is_reference = index < baseline["S_ref"]
        is_matched = is_reference and index in matched_indices
        candidate_count = candidates_per_frame + int(
            index < candidate_remainder
        )
        evaluation_frames.append(
            {
                "stamp_ns": stamp_ns,
                "reference_resolved": is_reference,
                "detection_count": candidate_count,
                "detection_references": (
                    [
                        {
                            "detection_index": candidate_index,
                            "distance_m": (
                                1.0
                                if is_matched and candidate_index == 0
                                else 10.0
                            ),
                        }
                        for candidate_index in range(candidate_count)
                    ]
                    if is_reference
                    else []
                ),
                "association": {"matched": is_matched},
            }
        )
        raw_points = 3 if is_reference and index < raw_eligible else 0
        authentic_complete = index < baseline["authentic_complete"]
        visible = index < baseline["visible"]
        raw_frames.append(
            {
                "stamp_ns": stamp_ns,
                "S_all": True,
                "S_ref": is_reference,
                "S_geom": is_reference,
                "S_decoded_complete": is_reference,
                "S_raw": raw_points >= 1,
                "S_authentic_complete": authentic_complete,
                "S_visible": visible,
                "raw_roi_points": raw_points,
                "stage_a_authentic_roi_points": (
                    3 if visible else (0 if authentic_complete else None)
                ),
                "noncollinear_transverse_rms_m": (
                    0.02
                    if visible
                    else None
                ),
                "target": {"signed_x_bin_m": "[10,20)"},
            }
        )

    evaluator_checks = _current_evaluator_checks(baseline)
    evaluation = {
        "schema_version": 2,
        "accepted": False,
        "verdict": "COMPARISON_SHORTFALL",
        "independent_ground_truth": False,
        "reference": {"planar_only": True},
        "association": {
            "denominator": "S_ref",
            "eligible": baseline["S_ref"],
            "matched": baseline["matched"],
            "recall": baseline["matched"] / baseline["S_ref"],
            "gate_m": 5.0,
            "sensitivity": {
                "5.0": {
                    "eligible": baseline["S_ref"],
                    "reference_resolved": baseline["S_ref"],
                    "matched": baseline["matched"],
                    "recall": baseline["matched"] / baseline["S_ref"],
                    "target_family_hypotheses": baseline["matched"],
                    "scans_with_multiple_target_family_hypotheses": 0,
                    "fragmentation_proxy_count": 0,
                }
            },
            "wilson_95": wilson_95(
                baseline["matched"], baseline["S_ref"]
            ),
        },
        "near_abs_x_le_40_m": {
            "denominator": "S_ref with abs(target_x)<=40m",
            "eligible": baseline["near_eligible"],
            "matched": baseline["near_matched"],
            "recall": (
                baseline["near_matched"] / baseline["near_eligible"]
            ),
        },
        "scan_sets": {
            "S_all": {"scans": 600},
            "S_ref": {"scans": baseline["S_ref"]},
            "S_pose": {"scans": baseline["matched"]},
        },
        "acceptance": {
            "checks": evaluator_checks,
            "failures": sorted(
                name
                for name, check in evaluator_checks.items()
                if check["passed"] is not True
            ),
        },
        "frames": evaluation_frames,
    }
    raw = {
        "schema_version": 3,
        "acceptance_gated": False,
        "accepted": None,
        "aggregate": {
            "S_all": 600,
            "S_ref": baseline["S_ref"],
            "S_geom": baseline["S_ref"],
            "S_decoded_complete": baseline["S_ref"],
            "S_raw": raw_eligible,
            "stage_a_authentic_visibility": {
                "S_authentic_complete": baseline["authentic_complete"],
                "S_visible": baseline["visible"],
            },
        },
        "methodology_alignment": {
            "figure_11_primary_denominator": "S_ref",
            "input_dimensionality": (
                "3D decoded XYZ; target ROI is a 3D oriented prism"
            ),
            "stage_b_state": (
                "planar target {x,y,yaw}; signed-x/FOV analysis is 2D"
            ),
        },
        "configuration": copy.deepcopy(
            acceptance_module.CURRENT_RAW_AUTHENTIC_CONFIGURATION
        ),
        "visibility_qualification": {
            "mode": "stage-a-authentic",
            "conditional_denominator": "S_visible",
            "figure_11_denominator_unchanged": "S_ref",
            "offline_evaluation_only": True,
            "online_detector_uses_ground_truth": False,
        },
        "inputs": {
            "raw_reference_bag": external_dataset["raw_bag"]["path"],
            "decoded_perception_ws_bag": external_dataset["decoded_bag"][
                "path"
            ],
            "stamp_source": (
                f"/evidence/current/{dataset_id}/result"
            ),
            "target_topic": "/perception/tracked_objects",
            "target_id": 10,
        },
        "frames": raw_frames,
    }
    manifest = _current_result_manifest(dataset_id)
    binding = copy.deepcopy(manifest["result_binding"])
    evaluation["result_binding"] = copy.deepcopy(binding)
    raw["result_binding"] = copy.deepcopy(binding)

    proxy = {
        "schema_version": 2,
        "artifact_kind": "stage_b_false_positive_proxy_audit",
        "accepted": True,
        "failures": [],
        "verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
        "configuration": {
            "assume_single_opponent_no_other_on_track_obstacle": False,
            "known_untracked_observation_vehicle_present": True,
            "outside_id10_classification": "unresolved",
            "unresolved_reason": (
                "known_untracked_observation_vehicle_present"
            ),
        },
        "contract": {
            "temporal_contract": "scan-end-offset-v1",
            "minimum_return_gate_added": False,
            "online_classifier_changed": False,
            "pcd_distance_gate_added": False,
            "height_gate_added": False,
            "recording_boundary_array_contract": {
                "purpose": "bounded converter-buffer recording artifact",
                "maximum_count": 10,
                "maximum_time_gap_s": 1.0,
                "vehicle_or_detection_count_prior": False,
            },
        },
        "result_integrity": {
            "detection_frames": 600,
            "exact_stamp_multiset_join": True,
            "detection_point_step_bytes": 84,
            "wire_schema_validation": "exact_explicit_contract",
            "temporal_contract": "scan-end-offset-v1",
        },
        "nominal": {
            "false_positive_proxy": {
                "semantic_false_positive_rate_available": False,
                "definite_detection_count": None,
                "normalization_denominator_all_output_frames": 600,
            }
        },
        "reference_integrity": {
            "tracked_recording_boundary_arrays": {
                "allowed_only_outside_transponder_capture_interval": True,
                "contract_enforced": True,
                "maximum_allowed_count": 10,
                "maximum_allowed_time_gap_s": 1.0,
                "count": 0,
                "leading_count": 0,
                "trailing_count": 0,
                "maximum_leading_gap_s": 0.0,
                "maximum_trailing_gap_s": 0.0,
                "excluded_from_target_reference": True,
            }
        },
        "result_binding": copy.deepcopy(binding),
    }
    dimension = {
        "schema_version": 1,
        "inputs": {"temporal_contract": "scan-end-offset-v1"},
        "method": {"planar_only": True, "post_nms_input": True},
        "nominal_online_reproduction": {
            "maximum_center_error_m": 0.0,
            "threshold_m": 0.01,
            "reference_inlier_exact_matches": 600,
            "reference_inlier_checks": 600,
            "variance_inlier_exact_matches": 600,
            "variance_inlier_checks": 600,
        },
        "variants": {
            name: {}
            for name in acceptance_module.EXPECTED_DIMENSION_VARIANTS
        },
        "result_binding": copy.deepcopy(binding),
    }
    wire_report = {
        "schema_version": 1,
        "accepted": True,
        "failures": [],
        "temporal_contract": {"name": "scan-end-offset-v1"},
        "expected": {
            "frames_per_topic": 600,
            "detection_point_step": 84,
        },
        "topics": {
            "detections": {
                "frames": 600,
                "point_steps": [{"value": 84, "count": 600}],
            },
            "markers": {"cube_any_action": 0},
        },
        "result_binding": copy.deepcopy(binding),
    }
    motion_report = {
        "schema_version": 1,
        "artifact": "stage_b_motion_distortion_evidence",
        "planar_only": True,
        "acceptance_gated": False,
        "paper_alignment": {
            "scan_header_temporal_contract": "scan_end",
        },
        "evidence_binding": {
            "timestamp_alignment_mode": "scan_end",
            "raw_observability_stage_a_stamp_mode": "scan_end",
            "capture_interval_source": (
                "ALL_FINITE_EMITTED_RAY_TIMESTAMPS_BEFORE_RETURN_FILTERING"
            ),
            "semantic_reference_rule": (
                "global_finite_emitted_ray_maximum"
            ),
            "result_binding_matches_evaluation": True,
            "semantic_stamps_match_evaluation": True,
            "S_ref_stamps_match_evaluation": True,
            "all_S_ref_capture_intervals_complete": True,
            "all_S_ref_semantic_stamps_match_contract": True,
            "all_S_ref_semantic_stamps_are_global_maximum": True,
            "all_S_ref_semantic_stamps_are_integer_midpoints": False,
            "frame_count": 600,
            "S_ref_count": baseline["S_ref"],
            "global_maximum_from_semantic_s": {
                "n": baseline["S_ref"],
                "minimum": 0.0,
                "maximum": 0.0,
                "mean": 0.0,
                "median": 0.0,
                "p95": 0.0,
            },
        },
        "summary": {
            "scan_count": 600,
            "S_ref_scans": baseline["S_ref"],
            "reference_resolved_scans": baseline["S_ref"],
            "motion_distribution_scans": baseline["S_ref"],
            "all_S_ref_capture_intervals_valid": True,
            "all_S_ref_endpoint_interpolations_resolved": True,
            "scans_with_any_unresolved_endpoint": 0,
            "endpoint_rejection_counts": {},
            "reference_resolved_fraction_per_S_ref": 1.0,
        },
        "result_binding": copy.deepcopy(binding),
    }
    track = {
        "schema_version": 1,
        "artifact_kind": "stage_b_track_reference_audit",
        "accepted": True,
        "failures": [],
        "provenance": {
            "raw_bag": {"path": external_dataset["raw_bag"]["path"]},
            "fixed_map": {
                "path": acceptance_module.EXPECTED_MAP_PATH,
                "sha256": acceptance_module.EXPECTED_MAP_SHA256,
                "point_count": acceptance_module.EXPECTED_MAP_POINT_COUNT,
            },
        },
    }
    stage_a_config_sha256 = "a" * 64
    stage_b_config_sha256 = "b" * 64
    capture = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "pipeline": "stage-b",
        "output_bag": manifest["result_bag"]["path"],
        "topic_counts": copy.deepcopy(
            manifest["semantic_contract"]["topic_counts"]
        ),
        "inputs": {
            "raw_bag": external_dataset["raw_bag"]["path"],
            "decoded_bag": external_dataset["decoded_bag"]["path"],
        },
        "runtime_binding": {
            "segmentation_config": {"sha256": stage_a_config_sha256},
            "vehicle_detection_config": {"sha256": stage_b_config_sha256},
            "runtime_package": {
                "executables": {
                    "segmentation_node": {"sha256": "c" * 64},
                    "vehicle_detection_node": {"sha256": "d" * 64},
                }
            },
        },
        "windows": [
            {
                "decoded_offset_s": offset,
                "duration_s": 12.0,
                "expected_frames": 120,
            }
            for offset in acceptance_module.CURRENT_DATASET_CONTRACTS[
                dataset_id
            ]["capture_decoded_offsets_s"]
        ],
    }
    identities = {
        name: {
            "path": f"/evidence/current/{dataset_id}/{name}.json",
            "size_bytes": 100,
            "mtime_ns": 1,
            "sha256": digit * 64,
        }
        for name, digit in (
            ("evaluation", "6"),
            ("raw_observability", "7"),
            ("false_positive_proxy", "8"),
            ("capture_report", "9"),
            ("target_lineage", "a"),
            ("nms_sensitivity", "f"),
        )
    }
    evaluation["_evidence_file_identity"] = identities["evaluation"]
    raw["_evidence_file_identity"] = identities["raw_observability"]
    proxy["_evidence_file_identity"] = identities[
        "false_positive_proxy"
    ]
    capture["_evidence_file_identity"] = identities["capture_report"]

    raw["stage_a_capture_authority"] = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "binding_kind": "accepted_stage_b_window_capture_report",
        "accepted": True,
        "execution_status": "CAPTURE_COMPLETE",
        "capture_report_path": identities["capture_report"]["path"],
        "capture_report_sha256": identities["capture_report"]["sha256"],
        "output_bag": manifest["result_bag"]["path"],
        "raw_bag": external_dataset["raw_bag"]["path"],
        "decoded_bag": external_dataset["decoded_bag"]["path"],
        "stage_a_runtime_authority": {
            "authoritative": True,
            "configured_reconstruction": {
                "stage_a_stamp_mode": "scan_end",
                "motion_compensation_enabled": True,
            },
            "segmentation_config": {"sha256": stage_a_config_sha256},
            "segmentation_executable": {"sha256": "c" * 64},
            "stage_a_parameter_overrides": {
                "raw_authentic_boundary_affected": False,
            },
        },
    }

    lineage_frames = []
    for index, raw_frame in enumerate(raw_frames):
        visible = raw_frame["S_visible"]
        a_label = visible and index < baseline["a_label"]
        b_family = visible and index < baseline["b_family"]
        lineage_frames.append(
            {
                "stamp_ns": raw_frame["stamp_ns"],
                "source_stage_a_authentic_visibility": {
                    "available": True,
                    "complete": raw_frame["S_authentic_complete"],
                    "visible": visible,
                },
                "lineage_visibility": {
                    "denominator_source": "stage_a_authentic_S_visible",
                    "resolved": raw_frame["S_authentic_complete"],
                    "visible": visible,
                },
                "stage_a_clustered_visibility": {
                    "point_time_truth_complete": visible,
                },
                "stage_a_label_present": a_label,
                "target_family_any_label_emitted": b_family,
                "broad_association_substituted_exact_label_miss": False,
                "broad_cartesian_association_matched": None,
            }
        )
    visible = baseline["visible"]
    a_label = baseline["a_label"]
    b_family = baseline["b_family"]
    lineage = {
        "schema_version": 2,
        "artifact_kind": "stage_b_target_lineage_audit",
        "contract": {
            "scope": "OFFLINE_TARGET_LINEAGE_AUDIT",
            "runtime_or_configuration_changed": False,
            "gt_used_online": False,
            "broad_cartesian_association_is_semantic_truth": False,
            "target_count_or_direction_cap_added": False,
            "stage_a_to_stage_b_identity": "exact_cluster_label",
        },
        "truth_source": "raw_reference_bag",
        "limitations": [
            (
                "The Cybertruck has no truth and is never classified as a "
                "false positive by this audit."
            )
        ],
        "configuration": copy.deepcopy(
            acceptance_module.CURRENT_TARGET_LINEAGE_CONFIGURATION
        ),
        "inputs": {
            "capture_report": identities["capture_report"]["path"],
            "raw_observability_report": identities["raw_observability"][
                "path"
            ],
            "raw_reference_bag": external_dataset["raw_bag"]["path"],
            "result_manifest": manifest["_evidence_file_identity"]["path"],
            "stage_b_fp_evidence": identities["false_positive_proxy"][
                "path"
            ],
            "stage_b_result_bag": manifest["result_bag"]["path"],
        },
        "input_artifact_identities": {
            "stage_b_fp_evidence": {
                key: identities["false_positive_proxy"][key]
                for key in ("path", "size_bytes", "sha256")
            },
            "raw_observability_report": {
                key: identities["raw_observability"][key]
                for key in ("path", "size_bytes", "sha256")
            },
            "result_manifest": {
                key: manifest["_evidence_file_identity"][key]
                for key in ("path", "size_bytes", "sha256")
            },
            "capture_report": {
                key: identities["capture_report"][key]
                for key in ("path", "size_bytes", "sha256")
            },
        },
        "integrity": {
            "canonical_binding_validated": True,
            "canonical_result_manifest": manifest[
                "_evidence_file_identity"
            ]["path"],
            "capture_semantic_cohort": {
                "frame_count": 600,
                "raw_decoded_timing_inputs_equal": True,
                "required_topic_counts_equal": True,
                "window_count": 5,
                "window_expected_frame_total": 600,
            },
            "clustered_cloud_frames": 600,
            "detection_cloud_frames": 600,
            "detection_fixed_geometry_config_equal": True,
            "detection_fp_label_multiset_equal": True,
            "exact_stamp_join": True,
            "fp_evidence_frames": 600,
            "independently_recomputed_result_binding": {
                "actual_result_bag_identity": {
                    "path": manifest["result_bag"]["path"],
                    "aggregate_sha256": binding["aggregate_sha256"],
                },
                "lineage_topic_semantic_digests_equal": True,
                "recomputed_semantic_contract_equal": True,
            },
            "primary_lineage_point_time_truth_complete": True,
            "raw_observability_frames": 600,
            "raw_truth_authority": {
                "path": external_dataset["raw_bag"]["path"],
                "sha256": external_dataset["raw_bag"]["sha256"],
                "decoded_source_path": external_dataset["decoded_bag"][
                    "path"
                ],
                "all_upstream_paths_equal": True,
                "decoded_source_paths_equal": True,
                "result_stamp_source_equal": True,
                "target_id_equal": True,
            },
            "runtime_diagnostics_config_equal": True,
            "vehicle_detection_diagnostic_frames": 600,
        },
        "aggregate": {
            "frames": 600,
            "lineage_visible_frames": visible,
            "a_label_absent_given_lineage_visible": visible - a_label,
            "a_label_present_given_lineage_visible": a_label,
            "target_family_any_label_given_lineage_visible": b_family,
            "target_family_any_label_rate_given_a_label": (
                b_family / a_label
            ),
            "target_family_b_drop_given_a_label": a_label - b_family,
            "point_time_truth_complete_given_lineage_visible": visible,
            "point_time_truth_complete_primary_denominator_frames": visible,
            "broad_cartesian_substitution_of_exact_label_miss": 0,
            "broad_cartesian_match_while_raw_not_visible": 0,
            "lineage_denominator_source_counts": {
                "stage_a_authentic_S_visible": 600,
            },
            "source_stage_a_authentic_visibility": {
                "available_frames": 600,
                "visible_frames": visible,
            },
        },
        "frames": lineage_frames,
        "result_binding": copy.deepcopy(binding),
        "_evidence_file_identity": identities["target_lineage"],
    }

    baseline_nms = {
        "definition": (
            "already-published post-final Stage-B survivor set without this "
            "additional offline NMS reapplication; not a pre-NMS baseline"
        ),
        "total_candidates": baseline["total_candidates"],
        "retained_candidates": baseline["total_candidates"],
        "suppressed_candidates": 0,
        "reference_resolved_frames": baseline["S_ref"],
        "known_target_5m_matched_frames": baseline["matched"],
        "known_target_5m_recall": baseline["matched"] / baseline["S_ref"],
        "target_family_hypotheses": baseline["matched"],
        "target_family_multiple_frames": 0,
        "target_family_fragmentation_proxy_count": 0,
        "target_family_multiplicity_histogram": {
            "0": baseline["S_ref"] - baseline["matched"],
            "1": baseline["matched"],
        },
    }
    nms_thresholds = [0.1, 0.05, 0.02, 0.01, 0.001]
    nms_witness_frames = []
    for frame in evaluation_frames:
        candidate_count = frame["detection_count"]
        reference_resolved = frame["reference_resolved"]
        known_indices = (
            [
                reference["detection_index"]
                for reference in frame["detection_references"]
                if reference["distance_m"] <= 5.0
            ]
            if reference_resolved
            else None
        )
        nms_witness_frames.append(
            {
                "stamp_ns": frame["stamp_ns"],
                "candidate_count": candidate_count,
                "reference_resolved": reference_resolved,
                "known_target_5m_candidate_indices": known_indices,
                "baseline_retained_indices": list(
                    range(candidate_count)
                ),
                "threshold_selections": [
                    {
                        "threshold": threshold,
                        "retained_indices": list(range(candidate_count)),
                    }
                    for threshold in nms_thresholds
                ],
            }
        )
    nms_scans = []
    for threshold in nms_thresholds:
        scan = copy.deepcopy(baseline_nms)
        scan.pop("definition")
        scan.update(
            {
                "threshold": threshold,
                "lost_matched_frames_vs_baseline": 0,
                "lost_any_matched_frame_vs_baseline": False,
                "lost_matched_frame_stamps_ns": [],
                "gained_matched_frames_vs_baseline": 0,
                "gained_matched_frame_stamps_ns": [],
            }
        )
        nms_scans.append(scan)
    nms = {
        "schema_version": 3,
        "artifact_kind": (
            "stage_b_post_final_fixed_footprint_nms_sensitivity"
        ),
        "online_not_gt": True,
        "scope": {
            "offline_only": True,
            "online_runtime_changed": False,
            "input_stage": "published_post_final_stage_b_detections",
            "sensitivity_population": (
                "already-published post-final survivor set"
            ),
            "second_nms_pass_over_published_survivors": True,
            "pre_nms_threshold_sweep": False,
            "online_threshold_counterfactual": False,
            "can_recover_online_suppressed_candidates": False,
            "counterfactual_limitation": (
                "threshold rows cannot recover online-suppressed candidates "
                "or predict a different online threshold"
            ),
            "online_nms_uses_ground_truth": False,
            "known_target_is_exhaustive_semantic_ground_truth": False,
            "unmatched_semantic_false_positive_rate_available": False,
        },
        "configuration": {
            "temporal_contract": "scan-end-offset-v1",
            "fixed_footprint_length_m": 4.8666334,
            "fixed_footprint_width_m": 2.0241857,
            "known_target_association_gate_m": 5.0,
            "thresholds": nms_thresholds,
            "nms_implementation": (
                "evaluate_stage_b_center_calibration."
                "deterministic_nms_indices"
            ),
        },
        "input_online_nms": {
            "diagnostic_samples": 600,
            "detection_frames": 600,
            "all_diagnostic_header_stamps_match_detection_frames": True,
            "duplicate_oriented_iou_threshold": 0.01,
            "final_pose_duplicate_suppression_enabled_available": True,
            "final_pose_duplicate_suppression_enabled": True,
        },
        "selection_witness": {
            "schema_version": 1,
            "frame_count": 600,
            "frames_sorted_by_stamp": True,
            "candidate_index_contract": (
                "zero-based index in the published post-final detection "
                "array"
            ),
            "known_target_index_contract": (
                "indices whose frozen evaluation distance_m is <= 5.0; "
                "null when the reference is unresolved"
            ),
            "baseline_selection_contract": (
                "all published post-final candidate indices"
            ),
            "threshold_selection_contract": (
                "one threshold/retained_indices row per canonical threshold "
                "in exact threshold_order"
            ),
            "threshold_order": nms_thresholds,
            "frames": nms_witness_frames,
        },
        "baseline_post_final": baseline_nms,
        "threshold_scans": nms_scans,
        "inputs": {
            "bag": manifest["result_bag"]["path"],
            "evaluation": identities["evaluation"]["path"],
            "evaluation_sha256": identities["evaluation"]["sha256"],
            "manifest": manifest["_evidence_file_identity"]["path"],
            "manifest_sha256": manifest["_evidence_file_identity"][
                "sha256"
            ],
            "detection_frames": 600,
            "stage_b_latency_samples": 600,
            "stage_b_total_latency_samples": 600,
            "stage_b_diagnostic_samples": 600,
            "stage_a_diagnostic_samples": 600,
        },
        "result_binding": copy.deepcopy(binding),
        "_evidence_file_identity": identities["nms_sensitivity"],
    }
    return {
        "evaluation": evaluation,
        "raw_observability": raw,
        "false_positive_proxy": proxy,
        "dimension_sensitivity": dimension,
        "wire_audit": wire_report,
        "motion_distortion": motion_report,
        "track_reference": track,
        "target_lineage": lineage,
        "nms_sensitivity": nms,
        "result_manifest": manifest,
        "capture_report": capture,
    }


def current_dual_dataset_inputs():
    external_datasets = {
        dataset_id: {
            "availability": "AVAILABLE",
            "raw_bag": {
                "path": f"/evidence/current/{dataset_id}/raw.mcap",
                "sha256": "3" * 64,
                "size_bytes": 1000,
            },
            "decoded_bag": {
                "path": f"/evidence/current/{dataset_id}/decoded.mcap",
                "sha256": "4" * 64,
                "size_bytes": 2000,
            },
        }
        for dataset_id in CURRENT_BASELINES
    }
    datasets = {
        dataset_id: _current_dataset_bundle(
            dataset_id, external_datasets[dataset_id]
        )
        for dataset_id in CURRENT_BASELINES
    }
    repository_head = "f" * 40
    tested_source = {
        "repository_head": repository_head,
        "_live_recomputed_match": True,
        "manifest_sha256": "e" * 64,
        "files": [
            {
                "path": "config/laguna_segmentation.yaml",
                "sha256": "a" * 64,
            },
            {
                "path": "config/laguna_vehicle_detection.yaml",
                "sha256": "b" * 64,
            },
        ],
        "_online_target_count_cap": {
            "passed": True,
            "scene_cardinality_used_as_algorithm_limit": False,
            "forbidden_online_parameters": [],
            "forbidden_online_source_tokens": [],
        },
        "_live_vehicle_nms_config": {
            "identity": {
                "path": str(
                    ROOT / "config/laguna_vehicle_detection.yaml"
                ),
                "size_bytes": 1,
                "mtime_ns": 1,
                "sha256": "b" * 64,
            },
            "oriented_iou_nms_enabled": True,
            "oriented_iou_threshold": 0.01,
            "final_pose_oriented_iou_nms_enabled": True,
        },
    }
    stage_a = {
        "schema_version": 4,
        "stage": "A - Point Cloud Segmentation",
        "accepted": True,
        "failures": [],
        "datasets": {
            dataset_id: {"accepted": True}
            for dataset_id in CURRENT_BASELINES
        },
        "thresholds": {
            "replay_frames_per_dataset": 600,
            "windows_per_dataset": 5,
            "frames_per_window": 120,
        },
        "inputs": [
            {"role": "canonical_config", "sha256": "a" * 64}
        ],
        "_required_commit": REQUIRED_STAGE_A_COMMIT,
        "_required_commit_is_ancestor": True,
        "_repository_head": repository_head,
    }
    test_evidence = {
        "schema_version": 1,
        "artifact_kind": "stage_b_test_evidence",
        "accepted": True,
        "failures": [],
        "tested_source": {
            "manifest_sha256": tested_source["manifest_sha256"]
        },
        "build_evidence": {
            "all_binaries_exist": True,
            "all_binaries_fresh_vs_source": True,
            "binaries": [
                {
                    "path": "/opt/current/segmentation_node",
                    "exists": True,
                    "fresh_vs_source": True,
                    "sha256": "c" * 64,
                },
                {
                    "path": "/opt/current/vehicle_detection_node",
                    "exists": True,
                    "fresh_vs_source": True,
                    "sha256": "d" * 64,
                },
            ],
        },
    }
    replay = {
        "schema_version": 1,
        "artifact_kind": "stage_b_replay_time_audit",
        "accepted": True,
        "failures": [],
    }
    external = {
        "schema_version": 1,
        "artifact_kind": "stage_b_dual_dataset_external_provenance",
        "accepted": True,
        "failures": [],
        "datasets": external_datasets,
        "fixed_map": {
            "path": acceptance_module.EXPECTED_MAP_PATH,
            "sha256": acceptance_module.EXPECTED_MAP_SHA256,
            "point_count": acceptance_module.EXPECTED_MAP_POINT_COUNT,
        },
        "data_availability": {
            "laguna_jul26_run4": {
                "status": "DATA_UNAVAILABLE",
                "acceptance_role": "INFORMATIONAL_ONLY",
                "algorithm_verdict_contribution": False,
                "reason": "fixture intentionally has no run4 artifact",
            }
        },
    }
    center = {
        "schema_version": 1,
        "artifact_kind": "stage_b_center_calibration_development_cv",
        "inputs": {
            "verification_mode": (
                "canonical_manifest_dataset_time_contract"
            ),
            "development_inputs_verified": True,
            "scenarios": {
                dataset_id: {
                    "input_contract_verified": True,
                    "verification_mode": (
                        "canonical_manifest_dataset_time_contract"
                    ),
                    "dataset_id": dataset_id,
                    "temporal_contract": "scan-end-offset-v1",
                    "result_binding": copy.deepcopy(
                        datasets[dataset_id]["result_manifest"][
                            "result_binding"
                        ]
                    ),
                }
                for dataset_id in CURRENT_BASELINES
            },
        },
        "fold_definition": {
            "windows": [{"all_frames": 120} for _ in range(10)]
        },
    }
    return {
        "datasets": datasets,
        "live_nms_bag_audits": {
            dataset_id: {
                "result_bag_path": datasets[dataset_id][
                    "result_manifest"
                ]["result_bag"]["path"],
                "selection_witness": copy.deepcopy(
                    datasets[dataset_id]["nms_sensitivity"][
                        "selection_witness"
                    ]
                ),
                "baseline_post_final": copy.deepcopy(
                    datasets[dataset_id]["nms_sensitivity"][
                        "baseline_post_final"
                    ]
                ),
                "threshold_scans": copy.deepcopy(
                    datasets[dataset_id]["nms_sensitivity"][
                        "threshold_scans"
                    ]
                ),
                "input_online_nms": copy.deepcopy(
                    datasets[dataset_id]["nms_sensitivity"][
                        "input_online_nms"
                    ]
                ),
                "input_counts": {
                    key: datasets[dataset_id]["nms_sensitivity"][
                        "inputs"
                    ][key]
                    for key in (
                        "detection_frames",
                        "stage_b_latency_samples",
                        "stage_b_total_latency_samples",
                        "stage_b_diagnostic_samples",
                        "stage_a_diagnostic_samples",
                    )
                },
            }
            for dataset_id in CURRENT_BASELINES
        },
        "live_lineage_audits": {
            dataset_id: copy.deepcopy(
                acceptance_module._report_payload_without_assessor_fields(
                    datasets[dataset_id]["target_lineage"]
                )
            )
            for dataset_id in CURRENT_BASELINES
        },
        "post_read_manifests": {
            dataset_id: copy.deepcopy(
                acceptance_module._report_payload_without_assessor_fields(
                    datasets[dataset_id]["result_manifest"]
                )
            )
            for dataset_id in CURRENT_BASELINES
        },
        "replay_time": replay,
        "test_evidence": test_evidence,
        "external_provenance": external,
        "tested_source": tested_source,
        "stage_a_acceptance": stage_a,
        "center_calibration": center,
    }


def _assess_current(inputs, *, live_lineage_auditor=None):
    result_bag_paths = {
        dataset_id: Path(
            bundle["result_manifest"]["_requested_result_bag_path"]
        )
        for dataset_id, bundle in inputs["datasets"].items()
    }
    dataset_by_result_bag = {
        path.resolve(): dataset_id
        for dataset_id, path in result_bag_paths.items()
    }

    def live_nms_bag_auditor(path, *_reports):
        return copy.deepcopy(
            inputs["live_nms_bag_audits"][
                dataset_by_result_bag[path.resolve()]
            ]
        )

    def post_read_manifest_builder(path, **_kwargs):
        return copy.deepcopy(
            inputs["post_read_manifests"][
                dataset_by_result_bag[path.resolve()]
            ]
        )

    def fixture_live_lineage_auditor(*, stage_b_result_bag, **_kwargs):
        return copy.deepcopy(
            inputs["live_lineage_audits"][
                dataset_by_result_bag[Path(stage_b_result_bag).resolve()]
            ]
        )

    return assess_current_dual_dataset(
        inputs["datasets"],
        result_bag_paths=result_bag_paths,
        replay_time=inputs["replay_time"],
        test_evidence=inputs["test_evidence"],
        external_provenance=inputs["external_provenance"],
        tested_source=inputs["tested_source"],
        stage_a_acceptance=inputs["stage_a_acceptance"],
        center_calibration=inputs["center_calibration"],
        live_nms_bag_auditor=live_nms_bag_auditor,
        live_lineage_auditor=(
            live_lineage_auditor or fixture_live_lineage_auditor
        ),
        post_read_manifest_builder=post_read_manifest_builder,
    )


def test_current_dual_dataset_baseline_passes_engineering_only() -> None:
    report = _assess_current(current_dual_dataset_inputs())

    assert report["engineering_verdict"] == "PASS", report[
        "blocking_failures"
    ]
    assert report["engineering_checkpoint_passed"] is True
    assert report["commit_allowed"] is True
    assert report["blocking_failures"] == []
    assert report["section_v_verdict"] == "NOT_OBSERVABLE"
    assert report["section_v_reproduced"] is False
    assert report["final_pipeline_acceptance_passed"] is False
    expected_results = {
        "laguna_jul26_run1": {
            "gate": (261, 290),
            "shortfalls": {
                "overall_recall",
                "overall_recall_wilson_lower",
                "near_abs_x_le_40_recall",
            },
        },
        "laguna_jul26_run2": {
            "gate": (311, 335),
            "shortfalls": {"near_abs_x_le_40_recall"},
        },
    }
    for dataset_id, expected in expected_results.items():
        matched, eligible = expected["gate"]
        dataset = report["datasets"][dataset_id]
        gate = dataset["conditional_recall_engineering_gate"]
        assert gate["matched"] == matched
        assert gate["eligible"] == eligible
        assert gate["recall"] == pytest.approx(matched / eligible)
        assert gate["passed"] is True
        assert gate["online_classifier_gate"] is False
        assert gate["may_replace_S_ref_section_v_denominator"] is False
        assert dataset["section_v"]["status"] == "NOT_OBSERVABLE"
        assert dataset["section_v"]["reproduced"] is False
        assert dataset["section_v"]["primary"]["denominator"] == "S_ref"
        assert set(dataset["project_gates"]["shortfalls"]) == (
            expected["shortfalls"]
        )
        assert dataset["section_v"]["comparison_shortfalls"] == dataset[
            "project_gates"
        ]["shortfalls"]
        assert dataset["section_v"]["comparison_shortfalls_scope"] == (
            "LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V"
        )
        for name, check in dataset["section_v"][
            "comparison_checks"
        ].items():
            expected_status = (
                "PROJECT_GATE_SHORTFALL"
                if name in expected["shortfalls"]
                else "PROJECT_GATE_PASS"
            )
            assert check["status"] == expected_status
            assert check["scope"] == (
                "LOCAL_PROJECT_GATE_NOT_PAPER_SECTION_V"
            )


def test_current_missing_project_gate_check_fails_evidence_only() -> None:
    inputs = current_dual_dataset_inputs()
    evaluation = inputs["datasets"]["laguna_jul26_run1"]["evaluation"]
    missing = "overall_recall"
    evaluation["acceptance"]["checks"].pop(missing)
    evaluation["acceptance"]["failures"].remove(missing)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "laguna_jul26_run1:project_gate_check_set_complete"
        in report["blocking_failures"]
    )
    assert report["section_v_verdict"] == "NOT_OBSERVABLE"
    assert f"missing:{missing}" in report["comparison_shortfalls"][
        "laguna_jul26_run1"
    ]
    assert report["comparison_shortfalls_scope"] == (
        "LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V"
    )


def test_current_dimension_requires_scan_end_wire_contract() -> None:
    inputs = current_dual_dataset_inputs()
    dimension = inputs["datasets"]["laguna_jul26_run2"][
        "dimension_sensitivity"
    ]
    dimension["inputs"]["temporal_contract"] = "legacy-header"

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "laguna_jul26_run2:dimension_temporal_contract"
        in report["blocking_failures"]
    )


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda motion: motion["paper_alignment"].update(
                scan_header_temporal_contract="deskew_midpoint"
            ),
            "motion_scan_header_temporal_contract",
        ),
        (
            lambda motion: motion["evidence_binding"].update(
                capture_interval_source="ROI_POINTS_ONLY"
            ),
            "motion_capture_interval_source",
        ),
        (
            lambda motion: motion["evidence_binding"].update(
                all_S_ref_semantic_stamps_are_global_maximum=False
            ),
            "motion_all_S_ref_semantic_stamps_are_global_maximum",
        ),
        (
            lambda motion: motion["summary"].update(
                scans_with_any_unresolved_endpoint=1
            ),
            "motion_unresolved_endpoint_scans",
        ),
    ),
)
def test_current_motion_contract_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    motion = inputs["datasets"]["laguna_jul26_run1"][
        "motion_distortion"
    ]
    mutation(motion)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"laguna_jul26_run1:{blocking_check}" in report[
        "blocking_failures"
    ]


def test_current_raw_ge3_threshold_regression_blocks_engineering() -> None:
    inputs = current_dual_dataset_inputs()
    run1 = inputs["datasets"]["laguna_jul26_run1"]["evaluation"]
    for frame in run1["frames"][:30]:
        frame["association"]["matched"] = False
    run1["association"]["matched"] = 232
    run1["association"]["recall"] = 232 / 588

    report = _assess_current(inputs)

    gate = report["datasets"]["laguna_jul26_run1"][
        "conditional_recall_engineering_gate"
    ]
    assert gate["matched"] == 231
    assert gate["eligible"] == 290
    assert gate["recall"] < 0.80
    assert report["engineering_verdict"] == "FAIL"
    assert (
        "laguna_jul26_run1:raw_ge3_conditional_recall"
        in report["blocking_failures"]
    )


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda proxy: proxy["configuration"].update(
                assume_single_opponent_no_other_on_track_obstacle=True
            ),
            "fp_not_closed_world",
        ),
        (
            lambda proxy: proxy["configuration"].update(
                known_untracked_observation_vehicle_present=False
            ),
            "fp_cybertruck_declared",
        ),
        (
            lambda proxy: proxy["nominal"]["false_positive_proxy"].update(
                semantic_false_positive_rate_available=True
            ),
            "fp_semantic_rate_unavailable",
        ),
        (
            lambda proxy: proxy["reference_integrity"][
                "tracked_recording_boundary_arrays"
            ].update(maximum_leading_gap_s=1.1),
            "fp_boundary_observed_leading_gap_s",
        ),
        (
            lambda proxy: proxy["contract"][
                "recording_boundary_array_contract"
            ].update(vehicle_or_detection_count_prior=True),
            "fp_boundary_contract_not_vehicle_count_prior",
        ),
    ),
)
def test_current_false_positive_contract_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    proxy = inputs["datasets"]["laguna_jul26_run1"][
        "false_positive_proxy"
    ]
    mutation(proxy)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"laguna_jul26_run1:{blocking_check}" in report[
        "blocking_failures"
    ]


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda wire_report: wire_report["temporal_contract"].update(
                name="scan-midpoint-v0"
            ),
            "wire_temporal_contract",
        ),
        (
            lambda wire_report: wire_report["expected"].update(
                detection_point_step=80
            ),
            "wire_point_step",
        ),
    ),
)
def test_current_wire_contract_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    wire_report = inputs["datasets"]["laguna_jul26_run2"]["wire_audit"]
    mutation(wire_report)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"laguna_jul26_run2:{blocking_check}" in report[
        "blocking_failures"
    ]


@pytest.mark.parametrize(
    ("field", "value", "blocking_check"),
    (
        ("schema_version", 3, "stage_a_schema"),
        ("_required_commit_is_ancestor", False, "stage_a_commit_is_ancestor"),
    ),
)
def test_current_stage_a_schema4_and_ancestor_are_required(
    field, value, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    inputs["stage_a_acceptance"][field] = value

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"shared:{blocking_check}" in report["blocking_failures"]


@pytest.mark.parametrize("dataset_id", CURRENT_BASELINES)
def test_current_authentic_raw_schema3_is_required(dataset_id) -> None:
    inputs = current_dual_dataset_inputs()
    inputs["datasets"][dataset_id]["raw_observability"][
        "schema_version"
    ] = 2

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"{dataset_id}:raw_observability_schema" in report[
        "blocking_failures"
    ]


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda raw: raw["visibility_qualification"].update(
                mode="legacy-raw"
            ),
            "raw_authentic_visibility_mode",
        ),
        (
            lambda raw: raw["visibility_qualification"].update(
                offline_evaluation_only=False
            ),
            "raw_authentic_offline_only",
        ),
        (
            lambda raw: raw["visibility_qualification"].update(
                online_detector_uses_ground_truth=True
            ),
            "raw_authentic_online_detector_uses_no_ground_truth",
        ),
        (
            lambda raw: raw["configuration"]["roi"].update(
                minimum_visibility_points=2
            ),
            "raw_authentic_configuration_frozen",
        ),
        (
            lambda raw: raw["configuration"]["roi"].update(
                minimum_noncollinear_transverse_rms_m=0.02
            ),
            "raw_authentic_configuration_frozen",
        ),
        (
            lambda raw: raw["stage_a_capture_authority"][
                "stage_a_runtime_authority"
            ].update(authoritative=False),
            "raw_stage_a_runtime_authoritative",
        ),
        (
            lambda raw: raw["stage_a_capture_authority"].update(
                capture_report_sha256="0" * 64
            ),
            "raw_authority_capture_sha256",
        ),
        (
            lambda raw: raw["aggregate"][
                "stage_a_authentic_visibility"
            ].update(S_visible=0),
            "raw_authentic_visible_count",
        ),
        (
            lambda raw: raw["frames"][0].update(S_visible=1),
            "raw_authentic_frame_boolean_fields",
        ),
        (
            lambda raw: raw["frames"][0].update(S_visible=False),
            "raw_authentic_visibility_definition",
        ),
    ),
)
def test_current_authentic_raw_contract_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    raw = inputs["datasets"]["laguna_jul26_run1"]["raw_observability"]
    mutation(raw)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"laguna_jul26_run1:{blocking_check}" in report[
        "blocking_failures"
    ]


def _lower_current_lineage_retention(lineage) -> None:
    changed = 0
    for frame in lineage["frames"]:
        if frame["target_family_any_label_emitted"] is True:
            frame["target_family_any_label_emitted"] = False
            changed += 1
            if changed == 4:
                break
    aggregate = lineage["aggregate"]
    aggregate["target_family_any_label_given_lineage_visible"] -= changed
    aggregate["target_family_b_drop_given_a_label"] += changed
    aggregate["target_family_any_label_rate_given_a_label"] = (
        aggregate["target_family_any_label_given_lineage_visible"]
        / aggregate["a_label_present_given_lineage_visible"]
    )


def _add_broad_cartesian_substitution(lineage) -> None:
    lineage["frames"][0][
        "broad_association_substituted_exact_label_miss"
    ] = True
    lineage["aggregate"][
        "broad_cartesian_substitution_of_exact_label_miss"
    ] = 1


def _conceal_incomplete_visible_point_time(lineage) -> None:
    frame = next(
        item
        for item in lineage["frames"]
        if item["source_stage_a_authentic_visibility"]["visible"] is True
    )
    frame["stage_a_clustered_visibility"][
        "point_time_truth_complete"
    ] = False
    lineage["aggregate"][
        "point_time_truth_complete_given_lineage_visible"
    ] -= 1


def _coordinated_forge_lineage_bit_and_aggregate(lineage) -> None:
    frame = next(
        item
        for item in lineage["frames"]
        if item["source_stage_a_authentic_visibility"]["visible"] is True
        and item["stage_a_label_present"] is True
        and item["target_family_any_label_emitted"] is True
    )
    frame["stage_a_label_present"] = False
    frame["target_family_any_label_emitted"] = False
    aggregate = lineage["aggregate"]
    aggregate["a_label_present_given_lineage_visible"] -= 1
    aggregate["a_label_absent_given_lineage_visible"] += 1
    aggregate["target_family_any_label_given_lineage_visible"] -= 1
    aggregate["target_family_any_label_rate_given_a_label"] = (
        aggregate["target_family_any_label_given_lineage_visible"]
        / aggregate["a_label_present_given_lineage_visible"]
    )


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda lineage: lineage.update(schema_version=1),
            "lineage_schema",
        ),
        (
            lambda lineage: lineage["contract"].update(
                runtime_or_configuration_changed=True
            ),
            "lineage_runtime_unchanged",
        ),
        (
            lambda lineage: lineage["contract"].update(
                gt_used_online=True
            ),
            "lineage_gt_not_used_online",
        ),
        (
            lambda lineage: lineage["contract"].update(
                broad_cartesian_association_is_semantic_truth=True
            ),
            "lineage_broad_cartesian_not_semantic_truth",
        ),
        (
            lambda lineage: lineage["contract"].update(
                target_count_or_direction_cap_added=True
            ),
            "lineage_no_target_count_or_direction_cap",
        ),
        (
            lambda lineage: lineage.update(limitations=[]),
            "lineage_cybertruck_not_truth",
        ),
        (
            lambda lineage: lineage["configuration"].update(
                minimum_same_label_points=2
            ),
            "lineage_configuration_frozen",
        ),
        (
            lambda lineage: lineage["configuration"].update(
                target_maximum_side_gap_s=0.5
            ),
            "lineage_configuration_frozen",
        ),
        (
            lambda lineage: lineage["configuration"].update(
                robust_size_gate_enabled=False
            ),
            "lineage_configuration_frozen",
        ),
        (
            lambda lineage: lineage["inputs"].update(
                stage_b_result_bag="/wrong/result"
            ),
            "lineage_input_result_bag",
        ),
        (
            lambda lineage: lineage["input_artifact_identities"][
                "stage_b_fp_evidence"
            ].update(sha256="0" * 64),
            "lineage_stage_b_fp_evidence_identity_sha256_live",
        ),
        (
            lambda lineage: lineage["input_artifact_identities"][
                "raw_observability_report"
            ].update(size_bytes=0),
            "lineage_raw_observability_report_identity_size_live",
        ),
        (
            lambda lineage: lineage["input_artifact_identities"][
                "capture_report"
            ].update(path="/wrong/capture.json"),
            "lineage_capture_report_identity_path_matches_input",
        ),
        (
            lambda lineage: lineage["integrity"].update(
                exact_stamp_join=False
            ),
            "lineage_integrity_exact_stamp_join",
        ),
        (
            lambda lineage: lineage["integrity"][
                "raw_truth_authority"
            ].update(sha256="0" * 64),
            "lineage_raw_authority_sha256",
        ),
        (
            lambda lineage: lineage["frames"][0].update(
                stage_a_label_present=False
            ),
            "lineage_frame_contract",
        ),
        (
            _add_broad_cartesian_substitution,
            "lineage_broad_cartesian_substitution_forbidden",
        ),
        (
            _conceal_incomplete_visible_point_time,
            "lineage_all_visible_frames_point_time_complete",
        ),
        (
            _lower_current_lineage_retention,
            "lineage_conditional_retention",
        ),
    ),
)
def test_current_target_lineage_contract_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    lineage = inputs["datasets"]["laguna_jul26_run1"][
        "target_lineage"
    ]
    mutation(lineage)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"laguna_jul26_run1:{blocking_check}" in report[
        "blocking_failures"
    ]


def test_current_lineage_coordinated_bit_and_aggregate_forgery_fails_live_bag() -> None:
    inputs = current_dual_dataset_inputs()
    lineage = inputs["datasets"]["laguna_jul26_run1"][
        "target_lineage"
    ]
    _coordinated_forge_lineage_bit_and_aggregate(lineage)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    failure = (
        "laguna_jul26_run1:lineage_live_result_bag_exact_report"
    )
    assert failure in report["blocking_failures"]
    assert "laguna_jul26_run1:lineage_frame_contract" not in report[
        "blocking_failures"
    ]
    assert "laguna_jul26_run1:lineage_conditional_retention" not in report[
        "blocking_failures"
    ]


def test_current_lineage_live_auditor_error_fails_closed() -> None:
    inputs = current_dual_dataset_inputs()

    def fail_live_lineage(**_kwargs):
        raise RuntimeError("injected live lineage failure")

    report = _assess_current(
        inputs, live_lineage_auditor=fail_live_lineage
    )

    assert report["engineering_verdict"] == "FAIL"
    failures = report["blocking_failures"]
    assert (
        "laguna_jul26_run1:lineage_live_result_bag_recompute_error"
        in failures
    )
    assert (
        "laguna_jul26_run2:lineage_live_result_bag_recompute_error"
        in failures
    )


def _mutate_online_nms_scan(nms, **updates) -> None:
    scan = next(
        item for item in nms["threshold_scans"]
        if item["threshold"] == 0.01
    )
    scan.update(updates)


def _shift_nms_witness_stamp(nms) -> None:
    nms["selection_witness"]["frames"][0]["stamp_ns"] -= 1


def _mutate_nms_witness_candidate_count(nms) -> None:
    frame = nms["selection_witness"]["frames"][0]
    new_index = frame["candidate_count"]
    frame["candidate_count"] += 1
    frame["baseline_retained_indices"].append(new_index)
    for selection in frame["threshold_selections"]:
        selection["retained_indices"].append(new_index)


def _swap_nms_witness_known_target_index(nms) -> None:
    frame = next(
        item
        for item in nms["selection_witness"]["frames"]
        if item["known_target_5m_candidate_indices"] == [0]
        and item["candidate_count"] > 1
    )
    frame["known_target_5m_candidate_indices"] = [1]


def _mutate_nms_witness_retained_indices(nms) -> None:
    frame = next(
        item
        for item in nms["selection_witness"]["frames"]
        if item["candidate_count"] > 0
    )
    frame["threshold_selections"][0]["retained_indices"].pop()


@pytest.mark.parametrize(
    ("mutation", "blocking_check"),
    (
        (
            lambda nms: nms.update(schema_version=2),
            "nms_schema",
        ),
        (
            _shift_nms_witness_stamp,
            "nms_witness_evaluation_stamp_order",
        ),
        (
            _mutate_nms_witness_candidate_count,
            "nms_witness_evaluation_candidate_counts",
        ),
        (
            _swap_nms_witness_known_target_index,
            "nms_witness_evaluation_known_target_indices",
        ),
        (
            _mutate_nms_witness_retained_indices,
            "nms_threshold_scans_match_selection_witness",
        ),
        (
            lambda nms: nms["scope"].update(
                online_threshold_counterfactual=True
            ),
            "nms_scope_online_threshold_counterfactual",
        ),
        (
            lambda nms: nms["scope"].update(
                pre_nms_threshold_sweep=True
            ),
            "nms_scope_pre_nms_threshold_sweep",
        ),
        (
            lambda nms: nms["scope"].update(
                counterfactual_limitation="counterfactual proven"
            ),
            "nms_counterfactual_limitation",
        ),
        (
            lambda nms: nms["input_online_nms"].update(
                duplicate_oriented_iou_threshold=0.1
            ),
            "nms_input_online_threshold_matches_live_config",
        ),
        (
            lambda nms: nms["input_online_nms"].update(
                final_pose_duplicate_suppression_enabled_available=False
            ),
            "nms_input_final_pose_field_available",
        ),
        (
            lambda nms: nms["inputs"].update(
                evaluation_sha256="0" * 64
            ),
            "nms_input_evaluation_sha256",
        ),
        (
            lambda nms: nms["baseline_post_final"].update(
                total_candidates=0
            ),
            "nms_baseline_total_matches_evaluation",
        ),
        (
            lambda nms: nms["baseline_post_final"].update(
                known_target_5m_matched_frames=0
            ),
            "nms_baseline_known_target_matches",
        ),
        (
            lambda nms: _mutate_online_nms_scan(
                nms,
                lost_matched_frames_vs_baseline=1,
                lost_any_matched_frame_vs_baseline=True,
                lost_matched_frame_stamps_ns=[1_000_000_000],
                known_target_5m_matched_frames=(
                    nms["baseline_post_final"][
                        "known_target_5m_matched_frames"
                    ]
                    - 1
                ),
            ),
            "nms_online_threshold_zero_known_match_loss",
        ),
    ),
)
def test_current_nms_advisory_contract_fails_closed(
    mutation, blocking_check
) -> None:
    inputs = current_dual_dataset_inputs()
    nms = inputs["datasets"]["laguna_jul26_run2"]["nms_sensitivity"]
    mutation(nms)

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert f"laguna_jul26_run2:{blocking_check}" in report[
        "blocking_failures"
    ]


def test_current_nms_evaluation_detection_reference_partition_is_exact() -> None:
    inputs = current_dual_dataset_inputs()
    evaluation = inputs["datasets"]["laguna_jul26_run2"]["evaluation"]
    frame = next(
        item
        for item in evaluation["frames"]
        if item["reference_resolved"] is True
        and item["detection_count"] > 1
    )
    frame["detection_references"][1]["detection_index"] = 0

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "laguna_jul26_run2:"
        "nms_witness_evaluation_detection_reference_partition"
    ) in report["blocking_failures"]


def test_current_nms_coordinated_witness_and_summary_forgery_fails_live_bag() -> None:
    inputs = current_dual_dataset_inputs()
    nms = inputs["datasets"]["laguna_jul26_run1"]["nms_sensitivity"]
    _mutate_nms_witness_retained_indices(nms)
    recomputed = acceptance_module.recompute_nms_sensitivity_from_witness(
        nms["selection_witness"], nms["configuration"]["thresholds"]
    )
    nms["baseline_post_final"] = recomputed["baseline_post_final"]
    nms["threshold_scans"] = recomputed["threshold_scans"]

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    failures = report["blocking_failures"]
    assert (
        "laguna_jul26_run1:nms_live_result_bag_selection_witness"
        in failures
    )
    assert (
        "laguna_jul26_run1:nms_live_result_bag_threshold_scans"
        in failures
    )


def test_current_nms_post_read_result_manifest_must_remain_stable() -> None:
    inputs = current_dual_dataset_inputs()
    inputs["post_read_manifests"]["laguna_jul26_run2"][
        "result_binding"
    ]["aggregate_sha256"] = "0" * 64

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        "laguna_jul26_run2:"
        "nms_live_result_bag_post_read_manifest_stable"
    ) in report["blocking_failures"]


@pytest.mark.parametrize("report_name", ("target_lineage", "nms_sensitivity"))
def test_current_required_new_report_set_is_exact(report_name) -> None:
    inputs = current_dual_dataset_inputs()
    inputs["datasets"]["laguna_jul26_run1"].pop(report_name)

    with pytest.raises(ValueError, match="report set differs"):
        _assess_current(inputs)


@pytest.mark.parametrize("report_name", ("target_lineage", "nms_sensitivity"))
def test_current_new_report_binding_is_canonical(report_name) -> None:
    inputs = current_dual_dataset_inputs()
    inputs["datasets"]["laguna_jul26_run2"][report_name][
        "result_binding"
    ]["aggregate_sha256"] = "0" * 64

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert (
        f"laguna_jul26_run2:{report_name}_result_binding"
        in report["blocking_failures"]
    )


def test_current_online_target_count_cap_fails_closed() -> None:
    inputs = current_dual_dataset_inputs()
    cap_audit = inputs["tested_source"]["_online_target_count_cap"]
    cap_audit["passed"] = False
    cap_audit["forbidden_online_parameters"] = ["max_target_count"]

    report = _assess_current(inputs)

    assert report["engineering_verdict"] == "FAIL"
    assert "shared:no_online_target_count_cap" in report[
        "blocking_failures"
    ]
    assert report["verdict_contract"]["online_target_count_cap_applied"] is False
    assert (
        report["verdict_contract"]["scene_vehicle_count_used_as_algorithm_limit"]
        is False
    )


def test_current_run4_unavailable_is_informational_only() -> None:
    inputs = current_dual_dataset_inputs()
    report = _assess_current(inputs)

    run4 = report["data_availability"]["laguna_jul26_run4"]
    assert run4["status"] == "DATA_UNAVAILABLE"
    assert run4["acceptance_role"] == "INFORMATIONAL_ONLY"
    assert run4["algorithm_verdict_contribution"] is False
    assert run4["algorithm_pass"] is None
    assert run4["algorithm_fail"] is None
    assert report["engineering_verdict"] == "PASS", report[
        "blocking_failures"
    ]

    inconsistent = copy.deepcopy(inputs)
    inconsistent_run4 = inconsistent["external_provenance"][
        "data_availability"
    ]["laguna_jul26_run4"]
    inconsistent_run4["status"] = "AVAILABLE"
    inconsistent_run4["algorithm_verdict_contribution"] = True
    inconsistent_report = _assess_current(inconsistent)
    inconsistent_output = inconsistent_report["data_availability"][
        "laguna_jul26_run4"
    ]
    assert inconsistent_report["engineering_verdict"] == "PASS"
    assert inconsistent_output["contract_checks"]["status"]["passed"] is False
    assert (
        inconsistent_output["contract_checks"][
            "algorithm_verdict_contribution"
        ]["engineering_gated"]
        is False
    )


def test_current_cli_requires_complete_explicit_dataset_sets() -> None:
    shared = [
        "--current-dual-dataset-contract",
        "--replay-time",
        "replay.json",
        "--test-evidence",
        "tests.json",
        "--center-calibration",
        "center.json",
        "--stage-a-acceptance",
        "stage_a.json",
        "--external-provenance",
        "external.json",
        "--tested-source",
        "source.json",
    ]
    dataset_options = []
    for prefix in ("run1", "run2"):
        for field in acceptance_module._CURRENT_DATASET_CLI_FIELDS:
            dataset_options.extend(
                [
                    f"--{prefix}-{field.replace('_', '-')}",
                    f"{prefix}_{field}.json",
                ]
            )
    arguments = argument_parser().parse_args([*shared, *dataset_options])
    paths = list(acceptance_module._input_paths(arguments))
    assert len(paths) == 28
    assert Path("run1_result_bag.json") not in paths
    assert Path("run2_result_bag.json") not in paths

    incomplete = argument_parser().parse_args(
        [*shared, *dataset_options[:-2]]
    )
    with pytest.raises(ValueError, match="missing=.*nms_sensitivity"):
        list(acceptance_module._input_paths(incomplete))


def test_cli_json_snapshot_cannot_mix_parsed_a_with_identity_b(
    tmp_path: Path,
) -> None:
    path = tmp_path / "evidence.json"
    payload_a = b'{"artifact":"A","accepted":true}\n'
    payload_b = b'{"artifact":"B","accepted":false}\n'
    path.write_bytes(payload_a)

    report, identity = acceptance_module.load_report_snapshot(path)
    path.write_bytes(payload_b)

    assert report == {"artifact": "A", "accepted": True}
    assert identity["size_bytes"] == len(payload_a)
    assert identity["sha256"] == hashlib.sha256(payload_a).hexdigest()
    assert identity["sha256"] != hashlib.sha256(payload_b).hexdigest()


def test_current_dual_dataset_cli_runs_fail_closed_path(
    tmp_path, monkeypatch
) -> None:
    inputs = current_dual_dataset_inputs()
    source_on_disk = copy.deepcopy(inputs["tested_source"])
    source_on_disk.pop("_live_recomputed_match")
    cap_audit = source_on_disk.pop("_online_target_count_cap")
    live_nms_config = source_on_disk.pop("_live_vehicle_nms_config")
    stage_a_on_disk = copy.deepcopy(inputs["stage_a_acceptance"])
    stage_a_on_disk.pop("_required_commit")
    stage_a_on_disk.pop("_required_commit_is_ancestor")
    stage_a_on_disk.pop("_repository_head")

    def write_report(name, report):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    shared_paths = {
        "replay-time": write_report(
            "replay", inputs["replay_time"]
        ),
        "test-evidence": write_report(
            "test_evidence", inputs["test_evidence"]
        ),
        "center-calibration": write_report(
            "center", inputs["center_calibration"]
        ),
        "stage-a-acceptance": write_report(
            "stage_a", stage_a_on_disk
        ),
        "external-provenance": write_report(
            "external", inputs["external_provenance"]
        ),
        "tested-source": write_report("source", source_on_disk),
    }
    manifests_by_bag = {}
    nms_audits_by_bag = {}
    lineage_audits_by_bag = {}
    identities_by_path = {}
    arguments = ["--current-dual-dataset-contract"]
    for dataset_id, prefix in zip(
        acceptance_module.CURRENT_DATASET_IDS,
        ("run1", "run2"),
        strict=True,
    ):
        bundle = inputs["datasets"][dataset_id]
        for field in acceptance_module._CURRENT_DATASET_CLI_FIELDS:
            option = f"--{prefix}-{field.replace('_', '-')}"
            if field == "result_bag":
                bag = Path(bundle["result_manifest"]["result_bag"]["path"])
                nms_audits_by_bag[bag] = copy.deepcopy(
                    inputs["live_nms_bag_audits"][dataset_id]
                )
                lineage_audits_by_bag[bag] = copy.deepcopy(
                    inputs["live_lineage_audits"][dataset_id]
                )
                arguments.extend([option, str(bag)])
                continue
            report = copy.deepcopy(bundle[field])
            identity = report.get("_evidence_file_identity")
            if field == "result_manifest":
                report.pop("_live_recomputed_match")
                report.pop("_requested_result_bag_path")
                report.pop("_evidence_file_identity")
                bag = Path(report["result_bag"]["path"])
                manifests_by_bag[bag] = copy.deepcopy(report)
            path = write_report(f"{prefix}_{field}", report)
            if isinstance(identity, dict):
                identities_by_path[path.resolve()] = copy.deepcopy(identity)
            arguments.extend([option, str(path)])
    for option, path in shared_paths.items():
        arguments.extend([f"--{option}", str(path)])
    output = tmp_path / "current_combined.json"
    arguments.extend(["--output", str(output)])

    build_calls = []

    def fake_build(path, **kwargs):
        build_calls.append((path, kwargs))
        return copy.deepcopy(manifests_by_bag[path])

    monkeypatch.setattr(
        acceptance_module, "build_result_manifest", fake_build
    )
    monkeypatch.setattr(
        acceptance_module,
        "_audit_current_nms_live_result_bag",
        lambda path, *_reports: copy.deepcopy(nms_audits_by_bag[path]),
    )
    monkeypatch.setattr(
        acceptance_module,
        "recompute_lineage_evidence",
        lambda **kwargs: copy.deepcopy(
            lineage_audits_by_bag[kwargs["stage_b_result_bag"]]
        ),
    )
    monkeypatch.setattr(
        acceptance_module,
        "audit_tested_source",
        lambda repository: copy.deepcopy(source_on_disk),
    )
    monkeypatch.setattr(
        acceptance_module,
        "audit_online_target_count_cap",
        lambda repository: copy.deepcopy(cap_audit),
    )
    monkeypatch.setattr(
        acceptance_module,
        "_current_vehicle_nms_config_evidence",
        lambda repository: copy.deepcopy(live_nms_config),
    )
    original_load_report_snapshot = (
        acceptance_module.load_report_snapshot
    )
    snapshot_calls = []

    def fake_load_report_snapshot(path):
        resolved = Path(path).resolve()
        snapshot_calls.append(resolved)
        report, identity = original_load_report_snapshot(resolved)
        return report, copy.deepcopy(
            identities_by_path.get(resolved, identity)
        )

    monkeypatch.setattr(
        acceptance_module,
        "load_report_snapshot",
        fake_load_report_snapshot,
    )
    monkeypatch.setattr(
        acceptance_module,
        "evidence_file_identity",
        lambda path: (_ for _ in ()).throw(
            AssertionError(f"CLI JSON was re-read for identity: {path}")
        ),
    )
    monkeypatch.setattr(
        acceptance_module,
        "_git_head",
        lambda repository: inputs["tested_source"]["repository_head"],
    )
    monkeypatch.setattr(
        acceptance_module,
        "_git_is_ancestor",
        lambda repository, ancestor, descendant: True,
    )

    assert main(arguments) == 0
    rendered = json.loads(output.read_text(encoding="utf-8"))
    assert rendered["contract_mode"] == (
        "laguna_jul26_run1_run2_current_v1"
    )
    assert rendered["engineering_verdict"] == "PASS"
    assert rendered["section_v_verdict"] == "NOT_OBSERVABLE"
    assert rendered["section_v_reproduced"] is False
    assert rendered["project_gates"]["status"] == (
        "PROJECT_GATE_SHORTFALL"
    )
    assert len(rendered["evidence_files"]) == 28
    assert len(snapshot_calls) == 28
    assert len(set(snapshot_calls)) == 28
    assert len(build_calls) == 4
    assert all(
        kwargs
        == {
            "expected_frames": 600,
            "expected_windows": 5,
            "expected_frames_per_window": 120,
        }
        for _, kwargs in build_calls
    )
