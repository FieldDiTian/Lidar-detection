#!/usr/bin/env python3
"""Build the combined Stage B engineering and Section V verdicts.

The Stage B pose evaluator predates the final paper-alignment review and puts
engineering checks and local project targets under one ``accepted`` flag.
This assessor preserves every value from that evaluator while separating:

* fail-closed engineering gates needed to accept and commit Stage B; and
* local project gates, which retain their original thresholds and outcomes but
  are not paper Section V claims; and
* paper Section V evidence, which Stage B alone cannot reproduce.

Figure 11 always uses ``S_ref`` as its primary denominator.  Raw-return strata
are capability diagnostics only and can never replace that denominator or
become an online minimum-return classifier gate.

The open-world target-association audit is required evidence.  Its artifact,
source, bag, frame-partition, and all-output-frame denominator integrity are
engineering-gated.  Because Laguna can include an untracked observation
vehicle, outside-target detections remain unresolved and no semantic
false-positive rate is invented.

Slow/loop replay-time evidence is a separate engineering gate.  It proves ROS
time timeout behavior, lossless backward-jump epoch reset, resumed processing,
and Foxglove cleanup without treating cross-bag counter continuity as a gate.

Stage B and the final paper-results claim deliberately have separate gates:

* exit status 0 means the observable Stage B engineering checkpoint passed and
  this stage may be committed;
* exit status 2 means an engineering/evidence gate failed; and
* exit status 1 means an input/report error.

The full Section V result remains a separately reported final-pipeline gate.
Stage B therefore always reports ``NOT_OBSERVABLE`` and
``section_v_reproduced=false``.  A failed local project gate is never described
as a paper comparison shortfall, and absent exhaustive truth cannot create a
permanent Stage B deadlock in this open-world Laguna capture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import yaml

from audit_stage_b_target_lineage import recompute_lineage_evidence
from build_stage_b_result_manifest import build_result_manifest
from evaluate_stage_b_nms_sensitivity import (
    analyze_nms_sensitivity,
    extract_input_online_nms,
    load_frame_references,
    recompute_nms_sensitivity_from_witness,
)
from evaluate_stage_b_pose import read_detection_bag


PROJECT_RECALL_GATE_CHECKS = frozenset(
    {
        "overall_recall",
        "overall_recall_wilson_lower",
        "near_abs_x_le_40_recall",
        "near_recall_wilson_lower",
    }
)

# Figure 12 publishes distributions, not a numeric position-error acceptance
# threshold.  Retain these legacy project checks and their original outcomes,
# but do not represent 3 m as a paper requirement.
PROJECT_POSE_GATE_CHECKS = frozenset(
    {
        "p95_position_error_m",
        "map_p95_position_error_m",
    }
)

PROJECT_GATE_CHECKS = PROJECT_RECALL_GATE_CHECKS | PROJECT_POSE_GATE_CHECKS

RAW_RETURN_THRESHOLDS = (1, 3, 5, 10, 20, 50)
EXPECTED_MAP_SHA256 = (
    "6d038d9fe1e99c1ae1f838ce4f1811b6"
    "ea8545682c22e22a02c76b47ceac1ea9"
)
EXPECTED_MAP_PATH = (
    "/media/roar/data1/rosbags/Laguna/maps/"
    "laguna26_master_consistent.pcd"
)
EXPECTED_MAP_POINT_COUNT = 32_494_754
EXPECTED_DIMENSION_VARIANTS = frozenset(
    {
        "nominal",
        "race_common_vehicle_width",
        "width_minus_10pct",
        "length_plus_10pct",
    }
)
SEALED_RESULT_LAYOUT = (600, 5, 120)
LEGACY_RESULT_LAYOUT = (960, 8, 120)
ALLOWED_RESULT_LAYOUTS = frozenset(
    {SEALED_RESULT_LAYOUT, LEGACY_RESULT_LAYOUT}
)
SEALED_DECODED_OFFSETS_S = (526.0, 702.0, 978.0, 1326.0, 1476.0)
DEVELOPMENT_WINDOW_KEYS = tuple(
    [f"formal:{index}" for index in range(8)]
    + [f"fresh:{index}" for index in range(5)]
)
FROZEN_CONFIG_PARAMETER_NAMES = (
    "soft_boundary_center_enabled",
    "offline_reference_bias_correction_enabled",
    "center_bias_min_range_m",
    "center_bias_max_range_m",
    "radial_bias_intercept_m",
    "radial_bias_slope",
    "tangential_bias_intercept_m",
    "tangential_bias_slope",
)
REQUIRED_STAGE_A_COMMIT = (
    "7103943143562dc3948acdd3ee33bd92849936da"
)

CURRENT_RESULT_LAYOUT = (600, 5, 120)
CURRENT_TEMPORAL_CONTRACT = "scan-end-offset-v1"
CURRENT_DETECTION_POINT_STEP = 84
CURRENT_RAW_GE3_CONDITIONAL_RECALL_THRESHOLD = 0.80
CURRENT_TARGET_LINEAGE_RETENTION_THRESHOLD = 0.95
CURRENT_ONLINE_ORIENTED_IOU_THRESHOLD = 0.01
CURRENT_RAW_AUTHENTIC_CONFIGURATION = {
    "ego_max_side_gap_s": 0.02,
    "ego_rear_to_cg_x_m": 1.248,
    "maximum_reference_range_m": 100.0,
    "race_common_extrinsics": {
        "/luminar_front/points": {
            "frame_id": "luminar_front",
            "name": "front",
            "sensor_id": 0,
            "x_m": 2.222,
            "y_m": 0.005,
            "yaw_rad": 0.0,
            "z_m": 0.448,
        },
        "/luminar_left/points": {
            "frame_id": "luminar_left",
            "name": "left",
            "sensor_id": 1,
            "x_m": 1.564,
            "y_m": 0.149,
            "yaw_rad": 1.9634954084936207,
            "z_m": 0.535,
        },
        "/luminar_right/points": {
            "frame_id": "luminar_right",
            "name": "right",
            "sensor_id": 2,
            "x_m": 1.574,
            "y_m": -0.153,
            "yaw_rad": -1.9634954084936207,
            "z_m": 0.535,
        },
    },
    "roi": {
        "lateral_padding_m": 0.5,
        "longitudinal_padding_m": 0.5,
        "maximum_z_m": 2.5,
        "minimum_noncollinear_transverse_rms_m": 0.01,
        "minimum_raw_return_points": 1,
        "minimum_visibility_points": 3,
        "minimum_z_m": 0.15,
        "vehicle_length_m": 4.8666334,
        "vehicle_width_m": 2.0241857,
        "visibility_lateral_padding_m": 0.0,
        "visibility_longitudinal_padding_m": 0.0,
    },
    "semantic_reference_sync_tolerance_ns": 2_000_000,
    "stage_a_authentic_visibility": {
        "deskew_dimension": "planar_SE2",
        "deskew_reference": "scan_end",
        "mode": "stage-a-authentic",
        "motion_bucket_width_ns": 5_000_000,
        "range_image_columns": 1100,
        "range_image_maximum_azimuth_rad": 1.11,
        "range_image_minimum_azimuth_rad": -1.11,
        "range_image_rows": 64,
        "target_roi_time": "per_point_capture_time",
    },
    "sync_tolerance_ns": 2_000_000,
    "target_max_side_gap_s": 0.25,
    "timestamp_alignment": {
        "audit_only_dataset_seek_relative_time_margin_ns": 125_000_000,
        "causal_input_contract": (
            "finite emitted-ray timestamps define the capture interval and "
            "the global three-LiDAR span is bounded; no fitted lag or target "
            "truth participates in cloud association"
        ),
        "contract": (
            "Stage A first synchronizes decoded headers, derives the physical "
            "capture interval from all finite adapter-emitted ray timestamps "
            "before scene-dependent point filtering, and publishes the "
            "global maximum capture instant under Laguna's current scan_end "
            "configuration"
        ),
        "maximum_capture_span_ns": 120_000_000,
        "minimum_existence_probability_uint8": 128,
        "reference_interval_source": (
            "ALL_FINITE_EMITTED_RAY_TIMESTAMPS_BEFORE_RETURN_FILTERING"
        ),
        "resolved_stage_a_stamp_mode": "scan_end",
        "stage_a_header_sync_tolerance_ns": 1_000_000,
        "stage_a_stamp_mode": "scan_end",
        "stage_a_sync_queue_size": 64,
        "supported_publication_contracts": {
            "deskew_midpoint": (
                "explicit legacy comparison using the global finite "
                "emitted-ray capture midpoint"
            ),
            "front_header": (
                "legacy no-deskew output preserves synchronized front "
                "decoded header"
            ),
            "scan_end": (
                "current Laguna deskewed output uses the global finite "
                "emitted-ray maximum capture instant"
            ),
        },
    },
    "window_gap_ns": 500_000_000,
}
CURRENT_TARGET_LINEAGE_CONFIGURATION = {
    "ego_maximum_side_gap_s": 0.02,
    "ego_rear_to_cg_x_m": 1.248,
    "height_consistency_sensitivity": {
        "maximum_z_m": 2.5,
        "minimum_z_m": 0.15,
    },
    "lateral_padding_m": 0.0,
    "longitudinal_padding_m": 0.0,
    "maximum_operating_range_m": 100.0,
    "maximum_point_future_offset_s": 0.001,
    "maximum_point_past_offset_s": 0.125,
    "minimum_clustered_visibility_points": 3,
    "minimum_noncollinear_transverse_rms_m": 0.01,
    "minimum_raw_visibility_points": 3,
    "minimum_same_label_points": 3,
    "robust_size_gate_enabled": True,
    "robust_size_hard_cap_scale": 1.12,
    "robust_size_trim_fraction": 0.02,
    "runtime_binary_identity_bound": True,
    "runtime_diagnostics_bound": True,
    "runtime_geometry_config_bound": True,
    "target_id": 10,
    "target_maximum_side_gap_s": 0.25,
    "vehicle_length_m": 4.8666334,
    "vehicle_width_m": 2.0241857,
}
CURRENT_MOTION_STAGE_A_TEMPORAL_CONTRACT = "scan_end"
CURRENT_FINITE_EMITTED_RAY_INTERVAL_SOURCE = (
    "ALL_FINITE_EMITTED_RAY_TIMESTAMPS_BEFORE_RETURN_FILTERING"
)
CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_ARRAYS = 10
CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S = 1.0
CURRENT_DATASET_CONTRACTS = {
    "laguna_jul26_run1": {
        "cli_prefix": "run1",
        "capture_decoded_offsets_s": (
            214.0,
            257.0,
            858.0,
            1084.0,
            1415.0,
        ),
    },
    "laguna_jul26_run2": {
        "cli_prefix": "run2",
        "capture_decoded_offsets_s": (
            380.0,
            470.0,
            720.0,
            995.0,
            1340.0,
        ),
    },
}
CURRENT_DATASET_IDS = tuple(CURRENT_DATASET_CONTRACTS)
CURRENT_REQUIRED_EVALUATOR_ENGINEERING_CHECKS = frozenset(
    {
        "eligible_scans",
        "associated_scans",
        "stage_a_runtime_failures",
        "stage_a_to_b_delivery",
        "stage_b_output_completeness",
        "stage_b_pending_cloud_depth",
        "stage_b_pending_clouds_discarded_on_epoch_reset",
        "stage_b_pending_clouds_finalized_on_epoch_reset",
        "stage_b_pending_failures",
        "stage_b_processed_frames",
        "stage_b_ros_time_epoch_resets",
        "stage_b_runtime_counters_monotonic",
        "stage_b_runtime_rejections",
        "latency_p95_ms",
        "latency_maximum_ms",
        "total_latency_p95_ms",
        "total_latency_maximum_ms",
        "absolute_x_bias_m",
        "absolute_y_bias_m",
        "map_absolute_x_bias_m",
        "map_absolute_y_bias_m",
        "median_position_error_m",
        "map_median_position_error_m",
        "median_directed_yaw_error_deg",
        "p95_directed_yaw_error_deg",
        "map_median_directed_yaw_error_deg",
        "map_p95_directed_yaw_error_deg",
        "directed_yaw_flip_rate",
    }
)
STAGE_B_CORE_PATHS = (
    "CMakeLists.txt",
    "package.xml",
    "config/laguna_replay_reliable_qos.yaml",
    "config/laguna_segmentation.yaml",
    "config/laguna_vehicle_detection.yaml",
    "launch/laguna_detection.launch.py",
    "launch/laguna_segmentation.launch.py",
    "include/lidar_detection/multi_sensor_merger.hpp",
    "include/lidar_detection/perception_ws_luminar_adapter.hpp",
    "include/lidar_detection/range_image_segmenter.hpp",
    "include/lidar_detection/segmentation_types.hpp",
    "include/lidar_detection/map_surface_index.hpp",
    "include/lidar_detection/pose_interpolator.hpp",
    "include/lidar_detection/replay_epoch_guard.hpp",
    "include/lidar_detection/stage_a_cluster_adapter.hpp",
    "include/lidar_detection/vehicle_pose_estimator.hpp",
    "src/map_surface_index.cpp",
    "src/multi_sensor_merger.cpp",
    "src/perception_ws_luminar_adapter.cpp",
    "src/pose_interpolator.cpp",
    "src/range_image_segmenter.cpp",
    "src/segmentation_node.cpp",
    "src/stage_a_cluster_adapter.cpp",
    "src/vehicle_detection_node.cpp",
    "src/vehicle_pose_estimator.cpp",
    "scripts/evaluate_stage_a_opponent_proxy.py",
)
STAGE_B_CPP_TEST_PATHS = (
    "test/test_map_surface_index.cpp",
    "test/test_pose_interpolator.cpp",
    "test/test_replay_epoch_guard.cpp",
    "test/test_stage_a_cluster_adapter.cpp",
    "test/test_vehicle_pose_estimator.cpp",
)
STAGE_B_PYTHON_TEST_PATHS = (
    "test/test_laguna_config.py",
)
EXTERNAL_PROVENANCE_CONTRACT = {
    "data_artifacts": {
        "decoded_three_lidar_mcap": {
            "path": (
                "/media/roar/data1/rosbags/Laguna/prep_bag/"
                "ls_jul_26_3lidar_decoded/"
                "ls_jul_26_3lidar_decoded_0.mcap"
            ),
            "size_bytes": 92180827048,
            "sha256": (
                "4a7b801dffc0f8c1000aa590175b44f9"
                "ce86fe38f90b2d31fd5fc0cd0467ad46"
            ),
            "sha256_audit": "full-file SHA-256",
        },
        "raw_vehicle_mcap": {
            "path": (
                "/media/roar/data1/rosbags/Laguna/jul_26/run_1/"
                "rosbag2_2026_07_26-09_29_12_0.mcap"
            ),
            "size_bytes": 15130579352,
            "sha256": (
                "fd798ce02b9a26dedd6c3c31ef729fe4"
                "1f059f0f40551a84070aa5315fecb1ed"
            ),
            "sha256_audit": "full-file SHA-256",
        },
    },
    "race_common": {
        "repository": "/home/roar/Documents/race_common",
        "head": "9aa958ef0c059df366cda94876f94ad416faef64",
        "boundary_publisher": {
            "path": (
                "/home/roar/Documents/race_common/src/tools/"
                "race_telemetry/src/boundary_publisher_node.cpp"
            ),
            "sha256": (
                "0fd77132d80e6ff00bf0c624bbd7d5b01"
                "651369fa2566e1e67c98d5fc13f9ead"
            ),
        },
    },
    "race_metadata": {
        "repository": (
            "/home/roar/Documents/race_common/src/external/common/"
            "race_metadata"
        ),
        "head": "f8a448913af9fe9d2441271de38762d9f739997e",
        "extrinsics_urdf": {
            "path": (
                "/home/roar/Documents/race_common/src/external/common/"
                "race_metadata/urdf/iac_car/av24.urdf"
            ),
            "sha256": (
                "46f6c1dc540420e710dbe79f15e45fb9"
                "bc77807e6a096b3746da43fc54170dfb"
            ),
        },
        "visual_envelope_mesh": {
            "path": (
                "/home/roar/Documents/race_common/src/external/common/"
                "race_metadata/urdf/iac_car/visual/il15_body.stl"
            ),
            "sha256": (
                "cdd4b9528ea47beac0889eac1c34f9a"
                "3c8ed67e5fd87f691ec48c8083ae1a42b"
            ),
            "binary_stl_triangles": 47433,
            "urdf_scale": 0.01,
            "raw_span_x": 202.4185867,
            "raw_span_z": 486.6633759,
            "derived_planar_width_m": 2.0241858673,
            "derived_planar_length_m": 4.8666337585,
            "configured_width_m": 2.0241857,
            "configured_length_m": 4.8666334,
            "prior_kind": (
                "raw visual-mesh axis-span prior; not runtime-transformed "
                "envelope, collision geometry, or surveyed body truth"
            ),
        },
    },
    "perception_ws": {
        "repository": "/home/roar/Documents/perception-ws",
        "head": "cea9a41c0d6edf068f8cafac507a195bb18e15e0",
        "decoder": {
            "path": (
                "/home/roar/Documents/perception-ws/src/pcap/src/"
                "decoders/luminar_iris_decoder.cpp"
            ),
            "sha256": (
                "c6e814760bcdf8c6c190e36b7252db2"
                "9a9f540e60456b9ed42ef60a69dff5666"
            ),
        },
        "decode_config": {
            "path": (
                "/home/roar/Documents/perception-ws/config/laguna/"
                "decode_ls_jul_26_lidar.yaml"
            ),
            "sha256": (
                "e0e0f2061e351ab9435a833aa0b695f"
                "4d76be315722cfb9942d214072bb3fba7"
            ),
        },
        "small_gicp": {
            "parent_gitlink_path": "src/localization/small_gicp",
            "parent_gitlink_head": (
                "78f2e7a221720625eb95271ad9da21a04fb77f86"
            ),
            "source_checkout": (
                "/home/roar/Documents/perception-ws/src/localization/"
                "small_gicp"
            ),
            "checkout_head": (
                "78f2e7a221720625eb95271ad9da21a04fb77f86"
            ),
            "checkout_clean": True,
            "install_prefix": (
                "/home/roar/Documents/perception-ws/install/small_gicp"
            ),
            "consumer": {
                "cmake_cache": (
                    "/home/roar/Documents/Lidar-detection/build/"
                    "lidar_detection/CMakeCache.txt"
                ),
                "dir": (
                    "/home/roar/Documents/perception-ws/install/"
                    "small_gicp/lib/cmake/small_gicp"
                ),
                "build_type": "Release",
                "flags_file": (
                    "/home/roar/Documents/Lidar-detection/build/"
                    "lidar_detection/CMakeFiles/"
                    "lidar_detection_core.dir/flags.make"
                ),
                "include_dir": (
                    "/home/roar/Documents/perception-ws/install/"
                    "small_gicp/include"
                ),
                "link_file": (
                    "/home/roar/Documents/Lidar-detection/build/"
                    "lidar_detection/CMakeFiles/"
                    "vehicle_detection_node.dir/link.txt"
                ),
                "library_path": (
                    "/home/roar/Documents/perception-ws/install/"
                    "small_gicp/lib/libsmall_gicp.so"
                ),
            },
            "config_files": {
                "config": {
                    "path": (
                        "/home/roar/Documents/perception-ws/install/"
                        "small_gicp/lib/cmake/small_gicp/"
                        "small_gicp-config.cmake"
                    ),
                    "sha256": (
                        "e4ec2e8d4e8bd3361f18ca3da77dc09f"
                        "a76857a8f03103aa3d84bf37a649fd2f"
                    ),
                },
                "config_version": {
                    "path": (
                        "/home/roar/Documents/perception-ws/install/"
                        "small_gicp/lib/cmake/small_gicp/"
                        "small_gicp-config-version.cmake"
                    ),
                    "sha256": (
                        "f1e79939dfaba0392f914537e69e0ad7ba"
                        "208bd0e661cb35004e4ad51c3c1310"
                    ),
                },
                "targets": {
                    "path": (
                        "/home/roar/Documents/perception-ws/install/"
                        "small_gicp/lib/cmake/small_gicp/"
                        "small_gicp-targets.cmake"
                    ),
                    "sha256": (
                        "a17f93ada999a6173346463ce42ca68be8"
                        "646880e495917f75da6f1bbfed5559"
                    ),
                },
                "targets_release": {
                    "path": (
                        "/home/roar/Documents/perception-ws/install/"
                        "small_gicp/lib/cmake/small_gicp/"
                        "small_gicp-targets-release.cmake"
                    ),
                    "sha256": (
                        "6368d57e405fd4154b0078d7a4de31d36"
                        "18acc87fbb93206a0697175a2149941"
                    ),
                },
                "targets_relwithdebinfo": {
                    "path": (
                        "/home/roar/Documents/perception-ws/install/"
                        "small_gicp/lib/cmake/small_gicp/"
                        "small_gicp-targets-relwithdebinfo.cmake"
                    ),
                    "sha256": (
                        "9e851b4a5c485bbe014e8d80c64b831dff"
                        "a0157c81313bd4e6988bbe37df3893"
                    ),
                },
            },
            "installed_headers": {
                "path": (
                    "/home/roar/Documents/perception-ws/install/"
                    "small_gicp/include/small_gicp"
                ),
                "file_count": 50,
                "manifest_sha256": (
                    "f58a69aa55aa1eb30b5f9879cc6c7cf4"
                    "f597a710eb8a95476bdc196ba1c616cd"
                ),
            },
            "source_headers": {
                "path": (
                    "/home/roar/Documents/perception-ws/src/"
                    "localization/small_gicp/include/small_gicp"
                ),
                "file_count": 50,
                "manifest_sha256": (
                    "f58a69aa55aa1eb30b5f9879cc6c7cf4"
                    "f597a710eb8a95476bdc196ba1c616cd"
                ),
            },
            "library": {
                "path": (
                    "/home/roar/Documents/perception-ws/install/"
                    "small_gicp/lib/libsmall_gicp.so"
                ),
                "size_bytes": 174200,
                "sha256": (
                    "d6e1ce909f8dcdcf2cc032d19736f58a8"
                    "55bb26f2506bfec74594478e3683add"
                ),
            },
            "producer": {
                "cmake_cache": (
                    "/home/roar/Documents/perception-ws/build/"
                    "small_gicp/CMakeCache.txt"
                ),
                "source_dir": (
                    "/home/roar/Documents/perception-ws/src/"
                    "localization/small_gicp"
                ),
                "install_prefix": (
                    "/home/roar/Documents/perception-ws/install/small_gicp"
                ),
                "build_type": "Release",
                "openmp": "ON",
            },
        },
        "reuse_contract": (
            "this repository consumes the decoded bag and PointCloud2 "
            "headers; it does not decode PCAP data"
        ),
        "working_tree_policy": (
            "unrelated existing localization changes and the untracked "
            "decode config are preserved; relevant file hashes are audited"
        ),
    },
}
EXTERNAL_REQUIRED_VERIFICATION_NAMES = frozenset(
    {
        "race_common_head",
        "race_common_boundary_publisher_sha256",
        "race_metadata_head",
        "perception_ws_head",
        "extrinsics_urdf_sha256",
        "visual_envelope_mesh_sha256",
        "perception_decoder_sha256",
        "perception_decode_config_sha256",
        "small_gicp_parent_gitlink_head",
        "small_gicp_checkout_head",
        "small_gicp_checkout_clean",
        "small_gicp_consumer_dir",
        "small_gicp_consumer_build_type",
        "small_gicp_consumer_include_dir",
        "small_gicp_consumer_library_path",
        "small_gicp_config_sha256",
        "small_gicp_config_version_sha256",
        "small_gicp_targets_sha256",
        "small_gicp_targets_release_sha256",
        "small_gicp_targets_relwithdebinfo_sha256",
        "small_gicp_installed_header_file_count",
        "small_gicp_installed_headers_manifest_sha256",
        "small_gicp_source_headers_manifest_sha256",
        "small_gicp_source_install_headers_match",
        "small_gicp_library_size_bytes",
        "small_gicp_library_sha256",
        "small_gicp_producer_source_dir",
        "small_gicp_producer_install_prefix",
        "small_gicp_producer_build_type",
        "small_gicp_producer_openmp",
        "visual_mesh_triangle_count",
        "visual_mesh_raw_span_x",
        "visual_mesh_raw_span_z",
        "visual_mesh_derived_planar_width_m",
        "visual_mesh_derived_planar_length_m",
        *(
            f"{artifact_name}_{suffix}"
            for artifact_name in EXTERNAL_PROVENANCE_CONTRACT[
                "data_artifacts"
            ]
            for suffix in ("size_bytes", "sha256")
        ),
    }
)


def load_report(path: Path) -> dict[str, Any]:
    """Read one JSON-object report."""

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON report {path}: {error}") from error
    if not isinstance(report, dict):
        raise ValueError(f"JSON report {path} must contain an object")
    return report


def load_report_snapshot(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse and identify one CLI JSON report from the same byte snapshot."""

    try:
        resolved = path.resolve(strict=True)
        with resolved.open("rb") as stream:
            payload = stream.read()
            status = os.fstat(stream.fileno())
        report = json.loads(payload.decode("utf-8"))
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise ValueError(f"cannot read JSON report {path}: {error}") from error
    if not isinstance(report, dict):
        raise ValueError(f"JSON report {path} must contain an object")
    return report, {
        "path": str(resolved),
        "size_bytes": len(payload),
        "mtime_ns": status.st_mtime_ns,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evidence_file_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    status = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": status.st_size,
        "mtime_ns": status.st_mtime_ns,
        "sha256": sha256(resolved),
    }


def _vehicle_detection_config_evidence(
    repository: Path,
) -> dict[str, Any]:
    config_path = repository / "config/laguna_vehicle_detection.yaml"
    try:
        root = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        parameters = root["laguna_vehicle_detection"]["ros__parameters"]
        estimator = parameters["estimator"]
    except (KeyError, OSError, TypeError, yaml.YAMLError) as error:
        raise ValueError(
            f"cannot read Stage B vehicle-detection config: {error}"
        ) from error
    frozen = {}
    for name in FROZEN_CONFIG_PARAMETER_NAMES:
        if name not in estimator:
            raise ValueError(
                f"vehicle-detection config lacks estimator.{name}"
            )
        frozen[f"estimator.{name}"] = estimator[name]
    return {
        "identity": evidence_file_identity(config_path),
        "config_parameters": frozen,
    }


def _current_vehicle_nms_config_evidence(
    repository: Path,
) -> dict[str, Any]:
    """Read the live online NMS contract from the canonical Stage-B YAML."""

    config_path = repository / "config/laguna_vehicle_detection.yaml"
    try:
        root = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        postprocess = root["laguna_vehicle_detection"]["ros__parameters"][
            "postprocess"
        ]
        enabled = postprocess["oriented_iou_nms_enabled"]
        threshold = postprocess["oriented_iou_threshold"]
        final_enabled = postprocess[
            "final_pose_oriented_iou_nms_enabled"
        ]
    except (KeyError, OSError, TypeError, yaml.YAMLError) as error:
        raise ValueError(
            f"cannot read Stage B online NMS config: {error}"
        ) from error
    return {
        "identity": evidence_file_identity(config_path),
        "oriented_iou_nms_enabled": enabled,
        "oriented_iou_threshold": threshold,
        "final_pose_oriented_iou_nms_enabled": final_enabled,
    }


def _capture_launch_log_evidence(
    capture_report: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    output_bag = capture_report.get("output_bag")
    if not isinstance(output_bag, str) or not output_bag:
        raise ValueError("capture report output_bag must be a path string")
    bag_path = Path(output_bag).resolve(strict=True)
    launch_log = (
        bag_path.parent / f"{bag_path.name}_run_logs" / "launch.log"
    ).resolve(strict=True)
    try:
        first_line = launch_log.open(
            "r", encoding="utf-8"
        ).readline().rstrip("\n")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"cannot read capture launch log: {error}") from error
    match = re.fullmatch(
        (
            r"\[INFO\] \[launch\]: All log files can be found below "
            r".*/(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})"
            r"-(\d{6})-[^/\s]+"
        ),
        first_line,
    )
    if match is None:
        raise ValueError(
            "capture launch log first line has no strict wall-start stamp"
        )
    local_start = datetime.strptime(
        f"{match.group(1)}-{match.group(2)}",
        "%Y-%m-%d-%H-%M-%S-%f",
    ).replace(tzinfo=ZoneInfo("America/Los_Angeles"))
    wall_start_ns = (
        int(local_start.timestamp()) * 1_000_000_000
        + local_start.microsecond * 1_000
    )
    return launch_log, {
        "identity": evidence_file_identity(launch_log),
        "first_line": first_line,
        "wall_start_local": local_start.isoformat(),
        "wall_start_ns": wall_start_ns,
        "timezone": "America/Los_Angeles",
        "evidence_kind": "ros2_launch_log_directory_wall_timestamp",
    }


def _git_head(repository: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_is_ancestor(
    repository: Path, ancestor: str, descendant: str
) -> bool:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "merge-base",
            "--is-ancestor",
            ancestor,
            descendant,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def _gitlink_head(repository: Path, relative_path: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), "ls-tree", "HEAD", relative_path],
        check=True,
        capture_output=True,
        text=True,
    )
    fields = completed.stdout.strip().split()
    if len(fields) < 4 or fields[0] != "160000" or fields[1] != "commit":
        raise ValueError(
            f"{relative_path} is not a gitlink in {repository}"
        )
    return fields[2]


def _git_checkout_clean(repository: Path) -> bool:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return not completed.stdout.strip()


def _cmake_cache_value(path: Path, key: str) -> str:
    prefix = f"{key}:"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            _, value = line.split("=", 1)
            return value
    raise ValueError(f"{key} is missing from {path}")


def _directory_manifest(path: Path) -> dict[str, Any]:
    files = sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    if not files:
        raise ValueError(f"directory manifest is empty: {path}")
    identities = [
        {
            "path": item.relative_to(path).as_posix(),
            "size_bytes": item.stat().st_size,
            "sha256": sha256(item),
        }
        for item in files
    ]
    payload = "".join(
        f"{item['path']}\0{item['size_bytes']}\0{item['sha256']}\n"
        for item in identities
    ).encode("utf-8")
    return {
        "file_count": len(identities),
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "files": identities,
    }


def _binary_stl_geometry(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL file is too short: {path}")
    triangles = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + triangles * 50
    if len(data) != expected_size:
        raise ValueError(
            f"STL size mismatch for {path}: "
            f"expected {expected_size}, observed {len(data)}"
        )
    minima = [math.inf, math.inf, math.inf]
    maxima = [-math.inf, -math.inf, -math.inf]
    for triangle in range(triangles):
        offset = 84 + triangle * 50 + 12
        coordinates = struct.unpack_from("<9f", data, offset)
        for vertex in range(3):
            for axis in range(3):
                value = coordinates[vertex * 3 + axis]
                minima[axis] = min(minima[axis], value)
                maxima[axis] = max(maxima[axis], value)
    return {
        "binary_stl_triangles": triangles,
        "raw_span_x": maxima[0] - minima[0],
        "raw_span_y": maxima[1] - minima[1],
        "raw_span_z": maxima[2] - minima[2],
    }


def audit_external_provenance() -> dict[str, Any]:
    """Verify the exact sibling repositories and source artifacts in use."""

    contract = json.loads(json.dumps(EXTERNAL_PROVENANCE_CONTRACT))
    verification: dict[str, Any] = {}
    race_common = contract["race_common"]
    metadata = contract["race_metadata"]
    perception = contract["perception_ws"]

    for name, entry in (
        ("race_common_head", race_common),
        ("race_metadata_head", metadata),
        ("perception_ws_head", perception),
    ):
        actual = _git_head(Path(entry["repository"]))
        verification[name] = {
            "actual": actual,
            "expected": entry["head"],
            "passed": actual == entry["head"],
        }

    for name, entry in contract["data_artifacts"].items():
        path = Path(entry["path"])
        actual_size = path.stat().st_size
        verification[f"{name}_size_bytes"] = {
            "actual": actual_size,
            "expected": entry["size_bytes"],
            "passed": actual_size == entry["size_bytes"],
        }
        actual_sha256 = sha256(path)
        verification[f"{name}_sha256"] = {
            "actual": actual_sha256,
            "expected": entry["sha256"],
            "passed": actual_sha256 == entry["sha256"],
            "audit": entry["sha256_audit"],
        }

    for name, entry in (
        (
            "race_common_boundary_publisher_sha256",
            race_common["boundary_publisher"],
        ),
        ("extrinsics_urdf_sha256", metadata["extrinsics_urdf"]),
        ("visual_envelope_mesh_sha256", metadata["visual_envelope_mesh"]),
        ("perception_decoder_sha256", perception["decoder"]),
        ("perception_decode_config_sha256", perception["decode_config"]),
    ):
        path = Path(entry["path"])
        actual = sha256(path)
        verification[name] = {
            "actual": actual,
            "expected": entry["sha256"],
            "passed": actual == entry["sha256"],
        }

    small_gicp = perception["small_gicp"]
    source_checkout = Path(small_gicp["source_checkout"])
    small_values = {
        "small_gicp_parent_gitlink_head": (
            _gitlink_head(
                Path(perception["repository"]),
                small_gicp["parent_gitlink_path"],
            ),
            small_gicp["parent_gitlink_head"],
        ),
        "small_gicp_checkout_head": (
            _git_head(source_checkout),
            small_gicp["checkout_head"],
        ),
        "small_gicp_checkout_clean": (
            _git_checkout_clean(source_checkout),
            small_gicp["checkout_clean"],
        ),
    }
    consumer = small_gicp["consumer"]
    consumer_dir = _cmake_cache_value(
        Path(consumer["cmake_cache"]), "small_gicp_DIR"
    )
    flags_text = Path(consumer["flags_file"]).read_text(encoding="utf-8")
    link_text = Path(consumer["link_file"]).read_text(encoding="utf-8")
    small_values.update(
        {
            "small_gicp_consumer_dir": (
                consumer_dir,
                consumer["dir"],
            ),
            "small_gicp_consumer_build_type": (
                _cmake_cache_value(
                    Path(consumer["cmake_cache"]), "CMAKE_BUILD_TYPE"
                ),
                consumer["build_type"],
            ),
            "small_gicp_consumer_include_dir": (
                (
                    consumer["include_dir"]
                    if consumer["include_dir"] in flags_text
                    else None
                ),
                consumer["include_dir"],
            ),
            "small_gicp_consumer_library_path": (
                (
                    consumer["library_path"]
                    if consumer["library_path"] in link_text
                    else None
                ),
                consumer["library_path"],
            ),
        }
    )
    config_verification_names = {
        "config": "small_gicp_config_sha256",
        "config_version": "small_gicp_config_version_sha256",
        "targets": "small_gicp_targets_sha256",
        "targets_release": "small_gicp_targets_release_sha256",
        "targets_relwithdebinfo": (
            "small_gicp_targets_relwithdebinfo_sha256"
        ),
    }
    for config_name, verification_name in config_verification_names.items():
        entry = small_gicp["config_files"][config_name]
        small_values[verification_name] = (
            sha256(Path(entry["path"])),
            entry["sha256"],
        )
    installed_headers = _directory_manifest(
        Path(small_gicp["installed_headers"]["path"])
    )
    source_headers = _directory_manifest(
        Path(small_gicp["source_headers"]["path"])
    )
    small_values.update(
        {
            "small_gicp_installed_header_file_count": (
                installed_headers["file_count"],
                small_gicp["installed_headers"]["file_count"],
            ),
            "small_gicp_installed_headers_manifest_sha256": (
                installed_headers["manifest_sha256"],
                small_gicp["installed_headers"]["manifest_sha256"],
            ),
            "small_gicp_source_headers_manifest_sha256": (
                source_headers["manifest_sha256"],
                small_gicp["source_headers"]["manifest_sha256"],
            ),
            "small_gicp_source_install_headers_match": (
                installed_headers["files"] == source_headers["files"],
                True,
            ),
        }
    )
    library = small_gicp["library"]
    library_path = Path(library["path"])
    small_values.update(
        {
            "small_gicp_library_size_bytes": (
                library_path.stat().st_size,
                library["size_bytes"],
            ),
            "small_gicp_library_sha256": (
                sha256(library_path),
                library["sha256"],
            ),
        }
    )
    producer = small_gicp["producer"]
    producer_cache = Path(producer["cmake_cache"])
    for verification_name, cache_key, expected_key in (
        (
            "small_gicp_producer_source_dir",
            "CMAKE_HOME_DIRECTORY",
            "source_dir",
        ),
        (
            "small_gicp_producer_install_prefix",
            "CMAKE_INSTALL_PREFIX",
            "install_prefix",
        ),
        (
            "small_gicp_producer_build_type",
            "CMAKE_BUILD_TYPE",
            "build_type",
        ),
        (
            "small_gicp_producer_openmp",
            "BUILD_WITH_OPENMP",
            "openmp",
        ),
    ):
        small_values[verification_name] = (
            _cmake_cache_value(producer_cache, cache_key),
            producer[expected_key],
        )
    for name, (actual, expected) in small_values.items():
        verification[name] = {
            "actual": actual,
            "expected": expected,
            "passed": actual == expected,
        }

    mesh = metadata["visual_envelope_mesh"]
    geometry = _binary_stl_geometry(Path(mesh["path"]))
    for name, key, tolerance in (
        ("visual_mesh_triangle_count", "binary_stl_triangles", 0.0),
        ("visual_mesh_raw_span_x", "raw_span_x", 1.0e-5),
        ("visual_mesh_raw_span_z", "raw_span_z", 1.0e-5),
    ):
        actual = geometry[key]
        expected = mesh[key]
        passed = (
            actual == expected
            if tolerance == 0.0
            else abs(actual - expected) <= tolerance
        )
        verification[name] = {
            "actual": actual,
            "expected": expected,
            "tolerance": tolerance,
            "passed": passed,
        }
    scale = mesh["urdf_scale"]
    derived_width = geometry["raw_span_x"] * scale
    derived_length = geometry["raw_span_z"] * scale
    for name, actual, expected in (
        (
            "visual_mesh_derived_planar_width_m",
            derived_width,
            mesh["derived_planar_width_m"],
        ),
        (
            "visual_mesh_derived_planar_length_m",
            derived_length,
            mesh["derived_planar_length_m"],
        ),
    ):
        verification[name] = {
            "actual": actual,
            "expected": expected,
            "tolerance": 1.0e-8,
            "passed": abs(actual - expected) <= 1.0e-8,
        }

    contract["verification"] = verification
    contract["all_verified"] = all(
        item["passed"] and _verification_result_is_consistent(item)
        for item in verification.values()
    )
    return contract


def _verification_result_is_consistent(
    item: Mapping[str, Any],
) -> bool:
    """Reject a pre-audited item whose boolean contradicts its values."""

    actual = item.get("actual")
    expected = item.get("expected")
    tolerance = _finite(item.get("tolerance"))
    if tolerance is not None:
        actual_number = _finite(actual)
        expected_number = _finite(expected)
        return (
            actual_number is not None
            and expected_number is not None
            and abs(actual_number - expected_number) <= tolerance
        )
    return actual == expected


def audit_tested_source(repository: Path) -> dict[str, Any]:
    """Hash every Stage B implementation, configuration, tool, and test."""

    repository_head = _git_head(repository)
    scoped_paths = set(STAGE_B_CORE_PATHS)
    scoped_paths.update(STAGE_B_CPP_TEST_PATHS)
    scoped_paths.update(STAGE_B_PYTHON_TEST_PATHS)
    scoped_paths.update(
        str(path.relative_to(repository))
        for pattern in ("*stage_b*.py",)
        for parent in (repository / "scripts", repository / "test")
        for path in parent.glob(pattern)
    )
    files: list[dict[str, Any]] = []
    for relative in sorted(scoped_paths):
        path = repository / relative
        if not path.is_file():
            raise ValueError(f"tested-source file is missing: {path}")
        file_stat = path.stat()
        files.append(
            {
                "path": relative,
                "size_bytes": file_stat.st_size,
                "mtime_ns": file_stat.st_mtime_ns,
                "sha256": sha256(path),
            }
        )
    manifest_payload = "".join(
        f"{item['path']}\0{item['size_bytes']}\0{item['sha256']}\n"
        for item in files
    ).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_payload).hexdigest()

    return {
        "repository_head": repository_head,
        "scope": (
            "Stage A runtime closure, Stage B core headers/sources, "
            "Stage A-to-B segmentation bridge, configs, launch, "
            "CMake/package, evaluators, audits, runner, and tests"
        ),
        "files": files,
        "file_count": len(files),
        "manifest_sha256": manifest_sha,
    }


def audit_online_target_count_cap(repository: Path) -> dict[str, Any]:
    """Fail closed on an online target/detection-count limiting policy.

    This is intentionally distinct from per-frame evaluation bookkeeping such
    as "at most one id=10 target event".  It checks live configuration keys and
    executable C++ tokens for an online count cap; it does not use the Laguna
    scene's observed vehicle cardinality as an algorithm constraint.
    """

    config_path = repository / "config/laguna_vehicle_detection.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parameters = _mapping(
        _mapping(
            config.get("laguna_vehicle_detection"),
            "laguna_vehicle_detection config root",
        ).get("ros__parameters"),
        "laguna_vehicle_detection.ros__parameters",
    )
    forbidden = re.compile(
        r"(?:^|\.)(?:max(?:imum)?_(?:target|detection)_count|"
        r"(?:target|detection)_count_(?:cap|limit)|"
        r"limit_(?:targets|detections))$",
        re.IGNORECASE,
    )

    parameter_paths: list[str] = []

    def visit(value: Any, prefix: str) -> None:
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if forbidden.search(path):
                parameter_paths.append(path)
            visit(child, path)

    visit(parameters, "")

    source_paths = (
        "include/lidar_detection/vehicle_pose_estimator.hpp",
        "src/vehicle_pose_estimator.cpp",
        "src/vehicle_detection_node.cpp",
    )
    source_matches: list[dict[str, Any]] = []
    token = re.compile(
        r"\b(?:max(?:imum)?_(?:target|detection)_count|"
        r"(?:target|detection)_count_(?:cap|limit)|"
        r"limit_(?:targets|detections))\b",
        re.IGNORECASE,
    )
    for relative in source_paths:
        text = (repository / relative).read_text(encoding="utf-8")
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        text = re.sub(r"//[^\n]*", "", text)
        for match in token.finditer(text):
            source_matches.append(
                {"path": relative, "token": match.group(0)}
            )

    return {
        "policy": "no online target/detection-count cap",
        "scene_cardinality_used_as_algorithm_limit": False,
        "forbidden_parameter_paths": sorted(parameter_paths),
        "forbidden_source_tokens": source_matches,
        "passed": not parameter_paths and not source_matches,
    }


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _result_manifest_layout(
    result_manifest: Mapping[str, Any],
) -> tuple[int, int, int]:
    """Return the explicit, self-consistent result-window layout."""

    semantic_contract = _mapping(
        result_manifest.get("semantic_contract"),
        "result_manifest.semantic_contract",
    )
    expected_frames = _positive_integer(
        semantic_contract.get("expected_frame_count"),
        "result_manifest.semantic_contract.expected_frame_count",
    )
    expected_windows = _positive_integer(
        semantic_contract.get("expected_window_count"),
        "result_manifest.semantic_contract.expected_window_count",
    )
    expected_frames_per_window = _positive_integer(
        semantic_contract.get("expected_frames_per_window"),
        (
            "result_manifest.semantic_contract."
            "expected_frames_per_window"
        ),
    )
    if expected_frames != expected_windows * expected_frames_per_window:
        raise ValueError(
            "result manifest expected layout is inconsistent: "
            "expected_frame_count must equal expected_window_count * "
            "expected_frames_per_window"
        )
    layout = (
        expected_frames,
        expected_windows,
        expected_frames_per_window,
    )
    if layout not in ALLOWED_RESULT_LAYOUTS:
        raise ValueError(
            "result manifest layout is not allowlisted: "
            f"{layout}; allowed={sorted(ALLOWED_RESULT_LAYOUTS)}"
        )
    return layout


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def wilson_95(successes: int, total: int) -> list[float | None]:
    """Compute a two-sided Wilson 95% binomial interval."""

    if total <= 0:
        return [None, None]
    if successes < 0 or successes > total:
        raise ValueError("Wilson successes must be in [0,total]")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (
        proportion + z * z / (2.0 * total)
    ) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [center - half_width, center + half_width]


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    finite = [value for value in values if math.isfinite(value)]
    return {
        "n": len(finite),
        "minimum": min(finite) if finite else None,
        "maximum": max(finite) if finite else None,
        "mean": statistics.fmean(finite) if finite else None,
        "median": _percentile(finite, 0.5),
        "p95": _percentile(finite, 0.95),
        "absolute_p95": _percentile(
            [abs(value) for value in finite], 0.95
        ),
    }


def _frames_by_stamp(
    report: Mapping[str, Any], report_name: str
) -> dict[int, Mapping[str, Any]]:
    frames = _sequence(report.get("frames"), f"{report_name}.frames")
    indexed: dict[int, Mapping[str, Any]] = {}
    for index, raw_frame in enumerate(frames):
        frame = _mapping(raw_frame, f"{report_name}.frames[{index}]")
        stamp = frame.get("stamp_ns")
        if not isinstance(stamp, int):
            raise ValueError(
                f"{report_name}.frames[{index}].stamp_ns must be an integer"
            )
        if stamp in indexed:
            raise ValueError(
                f"{report_name}.frames contains duplicate stamp {stamp}"
            )
        indexed[stamp] = frame
    return indexed


def _matched(frame: Mapping[str, Any]) -> bool:
    association = frame.get("association")
    if association is None:
        return False
    association_map = _mapping(association, "evaluation frame association")
    matched = association_map.get("matched")
    if not isinstance(matched, bool):
        raise ValueError("evaluation frame association.matched must be boolean")
    return matched


def _stratum(
    records: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    threshold: int,
) -> dict[str, Any]:
    observable = [
        (evaluation, raw)
        for evaluation, raw in records
        if int(raw["raw_roi_points"]) >= threshold
    ]
    below = [
        (evaluation, raw)
        for evaluation, raw in records
        if int(raw["raw_roi_points"]) < threshold
    ]

    def summarize(
        entries: Sequence[
            tuple[Mapping[str, Any], Mapping[str, Any]]
        ],
    ) -> dict[str, Any]:
        matched = sum(_matched(evaluation) for evaluation, _ in entries)
        total = len(entries)
        return {
            "eligible": total,
            "matched": matched,
            "missed": total - matched,
            "recall": matched / total if total else None,
            "wilson_95": wilson_95(matched, total),
        }

    bins: dict[str, dict[str, Any]] = {}
    bin_names = sorted(
        {
            str(raw.get("target", {}).get("signed_x_bin_m"))
            for _, raw in observable
            if isinstance(raw.get("target"), dict)
            and raw["target"].get("signed_x_bin_m") is not None
        }
    )
    for name in bin_names:
        entries = [
            (evaluation, raw)
            for evaluation, raw in observable
            if raw.get("target", {}).get("signed_x_bin_m") == name
        ]
        bins[name] = summarize(entries)

    return {
        "minimum_raw_roi_points": threshold,
        "analysis_stratum_only": True,
        "acceptance_gated": False,
        "figure_11_primary": False,
        "classifier_minimum_return_gate": False,
        "observable": summarize(observable),
        "below_threshold": summarize(below),
        "signed_x_bins_m": bins,
    }


def build_observable_cross_tab(
    evaluation: Mapping[str, Any],
    raw_observability: Mapping[str, Any],
) -> dict[str, Any]:
    """Join fresh-result detections and raw observability by header stamp."""

    method = _mapping(
        raw_observability.get("methodology_alignment"),
        "raw_observability.methodology_alignment",
    )
    if method.get("figure_11_primary_denominator") != "S_ref":
        raise ValueError("raw report must declare Figure 11 denominator S_ref")
    association = _mapping(
        evaluation.get("association"), "evaluation.association"
    )
    if association.get("denominator") != "S_ref":
        raise ValueError(
            "evaluation association denominator must remain S_ref"
        )

    evaluation_frames = _frames_by_stamp(evaluation, "evaluation")
    raw_frames = _frames_by_stamp(raw_observability, "raw_observability")
    if set(evaluation_frames) != set(raw_frames):
        missing_raw = sorted(set(evaluation_frames) - set(raw_frames))
        missing_evaluation = sorted(
            set(raw_frames) - set(evaluation_frames)
        )
        raise ValueError(
            "evaluation/raw frame stamps differ: "
            f"missing_raw={missing_raw[:3]}, "
            f"missing_evaluation={missing_evaluation[:3]}"
        )

    records: list[
        tuple[Mapping[str, Any], Mapping[str, Any]]
    ] = []
    for stamp in sorted(evaluation_frames):
        evaluation_frame = evaluation_frames[stamp]
        raw_frame = raw_frames[stamp]
        raw_is_reference = raw_frame.get("S_ref")
        evaluation_is_reference = evaluation_frame.get(
            "reference_resolved"
        )
        if raw_is_reference != evaluation_is_reference:
            raise ValueError(
                f"S_ref disagreement at stamp {stamp}: "
                f"raw={raw_is_reference}, "
                f"evaluation={evaluation_is_reference}"
            )
        if raw_is_reference is True:
            points = raw_frame.get("raw_roi_points")
            if not isinstance(points, int) or points < 0:
                raise ValueError(
                    f"S_ref frame {stamp} has invalid raw_roi_points"
                )
            if raw_frame.get("S_decoded_complete") is not True:
                raise ValueError(
                    f"S_ref frame {stamp} lacks complete decoded clouds"
                )
            records.append((evaluation_frame, raw_frame))

    primary_matched = sum(_matched(evaluation_frame) for evaluation_frame, _ in records)
    primary_total = len(records)
    aggregate = _mapping(
        raw_observability.get("aggregate"),
        "raw_observability.aggregate",
    )
    if aggregate.get("S_ref") != primary_total:
        raise ValueError(
            "raw aggregate S_ref does not match joined frame count"
        )
    if (
        "eligible" in association
        and association.get("eligible") != primary_total
    ):
        raise ValueError(
            "evaluation association eligible does not match S_ref"
        )
    if association.get("matched") != primary_matched:
        raise ValueError(
            "evaluation association matched does not match joined frames"
        )

    strata = {
        str(threshold): _stratum(records, threshold)
        for threshold in RAW_RETURN_THRESHOLDS
    }
    threshold_one = strata["1"]["observable"]
    if aggregate.get("S_raw") != threshold_one["eligible"]:
        raise ValueError(
            "raw aggregate S_raw does not match >=1 ROI-point stratum"
        )

    return {
        "figure_11_primary": {
            "denominator": "S_ref",
            "eligible": primary_total,
            "matched": primary_matched,
            "missed": primary_total - primary_matched,
            "recall": (
                primary_matched / primary_total
                if primary_total
                else None
            ),
            "wilson_95": wilson_95(primary_matched, primary_total),
        },
        "raw_return_capability_diagnostics": {
            "acceptance_gated": False,
            "may_replace_figure_11_denominator": False,
            "online_classifier_uses_return_threshold": False,
            "raw_roi_is_semantic_ground_truth": False,
            "strata": strata,
        },
    }


def build_motion_distortion_advisory(
    evaluation: Mapping[str, Any],
    motion_distortion: Mapping[str, Any],
) -> dict[str, Any]:
    """Join motion evidence to pose errors without changing any gate."""

    evaluation_frames = _frames_by_stamp(evaluation, "evaluation")
    motion_frames = _frames_by_stamp(
        motion_distortion, "motion_distortion"
    )
    if set(evaluation_frames) != set(motion_frames):
        raise ValueError(
            "evaluation/motion-distortion frame stamps differ"
        )

    resolved: list[tuple[float, Mapping[str, Any]]] = []
    for stamp in sorted(motion_frames):
        motion_frame = motion_frames[stamp]
        evaluation_frame = evaluation_frames[stamp]
        evaluation_is_ref = (
            evaluation_frame.get("reference_resolved") is True
        )
        if not evaluation_is_ref:
            continue
        if (
            motion_frame.get("S_ref") is not True
            or motion_frame.get("reference_resolved") is not True
            or motion_frame.get("motion_distribution_member") is not True
        ):
            raise ValueError(
                "evaluator S_ref is missing bound motion evidence: "
                f"{stamp}"
            )
        measurements = _mapping(
            motion_frame.get("measurements"),
            f"motion frame {stamp} measurements",
        )
        residual = _mapping(
            measurements.get(
                "deskewed_ego_frame_uncompensated_target_motion_"
                "residual_m"
            ),
            f"motion frame {stamp} target-motion residual",
        )
        if (
            residual.get("status")
            != "POST_EGO_DESKEW_UNCOMPENSATED_TARGET_MOTION_RESIDUAL"
        ):
            raise ValueError(
                f"motion frame {stamp} residual is not post-EGO-deskew"
            )
        numeric = _finite(residual.get("magnitude"))
        if numeric is None or numeric < 0.0:
            raise ValueError(
                f"motion frame {stamp} has invalid target-motion residual"
            )
        resolved.append((numeric, evaluation_frame))

    def summarize(
        entries: Sequence[tuple[float, Mapping[str, Any]]]
    ) -> dict[str, Any]:
        matched_associations: list[Mapping[str, Any]] = []
        for _, frame in entries:
            association = frame.get("association")
            if association is not None and _matched(frame):
                matched_associations.append(
                    _mapping(association, "matched association")
                )

        def axis(name: str) -> dict[str, Any]:
            values = [
                float(association[name])
                for association in matched_associations
                if _finite(association.get(name)) is not None
            ]
            return _distribution(values)

        matched_count = len(matched_associations)
        return {
            "motion_resolved_frames": len(entries),
            "matched_pose_frames": matched_count,
            "matched_fraction": (
                matched_count / len(entries) if entries else None
            ),
            "target_motion_residual_m": _distribution(
                [residual for residual, _ in entries]
            ),
            "figure_12_signed_axis_errors_m": {
                "x_rel": axis("error_x_m"),
                "y_rel": axis("error_y_m"),
                "x_map": axis("map_error_x_m"),
                "y_map": axis("map_error_y_m"),
            },
            "radial_position_error_m": {
                "status": (
                    "PROJECT_DIAGNOSTIC_NOT_A_FIGURE_12_QUANTITY"
                ),
                "base_link": axis("position_error_m"),
                "map": axis("map_position_error_m"),
            },
        }

    cumulative = {
        str(threshold): summarize(
            [
                entry
                for entry in resolved
                if entry[0] <= threshold
            ]
        )
        for threshold in (0.25, 0.5, 1.0)
    }
    disjoint = {
        "<=0.25": summarize(
            [entry for entry in resolved if entry[0] <= 0.25]
        ),
        "(0.25,0.5]": summarize(
            [
                entry
                for entry in resolved
                if 0.25 < entry[0] <= 0.5
            ]
        ),
        "(0.5,1.0]": summarize(
            [
                entry
                for entry in resolved
                if 0.5 < entry[0] <= 1.0
            ]
        ),
        ">1.0": summarize(
            [entry for entry in resolved if entry[0] > 1.0]
        ),
    }
    return {
        "status": "ADVISORY_ONLY",
        "acceptance_gated": False,
        "figure_11_primary": False,
        "may_filter_figure_11_denominator": False,
        "online_gate": False,
        "purpose": (
            "explain how uncompensated target motion left after EGO-only "
            "deskew relates to Figure 12 signed-axis errors on Laguna"
        ),
        "deskew_scope": "ego_motion_only",
        "target_motion_compensated": False,
        "reference_resolved_frames": len(resolved),
        "cumulative_maximum_target_motion_residual_m": cumulative,
        "disjoint_target_motion_residual_bins_m": disjoint,
    }


def _check(
    checks: dict[str, dict[str, Any]],
    name: str,
    actual: Any,
    expected: Any,
) -> None:
    checks[name] = {
        "actual": actual,
        "operator": "==",
        "threshold": expected,
        "passed": actual == expected,
    }


def _at_least(
    checks: dict[str, dict[str, Any]],
    name: str,
    actual: Any,
    threshold: float,
) -> None:
    numeric = _finite(actual)
    checks[name] = {
        "actual": actual,
        "operator": ">=",
        "threshold": threshold,
        "passed": numeric is not None and numeric >= threshold,
    }


def _at_most(
    checks: dict[str, dict[str, Any]],
    name: str,
    actual: Any,
    threshold: float,
) -> None:
    numeric = _finite(actual)
    checks[name] = {
        "actual": actual,
        "operator": "<=",
        "threshold": threshold,
        "passed": numeric is not None and numeric <= threshold,
    }


def _evidence_checks(
    evaluation: Mapping[str, Any],
    raw_observability: Mapping[str, Any],
    false_positive_proxy: Mapping[str, Any],
    dimension_sensitivity: Mapping[str, Any],
    wire_audit: Mapping[str, Any],
    motion_distortion: Mapping[str, Any],
    replay_time: Mapping[str, Any],
    track_reference: Mapping[str, Any],
    test_evidence: Mapping[str, Any],
    cross_tab: Mapping[str, Any],
    external_provenance: Mapping[str, Any],
    tested_source: Mapping[str, Any],
    result_manifest: Mapping[str, Any],
    stage_a_acceptance: Mapping[str, Any],
    capture_report: Mapping[str, Any],
    center_calibration: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    _check(
        checks,
        "result_manifest_schema",
        result_manifest.get("schema_version"),
        1,
    )
    _check(
        checks,
        "result_manifest_artifact_kind",
        result_manifest.get("artifact_kind"),
        "stage_b_canonical_result_manifest",
    )
    _check(
        checks,
        "result_manifest_accepted",
        result_manifest.get("accepted"),
        True,
    )
    _check(
        checks,
        "result_manifest_failures",
        result_manifest.get("failures"),
        [],
    )
    _check(
        checks,
        "result_manifest_matches_live_result_bag",
        result_manifest.get("_live_recomputed_match"),
        True,
    )
    _check(
        checks,
        "result_manifest_requested_bag_path",
        result_manifest.get("result_bag", {}).get("path"),
        result_manifest.get("_requested_result_bag_path"),
    )
    semantic_contract = _mapping(
        result_manifest.get("semantic_contract"),
        "result_manifest.semantic_contract",
    )
    (
        expected_frames,
        expected_windows,
        expected_frames_per_window,
    ) = _result_manifest_layout(result_manifest)
    _check(
        checks,
        "result_manifest_expected_frame_count",
        semantic_contract.get("expected_frame_count"),
        expected_frames,
    )
    _check(
        checks,
        "result_manifest_expected_window_count",
        semantic_contract.get("expected_window_count"),
        expected_windows,
    )
    _check(
        checks,
        "result_manifest_expected_frames_per_window",
        semantic_contract.get("expected_frames_per_window"),
        expected_frames_per_window,
    )
    _check(
        checks,
        "result_manifest_frame_count",
        semantic_contract.get("frame_count"),
        expected_frames,
    )
    _check(
        checks,
        "result_manifest_window_count",
        len(
            _sequence(
                semantic_contract.get("windows"),
                "result_manifest.semantic_contract.windows",
            )
        ),
        expected_windows,
    )
    _check(
        checks,
        "result_manifest_window_frame_counts",
        [
            item.get("frame_count")
            for item in semantic_contract.get("windows", [])
            if isinstance(item, dict)
        ],
        [expected_frames_per_window] * expected_windows,
    )
    topic_counts = _mapping(
        semantic_contract.get("topic_counts"),
        "result_manifest.semantic_contract.topic_counts",
    )
    _check(
        checks,
        "result_manifest_nine_topic_counts",
        sorted(topic_counts.values()),
        [expected_frames] * 9,
    )
    stamp_digests = _mapping(
        semantic_contract.get("topic_semantic_stamp_sha256"),
        (
            "result_manifest.semantic_contract."
            "topic_semantic_stamp_sha256"
        ),
    )
    shared_stamp_digest = semantic_contract.get(
        "semantic_stamp_sha256"
    )
    _check(
        checks,
        "result_manifest_nine_topic_stamp_binding",
        sorted(stamp_digests.values()),
        [shared_stamp_digest] * 9,
    )

    layout = (
        expected_frames,
        expected_windows,
        expected_frames_per_window,
    )
    sealed_layout = layout == SEALED_RESULT_LAYOUT
    _check(
        checks,
        "result_manifest_layout_allowlisted",
        layout in ALLOWED_RESULT_LAYOUTS,
        True,
    )
    _check(
        checks,
        "capture_report_schema",
        capture_report.get("schema_version"),
        1,
    )
    _check(
        checks,
        "capture_report_artifact_kind",
        capture_report.get("artifact_kind"),
        "stage_b_window_replay_capture_report",
    )
    _check(
        checks,
        "capture_report_accepted",
        capture_report.get("accepted"),
        True,
    )
    _check(
        checks,
        "capture_report_completed",
        capture_report.get("capture_completed"),
        True,
    )
    _check(
        checks,
        "capture_report_execution_status",
        capture_report.get("execution_status"),
        "CAPTURE_COMPLETE",
    )
    capture_windows = _sequence(
        capture_report.get("windows"), "capture_report.windows"
    )
    capture_offsets = [
        window.get("decoded_offset_s")
        for window in capture_windows
        if isinstance(window, dict)
    ]
    _check(
        checks,
        "capture_report_window_count",
        len(capture_windows),
        expected_windows,
    )
    _check(
        checks,
        "capture_report_window_durations",
        [
            window.get("duration_s")
            for window in capture_windows
            if isinstance(window, dict)
        ],
        [12.0] * expected_windows,
    )
    _check(
        checks,
        "sealed_capture_exact_offsets",
        (
            capture_offsets == list(SEALED_DECODED_OFFSETS_S)
            if sealed_layout
            else True
        ),
        True,
    )
    _check(
        checks,
        "sealed_capture_exact_layout",
        layout if sealed_layout else LEGACY_RESULT_LAYOUT,
        SEALED_RESULT_LAYOUT if sealed_layout else LEGACY_RESULT_LAYOUT,
    )
    result_bag = _mapping(
        result_manifest.get("result_bag"),
        "result_manifest.result_bag",
    )
    _check(
        checks,
        "capture_report_result_bag_path",
        str(Path(str(capture_report.get("output_bag", ""))).resolve()),
        result_bag.get("path"),
    )
    capture_topic_counts = _mapping(
        capture_report.get("topic_counts"), "capture_report.topic_counts"
    )
    _check(
        checks,
        "capture_report_manifest_topic_counts",
        {
            topic: capture_topic_counts.get(topic)
            for topic in sorted(topic_counts)
        },
        {topic: topic_counts[topic] for topic in sorted(topic_counts)},
    )

    tested_source_entries = _sequence(
        tested_source.get("files"), "tested_source.files"
    )
    tested_source_hashes = {
        item.get("path"): item.get("sha256")
        for item in tested_source_entries
        if isinstance(item, dict)
    }
    capture_runtime = _mapping(
        capture_report.get("runtime_binding"),
        "capture_report.runtime_binding",
    )
    stage_a_config = _mapping(
        capture_runtime.get("segmentation_config"),
        "capture_report.runtime_binding.segmentation_config",
    )
    stage_b_config = _mapping(
        capture_runtime.get("vehicle_detection_config"),
        "capture_report.runtime_binding.vehicle_detection_config",
    )
    _check(
        checks,
        "capture_stage_a_config_matches_tested_source",
        stage_a_config.get("sha256"),
        tested_source_hashes.get("config/laguna_segmentation.yaml"),
    )
    _check(
        checks,
        "capture_stage_a_config_matches_acceptance",
        stage_a_config.get("sha256"),
        stage_a_acceptance.get("artifact_sha256", {}).get(
            "laguna_segmentation_config"
        ),
    )
    _check(
        checks,
        "capture_stage_b_config_matches_tested_source",
        stage_b_config.get("sha256"),
        tested_source_hashes.get("config/laguna_vehicle_detection.yaml"),
    )

    _check(
        checks,
        "center_calibration_schema",
        center_calibration.get("schema_version"),
        1,
    )
    _check(
        checks,
        "center_calibration_artifact_kind",
        center_calibration.get("artifact_kind"),
        "stage_b_center_calibration_development_cv",
    )
    calibration_inputs = _mapping(
        center_calibration.get("inputs"), "center_calibration.inputs"
    )
    _check(
        checks,
        "center_calibration_development_whitelist",
        calibration_inputs.get("development_whitelist_verified"),
        True,
    )
    calibration_scenarios = _mapping(
        calibration_inputs.get("scenarios"),
        "center_calibration.inputs.scenarios",
    )
    _check(
        checks,
        "center_calibration_scenarios",
        sorted(calibration_scenarios),
        ["formal", "fresh"],
    )
    for scenario_name in ("formal", "fresh"):
        scenario = _mapping(
            calibration_scenarios.get(scenario_name),
            f"center_calibration.inputs.scenarios.{scenario_name}",
        )
        _check(
            checks,
            f"center_calibration_{scenario_name}_whitelist",
            scenario.get("development_whitelist_verified"),
            True,
        )
        _check(
            checks,
            f"center_calibration_{scenario_name}_post_nms",
            scenario.get("pre_nms_input"),
            False,
        )

    calibration_method = _mapping(
        center_calibration.get("method"), "center_calibration.method"
    )
    truth_policy = _mapping(
        calibration_method.get("ground_truth_policy"),
        "center_calibration.method.ground_truth_policy",
    )
    _check(
        checks,
        "center_calibration_sealed_offsets_unread",
        truth_policy.get("sealed_offsets_read"),
        [],
    )
    _check(
        checks,
        "center_calibration_did_not_read_raw_or_decoded_bag",
        truth_policy.get("raw_or_decoded_bag_read"),
        False,
    )

    fold_definition = _mapping(
        center_calibration.get("fold_definition"),
        "center_calibration.fold_definition",
    )
    ordered_window_keys = list(DEVELOPMENT_WINDOW_KEYS)
    _check(
        checks,
        "center_calibration_whole_window_strategy",
        (
            fold_definition.get("strategy"),
            fold_definition.get("whole_window_only"),
        ),
        ("leave_one_contiguous_window_out", True),
    )
    _check(
        checks,
        "center_calibration_ordered_window_keys",
        fold_definition.get("ordered_window_keys"),
        ordered_window_keys,
    )
    calibration_windows = _sequence(
        fold_definition.get("windows"),
        "center_calibration.fold_definition.windows",
    )
    _check(
        checks,
        "center_calibration_development_window_count",
        len(calibration_windows),
        13,
    )
    _check(
        checks,
        "center_calibration_window_keys",
        [
            window.get("key")
            for window in calibration_windows
            if isinstance(window, dict)
        ],
        ordered_window_keys,
    )
    _check(
        checks,
        "center_calibration_window_frame_counts",
        [
            window.get("all_frames")
            for window in calibration_windows
            if isinstance(window, dict)
        ],
        [120] * 13,
    )
    leave_one_window_out = _mapping(
        center_calibration.get("leave_one_window_out"),
        "center_calibration.leave_one_window_out",
    )
    oof_folds = _sequence(
        leave_one_window_out.get("folds"),
        "center_calibration.leave_one_window_out.folds",
    )
    _check(
        checks,
        "center_calibration_oof_fold_count",
        len(oof_folds),
        13,
    )
    fold_contracts = []
    for raw_fold in oof_folds:
        if not isinstance(raw_fold, dict):
            fold_contracts.append(False)
            continue
        held_out = raw_fold.get("held_out_window")
        held_out_key = (
            held_out.get("key") if isinstance(held_out, dict) else None
        )
        training_keys = raw_fold.get("training_window_keys")
        fold_contracts.append(
            held_out_key in ordered_window_keys
            and isinstance(training_keys, list)
            and training_keys
            == [
                key
                for key in ordered_window_keys
                if key != held_out_key
            ]
        )
    _check(
        checks,
        "center_calibration_oof_whole_window_partitions",
        fold_contracts,
        [True] * 13,
    )

    live_config = _mapping(
        center_calibration.get("_live_vehicle_detection_config"),
        "center_calibration._live_vehicle_detection_config",
    )
    live_config_identity = _mapping(
        live_config.get("identity"),
        "center_calibration._live_vehicle_detection_config.identity",
    )
    live_config_parameters = _mapping(
        live_config.get("config_parameters"),
        (
            "center_calibration._live_vehicle_detection_config."
            "config_parameters"
        ),
    )
    _check(
        checks,
        "capture_stage_b_config_matches_live_yaml",
        stage_b_config.get("sha256"),
        live_config_identity.get("sha256"),
    )
    frozen_model = _mapping(
        center_calibration.get("frozen_model"),
        "center_calibration.frozen_model",
    )
    frozen_config_parameters = _mapping(
        frozen_model.get("config_parameters"),
        "center_calibration.frozen_model.config_parameters",
    )
    _check(
        checks,
        "center_calibration_frozen_config_matches_live_yaml",
        frozen_config_parameters,
        live_config_parameters,
    )
    model = _mapping(
        frozen_model.get("model"), "center_calibration.frozen_model.model"
    )
    radial = _mapping(
        model.get("radial_detector_minus_reference_m"),
        "center_calibration.frozen_model.model.radial",
    )
    tangential = _mapping(
        model.get("tangential_detector_minus_reference_m"),
        "center_calibration.frozen_model.model.tangential",
    )
    range_domain = _mapping(
        model.get("range_domain_m"),
        "center_calibration.frozen_model.model.range_domain_m",
    )
    _check(
        checks,
        "center_calibration_model_coefficients_match_live_yaml",
        {
            "estimator.center_bias_min_range_m": range_domain.get(
                "minimum"
            ),
            "estimator.center_bias_max_range_m": range_domain.get(
                "maximum"
            ),
            "estimator.radial_bias_intercept_m": radial.get("intercept"),
            "estimator.radial_bias_slope": radial.get("slope_per_m"),
            "estimator.tangential_bias_intercept_m": tangential.get(
                "intercept"
            ),
            "estimator.tangential_bias_slope": tangential.get(
                "slope_per_m"
            ),
        },
        {
            key: live_config_parameters.get(key)
            for key in (
                "estimator.center_bias_min_range_m",
                "estimator.center_bias_max_range_m",
                "estimator.radial_bias_intercept_m",
                "estimator.radial_bias_slope",
                "estimator.tangential_bias_intercept_m",
                "estimator.tangential_bias_slope",
            )
        },
    )

    capture_identity = _mapping(
        capture_report.get("_file_identity"),
        "capture_report._file_identity",
    )
    calibration_identity = _mapping(
        center_calibration.get("_file_identity"),
        "center_calibration._file_identity",
    )
    launch_log = _mapping(
        capture_report.get("_launch_log_evidence"),
        "capture_report._launch_log_evidence",
    )
    launch_identity = _mapping(
        launch_log.get("identity"),
        "capture_report._launch_log_evidence.identity",
    )
    expected_launch_log = (
        Path(str(capture_report.get("output_bag", ""))).resolve().parent
        / (
            f"{Path(str(capture_report.get('output_bag', ''))).name}"
            "_run_logs"
        )
        / "launch.log"
    )
    _check(
        checks,
        "capture_launch_log_path",
        launch_identity.get("path"),
        str(expected_launch_log),
    )
    for name, identity in (
        ("capture_report", capture_identity),
        ("center_calibration", calibration_identity),
        ("capture_launch_log", launch_identity),
        ("vehicle_detection_config", live_config_identity),
    ):
        _check(
            checks,
            f"{name}_file_identity_complete",
            (
                isinstance(identity.get("mtime_ns"), int)
                and not isinstance(identity.get("mtime_ns"), bool)
                and identity.get("mtime_ns", 0) > 0
                and isinstance(identity.get("size_bytes"), int)
                and identity.get("size_bytes", 0) > 0
                and len(str(identity.get("sha256", ""))) == 64
                and Path(str(identity.get("path", ""))).is_absolute()
            ),
            True,
        )
    chronology_values = (
        live_config_identity.get("mtime_ns"),
        calibration_identity.get("mtime_ns"),
        launch_log.get("wall_start_ns"),
        launch_identity.get("mtime_ns"),
        capture_identity.get("mtime_ns"),
    )
    chronology_valid = (
        all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in chronology_values
        )
        and chronology_values[0] < chronology_values[1]
        and chronology_values[1] < chronology_values[2]
        and chronology_values[2] <= chronology_values[3]
        and chronology_values[3] <= chronology_values[4]
    )
    _check(
        checks,
        "sealed_calibration_frozen_before_capture",
        chronology_valid if sealed_layout else True,
        True,
    )
    _check(
        checks,
        "sealed_chronology_evidence_kind",
        (
            launch_log.get("evidence_kind")
            if sealed_layout
            else "legacy_not_applicable"
        ),
        (
            "ros2_launch_log_directory_wall_timestamp"
            if sealed_layout
            else "legacy_not_applicable"
        ),
    )

    canonical_binding = _mapping(
        result_manifest.get("result_binding"),
        "result_manifest.result_binding",
    )
    for report_name, report in (
        ("evaluation", evaluation),
        ("raw_observability", raw_observability),
        ("false_positive_proxy", false_positive_proxy),
        ("dimension_sensitivity", dimension_sensitivity),
        ("wire_audit", wire_audit),
        ("motion_distortion", motion_distortion),
    ):
        raw_binding = report.get("result_binding")
        binding = raw_binding if isinstance(raw_binding, dict) else {}
        _check(
            checks,
            f"{report_name}_result_aggregate_binding",
            binding.get("aggregate_sha256"),
            canonical_binding.get("aggregate_sha256"),
        )
        _check(
            checks,
            f"{report_name}_semantic_stamp_binding",
            binding.get("semantic_stamp_sha256"),
            canonical_binding.get("semantic_stamp_sha256"),
        )

    _check(
        checks,
        "stage_a_acceptance_schema",
        stage_a_acceptance.get("schema_version"),
        2,
    )
    _check(
        checks,
        "stage_a_acceptance_stage",
        stage_a_acceptance.get("stage"),
        "A - Point Cloud Segmentation",
    )
    _check(
        checks,
        "stage_a_acceptance_accepted",
        stage_a_acceptance.get("accepted"),
        True,
    )
    _check(
        checks,
        "stage_a_acceptance_failures",
        stage_a_acceptance.get("failures"),
        [],
    )
    _check(
        checks,
        "stage_a_required_commit",
        stage_a_acceptance.get("_required_commit"),
        REQUIRED_STAGE_A_COMMIT,
    )
    _check(
        checks,
        "stage_a_commit_is_ancestor",
        stage_a_acceptance.get("_required_commit_is_ancestor"),
        True,
    )
    _check(
        checks,
        "tested_source_matches_live_files",
        tested_source.get("_live_recomputed_match"),
        True,
    )
    _check(checks, "evaluation_schema", evaluation.get("schema_version"), 2)
    _check(
        checks,
        "raw_observability_schema",
        raw_observability.get("schema_version"),
        1,
    )
    _check(
        checks,
        "false_positive_proxy_schema",
        false_positive_proxy.get("schema_version"),
        2,
    )
    _check(
        checks,
        "false_positive_proxy_artifact_kind",
        false_positive_proxy.get("artifact_kind"),
        "stage_b_false_positive_proxy_audit",
    )
    _check(
        checks,
        "false_positive_proxy_accepted",
        false_positive_proxy.get("accepted"),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_failures",
        false_positive_proxy.get("failures"),
        [],
    )
    _check(
        checks,
        "false_positive_proxy_verdict_scope",
        false_positive_proxy.get("verdict_scope"),
        "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
    )
    proxy_configuration = _mapping(
        false_positive_proxy.get("configuration"),
        "false_positive_proxy.configuration",
    )
    _check(
        checks,
        "false_positive_proxy_open_world_mode",
        proxy_configuration.get(
            "assume_single_opponent_no_other_on_track_obstacle"
        ),
        False,
    )
    _check(
        checks,
        "false_positive_proxy_known_untracked_vehicle_declared",
        proxy_configuration.get(
            "known_untracked_observation_vehicle_present"
        ),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_outside_target_unresolved",
        proxy_configuration.get("outside_id10_classification"),
        "unresolved",
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_reason",
        proxy_configuration.get("unresolved_reason"),
        "known_untracked_observation_vehicle_present",
    )
    _check(
        checks,
        "false_positive_proxy_does_not_authorize_commit",
        false_positive_proxy.get("does_not_authorize_stage_b_commit"),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_does_not_establish_section_v",
        false_positive_proxy.get(
            "does_not_establish_section_v_reproduction"
        ),
        True,
    )
    _check(
        checks,
        "dimension_sensitivity_schema",
        dimension_sensitivity.get("schema_version"),
        1,
    )
    _check(
        checks,
        "wire_audit_schema",
        wire_audit.get("schema_version"),
        1,
    )
    _check(
        checks,
        "wire_audit_accepted",
        wire_audit.get("accepted"),
        True,
    )
    _check(
        checks,
        "wire_audit_failures",
        wire_audit.get("failures"),
        [],
    )
    _check(
        checks,
        "motion_distortion_schema",
        motion_distortion.get("schema_version"),
        1,
    )
    _check(
        checks,
        "replay_time_schema",
        replay_time.get("schema_version"),
        1,
    )
    _check(
        checks,
        "replay_time_artifact_kind",
        replay_time.get("artifact_kind"),
        "stage_b_replay_time_audit",
    )
    _check(
        checks,
        "replay_time_accepted",
        replay_time.get("accepted"),
        True,
    )
    _check(
        checks,
        "replay_time_failures",
        replay_time.get("failures"),
        [],
    )
    _check(
        checks,
        "track_reference_schema",
        track_reference.get("schema_version"),
        1,
    )
    _check(
        checks,
        "track_reference_artifact_kind",
        track_reference.get("artifact_kind"),
        "stage_b_track_reference_audit",
    )
    _check(
        checks,
        "track_reference_accepted",
        track_reference.get("accepted"),
        True,
    )
    _check(
        checks,
        "track_reference_failures",
        track_reference.get("failures"),
        [],
    )
    _check(
        checks,
        "test_evidence_schema",
        test_evidence.get("schema_version"),
        1,
    )
    _check(
        checks,
        "test_evidence_artifact_kind",
        test_evidence.get("artifact_kind"),
        "stage_b_test_evidence",
    )
    _check(
        checks,
        "test_evidence_accepted",
        test_evidence.get("accepted"),
        True,
    )
    _check(
        checks,
        "test_evidence_failures",
        test_evidence.get("failures"),
        [],
    )
    _check(
        checks,
        "motion_distortion_artifact",
        motion_distortion.get("artifact"),
        "stage_b_motion_distortion_evidence",
    )
    _check(
        checks,
        "motion_distortion_is_planar",
        motion_distortion.get("planar_only"),
        True,
    )
    _check(
        checks,
        "motion_distortion_is_not_acceptance_gate",
        motion_distortion.get("acceptance_gated"),
        False,
    )
    _check(
        checks,
        "independent_ground_truth_not_claimed",
        evaluation.get("independent_ground_truth"),
        False,
    )
    reference = _mapping(evaluation.get("reference"), "evaluation.reference")
    _check(
        checks,
        "stage_b_reference_is_planar",
        reference.get("planar_only"),
        True,
    )
    _check(
        checks,
        "figure_11_denominator",
        cross_tab.get("figure_11_primary", {}).get("denominator"),
        "S_ref",
    )
    method = _mapping(
        raw_observability.get("methodology_alignment"),
        "raw_observability.methodology_alignment",
    )
    _check(
        checks,
        "raw_input_is_3d",
        str(method.get("input_dimensionality", "")).startswith(
            "3D decoded XYZ"
        ),
        True,
    )
    _check(
        checks,
        "stage_b_state_is_planar",
        "planar target" in str(method.get("stage_b_state", "")),
        True,
    )

    diagnostics = _mapping(
        evaluation.get("diagnostics"), "evaluation.diagnostics"
    )
    final = _mapping(diagnostics.get("final"), "evaluation.diagnostics.final")
    values = _mapping(
        final.get("values"), "evaluation.diagnostics.final.values"
    )
    _check(
        checks,
        "fixed_map_sha256",
        values.get("map_sha256"),
        EXPECTED_MAP_SHA256,
    )
    _check(
        checks,
        "map_reanchor_not_applied",
        values.get("map_reanchor_applied"),
        "false",
    )
    _check(
        checks,
        "runtime_output_is_2d",
        values.get("output_is_2d"),
        "true",
    )
    _at_least(
        checks,
        "accepted_path_models",
        int(values["path_models_accepted"])
        if str(values.get("path_models_accepted", "")).isdigit()
        else None,
        1,
    )
    _check(
        checks,
        "rejected_path_models",
        values.get("path_models_rejected"),
        "0",
    )
    for name in (
        "pending_cloud_depth",
        "ros_time_epoch_resets",
        "pending_clouds_discarded_on_epoch_reset",
        "pending_clouds_finalized_on_epoch_reset",
    ):
        _check(
            checks,
            f"ascending_replay_{name}",
            values.get(name),
            "0",
        )

    scan_sets = _mapping(
        evaluation.get("scan_sets"), "evaluation.scan_sets"
    )
    primary = _mapping(
        cross_tab.get("figure_11_primary"),
        "cross_tab.figure_11_primary",
    )
    _check(
        checks,
        "cross_tab_S_ref_count",
        primary.get("eligible"),
        scan_sets.get("S_ref", {}).get("scans"),
    )
    _check(
        checks,
        "cross_tab_associated_count",
        primary.get("matched"),
        scan_sets.get("S_pose", {}).get("scans"),
    )

    inputs = _mapping(
        dimension_sensitivity.get("inputs"),
        "dimension_sensitivity.inputs",
    )
    _check(
        checks,
        "dimension_evaluation_frames",
        inputs.get("evaluation_frames"),
        scan_sets.get("S_all", {}).get("scans"),
    )
    _check(
        checks,
        "dimension_detection_frames",
        inputs.get("bag_detection_frames"),
        scan_sets.get("S_all", {}).get("scans"),
    )
    _check(
        checks,
        "dimension_matched_frames",
        inputs.get("matched_frames"),
        scan_sets.get("S_pose", {}).get("scans"),
    )
    variants = _mapping(
        dimension_sensitivity.get("variants"),
        "dimension_sensitivity.variants",
    )
    _check(
        checks,
        "dimension_required_variants",
        sorted(variants),
        sorted(EXPECTED_DIMENSION_VARIANTS),
    )
    nominal = _mapping(
        variants.get("nominal"), "dimension_sensitivity.variants.nominal"
    )
    selected = _mapping(
        nominal.get("selected_heading_fixed_pose"),
        "dimension nominal selected_heading_fixed_pose",
    )
    _check(
        checks,
        "dimension_nominal_pose_samples",
        selected.get("samples"),
        scan_sets.get("S_pose", {}).get("scans"),
    )
    all_scans = scan_sets.get("S_all", {}).get("scans")
    reference_scans = scan_sets.get("S_ref", {}).get("scans")
    evaluation_eligibility = _mapping(
        evaluation.get("eligibility"), "evaluation.eligibility"
    )
    evaluation_reference_failures = _mapping(
        evaluation_eligibility.get("rejection_counts"),
        "evaluation.eligibility.rejection_counts",
    )
    evaluation_unresolved_candidates = _mapping(
        evaluation.get("unresolved_candidates"),
        "evaluation.unresolved_candidates",
    )
    motion_summary = _mapping(
        motion_distortion.get("summary"), "motion_distortion.summary"
    )
    evaluation_motion_frames = _frames_by_stamp(
        evaluation, "evaluation"
    )
    raw_motion_frames = _frames_by_stamp(
        raw_observability, "raw_observability"
    )
    motion_frames = _frames_by_stamp(
        motion_distortion, "motion_distortion"
    )
    _check(
        checks,
        "motion_semantic_stamps_match_evaluation",
        sorted(motion_frames),
        sorted(evaluation_motion_frames),
    )
    _check(
        checks,
        "motion_raw_semantic_stamps_match_evaluation",
        sorted(raw_motion_frames),
        sorted(evaluation_motion_frames),
    )
    evaluation_S_ref = {
        stamp
        for stamp, frame in evaluation_motion_frames.items()
        if frame.get("reference_resolved") is True
    }
    raw_S_ref = {
        stamp
        for stamp, frame in raw_motion_frames.items()
        if frame.get("S_ref") is True
    }
    motion_S_ref = {
        stamp
        for stamp, frame in motion_frames.items()
        if frame.get("S_ref") is True
    }
    _check(
        checks,
        "motion_raw_S_ref_stamps_match_evaluation",
        sorted(raw_S_ref),
        sorted(evaluation_S_ref),
    )
    _check(
        checks,
        "motion_S_ref_stamps_match_evaluation",
        sorted(motion_S_ref),
        sorted(evaluation_S_ref),
    )

    evidence_binding = _mapping(
        motion_distortion.get("evidence_binding"),
        "motion_distortion.evidence_binding",
    )
    _check(
        checks,
        "motion_evidence_evaluation_result_binding",
        evidence_binding.get("evaluation_result_binding"),
        evaluation.get("result_binding"),
    )
    _check(
        checks,
        "motion_evidence_raw_result_binding",
        evidence_binding.get("raw_observability_result_binding"),
        raw_observability.get("result_binding"),
    )
    for field in (
        "result_binding_matches_evaluation",
        "semantic_stamps_match_evaluation",
        "S_ref_stamps_match_evaluation",
        "all_S_ref_capture_intervals_complete",
        "all_S_ref_semantic_stamps_are_integer_midpoints",
    ):
        _check(
            checks,
            f"motion_evidence_{field}",
            evidence_binding.get(field),
            True,
        )
    _check(
        checks,
        "motion_evidence_frame_count",
        evidence_binding.get("frame_count"),
        all_scans,
    )
    _check(
        checks,
        "motion_evidence_S_ref_count",
        evidence_binding.get("S_ref_count"),
        reference_scans,
    )
    _check(
        checks,
        "motion_evidence_non_S_ref_count",
        evidence_binding.get("non_S_ref_count"),
        (
            all_scans - reference_scans
            if isinstance(all_scans, int)
            and isinstance(reference_scans, int)
            else None
        ),
    )
    _check(
        checks,
        "motion_evidence_alignment_mode",
        evidence_binding.get("timestamp_alignment_mode"),
        "deskew_midpoint",
    )
    _check(
        checks,
        "motion_evidence_semantic_delta",
        evidence_binding.get("semantic_reference_delta_ns"),
        0,
    )
    _check(
        checks,
        "motion_evidence_required_sensors",
        sorted(evidence_binding.get("required_sensors", [])),
        ["front", "left", "right"],
    )
    evidence_capture_spans = _mapping(
        evidence_binding.get("S_ref_capture_span_s"),
        "motion_distortion.evidence_binding.S_ref_capture_span_s",
    )
    _check(
        checks,
        "motion_evidence_capture_span_samples",
        evidence_capture_spans.get("n"),
        reference_scans,
    )

    required_sensors = {"front", "left", "right"}
    raw_interval_contracts: list[bool] = []
    motion_interval_contracts: list[bool] = []
    motion_label_contracts: list[bool] = []
    non_reference_contracts: list[bool] = []
    for stamp in sorted(set(evaluation_motion_frames) & set(raw_motion_frames)):
        evaluation_frame = evaluation_motion_frames[stamp]
        raw_frame = raw_motion_frames[stamp]
        motion_frame = motion_frames.get(stamp, {})
        if evaluation_frame.get("reference_resolved") is not True:
            non_reference_contracts.append(
                raw_frame.get("S_ref") is not True
                and motion_frame.get("S_ref") is not True
                and motion_frame.get("reference_resolved") is not True
                and motion_frame.get("motion_distribution_member") is False
                and motion_frame.get("capture_interval") is None
                and motion_frame.get("interpolation") is None
                and motion_frame.get("measurements") is None
            )
            continue

        sensors = raw_frame.get("sensors")
        sensor_contract = (
            raw_frame.get("S_ref") is True
            and raw_frame.get("S_decoded_complete") is True
            and isinstance(sensors, dict)
            and set(sensors) == required_sensors
        )
        minimum_candidates: list[int] = []
        maximum_candidates: list[int] = []
        if sensor_contract:
            for sensor_name in sorted(required_sensors):
                sensor = sensors[sensor_name]
                if not isinstance(sensor, dict):
                    sensor_contract = False
                    break
                minimum = sensor.get("minimum_capture_stamp_ns")
                maximum = sensor.get("maximum_capture_stamp_ns")
                sensor_contract = sensor_contract and (
                    sensor.get("timestamp_alignment_mode")
                    == "deskew_midpoint"
                    and sensor.get("scan_reference_stamp_ns") == stamp
                    and sensor.get("scan_reference_delta_ns") == 0
                    and isinstance(minimum, int)
                    and not isinstance(minimum, bool)
                    and isinstance(maximum, int)
                    and not isinstance(maximum, bool)
                    and maximum >= minimum
                )
                if not sensor_contract:
                    break
                minimum_candidates.append(minimum)
                maximum_candidates.append(maximum)
        if sensor_contract:
            minimum_capture_stamp_ns = min(minimum_candidates)
            maximum_capture_stamp_ns = max(maximum_candidates)
            midpoint_ns = minimum_capture_stamp_ns + (
                maximum_capture_stamp_ns - minimum_capture_stamp_ns
            ) // 2
            sensor_contract = (
                maximum_capture_stamp_ns
                > minimum_capture_stamp_ns
                and midpoint_ns == stamp
            )
        else:
            minimum_capture_stamp_ns = None
            maximum_capture_stamp_ns = None
            midpoint_ns = None
        raw_interval_contracts.append(sensor_contract)

        capture_interval = motion_frame.get("capture_interval")
        deskew = motion_frame.get("deskew")
        source_sensors = (
            capture_interval.get("source_sensors")
            if isinstance(capture_interval, dict)
            else None
        )
        source_sensor_contract = (
            isinstance(source_sensors, list)
            and all(
                isinstance(sensor_name, str)
                for sensor_name in source_sensors
            )
            and set(source_sensors) == required_sensors
        )
        capture_span_ns = (
            maximum_capture_stamp_ns - minimum_capture_stamp_ns
            if sensor_contract
            else None
        )
        motion_interval_contracts.append(
            sensor_contract
            and motion_frame.get("S_ref") is True
            and motion_frame.get("reference_resolved") is True
            and motion_frame.get("motion_distribution_member") is True
            and isinstance(capture_interval, dict)
            and capture_interval.get("minimum_capture_stamp_ns")
            == minimum_capture_stamp_ns
            and capture_interval.get("maximum_capture_stamp_ns")
            == maximum_capture_stamp_ns
            and capture_interval.get("semantic_stamp_ns") == stamp
            and capture_interval.get("integer_midpoint_ns") == midpoint_ns
            and capture_interval.get("semantic_stamp_delta_ns") == 0
            and capture_interval.get("acquisition_span_ns")
            == capture_span_ns
            and capture_interval.get("acquisition_span_s")
            == (
                capture_span_ns / 1.0e9
                if capture_span_ns is not None
                else None
            )
            and capture_interval.get("timestamp_alignment_mode")
            == "deskew_midpoint"
            and source_sensor_contract
            and isinstance(deskew, dict)
            and deskew.get("applied") is True
            and deskew.get("scope") == "ego_motion_only"
            and deskew.get("target_motion_compensated") is False
        )

        measurements = motion_frame.get("measurements")
        if isinstance(measurements, dict):
            residual = measurements.get(
                "deskewed_ego_frame_uncompensated_target_motion_"
                "residual_m"
            )
            counterfactual = measurements.get(
                "pre_deskew_ego_fixed_target_cg_displacement_"
                "counterfactual_m"
            )
        else:
            residual = None
            counterfactual = None
        motion_label_contracts.append(
            isinstance(residual, dict)
            and residual.get("status")
            == "POST_EGO_DESKEW_UNCOMPENSATED_TARGET_MOTION_RESIDUAL"
            and _finite(residual.get("magnitude")) is not None
            and isinstance(counterfactual, dict)
            and counterfactual.get("status")
            == "PRE_DESKEW_COUNTERFACTUAL"
            and _finite(counterfactual.get("magnitude")) is not None
            and "target_cg_ego_fixed_planar_distortion_m"
            not in measurements
        )
    _check(
        checks,
        "motion_all_raw_S_ref_intervals_are_exact_deskew_midpoints",
        bool(raw_interval_contracts) and all(raw_interval_contracts),
        True,
    )
    _check(
        checks,
        "motion_all_S_ref_intervals_match_raw_observability",
        bool(motion_interval_contracts)
        and all(motion_interval_contracts),
        True,
    )
    _check(
        checks,
        "motion_all_S_ref_measurements_have_post_deskew_labels",
        bool(motion_label_contracts) and all(motion_label_contracts),
        True,
    )
    _check(
        checks,
        "motion_non_S_ref_frames_are_retained_without_motion",
        all(non_reference_contracts),
        True,
    )

    motion_resolved = sum(
        frame.get("reference_resolved") is True
        for frame in motion_frames.values()
    )
    _check(
        checks,
        "motion_frame_count",
        len(motion_frames),
        all_scans,
    )
    _check(
        checks,
        "motion_summary_scan_count",
        motion_summary.get("scan_count"),
        all_scans,
    )
    _check(
        checks,
        "motion_reference_resolved_count",
        motion_resolved,
        reference_scans,
    )
    _check(
        checks,
        "motion_summary_reference_resolved_count",
        motion_summary.get("reference_resolved_scans"),
        reference_scans,
    )
    _check(
        checks,
        "motion_reference_cohort_partition",
        motion_summary.get("S_ref_scans", 0)
        + motion_summary.get("non_S_ref_scans", 0),
        all_scans,
    )
    _check(
        checks,
        "motion_distribution_is_exactly_S_ref",
        motion_summary.get("motion_distribution_scans"),
        reference_scans,
    )
    _check(
        checks,
        "motion_has_no_unresolved_S_ref_endpoint",
        motion_summary.get("scans_with_any_unresolved_endpoint"),
        0,
    )
    _check(
        checks,
        "motion_all_S_ref_capture_intervals_valid",
        motion_summary.get("all_S_ref_capture_intervals_valid"),
        True,
    )
    _check(
        checks,
        "motion_all_S_ref_interpolations_resolved",
        motion_summary.get(
            "all_S_ref_endpoint_interpolations_resolved"
        ),
        True,
    )
    motion_timing = _mapping(
        motion_distortion.get("timing"), "motion_distortion.timing"
    )
    windows = _sequence(
        motion_timing.get("windows"), "motion_distortion.timing.windows"
    )
    _check(
        checks,
        "motion_window_count",
        len(windows),
        motion_timing.get("window_count"),
    )
    _check(
        checks,
        "motion_window_scan_count",
        sum(
            int(window.get("scan_count", 0))
            for window in windows
            if isinstance(window, dict)
        ),
        all_scans,
    )
    scan_acquisition = _mapping(
        motion_timing.get("scan_acquisition_span"),
        "motion_distortion.timing.scan_acquisition_span",
    )
    capture_span_distribution = _mapping(
        scan_acquisition.get("S_ref_capture_span_s"),
        "motion_distortion.timing.scan_acquisition_span.S_ref_capture_span_s",
    )
    selected_span = _finite(capture_span_distribution.get("median"))
    _check(
        checks,
        "motion_capture_span_distribution_is_exactly_S_ref",
        capture_span_distribution.get("n"),
        reference_scans,
    )
    motion_residual_distribution = _mapping(
        motion_summary.get(
            "deskewed_ego_frame_uncompensated_target_motion_residual_m"
        ),
        "motion_distortion.summary target-motion residual",
    )
    _check(
        checks,
        "motion_residual_distribution_is_exactly_S_ref",
        motion_residual_distribution.get("n"),
        reference_scans,
    )
    _check(
        checks,
        "motion_scan_span_is_measured",
        selected_span is not None and selected_span > 0.0,
        True,
    )
    interpolation = _mapping(
        motion_summary.get("interpolation"),
        "motion_distortion.summary.interpolation",
    )
    for endpoint in (
        "ego_start",
        "ego_end",
        "target_start",
        "target_end",
    ):
        endpoint_report = _mapping(
            interpolation.get(endpoint),
            f"motion interpolation {endpoint}",
        )
        _check(
            checks,
            f"motion_{endpoint}_queries",
            endpoint_report.get("queries"),
            reference_scans,
        )
        bracket_gap = _mapping(
            endpoint_report.get("bracket_gap_s"),
            f"motion interpolation {endpoint} bracket_gap_s",
        )
        _check(
            checks,
            f"motion_{endpoint}_gap_samples",
            bracket_gap.get("n"),
            reference_scans,
        )

    deskew_evidence = _mapping(
        motion_distortion.get("deskew_evidence"),
        "motion_distortion.deskew_evidence",
    )
    _check(
        checks,
        "motion_deskew_evidence_true",
        deskew_evidence.get("deskew_applied"),
        True,
    )
    _check(
        checks,
        "motion_deskew_evidence_scope",
        deskew_evidence.get("scope"),
        "ego_motion_only",
    )
    _check(
        checks,
        "motion_target_motion_not_compensated",
        deskew_evidence.get("target_motion_compensated"),
        False,
    )
    for field in (
        "S_all_scans",
        "diagnostic_samples",
        "segmentation_diagnostic_samples",
        "synchronized_sets",
        "processed_sets",
        "ego_deskew_applied_sets",
    ):
        _check(
            checks,
            f"motion_deskew_evidence_{field}",
            deskew_evidence.get(field),
            all_scans,
        )
    _check(
        checks,
        "motion_deskew_evidence_dropped_sets",
        deskew_evidence.get("ego_deskew_dropped_sets"),
        0,
    )
    _check(
        checks,
        "motion_deskew_evidence_all_sets",
        deskew_evidence.get("all_S_all_sets_ego_deskewed"),
        True,
    )
    _check(
        checks,
        "motion_deskew_evidence_diagnostic_message",
        deskew_evidence.get("diagnostic_message"),
        "three-LiDAR set segmented and deskewed",
    )

    segmentation_final = _mapping(
        diagnostics.get("segmentation_final"),
        "evaluation.diagnostics.segmentation_final",
    )
    segmentation_values = _mapping(
        segmentation_final.get("values"),
        "evaluation.diagnostics.segmentation_final.values",
    )

    def diagnostic_integer(name: str) -> int | None:
        value = segmentation_values.get(name)
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if str(parsed) == str(value) else None

    _check(
        checks,
        "motion_evaluation_segmentation_samples_cover_S_all",
        diagnostics.get("segmentation_samples"),
        all_scans,
    )
    _check(
        checks,
        "motion_evaluation_diagnostic_samples_cover_S_all",
        diagnostics.get("samples"),
        all_scans,
    )
    _check(
        checks,
        "motion_evaluation_deskew_enabled",
        segmentation_values.get("motion_compensation_enabled"),
        "true",
    )
    _check(
        checks,
        "motion_evaluation_deskew_applied",
        segmentation_values.get("motion_compensation_applied"),
        "true",
    )
    _check(
        checks,
        "motion_evaluation_deskew_applied_sets",
        diagnostic_integer("motion_compensation_applied_sets"),
        all_scans,
    )
    _check(
        checks,
        "motion_evaluation_deskew_dropped_sets",
        diagnostic_integer("motion_compensation_dropped_sets"),
        0,
    )
    _check(
        checks,
        "motion_evaluation_deskew_drop_false",
        segmentation_values.get("motion_compensation_drop"),
        "false",
    )
    _check(
        checks,
        "motion_evaluation_deskew_failure_none",
        segmentation_values.get("motion_compensation_failure"),
        "none",
    )
    _check(
        checks,
        "motion_evaluation_deskew_processed_sets",
        diagnostic_integer("processed_sets"),
        all_scans,
    )
    _check(
        checks,
        "motion_evaluation_deskew_synchronized_sets",
        diagnostic_integer("synchronized_sets"),
        all_scans,
    )
    _check(
        checks,
        "motion_evaluation_diagnostic_message",
        segmentation_final.get("message"),
        "three-LiDAR set segmented and deskewed",
    )
    paper_alignment = _mapping(
        motion_distortion.get("paper_alignment"),
        "motion_distortion.paper_alignment",
    )
    _check(
        checks,
        "motion_paper_assumption_was_evaluated",
        isinstance(
            paper_alignment.get("paper_assumption_supported"), bool
        ),
        True,
    )
    _check(
        checks,
        "motion_deskew_is_proven",
        paper_alignment.get("deskew_applied"),
        True,
    )
    _check(
        checks,
        "motion_paper_alignment_deskew_scope",
        paper_alignment.get("deskew_scope"),
        "ego_motion_only",
    )
    _check(
        checks,
        "motion_paper_alignment_target_motion_uncompensated",
        paper_alignment.get("target_motion_compensated"),
        False,
    )
    _check(
        checks,
        "motion_scan_span_consistency",
        paper_alignment.get("laguna_scan_acquisition_span_s"),
        selected_span,
    )
    qualification = str(paper_alignment.get("qualification", ""))
    _check(
        checks,
        "motion_no_invented_paper_threshold",
        "no numeric negligible-distortion threshold" in qualification,
        True,
    )
    wire_topics = _mapping(
        wire_audit.get("topics"), "wire_audit.topics"
    )
    detections_wire = _mapping(
        wire_topics.get("detections"), "wire_audit.topics.detections"
    )
    markers_wire = _mapping(
        wire_topics.get("markers"), "wire_audit.topics.markers"
    )
    map_poses_wire = _mapping(
        wire_topics.get("map_poses"), "wire_audit.topics.map_poses"
    )
    for name, topic in (
        ("wire_detection", detections_wire),
        ("wire_marker", markers_wire),
        ("wire_map_pose", map_poses_wire),
    ):
        _check(
            checks,
            f"{name}_frames",
            topic.get("frames"),
            all_scans,
        )
        _check(
            checks,
            f"{name}_unique_header_stamps",
            topic.get("unique_header_stamps"),
            all_scans,
        )
    cross_topic = _mapping(
        wire_audit.get("cross_topic"), "wire_audit.cross_topic"
    )
    _check(
        checks,
        "wire_detection_marker_shared_stamps",
        cross_topic.get("shared_unique_header_stamps"),
        all_scans,
    )
    _check(
        checks,
        "wire_detection_map_pose_shared_stamps",
        cross_topic.get(
            "detection_map_pose_shared_unique_header_stamps"
        ),
        all_scans,
    )
    _check(
        checks,
        "wire_detection_pose_count",
        detections_wire.get("points"),
        map_poses_wire.get("poses"),
    )
    _check(
        checks,
        "wire_detection_marker_rectangle_count",
        detections_wire.get("points"),
        markers_wire.get("line_strip_add"),
    )
    _check(
        checks,
        "wire_detection_marker_arrow_count",
        detections_wire.get("points"),
        markers_wire.get("arrow_add"),
    )
    _at_most(
        checks,
        "wire_detection_maximum_absolute_z_m",
        detections_wire.get("maximum_absolute_z_m"),
        0.0,
    )
    _at_most(
        checks,
        "wire_marker_maximum_absolute_geometry_z_m",
        markers_wire.get("maximum_absolute_geometry_z_m"),
        0.0,
    )
    _check(
        checks,
        "wire_marker_cube_count",
        markers_wire.get("cube_any_action"),
        0,
    )
    _check(
        checks,
        "wire_marker_other_count",
        markers_wire.get("other"),
        0,
    )
    _at_most(
        checks,
        "wire_map_pose_maximum_absolute_z_m",
        map_poses_wire.get("maximum_absolute_z_m"),
        0.0,
    )
    _at_most(
        checks,
        "wire_map_pose_maximum_absolute_qx_qy",
        map_poses_wire.get("maximum_absolute_qx_qy"),
        0.0,
    )
    _at_most(
        checks,
        "wire_map_pose_quaternion_norm_error",
        map_poses_wire.get("maximum_quaternion_norm_error"),
        1.0e-12,
    )
    _check(
        checks,
        "external_provenance_verified",
        external_provenance.get("all_verified"),
        True,
    )
    external_verification = _mapping(
        external_provenance.get("verification"),
        "external_provenance.verification",
    )
    _check(
        checks,
        "external_required_verification_items",
        sorted(
            name
            for name in EXTERNAL_REQUIRED_VERIFICATION_NAMES
            if name in external_verification
        ),
        sorted(EXTERNAL_REQUIRED_VERIFICATION_NAMES),
    )
    for name in sorted(EXTERNAL_REQUIRED_VERIFICATION_NAMES):
        raw_item = external_verification.get(name)
        item = (
            _mapping(raw_item, f"external verification {name}")
            if raw_item is not None
            else {}
        )
        _check(
            checks,
            f"external_verification_{name}",
            item.get("passed") is True
            and _verification_result_is_consistent(item),
            True,
        )
    _at_least(
        checks,
        "tested_source_file_count",
        tested_source.get("file_count"),
        (
            len(STAGE_B_CORE_PATHS)
            + len(STAGE_B_CPP_TEST_PATHS)
            + len(STAGE_B_PYTHON_TEST_PATHS)
        ),
    )
    _check(
        checks,
        "tested_source_manifest_sha256_length",
        len(str(tested_source.get("manifest_sha256", ""))),
        64,
    )
    test_source = _mapping(
        test_evidence.get("tested_source"),
        "test_evidence.tested_source",
    )
    _check(
        checks,
        "test_evidence_source_manifest",
        test_source.get("manifest_sha256"),
        tested_source.get("manifest_sha256"),
    )
    _check(
        checks,
        "test_evidence_source_files_verified",
        test_source.get("files_verified"),
        True,
    )
    _check(
        checks,
        "test_evidence_source_file_count",
        test_source.get("file_count"),
        tested_source.get("file_count"),
    )
    _at_least(
        checks,
        "test_evidence_latest_source_path_count",
        len(
            _sequence(
                test_source.get("latest_scoped_source_paths"),
                "test_evidence.tested_source.latest_scoped_source_paths",
            )
        ),
        1,
    )
    _check(
        checks,
        "test_evidence_manifest_artifact_sha256_length",
        len(str(test_source.get("manifest_artifact_sha256", ""))),
        64,
    )
    latest_source_mtime_ns = test_source.get(
        "latest_scoped_source_mtime_ns"
    )
    build_evidence = _mapping(
        test_evidence.get("build_evidence"),
        "test_evidence.build_evidence",
    )
    _check(
        checks,
        "test_evidence_all_binaries_exist",
        build_evidence.get("all_binaries_exist"),
        True,
    )
    _check(
        checks,
        "test_evidence_all_binaries_fresh",
        build_evidence.get("all_binaries_fresh_vs_source"),
        True,
    )
    binaries = _sequence(
        build_evidence.get("binaries"),
        "test_evidence.build_evidence.binaries",
    )
    _at_least(
        checks,
        "test_evidence_binary_count",
        build_evidence.get("binary_count"),
        1,
    )
    _check(
        checks,
        "test_evidence_binary_entries_complete",
        len(binaries),
        build_evidence.get("binary_count"),
    )
    _at_least(
        checks,
        "test_evidence_compiled_gtest_binary_count",
        build_evidence.get("compiled_gtest_binary_count"),
        1,
    )
    _check(
        checks,
        "test_evidence_runtime_binary_count",
        build_evidence.get("runtime_binary_count"),
        4,
    )
    role_counts = {
        "compiled_gtest": 0,
        "build_runtime": 0,
        "installed_runtime": 0,
    }
    for index, binary in enumerate(binaries):
        item = _mapping(
            binary, f"test_evidence.build_evidence.binaries[{index}]"
        )
        role = item.get("role")
        if role in role_counts:
            role_counts[role] += 1
        _check(
            checks,
            f"test_evidence_binary_{index}_exists",
            item.get("exists"),
            True,
        )
        _check(
            checks,
            f"test_evidence_binary_{index}_fresh",
            item.get("fresh_vs_source"),
            True,
        )
        _check(
            checks,
            f"test_evidence_binary_{index}_sha256_length",
            len(str(item.get("sha256", ""))),
            64,
        )
        _at_least(
            checks,
            f"test_evidence_binary_{index}_size_bytes",
            item.get("size_bytes"),
            1,
        )
        _at_least(
            checks,
            f"test_evidence_binary_{index}_mtime_vs_source",
            item.get("mtime_ns"),
            latest_source_mtime_ns,
        )
    _check(
        checks,
        "test_evidence_compiled_gtest_role_count",
        role_counts["compiled_gtest"],
        build_evidence.get("compiled_gtest_binary_count"),
    )
    _check(
        checks,
        "test_evidence_build_runtime_role_count",
        role_counts["build_runtime"],
        2,
    )
    _check(
        checks,
        "test_evidence_installed_runtime_role_count",
        role_counts["installed_runtime"],
        2,
    )
    commands = _mapping(
        test_evidence.get("commands"), "test_evidence.commands"
    )
    for command_name in (
        "build",
        "default_full_suite",
        "opt_in_real_map",
    ):
        _check(
            checks,
            f"test_evidence_{command_name}_command_present",
            bool(str(commands.get(command_name, "")).strip()),
            True,
        )

    track_contract = _mapping(
        track_reference.get("contract"), "track_reference.contract"
    )
    expected_track_contract = {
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
    }
    for name, expected in expected_track_contract.items():
        _check(
            checks,
            f"track_reference_contract_{name}",
            track_contract.get(name),
            expected,
        )
    track_thresholds = _mapping(
        track_reference.get("thresholds"), "track_reference.thresholds"
    )
    for name, expected in (
        ("expected_complete_stamps", 168),
        ("expected_unique_triplets", 3),
        ("map_raw_xy_median_max_m", 2.0),
        ("map_raw_xy_p95_max_m", 10.0),
    ):
        _check(
            checks,
            f"track_reference_threshold_{name}",
            track_thresholds.get(name),
            expected,
        )

    bag_pairing = _mapping(
        track_reference.get("bag_pairing"),
        "track_reference.bag_pairing",
    )
    track_topics = [
        "/bmp/actual_path",
        "/bmp/left_boundary",
        "/bmp/right_boundary",
    ]
    _check(
        checks,
        "track_reference_topics",
        bag_pairing.get("topics"),
        track_topics,
    )
    topic_counts = _mapping(
        bag_pairing.get("topic_message_counts"),
        "track_reference.bag_pairing.topic_message_counts",
    )
    for topic in track_topics:
        _check(
            checks,
            f"track_reference_topic_count_{topic}",
            topic_counts.get(topic),
            168,
        )
    for name, expected in (
        ("semantic_header_stamps", 168),
        ("complete_triplets", 168),
        ("unique_triplets", 3),
        ("incomplete_triplets", {}),
        ("duplicate_topics", []),
        ("frame_errors", []),
    ):
        _check(
            checks,
            f"track_reference_pairing_{name}",
            bag_pairing.get(name),
            expected,
        )
    _check(
        checks,
        "track_reference_actual_midpoint_not_interchangeable",
        track_reference.get(
            "actual_and_midpoint_are_interchangeable"
        ),
        False,
    )
    map_conformance = _mapping(
        track_reference.get("map_conformance"),
        "track_reference.map_conformance",
    )
    _check(
        checks,
        "track_reference_map_all_within_thresholds",
        map_conformance.get("all_unique_triplets_within_thresholds"),
        True,
    )
    _check(
        checks,
        "track_reference_map_gated_entities",
        map_conformance.get("gated_entities"),
        ["actual", "midpoint", "left", "right"],
    )

    track_provenance = _mapping(
        track_reference.get("provenance"),
        "track_reference.provenance",
    )
    raw_bag_identity = _mapping(
        track_provenance.get("raw_bag"),
        "track_reference.provenance.raw_bag",
    )
    expected_raw_bag = EXTERNAL_PROVENANCE_CONTRACT[
        "data_artifacts"
    ]["raw_vehicle_mcap"]
    _check(
        checks,
        "track_reference_raw_bag_path",
        raw_bag_identity.get("path"),
        expected_raw_bag["path"],
    )
    _check(
        checks,
        "track_reference_raw_bag_size",
        raw_bag_identity.get("size_bytes"),
        expected_raw_bag["size_bytes"],
    )
    fixed_map_identity = _mapping(
        track_provenance.get("fixed_map"),
        "track_reference.provenance.fixed_map",
    )
    _check(
        checks,
        "track_reference_fixed_map_path",
        fixed_map_identity.get("path"),
        EXPECTED_MAP_PATH,
    )
    _check(
        checks,
        "track_reference_fixed_map_sha256",
        fixed_map_identity.get("sha256"),
        EXPECTED_MAP_SHA256,
    )
    _check(
        checks,
        "track_reference_fixed_map_point_count",
        fixed_map_identity.get("point_count"),
        EXPECTED_MAP_POINT_COUNT,
    )

    source_contract = _mapping(
        track_provenance.get("source_contract"),
        "track_reference.provenance.source_contract",
    )
    _check(
        checks,
        "track_reference_source_contract_passed",
        source_contract.get("passed"),
        True,
    )
    expected_source_checks = {
        "publisher_selects_current_ego_ttl",
        "left_is_waypoint_left_bound",
        "right_is_waypoint_right_bound",
        "actual_is_waypoint_location",
        "actual_is_published_by_selected_ttl",
        "ref_x_is_boundary_midpoint",
        "ref_y_is_boundary_midpoint",
        "estimator_receives_only_boundaries",
        "actual_is_map_identity_probe",
    }
    source_checks = _mapping(
        source_contract.get("checks"),
        "track_reference.provenance.source_contract.checks",
    )
    _check(
        checks,
        "track_reference_source_check_set",
        sorted(source_checks),
        sorted(expected_source_checks),
    )
    _check(
        checks,
        "track_reference_all_source_checks_pass",
        all(source_checks.get(name) is True for name in expected_source_checks),
        True,
    )
    source_files = _mapping(
        source_contract.get("files"),
        "track_reference.provenance.source_contract.files",
    )
    track_race_file = _mapping(
        source_files.get("race_common_boundary_publisher"),
        "track_reference source race_common_boundary_publisher",
    )
    _check(
        checks,
        "track_reference_race_common_publisher_path",
        track_race_file.get("path"),
        EXTERNAL_PROVENANCE_CONTRACT["race_common"][
            "boundary_publisher"
        ]["path"],
    )
    _check(
        checks,
        "track_reference_race_common_publisher_sha256",
        track_race_file.get("sha256"),
        external_provenance.get("race_common", {})
        .get("boundary_publisher", {})
        .get("sha256"),
    )
    tested_files = {
        item.get("path"): item
        for index, value in enumerate(
            _sequence(
                tested_source.get("files"), "tested_source.files"
            )
        )
        for item in (
            _mapping(value, f"tested_source.files[{index}]"),
        )
    }
    stage_a_hashes = _mapping(
        stage_a_acceptance.get("artifact_sha256"),
        "stage_a_acceptance.artifact_sha256",
    )
    for acceptance_name, relative_path in (
        (
            "segmentation_types_source",
            "include/lidar_detection/segmentation_types.hpp",
        ),
        (
            "range_image_segmenter_source",
            "src/range_image_segmenter.cpp",
        ),
        ("segmentation_node_source", "src/segmentation_node.cpp"),
        (
            "laguna_segmentation_config",
            "config/laguna_segmentation.yaml",
        ),
        (
            "perception_ws_adapter_header",
            "include/lidar_detection/perception_ws_luminar_adapter.hpp",
        ),
        (
            "perception_ws_adapter_source",
            "src/perception_ws_luminar_adapter.cpp",
        ),
    ):
        _check(
            checks,
            f"stage_a_{acceptance_name}_matches_tested_source",
            stage_a_hashes.get(acceptance_name),
            tested_files.get(relative_path, {}).get("sha256"),
        )

    proxy_contract = _mapping(
        false_positive_proxy.get("contract"),
        "false_positive_proxy.contract",
    )
    _check(
        checks,
        "false_positive_proxy_classification_contract",
        proxy_contract.get("classification_partition"),
        [
            "target_fragment",
            "definite_false_positive",
            "ambiguous",
            "unresolved",
            "unresolved_reference",
        ],
    )
    _check(
        checks,
        "false_positive_proxy_denominator_contract",
        proxy_contract.get("false_positive_denominator"),
        "all Stage-B output frames",
    )
    _check(
        checks,
        "false_positive_proxy_reference_is_not_semantic_truth",
        "not independent semantic ground truth"
        in str(proxy_contract.get("reference", "")),
        True,
    )
    for name in (
        "online_classifier_changed",
        "minimum_return_gate_added",
        "height_gate_added",
        "pcd_distance_gate_added",
    ):
        _check(
            checks,
            f"false_positive_proxy_contract_{name}",
            proxy_contract.get(name),
            False,
        )

    proxy_configuration = _mapping(
        false_positive_proxy.get("configuration"),
        "false_positive_proxy.configuration",
    )
    _check(
        checks,
        "false_positive_proxy_planar_only",
        proxy_configuration.get("planar_only"),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_closed_world_assumption_disabled",
        proxy_configuration.get(
            "assume_single_opponent_no_other_on_track_obstacle"
        ),
        False,
    )
    _check(
        checks,
        "false_positive_proxy_known_untracked_vehicle_mode",
        proxy_configuration.get(
            "known_untracked_observation_vehicle_present"
        ),
        True,
    )

    proxy_inputs = _mapping(
        false_positive_proxy.get("inputs"),
        "false_positive_proxy.inputs",
    )
    proxy_result_identity = _mapping(
        proxy_inputs.get("stage_b_result_bag"),
        "false_positive_proxy.inputs.stage_b_result_bag",
    )
    proxy_raw_identity = _mapping(
        proxy_inputs.get("raw_reference_bag"),
        "false_positive_proxy.inputs.raw_reference_bag",
    )

    expected_result_identity = _mapping(
        result_manifest.get("result_bag"),
        "result_manifest.result_bag",
    )
    _check(
        checks,
        "false_positive_proxy_result_bag_path",
        proxy_result_identity.get("path"),
        expected_result_identity.get("path"),
    )
    _check(
        checks,
        "false_positive_proxy_result_bag_hash_kind",
        proxy_result_identity.get("hash_kind"),
        "full-file SHA-256 manifest",
    )
    expected_result_files = {
        str(item.get("relative_path", "")): item
        for item in _sequence(
            expected_result_identity.get("files"),
            "result_manifest.result_bag.files",
        )
        if isinstance(item, dict)
    }
    result_file_values = _sequence(
        proxy_result_identity.get("files"),
        "false_positive_proxy.inputs.stage_b_result_bag.files",
    )
    result_files: dict[str, Mapping[str, Any]] = {}
    result_duplicate_relative_paths: list[str] = []
    for index, raw_file in enumerate(result_file_values):
        item = _mapping(
            raw_file,
            (
                "false_positive_proxy.inputs.stage_b_result_bag"
                f".files[{index}]"
            ),
        )
        relative_path = str(item.get("relative_path", ""))
        if relative_path in result_files:
            result_duplicate_relative_paths.append(relative_path)
        result_files[relative_path] = item
    _check(
        checks,
        "false_positive_proxy_result_bag_duplicate_files",
        result_duplicate_relative_paths,
        [],
    )
    _check(
        checks,
        "false_positive_proxy_result_bag_file_set",
        sorted(result_files),
        sorted(expected_result_files),
    )
    _check(
        checks,
        "false_positive_proxy_result_bag_file_count",
        proxy_result_identity.get("file_count"),
        expected_result_identity.get("file_count"),
    )
    _check(
        checks,
        "false_positive_proxy_result_bag_total_size",
        proxy_result_identity.get("total_size_bytes"),
        expected_result_identity.get("total_size_bytes"),
    )
    for relative_path, expected in expected_result_files.items():
        item = result_files.get(relative_path, {})
        for field, expected_value in (
            ("relative_path", relative_path),
            ("size_bytes", expected.get("size_bytes")),
            ("sha256", expected.get("sha256")),
        ):
            _check(
                checks,
                (
                    "false_positive_proxy_result_bag_"
                    f"{relative_path}_{field}"
                ),
                item.get(field),
                expected_value,
            )
    result_manifest_payload = "".join(
        f"{relative_path}\0{result_files[relative_path].get('size_bytes')}\0"
        f"{result_files[relative_path].get('sha256')}\n"
        for relative_path in sorted(result_files)
    ).encode("utf-8")
    _check(
        checks,
        "false_positive_proxy_result_bag_aggregate_sha256",
        proxy_result_identity.get("aggregate_sha256"),
        expected_result_identity.get("aggregate_sha256"),
    )
    _check(
        checks,
        "false_positive_proxy_result_bag_self_consistent_aggregate",
        hashlib.sha256(result_manifest_payload).hexdigest(),
        proxy_result_identity.get("aggregate_sha256"),
    )

    expected_raw_bag = EXTERNAL_PROVENANCE_CONTRACT[
        "data_artifacts"
    ]["raw_vehicle_mcap"]
    _check(
        checks,
        "false_positive_proxy_raw_bag_path",
        proxy_raw_identity.get("path"),
        expected_raw_bag["path"],
    )
    _check(
        checks,
        "false_positive_proxy_raw_bag_matches_track_reference",
        proxy_raw_identity.get("path"),
        raw_bag_identity.get("path"),
    )
    _check(
        checks,
        "false_positive_proxy_raw_bag_hash_kind",
        proxy_raw_identity.get("hash_kind"),
        "full-file SHA-256 manifest",
    )
    raw_file_values = _sequence(
        proxy_raw_identity.get("files"),
        "false_positive_proxy.inputs.raw_reference_bag.files",
    )
    raw_files = [
        _mapping(
            value,
            (
                "false_positive_proxy.inputs.raw_reference_bag"
                f".files[{index}]"
            ),
        )
        for index, value in enumerate(raw_file_values)
    ]
    _check(
        checks,
        "false_positive_proxy_raw_bag_file_count",
        proxy_raw_identity.get("file_count"),
        1,
    )
    _check(
        checks,
        "false_positive_proxy_raw_bag_file_entries",
        len(raw_files),
        1,
    )
    raw_file = raw_files[0] if len(raw_files) == 1 else {}
    raw_relative_path = Path(expected_raw_bag["path"]).name
    for field, expected_value in (
        ("path", expected_raw_bag["path"]),
        ("relative_path", raw_relative_path),
        ("size_bytes", expected_raw_bag["size_bytes"]),
        ("sha256", expected_raw_bag["sha256"]),
    ):
        _check(
            checks,
            f"false_positive_proxy_raw_bag_{field}",
            raw_file.get(field),
            expected_value,
        )
    _check(
        checks,
        "false_positive_proxy_raw_bag_total_size",
        proxy_raw_identity.get("total_size_bytes"),
        expected_raw_bag["size_bytes"],
    )
    raw_manifest = (
        f"{raw_relative_path}\0{raw_file.get('size_bytes')}\0"
        f"{raw_file.get('sha256')}\n"
    ).encode("utf-8")
    _check(
        checks,
        "false_positive_proxy_raw_bag_aggregate_sha256",
        proxy_raw_identity.get("aggregate_sha256"),
        hashlib.sha256(raw_manifest).hexdigest(),
    )

    proxy_source_binding = _mapping(
        false_positive_proxy.get("source_binding"),
        "false_positive_proxy.source_binding",
    )
    proxy_source_files = _mapping(
        proxy_source_binding.get("files"),
        "false_positive_proxy.source_binding.files",
    )
    proxy_source_checks = _mapping(
        proxy_source_binding.get("checks"),
        "false_positive_proxy.source_binding.checks",
    )
    expected_proxy_source_names = {
        "audit_script",
        "stage_a_opponent_proxy",
        "stage_b_pose_evaluator",
        "race_common_transponder_converter",
        "race_common_iac_transponder_launch",
        "race_common_transponder_params",
    }
    _check(
        checks,
        "false_positive_proxy_source_file_set",
        sorted(proxy_source_files),
        sorted(expected_proxy_source_names),
    )
    _check(
        checks,
        "false_positive_proxy_source_check_set",
        sorted(proxy_source_checks),
        sorted(expected_proxy_source_names),
    )
    _check(
        checks,
        "false_positive_proxy_source_all_verified",
        proxy_source_binding.get("all_verified"),
        True,
    )
    expected_source_check_fields = (
        "sha256_valid",
        "path_matches_contract",
        "live_file_exists",
        "sha256_matches_live_file",
        "sha256_matches_fixed_expected",
        "expected_sha256_matches_contract",
        "anchors_match_live_file",
        "passed",
    )
    for source_name in sorted(expected_proxy_source_names):
        source_file = _mapping(
            proxy_source_files.get(source_name),
            f"false_positive_proxy source file {source_name}",
        )
        source_check = _mapping(
            proxy_source_checks.get(source_name),
            f"false_positive_proxy source check {source_name}",
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_checks",
            all(
                source_check.get(field) is True
                for field in expected_source_check_fields
            ),
            True,
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_sha256_length",
            len(str(source_file.get("sha256", ""))),
            64,
        )
        _at_least(
            checks,
            f"false_positive_proxy_source_{source_name}_size",
            source_file.get("size_bytes"),
            1,
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_anchors",
            source_file.get("all_anchor_checks_passed"),
            True,
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_expected_sha",
            source_file.get("sha256_matches_expected"),
            True,
        )

    local_proxy_sources = {
        "audit_script": "scripts/audit_stage_b_false_positive_proxy.py",
        "stage_a_opponent_proxy": "scripts/evaluate_stage_a_opponent_proxy.py",
        "stage_b_pose_evaluator": "scripts/evaluate_stage_b_pose.py",
    }
    for source_name, relative_path in local_proxy_sources.items():
        source_file = _mapping(
            proxy_source_files.get(source_name),
            f"false_positive_proxy source file {source_name}",
        )
        tested_file = _mapping(
            tested_files.get(relative_path),
            f"tested source {relative_path}",
        )
        reported_path = Path(str(source_file.get("path", "")))
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_path",
            (
                reported_path.is_absolute()
                and reported_path.as_posix().endswith(f"/{relative_path}")
            ),
            True,
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_sha256",
            source_file.get("sha256"),
            tested_file.get("sha256"),
        )

    external_proxy_sources = {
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
        },
    }
    for source_name, expected in external_proxy_sources.items():
        source_file = _mapping(
            proxy_source_files.get(source_name),
            f"false_positive_proxy source file {source_name}",
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_path",
            source_file.get("path"),
            expected["path"],
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_sha256",
            source_file.get("sha256"),
            expected["sha256"],
        )
        _check(
            checks,
            f"false_positive_proxy_source_{source_name}_fixed_expected",
            source_file.get("expected_sha256"),
            expected["sha256"],
        )

    proxy_result_integrity = _mapping(
        false_positive_proxy.get("result_integrity"),
        "false_positive_proxy.result_integrity",
    )
    proxy_reference_failures = _mapping(
        proxy_result_integrity.get(
            "reference_resolution_failure_counts"
        ),
        (
            "false_positive_proxy.result_integrity."
            "reference_resolution_failure_counts"
        ),
    )
    for name in ("detection_frames", "cluster_frames"):
        _check(
            checks,
            f"false_positive_proxy_{name}",
            proxy_result_integrity.get(name),
            all_scans,
        )
    _check(
        checks,
        "false_positive_proxy_exact_result_stamp_join",
        proxy_result_integrity.get("exact_stamp_multiset_join"),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_detection_duplicate_stamps",
        proxy_result_integrity.get("detection_duplicate_stamps"),
        0,
    )
    _check(
        checks,
        "false_positive_proxy_cluster_duplicate_stamps",
        proxy_result_integrity.get("cluster_duplicate_stamps"),
        0,
    )
    _check(
        checks,
        "false_positive_proxy_resolved_reference_frames",
        proxy_result_integrity.get("resolved_reference_frames"),
        reference_scans,
    )
    expected_reference_fraction = (
        reference_scans / all_scans
        if isinstance(reference_scans, int)
        and not isinstance(reference_scans, bool)
        and isinstance(all_scans, int)
        and not isinstance(all_scans, bool)
        and all_scans > 0
        else None
    )
    _check(
        checks,
        "false_positive_proxy_reference_resolution_fraction",
        proxy_result_integrity.get("reference_resolution_fraction"),
        expected_reference_fraction,
    )
    _check(
        checks,
        "false_positive_proxy_join_failures",
        proxy_result_integrity.get("join_failure_counts"),
        {},
    )
    _check(
        checks,
        "false_positive_proxy_reference_resolution_failures",
        proxy_reference_failures,
        evaluation_reference_failures,
    )
    proxy_resolved_reference_frames = proxy_result_integrity.get(
        "resolved_reference_frames"
    )
    proxy_reference_failure_values = list(
        proxy_reference_failures.values()
    )
    proxy_reference_partition = (
        proxy_resolved_reference_frames
        + sum(proxy_reference_failure_values)
        if isinstance(proxy_resolved_reference_frames, int)
        and not isinstance(proxy_resolved_reference_frames, bool)
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
            for value in proxy_reference_failure_values
        )
        else None
    )
    _check(
        checks,
        "false_positive_proxy_reference_frame_partition",
        proxy_reference_partition,
        all_scans,
    )
    proxy_topic_counts = _mapping(
        proxy_result_integrity.get("topic_counts"),
        "false_positive_proxy.result_integrity.topic_counts",
    )
    for topic in (
        "/lidar_detection/vehicle_detections",
        "/lidar_detection/clustered_non_ground_points",
    ):
        _check(
            checks,
            f"false_positive_proxy_topic_count_{topic}",
            proxy_topic_counts.get(topic),
            all_scans,
        )

    proxy_reference_integrity = _mapping(
        false_positive_proxy.get("reference_integrity"),
        "false_positive_proxy.reference_integrity",
    )
    _check(
        checks,
        "false_positive_proxy_physical_scene_not_independently_verified",
        proxy_reference_integrity.get(
            "physical_scene_independently_verified"
        ),
        False,
    )
    _check(
        checks,
        "false_positive_proxy_telemetry_is_not_semantic_truth",
        proxy_reference_integrity.get(
            "telemetry_is_not_exhaustive_semantic_truth"
        ),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_reference_open_world_policy",
        proxy_reference_integrity.get("scene_label_policy"),
        "open_world_unresolved_outside_target",
    )
    _check(
        checks,
        "false_positive_proxy_reference_closed_world_not_assumed",
        proxy_reference_integrity.get(
            "closed_world_assumption_explicitly_declared"
        ),
        False,
    )
    _check(
        checks,
        "false_positive_proxy_reference_known_untracked_vehicle",
        proxy_reference_integrity.get(
            "known_untracked_observation_vehicle_present"
        ),
        True,
    )

    proxy_nominal = _mapping(
        false_positive_proxy.get("nominal"),
        "false_positive_proxy.nominal",
    )
    proxy_counts = _mapping(
        proxy_nominal.get("classification_counts"),
        "false_positive_proxy.nominal.classification_counts",
    )
    expected_count_keys = {
        "target_fragments",
        "definite_false_positive",
        "ambiguous",
        "unresolved",
        "unresolved_reference",
        "total",
    }
    _check(
        checks,
        "false_positive_proxy_classification_count_fields",
        sorted(proxy_counts),
        sorted(expected_count_keys),
    )
    candidate_detections = proxy_result_integrity.get(
        "candidate_detections"
    )
    _check(
        checks,
        "false_positive_proxy_candidate_partition_total",
        proxy_counts.get("total"),
        candidate_detections,
    )
    _check(
        checks,
        "false_positive_proxy_candidate_partition_sum",
        sum(
            int(proxy_counts.get(name, 0))
            for name in (
                "target_fragments",
                "definite_false_positive",
                "ambiguous",
                "unresolved",
                "unresolved_reference",
            )
            if isinstance(proxy_counts.get(name), int)
            and not isinstance(proxy_counts.get(name), bool)
        ),
        candidate_detections,
    )
    _check(
        checks,
        "false_positive_proxy_candidate_counts_nonnegative",
        all(
            isinstance(proxy_counts.get(name), int)
            and not isinstance(proxy_counts.get(name), bool)
            and proxy_counts.get(name) >= 0
            for name in expected_count_keys
        ),
        True,
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_reference_candidates",
        proxy_counts.get("unresolved_reference"),
        evaluation_unresolved_candidates.get("detections"),
    )
    _check(
        checks,
        "false_positive_proxy_semantic_fp_labels_absent_in_open_world",
        proxy_counts.get("definite_false_positive"),
        0,
    )

    proxy_frames = _frames_by_stamp(
        proxy_nominal, "false_positive_proxy.nominal"
    )
    evaluation_frames_by_stamp = _frames_by_stamp(
        evaluation, "evaluation"
    )
    _check(
        checks,
        "false_positive_proxy_frame_count",
        len(proxy_frames),
        all_scans,
    )
    _check(
        checks,
        "false_positive_proxy_frame_stamps",
        sorted(proxy_frames),
        sorted(evaluation_frames_by_stamp),
    )
    frame_label_counts = {
        "target_fragment": 0,
        "definite_false_positive": 0,
        "ambiguous": 0,
        "unresolved": 0,
        "unresolved_reference": 0,
    }
    frame_candidate_count = 0
    unresolved_reference_frames = 0
    for frame_index, stamp_ns in enumerate(sorted(proxy_frames)):
        frame = proxy_frames[stamp_ns]
        evaluation_frame = evaluation_frames_by_stamp.get(stamp_ns, {})
        expected_reference_resolved = evaluation_frame.get(
            "reference_resolved"
        )
        _check(
            checks,
            f"false_positive_proxy_frame_{frame_index}_resolved",
            frame.get("reference_resolved"),
            expected_reference_resolved,
        )
        _check(
            checks,
            (
                "false_positive_proxy_frame_"
                f"{frame_index}_reference_rejection_reason"
            ),
            frame.get("reference_rejection_reason"),
            evaluation_frame.get("rejection_reason"),
        )
        unresolved_reference_frames += int(
            frame.get("reference_resolved") is False
        )
        classifications = _sequence(
            frame.get("classifications"),
            (
                "false_positive_proxy.nominal.frames"
                f"[stamp={stamp_ns}].classifications"
            ),
        )
        frame_candidate_count += len(classifications)
        for candidate_index, raw_classification in enumerate(
            classifications
        ):
            classification = _mapping(
                raw_classification,
                (
                    "false_positive_proxy nominal classification "
                    f"{stamp_ns}:{candidate_index}"
                ),
            )
            label = classification.get("classification")
            _check(
                checks,
                (
                    "false_positive_proxy_frame_"
                    f"{frame_index}_candidate_{candidate_index}_label"
                ),
                label in frame_label_counts,
                True,
            )
            if label in frame_label_counts:
                frame_label_counts[str(label)] += 1
                if frame.get("reference_resolved") is False:
                    _check(
                        checks,
                        (
                            "false_positive_proxy_frame_"
                            f"{frame_index}_candidate_{candidate_index}_"
                            "unresolved_reference"
                        ),
                        label,
                        "unresolved_reference",
                    )
                else:
                    _check(
                        checks,
                        (
                            "false_positive_proxy_frame_"
                            f"{frame_index}_candidate_{candidate_index}_"
                            "not_unresolved_reference"
                        ),
                        label == "unresolved_reference",
                        False,
                    )
    _check(
        checks,
        "false_positive_proxy_frame_candidate_count",
        frame_candidate_count,
        candidate_detections,
    )
    for label, count_key in (
        ("target_fragment", "target_fragments"),
        ("definite_false_positive", "definite_false_positive"),
        ("ambiguous", "ambiguous"),
        ("unresolved", "unresolved"),
        ("unresolved_reference", "unresolved_reference"),
    ):
        _check(
            checks,
            f"false_positive_proxy_frame_partition_{label}",
            frame_label_counts[label],
            proxy_counts.get(count_key),
        )
    _check(
        checks,
        "false_positive_proxy_unresolved_reference_frames",
        unresolved_reference_frames,
        (
            all_scans - reference_scans
            if isinstance(all_scans, int)
            and not isinstance(all_scans, bool)
            and isinstance(reference_scans, int)
            and not isinstance(reference_scans, bool)
            else None
        ),
    )

    proxy_fp = _mapping(
        proxy_nominal.get("false_positive_proxy"),
        "false_positive_proxy.nominal.false_positive_proxy",
    )
    _check(
        checks,
        "false_positive_proxy_all_output_frame_denominator",
        proxy_fp.get("normalization_denominator_all_output_frames"),
        all_scans,
    )
    _check(
        checks,
        "false_positive_proxy_semantic_rate_unavailable",
        proxy_fp.get("semantic_false_positive_rate_available"),
        False,
    )
    _check(
        checks,
        "false_positive_proxy_semantic_rate_unavailable_reason",
        proxy_fp.get("unavailable_reason"),
        "outside-id10 candidates are not exhaustively labeled",
    )
    _check(
        checks,
        "false_positive_proxy_definite_count_not_claimed",
        proxy_fp.get("definite_detection_count"),
        None,
    )
    _check(
        checks,
        "false_positive_proxy_definite_rate_not_claimed",
        proxy_fp.get("definite_detections_per_all_output_frame"),
        None,
    )
    _check(
        checks,
        "false_positive_proxy_definite_scan_count_not_claimed",
        proxy_fp.get("scans_with_definite_false_positive"),
        None,
    )
    _check(
        checks,
        "false_positive_proxy_definite_scan_fraction_not_claimed",
        proxy_fp.get("scan_fraction_with_definite_false_positive"),
        None,
    )
    _check(
        checks,
        "false_positive_proxy_ambiguous_count",
        proxy_fp.get("ambiguous_detection_count"),
        proxy_counts.get("ambiguous"),
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_count",
        proxy_fp.get("unresolved_detection_count"),
        proxy_counts.get("unresolved"),
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_reason_bound",
        proxy_fp.get("unresolved_reason"),
        "known_untracked_observation_vehicle_present",
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_reference_count",
        proxy_fp.get("unresolved_reference_detection_count"),
        proxy_counts.get("unresolved_reference"),
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_reference_frame_count",
        proxy_fp.get("scans_with_unresolved_reference"),
        unresolved_reference_frames,
    )
    _check(
        checks,
        "false_positive_proxy_unresolved_reference_reason",
        proxy_fp.get("unresolved_reference_reason"),
        "reference_not_resolved",
    )
    _check(
        checks,
        "false_positive_proxy_upper_rate_not_claimed",
        proxy_fp.get("upper_bound_definite_plus_ambiguous_per_frame"),
        None,
    )
    _check(
        checks,
        "false_positive_proxy_lower_bound_not_claimed",
        proxy_fp.get("lower_bound_is_definite_only"),
        None,
    )
    proxy_fp_bins = _mapping(
        proxy_fp.get("by_detection_relative_x_bin_m"),
        (
            "false_positive_proxy.nominal.false_positive_proxy"
            ".by_detection_relative_x_bin_m"
        ),
    )
    _check(
        checks,
        "false_positive_proxy_no_semantic_fp_bins_in_open_world",
        proxy_fp_bins,
        {},
    )
    binned_definite_count = 0
    for bin_index, (bin_name, raw_bin) in enumerate(
        sorted(proxy_fp_bins.items())
    ):
        bin_report = _mapping(
            raw_bin,
            f"false_positive_proxy detection bin {bin_name}",
        )
        definite_count = bin_report.get(
            "definite_false_positive_detections"
        )
        if isinstance(definite_count, int) and not isinstance(
            definite_count, bool
        ):
            binned_definite_count += definite_count
        _check(
            checks,
            f"false_positive_proxy_bin_{bin_index}_rate_formula",
            bin_report.get("detections_per_all_output_frame"),
            (
                definite_count / all_scans
                if isinstance(definite_count, int)
                and not isinstance(definite_count, bool)
                and isinstance(all_scans, int)
                and all_scans > 0
                else None
            ),
        )
        bin_scans = bin_report.get(
            "scans_with_definite_false_positive"
        )
        _check(
            checks,
            f"false_positive_proxy_bin_{bin_index}_scan_count_in_denominator",
            (
                isinstance(bin_scans, int)
                and not isinstance(bin_scans, bool)
                and isinstance(all_scans, int)
                and 0 <= bin_scans <= all_scans
            ),
            True,
        )
        _check(
            checks,
            f"false_positive_proxy_bin_{bin_index}_scan_fraction_formula",
            bin_report.get("scan_fraction"),
            (
                bin_scans / all_scans
                if isinstance(bin_scans, int)
                and not isinstance(bin_scans, bool)
                and isinstance(all_scans, int)
                and all_scans > 0
                else None
            ),
        )
    _check(
        checks,
        "false_positive_proxy_binned_definite_partition",
        binned_definite_count,
        proxy_counts.get("definite_false_positive"),
    )

    proxy_sensitivity = _mapping(
        false_positive_proxy.get("sensitivity"),
        "false_positive_proxy.sensitivity",
    )
    expected_proxy_variants = {
        "nominal",
        "tighter_inflation",
        "looser_inflation",
        "tracked_pose_as_center",
    }
    _check(
        checks,
        "false_positive_proxy_sensitivity_variants",
        sorted(proxy_sensitivity),
        sorted(expected_proxy_variants),
    )
    for variant_name in sorted(expected_proxy_variants):
        variant = _mapping(
            proxy_sensitivity.get(variant_name),
            f"false_positive_proxy.sensitivity.{variant_name}",
        )
        variant_counts = _mapping(
            variant.get("classification_counts"),
            (
                "false_positive_proxy.sensitivity."
                f"{variant_name}.classification_counts"
            ),
        )
        _check(
            checks,
            f"false_positive_proxy_{variant_name}_count_fields",
            sorted(variant_counts),
            sorted(expected_count_keys),
        )
        _check(
            checks,
            f"false_positive_proxy_{variant_name}_candidate_total",
            variant_counts.get("total"),
            candidate_detections,
        )
        _check(
            checks,
            f"false_positive_proxy_{variant_name}_candidate_partition",
            sum(
                int(variant_counts.get(name, 0))
                for name in (
                    "target_fragments",
                    "definite_false_positive",
                    "ambiguous",
                    "unresolved",
                    "unresolved_reference",
                )
                if isinstance(variant_counts.get(name), int)
                and not isinstance(variant_counts.get(name), bool)
            ),
            candidate_detections,
        )
        _check(
            checks,
            (
                "false_positive_proxy_"
                f"{variant_name}_unresolved_reference_candidates"
            ),
            variant_counts.get("unresolved_reference"),
            evaluation_unresolved_candidates.get("detections"),
        )
        _check(
            checks,
            (
                "false_positive_proxy_"
                f"{variant_name}_semantic_fp_labels_absent"
            ),
            variant_counts.get("definite_false_positive"),
            0,
        )
        _check(
            checks,
            f"false_positive_proxy_{variant_name}_rate_not_claimed",
            variant.get(
                "definite_detections_per_all_output_frame"
            ),
            None,
        )

    replay_source = _mapping(
        replay_time.get("source_binding"),
        "replay_time.source_binding",
    )
    for evidence_name, relative_path in (
        (
            "vehicle_detection_node",
            "src/vehicle_detection_node.cpp",
        ),
        (
            "replay_epoch_guard",
            "include/lidar_detection/replay_epoch_guard.hpp",
        ),
    ):
        replay_file = _mapping(
            replay_source.get(evidence_name),
            f"replay_time source {evidence_name}",
        )
        tested_file = _mapping(
            tested_files.get(relative_path),
            f"tested source {relative_path}",
        )
        replay_path = Path(str(replay_file.get("path", "")))
        _check(
            checks,
            f"replay_time_{evidence_name}_path",
            (
                replay_path.is_absolute()
                and replay_path.as_posix().endswith(f"/{relative_path}")
            ),
            True,
        )
        _check(
            checks,
            f"replay_time_{evidence_name}_sha256",
            replay_file.get("sha256"),
            tested_file.get("sha256"),
        )
        _check(
            checks,
            f"replay_time_{evidence_name}_source_anchors",
            replay_file.get("all_anchor_checks_passed"),
            True,
        )
        anchor_checks = _mapping(
            replay_file.get("anchor_checks"),
            f"replay_time source {evidence_name}.anchor_checks",
        )
        _check(
            checks,
            f"replay_time_{evidence_name}_anchor_set_nonempty",
            bool(anchor_checks),
            True,
        )
        _check(
            checks,
            f"replay_time_{evidence_name}_all_anchors",
            all(value is True for value in anchor_checks.values()),
            True,
        )

    replay_requirements = _mapping(
        replay_time.get("requirements"),
        "replay_time.requirements",
    )
    _check(
        checks,
        "replay_time_minimum_slow_wait_ms",
        replay_requirements.get(
            "minimum_slow_odometry_wait_ms_strictly_greater_than"
        ),
        100.0,
    )
    _check(
        checks,
        "replay_time_minimum_internal_backward_jumps",
        replay_requirements.get(
            "minimum_loop_internal_backward_jumps"
        ),
        3,
    )
    _check(
        checks,
        "replay_time_timeout_clock_contract",
        replay_requirements.get("pending_timeout_clock"),
        "ROS_TIME",
    )
    lossless_reset = _mapping(
        replay_requirements.get("lossless_epoch_reset"),
        "replay_time.requirements.lossless_epoch_reset",
    )
    _check(
        checks,
        "replay_time_lossless_reset_discard_contract",
        lossless_reset.get(
            "pending_clouds_discarded_on_epoch_reset"
        ),
        0,
    )
    _check(
        checks,
        "replay_time_finalized_counter_required",
        lossless_reset.get(
            "pending_clouds_finalized_on_epoch_reset_field_required"
        ),
        True,
    )

    slow_replay = _mapping(
        replay_time.get("slow_replay"), "replay_time.slow_replay"
    )
    slow_bundles = _mapping(
        slow_replay.get("frame_bundles"),
        "replay_time.slow_replay.frame_bundles",
    )
    _at_least(
        checks,
        "replay_time_slow_complete_bundles",
        slow_bundles.get("complete_bundle_count"),
        1,
    )
    _at_least(
        checks,
        "replay_time_slow_processed_bundles",
        slow_bundles.get("processed_output_bundles"),
        1,
    )
    for name in (
        "exact_stage_b_output_publish_order",
        "header_stamp_sequences_match",
        "latency_topic_matches_diagnostic",
        "stage_a_processed_sets_matches_stage_b_input_and_output",
        "total_latency_topic_matches_diagnostic",
    ):
        _check(
            checks,
            f"replay_time_slow_{name}",
            slow_bundles.get(name),
            True,
        )
    slow_wait = _mapping(
        slow_bundles.get("odometry_wait_ms"),
        "replay_time.slow_replay.frame_bundles.odometry_wait_ms",
    )
    slow_wait_maximum = _finite(slow_wait.get("maximum"))
    _check(
        checks,
        "replay_time_slow_wait_exceeds_100_ms",
        slow_wait_maximum is not None and slow_wait_maximum > 100.0,
        True,
    )
    _check(
        checks,
        "replay_time_slow_wait_exercised",
        slow_replay.get("odometry_wait_exercised"),
        True,
    )
    _check(
        checks,
        "replay_time_slow_processed_outputs",
        slow_replay.get("processed_outputs_present"),
        True,
    )
    _check(
        checks,
        "replay_time_slow_temporal_counters_zero",
        slow_replay.get("temporal_counters_all_zero"),
        True,
    )
    _check(
        checks,
        "replay_time_slow_pending_depth_drained",
        slow_replay.get("final_pending_cloud_depth"),
        0,
    )
    slow_clock = _mapping(
        slow_replay.get("clock"), "replay_time.slow_replay.clock"
    )
    _check(
        checks,
        "replay_time_slow_no_backward_jump",
        slow_clock.get("internal_backward_jump_count"),
        0,
    )
    slow_ratio = _finite(
        slow_clock.get("record_to_net_ros_elapsed_ratio")
    )
    _check(
        checks,
        "replay_time_slow_record_to_ros_ratio",
        slow_ratio is not None and slow_ratio > 1.0,
        True,
    )

    replay_zero_safety_fields = (
        "frame_errors",
        "no_pose_frames",
        "odometry_frame_errors",
        "odometry_wait_timeouts",
        "pending_cloud_overflows",
        "pending_clouds_discarded_on_epoch_reset",
        "processing_errors",
    )
    slow_safety = _mapping(
        slow_replay.get("safety_counters"),
        "replay_time.slow_replay.safety_counters",
    )
    for name in replay_zero_safety_fields:
        item = _mapping(
            slow_safety.get(name),
            f"replay_time.slow_replay.safety_counters.{name}",
        )
        _check(
            checks,
            f"replay_time_slow_safety_{name}",
            item.get("all_zero"),
            True,
        )
    slow_finalized = _mapping(
        slow_safety.get(
            "pending_clouds_finalized_on_epoch_reset"
        ),
        (
            "replay_time.slow_replay.safety_counters."
            "pending_clouds_finalized_on_epoch_reset"
        ),
    )
    _check(
        checks,
        "replay_time_slow_finalized_field_complete",
        slow_finalized.get("field_present_on_every_diagnostic"),
        True,
    )
    _check(
        checks,
        "replay_time_slow_finalized_counter_zero",
        slow_finalized.get("final"),
        0,
    )

    loop_replay = _mapping(
        replay_time.get("loop_replay"), "replay_time.loop_replay"
    )
    loop_bundles = _mapping(
        loop_replay.get("frame_bundles"),
        "replay_time.loop_replay.frame_bundles",
    )
    _at_least(
        checks,
        "replay_time_loop_complete_bundles",
        loop_bundles.get("complete_bundle_count"),
        1,
    )
    _at_least(
        checks,
        "replay_time_loop_processed_bundles",
        loop_bundles.get("processed_output_bundles"),
        1,
    )
    for name in (
        "exact_stage_b_output_publish_order",
        "header_stamp_sequences_match",
        "latency_topic_matches_diagnostic",
        "stage_a_processed_sets_matches_stage_b_input_and_output",
        "total_latency_topic_matches_diagnostic",
    ):
        _check(
            checks,
            f"replay_time_loop_{name}",
            loop_bundles.get(name),
            True,
        )
    loop_pairing = _mapping(
        loop_replay.get("cluster_input_detection_output_pairing"),
        (
            "replay_time.loop_replay."
            "cluster_input_detection_output_pairing"
        ),
    )
    _check(
        checks,
        "replay_time_loop_cluster_output_bijection",
        loop_pairing.get("exact_ordered_bijection"),
        True,
    )
    _at_least(
        checks,
        "replay_time_loop_cluster_inputs",
        loop_pairing.get("cluster_inputs"),
        1,
    )
    _check(
        checks,
        "replay_time_loop_cluster_detection_count",
        loop_pairing.get("cluster_inputs"),
        loop_pairing.get("detection_outputs"),
    )
    loop_clock = _mapping(
        loop_replay.get("clock"), "replay_time.loop_replay.clock"
    )
    _at_least(
        checks,
        "replay_time_loop_internal_backward_jumps",
        loop_clock.get("internal_backward_jump_count"),
        3,
    )
    loop_resets = _mapping(
        loop_replay.get("ros_time_epoch_resets"),
        "replay_time.loop_replay.ros_time_epoch_resets",
    )
    _check(
        checks,
        "replay_time_loop_reset_matches_internal_jumps",
        loop_resets.get(
            "loop_interval_exactly_matches_internal_jumps"
        ),
        True,
    )
    _check(
        checks,
        "replay_time_loop_reset_delta",
        loop_resets.get("loop_interval_delta"),
        loop_clock.get("internal_backward_jump_count"),
    )
    _check(
        checks,
        "replay_time_loop_pending_depth_drained",
        loop_replay.get("final_pending_cloud_depth"),
        0,
    )
    loop_safety = _mapping(
        loop_replay.get("safety_counters"),
        "replay_time.loop_replay.safety_counters",
    )
    for name in replay_zero_safety_fields:
        item = _mapping(
            loop_safety.get(name),
            f"replay_time.loop_replay.safety_counters.{name}",
        )
        _check(
            checks,
            f"replay_time_loop_safety_{name}",
            item.get("all_zero"),
            True,
        )
    loop_finalized = _mapping(
        loop_replay.get(
            "pending_clouds_finalized_on_epoch_reset"
        ),
        (
            "replay_time.loop_replay."
            "pending_clouds_finalized_on_epoch_reset"
        ),
    )
    _check(
        checks,
        "replay_time_loop_finalized_field_monotonic",
        loop_finalized.get("field_present_and_monotonic"),
        True,
    )
    _check(
        checks,
        "replay_time_loop_all_epochs_reaccepted_path",
        loop_replay.get("all_epochs_reaccepted_path"),
        True,
    )
    _check(
        checks,
        "replay_time_loop_all_epochs_processed",
        loop_replay.get("all_epochs_have_processed_outputs"),
        True,
    )
    loop_epochs = _sequence(
        loop_replay.get("epochs"), "replay_time.loop_replay.epochs"
    )
    expected_epoch_count = (
        int(loop_clock["internal_backward_jump_count"]) + 1
        if isinstance(
            loop_clock.get("internal_backward_jump_count"), int
        )
        and not isinstance(
            loop_clock.get("internal_backward_jump_count"), bool
        )
        else None
    )
    _check(
        checks,
        "replay_time_loop_epoch_count",
        len(loop_epochs),
        expected_epoch_count,
    )
    for index, raw_epoch in enumerate(loop_epochs):
        epoch = _mapping(
            raw_epoch, f"replay_time.loop_replay.epochs[{index}]"
        )
        for name in (
            "reset_contract_passed",
            "path_reaccepted",
            "processed_outputs_present",
            "active_path_after_reaccept",
        ):
            _check(
                checks,
                f"replay_time_loop_epoch_{index}_{name}",
                epoch.get(name),
                True,
            )
        _check(
            checks,
            f"replay_time_loop_epoch_{index}_temporal_state_cleared",
            epoch.get("first_active_path_stamp_ns"),
            0,
        )
    cleanup = _mapping(
        loop_replay.get("foxglove_epoch_cleanup"),
        "replay_time.loop_replay.foxglove_epoch_cleanup",
    )
    _check(
        checks,
        "replay_time_foxglove_cleanup_exact",
        cleanup.get(
            "all_resets_have_exactly_one_deleteall_empty_pose_pair"
        ),
        True,
    )
    _check(
        checks,
        "replay_time_foxglove_cleanup_event_count",
        len(
            _sequence(
                cleanup.get("reset_events"),
                (
                    "replay_time.loop_replay."
                    "foxglove_epoch_cleanup.reset_events"
                ),
            )
        ),
        loop_clock.get("internal_backward_jump_count"),
    )
    for evidence_name, relative_path in (
        (
            "local_vehicle_pose_estimator",
            "src/vehicle_pose_estimator.cpp",
        ),
        (
            "local_vehicle_detection_node",
            "src/vehicle_detection_node.cpp",
        ),
    ):
        track_file = _mapping(
            source_files.get(evidence_name),
            f"track_reference source {evidence_name}",
        )
        tested_file = _mapping(
            tested_files.get(relative_path),
            f"tested source {relative_path}",
        )
        _check(
            checks,
            f"track_reference_{evidence_name}_path",
            (
                Path(str(track_file.get("path", ""))).is_absolute()
                and Path(str(track_file.get("path", "")))
                .as_posix()
                .endswith(f"/{relative_path}")
            ),
            True,
        )
        _check(
            checks,
            f"track_reference_{evidence_name}_sha256",
            track_file.get("sha256"),
            tested_file.get("sha256"),
        )

    unique_triplets = _sequence(
        track_reference.get("unique_triplets"),
        "track_reference.unique_triplets",
    )
    _check(
        checks,
        "track_reference_unique_report_count",
        len(unique_triplets),
        3,
    )
    occurrence_total = 0
    signatures: list[Any] = []
    for index, raw_triplet in enumerate(unique_triplets):
        triplet = _mapping(
            raw_triplet, f"track_reference.unique_triplets[{index}]"
        )
        occurrence = triplet.get("occurrence_count")
        if isinstance(occurrence, int) and not isinstance(occurrence, bool):
            occurrence_total += occurrence
        _at_least(
            checks,
            f"track_reference_triplet_{index}_occurrences",
            occurrence,
            1,
        )
        signatures.append(triplet.get("signature_sha256"))
        _check(
            checks,
            f"track_reference_triplet_{index}_signature_length",
            len(str(triplet.get("signature_sha256", ""))),
            64,
        )
        for name in (
            "equal_point_counts",
            "finite_xy",
            "all_paths_closed",
            "boundary_width_strictly_positive",
        ):
            _check(
                checks,
                f"track_reference_triplet_{index}_{name}",
                triplet.get(name),
                True,
            )
        point_counts = _mapping(
            triplet.get("point_counts"),
            f"track_reference.unique_triplets[{index}].point_counts",
        )
        _check(
            checks,
            f"track_reference_triplet_{index}_point_count_keys",
            sorted(point_counts),
            ["actual", "left", "right"],
        )
        _check(
            checks,
            f"track_reference_triplet_{index}_point_counts_equal",
            len(set(point_counts.values())),
            1,
        )
        for path_name in ("actual", "left", "right"):
            _at_least(
                checks,
                (
                    f"track_reference_triplet_{index}_"
                    f"{path_name}_point_count"
                ),
                point_counts.get(path_name),
                3,
            )
        boundary_width = _mapping(
            triplet.get("boundary_width_m"),
            (
                f"track_reference.unique_triplets[{index}]"
                ".boundary_width_m"
            ),
        )
        minimum_width = _finite(boundary_width.get("minimum"))
        _check(
            checks,
            f"track_reference_triplet_{index}_strict_minimum_width",
            minimum_width is not None and minimum_width > 0.0,
            True,
        )
        closures = _mapping(
            triplet.get("closure"),
            f"track_reference.unique_triplets[{index}].closure",
        )
        _check(
            checks,
            f"track_reference_triplet_{index}_closure_keys",
            sorted(closures),
            ["actual", "left", "midpoint", "right"],
        )
        for entity in ("actual", "midpoint", "left", "right"):
            closure = _mapping(
                closures.get(entity),
                (
                    f"track_reference.unique_triplets[{index}]"
                    f".closure.{entity}"
                ),
            )
            _check(
                checks,
                (
                    f"track_reference_triplet_{index}_{entity}"
                    "_closure"
                ),
                closure.get("closed"),
                True,
            )
        map_distances = _mapping(
            triplet.get("map_raw_xy_nearest_distance_m"),
            (
                f"track_reference.unique_triplets[{index}]"
                ".map_raw_xy_nearest_distance_m"
            ),
        )
        _check(
            checks,
            f"track_reference_triplet_{index}_map_entities",
            sorted(map_distances),
            ["actual", "left", "midpoint", "right"],
        )
        for entity in ("actual", "midpoint", "left", "right"):
            distances = _mapping(
                map_distances.get(entity),
                (
                    f"track_reference.unique_triplets[{index}]"
                    f".map_raw_xy_nearest_distance_m.{entity}"
                ),
            )
            _at_most(
                checks,
                (
                    f"track_reference_triplet_{index}_{entity}"
                    "_map_median_m"
                ),
                distances.get("median"),
                2.0,
            )
            _at_most(
                checks,
                (
                    f"track_reference_triplet_{index}_{entity}"
                    "_map_p95_m"
                ),
                distances.get("p95"),
                10.0,
            )
    _check(
        checks,
        "track_reference_occurrence_total",
        occurrence_total,
        168,
    )
    _check(
        checks,
        "track_reference_unique_signatures",
        len(set(signatures)),
        3,
    )

    test_counts = _mapping(
        test_evidence.get("counts"), "test_evidence.counts"
    )
    default_counts = _mapping(
        test_counts.get("default"), "test_evidence.counts.default"
    )
    opt_in_counts = _mapping(
        test_counts.get("opt_in"), "test_evidence.counts.opt_in"
    )
    for field in ("failures", "errors", "disabled"):
        _check(
            checks,
            f"default_test_{field}",
            default_counts.get(field),
            0,
        )
    _at_least(
        checks,
        "default_test_count",
        default_counts.get("tests"),
        1,
    )
    _check(
        checks,
        "default_tests_accounted",
        default_counts.get("passed", 0)
        + default_counts.get("failures", 0)
        + default_counts.get("errors", 0)
        + default_counts.get("skipped", 0)
        + default_counts.get("disabled", 0),
        default_counts.get("tests"),
    )
    for field in ("failures", "errors", "skipped", "disabled"):
        _check(
            checks,
            f"real_map_opt_in_{field}",
            opt_in_counts.get(field),
            0,
        )
    _at_least(
        checks,
        "real_map_opt_in_test_count",
        opt_in_counts.get("tests"),
        1,
    )
    _check(
        checks,
        "real_map_opt_in_tests_accounted",
        opt_in_counts.get("passed"),
        opt_in_counts.get("tests"),
    )
    default_suite = _mapping(
        test_evidence.get("default_suite"),
        "test_evidence.default_suite",
    )
    _check(
        checks,
        "default_test_missing_suites",
        default_suite.get("missing_suites"),
        [],
    )
    _check(
        checks,
        "default_test_unexpected_results",
        default_suite.get("unexpected_result_files"),
        [],
    )
    _check(
        checks,
        "default_stage_b_skip_contract",
        default_suite.get("stage_b_skip_contract_passed"),
        True,
    )
    _check(
        checks,
        "default_unexpected_skipped_tests",
        default_suite.get("unexpected_skipped_test_names"),
        [],
    )
    _check(
        checks,
        "default_invalid_stage_c_optional_skip_suites",
        default_suite.get("invalid_stage_c_optional_skip_suites"),
        [],
    )
    real_map_opt_in = _mapping(
        test_evidence.get("real_map_opt_in"),
        "test_evidence.real_map_opt_in",
    )
    dedicated_status = str(
        real_map_opt_in.get("dedicated_status", "")
    ).lower()
    _check(
        checks,
        "real_map_dedicated_status",
        dedicated_status in {"pass", "passed"},
        True,
    )
    _check(
        checks,
        "real_map_dedicated_execution_completed",
        real_map_opt_in.get("dedicated_execution_completed"),
        True,
    )
    test_map = _mapping(
        test_evidence.get("map"), "test_evidence.map"
    )
    _check(
        checks,
        "test_evidence_map_expected_sha256",
        test_map.get("expected_sha256"),
        EXPECTED_MAP_SHA256,
    )
    _check(
        checks,
        "test_evidence_map_actual_sha256",
        test_map.get("actual_sha256"),
        EXPECTED_MAP_SHA256,
    )
    _check(
        checks,
        "test_evidence_map_sha256_matches",
        test_map.get("sha256_matches"),
        True,
    )
    expected_external = EXTERNAL_PROVENANCE_CONTRACT
    for repository_name in (
        "race_common",
        "race_metadata",
        "perception_ws",
    ):
        _check(
            checks,
            f"{repository_name}_head",
            external_provenance.get(repository_name, {}).get("head"),
            expected_external[repository_name]["head"],
        )
    _check(
        checks,
        "race_metadata_extrinsics_urdf_sha256",
        external_provenance.get("race_metadata", {})
        .get("extrinsics_urdf", {})
        .get("sha256"),
        expected_external["race_metadata"]["extrinsics_urdf"]["sha256"],
    )
    _check(
        checks,
        "race_common_boundary_publisher_sha256",
        external_provenance.get("race_common", {})
        .get("boundary_publisher", {})
        .get("sha256"),
        expected_external["race_common"]["boundary_publisher"]["sha256"],
    )
    _check(
        checks,
        "race_metadata_visual_mesh_sha256",
        external_provenance.get("race_metadata", {})
        .get("visual_envelope_mesh", {})
        .get("sha256"),
        expected_external["race_metadata"]["visual_envelope_mesh"][
            "sha256"
        ],
    )
    _check(
        checks,
        "visual_dimensions_are_raw_mesh_prior_not_runtime_geometry",
        external_provenance.get("race_metadata", {})
        .get("visual_envelope_mesh", {})
        .get("prior_kind"),
        (
            "raw visual-mesh axis-span prior; not runtime-transformed "
            "envelope, collision geometry, or surveyed body truth"
        ),
    )
    _check(
        checks,
        "perception_decoder_sha256",
        external_provenance.get("perception_ws", {})
        .get("decoder", {})
        .get("sha256"),
        expected_external["perception_ws"]["decoder"]["sha256"],
    )
    _check(
        checks,
        "perception_decode_config_sha256",
        external_provenance.get("perception_ws", {})
        .get("decode_config", {})
        .get("sha256"),
        expected_external["perception_ws"]["decode_config"]["sha256"],
    )
    _check(
        checks,
        "perception_decoder_reuse_contract",
        external_provenance.get("perception_ws", {}).get(
            "reuse_contract"
        ),
        expected_external["perception_ws"]["reuse_contract"],
    )
    actual_small_gicp = _mapping(
        external_provenance.get("perception_ws", {}).get("small_gicp"),
        "external_provenance.perception_ws.small_gicp",
    )
    expected_small_gicp = expected_external["perception_ws"]["small_gicp"]
    for name in (
        "parent_gitlink_path",
        "parent_gitlink_head",
        "source_checkout",
        "checkout_head",
        "checkout_clean",
        "install_prefix",
    ):
        _check(
            checks,
            f"small_gicp_contract_{name}",
            actual_small_gicp.get(name),
            expected_small_gicp[name],
        )
    for section in (
        "consumer",
        "config_files",
        "installed_headers",
        "source_headers",
        "library",
        "producer",
    ):
        _check(
            checks,
            f"small_gicp_contract_{section}",
            actual_small_gicp.get(section),
            expected_small_gicp[section],
        )
    for artifact_name, expected_artifact in expected_external[
        "data_artifacts"
    ].items():
        actual_artifact = external_provenance.get(
            "data_artifacts", {}
        ).get(artifact_name, {})
        _check(
            checks,
            f"{artifact_name}_sha256",
            actual_artifact.get("sha256"),
            expected_artifact["sha256"],
        )
        _check(
            checks,
            f"{artifact_name}_size_bytes",
            actual_artifact.get("size_bytes"),
            expected_artifact["size_bytes"],
        )
    raw_configuration = _mapping(
        raw_observability.get("configuration"),
        "raw_observability.configuration",
    )
    extrinsics = _mapping(
        raw_configuration.get("race_common_extrinsics"),
        "raw_observability.configuration.race_common_extrinsics",
    )
    _check(
        checks,
        "three_race_common_extrinsics_present",
        sorted(extrinsics),
        [
            "/luminar_front/points",
            "/luminar_left/points",
            "/luminar_right/points",
        ],
    )
    return checks


def _current_result_binding(report: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return _mapping(report.get("result_binding"), f"{name}.result_binding")


def _current_evidence_identity(
    report: Mapping[str, Any], name: str
) -> Mapping[str, Any]:
    return _mapping(
        report.get("_evidence_file_identity"),
        f"{name}._evidence_file_identity",
    )


def _check_current_raw_authentic_contract(
    checks: dict[str, dict[str, Any]],
    raw: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    capture: Mapping[str, Any],
    *,
    external_raw: Mapping[str, Any],
    external_decoded: Mapping[str, Any],
) -> None:
    """Fail closed on the schema-3 Stage-A-authentic visibility boundary."""

    qualification = _mapping(
        raw.get("visibility_qualification"),
        "raw_observability.visibility_qualification",
    )
    _check(
        checks,
        "raw_authentic_visibility_mode",
        qualification.get("mode"),
        "stage-a-authentic",
    )
    _check(
        checks,
        "raw_authentic_conditional_denominator",
        qualification.get("conditional_denominator"),
        "S_visible",
    )
    _check(
        checks,
        "raw_authentic_figure_11_denominator_unchanged",
        qualification.get("figure_11_denominator_unchanged"),
        "S_ref",
    )
    _check(
        checks,
        "raw_authentic_offline_only",
        qualification.get("offline_evaluation_only"),
        True,
    )
    _check(
        checks,
        "raw_authentic_online_detector_uses_no_ground_truth",
        qualification.get("online_detector_uses_ground_truth"),
        False,
    )
    _check(
        checks,
        "raw_authentic_report_not_acceptance_gate",
        raw.get("acceptance_gated"),
        False,
    )

    raw_configuration = _mapping(
        raw.get("configuration"), "raw_observability.configuration"
    )
    _check(
        checks,
        "raw_authentic_configuration_frozen",
        dict(raw_configuration),
        CURRENT_RAW_AUTHENTIC_CONFIGURATION,
    )
    authentic_configuration = _mapping(
        raw_configuration.get("stage_a_authentic_visibility"),
        "raw_observability.configuration.stage_a_authentic_visibility",
    )
    _check(
        checks,
        "raw_authentic_config_mode",
        authentic_configuration.get("mode"),
        "stage-a-authentic",
    )
    _check(
        checks,
        "raw_authentic_deskew_reference",
        authentic_configuration.get("deskew_reference"),
        "scan_end",
    )
    _check(
        checks,
        "raw_authentic_target_roi_time",
        authentic_configuration.get("target_roi_time"),
        "per_point_capture_time",
    )

    capture_identity = _current_evidence_identity(
        capture, "capture_report"
    )
    authority = _mapping(
        raw.get("stage_a_capture_authority"),
        "raw_observability.stage_a_capture_authority",
    )
    _check(checks, "raw_authority_schema", authority.get("schema_version"), 1)
    _check(
        checks,
        "raw_authority_artifact",
        authority.get("artifact_kind"),
        "stage_b_window_replay_capture_report",
    )
    _check(
        checks,
        "raw_authority_binding_kind",
        authority.get("binding_kind"),
        "accepted_stage_b_window_capture_report",
    )
    _check(checks, "raw_authority_capture_accepted", authority.get("accepted"), True)
    _check(
        checks,
        "raw_authority_capture_status",
        authority.get("execution_status"),
        "CAPTURE_COMPLETE",
    )
    _check(
        checks,
        "raw_authority_capture_path",
        authority.get("capture_report_path"),
        capture_identity.get("path"),
    )
    _check(
        checks,
        "raw_authority_capture_sha256",
        authority.get("capture_report_sha256"),
        capture_identity.get("sha256"),
    )
    _check(
        checks,
        "raw_authority_output_bag",
        authority.get("output_bag"),
        capture.get("output_bag"),
    )
    _check(
        checks,
        "raw_authority_raw_bag",
        authority.get("raw_bag"),
        external_raw.get("path"),
    )
    _check(
        checks,
        "raw_authority_decoded_bag",
        authority.get("decoded_bag"),
        external_decoded.get("path"),
    )
    runtime_authority = _mapping(
        authority.get("stage_a_runtime_authority"),
        "raw_observability.stage_a_capture_authority.stage_a_runtime_authority",
    )
    _check(
        checks,
        "raw_stage_a_runtime_authoritative",
        runtime_authority.get("authoritative"),
        True,
    )
    reconstruction = _mapping(
        runtime_authority.get("configured_reconstruction"),
        "raw Stage-A configured reconstruction",
    )
    _check(
        checks,
        "raw_authority_stage_a_stamp_mode",
        reconstruction.get("stage_a_stamp_mode"),
        "scan_end",
    )
    _check(
        checks,
        "raw_authority_motion_compensation",
        reconstruction.get("motion_compensation_enabled"),
        True,
    )
    capture_runtime = _mapping(
        capture.get("runtime_binding"), "capture.runtime_binding"
    )
    capture_stage_a_config = _mapping(
        capture_runtime.get("segmentation_config"),
        "capture segmentation config",
    )
    authority_stage_a_config = _mapping(
        runtime_authority.get("segmentation_config"),
        "raw authority segmentation config",
    )
    _check(
        checks,
        "raw_authority_segmentation_config_sha256",
        authority_stage_a_config.get("sha256"),
        capture_stage_a_config.get("sha256"),
    )
    capture_executables = _mapping(
        _mapping(
            capture_runtime.get("runtime_package"),
            "capture runtime package",
        ).get("executables"),
        "capture runtime executables",
    )
    authority_executable = _mapping(
        runtime_authority.get("segmentation_executable"),
        "raw authority segmentation executable",
    )
    _check(
        checks,
        "raw_authority_segmentation_executable_sha256",
        authority_executable.get("sha256"),
        _mapping(
            capture_executables.get("segmentation_node"),
            "capture segmentation executable",
        ).get("sha256"),
    )
    authority_overrides = _mapping(
        runtime_authority.get("stage_a_parameter_overrides"),
        "raw authority Stage-A overrides",
    )
    _check(
        checks,
        "raw_authority_override_does_not_change_authentic_boundary",
        authority_overrides.get("raw_authentic_boundary_affected"),
        False,
    )

    frames = _sequence(raw.get("frames"), "raw_observability.frames")
    evaluation_frames = _frames_by_stamp(evaluation, "evaluation")
    boolean_fields = (
        "S_all",
        "S_ref",
        "S_geom",
        "S_decoded_complete",
        "S_raw",
        "S_authentic_complete",
        "S_visible",
    )
    bool_fields_valid = True
    set_relations_valid = True
    visibility_definition_valid = True
    stamps: set[int] = set()
    authentic_complete_count = 0
    visible_count = 0
    minimum_points = _mapping(
        raw_configuration.get("roi"), "raw_observability.configuration.roi"
    ).get("minimum_visibility_points")
    minimum_rms = _finite(
        _mapping(
            raw_configuration.get("roi"),
            "raw_observability.configuration.roi",
        ).get("minimum_noncollinear_transverse_rms_m")
    )
    for index, raw_frame in enumerate(frames):
        frame = _mapping(raw_frame, f"raw_observability.frames[{index}]")
        stamp = frame.get("stamp_ns")
        if not isinstance(stamp, int) or isinstance(stamp, bool):
            bool_fields_valid = False
        else:
            stamps.add(stamp)
        if any(not isinstance(frame.get(field), bool) for field in boolean_fields):
            bool_fields_valid = False
            continue
        authentic_complete = frame["S_authentic_complete"]
        visible = frame["S_visible"]
        authentic_complete_count += int(authentic_complete)
        visible_count += int(visible)
        set_relations_valid = set_relations_valid and (
            (not frame["S_ref"] or frame["S_all"])
            and (not frame["S_decoded_complete"] or frame["S_ref"])
            and (not frame["S_raw"] or frame["S_decoded_complete"])
            and (not authentic_complete or frame["S_decoded_complete"])
            and (not visible or authentic_complete)
        )
        points = frame.get("stage_a_authentic_roi_points")
        transverse_rms = _finite(
            frame.get("noncollinear_transverse_rms_m")
        )
        expected_visible = (
            authentic_complete
            and isinstance(minimum_points, int)
            and not isinstance(minimum_points, bool)
            and isinstance(points, int)
            and not isinstance(points, bool)
            and points >= minimum_points
            and minimum_rms is not None
            and transverse_rms is not None
            and transverse_rms >= minimum_rms
        )
        visibility_definition_valid = visibility_definition_valid and (
            visible == expected_visible
            and (
                (
                    isinstance(points, int)
                    and not isinstance(points, bool)
                    and points >= 0
                )
                if authentic_complete
                else points is None
            )
            and (
                (
                    frame.get("noncollinear_transverse_rms_m") is None
                    if points == 0
                    else transverse_rms is not None
                )
                if authentic_complete
                else frame.get("noncollinear_transverse_rms_m") is None
            )
        )
    _check(checks, "raw_authentic_frame_count", len(frames), 600)
    _check(checks, "raw_authentic_frame_boolean_fields", bool_fields_valid, True)
    _check(checks, "raw_authentic_frame_set_relations", set_relations_valid, True)
    _check(
        checks,
        "raw_authentic_visibility_definition",
        visibility_definition_valid,
        True,
    )
    _check(
        checks,
        "raw_authentic_stamp_set_matches_evaluation",
        sorted(stamps),
        sorted(evaluation_frames),
    )
    aggregate = _mapping(raw.get("aggregate"), "raw_observability.aggregate")
    authentic_aggregate = _mapping(
        aggregate.get("stage_a_authentic_visibility"),
        "raw_observability.aggregate.stage_a_authentic_visibility",
    )
    _check(
        checks,
        "raw_authentic_complete_count",
        authentic_aggregate.get("S_authentic_complete"),
        authentic_complete_count,
    )
    _check(
        checks,
        "raw_authentic_visible_count",
        authentic_aggregate.get("S_visible"),
        visible_count,
    )


def _check_current_target_lineage_contract(
    checks: dict[str, dict[str, Any]],
    lineage: Mapping[str, Any],
    raw: Mapping[str, Any],
    proxy: Mapping[str, Any],
    capture: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    external_raw: Mapping[str, Any],
    external_decoded: Mapping[str, Any],
) -> None:
    """Validate exact-label Stage-A-to-B retention without semantic overclaim."""

    _check(checks, "lineage_schema", lineage.get("schema_version"), 2)
    _check(
        checks,
        "lineage_artifact_kind",
        lineage.get("artifact_kind"),
        "stage_b_target_lineage_audit",
    )
    contract = _mapping(lineage.get("contract"), "target_lineage.contract")
    _check(
        checks,
        "lineage_offline_scope",
        contract.get("scope"),
        "OFFLINE_TARGET_LINEAGE_AUDIT",
    )
    _check(
        checks,
        "lineage_runtime_unchanged",
        contract.get("runtime_or_configuration_changed"),
        False,
    )
    _check(checks, "lineage_gt_not_used_online", contract.get("gt_used_online"), False)
    _check(
        checks,
        "lineage_broad_cartesian_not_semantic_truth",
        contract.get("broad_cartesian_association_is_semantic_truth"),
        False,
    )
    _check(
        checks,
        "lineage_no_target_count_or_direction_cap",
        contract.get("target_count_or_direction_cap_added"),
        False,
    )
    _check(
        checks,
        "lineage_exact_cluster_label_identity",
        contract.get("stage_a_to_stage_b_identity"),
        "exact_cluster_label",
    )
    _check(
        checks,
        "lineage_truth_source",
        lineage.get("truth_source"),
        "raw_reference_bag",
    )
    limitations = _sequence(
        lineage.get("limitations"), "target_lineage.limitations"
    )
    _check(
        checks,
        "lineage_cybertruck_not_truth",
        (
            "The Cybertruck has no truth and is never classified as a false "
            "positive by this audit."
        ) in limitations,
        True,
    )

    lineage_configuration = _mapping(
        lineage.get("configuration"), "target_lineage.configuration"
    )
    _check(
        checks,
        "lineage_configuration_frozen",
        dict(lineage_configuration),
        CURRENT_TARGET_LINEAGE_CONFIGURATION,
    )

    lineage_inputs = _mapping(
        lineage.get("inputs"), "target_lineage.inputs"
    )
    raw_identity = _current_evidence_identity(raw, "raw_observability")
    proxy_identity = _current_evidence_identity(proxy, "false_positive_proxy")
    capture_identity = _current_evidence_identity(capture, "capture_report")
    manifest_identity = _current_evidence_identity(manifest, "result_manifest")
    result_bag_path = _mapping(
        manifest.get("result_bag"), "result_manifest.result_bag"
    ).get("path")
    for check_name, actual, expected in (
        ("lineage_input_raw_report", lineage_inputs.get("raw_observability_report"), raw_identity.get("path")),
        ("lineage_input_fp_report", lineage_inputs.get("stage_b_fp_evidence"), proxy_identity.get("path")),
        ("lineage_input_capture_report", lineage_inputs.get("capture_report"), capture_identity.get("path")),
        ("lineage_input_manifest", lineage_inputs.get("result_manifest"), manifest_identity.get("path")),
        ("lineage_input_result_bag", lineage_inputs.get("stage_b_result_bag"), result_bag_path),
        ("lineage_input_raw_bag", lineage_inputs.get("raw_reference_bag"), external_raw.get("path")),
    ):
        _check(checks, check_name, actual, expected)

    declared_identities = _mapping(
        lineage.get("input_artifact_identities"),
        "target_lineage.input_artifact_identities",
    )
    live_input_identities = {
        "stage_b_fp_evidence": proxy_identity,
        "raw_observability_report": raw_identity,
        "result_manifest": manifest_identity,
        "capture_report": capture_identity,
    }
    _check(
        checks,
        "lineage_input_artifact_identity_set",
        sorted(declared_identities),
        sorted(live_input_identities),
    )
    for name, live_identity in live_input_identities.items():
        declared = _mapping(
            declared_identities.get(name),
            f"target_lineage.input_artifact_identities.{name}",
        )
        input_path = lineage_inputs.get(name)
        _check(
            checks,
            f"lineage_{name}_identity_path_matches_input",
            declared.get("path"),
            input_path,
        )
        _check(
            checks,
            f"lineage_{name}_identity_path_live",
            declared.get("path"),
            live_identity.get("path"),
        )
        _check(
            checks,
            f"lineage_{name}_identity_size_live",
            declared.get("size_bytes"),
            live_identity.get("size_bytes"),
        )
        _check(
            checks,
            f"lineage_{name}_identity_sha256_live",
            declared.get("sha256"),
            live_identity.get("sha256"),
        )

    integrity = _mapping(
        lineage.get("integrity"), "target_lineage.integrity"
    )
    for field in (
        "canonical_binding_validated",
        "exact_stamp_join",
        "detection_fixed_geometry_config_equal",
        "detection_fp_label_multiset_equal",
        "primary_lineage_point_time_truth_complete",
        "runtime_diagnostics_config_equal",
    ):
        _check(checks, f"lineage_integrity_{field}", integrity.get(field), True)
    _check(
        checks,
        "lineage_integrity_manifest_path",
        integrity.get("canonical_result_manifest"),
        manifest_identity.get("path"),
    )
    for field in (
        "clustered_cloud_frames",
        "detection_cloud_frames",
        "fp_evidence_frames",
        "raw_observability_frames",
        "vehicle_detection_diagnostic_frames",
    ):
        _check(checks, f"lineage_integrity_{field}", integrity.get(field), 600)
    cohort = _mapping(
        integrity.get("capture_semantic_cohort"),
        "target_lineage.integrity.capture_semantic_cohort",
    )
    _check(checks, "lineage_capture_frame_count", cohort.get("frame_count"), 600)
    _check(checks, "lineage_capture_window_count", cohort.get("window_count"), 5)
    _check(
        checks,
        "lineage_capture_expected_frames",
        cohort.get("window_expected_frame_total"),
        600,
    )
    _check(
        checks,
        "lineage_capture_topic_counts_equal",
        cohort.get("required_topic_counts_equal"),
        True,
    )
    _check(
        checks,
        "lineage_capture_inputs_equal",
        cohort.get("raw_decoded_timing_inputs_equal"),
        True,
    )
    raw_authority = _mapping(
        integrity.get("raw_truth_authority"),
        "target_lineage.integrity.raw_truth_authority",
    )
    _check(checks, "lineage_raw_authority_path", raw_authority.get("path"), external_raw.get("path"))
    _check(checks, "lineage_raw_authority_sha256", raw_authority.get("sha256"), external_raw.get("sha256"))
    _check(checks, "lineage_decoded_authority_path", raw_authority.get("decoded_source_path"), external_decoded.get("path"))
    for field in (
        "all_upstream_paths_equal",
        "decoded_source_paths_equal",
        "result_stamp_source_equal",
        "target_id_equal",
    ):
        _check(checks, f"lineage_raw_authority_{field}", raw_authority.get(field), True)
    independent = _mapping(
        integrity.get("independently_recomputed_result_binding"),
        "target_lineage independently recomputed result binding",
    )
    _check(
        checks,
        "lineage_recomputed_semantic_contract",
        independent.get("recomputed_semantic_contract_equal"),
        True,
    )
    _check(
        checks,
        "lineage_topic_semantic_digests",
        independent.get("lineage_topic_semantic_digests_equal"),
        True,
    )
    actual_result = _mapping(
        independent.get("actual_result_bag_identity"),
        "target_lineage actual result bag identity",
    )
    _check(checks, "lineage_result_bag_identity_path", actual_result.get("path"), result_bag_path)
    _check(
        checks,
        "lineage_result_bag_identity_sha256",
        actual_result.get("aggregate_sha256"),
        _current_result_binding(manifest, "result_manifest").get("aggregate_sha256"),
    )

    lineage_frames = _sequence(lineage.get("frames"), "target_lineage.frames")
    raw_frames = _frames_by_stamp(raw, "raw_observability")
    stamps: set[int] = set()
    frame_contract_valid = True
    visible_count = 0
    a_label_count = 0
    b_family_count = 0
    point_time_complete_count = 0
    broad_substitution_count = 0
    for index, raw_frame in enumerate(lineage_frames):
        frame = _mapping(raw_frame, f"target_lineage.frames[{index}]")
        stamp = frame.get("stamp_ns")
        if not isinstance(stamp, int) or isinstance(stamp, bool) or stamp not in raw_frames:
            frame_contract_valid = False
            continue
        stamps.add(stamp)
        source_visibility = _mapping(
            frame.get("source_stage_a_authentic_visibility"),
            f"target_lineage.frames[{index}].source_stage_a_authentic_visibility",
        )
        lineage_visibility = _mapping(
            frame.get("lineage_visibility"),
            f"target_lineage.frames[{index}].lineage_visibility",
        )
        clustered_visibility = _mapping(
            frame.get("stage_a_clustered_visibility"),
            f"target_lineage.frames[{index}].stage_a_clustered_visibility",
        )
        raw_frame = raw_frames[stamp]
        source_complete = source_visibility.get("complete")
        source_visible = source_visibility.get("visible")
        a_label = frame.get("stage_a_label_present")
        b_family = frame.get("target_family_any_label_emitted")
        broad_substitution = frame.get(
            "broad_association_substituted_exact_label_miss"
        )
        frame_contract_valid = frame_contract_valid and (
            source_visibility.get("available") is True
            and isinstance(source_complete, bool)
            and isinstance(source_visible, bool)
            and source_complete == raw_frame.get("S_authentic_complete")
            and source_visible == raw_frame.get("S_visible")
            and lineage_visibility.get("denominator_source")
            == "stage_a_authentic_S_visible"
            and lineage_visibility.get("resolved") == source_complete
            and lineage_visibility.get("visible") == source_visible
            and isinstance(a_label, bool)
            and isinstance(b_family, bool)
            and (not b_family or a_label)
            and isinstance(broad_substitution, bool)
        )
        if source_visible:
            visible_count += 1
            a_label_count += int(a_label is True)
            b_family_count += int(b_family is True)
            point_time_complete_count += int(
                clustered_visibility.get("point_time_truth_complete") is True
            )
            broad_substitution_count += int(broad_substitution is True)
    _check(checks, "lineage_frame_count", len(lineage_frames), 600)
    _check(checks, "lineage_frame_contract", frame_contract_valid, True)
    _check(
        checks,
        "lineage_stamp_set_matches_raw",
        sorted(stamps),
        sorted(raw_frames),
    )

    aggregate = _mapping(lineage.get("aggregate"), "target_lineage.aggregate")
    _check(checks, "lineage_aggregate_frames", aggregate.get("frames"), 600)
    _check(checks, "lineage_visible_frames", aggregate.get("lineage_visible_frames"), visible_count)
    _check(checks, "lineage_a_label_frames", aggregate.get("a_label_present_given_lineage_visible"), a_label_count)
    _check(checks, "lineage_b_family_frames", aggregate.get("target_family_any_label_given_lineage_visible"), b_family_count)
    _check(checks, "lineage_point_time_complete_frames", aggregate.get("point_time_truth_complete_given_lineage_visible"), point_time_complete_count)
    _check(checks, "lineage_point_time_complete_denominator", aggregate.get("point_time_truth_complete_primary_denominator_frames"), visible_count)
    _check(
        checks,
        "lineage_all_visible_frames_point_time_complete",
        point_time_complete_count,
        visible_count,
    )
    _check(checks, "lineage_broad_cartesian_substitution_count", aggregate.get("broad_cartesian_substitution_of_exact_label_miss"), broad_substitution_count)
    _check(
        checks,
        "lineage_broad_cartesian_substitution_forbidden",
        aggregate.get("broad_cartesian_substitution_of_exact_label_miss"),
        0,
    )
    _check(checks, "lineage_broad_cartesian_not_truth_count", aggregate.get("broad_cartesian_match_while_raw_not_visible"), 0)
    _check(checks, "lineage_denominator_source", aggregate.get("lineage_denominator_source_counts"), {"stage_a_authentic_S_visible": 600})
    source_aggregate = _mapping(
        aggregate.get("source_stage_a_authentic_visibility"),
        "target_lineage.aggregate.source_stage_a_authentic_visibility",
    )
    _check(checks, "lineage_authentic_available_frames", source_aggregate.get("available_frames"), 600)
    _check(checks, "lineage_authentic_visible_frames", source_aggregate.get("visible_frames"), visible_count)
    _check(
        checks,
        "lineage_a_label_partition",
        aggregate.get("a_label_absent_given_lineage_visible"),
        visible_count - a_label_count,
    )
    _check(
        checks,
        "lineage_b_drop_partition",
        aggregate.get("target_family_b_drop_given_a_label"),
        a_label_count - b_family_count,
    )
    computed_retention = (
        b_family_count / a_label_count if a_label_count else None
    )
    _check(
        checks,
        "lineage_conditional_retention_recomputed",
        aggregate.get("target_family_any_label_rate_given_a_label"),
        computed_retention,
    )
    _at_least(
        checks,
        "lineage_conditional_retention",
        computed_retention,
        CURRENT_TARGET_LINEAGE_RETENTION_THRESHOLD,
    )


def _nms_witness_evaluation_binding(
    witness: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    association_gate_m: float,
) -> dict[str, bool]:
    """Bind schema-3 NMS witness rows to the live evaluation frame data."""

    result = {
        "stamp_order": False,
        "candidate_counts": False,
        "reference_resolution": False,
        "detection_reference_partition": False,
        "known_target_indices": False,
    }
    witness_frames = witness.get("frames")
    evaluation_frames = evaluation.get("frames")
    if not isinstance(witness_frames, list) or not isinstance(
        evaluation_frames, list
    ):
        return result

    witness_stamps = [
        frame.get("stamp_ns") if isinstance(frame, dict) else None
        for frame in witness_frames
    ]
    evaluation_stamps = [
        frame.get("stamp_ns") if isinstance(frame, dict) else None
        for frame in evaluation_frames
    ]
    result["stamp_order"] = witness_stamps == evaluation_stamps
    if not result["stamp_order"]:
        return result

    result.update(
        candidate_counts=True,
        reference_resolution=True,
        detection_reference_partition=True,
        known_target_indices=True,
    )
    for witness_frame, evaluation_frame in zip(
        witness_frames, evaluation_frames, strict=True
    ):
        if not isinstance(witness_frame, dict) or not isinstance(
            evaluation_frame, dict
        ):
            for field in result:
                if field != "stamp_order":
                    result[field] = False
            continue

        candidate_count = witness_frame.get("candidate_count")
        evaluation_count = evaluation_frame.get("detection_count")
        counts_equal = (
            isinstance(candidate_count, int)
            and not isinstance(candidate_count, bool)
            and candidate_count >= 0
            and isinstance(evaluation_count, int)
            and not isinstance(evaluation_count, bool)
            and evaluation_count >= 0
            and candidate_count == evaluation_count
        )
        result["candidate_counts"] &= counts_equal

        witness_resolved = witness_frame.get("reference_resolved")
        evaluation_resolved = evaluation_frame.get("reference_resolved")
        resolution_equal = (
            isinstance(witness_resolved, bool)
            and isinstance(evaluation_resolved, bool)
            and witness_resolved == evaluation_resolved
        )
        result["reference_resolution"] &= resolution_equal

        references = evaluation_frame.get("detection_references")
        if not counts_equal or not resolution_equal:
            result["detection_reference_partition"] = False
            result["known_target_indices"] = False
            continue
        if evaluation_resolved is False:
            result["detection_reference_partition"] &= references == []
            result["known_target_indices"] &= (
                witness_frame.get("known_target_5m_candidate_indices")
                is None
            )
            continue
        if not isinstance(references, list):
            result["detection_reference_partition"] = False
            result["known_target_indices"] = False
            continue

        distances_by_index: dict[int, float] = {}
        references_valid = True
        for reference in references:
            if not isinstance(reference, dict):
                references_valid = False
                continue
            detection_index = reference.get("detection_index")
            distance = _finite(reference.get("distance_m"))
            if (
                isinstance(detection_index, bool)
                or not isinstance(detection_index, int)
                or detection_index < 0
                or detection_index >= candidate_count
                or detection_index in distances_by_index
                or distance is None
                or distance < 0.0
            ):
                references_valid = False
                continue
            distances_by_index[detection_index] = distance
        references_valid = references_valid and sorted(
            distances_by_index
        ) == list(range(candidate_count))
        result["detection_reference_partition"] &= references_valid
        if not references_valid:
            result["known_target_indices"] = False
            continue
        expected_known = [
            index
            for index in range(candidate_count)
            if distances_by_index[index] <= association_gate_m
        ]
        result["known_target_indices"] &= (
            witness_frame.get("known_target_5m_candidate_indices")
            == expected_known
        )
    return result


def _audit_current_nms_live_result_bag(
    result_bag: Path,
    evaluation: Mapping[str, Any],
    nms: Mapping[str, Any],
    lineage: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-run the NMS sweep from the CLI-selected result bag geometry."""

    configuration = _mapping(
        nms.get("configuration"), "nms_sensitivity.configuration"
    )
    thresholds = _sequence(
        configuration.get("thresholds"),
        "nms_sensitivity.configuration.thresholds",
    )
    lineage_configuration = _mapping(
        lineage.get("configuration"), "target_lineage.configuration"
    )
    length_m = _finite(lineage_configuration.get("vehicle_length_m"))
    width_m = _finite(lineage_configuration.get("vehicle_width_m"))
    if length_m is None or length_m <= 0.0:
        raise ValueError("lineage vehicle_length_m must be positive")
    if width_m is None or width_m <= 0.0:
        raise ValueError("lineage vehicle_width_m must be positive")

    (
        frames,
        latencies,
        total_latencies,
        diagnostics,
        segmentation_diagnostics,
    ) = read_detection_bag(result_bag, CURRENT_TEMPORAL_CONTRACT)
    references = load_frame_references(frames, evaluation)
    analysis = analyze_nms_sensitivity(
        frames,
        references,
        thresholds,
        length_m=length_m,
        width_m=width_m,
        association_gate_m=5.0,
    )
    return {
        "result_bag_path": str(result_bag.resolve()),
        "selection_witness": analysis["selection_witness"],
        "baseline_post_final": analysis["baseline_post_final"],
        "threshold_scans": analysis["threshold_scans"],
        "input_online_nms": extract_input_online_nms(
            frames, diagnostics
        ),
        "input_counts": {
            "detection_frames": len(frames),
            "stage_b_latency_samples": len(latencies),
            "stage_b_total_latency_samples": len(total_latencies),
            "stage_b_diagnostic_samples": len(diagnostics),
            "stage_a_diagnostic_samples": len(segmentation_diagnostics),
        },
    }


def _report_payload_without_assessor_fields(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Return one read-once JSON payload without assessor annotations."""

    return {
        key: value
        for key, value in report.items()
        if not str(key).startswith("_")
    }


def _check_current_nms_sensitivity_contract(
    checks: dict[str, dict[str, Any]],
    nms: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    capture: Mapping[str, Any],
    manifest: Mapping[str, Any],
    lineage: Mapping[str, Any],
    *,
    live_nms_config: Mapping[str, Any],
    live_bag_audit: Mapping[str, Any],
    result_bag_path: Path,
) -> None:
    """Bind the post-final advisory sweep without claiming a counterfactual."""

    _check(checks, "nms_schema", nms.get("schema_version"), 3)
    _check(
        checks,
        "nms_artifact_kind",
        nms.get("artifact_kind"),
        "stage_b_post_final_fixed_footprint_nms_sensitivity",
    )
    _check(checks, "nms_online_not_gt", nms.get("online_not_gt"), True)
    scope = _mapping(nms.get("scope"), "nms_sensitivity.scope")
    for field, expected in (
        ("offline_only", True),
        ("online_runtime_changed", False),
        ("input_stage", "published_post_final_stage_b_detections"),
        ("sensitivity_population", "already-published post-final survivor set"),
        ("second_nms_pass_over_published_survivors", True),
        ("pre_nms_threshold_sweep", False),
        ("online_threshold_counterfactual", False),
        ("can_recover_online_suppressed_candidates", False),
        ("online_nms_uses_ground_truth", False),
        ("known_target_is_exhaustive_semantic_ground_truth", False),
        ("unmatched_semantic_false_positive_rate_available", False),
    ):
        _check(checks, f"nms_scope_{field}", scope.get(field), expected)
    limitation = scope.get("counterfactual_limitation")
    _check(
        checks,
        "nms_counterfactual_limitation",
        (
            isinstance(limitation, str)
            and "cannot recover" in limitation
            and "different online threshold" in limitation
        ),
        True,
    )

    configuration = _mapping(
        nms.get("configuration"), "nms_sensitivity.configuration"
    )
    _check(
        checks,
        "nms_temporal_contract",
        configuration.get("temporal_contract"),
        CURRENT_TEMPORAL_CONTRACT,
    )
    _check(
        checks,
        "nms_implementation",
        configuration.get("nms_implementation"),
        "evaluate_stage_b_center_calibration.deterministic_nms_indices",
    )
    _check(
        checks,
        "nms_association_gate",
        configuration.get("known_target_association_gate_m"),
        5.0,
    )
    lineage_configuration = _mapping(
        lineage.get("configuration"), "target_lineage.configuration"
    )
    _check(
        checks,
        "nms_fixed_footprint_length",
        configuration.get("fixed_footprint_length_m"),
        lineage_configuration.get("vehicle_length_m"),
    )
    _check(
        checks,
        "nms_fixed_footprint_width",
        configuration.get("fixed_footprint_width_m"),
        lineage_configuration.get("vehicle_width_m"),
    )
    thresholds = _sequence(
        configuration.get("thresholds"),
        "nms_sensitivity.configuration.thresholds",
    )
    threshold_values = [_finite(value) for value in thresholds]
    _check(
        checks,
        "nms_threshold_set",
        threshold_values,
        [0.1, 0.05, 0.02, 0.01, 0.001],
    )

    witness_value = nms.get("selection_witness")
    recomputed: Mapping[str, Any] = {}
    recompute_error: str | None = None
    if not isinstance(witness_value, dict):
        recompute_error = "selection_witness must be an object"
        witness: Mapping[str, Any] = {}
    else:
        witness = witness_value
        try:
            recomputed = recompute_nms_sensitivity_from_witness(
                witness, thresholds
            )
        except (TypeError, ValueError) as error:
            recompute_error = str(error)
    _check(
        checks,
        "nms_selection_witness_recomputable",
        recompute_error,
        None,
    )

    online_input = _mapping(
        nms.get("input_online_nms"), "nms_sensitivity.input_online_nms"
    )
    _check(
        checks,
        "nms_input_diagnostic_samples",
        online_input.get("diagnostic_samples"),
        600,
    )
    _check(
        checks,
        "nms_input_detection_frames",
        online_input.get("detection_frames"),
        600,
    )
    _check(
        checks,
        "nms_input_diagnostic_stamp_join",
        online_input.get("all_diagnostic_header_stamps_match_detection_frames"),
        True,
    )
    _check(
        checks,
        "nms_input_online_threshold_matches_live_config",
        online_input.get("duplicate_oriented_iou_threshold"),
        live_nms_config.get("oriented_iou_threshold"),
    )
    _check(
        checks,
        "nms_input_final_pose_field_available",
        online_input.get(
            "final_pose_duplicate_suppression_enabled_available"
        ),
        True,
    )
    _check(
        checks,
        "nms_input_final_pose_enabled",
        online_input.get("final_pose_duplicate_suppression_enabled"),
        True,
    )

    inputs = _mapping(nms.get("inputs"), "nms_sensitivity.inputs")
    evaluation_identity = _current_evidence_identity(
        evaluation, "evaluation"
    )
    manifest_identity = _current_evidence_identity(
        manifest, "result_manifest"
    )
    manifest_result_bag_path = _mapping(
        manifest.get("result_bag"), "result_manifest.result_bag"
    ).get("path")
    for check_name, actual, expected in (
        (
            "nms_input_bag_path",
            inputs.get("bag"),
            manifest_result_bag_path,
        ),
        ("nms_input_evaluation_path", inputs.get("evaluation"), evaluation_identity.get("path")),
        ("nms_input_evaluation_sha256", inputs.get("evaluation_sha256"), evaluation_identity.get("sha256")),
        ("nms_input_manifest_path", inputs.get("manifest"), manifest_identity.get("path")),
        ("nms_input_manifest_sha256", inputs.get("manifest_sha256"), manifest_identity.get("sha256")),
        ("nms_input_detection_frame_count", inputs.get("detection_frames"), 600),
        ("nms_input_stage_b_latency_count", inputs.get("stage_b_latency_samples"), 600),
        ("nms_input_stage_b_total_latency_count", inputs.get("stage_b_total_latency_samples"), 600),
        ("nms_input_stage_b_diagnostic_count", inputs.get("stage_b_diagnostic_samples"), 600),
        ("nms_input_stage_a_diagnostic_count", inputs.get("stage_a_diagnostic_samples"), 600),
    ):
        _check(checks, check_name, actual, expected)

    _check(
        checks,
        "nms_live_result_bag_recompute_error",
        live_bag_audit.get("error"),
        None,
    )
    _check(
        checks,
        "nms_live_result_bag_path",
        live_bag_audit.get("result_bag_path"),
        str(result_bag_path.resolve()),
    )
    for field in (
        "selection_witness",
        "baseline_post_final",
        "threshold_scans",
        "input_online_nms",
    ):
        _check(
            checks,
            f"nms_live_result_bag_{field}",
            live_bag_audit.get(field) == nms.get(field),
            True,
        )
    live_input_counts = live_bag_audit.get("input_counts")
    if not isinstance(live_input_counts, dict):
        live_input_counts = {}
    for field in (
        "detection_frames",
        "stage_b_latency_samples",
        "stage_b_total_latency_samples",
        "stage_b_diagnostic_samples",
        "stage_a_diagnostic_samples",
    ):
        _check(
            checks,
            f"nms_live_result_bag_{field}",
            live_input_counts.get(field),
            inputs.get(field),
        )

    evaluation_frames = _sequence(
        evaluation.get("frames"), "evaluation.frames"
    )
    witness_association_gate = _finite(
        configuration.get("known_target_association_gate_m")
    )
    witness_binding = _nms_witness_evaluation_binding(
        witness,
        evaluation,
        witness_association_gate
        if witness_association_gate is not None
        else 0.0,
    )
    for field, valid in witness_binding.items():
        _check(
            checks,
            f"nms_witness_evaluation_{field}",
            valid,
            True,
        )
    evaluation_candidates = 0
    detection_counts_valid = True
    for index, frame_value in enumerate(evaluation_frames):
        frame = _mapping(frame_value, f"evaluation.frames[{index}]")
        count = frame.get("detection_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            detection_counts_valid = False
        else:
            evaluation_candidates += count
    _check(
        checks,
        "nms_evaluation_detection_counts_valid",
        detection_counts_valid,
        True,
    )
    evaluation_association = _mapping(
        evaluation.get("association"), "evaluation.association"
    )
    evaluation_five_m = _mapping(
        _mapping(
            evaluation_association.get("sensitivity"),
            "evaluation.association.sensitivity",
        ).get("5.0"),
        "evaluation.association.sensitivity.5.0",
    )
    baseline = _mapping(
        nms.get("baseline_post_final"),
        "nms_sensitivity.baseline_post_final",
    )
    _check(
        checks,
        "nms_baseline_matches_selection_witness",
        dict(baseline),
        recomputed.get("baseline_post_final"),
    )
    _check(
        checks,
        "nms_baseline_definition",
        baseline.get("definition"),
        (
            "already-published post-final Stage-B survivor set without this "
            "additional offline NMS reapplication; not a pre-NMS baseline"
        ),
    )
    _check(
        checks,
        "nms_baseline_total_matches_evaluation",
        baseline.get("total_candidates"),
        evaluation_candidates,
    )
    _check(
        checks,
        "nms_baseline_retains_published_candidates",
        baseline.get("retained_candidates"),
        baseline.get("total_candidates"),
    )
    _check(
        checks,
        "nms_baseline_suppresses_nothing",
        baseline.get("suppressed_candidates"),
        0,
    )
    _check(
        checks,
        "nms_baseline_reference_frames",
        baseline.get("reference_resolved_frames"),
        evaluation_five_m.get("eligible"),
    )
    _check(
        checks,
        "nms_baseline_known_target_matches",
        baseline.get("known_target_5m_matched_frames"),
        evaluation_five_m.get("matched"),
    )
    _check(
        checks,
        "nms_baseline_known_target_recall",
        baseline.get("known_target_5m_recall"),
        evaluation_five_m.get("recall"),
    )
    for baseline_field, evaluation_field in (
        ("target_family_hypotheses", "target_family_hypotheses"),
        ("target_family_multiple_frames", "scans_with_multiple_target_family_hypotheses"),
        ("target_family_fragmentation_proxy_count", "fragmentation_proxy_count"),
    ):
        _check(
            checks,
            f"nms_baseline_{baseline_field}",
            baseline.get(baseline_field),
            evaluation_five_m.get(evaluation_field),
        )

    scans = _sequence(
        nms.get("threshold_scans"), "nms_sensitivity.threshold_scans"
    )
    _check(
        checks,
        "nms_threshold_scans_match_selection_witness",
        list(scans),
        recomputed.get("threshold_scans"),
    )
    scans_by_threshold: dict[float, Mapping[str, Any]] = {}
    scans_valid = True
    for index, scan_value in enumerate(scans):
        scan = _mapping(scan_value, f"nms_sensitivity.threshold_scans[{index}]")
        threshold = _finite(scan.get("threshold"))
        if threshold is None or threshold in scans_by_threshold:
            scans_valid = False
            continue
        scans_by_threshold[threshold] = scan
        total = scan.get("total_candidates")
        retained = scan.get("retained_candidates")
        suppressed = scan.get("suppressed_candidates")
        scans_valid = scans_valid and (
            total == baseline.get("total_candidates")
            and isinstance(retained, int)
            and not isinstance(retained, bool)
            and isinstance(suppressed, int)
            and not isinstance(suppressed, bool)
            and retained >= 0
            and suppressed >= 0
            and retained + suppressed == total
        )
    _check(checks, "nms_threshold_scan_integrity", scans_valid, True)
    _check(
        checks,
        "nms_threshold_scan_set",
        sorted(scans_by_threshold),
        sorted(threshold_values),
    )
    online_threshold = _finite(
        live_nms_config.get("oriented_iou_threshold")
    )
    online_scan = scans_by_threshold.get(online_threshold)
    _check(
        checks,
        "nms_online_threshold_scan_present",
        online_scan is not None,
        True,
    )
    online_scan = online_scan or {}
    _check(
        checks,
        "nms_online_threshold_known_match_count",
        online_scan.get("known_target_5m_matched_frames"),
        baseline.get("known_target_5m_matched_frames"),
    )
    _check(
        checks,
        "nms_online_threshold_zero_known_match_loss",
        online_scan.get("lost_matched_frames_vs_baseline"),
        0,
    )
    _check(
        checks,
        "nms_online_threshold_no_known_match_loss",
        online_scan.get("lost_any_matched_frame_vs_baseline"),
        False,
    )
    _check(
        checks,
        "nms_online_threshold_no_lost_stamps",
        online_scan.get("lost_matched_frame_stamps_ns"),
        [],
    )
    _check(
        checks,
        "nms_online_threshold_no_gained_matches",
        (
            online_scan.get("gained_matched_frames_vs_baseline"),
            online_scan.get("gained_matched_frame_stamps_ns"),
        ),
        (0, []),
    )


def _current_stage_a_config_sha256(
    stage_a_acceptance: Mapping[str, Any],
) -> str | None:
    inputs = _sequence(
        stage_a_acceptance.get("inputs"), "stage_a_acceptance.inputs"
    )
    matches = [
        item.get("sha256")
        for item in inputs
        if isinstance(item, dict) and item.get("role") == "canonical_config"
    ]
    if len(matches) != 1:
        return None
    return str(matches[0])


def _current_runtime_binary_hashes(
    test_evidence: Mapping[str, Any], executable_name: str
) -> set[str]:
    build = _mapping(
        test_evidence.get("build_evidence"), "test_evidence.build_evidence"
    )
    binaries = _sequence(
        build.get("binaries"), "test_evidence.build_evidence.binaries"
    )
    return {
        str(item.get("sha256"))
        for item in binaries
        if isinstance(item, dict)
        and Path(str(item.get("path", ""))).name == executable_name
        and item.get("exists") is True
        and item.get("fresh_vs_source") is True
        and len(str(item.get("sha256", ""))) == 64
    }


def _current_dataset_assessment(
    dataset_id: str,
    evidence: Mapping[str, Mapping[str, Any]],
    *,
    tested_source_hashes: Mapping[str, Any],
    stage_a_config_sha256: str | None,
    external_dataset: Mapping[str, Any],
    runtime_binary_hashes: Mapping[str, set[str]],
    live_nms_config: Mapping[str, Any],
    result_bag_path: Path,
    live_nms_bag_auditor: Callable[
        [
            Path,
            Mapping[str, Any],
            Mapping[str, Any],
            Mapping[str, Any],
        ],
        Mapping[str, Any],
    ],
    live_lineage_auditor: Callable[..., Mapping[str, Any]],
    post_read_manifest_builder: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    if dataset_id not in CURRENT_DATASET_CONTRACTS:
        raise ValueError(f"unsupported current Stage B dataset {dataset_id!r}")
    required_reports = {
        "evaluation",
        "raw_observability",
        "false_positive_proxy",
        "dimension_sensitivity",
        "wire_audit",
        "motion_distortion",
        "track_reference",
        "target_lineage",
        "nms_sensitivity",
        "result_manifest",
        "capture_report",
    }
    if set(evidence) != required_reports:
        raise ValueError(
            f"{dataset_id} report set differs: "
            f"missing={sorted(required_reports - set(evidence))}, "
            f"unexpected={sorted(set(evidence) - required_reports)}"
        )

    evaluation = evidence["evaluation"]
    raw = evidence["raw_observability"]
    proxy = evidence["false_positive_proxy"]
    dimension = evidence["dimension_sensitivity"]
    wire = evidence["wire_audit"]
    motion = evidence["motion_distortion"]
    track = evidence["track_reference"]
    lineage = evidence["target_lineage"]
    nms = evidence["nms_sensitivity"]
    manifest = evidence["result_manifest"]
    capture = evidence["capture_report"]
    checks: dict[str, dict[str, Any]] = {}

    _check(checks, "evaluation_schema", evaluation.get("schema_version"), 2)
    _check(checks, "raw_observability_schema", raw.get("schema_version"), 3)
    _check(
        checks,
        "evaluation_planar_state",
        _mapping(evaluation.get("reference"), "evaluation.reference").get(
            "planar_only"
        ),
        True,
    )
    _check(
        checks,
        "evaluation_reference_not_independent_ground_truth",
        evaluation.get("independent_ground_truth"),
        False,
    )
    _check(
        checks,
        "evaluation_frame_count",
        len(
            _sequence(
                evaluation.get("frames"),
                f"{dataset_id}.evaluation.frames",
            )
        ),
        600,
    )
    cross_tab = build_observable_cross_tab(evaluation, raw)
    primary = _mapping(
        cross_tab.get("figure_11_primary"),
        "cross_tab.figure_11_primary",
    )
    _check(
        checks,
        "figure_11_primary_denominator",
        primary.get("denominator"),
        "S_ref",
    )
    scan_sets = _mapping(evaluation.get("scan_sets"), "evaluation.scan_sets")
    _check(
        checks,
        "evaluation_S_all",
        _mapping(scan_sets.get("S_all"), "evaluation.scan_sets.S_all").get(
            "scans"
        ),
        600,
    )
    _check(
        checks,
        "evaluation_S_ref",
        _mapping(scan_sets.get("S_ref"), "evaluation.scan_sets.S_ref").get(
            "scans"
        ),
        primary.get("eligible"),
    )
    _check(
        checks,
        "evaluation_S_pose",
        _mapping(scan_sets.get("S_pose"), "evaluation.scan_sets.S_pose").get(
            "scans"
        ),
        primary.get("matched"),
    )
    diagnostics = _mapping(
        cross_tab.get("raw_return_capability_diagnostics"),
        "cross_tab.raw_return_capability_diagnostics",
    )
    _check(
        checks,
        "raw_strata_do_not_replace_S_ref",
        diagnostics.get("may_replace_figure_11_denominator"),
        False,
    )
    _check(
        checks,
        "raw_threshold_not_online_classifier",
        diagnostics.get("online_classifier_uses_return_threshold"),
        False,
    )
    raw_methodology = _mapping(
        raw.get("methodology_alignment"),
        "raw_observability.methodology_alignment",
    )
    _check(
        checks,
        "raw_input_is_three_dimensional",
        str(raw_methodology.get("input_dimensionality", "")).startswith(
            "3D decoded XYZ"
        ),
        True,
    )
    _check(
        checks,
        "stage_b_state_is_planar",
        raw_methodology.get("stage_b_state"),
        "planar target {x,y,yaw}; signed-x/FOV analysis is 2D",
    )
    raw_configuration = _mapping(
        raw.get("configuration"), "raw_observability.configuration"
    )
    raw_extrinsics = _mapping(
        raw_configuration.get("race_common_extrinsics"),
        "raw_observability.configuration.race_common_extrinsics",
    )
    _check(
        checks,
        "raw_three_race_common_extrinsics",
        sorted(raw_extrinsics),
        [
            "/luminar_front/points",
            "/luminar_left/points",
            "/luminar_right/points",
        ],
    )
    raw_roi = _mapping(
        raw_configuration.get("roi"),
        "raw_observability.configuration.roi",
    )
    _check(
        checks,
        "raw_report_does_not_filter_at_three_points",
        raw_roi.get("minimum_raw_return_points"),
        1,
    )
    raw_timestamp = _mapping(
        raw_configuration.get("timestamp_alignment"),
        "raw_observability.configuration.timestamp_alignment",
    )
    _check(
        checks,
        "raw_stage_a_stamp_mode",
        raw_timestamp.get("stage_a_stamp_mode"),
        "scan_end",
    )
    raw_inputs = _mapping(raw.get("inputs"), "raw_observability.inputs")
    external_raw = _mapping(
        external_dataset.get("raw_bag"), "external raw_bag"
    )
    external_decoded = _mapping(
        external_dataset.get("decoded_bag"), "external decoded_bag"
    )
    _check(
        checks,
        "raw_reference_bag_binding",
        raw_inputs.get("raw_reference_bag"),
        external_raw.get("path"),
    )
    _check(
        checks,
        "raw_decoded_bag_binding",
        raw_inputs.get("decoded_perception_ws_bag"),
        external_decoded.get("path"),
    )
    _check(
        checks,
        "raw_target_topic",
        raw_inputs.get("target_topic"),
        "/perception/tracked_objects",
    )
    _check(checks, "raw_target_id", raw_inputs.get("target_id"), 10)
    raw_ge3 = _mapping(
        _mapping(
            _mapping(diagnostics.get("strata"), "raw strata").get("3"),
            "raw strata >=3",
        ).get("observable"),
        "raw strata >=3 observable",
    )
    _at_least(checks, "raw_ge3_eligible_frames", raw_ge3.get("eligible"), 1)
    _at_least(
        checks,
        "raw_ge3_conditional_recall",
        raw_ge3.get("recall"),
        CURRENT_RAW_GE3_CONDITIONAL_RECALL_THRESHOLD,
    )

    acceptance = _mapping(evaluation.get("acceptance"), "evaluation.acceptance")
    evaluator_checks = _mapping(acceptance.get("checks"), "evaluation.acceptance.checks")
    missing_project_gate_checks = sorted(
        # Preserve the existing evidence-completeness gate: current dual-
        # dataset artifacts require the four recall checks.  The legacy 3 m
        # pose checks are classified as project gates when present, but their
        # absence is not promoted into a new blocking requirement.
        PROJECT_RECALL_GATE_CHECKS - set(evaluator_checks)
    )
    _check(
        checks,
        "project_gate_check_set_complete",
        missing_project_gate_checks,
        [],
    )
    _check(
        checks,
        "required_engineering_check_set_present",
        CURRENT_REQUIRED_EVALUATOR_ENGINEERING_CHECKS.issubset(evaluator_checks),
        True,
    )
    engineering_evaluator_checks: dict[str, Any] = {}
    project_gate_checks: dict[str, Any] = {}
    for name, raw_check in evaluator_checks.items():
        check = dict(_mapping(raw_check, f"evaluator check {name}"))
        if name in PROJECT_GATE_CHECKS:
            check["engineering_gated"] = False
            check["status"] = (
                "PROJECT_GATE_PASS"
                if check.get("passed") is True
                else "PROJECT_GATE_SHORTFALL"
            )
            check["scope"] = "LOCAL_PROJECT_GATE_NOT_PAPER_SECTION_V"
            check["paper_requirement"] = False
            if name in PROJECT_POSE_GATE_CHECKS:
                check["paper_publishes_this_numeric_threshold"] = False
            project_gate_checks[name] = check
            continue
        check["engineering_gated"] = True
        check["status"] = "PASS" if check.get("passed") is True else "FAIL"
        engineering_evaluator_checks[name] = check
        _check(checks, f"evaluator_{name}", check.get("passed"), True)
    declared_failures = _sequence(
        acceptance.get("failures"), "evaluation.acceptance.failures"
    )
    actual_failed = sorted(
        name for name, check in evaluator_checks.items()
        if isinstance(check, dict) and check.get("passed") is not True
    )
    _check(
        checks,
        "evaluator_failure_list_complete",
        sorted(declared_failures),
        actual_failed,
    )

    _check(checks, "manifest_schema", manifest.get("schema_version"), 1)
    _check(
        checks,
        "manifest_artifact_kind",
        manifest.get("artifact_kind"),
        "stage_b_canonical_result_manifest",
    )
    _check(checks, "manifest_accepted", manifest.get("accepted"), True)
    _check(checks, "manifest_failures", manifest.get("failures"), [])
    _check(
        checks,
        "manifest_matches_live_bag",
        manifest.get("_live_recomputed_match"),
        True,
    )
    _check(
        checks,
        "manifest_layout",
        _result_manifest_layout(manifest),
        CURRENT_RESULT_LAYOUT,
    )
    result_bag = _mapping(
        manifest.get("result_bag"), "result_manifest.result_bag"
    )
    _check(
        checks,
        "raw_stamp_source_result_binding",
        str(Path(str(raw_inputs.get("stamp_source", ""))).resolve()),
        result_bag.get("path"),
    )
    _check(
        checks,
        "manifest_requested_bag",
        result_bag.get("path"),
        manifest.get("_requested_result_bag_path"),
    )
    semantic = _mapping(
        manifest.get("semantic_contract"),
        "result_manifest.semantic_contract",
    )
    _check(checks, "manifest_frame_count", semantic.get("frame_count"), 600)
    semantic_windows = _sequence(
        semantic.get("windows"), "manifest windows"
    )
    _check(
        checks,
        "manifest_window_frame_counts",
        [
            window.get("frame_count")
            for window in semantic_windows
            if isinstance(window, dict)
        ],
        [120] * 5,
    )
    topic_counts = _mapping(
        semantic.get("topic_counts"), "manifest topic counts"
    )
    _check(
        checks,
        "manifest_nine_complete_topics",
        (len(topic_counts), sorted(topic_counts.values())),
        (9, [600] * 9),
    )
    canonical_binding = _current_result_binding(manifest, "result_manifest")
    for name in (
        "evaluation",
        "raw_observability",
        "false_positive_proxy",
        "dimension_sensitivity",
        "wire_audit",
        "motion_distortion",
        "target_lineage",
        "nms_sensitivity",
    ):
        _check(
            checks,
            f"{name}_result_binding",
            dict(_current_result_binding(evidence[name], name)),
            dict(canonical_binding),
        )

    _check(checks, "capture_schema", capture.get("schema_version"), 1)
    _check(
        checks,
        "capture_artifact_kind",
        capture.get("artifact_kind"),
        "stage_b_window_replay_capture_report",
    )
    _check(checks, "capture_accepted", capture.get("accepted"), True)
    _check(checks, "capture_completed", capture.get("capture_completed"), True)
    _check(
        checks,
        "capture_status",
        capture.get("execution_status"),
        "CAPTURE_COMPLETE",
    )
    _check(checks, "capture_pipeline", capture.get("pipeline"), "stage-b")
    _check(
        checks,
        "capture_result_bag",
        str(Path(str(capture.get("output_bag", ""))).resolve()),
        result_bag.get("path"),
    )
    capture_windows = _sequence(capture.get("windows"), "capture.windows")
    _check(checks, "capture_window_count", len(capture_windows), 5)
    _check(
        checks,
        "capture_window_durations",
        [
            item.get("duration_s")
            for item in capture_windows
            if isinstance(item, dict)
        ],
        [12.0] * 5,
    )
    _check(
        checks,
        "capture_window_frame_counts",
        [
            item.get("expected_frames")
            for item in capture_windows
            if isinstance(item, dict)
        ],
        [120] * 5,
    )
    _check(
        checks,
        "capture_frozen_dataset_offsets",
        [
            item.get("decoded_offset_s")
            for item in capture_windows
            if isinstance(item, dict)
        ],
        list(
            CURRENT_DATASET_CONTRACTS[dataset_id][
                "capture_decoded_offsets_s"
            ]
        ),
    )
    capture_topics = _mapping(
        capture.get("topic_counts"), "capture.topic_counts"
    )
    _check(
        checks,
        "capture_manifest_topic_counts",
        {topic: capture_topics.get(topic) for topic in topic_counts},
        dict(topic_counts),
    )
    capture_inputs = _mapping(capture.get("inputs"), "capture.inputs")
    _check(
        checks,
        "capture_raw_path",
        capture_inputs.get("raw_bag"),
        external_raw.get("path"),
    )
    _check(
        checks,
        "capture_decoded_path",
        capture_inputs.get("decoded_bag"),
        external_decoded.get("path"),
    )
    runtime = _mapping(capture.get("runtime_binding"), "capture.runtime_binding")
    stage_a_config = _mapping(
        runtime.get("segmentation_config"), "capture segmentation config"
    )
    stage_b_config = _mapping(
        runtime.get("vehicle_detection_config"), "capture vehicle config"
    )
    _check(
        checks,
        "capture_stage_a_config_matches_acceptance",
        stage_a_config.get("sha256"),
        stage_a_config_sha256,
    )
    _check(
        checks,
        "capture_stage_a_config_matches_live_source",
        stage_a_config.get("sha256"),
        tested_source_hashes.get("config/laguna_segmentation.yaml"),
    )
    _check(
        checks,
        "capture_stage_b_config_matches_live_source",
        stage_b_config.get("sha256"),
        tested_source_hashes.get("config/laguna_vehicle_detection.yaml"),
    )
    executables = _mapping(
        _mapping(
            runtime.get("runtime_package"), "capture runtime package"
        ).get("executables"),
        "capture runtime executables",
    )
    for executable_name in ("segmentation_node", "vehicle_detection_node"):
        executable = _mapping(
            executables.get(executable_name),
            f"capture {executable_name}",
        )
        _check(
            checks,
            f"capture_{executable_name}_matches_fresh_test_binary",
            executable.get("sha256")
            in runtime_binary_hashes.get(executable_name, set()),
            True,
        )

    _check_current_raw_authentic_contract(
        checks,
        raw,
        evaluation,
        capture,
        external_raw=external_raw,
        external_decoded=external_decoded,
    )
    _check_current_target_lineage_contract(
        checks,
        lineage,
        raw,
        proxy,
        capture,
        manifest,
        external_raw=external_raw,
        external_decoded=external_decoded,
    )
    lineage_clean = _report_payload_without_assessor_fields(lineage)
    try:
        live_lineage = dict(
            live_lineage_auditor(
                stage_b_result_bag=result_bag_path,
                raw_reference_bag=Path(str(external_raw.get("path"))),
                stage_b_fp_evidence=(
                    _report_payload_without_assessor_fields(proxy)
                ),
                stage_b_fp_evidence_identity=(
                    _current_evidence_identity(
                        proxy, "false_positive_proxy"
                    )
                ),
                raw_observability_report=(
                    _report_payload_without_assessor_fields(raw)
                ),
                raw_observability_report_identity=(
                    _current_evidence_identity(raw, "raw_observability")
                ),
                result_manifest=(
                    _report_payload_without_assessor_fields(manifest)
                ),
                result_manifest_identity=(
                    _current_evidence_identity(manifest, "result_manifest")
                ),
                capture_report=(
                    _report_payload_without_assessor_fields(capture)
                ),
                capture_report_identity=(
                    _current_evidence_identity(capture, "capture_report")
                ),
                config=None,
            )
        )
        live_lineage_error: str | None = None
    except Exception as error:  # fail closed on raw/result bag audit errors
        live_lineage = {}
        live_lineage_error = str(error)
    _check(
        checks,
        "lineage_live_result_bag_recompute_error",
        live_lineage_error,
        None,
    )
    _check(
        checks,
        "lineage_live_result_bag_exact_report",
        live_lineage == lineage_clean,
        True,
    )
    try:
        live_nms_bag_audit = dict(
            live_nms_bag_auditor(
                result_bag_path, evaluation, nms, lineage
            )
        )
    except Exception as error:  # fail closed on ROS/bag audit errors
        live_nms_bag_audit = {"error": str(error)}

    post_read_manifest_error: str | None = None
    post_read_manifest: Mapping[str, Any] | None = None
    try:
        (
            expected_frames,
            expected_windows,
            expected_frames_per_window,
        ) = _result_manifest_layout(manifest)
        post_read_manifest = post_read_manifest_builder(
            result_bag_path,
            expected_frames=expected_frames,
            expected_windows=expected_windows,
            expected_frames_per_window=expected_frames_per_window,
        )
    except Exception as error:  # fail closed on post-read stability errors
        post_read_manifest_error = str(error)
    _check(
        checks,
        "nms_live_result_bag_post_read_manifest_error",
        post_read_manifest_error,
        None,
    )
    _check(
        checks,
        "nms_live_result_bag_post_read_manifest_stable",
        (
            post_read_manifest
            == _report_payload_without_assessor_fields(manifest)
        ),
        True,
    )
    _check_current_nms_sensitivity_contract(
        checks,
        nms,
        evaluation,
        capture,
        manifest,
        lineage,
        live_nms_config=live_nms_config,
        live_bag_audit=live_nms_bag_audit,
        result_bag_path=result_bag_path,
    )

    _check(checks, "fp_schema", proxy.get("schema_version"), 2)
    _check(checks, "fp_artifact_kind", proxy.get("artifact_kind"), "stage_b_false_positive_proxy_audit")
    _check(checks, "fp_accepted", proxy.get("accepted"), True)
    _check(checks, "fp_failures", proxy.get("failures"), [])
    _check(checks, "fp_scope", proxy.get("verdict_scope"), "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT")
    proxy_config = _mapping(proxy.get("configuration"), "false_positive_proxy.configuration")
    _check(checks, "fp_not_closed_world", proxy_config.get("assume_single_opponent_no_other_on_track_obstacle"), False)
    _check(checks, "fp_cybertruck_declared", proxy_config.get("known_untracked_observation_vehicle_present"), True)
    _check(checks, "fp_outside_target_unresolved", proxy_config.get("outside_id10_classification"), "unresolved")
    _check(
        checks,
        "fp_unresolved_reason_is_cybertruck",
        proxy_config.get("unresolved_reason"),
        "known_untracked_observation_vehicle_present",
    )
    proxy_contract = _mapping(proxy.get("contract"), "false_positive_proxy.contract")
    _check(checks, "fp_temporal_contract", proxy_contract.get("temporal_contract"), CURRENT_TEMPORAL_CONTRACT)
    _check(checks, "fp_no_minimum_return_online_gate", proxy_contract.get("minimum_return_gate_added"), False)
    _check(
        checks,
        "fp_online_classifier_unchanged",
        proxy_contract.get("online_classifier_changed"),
        False,
    )
    _check(
        checks,
        "fp_no_pcd_distance_gate",
        proxy_contract.get("pcd_distance_gate_added"),
        False,
    )
    _check(
        checks,
        "fp_no_height_gate",
        proxy_contract.get("height_gate_added"),
        False,
    )
    boundary_contract = _mapping(
        proxy_contract.get("recording_boundary_array_contract"),
        "false_positive_proxy.contract.recording_boundary_array_contract",
    )
    _check(
        checks,
        "fp_boundary_contract_maximum_count",
        boundary_contract.get("maximum_count"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_ARRAYS,
    )
    _check(
        checks,
        "fp_boundary_contract_maximum_time_gap_s",
        boundary_contract.get("maximum_time_gap_s"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S,
    )
    _check(
        checks,
        "fp_boundary_contract_not_vehicle_count_prior",
        boundary_contract.get("vehicle_or_detection_count_prior"),
        False,
    )
    proxy_reference = _mapping(
        proxy.get("reference_integrity"),
        "false_positive_proxy.reference_integrity",
    )
    boundary_arrays = _mapping(
        proxy_reference.get("tracked_recording_boundary_arrays"),
        "false_positive_proxy tracked recording-boundary arrays",
    )
    _check(
        checks,
        "fp_boundary_contract_enforced",
        boundary_arrays.get("contract_enforced"),
        True,
    )
    _check(
        checks,
        "fp_boundary_only_outside_capture_interval",
        boundary_arrays.get(
            "allowed_only_outside_transponder_capture_interval"
        ),
        True,
    )
    _check(
        checks,
        "fp_boundary_excluded_from_target_reference",
        boundary_arrays.get("excluded_from_target_reference"),
        True,
    )
    _check(
        checks,
        "fp_boundary_integrity_maximum_count",
        boundary_arrays.get("maximum_allowed_count"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_ARRAYS,
    )
    _check(
        checks,
        "fp_boundary_integrity_maximum_time_gap_s",
        boundary_arrays.get("maximum_allowed_time_gap_s"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S,
    )
    _at_most(
        checks,
        "fp_boundary_observed_count",
        boundary_arrays.get("count"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_ARRAYS,
    )
    _at_least(
        checks,
        "fp_boundary_observed_count_nonnegative",
        boundary_arrays.get("count"),
        0,
    )
    _at_most(
        checks,
        "fp_boundary_observed_leading_gap_s",
        boundary_arrays.get("maximum_leading_gap_s"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S,
    )
    _at_least(
        checks,
        "fp_boundary_observed_leading_gap_nonnegative",
        boundary_arrays.get("maximum_leading_gap_s"),
        0.0,
    )
    _at_most(
        checks,
        "fp_boundary_observed_trailing_gap_s",
        boundary_arrays.get("maximum_trailing_gap_s"),
        CURRENT_FP_MAXIMUM_RECORDING_BOUNDARY_TIME_GAP_S,
    )
    _at_least(
        checks,
        "fp_boundary_observed_trailing_gap_nonnegative",
        boundary_arrays.get("maximum_trailing_gap_s"),
        0.0,
    )
    boundary_count = boundary_arrays.get("count")
    leading_count = boundary_arrays.get("leading_count")
    trailing_count = boundary_arrays.get("trailing_count")
    _check(
        checks,
        "fp_boundary_partition_complete",
        (
            leading_count + trailing_count
            if (
                isinstance(leading_count, int)
                and not isinstance(leading_count, bool)
                and isinstance(trailing_count, int)
                and not isinstance(trailing_count, bool)
            )
            else None
        ),
        boundary_count,
    )
    proxy_integrity = _mapping(proxy.get("result_integrity"), "false_positive_proxy.result_integrity")
    _check(checks, "fp_detection_frames", proxy_integrity.get("detection_frames"), 600)
    _check(checks, "fp_exact_stamp_join", proxy_integrity.get("exact_stamp_multiset_join"), True)
    _check(
        checks,
        "fp_integrity_temporal_contract",
        proxy_integrity.get("temporal_contract"),
        CURRENT_TEMPORAL_CONTRACT,
    )
    _check(
        checks,
        "fp_point_step",
        proxy_integrity.get("detection_point_step_bytes"),
        CURRENT_DETECTION_POINT_STEP,
    )
    _check(checks, "fp_wire_schema", proxy_integrity.get("wire_schema_validation"), "exact_explicit_contract")
    proxy_rate = _mapping(
        _mapping(proxy.get("nominal"), "false_positive_proxy.nominal").get("false_positive_proxy"),
        "false_positive_proxy.nominal.false_positive_proxy",
    )
    _check(checks, "fp_semantic_rate_unavailable", proxy_rate.get("semantic_false_positive_rate_available"), False)
    _check(checks, "fp_definite_count_not_claimed", proxy_rate.get("definite_detection_count"), None)
    _check(checks, "fp_all_frame_denominator", proxy_rate.get("normalization_denominator_all_output_frames"), 600)

    _check(checks, "wire_schema", wire.get("schema_version"), 1)
    _check(checks, "wire_accepted", wire.get("accepted"), True)
    _check(checks, "wire_failures", wire.get("failures"), [])
    wire_temporal = _mapping(wire.get("temporal_contract"), "wire.temporal_contract")
    _check(checks, "wire_temporal_contract", wire_temporal.get("name"), CURRENT_TEMPORAL_CONTRACT)
    wire_expected = _mapping(wire.get("expected"), "wire.expected")
    _check(checks, "wire_expected_frames", wire_expected.get("frames_per_topic"), 600)
    _check(
        checks,
        "wire_point_step",
        wire_expected.get("detection_point_step"),
        CURRENT_DETECTION_POINT_STEP,
    )
    wire_topics = _mapping(wire.get("topics"), "wire.topics")
    wire_detections = _mapping(wire_topics.get("detections"), "wire detections")
    _check(checks, "wire_detection_frames", wire_detections.get("frames"), 600)
    _check(
        checks,
        "wire_observed_point_steps",
        wire_detections.get("point_steps"),
        [{"value": CURRENT_DETECTION_POINT_STEP, "count": 600}],
    )
    _check(checks, "wire_no_cubes", _mapping(wire_topics.get("markers"), "wire markers").get("cube_any_action"), 0)

    _check(checks, "dimension_schema", dimension.get("schema_version"), 1)
    dimension_inputs = _mapping(
        dimension.get("inputs"), "dimension.inputs"
    )
    _check(
        checks,
        "dimension_temporal_contract",
        dimension_inputs.get("temporal_contract"),
        CURRENT_TEMPORAL_CONTRACT,
    )
    dimension_method = _mapping(dimension.get("method"), "dimension.method")
    _check(checks, "dimension_planar", dimension_method.get("planar_only"), True)
    _check(checks, "dimension_post_nms", dimension_method.get("post_nms_input"), True)
    reproduction = _mapping(dimension.get("nominal_online_reproduction"), "dimension nominal reproduction")
    reproduction_threshold = _finite(reproduction.get("threshold_m"))
    _at_least(
        checks,
        "dimension_reproduction_threshold_nonnegative",
        reproduction_threshold,
        0.0,
    )
    _at_most(
        checks,
        "dimension_online_reproduction",
        reproduction.get("maximum_center_error_m"),
        reproduction_threshold
        if reproduction_threshold is not None
        else -1.0,
    )
    _check(checks, "dimension_reference_inliers_reproduced", reproduction.get("reference_inlier_exact_matches"), reproduction.get("reference_inlier_checks"))
    _check(checks, "dimension_variance_inliers_reproduced", reproduction.get("variance_inlier_exact_matches"), reproduction.get("variance_inlier_checks"))
    _check(checks, "dimension_variants", sorted(_mapping(dimension.get("variants"), "dimension.variants")), sorted(EXPECTED_DIMENSION_VARIANTS))

    _check(checks, "motion_schema", motion.get("schema_version"), 1)
    _check(checks, "motion_artifact", motion.get("artifact"), "stage_b_motion_distortion_evidence")
    _check(checks, "motion_planar", motion.get("planar_only"), True)
    _check(checks, "motion_remains_advisory", motion.get("acceptance_gated"), False)
    motion_summary = _mapping(motion.get("summary"), "motion.summary")
    motion_alignment = _mapping(
        motion.get("paper_alignment"), "motion.paper_alignment"
    )
    motion_binding = _mapping(
        motion.get("evidence_binding"), "motion.evidence_binding"
    )
    _check(checks, "motion_scan_count", motion_summary.get("scan_count"), 600)
    _check(
        checks,
        "motion_scan_header_temporal_contract",
        motion_alignment.get("scan_header_temporal_contract"),
        CURRENT_MOTION_STAGE_A_TEMPORAL_CONTRACT,
    )
    _check(
        checks,
        "motion_evidence_temporal_contract",
        motion_binding.get("timestamp_alignment_mode"),
        CURRENT_MOTION_STAGE_A_TEMPORAL_CONTRACT,
    )
    _check(
        checks,
        "motion_raw_stage_a_stamp_mode",
        motion_binding.get("raw_observability_stage_a_stamp_mode"),
        CURRENT_MOTION_STAGE_A_TEMPORAL_CONTRACT,
    )
    _check(
        checks,
        "motion_capture_interval_source",
        motion_binding.get("capture_interval_source"),
        CURRENT_FINITE_EMITTED_RAY_INTERVAL_SOURCE,
    )
    _check(
        checks,
        "motion_semantic_reference_rule",
        motion_binding.get("semantic_reference_rule"),
        "global_finite_emitted_ray_maximum",
    )
    for field in (
        "result_binding_matches_evaluation",
        "semantic_stamps_match_evaluation",
        "S_ref_stamps_match_evaluation",
        "all_S_ref_capture_intervals_complete",
        "all_S_ref_semantic_stamps_match_contract",
        "all_S_ref_semantic_stamps_are_global_maximum",
    ):
        _check(
            checks,
            f"motion_{field}",
            motion_binding.get(field),
            True,
        )
    _check(
        checks,
        "motion_semantic_stamps_not_midpoint",
        motion_binding.get("all_S_ref_semantic_stamps_are_integer_midpoints"),
        False,
    )
    _check(
        checks,
        "motion_evidence_frame_count",
        motion_binding.get("frame_count"),
        600,
    )
    _check(
        checks,
        "motion_S_ref_count",
        motion_binding.get("S_ref_count"),
        primary.get("eligible"),
    )
    _check(
        checks,
        "motion_summary_S_ref_count",
        motion_summary.get("S_ref_scans"),
        primary.get("eligible"),
    )
    _check(
        checks,
        "motion_reference_resolved_count",
        motion_summary.get("reference_resolved_scans"),
        primary.get("eligible"),
    )
    _check(
        checks,
        "motion_distribution_count",
        motion_summary.get("motion_distribution_scans"),
        primary.get("eligible"),
    )
    _check(
        checks,
        "motion_all_capture_intervals_valid",
        motion_summary.get("all_S_ref_capture_intervals_valid"),
        True,
    )
    _check(
        checks,
        "motion_all_endpoints_resolved",
        motion_summary.get("all_S_ref_endpoint_interpolations_resolved"),
        True,
    )
    _check(
        checks,
        "motion_unresolved_endpoint_scans",
        motion_summary.get("scans_with_any_unresolved_endpoint"),
        0,
    )
    _check(
        checks,
        "motion_endpoint_rejection_counts",
        motion_summary.get("endpoint_rejection_counts"),
        {},
    )
    _check(
        checks,
        "motion_reference_resolved_fraction",
        motion_summary.get("reference_resolved_fraction_per_S_ref"),
        1.0,
    )
    maximum_from_semantic = _mapping(
        motion_binding.get("global_maximum_from_semantic_s"),
        "motion global maximum from semantic distribution",
    )
    _check(
        checks,
        "motion_semantic_equals_global_maximum_count",
        maximum_from_semantic.get("n"),
        primary.get("eligible"),
    )
    for field in ("minimum", "maximum", "mean", "median", "p95"):
        _check(
            checks,
            f"motion_semantic_equals_global_maximum_{field}",
            maximum_from_semantic.get(field),
            0.0,
        )

    _check(checks, "track_schema", track.get("schema_version"), 1)
    _check(checks, "track_artifact", track.get("artifact_kind"), "stage_b_track_reference_audit")
    _check(checks, "track_accepted", track.get("accepted"), True)
    _check(checks, "track_failures", track.get("failures"), [])
    track_provenance = _mapping(track.get("provenance"), "track.provenance")
    _check(checks, "track_raw_path", _mapping(track_provenance.get("raw_bag"), "track raw bag").get("path"), _mapping(external_dataset.get("raw_bag"), "external raw bag").get("path"))
    fixed_map = _mapping(track_provenance.get("fixed_map"), "track fixed_map")
    _check(checks, "track_map_path", fixed_map.get("path"), EXPECTED_MAP_PATH)
    _check(checks, "track_map_sha256", fixed_map.get("sha256"), EXPECTED_MAP_SHA256)
    _check(checks, "track_map_point_count", fixed_map.get("point_count"), EXPECTED_MAP_POINT_COUNT)

    project_gate_shortfalls = sorted(
        [
            name for name, check in project_gate_checks.items()
            if check.get("passed") is not True
        ]
        + [f"missing:{name}" for name in missing_project_gate_checks]
    )
    for check in checks.values():
        check["status"] = "PASS" if check["passed"] else "FAIL"
        check["engineering_gated"] = True
    blocking = [name for name, check in checks.items() if not check["passed"]]
    lineage_aggregate = _mapping(
        lineage.get("aggregate"), "target_lineage.aggregate"
    )
    online_nms_scan = next(
        (
            item
            for item in _sequence(
                nms.get("threshold_scans"),
                "nms_sensitivity.threshold_scans",
            )
            if isinstance(item, dict)
            and _finite(item.get("threshold"))
            == CURRENT_ONLINE_ORIENTED_IOU_THRESHOLD
        ),
        {},
    )
    return {
        "dataset_id": dataset_id,
        "engineering_passed": not blocking,
        "blocking_failures": blocking,
        "engineering_checks": checks,
        "evaluator_engineering_checks": engineering_evaluator_checks,
        "conditional_recall_engineering_gate": {
            "denominator": "S_ref with raw_roi_points >= 3",
            "online_classifier_gate": False,
            "may_replace_S_ref_section_v_denominator": False,
            "threshold": CURRENT_RAW_GE3_CONDITIONAL_RECALL_THRESHOLD,
            **dict(raw_ge3),
            "passed": checks["raw_ge3_conditional_recall"]["passed"],
        },
        "target_lineage_conditional_retention_gate": {
            "denominator": "Stage-A-authentic visible frames with an exact Stage-A target-family label",
            "numerator": "those frames retaining any exact target-family label in Stage B",
            "a_label_frames": lineage_aggregate.get(
                "a_label_present_given_lineage_visible"
            ),
            "b_family_frames": lineage_aggregate.get(
                "target_family_any_label_given_lineage_visible"
            ),
            "retention": lineage_aggregate.get(
                "target_family_any_label_rate_given_a_label"
            ),
            "threshold": CURRENT_TARGET_LINEAGE_RETENTION_THRESHOLD,
            "passed": checks["lineage_conditional_retention"]["passed"],
            "broad_cartesian_association_used_as_truth": False,
        },
        "nms_sensitivity_advisory": {
            "population": "already-published post-final survivor set",
            "online_threshold_counterfactual": False,
            "can_recover_online_suppressed_candidates": False,
            "online_threshold": CURRENT_ONLINE_ORIENTED_IOU_THRESHOLD,
            "known_target_matches_lost_by_second_offline_pass": (
                online_nms_scan.get("lost_matched_frames_vs_baseline")
            ),
        },
        "project_gates": {
            "scope": "LOCAL_PROJECT_GATES_NOT_PAPER_SECTION_V",
            "affect_stage_b_engineering_commit": False,
            "checks": project_gate_checks,
            "shortfalls": project_gate_shortfalls,
            "status": (
                "PROJECT_GATE_SHORTFALL"
                if project_gate_shortfalls
                else "PROJECT_GATE_PASS"
            ),
        },
        "section_v": {
            "status": "NOT_OBSERVABLE",
            "reproduced": False,
            "reason": (
                "Stage B alone cannot reproduce complete paper Section V; "
                "Figure 9 comparative benchmark, Figure 10 closed-world "
                "cluster truth, and final tracking evidence are absent"
            ),
            "primary_denominator": "S_ref",
            "primary": dict(primary),
            "near_abs_x_le_40_m": evaluation.get("near_abs_x_le_40_m"),
            "project_gate_checks": project_gate_checks,
            "project_gate_shortfalls": project_gate_shortfalls,
            # Compatibility aliases.  These values are local project-gate
            # outcomes and must not be interpreted as paper comparisons.
            "comparison_checks": project_gate_checks,
            "comparison_shortfalls": project_gate_shortfalls,
            "comparison_shortfalls_scope": (
                "LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V"
            ),
            "figure_12_project_checks": {
                name: check
                for name, check in project_gate_checks.items()
                if name in PROJECT_POSE_GATE_CHECKS
            },
        },
        "result_binding": dict(canonical_binding),
        "runtime_binding": {
            "stage_a_config_sha256": stage_a_config.get("sha256"),
            "stage_b_config_sha256": stage_b_config.get("sha256"),
            "segmentation_node_sha256": _mapping(executables.get("segmentation_node"), "segmentation executable").get("sha256"),
            "vehicle_detection_node_sha256": _mapping(executables.get("vehicle_detection_node"), "vehicle executable").get("sha256"),
        },
        "reports": {name: evidence[name] for name in required_reports},
    }


def assess_current_dual_dataset(
    datasets: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    result_bag_paths: Mapping[str, Path],
    replay_time: Mapping[str, Any],
    test_evidence: Mapping[str, Any],
    external_provenance: Mapping[str, Any],
    tested_source: Mapping[str, Any],
    stage_a_acceptance: Mapping[str, Any],
    center_calibration: Mapping[str, Any],
    live_nms_bag_auditor: Callable[
        [
            Path,
            Mapping[str, Any],
            Mapping[str, Any],
            Mapping[str, Any],
        ],
        Mapping[str, Any],
    ] = _audit_current_nms_live_result_bag,
    live_lineage_auditor: Callable[
        ..., Mapping[str, Any]
    ] = recompute_lineage_evidence,
    post_read_manifest_builder: Callable[
        ..., Mapping[str, Any]
    ] = build_result_manifest,
) -> dict[str, Any]:
    """Assess the explicit Laguna run1/run2 current Stage B contract."""

    if set(datasets) != set(CURRENT_DATASET_IDS):
        raise ValueError(
            "current Stage B requires exactly run1 and run2: "
            f"observed={sorted(datasets)}"
        )
    if set(result_bag_paths) != set(CURRENT_DATASET_IDS):
        raise ValueError(
            "current Stage B requires one CLI result bag per dataset: "
            f"observed={sorted(result_bag_paths)}"
        )
    shared_checks: dict[str, dict[str, Any]] = {}
    _check(shared_checks, "stage_a_schema", stage_a_acceptance.get("schema_version"), 4)
    _check(shared_checks, "stage_a_stage", stage_a_acceptance.get("stage"), "A - Point Cloud Segmentation")
    _check(shared_checks, "stage_a_accepted", stage_a_acceptance.get("accepted"), True)
    _check(shared_checks, "stage_a_failures", stage_a_acceptance.get("failures"), [])
    stage_a_datasets = _mapping(stage_a_acceptance.get("datasets"), "stage_a_acceptance.datasets")
    _check(shared_checks, "stage_a_dataset_pair", sorted(stage_a_datasets), sorted(CURRENT_DATASET_IDS))
    for dataset_id in CURRENT_DATASET_IDS:
        _check(shared_checks, f"stage_a_{dataset_id}_accepted", _mapping(stage_a_datasets.get(dataset_id), f"stage_a {dataset_id}").get("accepted"), True)
    _check(shared_checks, "stage_a_required_commit", stage_a_acceptance.get("_required_commit"), REQUIRED_STAGE_A_COMMIT)
    _check(shared_checks, "stage_a_commit_is_ancestor", stage_a_acceptance.get("_required_commit_is_ancestor"), True)
    stage_a_thresholds = _mapping(stage_a_acceptance.get("thresholds"), "stage_a_acceptance.thresholds")
    _check(shared_checks, "stage_a_replay_frames_per_dataset", stage_a_thresholds.get("replay_frames_per_dataset"), 600)
    _check(shared_checks, "stage_a_windows_per_dataset", stage_a_thresholds.get("windows_per_dataset"), 5)
    _check(shared_checks, "stage_a_frames_per_window", stage_a_thresholds.get("frames_per_window"), 120)
    stage_a_config_sha = _current_stage_a_config_sha256(stage_a_acceptance)
    _check(shared_checks, "stage_a_canonical_config_sha256", len(str(stage_a_config_sha or "")), 64)

    _check(shared_checks, "tested_source_live_recomputed", tested_source.get("_live_recomputed_match"), True)
    _check(shared_checks, "tested_source_repository_head", tested_source.get("repository_head"), stage_a_acceptance.get("_repository_head"))
    source_entries = _sequence(tested_source.get("files"), "tested_source.files")
    source_hashes = {
        item.get("path"): item.get("sha256")
        for item in source_entries if isinstance(item, dict)
    }
    _check(shared_checks, "tested_source_stage_a_config_present", len(str(source_hashes.get("config/laguna_segmentation.yaml", ""))), 64)
    _check(shared_checks, "tested_source_stage_b_config_present", len(str(source_hashes.get("config/laguna_vehicle_detection.yaml", ""))), 64)
    target_cap = _mapping(tested_source.get("_online_target_count_cap"), "tested_source online target-count cap")
    _check(shared_checks, "no_online_target_count_cap", target_cap.get("passed"), True)
    _check(shared_checks, "scene_cardinality_not_algorithm_limit", target_cap.get("scene_cardinality_used_as_algorithm_limit"), False)
    live_nms_config = _mapping(
        tested_source.get("_live_vehicle_nms_config"),
        "tested_source live vehicle NMS config",
    )
    live_nms_identity = _mapping(
        live_nms_config.get("identity"),
        "tested_source live vehicle NMS config identity",
    )
    _check(
        shared_checks,
        "live_nms_config_sha256",
        live_nms_identity.get("sha256"),
        source_hashes.get("config/laguna_vehicle_detection.yaml"),
    )
    _check(
        shared_checks,
        "live_primary_nms_enabled",
        live_nms_config.get("oriented_iou_nms_enabled"),
        True,
    )
    _check(
        shared_checks,
        "live_final_pose_nms_enabled",
        live_nms_config.get("final_pose_oriented_iou_nms_enabled"),
        True,
    )
    _check(
        shared_checks,
        "live_online_nms_threshold",
        live_nms_config.get("oriented_iou_threshold"),
        CURRENT_ONLINE_ORIENTED_IOU_THRESHOLD,
    )

    _check(shared_checks, "test_evidence_schema", test_evidence.get("schema_version"), 1)
    _check(shared_checks, "test_evidence_artifact", test_evidence.get("artifact_kind"), "stage_b_test_evidence")
    _check(shared_checks, "test_evidence_accepted", test_evidence.get("accepted"), True)
    _check(shared_checks, "test_evidence_failures", test_evidence.get("failures"), [])
    test_source = _mapping(test_evidence.get("tested_source"), "test_evidence.tested_source")
    _check(shared_checks, "test_evidence_manifest_matches_live_source", test_source.get("manifest_sha256"), tested_source.get("manifest_sha256"))
    build = _mapping(test_evidence.get("build_evidence"), "test_evidence.build_evidence")
    _check(shared_checks, "test_binaries_exist", build.get("all_binaries_exist"), True)
    _check(shared_checks, "test_binaries_fresh", build.get("all_binaries_fresh_vs_source"), True)
    binary_hashes = {
        name: _current_runtime_binary_hashes(test_evidence, name)
        for name in ("segmentation_node", "vehicle_detection_node")
    }
    for name, hashes in binary_hashes.items():
        _at_least(shared_checks, f"fresh_{name}_binary_hashes", len(hashes), 1)

    _check(shared_checks, "replay_time_schema", replay_time.get("schema_version"), 1)
    _check(shared_checks, "replay_time_artifact", replay_time.get("artifact_kind"), "stage_b_replay_time_audit")
    _check(shared_checks, "replay_time_accepted", replay_time.get("accepted"), True)
    _check(shared_checks, "replay_time_failures", replay_time.get("failures"), [])

    _check(shared_checks, "external_provenance_schema", external_provenance.get("schema_version"), 1)
    _check(shared_checks, "external_provenance_artifact", external_provenance.get("artifact_kind"), "stage_b_dual_dataset_external_provenance")
    _check(shared_checks, "external_provenance_accepted", external_provenance.get("accepted"), True)
    _check(shared_checks, "external_provenance_failures", external_provenance.get("failures"), [])
    external_datasets = _mapping(external_provenance.get("datasets"), "external_provenance.datasets")
    _check(shared_checks, "external_provenance_dataset_pair", sorted(external_datasets), sorted(CURRENT_DATASET_IDS))
    for dataset_id in CURRENT_DATASET_IDS:
        dataset_external = _mapping(external_datasets.get(dataset_id), f"external {dataset_id}")
        _check(shared_checks, f"external_{dataset_id}_available", dataset_external.get("availability"), "AVAILABLE")
        for artifact_name in ("raw_bag", "decoded_bag"):
            artifact = _mapping(dataset_external.get(artifact_name), f"external {dataset_id} {artifact_name}")
            _check(shared_checks, f"external_{dataset_id}_{artifact_name}_path_absolute", Path(str(artifact.get("path", ""))).is_absolute(), True)
            _check(shared_checks, f"external_{dataset_id}_{artifact_name}_sha256", len(str(artifact.get("sha256", ""))), 64)
            _at_least(shared_checks, f"external_{dataset_id}_{artifact_name}_size", artifact.get("size_bytes"), 1)
    external_map = _mapping(external_provenance.get("fixed_map"), "external fixed_map")
    _check(shared_checks, "external_map_path", external_map.get("path"), EXPECTED_MAP_PATH)
    _check(shared_checks, "external_map_sha256", external_map.get("sha256"), EXPECTED_MAP_SHA256)
    _check(
        shared_checks,
        "external_map_point_count",
        external_map.get("point_count"),
        EXPECTED_MAP_POINT_COUNT,
    )
    availability = _mapping(external_provenance.get("data_availability"), "external data_availability")
    run4 = _mapping(availability.get("laguna_jul26_run4"), "run4 data availability")
    run4_checks: dict[str, dict[str, Any]] = {}
    _check(run4_checks, "status", run4.get("status"), "DATA_UNAVAILABLE")
    _check(
        run4_checks,
        "acceptance_role",
        run4.get("acceptance_role"),
        "INFORMATIONAL_ONLY",
    )
    _check(
        run4_checks,
        "algorithm_verdict_contribution",
        run4.get("algorithm_verdict_contribution"),
        False,
    )
    for check in run4_checks.values():
        check["status"] = "CONSISTENT" if check["passed"] else "INCONSISTENT"
        check["engineering_gated"] = False

    _check(shared_checks, "center_schema", center_calibration.get("schema_version"), 1)
    _check(shared_checks, "center_artifact", center_calibration.get("artifact_kind"), "stage_b_center_calibration_development_cv")
    center_inputs = _mapping(center_calibration.get("inputs"), "center_calibration.inputs")
    _check(shared_checks, "center_development_inputs_verified", center_inputs.get("development_inputs_verified"), True)
    center_scenarios = _mapping(center_inputs.get("scenarios"), "center_calibration.inputs.scenarios")
    _check(shared_checks, "center_dataset_pair", sorted(center_scenarios), sorted(CURRENT_DATASET_IDS))
    center_windows = _sequence(_mapping(center_calibration.get("fold_definition"), "center fold_definition").get("windows"), "center windows")
    _check(shared_checks, "center_ten_whole_windows", (len(center_windows), [item.get("all_frames") for item in center_windows if isinstance(item, dict)]), (10, [120] * 10))

    dataset_reports = {}
    for dataset_id in CURRENT_DATASET_IDS:
        dataset_reports[dataset_id] = _current_dataset_assessment(
            dataset_id,
            datasets[dataset_id],
            tested_source_hashes=source_hashes,
            stage_a_config_sha256=stage_a_config_sha,
            external_dataset=_mapping(external_datasets.get(dataset_id), f"external {dataset_id}"),
            runtime_binary_hashes=binary_hashes,
            live_nms_config=live_nms_config,
            result_bag_path=result_bag_paths[dataset_id],
            live_nms_bag_auditor=live_nms_bag_auditor,
            live_lineage_auditor=live_lineage_auditor,
            post_read_manifest_builder=post_read_manifest_builder,
        )
        scenario = _mapping(center_scenarios.get(dataset_id), f"center scenario {dataset_id}")
        _check(shared_checks, f"center_{dataset_id}_input_verified", scenario.get("input_contract_verified"), True)
        _check(
            shared_checks,
            f"center_{dataset_id}_verification_mode",
            scenario.get("verification_mode"),
            "canonical_manifest_dataset_time_contract",
        )
        _check(shared_checks, f"center_{dataset_id}_dataset_identity", scenario.get("dataset_id"), dataset_id)
        _check(shared_checks, f"center_{dataset_id}_temporal_contract", scenario.get("temporal_contract"), CURRENT_TEMPORAL_CONTRACT)
        _check(shared_checks, f"center_{dataset_id}_result_binding", scenario.get("result_binding"), dataset_reports[dataset_id]["result_binding"])

    runtime_fields = (
        "stage_a_config_sha256",
        "stage_b_config_sha256",
        "segmentation_node_sha256",
        "vehicle_detection_node_sha256",
    )
    for field in runtime_fields:
        _check(
            shared_checks,
            f"cross_dataset_{field}",
            dataset_reports[CURRENT_DATASET_IDS[0]]["runtime_binding"][field],
            dataset_reports[CURRENT_DATASET_IDS[1]]["runtime_binding"][field],
        )

    for check in shared_checks.values():
        check["status"] = "PASS" if check["passed"] else "FAIL"
        check["engineering_gated"] = True
    blocking_failures = [
        f"shared:{name}" for name, check in shared_checks.items()
        if not check["passed"]
    ]
    for dataset_id, dataset_report in dataset_reports.items():
        blocking_failures.extend(
            f"{dataset_id}:{name}"
            for name in dataset_report["blocking_failures"]
        )
    project_gate_shortfalls = {
        dataset_id: report["project_gates"]["shortfalls"]
        for dataset_id, report in dataset_reports.items()
        if report["project_gates"]["shortfalls"]
    }
    engineering_passed = not blocking_failures
    return {
        "schema_version": 3,
        "artifact_kind": "stage_b_dual_dataset_combined_acceptance",
        "stage": "B - Vehicle Detection and Pose Estimation",
        "contract_mode": "laguna_jul26_run1_run2_current_v1",
        "engineering_verdict": "PASS" if engineering_passed else "FAIL",
        "engineering_checkpoint_passed": engineering_passed,
        "engineering_accepted": engineering_passed,
        "commit_allowed": engineering_passed,
        "section_v_verdict": "NOT_OBSERVABLE",
        "section_v_reproduced": False,
        "final_pipeline_acceptance_passed": False,
        "blocking_failures": blocking_failures,
        "project_gates": {
            "scope": "LOCAL_PROJECT_GATES_NOT_PAPER_SECTION_V",
            "affect_stage_b_engineering_commit": False,
            "status": (
                "PROJECT_GATE_SHORTFALL"
                if project_gate_shortfalls
                else "PROJECT_GATE_PASS"
            ),
            "shortfalls": project_gate_shortfalls,
        },
        "project_gate_shortfalls": project_gate_shortfalls,
        # Compatibility alias for existing artifact readers.  These are local
        # project-gate outcomes, never paper Section V comparison failures.
        "comparison_shortfalls": project_gate_shortfalls,
        "comparison_shortfalls_scope": (
            "LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V"
        ),
        "verdict_contract": {
            "raw_ge3_conditional_recall_is_engineering_gate": True,
            "raw_ge3_threshold": CURRENT_RAW_GE3_CONDITIONAL_RECALL_THRESHOLD,
            "global_near_recall_and_3m_pose_are_project_gates": True,
            "project_gate_thresholds_and_outcomes_preserved": True,
            "project_gate_shortfall_is_not_paper_comparison_shortfall": True,
            "stage_b_section_v_status_always_not_observable": True,
            "stage_b_can_claim_section_v_reproduced": False,
            "conditional_gate_does_not_create_online_minimum_return_gate": True,
            "online_target_count_cap_applied": False,
            "scene_vehicle_count_used_as_algorithm_limit": False,
            "cybertruck_has_ground_truth": False,
            "broad_cartesian_association_used_as_semantic_truth": False,
            "nms_sensitivity_is_online_threshold_counterfactual": False,
            "semantic_false_positive_probability_established": False,
        },
        "shared_evidence": {
            "passed": all(check["passed"] for check in shared_checks.values()),
            "checks": shared_checks,
            "stage_a_acceptance": stage_a_acceptance,
            "tested_source": tested_source,
            "test_evidence": test_evidence,
            "replay_time": replay_time,
            "center_calibration": center_calibration,
            "external_provenance": external_provenance,
        },
        "datasets": dataset_reports,
        "data_availability": {
            "laguna_jul26_run4": {
                **dict(run4),
                "contract_checks": run4_checks,
                "acceptance_gated": False,
                "algorithm_pass": None,
                "algorithm_fail": None,
            }
        },
    }


def assess(
    evaluation: Mapping[str, Any],
    raw_observability: Mapping[str, Any],
    false_positive_proxy: Mapping[str, Any],
    dimension_sensitivity: Mapping[str, Any],
    wire_audit: Mapping[str, Any],
    motion_distortion: Mapping[str, Any],
    replay_time: Mapping[str, Any],
    track_reference: Mapping[str, Any],
    test_evidence: Mapping[str, Any],
    external_provenance: Mapping[str, Any],
    tested_source: Mapping[str, Any],
    result_manifest: Mapping[str, Any],
    stage_a_acceptance: Mapping[str, Any],
    capture_report: Mapping[str, Any],
    center_calibration: Mapping[str, Any],
) -> dict[str, Any]:
    """Create a combined, two-layer Stage B verdict."""

    cross_tab = build_observable_cross_tab(
        evaluation, raw_observability
    )
    motion_advisory = build_motion_distortion_advisory(
        evaluation, motion_distortion
    )
    acceptance = _mapping(
        evaluation.get("acceptance"), "evaluation.acceptance"
    )
    evaluator_checks = _mapping(
        acceptance.get("checks"), "evaluation.acceptance.checks"
    )

    engineering_checks: dict[str, Any] = {}
    project_gate_checks: dict[str, Any] = {}
    for name, raw_check in evaluator_checks.items():
        check = dict(_mapping(raw_check, f"evaluator check {name}"))
        check["source"] = "stage_b_pose_evaluator"
        if name in PROJECT_GATE_CHECKS:
            check["status"] = (
                "PROJECT_GATE_PASS"
                if check.get("passed") is True
                else "PROJECT_GATE_SHORTFALL"
            )
            check["engineering_gated"] = False
            check["scope"] = "LOCAL_PROJECT_GATE_NOT_PAPER_SECTION_V"
            check["paper_requirement"] = False
            if name in PROJECT_POSE_GATE_CHECKS:
                check["paper_publishes_this_numeric_threshold"] = False
            project_gate_checks[name] = check
        else:
            check["status"] = (
                "PASS" if check.get("passed") is True else "FAIL"
            )
            check["engineering_gated"] = True
            engineering_checks[name] = check

    evidence_checks = _evidence_checks(
        evaluation,
        raw_observability,
        false_positive_proxy,
        dimension_sensitivity,
        wire_audit,
        motion_distortion,
        replay_time,
        track_reference,
        test_evidence,
        cross_tab,
        external_provenance,
        tested_source,
        result_manifest,
        stage_a_acceptance,
        capture_report,
        center_calibration,
    )
    for check in evidence_checks.values():
        check["status"] = "PASS" if check["passed"] else "FAIL"
        check["engineering_gated"] = True
    false_positive_proxy_evidence_passed = all(
        check.get("passed") is True
        for name, check in evidence_checks.items()
        if name.startswith("false_positive_proxy_")
    )

    blocking_failures = [
        f"evaluator:{name}"
        for name, check in engineering_checks.items()
        if check.get("passed") is not True
    ]
    blocking_failures.extend(
        f"evidence:{name}"
        for name, check in evidence_checks.items()
        if check.get("passed") is not True
    )
    project_gate_shortfalls = [
        name
        for name, check in project_gate_checks.items()
        if check.get("status") == "PROJECT_GATE_SHORTFALL"
    ]
    recall_project_gate_checks = {
        name: check
        for name, check in project_gate_checks.items()
        if name in PROJECT_RECALL_GATE_CHECKS
    }
    pose_project_gate_checks = {
        name: check
        for name, check in project_gate_checks.items()
        if name in PROJECT_POSE_GATE_CHECKS
    }

    primary = cross_tab["figure_11_primary"]
    engineering_verdict = "PASS" if not blocking_failures else "FAIL"

    signed_bins = _mapping(
        evaluation.get("signed_x_bins_m"),
        "evaluation.signed_x_bins_m",
    )
    not_observable = [
        {
            "claim": "semantic_false_positive_probability",
            "status": "NOT_OBSERVABLE",
            "reason": (
                "the id=10 transponder reference is not exhaustive "
                "point-level semantic ground truth, and Laguna contains a "
                "known untracked Tesla Cybertruck observation vehicle; "
                "detections outside id=10 are therefore unresolved"
            ),
            "open_world_scene": True,
            "known_untracked_observation_vehicle": "Tesla Cybertruck",
            "deferred_to": "Stage C final pipeline acceptance",
        },
        {
            "claim": "paper_50_percent_detection_probability_at_80m_ahead",
            "status": "NOT_OBSERVABLE",
            "evidence_bin": "[80,90)",
            "S_ref": signed_bins.get("[80,90)", {}).get("eligible"),
            "reason": "the frozen bin lacks a Section V-comparable denominator",
            "deferred_to": "Stage C final pipeline acceptance",
        },
        {
            "claim": "paper_detection_range_to_90m_ahead",
            "status": "NOT_OBSERVABLE",
            "evidence_bin": "[90,100)",
            "S_ref": signed_bins.get("[90,100)", {}).get("eligible"),
            "reason": (
                "the frozen bin lacks a Section V-comparable denominator; "
                "nearest-reference association alone is not a raw-return "
                "range witness"
            ),
            "deferred_to": "Stage C final pipeline acceptance",
        },
        {
            "claim": "paper_detection_range_to_85m_behind",
            "status": "NOT_OBSERVABLE",
            "evidence_bin": "[-90,-80)",
            "S_ref": signed_bins.get("[-90,-80)", {}).get("eligible"),
            "reason": (
                "the frozen bin lacks a Section V-comparable denominator "
                "and the raw-return audit reports no target-ROI returns"
            ),
            "deferred_to": "Stage C final pipeline acceptance",
        },
    ]
    # Stage B has neither the final tracker evidence nor all paper comparison
    # evidence.  Local gate outcomes can never upgrade or downgrade this paper
    # status.
    section_v_verdict = "NOT_OBSERVABLE"

    engineering_checkpoint_passed = engineering_verdict == "PASS"
    section_v_reproduced = False
    # Stage B is an engineering checkpoint in the user's required A -> B -> C
    # sequence.  Its commit gate can only depend on evidence observable at this
    # stage.  Full Section V reproduction includes tracking and exhaustive
    # false-positive truth, so that claim is retained as a distinct final
    # Stage-C gate instead of making Stage B impossible to complete.
    commit_allowed = engineering_checkpoint_passed
    final_pipeline_acceptance_passed = (
        engineering_checkpoint_passed and section_v_reproduced
    )

    return {
        "schema_version": 2,
        "stage": "B - Vehicle Detection and Pose Estimation",
        "engineering_verdict": engineering_verdict,
        "engineering_checkpoint_passed": engineering_checkpoint_passed,
        # Retained as a compatibility alias for existing evidence readers.
        "engineering_accepted": engineering_checkpoint_passed,
        "section_v_verdict": section_v_verdict,
        "section_v_reproduced": section_v_reproduced,
        "commit_allowed": commit_allowed,
        "final_pipeline_acceptance_passed": (
            final_pipeline_acceptance_passed
        ),
        "verdict_contract": {
            "stage_b_commit_requires": (
                "observable Stage B engineering and evidence checks PASS"
            ),
            "full_section_v_acceptance_requires": (
                "final Stage C pipeline evidence and section_v_reproduced=true"
            ),
            "global_near_recall_and_3m_pose_are_project_gates": True,
            "project_gate_thresholds_and_outcomes_preserved": True,
            "project_gate_shortfall_is_not_paper_comparison_shortfall": True,
            "stage_b_section_v_status_always_not_observable": True,
            "stage_b_can_claim_section_v_reproduced": False,
            "not_observable_is_not_pass": True,
            "section_v_final_acceptance_deferred_to_stage_c": True,
            "stage_c_may_start_only_after_stage_b_commit": True,
            "stage_c_must_not_start_when_stage_b_commit_disallowed": True,
        },
        "legacy_evaluator": {
            "verdict": evaluation.get("verdict"),
            "accepted": evaluation.get("accepted"),
            "failures": acceptance.get("failures"),
            "all_original_checks_preserved": True,
        },
        "engineering_checks": engineering_checks,
        "evidence_integrity": {
            "complete": all(
                check["passed"] for check in evidence_checks.values()
            ),
            "checks": evidence_checks,
        },
        "blocking_failures": blocking_failures,
        "project_gates": {
            "scope": "LOCAL_PROJECT_GATES_NOT_PAPER_SECTION_V",
            "affect_stage_b_engineering_commit": False,
            "checks": project_gate_checks,
            "shortfalls": project_gate_shortfalls,
            "status": (
                "PROJECT_GATE_SHORTFALL"
                if project_gate_shortfalls
                else "PROJECT_GATE_PASS"
            ),
        },
        "project_gate_shortfalls": project_gate_shortfalls,
        "section_v": {
            "status": "NOT_OBSERVABLE",
            "reproduced": False,
            "stage_b_only": True,
            "figure_11": {
                "status": "NOT_OBSERVABLE",
                "reason": (
                    "Stage B lacks the paper Figure 9 benchmark and Figure "
                    "10 closed-world cluster truth, while this Figure 11 "
                    "capture is not a full final-pipeline reproduction"
                ),
                "primary_denominator": "S_ref",
                "primary": primary,
                "near_abs_x_le_40_m": evaluation.get(
                    "near_abs_x_le_40_m"
                ),
                "signed_x_bins_m": evaluation.get("signed_x_bins_m"),
                "project_gate_checks": recall_project_gate_checks,
                "project_gate_shortfalls": [
                    name
                    for name in project_gate_shortfalls
                    if name in PROJECT_RECALL_GATE_CHECKS
                ],
                # Compatibility aliases for readers of the previous schema.
                "comparison_checks": recall_project_gate_checks,
                "shortfalls": [
                    name
                    for name in project_gate_shortfalls
                    if name in PROJECT_RECALL_GATE_CHECKS
                ],
                "comparison_alias_scope": (
                    "LOCAL_PROJECT_GATES_NOT_PAPER_SECTION_V"
                ),
                "raw_observability": cross_tab[
                    "raw_return_capability_diagnostics"
                ],
                "conditional_false_positive_proxy": {
                    "status": (
                        "EVIDENCE_ACCEPTED"
                        if false_positive_proxy_evidence_passed
                        else "EVIDENCE_REJECTED"
                    ),
                    "evidence_integrity_passed": (
                        false_positive_proxy_evidence_passed
                    ),
                    "verdict_scope": false_positive_proxy.get(
                        "verdict_scope"
                    ),
                    "conditional_on": false_positive_proxy.get(
                        "contract", {}
                    ).get("assumption"),
                    "independent_semantic_ground_truth": False,
                    "semantic_false_positive_probability_established": (
                        False
                    ),
                    "rate_acceptance_threshold": None,
                    "rate_is_engineering_gate": False,
                    "denominator": false_positive_proxy.get(
                        "contract", {}
                    ).get("false_positive_denominator"),
                    "classification_counts": false_positive_proxy.get(
                        "nominal", {}
                    ).get("classification_counts"),
                    "target_detection": false_positive_proxy.get(
                        "nominal", {}
                    ).get("target_detection"),
                    "false_positive_proxy": false_positive_proxy.get(
                        "nominal", {}
                    ).get("false_positive_proxy"),
                    "sensitivity": false_positive_proxy.get(
                        "sensitivity"
                    ),
                    "limitations": false_positive_proxy.get(
                        "limitations"
                    ),
                },
            },
            "figure_12": {
                "status": "REPORTED_NO_PAPER_HARD_THRESHOLD",
                "paper_publishes_numeric_position_error_limit": False,
                "paper_comparable_quantities": {
                    "definition": (
                        "Figure 12 plots separate signed x_map, y_map, "
                        "x_rel, and y_rel error distributions"
                    ),
                    "base_link": evaluation.get("figure_12", {}).get(
                        "base_link"
                    ),
                    "map": evaluation.get("figure_12", {}).get("map"),
                },
                "radial_position_error": {
                    "status": (
                        "PROJECT_DIAGNOSTIC_NOT_A_FIGURE_12_QUANTITY"
                    ),
                    "base_link": evaluation.get("pose", {}).get(
                        "position_error_m"
                    ),
                    "map": evaluation.get("pose_map_frame", {}).get(
                        "position_error_m"
                    ),
                    "must_not_be_compared_to_paper_figure_12": True,
                },
                "project_gate_checks": pose_project_gate_checks,
                "legacy_project_threshold_checks": pose_project_gate_checks,
                "pose": evaluation.get("pose"),
                "pose_map_frame": evaluation.get("pose_map_frame"),
                "figure_12_report": evaluation.get("figure_12"),
            },
            "not_observable": not_observable,
        },
        # Compatibility alias.  Historically this field was presented as a
        # paper comparison; it now aliases local project-gate shortfalls only.
        "comparison_shortfalls": project_gate_shortfalls,
        "comparison_shortfalls_scope": (
            "LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V"
        ),
        "not_observable": not_observable,
        "observability_cross_tab": cross_tab,
        "dimension_sensitivity": {
            "method": dimension_sensitivity.get("method"),
            "configuration": dimension_sensitivity.get("configuration"),
            "cohort": dimension_sensitivity.get("cohort"),
            "nominal_online_reproduction": dimension_sensitivity.get(
                "nominal_online_reproduction"
            ),
            "variants": dimension_sensitivity.get("variants"),
            "limitations": dimension_sensitivity.get("limitations"),
        },
        "wire_audit": wire_audit,
        "false_positive_proxy": false_positive_proxy,
        "replay_time": replay_time,
        "track_reference": track_reference,
        "motion_distortion": {
            "schema_version": motion_distortion.get("schema_version"),
            "artifact": motion_distortion.get("artifact"),
            "planar_only": motion_distortion.get("planar_only"),
            "acceptance_gated": motion_distortion.get(
                "acceptance_gated"
            ),
            "summary": motion_distortion.get("summary"),
            "timing": motion_distortion.get("timing"),
            "paper_alignment": motion_distortion.get(
                "paper_alignment"
            ),
            "deskew_evidence": motion_distortion.get(
                "deskew_evidence"
            ),
            "evidence_binding": motion_distortion.get(
                "evidence_binding"
            ),
            "reference": motion_distortion.get("reference"),
            "provenance": motion_distortion.get("provenance"),
            "limitations": motion_distortion.get("limitations"),
            "per_stamp_frames_retained_in_input_evidence": True,
        },
        "motion_distortion_advisory": motion_advisory,
        "test_evidence": test_evidence,
        "tested_source": tested_source,
        "result_manifest": result_manifest,
        "stage_a_acceptance": stage_a_acceptance,
        "capture_report": capture_report,
        "center_calibration": center_calibration,
        "latency_ms": evaluation.get("latency_ms"),
        "total_latency_ms": evaluation.get("total_latency_ms"),
        "reference": evaluation.get("reference"),
        "provenance": {
            "figure_11_denominator": "S_ref",
            "raw_input_dimensionality": raw_observability.get(
                "methodology_alignment", {}
            ).get("input_dimensionality"),
            "stage_b_state": raw_observability.get(
                "methodology_alignment", {}
            ).get("stage_b_state"),
            "map_sha256": evaluation.get("diagnostics", {})
            .get("final", {})
            .get("values", {})
            .get("map_sha256"),
            "map_reanchor_applied": evaluation.get("diagnostics", {})
            .get("final", {})
            .get("values", {})
            .get("map_reanchor_applied"),
            "decoder_reimplemented_here": False,
            "external_sources": external_provenance,
            "race_common_extrinsics": raw_observability.get(
                "configuration", {}
            ).get("race_common_extrinsics"),
            "raw_observability_limitations": raw_observability.get(
                "limitations"
            ),
        },
    }


_DATASET_CLI_FIELDS = (
    "evaluation",
    "raw_observability",
    "false_positive_proxy",
    "dimension_sensitivity",
    "wire_audit",
    "motion_distortion",
    "track_reference",
    "capture_report",
    "result_bag",
    "result_manifest",
)
_CURRENT_DATASET_CLI_FIELDS = (
    *_DATASET_CLI_FIELDS,
    "target_lineage",
    "nms_sensitivity",
)


def _add_dataset_arguments(
    parser: argparse.ArgumentParser, prefix: str | None
) -> None:
    fields = (
        _CURRENT_DATASET_CLI_FIELDS
        if prefix is not None
        else _DATASET_CLI_FIELDS
    )
    for field in fields:
        option_name = field.replace("_", "-")
        option = (
            f"--{prefix}-{option_name}"
            if prefix is not None
            else f"--{option_name}"
        )
        destination = f"{prefix}_{field}" if prefix is not None else field
        parser.add_argument(option, dest=destination, type=Path)


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Combine Stage B engineering gates, Section V comparisons, "
            "and raw-return observability."
        )
    )
    parser.add_argument(
        "--current-dual-dataset-contract",
        action="store_true",
        help=(
            "require explicit Laguna Jul26 run1/run2 evidence sets under "
            "the current 5x120, 84-byte scan-end-offset-v1 contract"
        ),
    )
    _add_dataset_arguments(parser, None)
    _add_dataset_arguments(parser, "run1")
    _add_dataset_arguments(parser, "run2")
    parser.add_argument("--replay-time", type=Path, required=True)
    parser.add_argument("--test-evidence", type=Path, required=True)
    parser.add_argument("--center-calibration", type=Path, required=True)
    parser.add_argument("--stage-a-acceptance", type=Path, required=True)
    parser.add_argument(
        "--external-provenance",
        type=Path,
        required=True,
        help="explicit pre-audited external provenance JSON",
    )
    parser.add_argument(
        "--tested-source",
        type=Path,
        required=True,
        help="explicit tested-source manifest, rechecked against live files",
    )
    parser.add_argument("--output", type=Path)
    return parser


def _dataset_arguments(
    arguments: argparse.Namespace, prefix: str | None
) -> dict[str, Path | None]:
    fields = (
        _CURRENT_DATASET_CLI_FIELDS
        if prefix is not None
        else _DATASET_CLI_FIELDS
    )
    return {
        field: getattr(
            arguments,
            f"{prefix}_{field}" if prefix is not None else field,
        )
        for field in fields
    }


def _validate_contract_arguments(arguments: argparse.Namespace) -> None:
    legacy = _dataset_arguments(arguments, None)
    current = {
        prefix: _dataset_arguments(arguments, prefix)
        for prefix in ("run1", "run2")
    }
    if arguments.current_dual_dataset_contract:
        legacy_supplied = sorted(
            name for name, value in legacy.items() if value is not None
        )
        missing = {
            prefix: sorted(
                name for name, value in values.items() if value is None
            )
            for prefix, values in current.items()
        }
        missing = {
            prefix: names for prefix, names in missing.items() if names
        }
        if legacy_supplied or missing:
            raise ValueError(
                "current dual-dataset mode requires only complete explicit "
                "--run1-* and --run2-* sets: "
                f"legacy_supplied={legacy_supplied}, missing={missing}"
            )
        return

    current_supplied = sorted(
        f"{prefix}.{name}"
        for prefix, values in current.items()
        for name, value in values.items()
        if value is not None
    )
    missing_legacy = sorted(
        name for name, value in legacy.items() if value is None
    )
    if current_supplied or missing_legacy:
        raise ValueError(
            "legacy mode requires the complete unsuffixed evidence set and "
            "does not accept --run1-* or --run2-* arguments: "
            f"current_supplied={current_supplied}, "
            f"missing_legacy={missing_legacy}"
        )


def _input_paths(arguments: argparse.Namespace) -> Iterable[Path]:
    _validate_contract_arguments(arguments)
    prefixes: tuple[str | None, ...] = (
        ("run1", "run2")
        if arguments.current_dual_dataset_contract
        else (None,)
    )
    for prefix in prefixes:
        values = _dataset_arguments(arguments, prefix)
        fields = (
            _CURRENT_DATASET_CLI_FIELDS
            if prefix is not None
            else _DATASET_CLI_FIELDS
        )
        for field in fields:
            if field == "result_bag":
                continue
            path = values[field]
            if path is None:
                raise ValueError(f"missing {prefix or 'legacy'}.{field}")
            yield path
    yield arguments.replay_time
    yield arguments.test_evidence
    yield arguments.center_calibration
    yield arguments.stage_a_acceptance
    yield arguments.external_provenance
    yield arguments.tested_source


def _live_bound_result_manifest(
    supplied: Mapping[str, Any], result_bag: Path
) -> dict[str, Any]:
    enriched = dict(supplied)
    (
        expected_frames,
        expected_windows,
        expected_frames_per_window,
    ) = _result_manifest_layout(supplied)
    live = build_result_manifest(
        result_bag,
        expected_frames=expected_frames,
        expected_windows=expected_windows,
        expected_frames_per_window=expected_frames_per_window,
    )
    enriched["_live_recomputed_match"] = supplied == live
    enriched["_requested_result_bag_path"] = str(result_bag.resolve())
    return enriched


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        paths = list(_input_paths(arguments))
        snapshots_by_resolved_path: dict[
            Path, tuple[dict[str, Any], dict[str, Any]]
        ] = {}
        loaded: dict[Path, dict[str, Any]] = {}
        input_identities: dict[Path, dict[str, Any]] = {}
        for path in paths:
            resolved = path.resolve(strict=True)
            if resolved not in snapshots_by_resolved_path:
                snapshots_by_resolved_path[resolved] = (
                    load_report_snapshot(resolved)
                )
            report_snapshot, identity_snapshot = (
                snapshots_by_resolved_path[resolved]
            )
            loaded[path] = report_snapshot
            input_identities[path] = identity_snapshot

        def cli_json_identity(path: Path) -> dict[str, Any]:
            try:
                return dict(input_identities[path])
            except KeyError as error:
                raise ValueError(
                    f"JSON path was not captured as a CLI snapshot: {path}"
                ) from error

        repository = Path(__file__).resolve().parents[1]
        supplied_tested_source = dict(loaded[arguments.tested_source])
        live_tested_source = audit_tested_source(repository)
        supplied_tested_source["_live_recomputed_match"] = (
            loaded[arguments.tested_source] == live_tested_source
        )

        supplied_stage_a = dict(loaded[arguments.stage_a_acceptance])
        repository_head = _git_head(repository)
        supplied_stage_a["_required_commit"] = REQUIRED_STAGE_A_COMMIT
        supplied_stage_a["_required_commit_is_ancestor"] = _git_is_ancestor(
            repository, REQUIRED_STAGE_A_COMMIT, repository_head
        )
        supplied_stage_a["_repository_head"] = repository_head

        if arguments.current_dual_dataset_contract:
            supplied_tested_source["_online_target_count_cap"] = (
                audit_online_target_count_cap(repository)
            )
            supplied_tested_source["_live_vehicle_nms_config"] = (
                _current_vehicle_nms_config_evidence(repository)
            )
            datasets: dict[
                str, dict[str, Mapping[str, Any]]
            ] = {}
            result_bag_paths: dict[str, Path] = {}
            for dataset_id, prefix in zip(
                CURRENT_DATASET_IDS, ("run1", "run2"), strict=True
            ):
                values = _dataset_arguments(arguments, prefix)
                required_values = {
                    name: value
                    for name, value in values.items()
                    if value is not None
                }
                result_manifest_path = required_values["result_manifest"]
                result_bag_path = required_values["result_bag"]
                result_bag_paths[dataset_id] = result_bag_path
                result_manifest = _live_bound_result_manifest(
                    loaded[result_manifest_path], result_bag_path
                )
                result_manifest["_evidence_file_identity"] = (
                    cli_json_identity(result_manifest_path)
                )

                def current_evidence(name: str) -> dict[str, Any]:
                    path = required_values[name]
                    enriched = dict(loaded[path])
                    enriched["_evidence_file_identity"] = (
                        cli_json_identity(path)
                    )
                    return enriched

                datasets[dataset_id] = {
                    "evaluation": current_evidence("evaluation"),
                    "raw_observability": current_evidence(
                        "raw_observability"
                    ),
                    "false_positive_proxy": current_evidence(
                        "false_positive_proxy"
                    ),
                    "dimension_sensitivity": current_evidence(
                        "dimension_sensitivity"
                    ),
                    "wire_audit": current_evidence("wire_audit"),
                    "motion_distortion": current_evidence(
                        "motion_distortion"
                    ),
                    "track_reference": current_evidence(
                        "track_reference"
                    ),
                    "target_lineage": current_evidence(
                        "target_lineage"
                    ),
                    "nms_sensitivity": current_evidence(
                        "nms_sensitivity"
                    ),
                    "capture_report": current_evidence("capture_report"),
                    "result_manifest": result_manifest,
                }
            report = assess_current_dual_dataset(
                datasets,
                result_bag_paths=result_bag_paths,
                replay_time=loaded[arguments.replay_time],
                test_evidence=loaded[arguments.test_evidence],
                external_provenance=loaded[
                    arguments.external_provenance
                ],
                tested_source=supplied_tested_source,
                stage_a_acceptance=supplied_stage_a,
                center_calibration=loaded[arguments.center_calibration],
                live_nms_bag_auditor=(
                    _audit_current_nms_live_result_bag
                ),
                live_lineage_auditor=recompute_lineage_evidence,
                post_read_manifest_builder=build_result_manifest,
            )
            evidence_paths = paths
        else:
            legacy_values = _dataset_arguments(arguments, None)
            supplied_result_manifest = _live_bound_result_manifest(
                loaded[legacy_values["result_manifest"]],
                legacy_values["result_bag"],
            )
            supplied_capture_report = dict(
                loaded[legacy_values["capture_report"]]
            )
            supplied_capture_report["_file_identity"] = (
                cli_json_identity(legacy_values["capture_report"])
            )
            launch_log_path, launch_log_evidence = (
                _capture_launch_log_evidence(supplied_capture_report)
            )
            supplied_capture_report["_launch_log_evidence"] = (
                launch_log_evidence
            )
            supplied_center_calibration = dict(
                loaded[arguments.center_calibration]
            )
            supplied_center_calibration["_file_identity"] = (
                cli_json_identity(arguments.center_calibration)
            )
            supplied_center_calibration[
                "_live_vehicle_detection_config"
            ] = _vehicle_detection_config_evidence(repository)
            report = assess(
                loaded[legacy_values["evaluation"]],
                loaded[legacy_values["raw_observability"]],
                loaded[legacy_values["false_positive_proxy"]],
                loaded[legacy_values["dimension_sensitivity"]],
                loaded[legacy_values["wire_audit"]],
                loaded[legacy_values["motion_distortion"]],
                loaded[arguments.replay_time],
                loaded[legacy_values["track_reference"]],
                loaded[arguments.test_evidence],
                loaded[arguments.external_provenance],
                supplied_tested_source,
                supplied_result_manifest,
                supplied_stage_a,
                supplied_capture_report,
                supplied_center_calibration,
            )
            evidence_paths = [*paths, launch_log_path]
        report["evidence_files"] = [
            (
                cli_json_identity(path)
                if path in input_identities
                else evidence_file_identity(path)
            )
            for path in evidence_paths
        ]
        rendered = json.dumps(report, indent=2, sort_keys=True)
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(rendered + "\n", encoding="utf-8")
            print(
                json.dumps(
                    {
                        "output": str(arguments.output.resolve()),
                        "engineering_verdict": report[
                            "engineering_verdict"
                        ],
                        "engineering_checkpoint_passed": report[
                            "engineering_checkpoint_passed"
                        ],
                        "commit_allowed": report["commit_allowed"],
                        "blocking_failures": report[
                            "blocking_failures"
                        ],
                        "section_v_verdict": report[
                            "section_v_verdict"
                        ],
                        "comparison_shortfalls": report[
                            "comparison_shortfalls"
                        ],
                    },
                    sort_keys=True,
                )
            )
        else:
            print(rendered)
        if not report["engineering_checkpoint_passed"]:
            return 2
        return 0 if report["commit_allowed"] else 2
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"Stage B acceptance error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
