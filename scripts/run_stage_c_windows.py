#!/usr/bin/env python3
"""Plan or execute the canonical Stage-C replay over the sealed Stage-B bag.

This runner deliberately consumes the already-produced Stage-B result bag.  It
does not replay or decode raw LiDAR.  Before starting any process it binds the
input to the immutable Stage-B bag digest, semantic-stamp digest, five
120-frame windows, and the frozen Stage-B evaluation sets.

``--plan-only`` is useful while the Stage-C ROS node is still under
development.  A plan is never an acceptance artifact: it records
``execution_status=NOT_RUN`` and ``accepted_for_evaluation=false``.  Execution
requires an explicit tracker command and records the input plus caller-named
Stage-C output topics.  Even a complete capture is only *eligible for
evaluation*; it is not a Stage-C PASS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import signal
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, IO, Mapping, Sequence

import yaml

from generate_stage_c_tested_source import (
    bag_identity,
    build_source_identity,
)


SCHEMA_VERSION = 1
ARTIFACT_KIND = "stage_c_formal_replay_capture_manifest"
LEGACY_TEMPORAL_CONTRACT = "legacy-header"
SCAN_END_TEMPORAL_CONTRACT = "scan-end-offset-v1"
TEMPORAL_CONTRACTS = (
    LEGACY_TEMPORAL_CONTRACT,
    SCAN_END_TEMPORAL_CONTRACT,
)
SCAN_END_MAXIMUM_PAST_OFFSET_S = 0.12
SCAN_END_FUTURE_TOLERANCE_S = 1.0e-9
REPOSITORY_RELATIVE_PATH_POLICY = "repository-relative-allowlist"
MANIFEST_BOUND_ANY_PATH_POLICY = "manifest-bound-any-path"
STAGE_B_PATH_POLICIES = frozenset(
    {
        REPOSITORY_RELATIVE_PATH_POLICY,
        MANIFEST_BOUND_ANY_PATH_POLICY,
    }
)


@dataclass(frozen=True)
class StageBCheckpointBinding:
    """Immutable Stage-B checkpoint and runtime evidence required by Stage C."""

    checkpoint_commit: str
    acceptance_sha256: str
    acceptance_repository_path: Path
    acceptance_dataset_key: str
    required_stage_a_commit: str
    tested_repository_head: str
    segmentation_config_sha256: str
    vehicle_detection_config_sha256: str
    segmentation_node_sha256: str
    vehicle_detection_node_sha256: str


@dataclass(frozen=True)
class StageBContractProfile:
    """One exact, allowlisted Stage-B input cohort."""

    name: str
    development_only: bool
    aggregate_sha256: str
    semantic_stamp_sha256: str
    bag_relative_path: Path | None
    manifest_relative_path: Path | None
    evaluation_relative_path: Path | None
    frames: int
    windows: int
    frames_per_window: int
    forward_gap_resets: int
    s_ref: int
    s_meas: int
    s_ref_by_window: tuple[int, ...]
    s_meas_by_window: tuple[int, ...]
    temporal_contract: str = LEGACY_TEMPORAL_CONTRACT
    path_policy: str = REPOSITORY_RELATIVE_PATH_POLICY
    checkpoint_binding: StageBCheckpointBinding | None = None


DEFAULT_STAGE_B_CONTRACT = "sealed5-v1"
STAGE_B_CONTRACT_PROFILES = {
    DEFAULT_STAGE_B_CONTRACT: StageBContractProfile(
        name=DEFAULT_STAGE_B_CONTRACT,
        development_only=False,
        temporal_contract=LEGACY_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "209cbbeb195c4674f5d3dfa17568fbfbc"
            "96d2c85a46b7c7140028ccb18b79096"
        ),
        semantic_stamp_sha256=(
            "9418d29d6de3f4d2a13a2d734cc046e"
            "7f9af6471601afc841d3e50327e523f1c"
        ),
        bag_relative_path=(
            Path("stage_b_artifacts") / "stage_b_prod_sealed5_v1"
        ),
        manifest_relative_path=Path(
            "stage_b_artifacts/stage_b_prod_sealed5_v1_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_b_artifacts/stage_b_prod_sealed5_v1_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=392,
        s_ref_by_window=(120, 116, 118, 114, 120),
        s_meas_by_window=(120, 9, 33, 111, 119),
    ),
    "ego-dedup5-v1": StageBContractProfile(
        name="ego-dedup5-v1",
        development_only=True,
        temporal_contract=LEGACY_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "baf1f8e16bb967e3cf279f42185a6433e"
            "f7cedd40a473e46af4eeeea2a89d188"
        ),
        semantic_stamp_sha256=(
            "9418d29d6de3f4d2a13a2d734cc046e"
            "7f9af6471601afc841d3e50327e523f1c"
        ),
        bag_relative_path=(
            Path("stage_b_artifacts") / "stage_b_ego_dedup_v1"
        ),
        manifest_relative_path=Path(
            "stage_b_artifacts/stage_b_ego_dedup_v1_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_b_artifacts/stage_b_ego_dedup_v1_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=392,
        s_ref_by_window=(120, 116, 118, 114, 120),
        s_meas_by_window=(120, 9, 33, 111, 119),
    ),
    "safe-sealed5-v1": StageBContractProfile(
        name="safe-sealed5-v1",
        development_only=False,
        aggregate_sha256=(
            "f290826c79fa047daa04acba58ca3bd6c"
            "069f77bf6a5aca686ac49e1b7a9ca59"
        ),
        semantic_stamp_sha256=(
            "9418d29d6de3f4d2a13a2d734cc046e"
            "7f9af6471601afc841d3e50327e523f1c"
        ),
        bag_relative_path=(
            Path("stage_b_artifacts") / "stage_b_safe_sealed_v1"
        ),
        manifest_relative_path=Path(
            "stage_b_artifacts/stage_b_safe_sealed_v1_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_b_artifacts/stage_b_safe_sealed_v1_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=387,
        s_ref_by_window=(120, 116, 118, 114, 120),
        s_meas_by_window=(120, 8, 30, 111, 118),
    ),
    "online-scan-end5-v1": StageBContractProfile(
        name="online-scan-end5-v1",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "2d121717aef1b4ceb0c4fb7f59b57278"
            "c891b09af8c35dd7ce0b4c19470f8158"
        ),
        semantic_stamp_sha256=(
            "3cf43757db50eb936edb2ada561465bcc"
            "539c535b96c39d09771aae273889101"
        ),
        bag_relative_path=(
            Path("stage_c_artifacts")
            / "stage_c_live_original_scanend_backend_final_v1"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/"
            "stage_c_live_original_scanend_backend_final_v1_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/"
            "stage_c_live_original_scanend_backend_final_v1_"
            "stage_b_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=389,
        s_ref_by_window=(120, 116, 118, 114, 120),
        s_meas_by_window=(120, 10, 30, 111, 118),
    ),
    "motion-guard-raw5-v4": StageBContractProfile(
        name="motion-guard-raw5-v4",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "07a8bdc9c75fa40b6a65f0786d0da4fe"
            "cb44fafd0071d47324e8499a4c3233c8"
        ),
        semantic_stamp_sha256=(
            "3cf43757db50eb936edb2ada561465bcc"
            "539c535b96c39d09771aae273889101"
        ),
        bag_relative_path=(
            Path("stage_c_artifacts") / "stage_c_motion_guard_raw5_v4"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/"
            "stage_c_motion_guard_raw5_v4_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/"
            "stage_c_motion_guard_raw5_v4_stage_b_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=389,
        s_ref_by_window=(120, 116, 118, 114, 120),
        s_meas_by_window=(120, 10, 30, 111, 118),
    ),
    "motion-guard-cap112-raw5-v1": StageBContractProfile(
        name="motion-guard-cap112-raw5-v1",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "8e3b441cdd1d8d73c23d1d9b92adf69"
            "136b343ff2d18a140479b218276a67782"
        ),
        semantic_stamp_sha256=(
            "3cf43757db50eb936edb2ada561465bcc"
            "539c535b96c39d09771aae273889101"
        ),
        bag_relative_path=(
            Path("stage_c_artifacts") / "stage_c_cap112_raw5_v1"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/"
            "stage_c_cap112_raw5_v1_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/"
            "stage_c_cap112_raw5_v1_stage_b_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=390,
        s_ref_by_window=(120, 116, 118, 114, 120),
        s_meas_by_window=(120, 10, 30, 112, 118),
    ),
    "development-formal8-v2": StageBContractProfile(
        name="development-formal8-v2",
        development_only=True,
        temporal_contract=LEGACY_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "29d368d5dcc2547135d3a07a474e894b"
            "defed138877afdebc0dec647a8c5d4b1"
        ),
        semantic_stamp_sha256=(
            "b6f668ec86369884e2f3179156c80a52"
            "63fcd7476b04baf7d6089bbd1c361d4d"
        ),
        bag_relative_path=(
            Path("stage_b_artifacts")
            / "stage_b_prod_robust_center_formal8_v2"
        ),
        manifest_relative_path=Path(
            "stage_b_artifacts/"
            "stage_b_prod_robust_center_formal8_v2_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_b_artifacts/"
            "stage_b_prod_robust_center_formal8_v2_evaluation.json"
        ),
        frames=960,
        windows=8,
        frames_per_window=120,
        forward_gap_resets=7,
        s_ref=809,
        s_meas=386,
        s_ref_by_window=(113, 106, 113, 99, 103, 80, 120, 75),
        s_meas_by_window=(0, 49, 4, 0, 89, 68, 119, 57),
    ),
    "development-fresh5-v3": StageBContractProfile(
        name="development-fresh5-v3",
        development_only=True,
        temporal_contract=LEGACY_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "ebc52b7650bcc6806fbe6964fd190c22"
            "742261e40b3d5c226d96e0028571f2a6"
        ),
        semantic_stamp_sha256=(
            "5f16d3e574a3dd12653908bec189dcbc"
            "5f3ba1e08f4d939237e7608c75c996b7"
        ),
        bag_relative_path=(
            Path("stage_b_artifacts")
            / "stage_b_prod_robust_center_fresh5_v3"
        ),
        manifest_relative_path=Path(
            "stage_b_artifacts/"
            "stage_b_prod_robust_center_fresh5_v3_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_b_artifacts/"
            "stage_b_prod_robust_center_fresh5_v3_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=262,
        s_ref_by_window=(120, 109, 120, 119, 120),
        s_meas_by_window=(0, 1, 24, 119, 118),
    ),
    "laguna-jul26-run1-range100-dev-v1": StageBContractProfile(
        name="laguna-jul26-run1-range100-dev-v1",
        development_only=True,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        path_policy=MANIFEST_BOUND_ANY_PATH_POLICY,
        aggregate_sha256=(
            "06009f5ea691c0b3e28c1ff168d74775"
            "65beb149201c577ab90aaa8ea4c1ab9a"
        ),
        semantic_stamp_sha256=(
            "aacdded3af68f6185af3dbff479625bb"
            "9b284d1e743787e6479c3c9c03896cfd"
        ),
        bag_relative_path=None,
        manifest_relative_path=None,
        evaluation_relative_path=None,
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=248,
        s_ref_by_window=(120, 109, 120, 119, 120),
        s_meas_by_window=(0, 1, 11, 119, 117),
    ),
    "laguna-jul26-run2-range100-dev-v1": StageBContractProfile(
        name="laguna-jul26-run2-range100-dev-v1",
        development_only=True,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        path_policy=MANIFEST_BOUND_ANY_PATH_POLICY,
        aggregate_sha256=(
            "27351e0a30bf37e394b89bf5059c4863"
            "e0a884874390642e62806b5725a11149"
        ),
        semantic_stamp_sha256=(
            "3cd685d44feaff25d5cf7aa343fd1701"
            "7eddc73829711e4fc1c6637828b27839"
        ),
        bag_relative_path=None,
        manifest_relative_path=None,
        evaluation_relative_path=None,
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=590,
        s_meas=423,
        s_ref_by_window=(120, 110, 120, 120, 120),
        s_meas_by_window=(1, 110, 119, 73, 120),
    ),
    "laguna-jul26-run1-nms001-v1": StageBContractProfile(
        name="laguna-jul26-run1-nms001-v1",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "e8ab59c35aad941c6fb79583eb61d78e"
            "6d53bac1ebc42eb2c4443e398d47e76e"
        ),
        semantic_stamp_sha256=(
            "aacdded3af68f6185af3dbff479625bb"
            "9b284d1e743787e6479c3c9c03896cfd"
        ),
        bag_relative_path=Path(
            "stage_c_artifacts/run1_run2_nms001_v1/run1_stage_b"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/run1_run2_nms001_v1/"
            "run1_stage_b_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/run1_run2_nms001_v1/"
            "run1_stage_b_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=588,
        s_meas=262,
        s_ref_by_window=(120, 109, 120, 119, 120),
        s_meas_by_window=(0, 1, 24, 119, 118),
        checkpoint_binding=StageBCheckpointBinding(
            checkpoint_commit=(
                "5f7e5207efa4cc45d4d34baf8f26b459f186ed77"
            ),
            acceptance_sha256=(
                "a02f3a5bb2d9e52f2572b77354878177"
                "354d4e90ba06446884c382de87408cf6"
            ),
            acceptance_repository_path=Path("docs/stage_b_acceptance.json"),
            acceptance_dataset_key="laguna_jul26_run1",
            required_stage_a_commit=(
                "7103943143562dc3948acdd3ee33bd92849936da"
            ),
            tested_repository_head=(
                "7103943143562dc3948acdd3ee33bd92849936da"
            ),
            segmentation_config_sha256=(
                "a59e5fccc4274b3bcba8fbecf5f01b4"
                "f1adfbb61613075353f7ba5d79fc2fcb9"
            ),
            vehicle_detection_config_sha256=(
                "b4ef159876f032603d287a43cafb46ed"
                "39fd44c7da4174915e2e655060d481e0"
            ),
            segmentation_node_sha256=(
                "cf335a61d4e18ab9ff35f4adedcb280b"
                "ce1181235eb821e67b041b10bd769ce6"
            ),
            vehicle_detection_node_sha256=(
                "ab5b615921cb17f96a2f80b35d442640"
                "372ee5c9ea6a34c88f30221c4d51e1d0"
            ),
        ),
    ),
    "laguna-jul26-run2-nms001-v1": StageBContractProfile(
        name="laguna-jul26-run2-nms001-v1",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "c19502b0b15d7c587a09067c9a1365fa"
            "b6aeaa44d040568fafa7d94b90c0e5d1"
        ),
        semantic_stamp_sha256=(
            "3cd685d44feaff25d5cf7aa343fd1701"
            "7eddc73829711e4fc1c6637828b27839"
        ),
        bag_relative_path=Path(
            "stage_c_artifacts/run1_run2_nms001_v1/run2_stage_b"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/run1_run2_nms001_v1/"
            "run2_stage_b_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/run1_run2_nms001_v1/"
            "run2_stage_b_evaluation.json"
        ),
        frames=600,
        windows=5,
        frames_per_window=120,
        forward_gap_resets=4,
        s_ref=590,
        s_meas=431,
        s_ref_by_window=(120, 110, 120, 120, 120),
        s_meas_by_window=(1, 110, 120, 80, 120),
        checkpoint_binding=StageBCheckpointBinding(
            checkpoint_commit=(
                "5f7e5207efa4cc45d4d34baf8f26b459f186ed77"
            ),
            acceptance_sha256=(
                "a02f3a5bb2d9e52f2572b77354878177"
                "354d4e90ba06446884c382de87408cf6"
            ),
            acceptance_repository_path=Path("docs/stage_b_acceptance.json"),
            acceptance_dataset_key="laguna_jul26_run2",
            required_stage_a_commit=(
                "7103943143562dc3948acdd3ee33bd92849936da"
            ),
            tested_repository_head=(
                "7103943143562dc3948acdd3ee33bd92849936da"
            ),
            segmentation_config_sha256=(
                "a59e5fccc4274b3bcba8fbecf5f01b4"
                "f1adfbb61613075353f7ba5d79fc2fcb9"
            ),
            vehicle_detection_config_sha256=(
                "b4ef159876f032603d287a43cafb46ed"
                "39fd44c7da4174915e2e655060d481e0"
            ),
            segmentation_node_sha256=(
                "cf335a61d4e18ab9ff35f4adedcb280b"
                "ce1181235eb821e67b041b10bd769ce6"
            ),
            vehicle_detection_node_sha256=(
                "ab5b615921cb17f96a2f80b35d442640"
                "372ee5c9ea6a34c88f30221c4d51e1d0"
            ),
        ),
    ),
    "laguna-jul26-run1-blind6-v1": StageBContractProfile(
        name="laguna-jul26-run1-blind6-v1",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "8a2c449b49de2d36b13b1c5f0d6a2f"
            "5ecf2c32b0062c972d7858b559064811fd"
        ),
        semantic_stamp_sha256=(
            "4953719c4c46538f56605c38717d3ece"
            "9647c91d38af576fb86dd058d9789ea0"
        ),
        bag_relative_path=Path(
            "stage_c_artifacts/run1_run2_blind6_v1/run1_stage_b"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/run1_run2_blind6_v1/"
            "run1_stage_b_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/run1_run2_blind6_v1/"
            "run1_stage_b_evaluation.json"
        ),
        frames=720,
        windows=6,
        frames_per_window=120,
        forward_gap_resets=5,
        s_ref=707,
        s_meas=580,
        s_ref_by_window=(120, 116, 120, 120, 120, 111),
        s_meas_by_window=(120, 10, 120, 106, 120, 104),
    ),
    "laguna-jul26-run2-blind6-v1": StageBContractProfile(
        name="laguna-jul26-run2-blind6-v1",
        development_only=False,
        temporal_contract=SCAN_END_TEMPORAL_CONTRACT,
        aggregate_sha256=(
            "1b7448068e18d5780051c17388443a72"
            "6be1287a530613377a3581937482a61b"
        ),
        semantic_stamp_sha256=(
            "aff40c37b75e437cf2c5798902315b748"
            "e36bde61dcb0927c22e7520476728b8"
        ),
        bag_relative_path=Path(
            "stage_c_artifacts/run1_run2_blind6_v1/run2_stage_b"
        ),
        manifest_relative_path=Path(
            "stage_c_artifacts/run1_run2_blind6_v1/"
            "run2_stage_b_manifest.json"
        ),
        evaluation_relative_path=Path(
            "stage_c_artifacts/run1_run2_blind6_v1/"
            "run2_stage_b_evaluation.json"
        ),
        frames=720,
        windows=6,
        frames_per_window=120,
        forward_gap_resets=5,
        s_ref=688,
        s_meas=357,
        s_ref_by_window=(120, 89, 119, 120, 120, 120),
        s_meas_by_window=(0, 0, 0, 119, 120, 118),
    ),
}

_SEALED_STAGE_B_CONTRACT = STAGE_B_CONTRACT_PROFILES[
    DEFAULT_STAGE_B_CONTRACT
]
EXPECTED_STAGE_B_AGGREGATE_SHA256 = (
    _SEALED_STAGE_B_CONTRACT.aggregate_sha256
)
EXPECTED_STAGE_B_SEMANTIC_STAMP_SHA256 = (
    _SEALED_STAGE_B_CONTRACT.semantic_stamp_sha256
)
EXPECTED_STAGE_B_BAG_RELATIVE_PATH = (
    _SEALED_STAGE_B_CONTRACT.bag_relative_path
)
EXPECTED_STAGE_B_MANIFEST_RELATIVE_PATH = (
    _SEALED_STAGE_B_CONTRACT.manifest_relative_path
)
EXPECTED_STAGE_B_EVALUATION_RELATIVE_PATH = (
    _SEALED_STAGE_B_CONTRACT.evaluation_relative_path
)
EXPECTED_FRAMES = _SEALED_STAGE_B_CONTRACT.frames
EXPECTED_WINDOWS = _SEALED_STAGE_B_CONTRACT.windows
EXPECTED_FRAMES_PER_WINDOW = _SEALED_STAGE_B_CONTRACT.frames_per_window
EXPECTED_FORWARD_GAP_RESETS = (
    _SEALED_STAGE_B_CONTRACT.forward_gap_resets
)
EXPECTED_S_REF = _SEALED_STAGE_B_CONTRACT.s_ref
EXPECTED_S_MEAS = _SEALED_STAGE_B_CONTRACT.s_meas
EXPECTED_S_REF_BY_WINDOW = _SEALED_STAGE_B_CONTRACT.s_ref_by_window
EXPECTED_S_MEAS_BY_WINDOW = _SEALED_STAGE_B_CONTRACT.s_meas_by_window
WINDOW_GAP_NS = 1_000_000_000

INPUT_TOPIC = "/lidar_detection/vehicle_detections"
PASS_THROUGH_TOPICS = (
    "/lidar_detection/segmentation_latency_ms",
    "/lidar_detection/vehicle_detection_latency_ms",
    "/lidar_detection/vehicle_detection_total_latency_ms",
)
DEFAULT_OUTPUT_TOPICS = (
    "/lidar_detection/tracked_vehicles",
    "/lidar_detection/tracked_vehicles_all",
    "/lidar_detection/tracked_vehicle_poses",
    "/lidar_detection/tracked_vehicle_markers",
    "/lidar_detection/primary_track_speed_mps",
    "/lidar_detection/target_tracking_diagnostics",
    "/lidar_detection/target_tracking_latency_ms",
)
CAPTURE_ROLES = (
    "formal_evaluation",
    "slow_rate_audit",
    "replay_time_loop_audit",
)
CAPTURE_ROLE_REPETITIONS = {
    "formal_evaluation": 1,
    "slow_rate_audit": 1,
    "replay_time_loop_audit": 4,
}
CAPTURE_ROLE_PLAYBACK_RATES = {
    "formal_evaluation": 20.0,
    "slow_rate_audit": 2.0,
    "replay_time_loop_audit": 20.0,
}
CANONICAL_TOPIC_TYPES = {
    "/clock": "rosgraph_msgs/msg/Clock",
    INPUT_TOPIC: "sensor_msgs/msg/PointCloud2",
    PASS_THROUGH_TOPICS[0]: "std_msgs/msg/Float64",
    PASS_THROUGH_TOPICS[1]: "std_msgs/msg/Float64",
    PASS_THROUGH_TOPICS[2]: "std_msgs/msg/Float64",
    DEFAULT_OUTPUT_TOPICS[0]: "sensor_msgs/msg/PointCloud2",
    DEFAULT_OUTPUT_TOPICS[1]: "sensor_msgs/msg/PointCloud2",
    DEFAULT_OUTPUT_TOPICS[2]: "geometry_msgs/msg/PoseArray",
    DEFAULT_OUTPUT_TOPICS[3]: "visualization_msgs/msg/MarkerArray",
    DEFAULT_OUTPUT_TOPICS[4]: "std_msgs/msg/Float64",
    DEFAULT_OUTPUT_TOPICS[5]: "diagnostic_msgs/msg/DiagnosticArray",
    DEFAULT_OUTPUT_TOPICS[6]: "std_msgs/msg/Float64",
}
STAMPED_FRAME_TOPICS = (
    INPUT_TOPIC,
    DEFAULT_OUTPUT_TOPICS[0],
    DEFAULT_OUTPUT_TOPICS[1],
    DEFAULT_OUTPUT_TOPICS[2],
    DEFAULT_OUTPUT_TOPICS[3],
    DEFAULT_OUTPUT_TOPICS[5],
)
LEGACY_DETECTION_POINT_STEP = 80
SCAN_END_DETECTION_POINT_STEP = 84
LEGACY_DETECTION_POINT_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("yaw", 12, 7, 1),
    ("length", 16, 7, 1),
    ("width", 20, 7, 1),
    ("map_x", 24, 7, 1),
    ("map_y", 28, 7, 1),
    ("map_yaw", 32, 7, 1),
    ("heading_source", 36, 6, 1),
    ("cluster_label", 40, 5, 1),
    ("point_count", 44, 6, 1),
    ("reference_inliers", 48, 6, 1),
    ("variance_inliers", 52, 6, 1),
    ("variance_score", 56, 7, 1),
    ("observed_length", 60, 7, 1),
    ("observed_width", 64, 7, 1),
    ("map_support_distance", 68, 7, 1),
    ("track_lateral", 72, 7, 1),
    ("track_half_width", 76, 7, 1),
)
SCAN_END_DETECTION_POINT_FIELDS = (
    *LEGACY_DETECTION_POINT_FIELDS,
    ("measurement_time_offset_s", 80, 7, 1),
)
# Backward-compatible name remains the explicit legacy schema. No reader uses
# this alias to infer a temporal contract from observed data.
DETECTION_POINT_FIELDS = LEGACY_DETECTION_POINT_FIELDS
TRACK_POINT_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("track_epoch", 12, 6, 1),
    ("track_id", 16, 6, 1),
    ("speed_mps", 20, 7, 1),
    ("course_rad", 24, 7, 1),
    ("yaw_rate_radps", 28, 7, 1),
    ("lifecycle", 32, 6, 1),
    ("age_iterations", 36, 6, 1),
    ("total_hits", 40, 6, 1),
    ("hits_in_window", 44, 6, 1),
    ("history_size", 48, 6, 1),
    ("consecutive_misses", 52, 6, 1),
    ("associated", 56, 6, 1),
    ("kinematics_initialized", 60, 6, 1),
    ("source_index", 64, 5, 1),
    ("innovation_squared", 68, 7, 1),
    ("covariance", 72, 7, 25),
    ("position_covariance_trace", 172, 7, 1),
)


class ContractError(RuntimeError):
    """Raised when an input cannot satisfy the frozen Stage-C replay contract."""


def _detection_wire_contract(
    temporal_contract: str,
) -> tuple[int, tuple[tuple[str, int, int, int], ...]]:
    contract = str(temporal_contract)
    if contract not in TEMPORAL_CONTRACTS:
        raise ContractError(
            f"unsupported Stage-B temporal contract {contract!r}"
        )
    if contract == SCAN_END_TEMPORAL_CONTRACT:
        return SCAN_END_DETECTION_POINT_STEP, SCAN_END_DETECTION_POINT_FIELDS
    return LEGACY_DETECTION_POINT_STEP, LEGACY_DETECTION_POINT_FIELDS


def stage_b_contract_profile(name: str) -> StageBContractProfile:
    """Resolve an exact allowlisted Stage-B cohort."""

    profile = STAGE_B_CONTRACT_PROFILES.get(str(name))
    if profile is None:
        raise ContractError(f"Stage-B contract profile is not allowlisted: {name}")
    if profile.path_policy not in STAGE_B_PATH_POLICIES:
        raise ContractError(
            f"Stage-B profile {profile.name} has unsupported path policy "
            f"{profile.path_policy!r}"
        )
    profile_paths = {
        "bag_relative_path": profile.bag_relative_path,
        "manifest_relative_path": profile.manifest_relative_path,
        "evaluation_relative_path": profile.evaluation_relative_path,
    }
    if profile.path_policy == REPOSITORY_RELATIVE_PATH_POLICY:
        for label, path in profile_paths.items():
            if (
                path is None
                or not isinstance(path, Path)
                or path.is_absolute()
                or path == Path(".")
                or ".." in path.parts
            ):
                raise ContractError(
                    f"Stage-B profile {profile.name} {label} must be a safe "
                    "repository-relative path"
                )
    else:
        if not profile.development_only:
            raise ContractError(
                "manifest-bound-any-path is restricted to DEVELOPMENT_ONLY "
                f"profiles: {profile.name}"
            )
        if any(path is not None for path in profile_paths.values()):
            raise ContractError(
                f"Stage-B profile {profile.name} manifest-bound-any-path "
                "must not carry a hidden repository path allowlist"
            )
    checkpoint = profile.checkpoint_binding
    if checkpoint is not None:
        if profile.development_only:
            raise ContractError(
                f"Stage-B profile {profile.name} cannot bind a formal "
                "checkpoint while development_only"
            )

        def lowercase_hex(value: Any, length: int) -> bool:
            return (
                isinstance(value, str)
                and len(value) == length
                and all(character in "0123456789abcdef" for character in value)
            )

        if not lowercase_hex(checkpoint.checkpoint_commit, 40):
            raise ContractError(
                f"Stage-B profile {profile.name} checkpoint commit is invalid"
            )
        for label, value in (
            ("acceptance", checkpoint.acceptance_sha256),
            ("segmentation config", checkpoint.segmentation_config_sha256),
            (
                "vehicle detection config",
                checkpoint.vehicle_detection_config_sha256,
            ),
            ("segmentation node", checkpoint.segmentation_node_sha256),
            (
                "vehicle detection node",
                checkpoint.vehicle_detection_node_sha256,
            ),
        ):
            if not lowercase_hex(value, 64):
                raise ContractError(
                    f"Stage-B profile {profile.name} {label} SHA-256 is invalid"
                )
        for label, value in (
            ("required Stage-A commit", checkpoint.required_stage_a_commit),
            ("tested repository head", checkpoint.tested_repository_head),
        ):
            if not lowercase_hex(value, 40):
                raise ContractError(
                    f"Stage-B profile {profile.name} {label} is invalid"
                )
        acceptance_path = checkpoint.acceptance_repository_path
        if (
            not isinstance(acceptance_path, Path)
            or acceptance_path.is_absolute()
            or acceptance_path == Path(".")
            or ".." in acceptance_path.parts
        ):
            raise ContractError(
                f"Stage-B profile {profile.name} acceptance path is unsafe"
            )
        if (
            not isinstance(checkpoint.acceptance_dataset_key, str)
            or not checkpoint.acceptance_dataset_key
        ):
            raise ContractError(
                f"Stage-B profile {profile.name} acceptance dataset key is invalid"
            )
    _detection_wire_contract(profile.temporal_contract)
    return profile


def validate_stage_b_artifact_paths(
    *,
    contract_name: str,
    repository: Path,
    stage_b_bag: Path | None = None,
    manifest_path: Path | None = None,
    evaluation_path: Path | None = None,
) -> None:
    """Apply the selected profile's explicit artifact path policy."""

    profile = stage_b_contract_profile(contract_name)
    if profile.path_policy == MANIFEST_BOUND_ANY_PATH_POLICY:
        # Location is intentionally unconstrained for these development-only
        # exports. Content is still bound later by the manifest's per-file
        # SHA-256 entries, the profile aggregate/semantic hashes, and layout.
        return

    root = repository.resolve()
    if (
        profile.bag_relative_path is None
        or profile.manifest_relative_path is None
        or profile.evaluation_relative_path is None
    ):
        raise ContractError(
            f"Stage-B profile {profile.name} repository paths are incomplete"
        )
    expected = {
        "Stage-B bag": (root / profile.bag_relative_path).resolve(),
        "Stage-B manifest": (
            root / profile.manifest_relative_path
        ).resolve(),
        "Stage-B evaluation": (
            root / profile.evaluation_relative_path
        ).resolve(),
    }
    observed = {
        "Stage-B bag": stage_b_bag,
        "Stage-B manifest": manifest_path,
        "Stage-B evaluation": evaluation_path,
    }
    for label, path in observed.items():
        if path is not None and path.resolve() != expected[label]:
            raise ContractError(
                f"{label} path is not allowlisted for {profile.name}: "
                f"{path.resolve()} != {expected[label]}"
            )


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON root must be an object: {path}")
    return value


def semantic_stamp_sha256(stamps: Sequence[int]) -> str:
    payload = "".join(f"{int(stamp)}\n" for stamp in stamps).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    """Hash one runtime file for replay provenance."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bag_file_identity(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise ContractError(f"rosbag path is not a directory: {path}")
    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
    )
    if not files:
        raise ContractError(f"rosbag contains no files: {path}")
    entries = [
        {
            "relative_path": str(candidate.relative_to(path)),
            "size_bytes": candidate.stat().st_size,
            "sha256": _sha256_file(candidate),
        }
        for candidate in files
    ]
    canonical = json.dumps(
        entries, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "path": str(path.resolve()),
        "file_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "files": entries,
        "canonical_manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "hash_kind": "full-file SHA-256",
    }


def verify_bag_identity(
    path: Path, expected_value: Mapping[str, Any]
) -> dict[str, Any]:
    observed = bag_file_identity(path)
    expected_files_value = expected_value.get("files")
    if not isinstance(expected_files_value, list):
        raise ContractError("Stage-B result_bag.files must be an array")
    expected_files = {
        str(_mapping(item, "result_bag.files item").get("relative_path")): {
            "size_bytes": int(
                _mapping(item, "result_bag.files item").get(
                    "size_bytes", -1
                )
            ),
            "sha256": str(
                _mapping(item, "result_bag.files item").get("sha256", "")
            ),
        }
        for item in expected_files_value
    }
    observed_files = {
        item["relative_path"]: {
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
        }
        for item in observed["files"]
    }
    if observed_files != expected_files:
        raise ContractError(
            "live Stage-B bag files differ from the accepted manifest"
        )
    observed["matches_accepted_manifest"] = True
    observed["accepted_aggregate_sha256"] = expected_value.get(
        "aggregate_sha256"
    )
    return observed


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _windows_from_stamps(stamps: Sequence[int]) -> list[list[int]]:
    if not stamps:
        return []
    windows: list[list[int]] = [[int(stamps[0])]]
    for previous, current in zip(stamps, stamps[1:]):
        previous = int(previous)
        current = int(current)
        if current <= previous:
            raise ContractError("Stage-B semantic stamps must strictly increase")
        if current - previous > WINDOW_GAP_NS:
            windows.append([])
        windows[-1].append(current)
    return windows


def validate_stage_b_contract(
    manifest: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    *,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> dict[str, Any]:
    """Validate every immutable Stage-B input needed by Stage C."""

    profile = stage_b_contract_profile(contract_name)
    if manifest.get("schema_version") != 1:
        raise ContractError("Stage-B manifest schema_version must be 1")
    if manifest.get("artifact_kind") != "stage_b_canonical_result_manifest":
        raise ContractError("input is not a canonical Stage-B manifest")
    if manifest.get("accepted") is not True or manifest.get("failures") != []:
        raise ContractError("Stage-B canonical manifest is not accepted")

    binding = _mapping(manifest.get("result_binding"), "result_binding")
    observed_binding = {
        "aggregate_sha256": binding.get("aggregate_sha256"),
        "semantic_stamp_sha256": binding.get("semantic_stamp_sha256"),
    }
    expected_binding = {
        "aggregate_sha256": profile.aggregate_sha256,
        "semantic_stamp_sha256": profile.semantic_stamp_sha256,
    }
    if observed_binding != expected_binding:
        raise ContractError(
            f"Stage-B result binding differs: {observed_binding}"
        )
    evaluation_binding = _mapping(
        evaluation.get("result_binding"), "evaluation.result_binding"
    )
    if {
        "aggregate_sha256": evaluation_binding.get("aggregate_sha256"),
        "semantic_stamp_sha256": evaluation_binding.get(
            "semantic_stamp_sha256"
        ),
    } != expected_binding:
        raise ContractError("Stage-B evaluation binding differs from manifest")

    result_bag = _mapping(manifest.get("result_bag"), "result_bag")
    if result_bag.get("aggregate_sha256") != profile.aggregate_sha256:
        raise ContractError(
            "Stage-B result_bag aggregate differs from selected contract"
        )

    contract = _mapping(
        manifest.get("semantic_contract"), "semantic_contract"
    )
    if contract.get("accepted") is not True or contract.get("failures") != []:
        raise ContractError("Stage-B semantic contract is not accepted")
    if contract.get("semantic_stamp_sha256") != profile.semantic_stamp_sha256:
        raise ContractError(
            "Stage-B manifest semantic-stamp hash differs from selected contract"
        )
    if int(contract.get("frame_count", -1)) != profile.frames:
        raise ContractError(
            f"Stage-B frame_count must be exactly {profile.frames}"
        )
    observed_layout = (
        int(contract.get("expected_frame_count", -1)),
        int(contract.get("expected_window_count", -1)),
        int(contract.get("expected_frames_per_window", -1)),
    )
    expected_layout = (
        profile.frames,
        profile.windows,
        profile.frames_per_window,
    )
    if observed_layout != expected_layout:
        raise ContractError(
            "Stage-B semantic layout differs: "
            f"{observed_layout} != {expected_layout}"
        )
    manifest_windows = contract.get("windows")
    if not isinstance(manifest_windows, list):
        raise ContractError("Stage-B manifest windows must be an array")
    if len(manifest_windows) != profile.windows:
        raise ContractError(
            f"Stage-B must contain exactly {profile.windows} windows"
        )
    if any(
        int(_mapping(window, "window").get("frame_count", -1))
        != profile.frames_per_window
        for window in manifest_windows
    ):
        raise ContractError(
            "every Stage-B window must contain "
            f"{profile.frames_per_window} frames"
        )

    frames = evaluation.get("frames")
    if not isinstance(frames, list) or len(frames) != profile.frames:
        raise ContractError(
            "Stage-B evaluation must retain all "
            f"{profile.frames} frames"
        )
    stamps = [int(_mapping(frame, "frame")["stamp_ns"]) for frame in frames]
    if semantic_stamp_sha256(stamps) != profile.semantic_stamp_sha256:
        raise ContractError("Stage-B evaluation semantic stamps are stale")
    stamp_windows = _windows_from_stamps(stamps)
    if [len(window) for window in stamp_windows] != [
        profile.frames_per_window
    ] * profile.windows:
        raise ContractError(
            "Stage-B stamps do not form "
            f"{profile.windows} {profile.frames_per_window}-frame windows"
        )
    for index, (manifest_window_value, stamp_window) in enumerate(
        zip(manifest_windows, stamp_windows, strict=True)
    ):
        manifest_window = _mapping(manifest_window_value, "manifest window")
        observed_window = (
            int(manifest_window.get("index", -1)),
            int(manifest_window.get("start_stamp_ns", -1)),
            int(manifest_window.get("end_stamp_ns", -1)),
            int(manifest_window.get("frame_count", -1)),
        )
        expected_window = (
            index,
            stamp_window[0],
            stamp_window[-1],
            profile.frames_per_window,
        )
        if observed_window != expected_window:
            raise ContractError(
                "Stage-B manifest window differs from evaluation stamps: "
                f"{observed_window} != {expected_window}"
            )

    scan_sets = _mapping(evaluation.get("scan_sets"), "scan_sets")
    s_all = int(_mapping(scan_sets.get("S_all"), "S_all").get("scans", -1))
    s_ref = int(_mapping(scan_sets.get("S_ref"), "S_ref").get("scans", -1))
    association = _mapping(evaluation.get("association"), "association")
    s_meas = int(association.get("matched", -1))
    if (s_all, s_ref, s_meas) != (
        profile.frames,
        profile.s_ref,
        profile.s_meas,
    ):
        raise ContractError(
            "frozen Stage-B sets differ: "
            f"S_all={s_all}, S_ref={s_ref}, S_meas={s_meas}"
        )

    ref_by_window: list[int] = []
    meas_by_window: list[int] = []
    for index in range(profile.windows):
        subset = frames[
            index * profile.frames_per_window :
            (index + 1) * profile.frames_per_window
        ]
        ref_by_window.append(
            sum(bool(_mapping(frame, "frame").get("reference_resolved")) for frame in subset)
        )
        meas_by_window.append(
            sum(
                bool(
                    _mapping(
                        _mapping(frame, "frame").get("association") or {},
                        "association",
                    ).get("matched")
                )
                for frame in subset
            )
        )
    if tuple(ref_by_window) != profile.s_ref_by_window:
        raise ContractError(
            f"S_ref window partition differs: {ref_by_window}"
        )
    if tuple(meas_by_window) != profile.s_meas_by_window:
        raise ContractError(
            f"S_meas window partition differs: {meas_by_window}"
        )

    forward_gaps_ns = [
        stamp_windows[index][0] - stamp_windows[index - 1][-1]
        for index in range(1, len(stamp_windows))
    ]
    if len(forward_gaps_ns) != profile.forward_gap_resets:
        raise ContractError(
            "formal replay must require exactly "
            f"{profile.forward_gap_resets} forward resets"
        )

    return {
        "contract_profile": profile.name,
        "path_policy": profile.path_policy,
        "temporal_contract": profile.temporal_contract,
        "evidence_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_ACCEPTANCE_INPUT"
        ),
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "result_binding": expected_binding,
        "semantic_stamps_ns": stamps,
        "windows": [
            {
                "index": index,
                "start_stamp_ns": window[0],
                "end_stamp_ns": window[-1],
                "frame_count": len(window),
                "S_ref": ref_by_window[index],
                "S_meas": meas_by_window[index],
            }
            for index, window in enumerate(stamp_windows)
        ],
        "forward_gap_ns": forward_gaps_ns,
        "sets": {
            "S_all": s_all,
            "S_ref": s_ref,
            "S_meas": s_meas,
        },
    }


def build_replay_plan(
    *,
    stage_b_bag: Path,
    manifest: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    output_bag: Path | None,
    output_topics: Sequence[str],
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
    repository: Path | None = None,
) -> dict[str, Any]:
    profile = stage_b_contract_profile(contract_name)
    repository = (
        repository.resolve()
        if repository is not None
        else Path(__file__).resolve().parents[1]
    )
    validate_stage_b_artifact_paths(
        contract_name=profile.name,
        repository=repository,
        stage_b_bag=stage_b_bag,
    )
    contract = validate_stage_b_contract(
        manifest,
        evaluation,
        contract_name=profile.name,
    )
    identity = _mapping(manifest.get("result_bag"), "result_bag")
    manifest_bag = Path(str(identity.get("path", ""))).resolve()
    if stage_b_bag.resolve() != manifest_bag:
        raise ContractError(
            f"Stage-B bag path differs from manifest: {stage_b_bag.resolve()}"
        )
    if not stage_b_bag.exists():
        raise ContractError(f"Stage-B bag does not exist: {stage_b_bag}")
    verified_bag_identity = verify_bag_identity(stage_b_bag, identity)
    topics = tuple(dict.fromkeys(str(topic) for topic in output_topics))
    if not topics or any(not topic.startswith("/") for topic in topics):
        raise ContractError("Stage-C output topics must be absolute ROS names")
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "execution_status": "NOT_RUN",
        "capture_completed": False,
        "accepted_for_evaluation": False,
        "stage_c_accepted": False,
        "contract_profile": profile.name,
        "path_policy": profile.path_policy,
        "evidence_scope": contract["evidence_scope"],
        "development_only": profile.development_only,
        "formal_acceptance_eligible": not profile.development_only,
        "honesty_contract": (
            "DEVELOPMENT_ONLY inputs can never become formal acceptance; "
            "sealed plans or captures still require evaluation and "
            "replay-time evidence"
        ),
        "input": {
            "stage_b_bag": str(stage_b_bag.resolve()),
            "result_binding": contract["result_binding"],
            "verified_bag_identity": verified_bag_identity,
            "frame_topic": INPUT_TOPIC,
            "pass_through_topics": list(PASS_THROUGH_TOPICS),
            "temporal_contract": profile.temporal_contract,
        },
        "expected": {
            "frames": profile.frames,
            "windows": profile.windows,
            "frames_per_window": profile.frames_per_window,
            "forward_gap_resets": profile.forward_gap_resets,
            "semantic_stamp_sha256": profile.semantic_stamp_sha256,
            "stage_b_temporal_contract": profile.temporal_contract,
            "output_topics": list(topics),
        },
        "frozen_sets": contract["sets"],
        "windows": contract["windows"],
        "forward_gap_ns": contract["forward_gap_ns"],
        "output_bag": (
            str(output_bag.resolve()) if output_bag is not None else None
        ),
    }


@dataclass
class ManagedProcess:
    command: tuple[str, ...]
    log_path: Path
    process: subprocess.Popen[str]
    log: IO[str]

    @classmethod
    def start(
        cls,
        command: Sequence[str],
        log_path: Path,
        environment: Mapping[str, str],
    ) -> "ManagedProcess":
        log = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            tuple(command),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=dict(environment),
            start_new_session=True,
        )
        return cls(tuple(command), log_path, process, log)

    def wait(self, timeout_s: float) -> int:
        return self.process.wait(timeout=timeout_s)

    def interrupt(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=10.0)
        if not self.log.closed:
            self.log.close()


def _wait_for_text(path: Path, text: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists() and text in path.read_text(
            encoding="utf-8", errors="replace"
        ):
            return
        time.sleep(0.1)
    raise TimeoutError(f"timed out waiting for {text!r} in {path}")


def metadata_topic_counts(path: Path) -> dict[str, int]:
    metadata_path = path / "metadata.yaml"
    if not metadata_path.is_file():
        raise ContractError(f"finalized metadata missing: {metadata_path}")
    document = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    try:
        topics = document["rosbag2_bagfile_information"][
            "topics_with_message_count"
        ]
    except (KeyError, TypeError) as error:
        raise ContractError("invalid rosbag metadata schema") from error
    return {
        str(item["topic_metadata"]["name"]): int(item["message_count"])
        for item in topics
    }


def verify_capture_counts(
    counts: Mapping[str, int],
    output_topics: Sequence[str],
    expected_frames: int = EXPECTED_FRAMES,
) -> None:
    frame_topics = (INPUT_TOPIC, *PASS_THROUGH_TOPICS, *output_topics)
    wrong = {
        topic: counts.get(topic)
        for topic in frame_topics
        if counts.get(topic) != expected_frames
    }
    if wrong:
        raise ContractError(f"capture frame-topic accounting failed: {wrong}")
    if int(counts.get("/clock", 0)) <= 0:
        raise ContractError("capture contains no /clock messages")


def validate_tracker_invocation(
    command: Sequence[str],
    tracker_binary: Path,
    tracker_config: Path,
) -> tuple[str, ...]:
    """Bind the launched process and parameter file to the hashed runtime.

    Canonical captures deliberately prohibit wrappers, ``ros2 run``, extra
    parameter overrides, and ambiguous PATH lookup.  The returned command uses
    resolved absolute paths and is the exact command passed to ``Popen``.
    """

    if not tracker_binary.is_file() or not tracker_config.is_file():
        raise ContractError(
            "tracker binary/config binding paths must be regular files"
        )
    binary = tracker_binary.resolve()
    config = tracker_config.resolve()
    if not os.access(binary, os.X_OK):
        raise ContractError("tracker binary binding is not executable")
    values = tuple(str(value) for value in command)
    if len(values) != 6:
        raise ContractError(
            "canonical tracker command must contain exactly the binary, "
            "--ros-args, --params-file CONFIG, and "
            "-p use_sim_time:=true"
        )
    command_binary = Path(values[0])
    command_config = Path(values[3])
    if not command_binary.is_absolute() or not command_config.is_absolute():
        raise ContractError(
            "tracker command binary and parameter file must be absolute"
        )
    try:
        command_binary_resolved = command_binary.resolve(strict=True)
        command_config_resolved = command_config.resolve(strict=True)
    except OSError as error:
        raise ContractError(f"tracker command path cannot be resolved: {error}") from error
    if command_binary_resolved != binary:
        raise ContractError(
            "tracker command executable differs from --tracker-binary"
        )
    if command_config_resolved != config:
        raise ContractError(
            "tracker command parameter file differs from --tracker-config"
        )
    expected_tail = (
        "--ros-args",
        "--params-file",
        values[3],
        "-p",
        "use_sim_time:=true",
    )
    if values[1:] != expected_tail:
        raise ContractError(
            "canonical tracker command must use only --params-file CONFIG "
            "and -p use_sim_time:=true"
        )
    return (
        str(binary),
        "--ros-args",
        "--params-file",
        str(config),
        "-p",
        "use_sim_time:=true",
    )


def validate_capture_role(
    capture_role: str,
    repetitions: int,
    playback_rate: float,
) -> None:
    """Reject a replay shape that is mislabeled as canonical evidence."""

    expected_repetitions = CAPTURE_ROLE_REPETITIONS.get(capture_role)
    if expected_repetitions is None:
        raise ContractError(
            f"invalid Stage-C capture role {capture_role!r}"
        )
    if repetitions != expected_repetitions:
        raise ContractError(
            f"{capture_role} requires exactly {expected_repetitions} "
            f"repetition(s), got {repetitions}"
        )
    expected_rate = CAPTURE_ROLE_PLAYBACK_RATES[capture_role]
    if not math.isclose(
        playback_rate,
        expected_rate,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ContractError(
            f"{capture_role} requires playback rate {expected_rate:g}, "
            f"got {playback_rate:g}"
        )


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _pointcloud_schema(
    message: Any,
    topic: str,
    *,
    profile: StageBContractProfile,
) -> dict[str, Any]:
    detection_point_step, detection_fields = _detection_wire_contract(
        profile.temporal_contract
    )
    observed_fields = tuple(
        (
            str(field.name),
            int(field.offset),
            int(field.datatype),
            int(field.count),
        )
        for field in message.fields
    )
    if topic == INPUT_TOPIC:
        expected_fields = detection_fields
        expected_point_step = detection_point_step
        expected_frame = "base_link"
    elif topic in DEFAULT_OUTPUT_TOPICS[:2]:
        expected_fields = TRACK_POINT_FIELDS
        expected_point_step = 176
        expected_frame = "map"
    else:
        raise ContractError(f"{topic} is not a canonical PointCloud2 topic")
    if observed_fields != expected_fields:
        raise ContractError(f"{topic} PointCloud2 field schema differs")
    if (
        str(message.header.frame_id) != expected_frame
        or bool(message.is_bigendian)
        or int(message.height) != 1
        or int(message.point_step) != expected_point_step
        or int(message.row_step)
        != int(message.width) * expected_point_step
        or len(message.data) != int(message.row_step)
        or not bool(message.is_dense)
    ):
        raise ContractError(f"{topic} PointCloud2 storage contract differs")
    if (
        topic == INPUT_TOPIC
        and profile.temporal_contract == SCAN_END_TEMPORAL_CONTRACT
    ):
        payload = bytes(message.data)
        for index in range(int(message.width)):
            offset = index * expected_point_step + 80
            measurement_time_offset_s = struct.unpack_from(
                "<f", payload, offset
            )[0]
            if not math.isfinite(measurement_time_offset_s):
                raise ContractError(
                    "scan-end measurement_time_offset_s must be finite"
                )
            if (
                measurement_time_offset_s
                > SCAN_END_FUTURE_TOLERANCE_S
            ):
                raise ContractError(
                    "scan-end measurement_time_offset_s is in the future"
                )
            if (
                measurement_time_offset_s
                < -SCAN_END_MAXIMUM_PAST_OFFSET_S
                - SCAN_END_FUTURE_TOLERANCE_S
            ):
                raise ContractError(
                    "scan-end measurement_time_offset_s exceeds "
                    "the maximum past offset"
                )
    schema = {
        "frame_id": expected_frame,
        "point_step": expected_point_step,
        "fields": [list(field) for field in expected_fields],
    }
    if topic == INPUT_TOPIC:
        schema["temporal_contract"] = profile.temporal_contract
    return schema


def inspect_capture_content(
    path: Path,
    *,
    repetitions: int,
    contract_name: str = DEFAULT_STAGE_B_CONTRACT,
) -> dict[str, Any]:
    """Read the finalized bag and validate the canonical 1:1 wire contract."""

    profile = stage_b_contract_profile(contract_name)
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        raise ContractError(
            "ROS 2 Python libraries are unavailable; source Jazzy and the "
            "Lidar-detection overlay before capture"
        ) from error

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(
            uri=str(path.resolve()), storage_id="mcap"
        ),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    observed_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    if observed_types != CANONICAL_TOPIC_TYPES:
        wrong = {
            topic: observed_types.get(topic)
            for topic, expected in CANONICAL_TOPIC_TYPES.items()
            if observed_types.get(topic) != expected
        }
        unexpected = sorted(set(observed_types) - set(CANONICAL_TOPIC_TYPES))
        missing = sorted(set(CANONICAL_TOPIC_TYPES) - set(observed_types))
        raise ContractError(
            "Stage-C capture topic/type contract differs: "
            f"wrong={wrong}, missing={missing}, unexpected={unexpected}"
        )
    selected = list(CANONICAL_TOPIC_TYPES)
    reader.set_filter(rosbag2_py.StorageFilter(topics=selected))
    message_classes = {
        topic: get_message(CANONICAL_TOPIC_TYPES[topic])
        for topic in selected
    }
    counts = {topic: 0 for topic in selected}
    stamps = {topic: [] for topic in STAMPED_FRAME_TOPICS}
    clocks_ns: list[int] = []
    pointcloud_schemas: dict[str, dict[str, Any]] = {}
    primary_speed_all_nan = True
    primary_diagnostic_frames = 0
    while reader.has_next():
        topic, serialized, _ = reader.read_next()
        message = deserialize_message(serialized, message_classes[topic])
        counts[topic] += 1
        if topic == "/clock":
            clocks_ns.append(_stamp_ns(message.clock))
            continue
        if topic in PASS_THROUGH_TOPICS or topic in {
            DEFAULT_OUTPUT_TOPICS[4],
            DEFAULT_OUTPUT_TOPICS[6],
        }:
            if topic == DEFAULT_OUTPUT_TOPICS[4]:
                if not math.isnan(float(message.data)):
                    primary_speed_all_nan = False
                    raise ContractError(
                        "disabled primary selection must publish NaN speed"
                    )
            elif (
                not math.isfinite(float(message.data))
                or float(message.data) < 0.0
            ):
                raise ContractError(f"{topic} contains invalid latency data")
            continue
        if topic in {
            INPUT_TOPIC,
            DEFAULT_OUTPUT_TOPICS[0],
            DEFAULT_OUTPUT_TOPICS[1],
        }:
            schema = _pointcloud_schema(
                message,
                topic,
                profile=profile,
            )
            if (
                topic in pointcloud_schemas
                and pointcloud_schemas[topic] != schema
            ):
                raise ContractError(
                    f"{topic} PointCloud2 schema changes within capture"
                )
            pointcloud_schemas[topic] = schema
            stamps[topic].append(_stamp_ns(message.header.stamp))
            continue
        if topic == DEFAULT_OUTPUT_TOPICS[3]:
            if not message.markers:
                raise ContractError("marker array contains no stamped marker")
            marker_stamps = {
                _stamp_ns(marker.header.stamp)
                for marker in message.markers
            }
            if len(marker_stamps) != 1 or any(
                str(marker.header.frame_id) != "map"
                for marker in message.markers
            ):
                raise ContractError(
                    "marker array stamp/frame contract differs"
                )
            stamps[topic].append(next(iter(marker_stamps)))
            continue
        if str(message.header.frame_id) != "map":
            raise ContractError(f"{topic} header frame must be map")
        if topic == DEFAULT_OUTPUT_TOPICS[5]:
            matching = [
                status
                for status in message.status
                if str(status.name) == "lidar_detection/target_tracking"
            ]
            if len(matching) != 1:
                raise ContractError(
                    "target-tracking diagnostic status is missing"
                )
            values = {
                str(item.key): str(item.value)
                for item in matching[0].values
            }
            required_primary_values = {
                "primary_selection": "disabled",
                "primary_available": "false",
                "primary_output_frames": "0",
                "primary_truth_assisted": "false",
            }
            if any(
                values.get(key) != expected
                for key, expected in required_primary_values.items()
            ):
                raise ContractError(
                    "disabled primary-selection diagnostic contract differs"
                )
            primary_diagnostic_frames += 1
        stamps[topic].append(_stamp_ns(message.header.stamp))

    expected_frames = profile.frames * repetitions
    verify_capture_counts(
        counts,
        DEFAULT_OUTPUT_TOPICS,
        expected_frames=expected_frames,
    )
    reference_stamps = stamps[INPUT_TOPIC]
    if any(values != reference_stamps for values in stamps.values()):
        raise ContractError(
            "Stage-C stamped output sequences differ from input detections"
        )
    epoch_hashes = [
        semantic_stamp_sha256(
            reference_stamps[
                index * profile.frames :
                (index + 1) * profile.frames
            ]
        )
        for index in range(repetitions)
    ]
    if epoch_hashes != [
        profile.semantic_stamp_sha256
    ] * repetitions:
        raise ContractError(
            "Stage-C capture semantic stamp epochs differ from Stage B"
        )
    clock_backward_jumps = sum(
        current < previous
        for previous, current in zip(clocks_ns, clocks_ns[1:])
    )
    if clock_backward_jumps != repetitions - 1:
        raise ContractError(
            "Stage-C /clock backward-jump count differs from replay epochs"
        )
    return {
        "validated": True,
        "contract_profile": profile.name,
        "temporal_contract": profile.temporal_contract,
        "evidence_scope": (
            "DEVELOPMENT_ONLY"
            if profile.development_only
            else "SEALED_ACCEPTANCE_INPUT"
        ),
        "validated_before_output_bag_identity": True,
        "canonical_scope": "synchronous_1_to_1_tracking_outputs",
        "excluded_engineering_smoke_topics": [
            "/lidar_detection/primary_track_available",
            "/lidar_detection/tracked_vehicles_prediction",
        ],
        "topic_types": dict(sorted(observed_types.items())),
        "topic_counts": dict(sorted(counts.items())),
        "stamped_frame_topics": list(STAMPED_FRAME_TOPICS),
        "stamped_sequences_equal": True,
        "semantic_epoch_sha256": epoch_hashes,
        "clock_backward_jumps": clock_backward_jumps,
        "pointcloud_schemas": pointcloud_schemas,
        "primary_disabled_contract": {
            "primary_speed_all_nan": primary_speed_all_nan,
            "diagnostic_frames": primary_diagnostic_frames,
            "primary_selection": "disabled",
            "primary_available": False,
            "primary_output_frames": 0,
            "primary_truth_assisted": False,
        },
    }


def execute_replay(
    plan: dict[str, Any],
    *,
    tracker_command: Sequence[str],
    output_bag: Path,
    output_topics: Sequence[str],
    playback_rate: float,
    discovery_wait_s: float,
    ready_text: str | None,
    timeout_s: float,
    repetitions: int = 1,
    capture_role: str,
    player_delay_s: float = 2.0,
    tracker_binary: Path | None = None,
    tracker_config: Path | None = None,
    repository: Path | None = None,
) -> dict[str, Any]:
    profile = stage_b_contract_profile(
        str(plan.get("contract_profile", DEFAULT_STAGE_B_CONTRACT))
    )
    plan_input = _mapping(plan.get("input"), "plan.input")
    if (
        bool(plan.get("development_only")) != profile.development_only
        or bool(plan.get("formal_acceptance_eligible"))
        == profile.development_only
        or plan_input.get("temporal_contract") != profile.temporal_contract
    ):
        raise ContractError("Stage-C plan contract-scope markers differ")
    if output_bag.exists():
        raise FileExistsError(f"refusing to overwrite {output_bag}")
    if not tracker_command:
        raise ContractError("tracker command is empty")
    if playback_rate <= 0.0:
        raise ContractError("playback rate must be positive")
    if repetitions <= 0:
        raise ContractError("repetitions must be positive")
    validate_capture_role(capture_role, repetitions, playback_rate)
    if tuple(output_topics) != DEFAULT_OUTPUT_TOPICS:
        raise ContractError(
            "canonical Stage-C capture requires the frozen seven "
            "synchronous output topics"
        )
    if player_delay_s < 0.0:
        raise ContractError("player delay must be non-negative")
    if tracker_binary is None or tracker_config is None:
        raise ContractError(
            "execution requires explicit tracker binary and config bindings"
        )
    tracker_binary = tracker_binary.absolute()
    tracker_config = tracker_config.absolute()
    repository = (
        repository.resolve()
        if repository is not None
        else Path(__file__).resolve().parents[1]
    )
    validated_tracker_command = validate_tracker_invocation(
        tracker_command,
        tracker_binary,
        tracker_config,
    )
    source_identity = build_source_identity(repository)
    compiled_records = [
        record
        for record in source_identity["files"]
        if {
            "build_contract",
            "cpp_headers",
            "cpp_sources",
        }
        & set(record["groups"])
    ]
    latest_compiled_source_mtime_ns = max(
        (repository / record["path"]).stat().st_mtime_ns
        for record in compiled_records
    )
    binary_mtime_ns = tracker_binary.resolve().stat().st_mtime_ns
    if binary_mtime_ns < latest_compiled_source_mtime_ns:
        raise ContractError(
            "installed tracker binary is older than compilation-relevant "
            "Stage-C source; rebuild before capture"
        )
    git_head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    runtime_binding = {
        "binary_path": str(tracker_binary),
        "binary_resolved_path": str(tracker_binary.resolve()),
        "binary_size_bytes": tracker_binary.resolve().stat().st_size,
        "binary_sha256": file_sha256(tracker_binary.resolve()),
        "config_path": str(tracker_config),
        "config_resolved_path": str(tracker_config.resolve()),
        "config_size_bytes": tracker_config.resolve().stat().st_size,
        "config_sha256": file_sha256(tracker_config.resolve()),
        "source_manifest_sha256": source_identity["manifest_sha256"],
        "source_file_count": source_identity["file_count"],
        "compiled_source_manifest_sha256": source_identity[
            "compiled_manifest_sha256"
        ],
        "compiled_source_file_count": source_identity[
            "compiled_file_count"
        ],
        "git_head": git_head,
        "binary_mtime_ns": binary_mtime_ns,
        "latest_compiled_source_mtime_ns": (
            latest_compiled_source_mtime_ns
        ),
        "binary_fresh_vs_compiled_source": True,
        "recorded_before_replay": True,
        "tracker_command": list(validated_tracker_command),
        "command_binary_resolved_path": validated_tracker_command[0],
        "command_config_resolved_path": validated_tracker_command[3],
        "command_matches_hashed_runtime": True,
    }
    if "ROS_DOMAIN_ID" not in os.environ:
        raise ContractError("set an isolated ROS_DOMAIN_ID explicitly")

    log_directory = output_bag.parent / f"{output_bag.name}_run_logs"
    if log_directory.exists():
        raise FileExistsError(f"refusing to overwrite {log_directory}")
    output_bag.parent.mkdir(parents=True, exist_ok=True)
    log_directory.mkdir()
    environment = dict(os.environ)
    children: list[ManagedProcess] = []
    try:
        tracker = ManagedProcess.start(
            validated_tracker_command,
            log_directory / "tracker.log",
            environment,
        )
        children.append(tracker)
        if ready_text:
            _wait_for_text(tracker.log_path, ready_text, timeout_s=60.0)
        else:
            time.sleep(discovery_wait_s)
        if tracker.process.poll() is not None:
            raise RuntimeError("tracker exited before replay")

        recorder_topics = (
            "/clock",
            INPUT_TOPIC,
            *PASS_THROUGH_TOPICS,
            *output_topics,
        )
        recorder = ManagedProcess.start(
            (
                "ros2",
                "bag",
                "record",
                "--storage",
                "mcap",
                "--storage-preset-profile",
                "zstd_fast",
                "--disable-keyboard-controls",
                "--node-name",
                "stage_c_formal_recorder",
                "--output",
                str(output_bag),
                "--topics",
                *recorder_topics,
            ),
            log_directory / "record.log",
            environment,
        )
        children.append(recorder)
        time.sleep(discovery_wait_s)

        player_topics = (
            "/clock",
            INPUT_TOPIC,
            *PASS_THROUGH_TOPICS,
        )
        for repetition in range(repetitions):
            player = ManagedProcess.start(
                (
                    "ros2",
                    "bag",
                    "play",
                    str(plan["input"]["stage_b_bag"]),
                    "--read-ahead-queue-size",
                    "1000",
                    "--rate",
                    f"{playback_rate:.9f}",
                    "--delay",
                    f"{player_delay_s:.9f}",
                    "--disable-keyboard-controls",
                    "--wait-for-all-acked",
                    "10000",
                    "--topics",
                    *player_topics,
                    "--remap",
                    f"__node:=stage_c_formal_player_{repetition + 1}",
                ),
                log_directory
                / (
                    "play.log"
                    if repetition == 0
                    else f"play_{repetition + 1}.log"
                ),
                environment,
            )
            children.append(player)
            code = player.wait(timeout_s)
            if code != 0:
                raise RuntimeError(
                    "Stage-C player repetition "
                    f"{repetition + 1} exited with {code}"
                )
            if repetition + 1 < repetitions:
                time.sleep(0.25)
        time.sleep(1.0)
        recorder.interrupt()
        tracker.interrupt()
        counts = metadata_topic_counts(output_bag)
        capture_frames = profile.frames * repetitions
        verify_capture_counts(
            counts, output_topics, expected_frames=capture_frames
        )
        content_contract = inspect_capture_content(
            output_bag,
            repetitions=repetitions,
            contract_name=profile.name,
        )
        output_bag_identity = bag_identity(output_bag)
        result = dict(plan)
        expected = dict(result["expected"])
        expected.update(
            {
                "repetitions": repetitions,
                "capture_frames": capture_frames,
            }
        )
        result.update(
            {
                "execution_status": "CAPTURE_COMPLETE",
                "capture_completed": True,
                "accepted_for_evaluation": (
                    capture_role == "formal_evaluation"
                    and not profile.development_only
                ),
                "stage_c_accepted": False,
                "capture_role": capture_role,
                "runtime_binding": runtime_binding,
                "expected": expected,
                "topic_counts": dict(sorted(counts.items())),
                "content_contract": content_contract,
                "logs": str(log_directory.resolve()),
                "execution": {
                    "tracker_command": list(validated_tracker_command),
                    "ros_domain_id": environment["ROS_DOMAIN_ID"],
                    "playback_rate": playback_rate,
                    "repetitions": repetitions,
                    "player_delay_s": player_delay_s,
                    "discovery_wait_s": discovery_wait_s,
                },
                "replay_contract": {
                    "capture_role": capture_role,
                    "playback_rate": playback_rate,
                    "repetitions": repetitions,
                    "player_delay_s": player_delay_s,
                    "expected_frames_per_repetition": profile.frames,
                    "expected_capture_frames": capture_frames,
                },
                "output_bag_identity": output_bag_identity,
            }
        )
        return result
    finally:
        for child in reversed(children):
            child.interrupt()


def argument_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-bag", type=Path, required=True)
    parser.add_argument("--stage-b-manifest", type=Path, required=True)
    parser.add_argument("--stage-b-evaluation", type=Path, required=True)
    parser.add_argument(
        "--contract",
        choices=tuple(sorted(STAGE_B_CONTRACT_PROFILES)),
        default=DEFAULT_STAGE_B_CONTRACT,
        help=(
            "exact Stage-B cohort; development profiles are permanently "
            "DEVELOPMENT_ONLY and cannot produce formal acceptance"
        ),
    )
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--output-bag", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--output-topic",
        action="append",
        default=None,
        help="one per-frame Stage-C output topic; repeatable",
    )
    parser.add_argument(
        "--tracker-command",
        help="explicit command string; parsed without a shell",
    )
    parser.add_argument(
        "--tracker-binary",
        type=Path,
        help="installed target_tracking_node path hashed before replay",
    )
    parser.add_argument(
        "--tracker-config",
        type=Path,
        help="installed laguna_target_tracking.yaml hashed before replay",
    )
    parser.add_argument("--tracker-ready-text")
    parser.add_argument(
        "--capture-role",
        choices=CAPTURE_ROLES,
        help=(
            "required for execution: formal metric input, slow-rate audit, "
            "or four-epoch replay-time loop audit"
        ),
    )
    parser.add_argument("--playback-rate", type=float, default=1.0)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help=(
            "sequentially replay the frozen bag N times against one tracker; "
            "N>1 is loop/reset audit evidence, not metric-evaluation input"
        ),
    )
    parser.add_argument(
        "--player-delay-s",
        type=float,
        default=2.0,
        help="DDS discovery delay applied before every replay repetition",
    )
    parser.add_argument("--discovery-wait-s", type=float, default=2.0)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument(
        "--repository",
        type=Path,
        default=repository,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    try:
        source_repository = Path(__file__).resolve().parents[1]
        validate_stage_b_artifact_paths(
            contract_name=arguments.contract,
            repository=source_repository,
            stage_b_bag=arguments.stage_b_bag,
            manifest_path=arguments.stage_b_manifest,
            evaluation_path=arguments.stage_b_evaluation,
        )
        manifest = _load_json(arguments.stage_b_manifest)
        evaluation = _load_json(arguments.stage_b_evaluation)
        output_topics = tuple(
            arguments.output_topic or DEFAULT_OUTPUT_TOPICS
        )
        plan = build_replay_plan(
            stage_b_bag=arguments.stage_b_bag,
            manifest=manifest,
            evaluation=evaluation,
            output_bag=arguments.output_bag,
            output_topics=output_topics,
            contract_name=arguments.contract,
            repository=source_repository,
        )
        if arguments.plan_only:
            report = plan
        else:
            if arguments.output_bag is None:
                raise ContractError("--output-bag is required for execution")
            if not arguments.tracker_command:
                raise ContractError(
                    "--tracker-command is required for execution"
                )
            if (
                arguments.tracker_binary is None
                or arguments.tracker_config is None
            ):
                raise ContractError(
                    "--tracker-binary and --tracker-config are required "
                    "for execution"
                )
            if arguments.capture_role is None:
                raise ContractError(
                    "--capture-role is required for execution"
                )
            report = execute_replay(
                plan,
                tracker_command=shlex.split(arguments.tracker_command),
                output_bag=arguments.output_bag.resolve(),
                output_topics=output_topics,
                playback_rate=arguments.playback_rate,
                discovery_wait_s=arguments.discovery_wait_s,
                ready_text=arguments.tracker_ready_text,
                timeout_s=arguments.timeout_s,
                repetitions=arguments.repetitions,
                capture_role=arguments.capture_role,
                player_delay_s=arguments.player_delay_s,
                tracker_binary=arguments.tracker_binary,
                tracker_config=arguments.tracker_config,
                repository=arguments.repository,
            )
    except (
        ContractError,
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Stage-C replay failed: {error}", file=sys.stderr)
        return 1

    arguments.output_report.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output_report.resolve()),
                "execution_status": report["execution_status"],
                "contract_profile": report["contract_profile"],
                "evidence_scope": report["evidence_scope"],
                "capture_completed": report["capture_completed"],
                "accepted_for_evaluation": report[
                    "accepted_for_evaluation"
                ],
                "stage_c_accepted": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
