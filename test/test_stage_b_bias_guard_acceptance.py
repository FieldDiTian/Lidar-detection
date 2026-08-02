from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
ADDENDUM_PATH = (
    ROOT / "docs" / "stage_b_bias_guard_acceptance_addendum.json"
)
NODE_PATH = ROOT / "src" / "vehicle_detection_node.cpp"

POLICY_PARAMETERS = {
    "estimator.strong_variance_bias_bypass_enabled",
    "estimator.strong_variance_bias_bypass_minimum_point_count",
    "estimator.strong_variance_bias_bypass_minimum_gap_ratio",
    "estimator.strong_variance_bias_bypass_minimum_observed_length_m",
    "estimator.strong_variance_bias_bypass_minimum_observed_width_m",
}

EXPECTED_REQUIRED_TOPICS = {
    "/lidar_detection/clustered_non_ground_points",
    "/lidar_detection/segmentation_diagnostics",
    "/lidar_detection/segmentation_latency_ms",
    "/lidar_detection/vehicle_detection_diagnostics",
    "/lidar_detection/vehicle_detection_latency_ms",
    "/lidar_detection/vehicle_detection_map_poses",
    "/lidar_detection/vehicle_detection_markers",
    "/lidar_detection/vehicle_detection_total_latency_ms",
    "/lidar_detection/vehicle_detections",
}

CURRENT_DUAL_DATASET_CONFIG_SHA256 = (
    "01ec0f2cf3aa16053300109a41dd074d"
    "1a83cc293b53827b5836380fe3deafc3"
)
CURRENT_DUAL_DATASET_CONFIG_SIZE_BYTES = 7737

EXPECTED_SCAN_END_FIELDS = [
    {"name": "x", "offset": 0, "datatype": 7, "count": 1},
    {"name": "y", "offset": 4, "datatype": 7, "count": 1},
    {"name": "z", "offset": 8, "datatype": 7, "count": 1},
    {"name": "yaw", "offset": 12, "datatype": 7, "count": 1},
    {"name": "length", "offset": 16, "datatype": 7, "count": 1},
    {"name": "width", "offset": 20, "datatype": 7, "count": 1},
    {"name": "map_x", "offset": 24, "datatype": 7, "count": 1},
    {"name": "map_y", "offset": 28, "datatype": 7, "count": 1},
    {"name": "map_yaw", "offset": 32, "datatype": 7, "count": 1},
    {
        "name": "heading_source",
        "offset": 36,
        "datatype": 6,
        "count": 1,
    },
    {
        "name": "cluster_label",
        "offset": 40,
        "datatype": 5,
        "count": 1,
    },
    {
        "name": "point_count",
        "offset": 44,
        "datatype": 6,
        "count": 1,
    },
    {
        "name": "reference_inliers",
        "offset": 48,
        "datatype": 6,
        "count": 1,
    },
    {
        "name": "variance_inliers",
        "offset": 52,
        "datatype": 6,
        "count": 1,
    },
    {
        "name": "variance_score",
        "offset": 56,
        "datatype": 7,
        "count": 1,
    },
    {
        "name": "observed_length",
        "offset": 60,
        "datatype": 7,
        "count": 1,
    },
    {
        "name": "observed_width",
        "offset": 64,
        "datatype": 7,
        "count": 1,
    },
    {
        "name": "map_support_distance",
        "offset": 68,
        "datatype": 7,
        "count": 1,
    },
    {
        "name": "track_lateral",
        "offset": 72,
        "datatype": 7,
        "count": 1,
    },
    {
        "name": "track_half_width",
        "offset": 76,
        "datatype": 7,
        "count": 1,
    },
    {
        "name": "measurement_time_offset_s",
        "offset": 80,
        "datatype": 7,
        "count": 1,
    },
]

DATATYPE_BY_CPP_NAME = {
    "INT32": 5,
    "UINT32": 6,
    "FLOAT32": 7,
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound_path(binding: dict) -> Path:
    path = ROOT / binding["path"]
    assert path.is_file(), f"bound evidence is missing: {path}"
    assert path.stat().st_size == binding["size_bytes"]
    assert _sha256(path) == binding["sha256"]
    return path


def _optional_bound_json(binding: dict) -> dict | None:
    path = ROOT / binding["path"]
    if not path.exists():
        return None
    return _load_json(_bound_path(binding))


def _assert_content_identity(binding: dict) -> None:
    assert isinstance(binding["size_bytes"], int)
    assert binding["size_bytes"] > 0
    assert re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])


def _nested_value(document: dict, dotted_name: str):
    value = document
    for component in dotted_name.split("."):
        value = value[component]
    return value


@pytest.fixture(scope="module")
def addendum() -> dict:
    return _load_json(ADDENDUM_PATH)


@pytest.fixture(scope="module")
def fresh_evidence(addendum: dict) -> dict[str, dict | None]:
    replay = addendum["fresh_live_replay"]
    return {
        name: _optional_bound_json(replay[name])
        for name in ("capture_report", "result_manifest", "evaluation")
    }


def test_addendum_preserves_historical_v1_identity(addendum: dict) -> None:
    assert addendum["schema_version"] == 1
    assert (
        addendum["report_kind"]
        == "stage_b_bias_guard_acceptance_addendum"
    )
    assert addendum["stage"] == (
        "B - Vehicle Detection and Pose Estimation"
    )

    binding = addendum["historical_v1_binding"]
    historical_path = ROOT / binding["path"]
    historical = _load_json(historical_path)
    assert _sha256(historical_path) == binding["sha256"]
    assert historical["schema_version"] == binding["schema_version"]
    assert (
        historical["engineering_verdict"]
        == binding["engineering_verdict"]
    )
    assert (
        historical["runtime_binding"]["vehicle_detection_config_sha256"]
        == binding["vehicle_detection_config_sha256"]
    )
    assert (
        historical["sealed_online_replay"]["result_aggregate_sha256"]
        == binding["result_aggregate_sha256"]
    )
    assert (
        historical["sealed_online_replay"]["semantic_stamp_sha256"]
        == binding["semantic_stamp_sha256"]
    )
    assert (
        historical["wire_contract"]["point_step_bytes"]
        == binding["wire_contract"]["point_step_bytes"]
        == 80
    )

    current = addendum["runtime_binding"]["vehicle_detection_config"]
    assert binding["vehicle_detection_config_sha256"] != current["sha256"]
    assert binding["vehicle_detection_config_size_bytes"] != (
        current["size_bytes"]
    )


def test_frozen_config_and_policy_are_bound_or_explicitly_superseded(
    addendum: dict,
) -> None:
    runtime = addendum["runtime_binding"]
    config_binding = runtime["vehicle_detection_config"]
    config_path = ROOT / config_binding["path"]
    assert config_path.is_file()

    if (
        config_path.stat().st_size != config_binding["size_bytes"]
        or _sha256(config_path) != config_binding["sha256"]
    ):
        successor = _load_json(
            ROOT / "docs" / "stage_b_cap112_acceptance_addendum.json"
        )
        frozen = successor["baseline_binding"][
            "vehicle_detection_config"
        ]
        assert frozen["sha256"] == config_binding["sha256"]
        assert frozen["size_bytes"] == config_binding["size_bytes"]
        assert frozen["estimator.robust_size_hard_cap_scale"] == (
            pytest.approx(1.10)
        )

        current = successor["runtime_binding"][
            "vehicle_detection_config"
        ]
        current_size = config_path.stat().st_size
        current_sha = _sha256(config_path)
        if (
            current_size == current["size_bytes"]
            and current_sha == current["sha256"]
        ):
            assert current["sha256"] != config_binding["sha256"]
            assert successor["engineering_checkpoint_passed"] is True
            assert successor["commit_allowed"] is True
            return

        # The current run1+run2 Stage-B cycle explicitly supersedes cap112
        # with one symmetric 100 m Laguna operating envelope.  Bind the whole
        # successor file here so a later edit cannot silently inherit the
        # historical bias-guard acceptance.  The dual-dataset assessor binds
        # this same live config to both online replays and the tested-source
        # manifest.
        assert current_size == CURRENT_DUAL_DATASET_CONFIG_SIZE_BYTES
        assert current_sha == CURRENT_DUAL_DATASET_CONFIG_SHA256
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        parameters = config["laguna_vehicle_detection"]["ros__parameters"]
        for name, expected in successor["runtime_binding"][
            "policy_parameters"
        ].items():
            actual = _nested_value(parameters, name)
            if isinstance(expected, float):
                assert actual == pytest.approx(expected)
            else:
                assert actual == expected
        assert parameters["estimator"]["maximum_operating_range_m"] == (
            pytest.approx(100.0)
        )
        return

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parameters = config["laguna_vehicle_detection"]["ros__parameters"]

    policy = runtime["policy_parameters"]
    assert set(policy) == POLICY_PARAMETERS
    for name, expected in policy.items():
        actual = _nested_value(parameters, name)
        if isinstance(expected, float):
            assert actual == pytest.approx(expected)
        else:
            assert actual == expected


def test_fresh_capture_manifest_and_evaluation_share_one_binding(
    addendum: dict,
    fresh_evidence: dict[str, dict | None],
) -> None:
    replay = addendum["fresh_live_replay"]
    layout = replay["layout"]

    for evidence_name in (
        "capture_report",
        "result_manifest",
        "evaluation",
    ):
        evidence_binding = replay[evidence_name]
        assert evidence_binding["path"].startswith("stage_b_artifacts/")
        _assert_content_identity(evidence_binding)

    capture_binding = replay["capture_report"]
    assert capture_binding["accepted"] is True
    assert capture_binding["capture_completed"] is True
    assert capture_binding["execution_status"] == "CAPTURE_COMPLETE"
    assert replay["result_manifest"]["accepted"] is True
    assert replay["evaluation"]["accepted"] is False
    assert replay["evaluation"]["failures"] == ["overall_recall"]

    assert layout["windows"] == 5
    assert layout["frames_per_window"] == 120
    assert layout["frames"] == 600

    runtime = addendum["runtime_binding"]
    captured_config = capture_binding["runtime_binding"][
        "vehicle_detection_config"
    ]
    assert captured_config["sha256"] == runtime[
        "vehicle_detection_config"
    ]["sha256"]
    assert captured_config["size_bytes"] == runtime[
        "vehicle_detection_config"
    ]["size_bytes"]
    captured_node = capture_binding["runtime_binding"][
        "vehicle_detection_node"
    ]
    assert captured_node["sha256"] == runtime[
        "vehicle_detection_node"
    ]["sha256"]
    assert captured_node["size_bytes"] == runtime[
        "vehicle_detection_node"
    ]["size_bytes"]

    required_counts = replay["required_topic_counts"]
    assert set(required_counts) == EXPECTED_REQUIRED_TOPICS
    assert set(required_counts.values()) == {layout["frames"]}

    binding = replay["result_binding"]
    assert binding == {
        "aggregate_sha256": (
            "9c5ee776b15fdf41ba9a3999f9541919"
            "95b34a752a3d31d45ec4d732452c60e9"
        ),
        "semantic_stamp_sha256": (
            "3cf43757db50eb936edb2ada561465bcc"
            "539c535b96c39d09771aae273889101"
        ),
    }
    assert binding["aggregate_sha256"] != addendum[
        "historical_v1_binding"
    ]["result_aggregate_sha256"]
    assert binding["semantic_stamp_sha256"] != addendum[
        "historical_v1_binding"
    ]["semantic_stamp_sha256"]

    capture = fresh_evidence["capture_report"]
    if capture is not None:
        assert capture["accepted"] is capture_binding["accepted"]
        assert (
            capture["capture_completed"]
            is capture_binding["capture_completed"]
        )
        assert (
            capture["execution_status"]
            == capture_binding["execution_status"]
        )
        assert len(capture["windows"]) == layout["windows"]
        for topic, expected_count in required_counts.items():
            assert capture["topic_counts"][topic] == expected_count

        live_capture_runtime = capture["runtime_binding"]
        assert live_capture_runtime["vehicle_detection_config"][
            "sha256"
        ] == captured_config["sha256"]
        assert live_capture_runtime["vehicle_detection_config"][
            "size_bytes"
        ] == captured_config["size_bytes"]
        live_capture_node = live_capture_runtime["runtime_package"][
            "executables"
        ]["vehicle_detection_node"]
        assert live_capture_node["sha256"] == captured_node["sha256"]
        assert (
            live_capture_node["size_bytes"]
            == captured_node["size_bytes"]
        )

    manifest = fresh_evidence["result_manifest"]
    if manifest is not None:
        assert manifest["accepted"] is replay[
            "result_manifest"
        ]["accepted"]
        contract = manifest["semantic_contract"]
        assert contract["accepted"] is True
        assert contract["expected_frame_count"] == layout["frames"]
        assert contract["frame_count"] == layout["frames"]
        assert contract["expected_window_count"] == layout["windows"]
        assert (
            contract["expected_frames_per_window"]
            == layout["frames_per_window"]
        )
        assert len(contract["windows"]) == layout["windows"]
        assert {
            window["frame_count"] for window in contract["windows"]
        } == {layout["frames_per_window"]}
        assert set(contract["expected_topics"]) == (
            EXPECTED_REQUIRED_TOPICS
        )
        assert contract["topic_counts"] == required_counts
        assert manifest["result_binding"] == binding

    evaluation = fresh_evidence["evaluation"]
    if evaluation is not None:
        assert evaluation["accepted"] is replay[
            "evaluation"
        ]["accepted"]
        assert evaluation["acceptance"]["failures"] == replay[
            "evaluation"
        ]["failures"]
        assert evaluation["result_binding"] == binding


def test_scan_end_wire_contract_is_exact_and_accepted(
    addendum: dict,
    fresh_evidence: dict[str, dict | None],
) -> None:
    contract = addendum["wire_contract"]
    assert contract["temporal_contract"] == "scan-end-offset-v1"
    assert contract["frame_header_reference"] == "scan_end"
    assert (
        contract["stage_b_truth_time"]
        == "header_plus_per_detection_offset"
    )
    assert contract["point_step_bytes"] == 84
    assert contract["frames"] == 600
    assert contract["detections"] == 1151
    assert contract["fields"] == EXPECTED_SCAN_END_FIELDS

    evaluation = fresh_evidence["evaluation"]
    if evaluation is not None:
        evaluation_contract = evaluation["temporal_contract"]
        assert (
            evaluation_contract["name"] == contract["temporal_contract"]
        )
        assert (
            evaluation_contract["frame_header_reference"]
            == contract["frame_header_reference"]
        )
        assert (
            evaluation_contract["stage_b_truth_time"]
            == contract["stage_b_truth_time"]
        )

    source = NODE_PATH.read_text(encoding="utf-8")
    point_step_match = re.search(
        r"constexpr\s+std::uint32_t\s+kPointStep\s*=\s*(\d+)U",
        source,
    )
    assert point_step_match is not None
    assert int(point_step_match.group(1)) == contract["point_step_bytes"]

    source_fields = []
    for name, offset, datatype_name in re.findall(
        r'point_field\("([^"]+)",\s*(\d+)U,\s*'
        r"PointField::([A-Z0-9_]+)\)",
        source,
    ):
        source_fields.append(
            {
                "name": name,
                "offset": int(offset),
                "datatype": DATATYPE_BY_CPP_NAME[datatype_name],
                "count": 1,
            }
        )
    assert source_fields == contract["fields"]

    assert contract["audit_status"] == "ACCEPTED"
    wire_binding = contract["evidence"]
    assert wire_binding["accepted"] is True
    _assert_content_identity(wire_binding)
    wire = _optional_bound_json(wire_binding)
    if wire is not None:
        assert wire["accepted"] is wire_binding["accepted"]
        assert wire["failures"] == []
        assert wire["result_binding"] == addendum[
            "fresh_live_replay"
        ]["result_binding"]
        assert wire["expected"]["detection_point_step"] == (
            contract["point_step_bytes"]
        )
        assert wire["expected"]["frames_per_topic"] == (
            contract["frames"]
        )
        assert wire["expected"]["detection_fields"] == (
            contract["fields"]
        )
        assert wire["topics"]["detections"]["points"] == (
            contract["detections"]
        )


def test_tracked_center_policy_checkpoint_is_exact(
    addendum: dict,
) -> None:
    checkpoint = addendum["center_policy_checkpoint"]
    policy = _load_json(_bound_path(checkpoint["evidence"]))

    assert policy["schema_version"] == 1
    assert (
        policy["artifact_kind"]
        == "stage_b_center_policy_paired_audit"
    )
    assert policy["accepted"] is checkpoint["accepted"] is True
    assert policy["failures"] == []
    assert policy["read_only"] is checkpoint["read_only"] is True
    assert (
        policy["policy_version"] == checkpoint["policy_version"]
        == "strong-variance-frozen-bias-guard-v1"
    )
    assert policy["temporal_contract"]["name"] == (
        addendum["wire_contract"]["temporal_contract"]
    )
    assert policy["temporal_contract"]["point_step_bytes"] == (
        addendum["wire_contract"]["point_step_bytes"]
    )

    runtime = policy["runtime_binding"]
    compact_runtime = checkpoint["runtime_binding"]
    assert runtime["on_vehicle_detection_config"]["sha256"] == (
        compact_runtime["vehicle_detection_config_sha256"]
    )
    assert runtime["executables"]["vehicle_detection_node"][
        "sha256"
    ] == compact_runtime["vehicle_detection_node_sha256"]
    assert runtime["vehicle_detection_config_semantic_diff"] == (
        compact_runtime["semantic_diff"]
    ) == [
        {
            "path": "estimator.strong_variance_bias_bypass_enabled",
            "on": True,
            "off": False,
        }
    ]
    assert runtime["same_decoded_bag"] is True
    assert runtime["same_executables"] is True
    assert runtime["same_raw_bag"] is True
    assert runtime["same_reliable_qos"] is True

    comparison = policy["comparison"]
    run_metrics = comparison["run_metrics"]
    assert checkpoint["frames"] == {"on": 600, "off": 600}
    assert run_metrics["on"]["all_frames"] == (
        checkpoint["frames"]["on"]
    )
    assert run_metrics["off"]["all_frames"] == (
        checkpoint["frames"]["off"]
    )
    assert checkpoint["run_recall"] == {"on": 1.0, "off": 1.0}
    assert run_metrics["on"]["recall"] == checkpoint[
        "run_recall"
    ]["on"]
    assert run_metrics["off"]["recall"] == checkpoint[
        "run_recall"
    ]["off"]

    predicate = comparison["predicate"]
    compact_predicate = checkpoint["predicate"]
    assert predicate["gt_free"] is compact_predicate["gt_free"] is True
    for name in (
        "paired_positive_count",
        "on_published_positive_count",
        "off_counterfactual_published_positive_count",
    ):
        assert predicate[name] == compact_predicate[name] == 286

    diagnostics = comparison["diagnostics"]
    compact_diagnostics = checkpoint["diagnostic_consistency"]
    assert diagnostics["on"]["reported_bypass_total"] == (
        compact_diagnostics["on_reported_bypass_total"]
    ) == 286
    assert diagnostics["on"][
        "recomputed_published_predicate_count"
    ] == compact_diagnostics[
        "on_recomputed_published_predicate_count"
    ] == 286
    assert diagnostics["off"][
        "recomputed_published_predicate_count"
    ] == compact_diagnostics[
        "off_recomputed_published_predicate_count"
    ] == 286
    assert diagnostics[
        "on_bypass_count_matches_recomputed_published_predicate"
    ] is compact_diagnostics[
        "on_bypass_count_matches_recomputed_published_predicate"
    ] is True
    assert diagnostics[
        "pre_policy_frame_diagnostics_identical"
    ] is compact_diagnostics[
        "pre_policy_frame_diagnostics_identical"
    ] is True

    association = comparison["gt_association"]
    cohort = checkpoint["valid_gt_associated_cohort"]
    assert association["union_associated_count"] == (
        cohort["count"]
    ) == 238
    assert association["partition"]["both"] == cohort["both"] == 238
    assert association["partition"]["on_only"] == (
        cohort["on_only"]
    ) == 0
    assert association["partition"]["off_only"] == (
        cohort["off_only"]
    ) == 0

    position = comparison["predicated_gt_associated_position"][
        "base_frame"
    ]
    compact_position = checkpoint[
        "predicated_gt_associated_position_error_m"
    ]
    for mode in ("on", "off"):
        assert position[mode]["count"] == (
            compact_position[mode]["count"]
        ) == 238
        assert position[mode]["median"] == pytest.approx(
            compact_position[mode]["median"]
        )
        assert position[mode]["p95"] == pytest.approx(
            compact_position[mode]["p95"]
        )
    assert compact_position["on"]["median"] == pytest.approx(
        0.482236253234548
    )
    assert compact_position["on"]["p95"] == pytest.approx(
        0.5414119252642565
    )
    assert compact_position["off"]["median"] == pytest.approx(
        1.268384406110186
    )
    assert compact_position["off"]["p95"] == pytest.approx(
        1.3156980510855976
    )
    assert compact_position["on"]["median"] < (
        compact_position["off"]["median"]
    )
    assert compact_position["on"]["p95"] < (
        compact_position["off"]["p95"]
    )


def test_final_sealed_v2_compact_metrics_are_bound(
    addendum: dict,
    fresh_evidence: dict[str, dict | None],
) -> None:
    metrics = addendum["detection_and_pose"]
    assert metrics["position_error_m"]["median"] == pytest.approx(
        0.8690287252449679
    )
    assert metrics["position_error_m"]["p95"] == pytest.approx(
        1.775846623145582
    )
    assert metrics["processing_latency_ms"]["p95"] == pytest.approx(
        10.665227549999997
    )
    assert metrics["processing_latency_ms"]["maximum"] == pytest.approx(
        13.429082
    )

    observability = addendum["bias_guard_observability"]
    assert observability["sealed_replay_frames"] == 600
    assert observability["detections_total"] == 1151
    assert observability[
        "strong_variance_bias_bypasses_total"
    ] == 1
    assert observability["causal_improvement_claim_allowed"] is True

    evaluation = fresh_evidence["evaluation"]
    if evaluation is not None:
        assert evaluation["pose"]["position_error_m"][
            "median"
        ] == pytest.approx(metrics["position_error_m"]["median"])
        assert evaluation["pose"]["position_error_m"][
            "p95"
        ] == pytest.approx(metrics["position_error_m"]["p95"])
        assert evaluation["latency_ms"]["p95"] == pytest.approx(
            metrics["processing_latency_ms"]["p95"]
        )
        assert evaluation["latency_ms"]["maximum"] == pytest.approx(
            metrics["processing_latency_ms"]["maximum"]
        )
        diagnostic_values = evaluation["diagnostics"]["final"]["values"]
        assert int(diagnostic_values["input_clouds"]) == (
            observability["sealed_replay_frames"]
        )
        assert int(diagnostic_values["output_frames"]) == (
            observability["sealed_replay_frames"]
        )
        assert int(diagnostic_values["detections_total"]) == (
            observability["detections_total"]
        )
        assert int(
            diagnostic_values[
                "strong_variance_bias_bypasses_total"
            ]
        ) == observability[
            "strong_variance_bias_bypasses_total"
        ]


def test_verdict_cannot_hide_fresh_overall_recall_shortfall(
    addendum: dict,
    fresh_evidence: dict[str, dict | None],
) -> None:
    metrics = addendum["detection_and_pose"]

    assert "overall_recall" in addendum["comparison_shortfalls"]
    assert metrics["evaluator_accepted"] is False
    assert metrics["overall_recall_passed"] is False
    assert metrics["overall_recall"] == pytest.approx(
        0.6615646258503401
    )
    assert metrics["overall_recall_threshold"] == pytest.approx(0.7)
    assert metrics["overall_recall"] < metrics[
        "overall_recall_threshold"
    ]
    assert addendum["section_v_verdict"] == "COMPARISON_SHORTFALL"
    assert addendum["section_v_reproduced"] is False
    assert addendum["final_pipeline_acceptance_passed"] is False
    assert addendum["stage_b_overall_completed"] is False

    evaluation = fresh_evidence["evaluation"]
    if evaluation is not None:
        evaluator_check = evaluation["acceptance"]["checks"][
            "overall_recall"
        ]
        assert evaluation["accepted"] is False
        assert evaluator_check["passed"] is False
        assert "overall_recall" in evaluation[
            "acceptance"
        ]["failures"]
        assert metrics["overall_recall"] == pytest.approx(
            evaluator_check["value"]
        )
        assert metrics["overall_recall_threshold"] == pytest.approx(
            evaluator_check["threshold"]
        )

    assert addendum["status"] == "PASS"
    assert addendum["engineering_verdict"] == "PASS"
    assert addendum["engineering_checkpoint_scope"] == (
        "strong-variance frozen-bias center-policy only"
    )
    assert addendum["engineering_checkpoint_passed"] is True
    assert addendum["engineering_accepted"] is True
    assert addendum["commit_allowed"] is True
    assert addendum["blocking_failures"] == []
