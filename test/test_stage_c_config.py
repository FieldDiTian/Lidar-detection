import ast
from pathlib import Path
import re

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "laguna_target_tracking.yaml"
LAUNCH_PATH = ROOT / "launch" / "laguna_tracking.launch.py"
NODE_PATH = ROOT / "src" / "target_tracking_node.cpp"


@pytest.fixture(scope="module")
def parameters():
    document = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return document["laguna_target_tracking"]["ros__parameters"]


@pytest.fixture(scope="module")
def node_source():
    return NODE_PATH.read_text(encoding="utf-8")


def _declared_parameters(source):
    arguments = re.findall(
        r'declare_parameter(?:<[^>]+>)?\s*\(\s*'
        r'((?:"[^"]*"\s*)+),',
        source,
    )
    return {
        "".join(re.findall(r'"([^"]*)"', argument))
        for argument in arguments
    }


def test_paper_table_i_and_position_only_measurement_are_frozen(
    parameters, node_source
):
    tracker = parameters["tracker"]
    assert tracker["process_noise_diagonal"] == pytest.approx(
        [0.005, 0.005, 0.5, 0.005, 0.0005]
    )
    assert tracker["measurement_noise_diagonal"] == pytest.approx([5.0, 5.0])
    assert tracker["point_count_measurement_noise"] == {
        "enabled": True,
        "reference_count": 20,
        "minimum_scale": pytest.approx(1.0),
        "maximum_scale": pytest.approx(4.0),
    }
    assert tracker["management_window"] == 20
    assert tracker["confirmation_hits"] == 6
    assert tracker["elimination_hits"] == 5

    # These are disclosed project choices, not values attributed to the paper.
    assert tracker["process_noise_reference_period_s"] == pytest.approx(0.05)
    assert tracker["mahalanobis_gate_squared"] == pytest.approx(
        5.991464547107979
    )
    assert tracker["association_cost"] == {
        "gaussian_likelihood_enabled": True,
        "covariance_log_determinant_weight": pytest.approx(1.0),
        "miss_cost_per_iteration": pytest.approx(0.05),
    }
    assert tracker["canonical_reportability"] == {
        "enabled": True,
        "history_frames": 12,
        "maximum_coasting_misses": 2,
        "mature_coasting": {
            "enabled": True,
            "minimum_total_hits": 20,
            "maximum_misses": 7,
        },
        "motion": {
            "minimum_point_count": 3,
            "minimum_samples": 8,
            "minimum_span_s": pytest.approx(0.5),
            "maximum_sample_gap_s": pytest.approx(0.2),
            "minimum_speed_mps": pytest.approx(2.0),
            "maximum_model_residual_m": pytest.approx(1.25),
            "required_consecutive_fits": 2,
        },
        "strong_geometry": {
            "enabled": False,
            "required_hits": 8,
            "minimum_point_count": 20,
            "minimum_observed_area_m2": pytest.approx(1.5),
            "minimum_observed_span_m": pytest.approx(2.0),
        },
    }
    assert tracker["canonical_conflict_suppression"] == {
        "enabled": True,
        "maximum_center_distance_m": pytest.approx(2.25),
        "maximum_lateral_separation_m": pytest.approx(1.8),
        "minimum_speed_mps": pytest.approx(2.0),
        "maximum_speed_difference_mps": pytest.approx(3.0),
        "maximum_course_difference_rad": pytest.approx(
            0.2617993877991494
        ),
        "minimum_age_difference_iterations": 5,
    }
    assert tracker["bootstrap_minimum_samples"] == 5
    assert tracker["bootstrap_maximum_samples"] >= 5
    assert tracker["bootstrap_minimum_span_s"] == pytest.approx(0.3)
    assert tracker["bootstrap_maximum_sample_age_s"] == pytest.approx(0.5)
    assert tracker["bootstrap_maximum_sample_gap_s"] == pytest.approx(0.2)
    assert tracker["bootstrap_minimum_dt_s"] > 0.0
    assert tracker["bootstrap_maximum_model_residual_m"] == pytest.approx(2.0)
    assert tracker["bootstrap_maximum_speed_mps"] == pytest.approx(
        310.0 / 3.6
    )
    assert tracker["provisional_association"] == {
        "enabled": False,
        "minimum_samples": 3,
        "minimum_span_s": pytest.approx(0.2),
        "maximum_sample_gap_s": pytest.approx(0.2),
        "minimum_speed_mps": pytest.approx(2.0),
        "maximum_model_residual_m": pytest.approx(2.0),
        "required_consecutive_fits": 2,
        "strong_geometry": {
            "minimum_point_count": 20,
            "minimum_observed_area_m2": pytest.approx(1.5),
            "minimum_observed_span_m": pytest.approx(2.0),
        },
    }

    declared = _declared_parameters(node_source)
    assert {
        "tracker.point_count_measurement_noise.enabled",
        "tracker.point_count_measurement_noise.reference_count",
        "tracker.point_count_measurement_noise.minimum_scale",
        "tracker.point_count_measurement_noise.maximum_scale",
        "tracker.association_cost.gaussian_likelihood_enabled",
        "tracker.association_cost.covariance_log_determinant_weight",
        "tracker.association_cost.miss_cost_per_iteration",
        "tracker.canonical_reportability.enabled",
        "tracker.canonical_reportability.history_frames",
        "tracker.canonical_reportability.maximum_coasting_misses",
        "tracker.canonical_reportability.mature_coasting.enabled",
        (
            "tracker.canonical_reportability.mature_coasting."
            "minimum_total_hits"
        ),
        (
            "tracker.canonical_reportability.mature_coasting."
            "maximum_misses"
        ),
        "tracker.canonical_reportability.motion.minimum_point_count",
        "tracker.canonical_reportability.motion.minimum_samples",
        "tracker.canonical_reportability.motion.minimum_span_s",
        "tracker.canonical_reportability.motion.maximum_sample_gap_s",
        "tracker.canonical_reportability.motion.minimum_speed_mps",
        (
            "tracker.canonical_reportability.motion."
            "maximum_model_residual_m"
        ),
        (
            "tracker.canonical_reportability.motion."
            "required_consecutive_fits"
        ),
        (
            "tracker.canonical_reportability.strong_geometry.enabled"
        ),
        (
            "tracker.canonical_reportability.strong_geometry."
            "required_hits"
        ),
        (
            "tracker.canonical_reportability.strong_geometry."
            "minimum_point_count"
        ),
        (
            "tracker.canonical_reportability.strong_geometry."
            "minimum_observed_area_m2"
        ),
        (
            "tracker.canonical_reportability.strong_geometry."
            "minimum_observed_span_m"
        ),
        "tracker.canonical_conflict_suppression.enabled",
        (
            "tracker.canonical_conflict_suppression."
            "maximum_center_distance_m"
        ),
        (
            "tracker.canonical_conflict_suppression."
            "maximum_lateral_separation_m"
        ),
        "tracker.canonical_conflict_suppression.minimum_speed_mps",
        (
            "tracker.canonical_conflict_suppression."
            "maximum_speed_difference_mps"
        ),
        (
            "tracker.canonical_conflict_suppression."
            "maximum_course_difference_rad"
        ),
        (
            "tracker.canonical_conflict_suppression."
            "minimum_age_difference_iterations"
        ),
        "tracker.bootstrap_maximum_model_residual_m",
        "tracker.provisional_association.enabled",
        "tracker.provisional_association.minimum_samples",
        "tracker.provisional_association.minimum_span_s",
        "tracker.provisional_association.maximum_sample_gap_s",
        "tracker.provisional_association.minimum_speed_mps",
        "tracker.provisional_association.maximum_model_residual_m",
        "tracker.provisional_association.required_consecutive_fits",
        (
            "tracker.provisional_association.strong_geometry."
            "minimum_point_count"
        ),
        (
            "tracker.provisional_association.strong_geometry."
            "minimum_observed_area_m2"
        ),
        (
            "tracker.provisional_association.strong_geometry."
            "minimum_observed_span_m"
        ),
    }.issubset(declared)
    assert not any("heading" in name or "map_yaw" in name for name in declared)
    assert '"measurement_model", "MAP_XY_ONLY"' in node_source
    assert '"association_support_metadata",' in node_source
    assert (
        '"MAP_XY_PLUS_STRONG_GEOMETRY_FOR_ISOLATED_PROVISIONAL_EDGES"'
        in node_source
    )
    assert '"association_measurement_noise",' in node_source
    assert '"PAPER_BASE_R_UNSCALED"' in node_source
    assert (
        '"MAHALANOBIS_PLUS_GAUSSIAN_LOGDET_AND_MISS_PRIOR"'
        in node_source
    )
    assert '"measurement_update_noise",' in node_source
    assert '"POINT_COUNT_CLAMPED"' in node_source
    assert (
        '"measurement_update_minimum_covariance_is_paper_r",'
        in node_source
    )
    assert '"body_heading_measurement_used", "false"' in node_source
    assert '"cluster_label_used_as_track_id", "false"' in node_source
    assert '"bootstrap_maximum_model_residual_m",' in node_source
    assert '"canonical_reportability_truth_assisted", "false"' in node_source
    assert (
        '"canonical_reportability_track_count_limited", "false"'
        in node_source
    )
    assert '"canonical_reportability_course_used", "false"' in node_source
    assert (
        '"canonical_reportability_body_heading_used", "false"'
        in node_source
    )
    assert (
        "canonical_reportability_contract(tracker_->config())"
        in node_source
    )
    assert (
        "MAP_MOTION_SPEED_GE_2"
        not in node_source
    )
    assert '"canonical_reportability_motion_frame", "MAP"' in node_source
    assert (
        '"canonical_reportability_relative_speed_used", "false"'
        in node_source
    )
    assert (
        '"canonical_reportability_motion_minimum_pair_dt_s"' in node_source
    )
    assert (
        '"canonical_reportability_motion_maximum_speed_mps"' in node_source
    )
    assert '"SHARED_EXPLICIT_BOOTSTRAP_CONFIG"' in node_source
    assert (
        '"canonical_conflict_suppression_track_count_limited",'
        in node_source
    )
    assert (
        '"canonical_conflict_suppression_truth_assisted",' in node_source
    )
    assert (
        '"MOTION_ALIGNED_PHYSICAL_OVERLAP_WITH_AGE_IMBALANCE_KEEP_STRONGER_EVIDENCE"'
        in node_source
    )
    assert '"canonical_conflict_suppression_course_used", "true"' in (
        node_source
    )
    assert (
        '"canonical_conflict_suppression_body_heading_used",' in node_source
    )
    assert '"provisional_association_scope",' in node_source
    assert (
        '"TENTATIVE_GNN_EDGE_MEAN_ONLY_THEN_OFFICIAL_EKF_UPDATE"'
        in node_source
    )
    assert '"provisional_velocity_published", "false"' in node_source
    assert '"provisional_state_serialized", "false"' in node_source
    assert (
        '"OFFICIAL_CVTR_MEAN_PRE_RESCUE_IF_PROVISIONAL_SELECTED"'
        in node_source
    )
    assert '"provisional_gate_metric_serialized", "false"' in node_source
    assert (
        '"provisional_association_truth_assisted", "false"' in node_source
    )
    assert (
        '"provisional_association_track_count_limited", "false"'
        in node_source
    )
    assert 'point_field("provisional' not in node_source


def test_sensor_time_epoch_and_nonmutating_prediction_are_explicit(
    parameters, node_source
):
    assert parameters["timing"]["maximum_measurement_gap_s"] == pytest.approx(
        0.5
    )
    assert parameters["timing"]["cluster_mean_measurement_time"] == {
        "enabled": True,
        "maximum_absolute_offset_s": pytest.approx(0.12),
    }
    assert {
        "timing.cluster_mean_measurement_time.enabled",
        "timing.cluster_mean_measurement_time.maximum_absolute_offset_s",
    }.issubset(_declared_parameters(node_source))
    assert "apply_measurement_timing" in node_source
    assert '"measurement_time_source",' in node_source
    assert '"STAGE_A_CLUSTER_POINT_ARITHMETIC_MEAN"' in node_source
    assert '"measurement_time_future_policy",' in node_source
    assert '"REJECT_GT_1NS_CLAMP_BOUNDARY"' in node_source
    assert '"measurement_time_truth_assisted", "false"' in node_source
    prediction = parameters["prediction"]
    assert prediction == {
        "enabled": True,
        "rate_hz": 20.0,
        "maximum_extrapolation_s": 0.5,
    }
    assert "SensorTimeEpochGuard" in node_source
    assert "epoch_update.reset_required" in node_source
    receive_source = node_source.split(
        "void receive_detections", maxsplit=1
    )[1].split("void reset_epoch_dependent_state", maxsplit=1)[0]
    assert "sensor_time_guard_->observe" not in receive_source
    assert "sensor_time_guard_->preview(measurement_stamp_ns)" in (
        receive_source
    )
    assert receive_source.index("adapter_.adapt(cloud)") < (
        receive_source.index(
            "sensor_time_guard_->preview(measurement_stamp_ns)"
        )
    )
    assert receive_source.count(
        "sensor_time_guard_->commit(epoch_transaction)"
    ) == 2
    reset_step = receive_source.index("next_tracker->step_nanoseconds")
    first_commit = receive_source.index(
        "sensor_time_guard_->commit(epoch_transaction)"
    )
    ordinary_step = receive_source.index(
        "tracker_->step_nanoseconds", first_commit
    )
    second_commit = receive_source.index(
        "sensor_time_guard_->commit(epoch_transaction)", ordinary_step
    )
    assert reset_step < first_commit
    assert ordinary_step < second_commit
    assert "tracker_ = std::move(next_tracker)" in receive_source
    assert "reset_epoch_dependent_state()" in receive_source
    reset_source = node_source.split(
        "void reset_epoch_dependent_state", maxsplit=1
    )[1].split("void reset_filter_state", maxsplit=1)[0]
    assert "prediction_horizon_guard_->reset()" in reset_source
    assert "tracker_->predicted_estimates" in node_source
    assert '"prediction_is_non_mutating", "true"' in node_source
    assert '"prediction_output_is_formal_counted", "false"' in node_source
    assert '"prediction_timer_clock", "ROS_TIME"' in node_source
    assert '"prediction_expiry_contract"' in node_source
    assert '"ONE_EMPTY_CLOUD_THEN_STOP"' in node_source


def test_canonical_and_debug_output_topics_have_separate_contracts(
    parameters, node_source
):
    outputs = parameters["outputs"]
    assert outputs == {
        "tracked_vehicles_topic": "/lidar_detection/tracked_vehicles",
        "all_tracks_topic": "/lidar_detection/tracked_vehicles_all",
        "poses_topic": "/lidar_detection/tracked_vehicle_poses",
        "markers_topic": "/lidar_detection/tracked_vehicle_markers",
        "low_latency_tracks_topic": (
            "/lidar_detection/tracked_vehicles_low_latency"
        ),
        "low_latency_markers_topic": (
            "/lidar_detection/tracked_vehicle_low_latency_markers"
        ),
        "ui_selected_tracks_topic": (
            "/lidar_detection/tracked_vehicles_ui_selected"
        ),
        "ui_selected_markers_topic": (
            "/lidar_detection/tracked_vehicle_ui_selected_markers"
        ),
        "prediction_topic": (
            "/lidar_detection/tracked_vehicles_prediction"
        ),
        "primary_odometry_topic": (
            "/lidar_detection/primary_track_odometry"
        ),
        "primary_speed_topic": (
            "/lidar_detection/primary_track_speed_mps"
        ),
        "primary_available_topic": (
            "/lidar_detection/primary_track_available"
        ),
        "diagnostics_topic": (
            "/lidar_detection/target_tracking_diagnostics"
        ),
        "latency_topic": "/lidar_detection/target_tracking_latency_ms",
    }
    assert 'point_field("track_epoch"' in node_source
    assert 'point_field("track_id"' in node_source
    assert 'point_field("covariance", 72U, PointField::FLOAT32, 25U)' in (
        node_source
    )
    assert '"canonical_output_lifecycle",' in node_source
    assert '"CONFIRMED_AND_REPORTABLE"' in node_source
    assert "select_low_latency_tracks(confirmed_tracks)" in node_source
    assert "track.associated_this_iteration" in node_source
    assert '"low_latency_ui_only", "true"' in node_source
    assert '"low_latency_truth_assisted", "false"' in node_source
    assert (
        '"confirmed-reportable-associated-current-frame"' in node_source
    )
    assert parameters["selection"]["primary_mode"] == "disabled"
    assert '"primary_truth_assisted", "false"' in node_source
    assert parameters["selection"]["ui_targets_enabled"] is True
    assert parameters["selection"]["ui_targets_maximum_tracks"] == 2
    assert parameters["selection"]["ui_targets_hold_s"] == pytest.approx(0.30)
    assert (
        parameters["selection"]["ui_targets_minimum_incumbent_frames"] == 5
    )
    assert parameters["selection"]["ui_targets_challenger_frames"] == 2
    assert parameters["selection"][
        "ui_targets_challenger_score_margin"
    ] == pytest.approx(0.30)
    assert parameters["selection"]["ui_targets_maximum_misses"] == 2
    assert {
        "selection.ui_targets_enabled",
        "selection.ui_targets_maximum_tracks",
        "selection.ui_targets_hold_s",
        "selection.ui_targets_minimum_incumbent_frames",
        "selection.ui_targets_challenger_frames",
        "selection.ui_targets_challenger_score_margin",
        "selection.ui_targets_maximum_misses",
        "outputs.ui_selected_tracks_topic",
        "outputs.ui_selected_markers_topic",
    }.issubset(_declared_parameters(node_source))
    assert "StableUiTargetSelector" in node_source
    assert "publish_ui_selected_outputs" in node_source
    assert node_source.index("latency_publisher_->publish(latency)") < (
        node_source.index("publish_ui_selected_outputs")
    )
    assert "make_markers(header, selected_tracks)" in node_source
    assert '"ui_selection_truth_assisted", "false"' in node_source
    assert (
        '"ui_selection_canonical_outputs_changed", "false"' in node_source
    )
    assert '"ui_selection_in_formal_latency", "false"' in node_source
    assert "stage_c_ui_selected_body_box" in node_source
    assert "LATEST_FRESH_STAGE_B_DETECTION" in node_source
    assert "STAGE_B_MAP_YAW_DISTINCT_FROM_CVTR_COURSE" in node_source


def test_visualization_never_presents_course_as_body_heading(
    parameters, node_source
):
    visualization = parameters["visualization"]
    assert visualization["position_ring_radius_m"] > 0.0
    assert visualization["velocity_horizon_s"] > 0.0
    assert visualization["marker_lifetime_s"] == pytest.approx(0.25)
    assert "stage_c_position_ring" in node_source
    assert "stage_c_velocity" in node_source
    assert "stage_c_speed_label" in node_source
    assert "stage_c_low_latency_position_ring" in node_source
    assert "stage_c_low_latency_velocity" in node_source
    assert "stage_c_low_latency_state_label" in node_source
    assert 'text << "TENTATIVE speed=pending"' in node_source
    assert "if (track.kinematics_initialized)" in node_source
    assert "Marker::CUBE" not in node_source
    assert "vehicle_length_m" not in visualization
    assert "vehicle_width_m" not in visualization
    assert ".lifetime = marker_lifetime" in node_source


def test_integrated_launch_reuses_stages_a_b_then_adds_stage_c():
    tree = ast.parse(
        LAUNCH_PATH.read_text(encoding="utf-8"), filename=str(LAUNCH_PATH)
    )
    generate = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "generate_launch_description"
    )
    string_literals = {
        node.value
        for node in ast.walk(generate)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "laguna_detection.launch.py" in string_literals
    assert "target_tracking_node" in string_literals
    assert "laguna_target_tracking" in string_literals

    returned = next(
        statement
        for statement in generate.body
        if isinstance(statement, ast.Return)
    )
    actions = returned.value.args[0]
    launched_names = {
        element.id
        for element in actions.elts
        if isinstance(element, ast.Name)
    }
    assert {"stages_a_b", "stage_c"}.issubset(launched_names)


def test_replay_defaults_to_simulated_time(parameters):
    assert parameters["use_sim_time"] is True
