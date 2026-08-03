#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#ifdef LIDAR_DETECTION_COMPONENT_BUILD
#include <rclcpp_components/register_node_macro.hpp>
#endif

#include "lidar_detection/cvtr_tracker.hpp"
#include "lidar_detection/prediction_horizon_guard.hpp"
#include "lidar_detection/sensor_time_epoch_guard.hpp"
#include "lidar_detection/stable_ui_target_selector.hpp"
#include "lidar_detection/vehicle_detection_measurement_adapter.hpp"

namespace lidar_detection {
namespace {

using Clock = std::chrono::steady_clock;
using diagnostic_msgs::msg::DiagnosticStatus;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMeasurementTimeBoundaryToleranceS = 1.0e-9;

sensor_msgs::msg::PointField point_field(const std::string &name,
                                         std::uint32_t offset,
                                         std::uint8_t datatype,
                                         std::uint32_t count = 1U) {
  sensor_msgs::msg::PointField field;
  field.name = name;
  field.offset = offset;
  field.datatype = datatype;
  field.count = count;
  return field;
}

template <typename ValueT>
void write_value(std::uint8_t *destination, std::uint32_t offset,
                 ValueT value) {
  std::memcpy(destination + offset, &value, sizeof(ValueT));
}

void add_value(DiagnosticStatus &status, const std::string &key,
               const std::string &value) {
  diagnostic_msgs::msg::KeyValue pair;
  pair.key = key;
  pair.value = value;
  status.values.push_back(std::move(pair));
}

template <typename ValueT> std::string value_string(ValueT value) {
  return std::to_string(value);
}

std::string bool_string(bool value) { return value ? "true" : "false"; }

std::string canonical_reportability_contract(
    const CvtrTrackerConfig &config) {
  std::string contract =
      "MAP_MOTION_SPEED_GE_" +
      value_string(
          config.canonical_reportability_motion_minimum_speed_mps) +
      "MPS_FOR_" +
      value_string(
          config.canonical_reportability_motion_required_consecutive_fits) +
      "_FITS";
  if (config.canonical_reportability_strong_geometry_enabled) {
    contract +=
        "_OR_" +
        value_string(
            config.canonical_reportability_strong_geometry_required_hits) +
        "_OF_" +
        value_string(config.canonical_reportability_history_frames) +
        "_STRONG_GEOMETRY_FRAMES";
  } else {
    contract += "_STRONG_GEOMETRY_DISABLED";
  }
  contract += "_WEAK_MAX_CANONICAL_COAST_MISSES_" +
              value_string(
                  config.canonical_reportability_maximum_coasting_misses);
  if (config.canonical_reportability_mature_coasting_enabled) {
    contract +=
        "_MATURE_TOTAL_HITS_GE_" +
        value_string(
            config.canonical_reportability_mature_minimum_total_hits) +
        "_MAX_CANONICAL_COAST_MISSES_" +
        value_string(
            config
                .canonical_reportability_mature_maximum_coasting_misses);
  } else {
    contract += "_MATURE_COASTING_DISABLED";
  }
  return contract;
}

geometry_msgs::msg::Quaternion yaw_quaternion(double yaw) {
  geometry_msgs::msg::Quaternion quaternion;
  quaternion.z = std::sin(0.5 * yaw);
  quaternion.w = std::cos(0.5 * yaw);
  return quaternion;
}

std::uint32_t bounded_uint32(std::size_t value) {
  return static_cast<std::uint32_t>(std::min(
      value,
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())));
}

std::size_t positive_size(std::int64_t value, const std::string &name) {
  if (value <= 0) {
    throw std::invalid_argument(name + " must be positive");
  }
  return static_cast<std::size_t>(value);
}

std::size_t nonnegative_size(std::int64_t value,
                             const std::string &name) {
  if (value < 0) {
    throw std::invalid_argument(name + " must be nonnegative");
  }
  return static_cast<std::size_t>(value);
}

template <std::size_t Size>
std::array<double, Size>
parameter_array(rclcpp::Node &node, const std::string &name,
                const std::array<double, Size> &defaults) {
  const std::vector<double> default_values(defaults.begin(), defaults.end());
  const auto values =
      node.declare_parameter<std::vector<double>>(name, default_values);
  if (values.size() != Size ||
      !std::all_of(values.begin(), values.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument(name + " must contain exactly " +
                                std::to_string(Size) + " finite values");
  }
  std::array<double, Size> output{};
  std::copy(values.begin(), values.end(), output.begin());
  return output;
}

struct TrackingCounters {
  std::uint64_t input_frames{0U};
  std::uint64_t valid_frames{0U};
  std::uint64_t output_frames{0U};
  std::uint64_t adapter_errors{0U};
  std::uint64_t processing_errors{0U};
  std::uint64_t backward_time_resets{0U};
  std::uint64_t large_gap_resets{0U};
  std::uint64_t input_measurements{0U};
  std::uint64_t associations{0U};
  std::uint64_t noncompetitive_association_pairs{0U};
  std::uint64_t provisional_association_tracks{0U};
  std::uint64_t provisional_association_pairs{0U};
  std::uint64_t provisional_associations{0U};
  std::uint64_t released_associated_measurements{0U};
  std::uint64_t tracks_created{0U};
  std::uint64_t tracks_deleted{0U};
  std::uint64_t measurement_time_offsets{0U};
  std::uint64_t measurement_time_past_applied{0U};
  std::uint64_t measurement_time_future_clamped{0U};
  std::uint64_t canonical_coasting_hidden_tracks{0U};
  std::uint64_t canonical_conflict_suppressed_tracks{0U};
  std::uint64_t primary_output_frames{0U};
  double maximum_latency_ms{0.0};
};

struct MeasurementTimingFrameStats {
  std::size_t offsets{0U};
  std::size_t past_applied{0U};
  std::size_t future_clamped{0U};
  double raw_minimum_s{std::numeric_limits<double>::infinity()};
  double raw_maximum_s{-std::numeric_limits<double>::infinity()};
  double applied_minimum_s{std::numeric_limits<double>::infinity()};
  double applied_maximum_s{-std::numeric_limits<double>::infinity()};
};

} // namespace

class TargetTrackingNode : public rclcpp::Node {
public:
  explicit TargetTrackingNode(
      const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
      : Node("laguna_target_tracking", options) {
    const auto tracker_config = load_parameters();
    tracker_ = std::make_unique<CvtrTracker>(tracker_config);
    ui_target_selector_ = std::make_unique<StableUiTargetSelector>(
        StableUiTargetSelectorConfig{ui_targets_maximum_tracks_,
                                     ui_targets_hold_s_,
                                     ui_targets_minimum_incumbent_frames_,
                                     ui_targets_challenger_frames_,
                                     ui_targets_challenger_score_margin_,
                                     ui_targets_maximum_misses_});
    const auto maximum_gap_ns = static_cast<std::int64_t>(
        std::llround(maximum_measurement_gap_s_ * 1.0e9));
    if (maximum_gap_ns <= 0) {
      throw std::invalid_argument(
          "timing.maximum_measurement_gap_s rounds to zero nanoseconds");
    }
    sensor_time_guard_ = std::make_unique<SensorTimeEpochGuard>(maximum_gap_ns);
    const auto maximum_prediction_extrapolation_ns =
        static_cast<std::int64_t>(
            std::llround(maximum_prediction_extrapolation_s_ * 1.0e9));
    if (maximum_prediction_extrapolation_ns <= 0) {
      throw std::invalid_argument(
          "prediction.maximum_extrapolation_s rounds to zero nanoseconds");
    }
    prediction_horizon_guard_ = std::make_unique<PredictionHorizonGuard>(
        maximum_prediction_extrapolation_ns);
    create_publishers();
    create_input_subscription();
    create_prediction_timer();
    RCLCPP_INFO(
        get_logger(),
        "Stage C ready: paper CVTR [x,y,v,course,yaw_rate], position-only "
        "updates, M/N=%zu/%zu/%zu, canonical reportability=%s, sensor-gap "
        "reset %.3f s; publication is "
        "measurement-driven with a separate non-mutating ROS-time prediction "
        "topic (%s at %.1f Hz, max %.3f s); primary UI selection=%s",
        tracker_config.management_window, tracker_config.confirmation_hits,
        tracker_config.elimination_hits,
        tracker_config.canonical_reportability_enabled ? "enabled"
                                                       : "disabled",
        maximum_measurement_gap_s_,
        prediction_enabled_ ? "enabled" : "disabled", prediction_rate_hz_,
        maximum_prediction_extrapolation_s_,
        primary_selection_mode_.c_str());
  }

private:
  CvtrTrackerConfig load_parameters() {
    input_topic_ = declare_parameter<std::string>(
        "input.detections_topic", "/lidar_detection/vehicle_detections");
    map_frame_ = declare_parameter<std::string>("frames.map", "map");

    tracked_vehicles_topic_ = declare_parameter<std::string>(
        "outputs.tracked_vehicles_topic", "/lidar_detection/tracked_vehicles");
    all_tracks_topic_ = declare_parameter<std::string>(
        "outputs.all_tracks_topic", "/lidar_detection/tracked_vehicles_all");
    poses_topic_ = declare_parameter<std::string>(
        "outputs.poses_topic", "/lidar_detection/tracked_vehicle_poses");
    markers_topic_ = declare_parameter<std::string>(
        "outputs.markers_topic", "/lidar_detection/tracked_vehicle_markers");
    low_latency_tracks_topic_ = declare_parameter<std::string>(
        "outputs.low_latency_tracks_topic",
        "/lidar_detection/tracked_vehicles_low_latency");
    low_latency_markers_topic_ = declare_parameter<std::string>(
        "outputs.low_latency_markers_topic",
        "/lidar_detection/tracked_vehicle_low_latency_markers");
    ui_selected_tracks_topic_ = declare_parameter<std::string>(
        "outputs.ui_selected_tracks_topic",
        "/lidar_detection/tracked_vehicles_ui_selected");
    ui_selected_markers_topic_ = declare_parameter<std::string>(
        "outputs.ui_selected_markers_topic",
        "/lidar_detection/tracked_vehicle_ui_selected_markers");
    primary_odometry_topic_ = declare_parameter<std::string>(
        "outputs.primary_odometry_topic",
        "/lidar_detection/primary_track_odometry");
    primary_speed_topic_ = declare_parameter<std::string>(
        "outputs.primary_speed_topic",
        "/lidar_detection/primary_track_speed_mps");
    primary_available_topic_ = declare_parameter<std::string>(
        "outputs.primary_available_topic",
        "/lidar_detection/primary_track_available");
    diagnostics_topic_ = declare_parameter<std::string>(
        "outputs.diagnostics_topic",
        "/lidar_detection/target_tracking_diagnostics");
    latency_topic_ = declare_parameter<std::string>(
        "outputs.latency_topic", "/lidar_detection/target_tracking_latency_ms");
    prediction_topic_ = declare_parameter<std::string>(
        "outputs.prediction_topic",
        "/lidar_detection/tracked_vehicles_prediction");

    maximum_measurement_gap_s_ =
        declare_parameter<double>("timing.maximum_measurement_gap_s", 0.5);
    cluster_mean_measurement_time_enabled_ = declare_parameter<bool>(
        "timing.cluster_mean_measurement_time.enabled", false);
    maximum_absolute_cluster_mean_offset_s_ = declare_parameter<double>(
        "timing.cluster_mean_measurement_time.maximum_absolute_offset_s",
        0.12);
    prediction_enabled_ = declare_parameter<bool>("prediction.enabled", true);
    prediction_rate_hz_ = declare_parameter<double>("prediction.rate_hz", 20.0);
    maximum_prediction_extrapolation_s_ =
        declare_parameter<double>("prediction.maximum_extrapolation_s", 0.5);
    primary_selection_mode_ = declare_parameter<std::string>(
        "selection.primary_mode", "disabled");
    primary_speed_hysteresis_mps_ = declare_parameter<double>(
        "selection.primary_speed_hysteresis_mps", 0.5);
    ui_targets_enabled_ =
        declare_parameter<bool>("selection.ui_targets_enabled", true);
    const auto ui_targets_maximum_tracks = declare_parameter<std::int64_t>(
        "selection.ui_targets_maximum_tracks", 2);
    if (ui_targets_maximum_tracks <= 0 || ui_targets_maximum_tracks > 2) {
      throw std::invalid_argument(
          "selection.ui_targets_maximum_tracks must be in [1,2]");
    }
    ui_targets_maximum_tracks_ =
        static_cast<std::size_t>(ui_targets_maximum_tracks);
    ui_targets_hold_s_ =
        declare_parameter<double>("selection.ui_targets_hold_s", 0.30);
    ui_targets_minimum_incumbent_frames_ =
        positive_size(declare_parameter<std::int64_t>(
                          "selection.ui_targets_minimum_incumbent_frames", 5),
                      "selection.ui_targets_minimum_incumbent_frames");
    ui_targets_challenger_frames_ =
        positive_size(declare_parameter<std::int64_t>(
                          "selection.ui_targets_challenger_frames", 2),
                      "selection.ui_targets_challenger_frames");
    ui_targets_challenger_score_margin_ = declare_parameter<double>(
        "selection.ui_targets_challenger_score_margin", 0.30);
    const auto ui_targets_maximum_misses = declare_parameter<std::int64_t>(
        "selection.ui_targets_maximum_misses", 2);
    if (ui_targets_maximum_misses < 0) {
      throw std::invalid_argument(
          "selection.ui_targets_maximum_misses must be nonnegative");
    }
    ui_targets_maximum_misses_ =
        static_cast<std::size_t>(ui_targets_maximum_misses);
    position_ring_radius_m_ =
        declare_parameter<double>("visualization.position_ring_radius_m", 1.0);
    velocity_horizon_s_ =
        declare_parameter<double>("visualization.velocity_horizon_s", 0.5);
    maximum_arrow_length_m_ =
        declare_parameter<double>("visualization.maximum_arrow_length_m", 20.0);
    marker_line_width_m_ =
        declare_parameter<double>("visualization.line_width_m", 0.12);
    marker_text_height_m_ =
        declare_parameter<double>("visualization.text_height_m", 0.8);
    marker_lifetime_s_ =
        declare_parameter<double>("visualization.marker_lifetime_s", 0.25);

    const std::array<double, 9U> finite_positive{
        maximum_measurement_gap_s_, position_ring_radius_m_,
        velocity_horizon_s_,        maximum_arrow_length_m_,
        marker_line_width_m_,       marker_text_height_m_,
        prediction_rate_hz_,        maximum_prediction_extrapolation_s_,
        marker_lifetime_s_};
    if (!std::all_of(
            finite_positive.begin(), finite_positive.end(),
            [](double value) { return std::isfinite(value) && value > 0.0; })) {
      throw std::invalid_argument(
          "Stage C timing and visualization dimensions must be finite and "
          "positive");
    }
    if (!std::isfinite(primary_speed_hysteresis_mps_) ||
        primary_speed_hysteresis_mps_ < 0.0) {
      throw std::invalid_argument(
          "selection.primary_speed_hysteresis_mps must be finite and "
          "nonnegative");
    }
    if (!std::isfinite(maximum_absolute_cluster_mean_offset_s_) ||
        maximum_absolute_cluster_mean_offset_s_ <= 0.0) {
      throw std::invalid_argument(
          "timing.cluster_mean_measurement_time.maximum_absolute_offset_s "
          "must be finite and positive");
    }
    if (primary_selection_mode_ != "disabled" &&
        primary_selection_mode_ != "fastest_ui_only") {
      throw std::invalid_argument(
          "selection.primary_mode must be disabled or fastest_ui_only");
    }
    if (!std::isfinite(ui_targets_hold_s_) || ui_targets_hold_s_ < 0.0) {
      throw std::invalid_argument(
          "selection.ui_targets_hold_s must be finite and nonnegative");
    }
    if (!std::isfinite(ui_targets_challenger_score_margin_) ||
        ui_targets_challenger_score_margin_ < 0.0) {
      throw std::invalid_argument(
          "selection.ui_targets_challenger_score_margin must be finite and "
          "nonnegative");
    }
    if (input_topic_.empty() || map_frame_.empty()) {
      throw std::invalid_argument(
          "Stage C input topic and map frame must not be empty");
    }
    if (ui_targets_enabled_ &&
        (ui_selected_tracks_topic_.empty() ||
         ui_selected_markers_topic_.empty())) {
      throw std::invalid_argument(
          "enabled UI-selected output topics must not be empty");
    }

    CvtrTrackerConfig config;
    config.process_noise_diagonal = parameter_array(
        *this, "tracker.process_noise_diagonal", config.process_noise_diagonal);
    config.process_noise_reference_period_s =
        declare_parameter<double>("tracker.process_noise_reference_period_s",
                                  config.process_noise_reference_period_s);
    config.measurement_noise_diagonal =
        parameter_array(*this, "tracker.measurement_noise_diagonal",
                        config.measurement_noise_diagonal);
    config.point_count_measurement_noise_enabled = declare_parameter<bool>(
        "tracker.point_count_measurement_noise.enabled",
        config.point_count_measurement_noise_enabled);
    config.point_count_reference_count =
        positive_size(declare_parameter<std::int64_t>(
                          "tracker.point_count_measurement_noise.reference_count",
                          static_cast<std::int64_t>(
                              config.point_count_reference_count)),
                      "tracker.point_count_measurement_noise.reference_count");
    config.point_count_minimum_noise_scale = declare_parameter<double>(
        "tracker.point_count_measurement_noise.minimum_scale",
        config.point_count_minimum_noise_scale);
    config.point_count_maximum_noise_scale = declare_parameter<double>(
        "tracker.point_count_measurement_noise.maximum_scale",
        config.point_count_maximum_noise_scale);
    config.mahalanobis_gate_squared = declare_parameter<double>(
        "tracker.mahalanobis_gate_squared", config.mahalanobis_gate_squared);
    config.gaussian_likelihood_association_cost_enabled =
        declare_parameter<bool>(
            "tracker.association_cost.gaussian_likelihood_enabled",
            config.gaussian_likelihood_association_cost_enabled);
    config.association_covariance_log_determinant_weight =
        declare_parameter<double>(
            "tracker.association_cost.covariance_log_determinant_weight",
            config.association_covariance_log_determinant_weight);
    config.association_miss_cost_per_iteration =
        declare_parameter<double>(
            "tracker.association_cost.miss_cost_per_iteration",
            config.association_miss_cost_per_iteration);
    config.management_window =
        positive_size(declare_parameter<std::int64_t>(
                          "tracker.management_window",
                          static_cast<std::int64_t>(config.management_window)),
                      "tracker.management_window");
    config.confirmation_hits =
        positive_size(declare_parameter<std::int64_t>(
                          "tracker.confirmation_hits",
                          static_cast<std::int64_t>(config.confirmation_hits)),
                      "tracker.confirmation_hits");
    config.elimination_hits =
        positive_size(declare_parameter<std::int64_t>(
                          "tracker.elimination_hits",
                          static_cast<std::int64_t>(config.elimination_hits)),
                      "tracker.elimination_hits");
    config.canonical_reportability_enabled = declare_parameter<bool>(
        "tracker.canonical_reportability.enabled",
        config.canonical_reportability_enabled);
    config.canonical_reportability_history_frames =
        positive_size(
            declare_parameter<std::int64_t>(
                          "tracker.canonical_reportability.history_frames",
                static_cast<std::int64_t>(
                    config.canonical_reportability_history_frames)),
                      "tracker.canonical_reportability.history_frames");
    config.canonical_reportability_motion_minimum_point_count =
        positive_size(
            declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.motion.minimum_point_count",
                static_cast<std::int64_t>(
                    config
                        .canonical_reportability_motion_minimum_point_count)),
        "tracker.canonical_reportability.motion.minimum_point_count");
    config.canonical_reportability_motion_minimum_samples =
        positive_size(
            declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.motion.minimum_samples",
                static_cast<std::int64_t>(
                    config
                        .canonical_reportability_motion_minimum_samples)),
        "tracker.canonical_reportability.motion.minimum_samples");
    config.canonical_reportability_motion_minimum_span_s =
        declare_parameter<double>(
            "tracker.canonical_reportability.motion.minimum_span_s",
            config.canonical_reportability_motion_minimum_span_s);
    config.canonical_reportability_motion_maximum_sample_gap_s =
        declare_parameter<double>(
            "tracker.canonical_reportability.motion.maximum_sample_gap_s",
            config.canonical_reportability_motion_maximum_sample_gap_s);
    config.canonical_reportability_motion_minimum_speed_mps =
        declare_parameter<double>(
            "tracker.canonical_reportability.motion.minimum_speed_mps",
            config.canonical_reportability_motion_minimum_speed_mps);
    config.canonical_reportability_motion_maximum_model_residual_m =
        declare_parameter<double>(
            "tracker.canonical_reportability.motion.maximum_model_residual_m",
            config.canonical_reportability_motion_maximum_model_residual_m);
    config
        .canonical_reportability_motion_required_consecutive_fits = positive_size(
        declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.motion.required_consecutive_fits",
            static_cast<std::int64_t>(
                config
                    .canonical_reportability_motion_required_consecutive_fits)),
        "tracker.canonical_reportability.motion.required_consecutive_fits");
    config.canonical_reportability_strong_geometry_enabled =
        declare_parameter<bool>(
            "tracker.canonical_reportability.strong_geometry.enabled",
            config.canonical_reportability_strong_geometry_enabled);
    config
        .canonical_reportability_strong_geometry_required_hits = positive_size(
        declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.strong_geometry.required_hits",
            static_cast<std::int64_t>(
                config.canonical_reportability_strong_geometry_required_hits)),
        "tracker.canonical_reportability.strong_geometry.required_hits");
    config
        .canonical_reportability_strong_geometry_minimum_point_count = positive_size(
        declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.strong_geometry.minimum_point_count",
            static_cast<std::int64_t>(
                config
                    .canonical_reportability_strong_geometry_minimum_point_count)),
        "tracker.canonical_reportability.strong_geometry.minimum_point_count");
    config.canonical_reportability_strong_geometry_minimum_observed_area_m2 =
        declare_parameter<double>(
            "tracker.canonical_reportability.strong_geometry.minimum_observed_area_m2",
            config
                .canonical_reportability_strong_geometry_minimum_observed_area_m2);
    config.canonical_reportability_strong_geometry_minimum_observed_span_m =
        declare_parameter<double>(
            "tracker.canonical_reportability.strong_geometry.minimum_observed_span_m",
            config
                .canonical_reportability_strong_geometry_minimum_observed_span_m);
    config.canonical_reportability_maximum_coasting_misses = nonnegative_size(
        declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.maximum_coasting_misses",
            static_cast<std::int64_t>(
                config.canonical_reportability_maximum_coasting_misses)),
        "tracker.canonical_reportability.maximum_coasting_misses");
    config.canonical_reportability_mature_coasting_enabled =
        declare_parameter<bool>(
            "tracker.canonical_reportability.mature_coasting.enabled",
            config.canonical_reportability_mature_coasting_enabled);
    config.canonical_reportability_mature_minimum_total_hits = positive_size(
        declare_parameter<std::int64_t>(
            "tracker.canonical_reportability.mature_coasting."
            "minimum_total_hits",
            static_cast<std::int64_t>(
                config
                    .canonical_reportability_mature_minimum_total_hits)),
        "tracker.canonical_reportability.mature_coasting.minimum_total_hits");
    config.canonical_reportability_mature_maximum_coasting_misses =
        nonnegative_size(
            declare_parameter<std::int64_t>(
                "tracker.canonical_reportability.mature_coasting."
                "maximum_misses",
                static_cast<std::int64_t>(
                    config
                        .canonical_reportability_mature_maximum_coasting_misses)),
            "tracker.canonical_reportability.mature_coasting.maximum_misses");
    config.canonical_conflict_suppression_enabled = declare_parameter<bool>(
        "tracker.canonical_conflict_suppression.enabled",
        config.canonical_conflict_suppression_enabled);
    config.canonical_conflict_maximum_center_distance_m =
        declare_parameter<double>(
            "tracker.canonical_conflict_suppression.maximum_center_distance_m",
            config.canonical_conflict_maximum_center_distance_m);
    config.canonical_conflict_maximum_lateral_separation_m =
        declare_parameter<double>(
            "tracker.canonical_conflict_suppression.maximum_lateral_separation_m",
            config.canonical_conflict_maximum_lateral_separation_m);
    config.canonical_conflict_minimum_speed_mps =
        declare_parameter<double>(
            "tracker.canonical_conflict_suppression.minimum_speed_mps",
            config.canonical_conflict_minimum_speed_mps);
    config.canonical_conflict_maximum_speed_difference_mps =
        declare_parameter<double>(
            "tracker.canonical_conflict_suppression.maximum_speed_difference_mps",
            config.canonical_conflict_maximum_speed_difference_mps);
    config.canonical_conflict_maximum_course_difference_rad =
        declare_parameter<double>(
            "tracker.canonical_conflict_suppression.maximum_course_difference_rad",
            config.canonical_conflict_maximum_course_difference_rad);
    config.canonical_conflict_minimum_age_difference_iterations =
        positive_size(
            declare_parameter<std::int64_t>(
                "tracker.canonical_conflict_suppression.minimum_age_difference_iterations",
                static_cast<std::int64_t>(
                    config
                        .canonical_conflict_minimum_age_difference_iterations)),
            "tracker.canonical_conflict_suppression.minimum_age_difference_iterations");
    config.initial_covariance_diagonal =
        parameter_array(*this, "tracker.initial_covariance_diagonal",
                        config.initial_covariance_diagonal);
    config.initial_speed_mps = declare_parameter<double>(
        "tracker.initial_speed_mps", config.initial_speed_mps);
    config.initial_course_rad = declare_parameter<double>(
        "tracker.initial_course_rad", config.initial_course_rad);
    config.initial_yaw_rate_radps = declare_parameter<double>(
        "tracker.initial_yaw_rate_radps", config.initial_yaw_rate_radps);
    config.turn_rate_epsilon_radps = declare_parameter<double>(
        "tracker.turn_rate_epsilon_radps", config.turn_rate_epsilon_radps);
    config.bootstrap_minimum_samples =
        positive_size(declare_parameter<std::int64_t>(
                          "tracker.bootstrap_minimum_samples",
                          static_cast<std::int64_t>(
                              config.bootstrap_minimum_samples)),
                      "tracker.bootstrap_minimum_samples");
    config.bootstrap_maximum_samples =
        positive_size(declare_parameter<std::int64_t>(
                          "tracker.bootstrap_maximum_samples",
                          static_cast<std::int64_t>(
                              config.bootstrap_maximum_samples)),
                      "tracker.bootstrap_maximum_samples");
    config.bootstrap_minimum_span_s = declare_parameter<double>(
        "tracker.bootstrap_minimum_span_s",
        config.bootstrap_minimum_span_s);
    config.bootstrap_maximum_sample_age_s = declare_parameter<double>(
        "tracker.bootstrap_maximum_sample_age_s",
        config.bootstrap_maximum_sample_age_s);
    config.bootstrap_maximum_sample_gap_s = declare_parameter<double>(
        "tracker.bootstrap_maximum_sample_gap_s",
        config.bootstrap_maximum_sample_gap_s);
    config.bootstrap_minimum_dt_s = declare_parameter<double>(
        "tracker.bootstrap_minimum_dt_s", config.bootstrap_minimum_dt_s);
    config.bootstrap_maximum_model_residual_m = declare_parameter<double>(
        "tracker.bootstrap_maximum_model_residual_m",
        config.bootstrap_maximum_model_residual_m);
    config.bootstrap_maximum_speed_mps = declare_parameter<double>(
        "tracker.bootstrap_maximum_speed_mps",
        config.bootstrap_maximum_speed_mps);
    config.provisional_association_enabled = declare_parameter<bool>(
        "tracker.provisional_association.enabled",
        config.provisional_association_enabled);
    config.provisional_association_minimum_samples =
        positive_size(
            declare_parameter<std::int64_t>(
                "tracker.provisional_association.minimum_samples",
                static_cast<std::int64_t>(
                    config.provisional_association_minimum_samples)),
            "tracker.provisional_association.minimum_samples");
    config.provisional_association_minimum_span_s = declare_parameter<double>(
        "tracker.provisional_association.minimum_span_s",
        config.provisional_association_minimum_span_s);
    config.provisional_association_maximum_sample_gap_s =
        declare_parameter<double>(
            "tracker.provisional_association.maximum_sample_gap_s",
            config.provisional_association_maximum_sample_gap_s);
    config.provisional_association_minimum_speed_mps =
        declare_parameter<double>(
            "tracker.provisional_association.minimum_speed_mps",
            config.provisional_association_minimum_speed_mps);
    config.provisional_association_maximum_model_residual_m =
        declare_parameter<double>(
            "tracker.provisional_association.maximum_model_residual_m",
            config.provisional_association_maximum_model_residual_m);
    config.provisional_association_required_consecutive_fits =
        positive_size(
            declare_parameter<std::int64_t>(
                "tracker.provisional_association.required_consecutive_fits",
                static_cast<std::int64_t>(
                    config
                        .provisional_association_required_consecutive_fits)),
            "tracker.provisional_association.required_consecutive_fits");
    config.provisional_association_strong_geometry_minimum_point_count =
        positive_size(
            declare_parameter<std::int64_t>(
                "tracker.provisional_association.strong_geometry.minimum_point_count",
                static_cast<std::int64_t>(
                    config
                        .provisional_association_strong_geometry_minimum_point_count)),
            "tracker.provisional_association.strong_geometry.minimum_point_count");
    config.provisional_association_strong_geometry_minimum_observed_area_m2 =
        declare_parameter<double>(
            "tracker.provisional_association.strong_geometry.minimum_observed_area_m2",
            config
                .provisional_association_strong_geometry_minimum_observed_area_m2);
    config.provisional_association_strong_geometry_minimum_observed_span_m =
        declare_parameter<double>(
            "tracker.provisional_association.strong_geometry.minimum_observed_span_m",
            config
                .provisional_association_strong_geometry_minimum_observed_span_m);
    return config;
  }

  MeasurementTimingFrameStats apply_measurement_timing(
      const sensor_msgs::msg::PointCloud2 &cloud,
      std::vector<CvtrMeasurement> &measurements) const {
    const auto timing = adapter_.adapt_measurement_timing(cloud);
    if (timing.size() != measurements.size()) {
      throw std::invalid_argument(
          "Stage B measurement timing count differs from position count");
    }

    MeasurementTimingFrameStats stats;
    stats.offsets = timing.size();
    for (std::size_t index = 0U; index < timing.size(); ++index) {
      if (timing[index].source_index != measurements[index].source_index) {
        throw std::invalid_argument(
            "Stage B measurement timing source order differs from position "
            "order");
      }
      const double raw_offset_s = timing[index].measurement_time_offset_s;
      if (std::abs(raw_offset_s) >
          maximum_absolute_cluster_mean_offset_s_) {
        throw std::invalid_argument(
            "Stage B cluster mean measurement-time offset exceeds the "
            "configured scan bound");
      }
      stats.raw_minimum_s = std::min(stats.raw_minimum_s, raw_offset_s);
      stats.raw_maximum_s = std::max(stats.raw_maximum_s, raw_offset_s);
    }

    for (std::size_t index = 0U; index < timing.size(); ++index) {
      const double raw_offset_s = timing[index].measurement_time_offset_s;
      double applied_offset_s = 0.0;
      if (cluster_mean_measurement_time_enabled_) {
        if (raw_offset_s < 0.0) {
          applied_offset_s = raw_offset_s;
          ++stats.past_applied;
        } else if (raw_offset_s > 0.0) {
          if (raw_offset_s > kMeasurementTimeBoundaryToleranceS) {
            throw std::invalid_argument(
                "Stage B measurement time is later than the scan-end "
                "reference");
          }
          // Float32 wire conversion may retain a sub-nanosecond positive
          // boundary artifact. Clamp only that explicit tolerance; a real
          // future measurement fails closed above.
          ++stats.future_clamped;
        }
      }
      measurements[index].time_offset_s = applied_offset_s;
      stats.applied_minimum_s =
          std::min(stats.applied_minimum_s, applied_offset_s);
      stats.applied_maximum_s =
          std::max(stats.applied_maximum_s, applied_offset_s);
    }
    return stats;
  }

  void create_publishers() {
    tracked_vehicles_publisher_ =
        create_publisher<sensor_msgs::msg::PointCloud2>(
            tracked_vehicles_topic_, rclcpp::QoS(10U).reliable());
    all_tracks_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        all_tracks_topic_, rclcpp::QoS(10U).reliable());
    poses_publisher_ = create_publisher<geometry_msgs::msg::PoseArray>(
        poses_topic_, rclcpp::QoS(10U).reliable());
    markers_publisher_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        markers_topic_, rclcpp::QoS(2U).reliable());
    low_latency_tracks_publisher_ =
        create_publisher<sensor_msgs::msg::PointCloud2>(
            low_latency_tracks_topic_, rclcpp::QoS(10U).reliable());
    low_latency_markers_publisher_ =
        create_publisher<visualization_msgs::msg::MarkerArray>(
            low_latency_markers_topic_, rclcpp::QoS(2U).reliable());
    if (ui_targets_enabled_) {
      ui_selected_tracks_publisher_ =
          create_publisher<sensor_msgs::msg::PointCloud2>(
              ui_selected_tracks_topic_, rclcpp::QoS(10U).reliable());
      ui_selected_markers_publisher_ =
          create_publisher<visualization_msgs::msg::MarkerArray>(
              ui_selected_markers_topic_, rclcpp::QoS(2U).reliable());
    }
    primary_odometry_publisher_ = create_publisher<nav_msgs::msg::Odometry>(
        primary_odometry_topic_, rclcpp::QoS(10U).reliable());
    primary_speed_publisher_ = create_publisher<std_msgs::msg::Float64>(
        primary_speed_topic_, rclcpp::QoS(20U).reliable());
    primary_available_publisher_ = create_publisher<std_msgs::msg::Bool>(
        primary_available_topic_, rclcpp::QoS(20U).reliable());
    diagnostics_publisher_ =
        create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            diagnostics_topic_, rclcpp::QoS(20U).reliable());
    latency_publisher_ = create_publisher<std_msgs::msg::Float64>(
        latency_topic_, rclcpp::QoS(20U).reliable());
    prediction_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        prediction_topic_, rclcpp::QoS(10U).reliable());
  }

  void create_input_subscription() {
    detection_subscription_ =
        create_subscription<sensor_msgs::msg::PointCloud2>(
            input_topic_, rclcpp::QoS(10U).reliable(),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) {
              receive_detections(*cloud);
            });
  }

  void create_prediction_timer() {
    if (!prediction_enabled_) {
      return;
    }
    const auto period_ns =
        static_cast<std::int64_t>(std::llround(1.0e9 / prediction_rate_hz_));
    if (period_ns <= 0) {
      throw std::invalid_argument(
          "prediction.rate_hz produces a nonpositive timer period");
    }
    // Node::create_timer uses this node's ROS clock. With use_sim_time=true,
    // prediction pauses and seeks with the rosbag /clock instead of advancing
    // on processing completion or wall time.
    prediction_timer_ = create_timer(std::chrono::nanoseconds(period_ns),
                                     [this]() { publish_prediction(); });
  }

  void publish_prediction() {
    ++prediction_timer_ticks_;
    const auto filter_stamp_ns = tracker_->stamp_nanoseconds();
    const auto measurement_stamp_ns =
        sensor_time_guard_->last_stamp_nanoseconds();
    if (!filter_stamp_ns.has_value() ||
        !measurement_stamp_ns.has_value()) {
      ++prediction_skipped_no_state_;
      return;
    }

    const auto now_ns = now().nanoseconds();
    const auto decision =
        prediction_horizon_guard_->decide(now_ns, *measurement_stamp_ns);
    if (decision.action ==
        PredictionHorizonAction::kClockBeforeMeasurement) {
      ++prediction_skipped_clock_before_state_;
      return;
    }
    if (decision.action == PredictionHorizonAction::kSkipExpired) {
      ++prediction_skipped_expired_;
      return;
    }
    if (decision.action ==
        PredictionHorizonAction::kPublishExpirationClear) {
      std_msgs::msg::Header clear_header;
      clear_header.stamp = rclcpp::Time(decision.publication_stamp_ns,
                                        get_clock()->get_clock_type());
      clear_header.frame_id = map_frame_;
      prediction_publisher_->publish(
          make_track_cloud(clear_header, std::vector<CvtrTrackEstimate>{}));
      std_msgs::msg::Bool available;
      available.data = false;
      primary_available_publisher_->publish(available);
      primary_track_id_.reset();
      last_prediction_stamp_ns_ = decision.publication_stamp_ns;
      last_prediction_track_count_ = 0U;
      ++prediction_expiration_clear_frames_;
      ++prediction_output_frames_;
      return;
    }
    const auto prediction_stamp_ns = decision.publication_stamp_ns;

    // Prediction clones each track. It cannot update posterior state,
    // association history, hit counters, or the M/N lifecycle.
    const auto predictions =
        tracker_->predicted_estimates_nanoseconds(
            prediction_stamp_ns, true);
    std_msgs::msg::Header header;
    header.stamp =
        rclcpp::Time(prediction_stamp_ns, get_clock()->get_clock_type());
    header.frame_id = map_frame_;
    prediction_publisher_->publish(make_track_cloud(header, predictions));
    ++prediction_output_frames_;
    last_prediction_stamp_ns_ = prediction_stamp_ns;
    last_prediction_track_count_ = predictions.size();
  }

  void receive_detections(const sensor_msgs::msg::PointCloud2 &cloud) {
    const auto processing_start = Clock::now();
    ++counters_.input_frames;

    CvtrStepStats step_stats;
    std::vector<CvtrTrackEstimate> all_tracks;
    std::vector<CvtrTrackEstimate> confirmed_tracks;
    std::uint8_t diagnostic_level = DiagnosticStatus::OK;
    std::string outcome = "OK";
    std::string reset_reason = "none";
    std::optional<double> measurement_stamp_s;
    MeasurementTimingFrameStats measurement_timing;

    try {
      auto measurements = adapter_.adapt(cloud);
      measurement_timing = apply_measurement_timing(cloud, measurements);
      const auto measurement_stamp_ns =
          VehicleDetectionMeasurementAdapter::stamp_nanoseconds(cloud);
      measurement_stamp_s =
          VehicleDetectionMeasurementAdapter::stamp_seconds(cloud);
      const auto epoch_transaction =
          sensor_time_guard_->preview(measurement_stamp_ns);
      const auto &epoch_update = epoch_transaction.update();

      // A backward jump or configured gap must begin with an empty tracker,
      // but the live epoch state cannot be destroyed until the proposed frame
      // has passed every fallible tracker check. Step a fresh candidate and
      // install it only after success.
      if (epoch_update.reset_required) {
        auto next_tracker =
            std::make_unique<CvtrTracker>(tracker_->config());
        step_stats =
            next_tracker->step_nanoseconds(measurement_stamp_ns, measurements);
        (void)sensor_time_guard_->commit(epoch_transaction);
        tracker_ = std::move(next_tracker);
        reset_epoch_dependent_state();
        diagnostic_level = DiagnosticStatus::WARN;
        if (epoch_update.observation == SensorTimeObservation::kBackwardJump) {
          ++counters_.backward_time_resets;
          reset_reason = "backward_sensor_stamp";
          outcome = "tracker reset after backward sensor timestamp";
        } else {
          ++counters_.large_gap_resets;
          reset_reason = "measurement_gap";
          outcome = "tracker reset after configured sensor-time gap";
        }
      } else {
        // Empty Stage B frames are deliberately stepped: they are misses in
        // the paper's M/N lifecycle, rather than invisible transport gaps.
        // Commit the sensor timestamp only after tracker validation and state
        // transition both succeed.
        step_stats =
            tracker_->step_nanoseconds(measurement_stamp_ns, measurements);
        (void)sensor_time_guard_->commit(epoch_transaction);
      }

      all_tracks = tracker_->estimates(false);
      confirmed_tracks = tracker_->estimates(true);
      ++counters_.valid_frames;
      counters_.input_measurements += measurements.size();
      counters_.associations += step_stats.associations;
      counters_.noncompetitive_association_pairs +=
          step_stats.noncompetitive_association_pairs;
      counters_.provisional_association_tracks +=
          step_stats.provisional_association_tracks;
      counters_.provisional_association_pairs +=
          step_stats.provisional_association_pairs;
      counters_.provisional_associations +=
          step_stats.provisional_associations;
      counters_.released_associated_measurements +=
          step_stats.released_associated_measurements;
      counters_.tracks_created += step_stats.created_tracks;
      counters_.tracks_deleted += step_stats.deleted_tracks;
      counters_.measurement_time_offsets += measurement_timing.offsets;
      counters_.measurement_time_past_applied +=
          measurement_timing.past_applied;
      counters_.measurement_time_future_clamped +=
          measurement_timing.future_clamped;
    } catch (const std::invalid_argument &error) {
      ++counters_.adapter_errors;
      diagnostic_level = DiagnosticStatus::ERROR;
      outcome = error.what();
      RCLCPP_ERROR(get_logger(), "Stage C input rejected: %s", error.what());
    } catch (const std::exception &error) {
      ++counters_.processing_errors;
      reset_filter_state();
      (void)sensor_time_guard_->force_new_epoch();
      diagnostic_level = DiagnosticStatus::ERROR;
      outcome = error.what();
      reset_reason = "processing_failure";
      RCLCPP_ERROR(get_logger(), "Stage C frame failed: %s", error.what());
    }

    const auto reportable_internal_tracks = static_cast<std::size_t>(
        std::count_if(all_tracks.begin(), all_tracks.end(),
                      [](const CvtrTrackEstimate &track) {
                        return track.lifecycle ==
                                   TrackLifecycle::kConfirmed &&
                               track.reportable;
                      }));
    const auto canonical_eligible_internal_tracks =
        static_cast<std::size_t>(std::count_if(
            all_tracks.begin(), all_tracks.end(),
            [](const CvtrTrackEstimate &track) {
              return track.lifecycle == TrackLifecycle::kConfirmed &&
                     track.canonical_publication_eligible;
            }));
    const auto coasting_hidden_tracks = static_cast<std::size_t>(
        std::count_if(all_tracks.begin(), all_tracks.end(),
                      [](const CvtrTrackEstimate &track) {
                        return track.lifecycle ==
                                   TrackLifecycle::kConfirmed &&
                               track.reportable &&
                               !track.canonical_publication_eligible;
                      }));
    const auto conflict_suppressed_tracks =
        canonical_eligible_internal_tracks >= confirmed_tracks.size()
            ? canonical_eligible_internal_tracks - confirmed_tracks.size()
            : 0U;
    counters_.canonical_coasting_hidden_tracks += coasting_hidden_tracks;
    counters_.canonical_conflict_suppressed_tracks +=
        conflict_suppressed_tracks;

    const auto primary_index = select_primary(confirmed_tracks);
    publish_outputs(cloud.header, all_tracks, confirmed_tracks, primary_index);
    const auto low_latency_tracks = select_low_latency_tracks(confirmed_tracks);
    publish_low_latency_outputs(cloud.header, low_latency_tracks);
    ++counters_.output_frames;

    const double latency_ms = std::chrono::duration<double, std::milli>(
                                  Clock::now() - processing_start)
                                  .count();
    counters_.maximum_latency_ms =
        std::max(counters_.maximum_latency_ms, latency_ms);
    std_msgs::msg::Float64 latency;
    latency.data = latency_ms;
    latency_publisher_->publish(latency);

    StableUiTargetSelection ui_selection;
    try {
      ui_selection = publish_ui_selected_outputs(
          cloud, measurement_stamp_s, confirmed_tracks);
      ui_selection_replacements_ += ui_selection.replacements;
    } catch (const std::exception &error) {
      ++ui_selection_errors_;
      ui_target_selector_->reset();
      RCLCPP_ERROR(get_logger(), "UI target selection failed: %s",
                   error.what());
    }
    publish_diagnostics(cloud.header, diagnostic_level, outcome, reset_reason,
                        measurement_stamp_s, measurement_timing, step_stats,
                        reportable_internal_tracks,
                        canonical_eligible_internal_tracks,
                        coasting_hidden_tracks, confirmed_tracks.size(),
                        low_latency_tracks.size(), primary_index, ui_selection,
                        latency_ms);
  }

  void reset_epoch_dependent_state() {
    primary_track_id_.reset();
    ui_target_selector_->reset();
    prediction_horizon_guard_->reset();
  }

  void reset_filter_state() {
    tracker_->reset();
    reset_epoch_dependent_state();
  }

  std::optional<std::size_t>
  select_primary(const std::vector<CvtrTrackEstimate> &tracks) {
    if (primary_selection_mode_ == "disabled" || tracks.empty()) {
      primary_track_id_.reset();
      return std::nullopt;
    }

    const auto better = [](const CvtrTrackEstimate &first,
                           const CvtrTrackEstimate &second) {
      if (first.speed_mps != second.speed_mps) {
        return first.speed_mps < second.speed_mps;
      }
      return first.id > second.id;
    };
    const auto best_iterator =
        std::max_element(tracks.begin(), tracks.end(), better);
    std::size_t selected =
        static_cast<std::size_t>(best_iterator - tracks.begin());

    if (primary_track_id_.has_value()) {
      const auto current = std::find_if(tracks.begin(), tracks.end(),
                                        [this](const CvtrTrackEstimate &track) {
                                          return track.id == *primary_track_id_;
                                        });
      if (current != tracks.end() &&
          current->speed_mps + primary_speed_hysteresis_mps_ >=
              best_iterator->speed_mps) {
        selected = static_cast<std::size_t>(current - tracks.begin());
      }
    }
    primary_track_id_ = tracks[selected].id;
    return selected;
  }

  static std::vector<CvtrTrackEstimate> select_low_latency_tracks(
      const std::vector<CvtrTrackEstimate> &all_tracks) {
    std::vector<CvtrTrackEstimate> fresh_tracks;
    fresh_tracks.reserve(all_tracks.size());
    std::copy_if(
        all_tracks.begin(), all_tracks.end(),
        std::back_inserter(fresh_tracks),
        [](const CvtrTrackEstimate &track) {
          return track.associated_this_iteration;
        });
    return fresh_tracks;
  }

  sensor_msgs::msg::PointCloud2
  make_track_cloud(const std_msgs::msg::Header &input_header,
                   const std::vector<CvtrTrackEstimate> &tracks) const {
    using sensor_msgs::msg::PointField;
    constexpr std::uint32_t kPointStep = 176U;
    if (tracks.size() >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) /
            kPointStep) {
      throw std::overflow_error("too many tracks for PointCloud2");
    }

    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header = input_header;
    cloud.header.frame_id = map_frame_;
    cloud.height = 1U;
    cloud.width = static_cast<std::uint32_t>(tracks.size());
    cloud.fields = {
        point_field("x", 0U, PointField::FLOAT32),
        point_field("y", 4U, PointField::FLOAT32),
        point_field("z", 8U, PointField::FLOAT32),
        // The pair (track_epoch, track_id) is the persistent composite ID.
        // CvtrTracker's local IDs intentionally restart at every filter reset.
        point_field("track_epoch", 12U, PointField::UINT32),
        point_field("track_id", 16U, PointField::UINT32),
        point_field("speed_mps", 20U, PointField::FLOAT32),
        point_field("course_rad", 24U, PointField::FLOAT32),
        point_field("yaw_rate_radps", 28U, PointField::FLOAT32),
        point_field("lifecycle", 32U, PointField::UINT32),
        point_field("age_iterations", 36U, PointField::UINT32),
        point_field("total_hits", 40U, PointField::UINT32),
        point_field("hits_in_window", 44U, PointField::UINT32),
        point_field("history_size", 48U, PointField::UINT32),
        point_field("consecutive_misses", 52U, PointField::UINT32),
        point_field("associated", 56U, PointField::UINT32),
        point_field("kinematics_initialized", 60U, PointField::UINT32),
        point_field("source_index", 64U, PointField::INT32),
        point_field("innovation_squared", 68U, PointField::FLOAT32),
        // Row-major covariance of [x,y,v,course,yaw_rate]. A single field
        // with count=25 keeps the exact matrix available for PSD audits.
        point_field("covariance", 72U, PointField::FLOAT32, 25U),
        point_field("position_covariance_trace", 172U, PointField::FLOAT32),
    };
    cloud.is_bigendian = false;
    cloud.point_step = kPointStep;
    cloud.row_step = cloud.point_step * cloud.width;
    cloud.data.resize(cloud.row_step);
    cloud.is_dense = true;

    for (std::size_t index = 0U; index < tracks.size(); ++index) {
      const auto &track = tracks[index];
      auto *point = cloud.data.data() + index * kPointStep;
      write_value(point, 0U, static_cast<float>(track.x));
      write_value(point, 4U, static_cast<float>(track.y));
      write_value(point, 8U, 0.0F);
      write_value(point, 12U, sensor_time_guard_->epoch());
      write_value(point, 16U, track.id);
      write_value(point, 20U, static_cast<float>(track.speed_mps));
      write_value(point, 24U, static_cast<float>(track.course_rad));
      write_value(point, 28U, static_cast<float>(track.yaw_rate_radps));
      write_value(point, 32U, static_cast<std::uint32_t>(track.lifecycle));
      write_value(point, 36U, bounded_uint32(track.age_iterations));
      write_value(point, 40U, bounded_uint32(track.total_hits));
      write_value(point, 44U, bounded_uint32(track.hits_in_window));
      write_value(point, 48U, bounded_uint32(track.history_size));
      write_value(point, 52U, bounded_uint32(track.consecutive_misses));
      write_value(point, 56U,
                  static_cast<std::uint32_t>(track.associated_this_iteration));
      write_value(point, 60U,
                  static_cast<std::uint32_t>(track.kinematics_initialized));
      write_value(point, 64U, track.source_index);
      write_value(point, 68U, static_cast<float>(track.innovation_squared));
      for (std::size_t covariance_index = 0U;
           covariance_index < track.covariance.size(); ++covariance_index) {
        write_value(
            point,
            72U + static_cast<std::uint32_t>(covariance_index * sizeof(float)),
            static_cast<float>(track.covariance[covariance_index]));
      }
      write_value(
          point, 172U,
          static_cast<float>(track.covariance[0U] + track.covariance[6U]));
    }
    return cloud;
  }

  geometry_msgs::msg::PoseArray
  make_poses(const std_msgs::msg::Header &input_header,
             const std::vector<CvtrTrackEstimate> &tracks) const {
    geometry_msgs::msg::PoseArray poses;
    poses.header = input_header;
    poses.header.frame_id = map_frame_;
    poses.poses.reserve(tracks.size());
    for (const auto &track : tracks) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = track.x;
      pose.position.y = track.y;
      pose.position.z = 0.0;
      // The paper state contains course, not measured vehicle body heading.
      pose.orientation = yaw_quaternion(track.course_rad);
      poses.poses.push_back(pose);
    }
    return poses;
  }

  visualization_msgs::msg::MarkerArray
  make_markers(const std_msgs::msg::Header &input_header,
               const std::vector<CvtrTrackEstimate> &tracks) const {
    visualization_msgs::msg::MarkerArray array;
    visualization_msgs::msg::Marker clear;
    clear.header = input_header;
    clear.header.frame_id = map_frame_;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    array.markers.push_back(clear);
    const auto marker_lifetime =
        static_cast<builtin_interfaces::msg::Duration>(
            rclcpp::Duration::from_seconds(marker_lifetime_s_));

    for (const auto &track : tracks) {
      const auto marker_id = static_cast<std::int32_t>(
          track.id %
          static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()));
      const double cosine = std::cos(track.course_rad);
      const double sine = std::sin(track.course_rad);

      // A position ring avoids presenting course as the vehicle body yaw.
      // Stage B already publishes its separately estimated planar body box.
      visualization_msgs::msg::Marker ring;
      ring.header = clear.header;
      ring.ns = "stage_c_position_ring";
      ring.id = marker_id;
      ring.type = visualization_msgs::msg::Marker::LINE_STRIP;
      ring.action = visualization_msgs::msg::Marker::ADD;
      ring.lifetime = marker_lifetime;
      ring.pose.orientation.w = 1.0;
      ring.scale.x = marker_line_width_m_;
      ring.color.r = 0.64F;
      ring.color.g = 0.20F;
      ring.color.b = 0.92F;
      ring.color.a = 1.0F;
      constexpr std::size_t kRingSegments = 32U;
      for (std::size_t segment = 0U; segment <= kRingSegments; ++segment) {
        const double angle = 2.0 * kPi * static_cast<double>(segment) /
                             static_cast<double>(kRingSegments);
        geometry_msgs::msg::Point point;
        point.x = track.x + position_ring_radius_m_ * std::cos(angle);
        point.y = track.y + position_ring_radius_m_ * std::sin(angle);
        point.z = 0.0;
        ring.points.push_back(point);
      }
      array.markers.push_back(std::move(ring));

      visualization_msgs::msg::Marker velocity;
      velocity.header = clear.header;
      velocity.ns = "stage_c_velocity";
      velocity.id = marker_id;
      velocity.type = visualization_msgs::msg::Marker::ARROW;
      velocity.action = visualization_msgs::msg::Marker::ADD;
      velocity.lifetime = marker_lifetime;
      velocity.pose.orientation.w = 1.0;
      velocity.scale.x = 0.18;
      velocity.scale.y = 0.38;
      velocity.scale.z = 0.45;
      velocity.color.r = 0.15F;
      velocity.color.g = 0.85F;
      velocity.color.b = 1.0F;
      velocity.color.a = 1.0F;
      const double arrow_length = std::min(
          track.speed_mps * velocity_horizon_s_, maximum_arrow_length_m_);
      geometry_msgs::msg::Point start;
      start.x = track.x;
      start.y = track.y;
      start.z = 0.08;
      geometry_msgs::msg::Point finish = start;
      finish.x += arrow_length * cosine;
      finish.y += arrow_length * sine;
      velocity.points.push_back(start);
      velocity.points.push_back(finish);
      array.markers.push_back(std::move(velocity));

      visualization_msgs::msg::Marker label;
      label.header = clear.header;
      label.ns = "stage_c_speed_label";
      label.id = marker_id;
      label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      label.action = visualization_msgs::msg::Marker::ADD;
      label.lifetime = marker_lifetime;
      label.pose.position.x = track.x;
      label.pose.position.y = track.y;
      label.pose.position.z = 0.6;
      label.pose.orientation.w = 1.0;
      label.scale.z = marker_text_height_m_;
      label.color.r = 1.0F;
      label.color.g = 1.0F;
      label.color.b = 1.0F;
      label.color.a = 1.0F;
      std::ostringstream text;
      text << "E" << sensor_time_guard_->epoch() << ":ID" << track.id << "  "
           << std::fixed << std::setprecision(1) << track.speed_mps << " m/s  "
           << track.speed_mps * 3.6 << " km/h";
      label.text = text.str();
      array.markers.push_back(std::move(label));
    }
    return array;
  }

  visualization_msgs::msg::MarkerArray make_low_latency_markers(
      const std_msgs::msg::Header &input_header,
      const std::vector<CvtrTrackEstimate> &tracks) const {
    visualization_msgs::msg::MarkerArray array;
    visualization_msgs::msg::Marker clear;
    clear.header = input_header;
    clear.header.frame_id = map_frame_;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    array.markers.push_back(clear);
    const auto marker_lifetime =
        static_cast<builtin_interfaces::msg::Duration>(
            rclcpp::Duration::from_seconds(marker_lifetime_s_));

    for (const auto &track : tracks) {
      const auto marker_id = static_cast<std::int32_t>(
          track.id %
          static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()));
      const bool confirmed =
          track.lifecycle == TrackLifecycle::kConfirmed;

      visualization_msgs::msg::Marker ring;
      ring.header = clear.header;
      ring.ns = "stage_c_low_latency_position_ring";
      ring.id = marker_id;
      ring.type = visualization_msgs::msg::Marker::LINE_STRIP;
      ring.action = visualization_msgs::msg::Marker::ADD;
      ring.lifetime = marker_lifetime;
      ring.pose.orientation.w = 1.0;
      ring.scale.x = marker_line_width_m_;
      ring.color.r = confirmed ? 0.64F : 1.0F;
      ring.color.g = confirmed ? 0.20F : 0.72F;
      ring.color.b = confirmed ? 0.92F : 0.10F;
      ring.color.a = 1.0F;
      constexpr std::size_t kRingSegments = 32U;
      for (std::size_t segment = 0U; segment <= kRingSegments; ++segment) {
        const double angle = 2.0 * kPi * static_cast<double>(segment) /
                             static_cast<double>(kRingSegments);
        geometry_msgs::msg::Point point;
        point.x = track.x + position_ring_radius_m_ * std::cos(angle);
        point.y = track.y + position_ring_radius_m_ * std::sin(angle);
        point.z = 0.0;
        ring.points.push_back(point);
      }
      array.markers.push_back(std::move(ring));

      // The tracker intentionally starts tentative tracks with placeholder
      // speed/course values. Do not visualize those values until the
      // truth-independent position-history bootstrap has initialized them.
      if (track.kinematics_initialized) {
        const double cosine = std::cos(track.course_rad);
        const double sine = std::sin(track.course_rad);
        visualization_msgs::msg::Marker velocity;
        velocity.header = clear.header;
        velocity.ns = "stage_c_low_latency_velocity";
        velocity.id = marker_id;
        velocity.type = visualization_msgs::msg::Marker::ARROW;
        velocity.action = visualization_msgs::msg::Marker::ADD;
        velocity.lifetime = marker_lifetime;
        velocity.pose.orientation.w = 1.0;
        velocity.scale.x = 0.18;
        velocity.scale.y = 0.38;
        velocity.scale.z = 0.45;
        velocity.color.r = 0.15F;
        velocity.color.g = 0.85F;
        velocity.color.b = 1.0F;
        velocity.color.a = 1.0F;
        const double arrow_length =
            std::min(track.speed_mps * velocity_horizon_s_,
                     maximum_arrow_length_m_);
        geometry_msgs::msg::Point start;
        start.x = track.x;
        start.y = track.y;
        start.z = 0.08;
        geometry_msgs::msg::Point finish = start;
        finish.x += arrow_length * cosine;
        finish.y += arrow_length * sine;
        velocity.points.push_back(start);
        velocity.points.push_back(finish);
        array.markers.push_back(std::move(velocity));
      }

      visualization_msgs::msg::Marker label;
      label.header = clear.header;
      label.ns = "stage_c_low_latency_state_label";
      label.id = marker_id;
      label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      label.action = visualization_msgs::msg::Marker::ADD;
      label.lifetime = marker_lifetime;
      label.pose.position.x = track.x;
      label.pose.position.y = track.y;
      label.pose.position.z = 0.6;
      label.pose.orientation.w = 1.0;
      label.scale.z = marker_text_height_m_;
      label.color.r = 1.0F;
      label.color.g = 1.0F;
      label.color.b = 1.0F;
      label.color.a = 1.0F;
      std::ostringstream text;
      if (!track.kinematics_initialized) {
        text << "TENTATIVE speed=pending";
      } else {
        text << (confirmed ? "CONFIRMED" : "TENTATIVE") << " E"
             << sensor_time_guard_->epoch() << ":ID" << track.id
             << " speed=" << std::fixed << std::setprecision(1)
             << track.speed_mps << " m/s course="
             << track.course_rad * 180.0 / kPi << " deg";
      }
      label.text = text.str();
      array.markers.push_back(std::move(label));
    }
    return array;
  }

  nav_msgs::msg::Odometry
  make_primary_odometry(const std_msgs::msg::Header &input_header,
                        const CvtrTrackEstimate &track) const {
    nav_msgs::msg::Odometry odometry;
    odometry.header = input_header;
    odometry.header.frame_id = map_frame_;
    odometry.child_frame_id = "lidar_detection_primary_track_e" +
                              std::to_string(sensor_time_guard_->epoch()) +
                              "_id" + std::to_string(track.id);
    odometry.pose.pose.position.x = track.x;
    odometry.pose.pose.position.y = track.y;
    odometry.pose.pose.position.z = 0.0;
    odometry.pose.pose.orientation = yaw_quaternion(track.course_rad);

    constexpr double kUnobservedVariance = 1.0e6;
    odometry.pose.covariance[0U] = track.covariance[0U];
    odometry.pose.covariance[1U] = track.covariance[1U];
    odometry.pose.covariance[5U] = track.covariance[3U];
    odometry.pose.covariance[6U] = track.covariance[5U];
    odometry.pose.covariance[7U] = track.covariance[6U];
    odometry.pose.covariance[11U] = track.covariance[8U];
    odometry.pose.covariance[14U] = kUnobservedVariance;
    odometry.pose.covariance[21U] = kUnobservedVariance;
    odometry.pose.covariance[28U] = kUnobservedVariance;
    odometry.pose.covariance[30U] = track.covariance[15U];
    odometry.pose.covariance[31U] = track.covariance[16U];
    odometry.pose.covariance[35U] = track.covariance[18U];

    // Twist is expressed in the course-aligned child frame: the paper's
    // nonnegative scalar speed is therefore linear.x.
    odometry.twist.twist.linear.x = track.speed_mps;
    odometry.twist.twist.angular.z = track.yaw_rate_radps;
    odometry.twist.covariance[0U] = track.covariance[12U];
    odometry.twist.covariance[5U] = track.covariance[14U];
    odometry.twist.covariance[7U] = kUnobservedVariance;
    odometry.twist.covariance[14U] = kUnobservedVariance;
    odometry.twist.covariance[21U] = kUnobservedVariance;
    odometry.twist.covariance[28U] = kUnobservedVariance;
    odometry.twist.covariance[30U] = track.covariance[22U];
    odometry.twist.covariance[35U] = track.covariance[24U];
    return odometry;
  }

  void publish_outputs(const std_msgs::msg::Header &header,
                       const std::vector<CvtrTrackEstimate> &all_tracks,
                       const std::vector<CvtrTrackEstimate> &confirmed_tracks,
                       std::optional<std::size_t> primary_index) {
    all_tracks_publisher_->publish(make_track_cloud(header, all_tracks));
    tracked_vehicles_publisher_->publish(
        make_track_cloud(header, confirmed_tracks));
    poses_publisher_->publish(make_poses(header, confirmed_tracks));
    markers_publisher_->publish(make_markers(header, confirmed_tracks));

    std_msgs::msg::Float64 speed;
    speed.data = std::numeric_limits<double>::quiet_NaN();
    std_msgs::msg::Bool available;
    available.data = primary_index.has_value();
    if (primary_index.has_value()) {
      const auto &primary = confirmed_tracks[*primary_index];
      primary_odometry_publisher_->publish(
          make_primary_odometry(header, primary));
      speed.data = primary.speed_mps;
      ++counters_.primary_output_frames;
    }
    // NaN deliberately represents "no confirmed primary" without inventing
    // a zero-speed vehicle at the map origin.
    primary_speed_publisher_->publish(speed);
    primary_available_publisher_->publish(available);
  }

  void publish_low_latency_outputs(
      const std_msgs::msg::Header &header,
      const std::vector<CvtrTrackEstimate> &fresh_tracks) {
    low_latency_tracks_publisher_->publish(
        make_track_cloud(header, fresh_tracks));
    low_latency_markers_publisher_->publish(
        make_low_latency_markers(header, fresh_tracks));
  }

  visualization_msgs::msg::MarkerArray make_ui_selected_markers(
      const std_msgs::msg::Header &header,
      const StableUiTargetSelection &selection,
      const std::vector<CvtrTrackEstimate> &selected_tracks) const {
    auto markers = make_markers(header, selected_tracks);
    const auto marker_lifetime =
        static_cast<builtin_interfaces::msg::Duration>(
            rclcpp::Duration::from_seconds(marker_lifetime_s_));
    for (const auto &selected : selection.tracks) {
      visualization_msgs::msg::Marker body;
      body.header = header;
      body.header.frame_id = map_frame_;
      body.ns = "stage_c_ui_selected_body_box";
      body.id = static_cast<std::int32_t>(
          selected.estimate.id %
          static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()));
      body.type = visualization_msgs::msg::Marker::LINE_STRIP;
      body.action = visualization_msgs::msg::Marker::ADD;
      body.lifetime = marker_lifetime;
      body.pose.orientation.w = 1.0;
      body.scale.x = marker_line_width_m_;
      body.color.r = 0.05F;
      body.color.g = 0.95F;
      body.color.b = 0.30F;
      body.color.a = 1.0F;

      // The cached Stage B map_yaw is measured body heading. CVTR course is a
      // distinct motion-state direction and remains the velocity-arrow angle.
      const double cosine = std::cos(selected.body.yaw_in_map_rad);
      const double sine = std::sin(selected.body.yaw_in_map_rad);
      const double half_length = 0.5 * selected.body.length_m;
      const double half_width = 0.5 * selected.body.width_m;
      const std::array<std::pair<double, double>, 5U> corners{{
          {half_length, half_width},
          {half_length, -half_width},
          {-half_length, -half_width},
          {-half_length, half_width},
          {half_length, half_width},
      }};
      for (const auto &[longitudinal, lateral] : corners) {
        geometry_msgs::msg::Point point;
        point.x = selected.estimate.x + cosine * longitudinal - sine * lateral;
        point.y = selected.estimate.y + sine * longitudinal + cosine * lateral;
        point.z = 0.04;
        body.points.push_back(point);
      }
      markers.markers.push_back(std::move(body));
    }
    return markers;
  }

  StableUiTargetSelection publish_ui_selected_outputs(
      const sensor_msgs::msg::PointCloud2 &detection_cloud,
      std::optional<double> measurement_stamp_s,
      const std::vector<CvtrTrackEstimate> &all_tracks) {
    StableUiTargetSelection selection;
    selection.reserved_slots = ui_target_selector_->reserved_slot_count();
    if (!ui_targets_enabled_) {
      return selection;
    }
    if (measurement_stamp_s.has_value()) {
      const auto detection_metadata =
          adapter_.adapt_ui_metadata(detection_cloud);
      selection = ui_target_selector_->select(
          sensor_time_guard_->epoch(), *measurement_stamp_s, all_tracks,
          detection_metadata);
    }

    std::vector<CvtrTrackEstimate> selected_tracks;
    selected_tracks.reserve(selection.tracks.size());
    for (const auto &selected : selection.tracks) {
      selected_tracks.push_back(selected.estimate);
    }
    ui_selected_tracks_publisher_->publish(
        make_track_cloud(detection_cloud.header, selected_tracks));
    // Reuse the confirmed marker contract, then add a body rectangle centered
    // on CVTR x/y with the last fresh Stage B body yaw and fixed dimensions.
    ui_selected_markers_publisher_->publish(
        make_ui_selected_markers(detection_cloud.header, selection,
                                 selected_tracks));
    return selection;
  }

  void publish_diagnostics(const std_msgs::msg::Header &header,
                           std::uint8_t level, const std::string &outcome,
                           const std::string &reset_reason,
                           std::optional<double> measurement_stamp_s,
                           const MeasurementTimingFrameStats &measurement_timing,
                           const CvtrStepStats &step_stats,
                           std::size_t reportable_internal_tracks,
                           std::size_t canonical_eligible_internal_tracks,
                           std::size_t coasting_hidden_tracks,
                           std::size_t confirmed_output_tracks,
                           std::size_t low_latency_output_tracks,
                           std::optional<std::size_t> primary_index,
                           const StableUiTargetSelection &ui_selection,
                           double latency_ms) {
    diagnostic_msgs::msg::DiagnosticArray message;
    message.header = header;
    message.header.frame_id = map_frame_;
    DiagnosticStatus status;
    status.name = "lidar_detection/target_tracking";
    status.hardware_id = "laguna_av24_three_lidar_planar_cvtr";
    status.level = level;
    status.message = outcome;
    add_value(status, "input_frames", value_string(counters_.input_frames));
    add_value(status, "valid_frames", value_string(counters_.valid_frames));
    add_value(status, "output_frames", value_string(counters_.output_frames));
    add_value(status, "adapter_errors", value_string(counters_.adapter_errors));
    add_value(status, "processing_errors",
              value_string(counters_.processing_errors));
    add_value(status, "backward_time_resets",
              value_string(counters_.backward_time_resets));
    add_value(status, "large_gap_resets",
              value_string(counters_.large_gap_resets));
    add_value(status, "reset_reason", reset_reason);
    add_value(status, "track_epoch", value_string(sensor_time_guard_->epoch()));
    add_value(status, "measurement_stamp_s",
              measurement_stamp_s.has_value()
                  ? value_string(*measurement_stamp_s)
                  : "unavailable");
    add_value(status, "cluster_mean_measurement_time_enabled",
              bool_string(cluster_mean_measurement_time_enabled_));
    add_value(status, "measurement_time_source",
              "STAGE_A_CLUSTER_POINT_ARITHMETIC_MEAN");
    add_value(status, "measurement_time_reference",
              "COMMON_DESKEW_HEADER_STAMP");
    add_value(status, "measurement_time_future_policy",
              "REJECT_GT_1NS_CLAMP_BOUNDARY");
    add_value(status, "measurement_time_maximum_absolute_offset_s",
              value_string(maximum_absolute_cluster_mean_offset_s_));
    add_value(status, "measurement_time_offsets_frame",
              value_string(measurement_timing.offsets));
    add_value(status, "measurement_time_offsets_total",
              value_string(counters_.measurement_time_offsets));
    add_value(status, "measurement_time_past_applied_frame",
              value_string(measurement_timing.past_applied));
    add_value(status, "measurement_time_past_applied_total",
              value_string(counters_.measurement_time_past_applied));
    add_value(status, "measurement_time_future_clamped_frame",
              value_string(measurement_timing.future_clamped));
    add_value(status, "measurement_time_future_clamped_total",
              value_string(counters_.measurement_time_future_clamped));
    add_value(
        status, "measurement_time_raw_minimum_s",
        measurement_timing.offsets > 0U
            ? value_string(measurement_timing.raw_minimum_s)
            : "unavailable");
    add_value(
        status, "measurement_time_raw_maximum_s",
        measurement_timing.offsets > 0U
            ? value_string(measurement_timing.raw_maximum_s)
            : "unavailable");
    add_value(
        status, "measurement_time_applied_minimum_s",
        measurement_timing.offsets > 0U
            ? value_string(measurement_timing.applied_minimum_s)
            : "unavailable");
    add_value(
        status, "measurement_time_applied_maximum_s",
        measurement_timing.offsets > 0U
            ? value_string(measurement_timing.applied_maximum_s)
            : "unavailable");
    add_value(status, "measurement_time_truth_assisted", "false");
    add_value(status, "input_measurements_frame",
              value_string(step_stats.input_measurements));
    add_value(status, "input_measurements_total",
              value_string(counters_.input_measurements));
    add_value(status, "tracks_before", value_string(step_stats.tracks_before));
    add_value(status, "feasible_association_pairs",
              value_string(step_stats.feasible_association_pairs));
    add_value(status, "noncompetitive_association_pairs_frame",
              value_string(step_stats.noncompetitive_association_pairs));
    add_value(status, "noncompetitive_association_pairs_total",
              value_string(counters_.noncompetitive_association_pairs));
    add_value(status, "provisional_association_tracks_frame",
              value_string(step_stats.provisional_association_tracks));
    add_value(status, "provisional_association_tracks_total",
              value_string(counters_.provisional_association_tracks));
    add_value(status, "provisional_association_pairs_frame",
              value_string(step_stats.provisional_association_pairs));
    add_value(status, "provisional_association_pairs_total",
              value_string(counters_.provisional_association_pairs));
    add_value(status, "provisional_associations_frame",
              value_string(step_stats.provisional_associations));
    add_value(status, "provisional_associations_total",
              value_string(counters_.provisional_associations));
    add_value(status, "associations_frame",
              value_string(step_stats.associations));
    add_value(status, "associations_total",
              value_string(counters_.associations));
    add_value(status, "released_associated_measurements_frame",
              value_string(step_stats.released_associated_measurements));
    add_value(status, "released_associated_measurements_total",
              value_string(counters_.released_associated_measurements));
    add_value(status, "tracks_created_frame",
              value_string(step_stats.created_tracks));
    add_value(status, "tracks_created_total",
              value_string(counters_.tracks_created));
    add_value(status, "tracks_deleted_frame",
              value_string(step_stats.deleted_tracks));
    add_value(status, "tracks_deleted_total",
              value_string(counters_.tracks_deleted));
    add_value(status, "tentative_tracks",
              value_string(step_stats.tentative_tracks));
    add_value(status, "confirmed_tracks",
              value_string(step_stats.confirmed_tracks));
    add_value(status, "confirmed_output_tracks",
              value_string(confirmed_output_tracks));
    add_value(
        status, "confirmed_nonreportable_tracks",
        value_string(
            step_stats.confirmed_tracks >= reportable_internal_tracks
                ? step_stats.confirmed_tracks - reportable_internal_tracks
                : 0U));
    add_value(
        status, "canonical_coasting_hidden_tracks_frame",
        value_string(coasting_hidden_tracks));
    add_value(status, "canonical_coasting_hidden_tracks_total",
              value_string(counters_.canonical_coasting_hidden_tracks));
    add_value(
        status, "canonical_conflict_suppressed_tracks_frame",
        value_string(
            canonical_eligible_internal_tracks >= confirmed_output_tracks
                ? canonical_eligible_internal_tracks - confirmed_output_tracks
                : 0U));
    add_value(status, "canonical_conflict_suppressed_tracks_total",
              value_string(
                  counters_.canonical_conflict_suppressed_tracks));
    add_value(status, "low_latency_output_tracks",
              value_string(low_latency_output_tracks));
    add_value(status, "primary_available",
              bool_string(primary_index.has_value()));
    add_value(status, "primary_track_id",
              primary_track_id_.has_value()
                  ? value_string(sensor_time_guard_->epoch()) + ":" +
                        value_string(*primary_track_id_)
                  : "none");
    add_value(status, "primary_output_frames",
              value_string(counters_.primary_output_frames));
    add_value(status, "latency_ms", value_string(latency_ms));
    add_value(status, "maximum_latency_ms",
              value_string(counters_.maximum_latency_ms));
    add_value(status, "state_model", "CVTR_XY_V_COURSE_YAW_RATE");
    add_value(status, "measurement_model", "MAP_XY_ONLY");
    add_value(status, "association_measurement_noise",
              "PAPER_BASE_R_UNSCALED");
    add_value(
        status, "association_support_metadata",
        tracker_->config().provisional_association_enabled
            ? "MAP_XY_PLUS_STRONG_GEOMETRY_FOR_ISOLATED_PROVISIONAL_EDGES"
            : "MAP_XY_ONLY");
    add_value(
        status, "association_cost",
        tracker_->config().gaussian_likelihood_association_cost_enabled
            ? "MAHALANOBIS_PLUS_GAUSSIAN_LOGDET_AND_MISS_PRIOR"
            : "PAPER_MAHALANOBIS_ONLY");
    add_value(
        status, "association_covariance_log_determinant_weight",
        value_string(
            tracker_->config()
                .association_covariance_log_determinant_weight));
    add_value(
        status, "association_miss_cost_per_iteration",
        value_string(
            tracker_->config().association_miss_cost_per_iteration));
    add_value(status, "measurement_update_noise",
              tracker_->config().point_count_measurement_noise_enabled
                  ? "POINT_COUNT_CLAMPED"
                  : "PAPER_BASE_R_UNSCALED");
    add_value(
        status, "measurement_update_minimum_covariance_is_paper_r",
        bool_string(
            tracker_->config().point_count_minimum_noise_scale >= 1.0));
    add_value(status, "point_count_measurement_noise_enabled",
              bool_string(
                  tracker_->config().point_count_measurement_noise_enabled));
    add_value(status, "point_count_reference_count",
              value_string(tracker_->config().point_count_reference_count));
    add_value(status, "point_count_minimum_noise_scale",
              value_string(
                  tracker_->config().point_count_minimum_noise_scale));
    add_value(status, "point_count_maximum_noise_scale",
              value_string(
                  tracker_->config().point_count_maximum_noise_scale));
    add_value(
        status, "canonical_reportability_enabled",
        bool_string(
            tracker_->config().canonical_reportability_enabled));
    add_value(
        status, "canonical_reportability_history_frames",
        value_string(
            tracker_->config()
                .canonical_reportability_history_frames));
    add_value(
        status, "canonical_reportability_motion_minimum_point_count",
        value_string(
            tracker_->config()
                .canonical_reportability_motion_minimum_point_count));
    add_value(
        status, "canonical_reportability_motion_minimum_samples",
        value_string(
            tracker_->config()
                .canonical_reportability_motion_minimum_samples));
    add_value(
        status, "canonical_reportability_motion_minimum_span_s",
        value_string(
            tracker_->config()
                .canonical_reportability_motion_minimum_span_s));
    add_value(
        status, "canonical_reportability_motion_maximum_sample_gap_s",
        value_string(tracker_->config()
                         .canonical_reportability_motion_maximum_sample_gap_s));
    add_value(
        status, "canonical_reportability_motion_minimum_speed_mps",
        value_string(tracker_->config()
                         .canonical_reportability_motion_minimum_speed_mps));
    add_value(
        status, "canonical_reportability_motion_maximum_model_residual_m",
        value_string(
            tracker_->config()
                .canonical_reportability_motion_maximum_model_residual_m));
    add_value(status, "canonical_reportability_motion_minimum_pair_dt_s",
              value_string(tracker_->config().bootstrap_minimum_dt_s));
    add_value(status, "canonical_reportability_motion_maximum_speed_mps",
              value_string(tracker_->config().bootstrap_maximum_speed_mps));
    add_value(status, "canonical_reportability_motion_physical_bounds_source",
              "SHARED_EXPLICIT_BOOTSTRAP_CONFIG");
    add_value(
        status, "canonical_reportability_motion_required_consecutive_fits",
        value_string(
            tracker_->config()
                .canonical_reportability_motion_required_consecutive_fits));
    add_value(
        status, "canonical_reportability_strong_geometry_enabled",
        bool_string(
            tracker_->config()
                .canonical_reportability_strong_geometry_enabled));
    add_value(status, "canonical_reportability_strong_geometry_required_hits",
              value_string(
                  tracker_->config()
                      .canonical_reportability_strong_geometry_required_hits));
    add_value(
        status, "canonical_reportability_strong_geometry_minimum_point_count",
        value_string(
            tracker_->config()
                .canonical_reportability_strong_geometry_minimum_point_count));
    add_value(
        status,
        "canonical_reportability_strong_geometry_minimum_observed_area_m2",
        value_string(
            tracker_->config()
                .canonical_reportability_strong_geometry_minimum_observed_area_m2));
    add_value(
        status,
        "canonical_reportability_strong_geometry_minimum_observed_span_m",
        value_string(
            tracker_->config()
                .canonical_reportability_strong_geometry_minimum_observed_span_m));
    add_value(
        status, "canonical_reportability_maximum_coasting_misses",
        value_string(
            tracker_->config()
                .canonical_reportability_maximum_coasting_misses));
    add_value(
        status, "canonical_reportability_mature_coasting_enabled",
        bool_string(
            tracker_->config()
                .canonical_reportability_mature_coasting_enabled));
    add_value(
        status,
        "canonical_reportability_mature_minimum_total_hits",
        value_string(
            tracker_->config()
                .canonical_reportability_mature_minimum_total_hits));
    add_value(
        status,
        "canonical_reportability_mature_maximum_coasting_misses",
        value_string(
            tracker_->config()
                .canonical_reportability_mature_maximum_coasting_misses));
    add_value(status, "canonical_reportability_policy",
              tracker_->config()
                      .canonical_reportability_strong_geometry_enabled
                  ? "ROLLING_MAP_MOTION_OR_STRONG_GEOMETRY_LATCH_"
                    "WITH_BOUNDED_CANONICAL_COAST"
                  : "ROLLING_MAP_MOTION_LATCH_WITH_BOUNDED_CANONICAL_COAST");
    add_value(
        status, "canonical_reportability_contract",
        canonical_reportability_contract(tracker_->config()));
    add_value(status, "canonical_reportability_motion_frame", "MAP");
    add_value(status, "canonical_reportability_relative_speed_used", "false");
    add_value(status, "canonical_reportability_truth_assisted", "false");
    add_value(status, "canonical_reportability_track_count_limited", "false");
    add_value(status, "canonical_reportability_course_used", "false");
    add_value(status, "canonical_reportability_body_heading_used", "false");
    add_value(status, "canonical_conflict_suppression_enabled",
              bool_string(
                  tracker_->config()
                      .canonical_conflict_suppression_enabled));
    add_value(status,
              "canonical_conflict_maximum_center_distance_m",
              value_string(
                  tracker_->config()
                      .canonical_conflict_maximum_center_distance_m));
    add_value(status,
              "canonical_conflict_maximum_lateral_separation_m",
              value_string(
                  tracker_->config()
                      .canonical_conflict_maximum_lateral_separation_m));
    add_value(status, "canonical_conflict_minimum_speed_mps",
              value_string(
                  tracker_->config().canonical_conflict_minimum_speed_mps));
    add_value(status,
              "canonical_conflict_maximum_speed_difference_mps",
              value_string(
                  tracker_->config()
                      .canonical_conflict_maximum_speed_difference_mps));
    add_value(status,
              "canonical_conflict_maximum_course_difference_rad",
              value_string(
                  tracker_->config()
                      .canonical_conflict_maximum_course_difference_rad));
    add_value(
        status,
        "canonical_conflict_minimum_age_difference_iterations",
        value_string(
            tracker_->config()
                .canonical_conflict_minimum_age_difference_iterations));
    add_value(
        status, "canonical_conflict_suppression_policy",
        "MOTION_ALIGNED_PHYSICAL_OVERLAP_WITH_AGE_IMBALANCE_KEEP_STRONGER_EVIDENCE");
    add_value(status, "canonical_conflict_suppression_course_used", "true");
    add_value(status, "canonical_conflict_suppression_body_heading_used",
              "false");
    add_value(status, "canonical_conflict_suppression_track_count_limited",
              "false");
    add_value(status, "canonical_conflict_suppression_truth_assisted",
              "false");
    add_value(status, "body_heading_measurement_used", "false");
    add_value(status, "cluster_label_used_as_track_id", "false");
    add_value(
        status, "bootstrap_maximum_model_residual_m",
        value_string(
            tracker_->config().bootstrap_maximum_model_residual_m));
    add_value(status, "provisional_association_enabled",
              bool_string(
                  tracker_->config().provisional_association_enabled));
    add_value(status, "provisional_association_minimum_samples",
              value_string(tracker_->config()
                               .provisional_association_minimum_samples));
    add_value(status, "provisional_association_minimum_span_s",
              value_string(tracker_->config()
                               .provisional_association_minimum_span_s));
    add_value(status, "provisional_association_maximum_sample_gap_s",
              value_string(tracker_->config()
                               .provisional_association_maximum_sample_gap_s));
    add_value(status, "provisional_association_minimum_speed_mps",
              value_string(tracker_->config()
                               .provisional_association_minimum_speed_mps));
    add_value(status, "provisional_association_maximum_model_residual_m",
              value_string(
                  tracker_->config()
                      .provisional_association_maximum_model_residual_m));
    add_value(status, "provisional_association_required_consecutive_fits",
              value_string(
                  tracker_->config()
                      .provisional_association_required_consecutive_fits));
    add_value(
        status,
        "provisional_association_strong_geometry_minimum_point_count",
        value_string(
            tracker_->config()
                .provisional_association_strong_geometry_minimum_point_count));
    add_value(
        status,
        "provisional_association_strong_geometry_minimum_observed_area_m2",
        value_string(
            tracker_->config()
                .provisional_association_strong_geometry_minimum_observed_area_m2));
    add_value(
        status,
        "provisional_association_strong_geometry_minimum_observed_span_m",
        value_string(
            tracker_->config()
                .provisional_association_strong_geometry_minimum_observed_span_m));
    add_value(status, "provisional_association_scope",
              "TENTATIVE_GNN_EDGE_MEAN_ONLY_THEN_OFFICIAL_EKF_UPDATE");
    add_value(status, "provisional_velocity_published", "false");
    add_value(status, "provisional_state_serialized", "false");
    add_value(
        status, "track_innovation_squared_semantics",
        "OFFICIAL_CVTR_MEAN_PRE_RESCUE_IF_PROVISIONAL_SELECTED");
    add_value(status, "provisional_gate_metric_serialized", "false");
    add_value(status, "provisional_association_truth_assisted", "false");
    add_value(status, "provisional_association_track_count_limited", "false");
    add_value(status, "output_is_planar", "true");
    add_value(status, "canonical_output_lifecycle",
              "CONFIRMED_AND_REPORTABLE");
    add_value(status, "low_latency_ui_only", "true");
    add_value(status, "low_latency_truth_assisted", "false");
    add_value(status, "low_latency_fresh",
              "confirmed-reportable-associated-current-frame");
    add_value(status, "low_latency_tracks_topic", low_latency_tracks_topic_);
    add_value(status, "low_latency_markers_topic", low_latency_markers_topic_);
    add_value(status, "ui_selected_output_tracks",
              value_string(ui_selection.tracks.size()));
    const auto ui_selected_fresh_tracks = static_cast<std::size_t>(
        std::count_if(ui_selection.tracks.begin(), ui_selection.tracks.end(),
                      [](const StableUiSelectedTrack &track) {
                        return track.fresh;
                      }));
    add_value(status, "ui_selected_fresh_tracks",
              value_string(ui_selected_fresh_tracks));
    add_value(status, "ui_selected_coasting_tracks",
              value_string(ui_selection.tracks.size() -
                           ui_selected_fresh_tracks));
    add_value(status, "ui_selected_reserved_slots",
              value_string(ui_selection.reserved_slots));
    std::ostringstream ui_selected_track_ids;
    for (std::size_t index = 0U; index < ui_selection.tracks.size(); ++index) {
      if (index > 0U) {
        ui_selected_track_ids << ',';
      }
      ui_selected_track_ids << sensor_time_guard_->epoch() << ':'
                            << ui_selection.tracks[index].estimate.id;
    }
    add_value(status, "ui_selected_track_ids",
              ui_selection.tracks.empty() ? "none"
                                          : ui_selected_track_ids.str());
    add_value(status, "ui_selection_enabled",
              bool_string(ui_targets_enabled_));
    add_value(status, "ui_selection_maximum_tracks",
              value_string(ui_targets_maximum_tracks_));
    add_value(status, "ui_selection_hold_s",
              value_string(ui_targets_hold_s_));
    add_value(status, "ui_selection_minimum_incumbent_frames",
              value_string(ui_targets_minimum_incumbent_frames_));
    add_value(status, "ui_selection_challenger_frames",
              value_string(ui_targets_challenger_frames_));
    add_value(status, "ui_selection_challenger_score_margin",
              value_string(ui_targets_challenger_score_margin_));
    add_value(status, "ui_selection_maximum_misses",
              value_string(ui_targets_maximum_misses_));
    add_value(
        status, "ui_selection_score",
        "2*associated+1.5*window_hit_ratio+lifetime_hit_ratio+"
        "0.75*maturity-0.15*min(misses,5)-0.25*log1p(pos_cov_trace/5)"
        "-near_ego_penalty-far_range_penalty");
    add_value(status, "ui_selection_candidate_contract",
              "CONFIRMED_AND_ASSOCIATED_CURRENT_FRAME");
    add_value(status, "ui_selection_replacements_frame",
              value_string(ui_selection.replacements));
    add_value(status, "ui_selection_replacements_total",
              value_string(ui_selection_replacements_));
    add_value(status, "ui_selection_truth_assisted", "false");
    add_value(status, "ui_selection_canonical_outputs_changed", "false");
    add_value(status, "ui_selection_in_formal_latency", "false");
    add_value(status, "ui_body_geometry_source",
              "LATEST_FRESH_STAGE_B_DETECTION");
    add_value(status, "ui_body_heading_semantics",
              "STAGE_B_MAP_YAW_DISTINCT_FROM_CVTR_COURSE");
    add_value(status, "ui_selection_errors",
              value_string(ui_selection_errors_));
    add_value(status, "ui_selected_tracks_topic", ui_selected_tracks_topic_);
    add_value(status, "ui_selected_markers_topic", ui_selected_markers_topic_);
    add_value(status, "publication_clock", "SENSOR_HEADER_TIME");
    add_value(status, "timer_prediction_enabled",
              bool_string(prediction_enabled_));
    add_value(status, "prediction_rate_hz", value_string(prediction_rate_hz_));
    add_value(status, "prediction_maximum_extrapolation_s",
              value_string(maximum_prediction_extrapolation_s_));
    add_value(status, "prediction_topic", prediction_topic_);
    add_value(status, "prediction_timer_clock", "ROS_TIME");
    add_value(status, "prediction_is_non_mutating", "true");
    add_value(status, "prediction_timer_ticks",
              value_string(prediction_timer_ticks_));
    add_value(status, "prediction_output_frames",
              value_string(prediction_output_frames_));
    add_value(status, "prediction_skipped_no_state",
              value_string(prediction_skipped_no_state_));
    add_value(status, "prediction_skipped_clock_before_state",
              value_string(prediction_skipped_clock_before_state_));
    add_value(status, "prediction_skipped_expired",
              value_string(prediction_skipped_expired_));
    add_value(status, "prediction_expiration_clear_frames",
              value_string(prediction_expiration_clear_frames_));
    add_value(status, "last_prediction_stamp_ns",
              last_prediction_stamp_ns_.has_value()
                  ? value_string(*last_prediction_stamp_ns_)
                  : "none");
    add_value(status, "last_prediction_track_count",
              value_string(last_prediction_track_count_));
    add_value(status, "canonical_output_is_input_driven", "true");
    add_value(status, "prediction_output_is_formal_counted", "false");
    add_value(status, "prediction_expiry_contract",
              "ONE_EMPTY_CLOUD_THEN_STOP");
    add_value(status, "marker_lifetime_s", value_string(marker_lifetime_s_));
    add_value(status, "primary_selection", primary_selection_mode_);
    add_value(status, "primary_truth_assisted", "false");
    message.status.push_back(std::move(status));
    diagnostics_publisher_->publish(message);
  }

  std::string input_topic_;
  std::string map_frame_;
  std::string tracked_vehicles_topic_;
  std::string all_tracks_topic_;
  std::string poses_topic_;
  std::string markers_topic_;
  std::string low_latency_tracks_topic_;
  std::string low_latency_markers_topic_;
  std::string ui_selected_tracks_topic_;
  std::string ui_selected_markers_topic_;
  std::string primary_odometry_topic_;
  std::string primary_speed_topic_;
  std::string primary_available_topic_;
  std::string diagnostics_topic_;
  std::string latency_topic_;
  std::string prediction_topic_;

  double maximum_measurement_gap_s_{0.5};
  bool cluster_mean_measurement_time_enabled_{false};
  double maximum_absolute_cluster_mean_offset_s_{0.12};
  bool prediction_enabled_{true};
  double prediction_rate_hz_{20.0};
  double maximum_prediction_extrapolation_s_{0.5};
  std::string primary_selection_mode_{"disabled"};
  double primary_speed_hysteresis_mps_{0.5};
  bool ui_targets_enabled_{true};
  std::size_t ui_targets_maximum_tracks_{2U};
  double ui_targets_hold_s_{0.30};
  std::size_t ui_targets_minimum_incumbent_frames_{5U};
  std::size_t ui_targets_challenger_frames_{2U};
  double ui_targets_challenger_score_margin_{0.30};
  std::size_t ui_targets_maximum_misses_{2U};
  double position_ring_radius_m_{1.0};
  double velocity_horizon_s_{0.5};
  double maximum_arrow_length_m_{20.0};
  double marker_line_width_m_{0.12};
  double marker_text_height_m_{0.8};
  double marker_lifetime_s_{0.25};

  VehicleDetectionMeasurementAdapter adapter_;
  std::unique_ptr<CvtrTracker> tracker_;
  std::unique_ptr<StableUiTargetSelector> ui_target_selector_;
  std::unique_ptr<SensorTimeEpochGuard> sensor_time_guard_;
  std::unique_ptr<PredictionHorizonGuard> prediction_horizon_guard_;
  std::optional<std::uint32_t> primary_track_id_;
  TrackingCounters counters_;
  std::uint64_t prediction_timer_ticks_{0U};
  std::uint64_t prediction_output_frames_{0U};
  std::uint64_t prediction_skipped_no_state_{0U};
  std::uint64_t prediction_skipped_clock_before_state_{0U};
  std::uint64_t prediction_skipped_expired_{0U};
  std::uint64_t prediction_expiration_clear_frames_{0U};
  std::optional<std::int64_t> last_prediction_stamp_ns_;
  std::size_t last_prediction_track_count_{0U};
  std::uint64_t ui_selection_errors_{0U};
  std::uint64_t ui_selection_replacements_{0U};

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr
      detection_subscription_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
      tracked_vehicles_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
      all_tracks_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr poses_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      markers_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
      low_latency_tracks_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      low_latency_markers_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
      ui_selected_tracks_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      ui_selected_markers_publisher_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr
      primary_odometry_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr primary_speed_publisher_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr
      primary_available_publisher_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr latency_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
      prediction_publisher_;
  rclcpp::TimerBase::SharedPtr prediction_timer_;
};

} // namespace lidar_detection

#ifdef LIDAR_DETECTION_COMPONENT_BUILD
RCLCPP_COMPONENTS_REGISTER_NODE(lidar_detection::TargetTrackingNode)
#else
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<lidar_detection::TargetTrackingNode>());
  } catch (const std::exception &error) {
    std::cerr << "target_tracking_node failed: " << error.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
#endif
