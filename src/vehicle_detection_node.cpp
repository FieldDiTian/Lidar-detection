#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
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
#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#ifdef LIDAR_DETECTION_COMPONENT_BUILD
#include <rclcpp_components/register_node_macro.hpp>
#endif

#include <openssl/evp.h>

#include "lidar_detection/map_surface_index.hpp"
#include "lidar_detection/pending_cloud_gate.hpp"
#include "lidar_detection/pose_interpolator.hpp"
#include "lidar_detection/replay_epoch_guard.hpp"
#include "lidar_detection/stage_a_cluster_adapter.hpp"
#include "lidar_detection/vehicle_detection_finalize_state.hpp"
#include "lidar_detection/vehicle_pose_estimator.hpp"

namespace lidar_detection {
namespace {

using diagnostic_msgs::msg::DiagnosticStatus;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kExpectedMapPoints = 32'494'754U;
constexpr std::array<double, 6U> kExpectedMapBounds{
    -266.241394, -877.278564, -26.004795, 701.035340, 291.631836, 70.733955};
constexpr char kExpectedMapSha256[] =
    "6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9";

std::int64_t stamp_ns(const builtin_interfaces::msg::Time &stamp) {
  return static_cast<std::int64_t>(stamp.sec) * 1'000'000'000LL +
         static_cast<std::int64_t>(stamp.nanosec);
}

double quaternion_yaw(const geometry_msgs::msg::Quaternion &quaternion) {
  return std::atan2(
      2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
      1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z));
}

std::string sha256_file(const std::string &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("unable to open fixed map for SHA-256: " + path);
  }
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(
      EVP_MD_CTX_new(), &EVP_MD_CTX_free);
  if (!context ||
      EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1) {
    throw std::runtime_error("unable to initialize SHA-256");
  }
  std::array<char, 65'536U> buffer{};
  while (stream) {
    stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto bytes = stream.gcount();
    if (bytes > 0 && EVP_DigestUpdate(context.get(), buffer.data(),
                                      static_cast<std::size_t>(bytes)) != 1) {
      throw std::runtime_error("unable to update fixed-map SHA-256");
    }
  }
  if (stream.bad()) {
    throw std::runtime_error("failed while reading fixed map for SHA-256");
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int digest_size = 0U;
  if (EVP_DigestFinal_ex(context.get(), digest.data(), &digest_size) != 1) {
    throw std::runtime_error("unable to finalize fixed-map SHA-256");
  }
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (unsigned int index = 0U; index < digest_size; ++index) {
    output << std::setw(2) << static_cast<unsigned int>(digest[index]);
  }
  return output.str();
}

geometry_msgs::msg::Quaternion yaw_quaternion(double yaw) {
  geometry_msgs::msg::Quaternion quaternion;
  quaternion.z = std::sin(0.5 * yaw);
  quaternion.w = std::cos(0.5 * yaw);
  return quaternion;
}

std::string normalize_frame(std::string frame) {
  while (!frame.empty() && frame.front() == '/') {
    frame.erase(frame.begin());
  }
  return frame;
}

sensor_msgs::msg::PointField point_field(const std::string &name,
                                         std::uint32_t offset,
                                         std::uint8_t datatype) {
  sensor_msgs::msg::PointField field;
  field.name = name;
  field.offset = offset;
  field.datatype = datatype;
  field.count = 1U;
  return field;
}

template <typename Value>
void write_value(std::uint8_t *destination, std::uint32_t offset, Value value) {
  std::memcpy(destination + offset, &value, sizeof(Value));
}

void add_value(DiagnosticStatus &status, const std::string &key,
               const std::string &value) {
  diagnostic_msgs::msg::KeyValue pair;
  pair.key = key;
  pair.value = value;
  status.values.push_back(std::move(pair));
}

template <typename Value> std::string value_string(Value value) {
  return std::to_string(value);
}

double percentile(std::vector<double> values, double fraction) {
  if (values.empty() || fraction < 0.0 || fraction > 1.0) {
    throw std::invalid_argument("invalid percentile input");
  }
  std::sort(values.begin(), values.end());
  const double position = fraction * static_cast<double>(values.size() - 1U);
  const auto lower = static_cast<std::size_t>(std::floor(position));
  const auto upper = static_cast<std::size_t>(std::ceil(position));
  const double remainder = position - static_cast<double>(lower);
  return values[lower] * (1.0 - remainder) + values[upper] * remainder;
}

struct PathTriplet {
  nav_msgs::msg::Path::ConstSharedPtr actual;
  nav_msgs::msg::Path::ConstSharedPtr left;
  nav_msgs::msg::Path::ConstSharedPtr right;
};

enum class PathKind { kActual, kLeft, kRight };

struct DetectionCounters {
  std::uint64_t input_clouds{0U};
  std::uint64_t output_frames{0U};
  std::uint64_t processed_frames{0U};
  std::uint64_t no_pose_frames{0U};
  std::uint64_t no_track_frames{0U};
  std::uint64_t stale_track_frames{0U};
  std::uint64_t ego_outside_track_frames{0U};
  std::uint64_t frame_errors{0U};
  std::uint64_t processing_errors{0U};
  std::uint64_t odometry_messages{0U};
  std::uint64_t odometry_frame_errors{0U};
  std::uint64_t path_messages{0U};
  std::uint64_t path_models_accepted{0U};
  std::uint64_t path_models_rejected{0U};
  std::uint64_t duplicate_suppression_candidates{0U};
  std::uint64_t duplicate_suppressed{0U};
  std::uint64_t final_pose_duplicate_suppression_candidates{0U};
  std::uint64_t final_pose_duplicate_suppressed{0U};
  std::uint64_t ego_footprint_candidates{0U};
  std::uint64_t ego_footprint_filtered{0U};
  std::uint64_t operating_range_rejected{0U};
  std::uint64_t robust_size_accepted{0U};
  std::uint64_t soft_boundary_centers_applied{0U};
  std::uint64_t offline_reference_bias_corrections_applied{0U};
  std::uint64_t strong_variance_bias_bypasses{0U};
  double operational_center_shift_sum_m{0.0};
  double operational_center_shift_max_m{0.0};
  std::uint64_t detections{0U};
  std::uint64_t reference_selected{0U};
  std::uint64_t variance_selected{0U};
  std::uint64_t odometry_wait_timeouts{0U};
  std::uint64_t pending_cloud_overflows{0U};
  std::uint64_t ros_time_epoch_resets{0U};
  std::uint64_t pending_clouds_discarded_on_epoch_reset{0U};
  std::uint64_t pending_clouds_finalized_on_epoch_reset{0U};
  std::size_t maximum_pending_cloud_depth{0U};
  double maximum_latency_ms{0.0};
  double maximum_total_latency_ms{0.0};
};

struct PendingCloud {
  sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud;
  Clock::time_point received_at;
  std::int64_t received_ros_ns{0};
};

struct TimedTrackModel {
  std::int64_t stamp_ns{0};
  std::size_t point_count{0U};
  double map_conformance_median_m{std::numeric_limits<double>::infinity()};
  double map_conformance_p95_m{std::numeric_limits<double>::infinity()};
  TrackSurfaceModel surface;
  std::unique_ptr<VehiclePoseEstimator> estimator;
};

} // namespace

class VehicleDetectionNode : public rclcpp::Node {
public:
  explicit VehicleDetectionNode(
      const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
      : Node("laguna_vehicle_detection", options) {
    load_parameters();
    const auto map_start = Clock::now();
    map_sha256_actual_ = sha256_file(map_path_);
    map_index_.load(map_path_, map_voxel_size_m_);
    const auto map_load_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - map_start)
            .count();
    validate_fixed_map();
    create_publishers();
    create_subscriptions();
    create_finalize_service();
    // The timeout must advance with ROS time.  A wall timer would expire while
    // a rosbag is paused or slowed down and would publish an empty detection
    // before the causally-later odometry sample is replayed.
    pending_cloud_timer_ = create_timer(std::chrono::milliseconds(2), [this]() {
      drain_pending_clouds(false);
    });
    const auto &stats = map_index_.stats();
    RCLCPP_INFO(
        get_logger(),
        "Stage B 2D detector ready: exact fixed TTL map SHA-256 verified; "
        "%zu -> %zu planar voxels loaded in %.1f ms; waiting for "
        "timestamp-paired track paths",
        stats.raw_point_count, stats.downsampled_point_count, map_load_ms);
  }

private:
  static constexpr auto kFinalizeQuietPeriod = std::chrono::milliseconds(1000);

  void load_parameters() {
    input_topic_ = declare_parameter<std::string>(
        "input.clustered_points_topic",
        "/lidar_detection/clustered_non_ground_points");
    odometry_topic_ = declare_parameter<std::string>(
        "input.ego_odometry_topic", "/localization/global/odom");
    actual_path_topic_ = declare_parameter<std::string>(
        "input.actual_path_topic", "/bmp/actual_path");
    left_path_topic_ = declare_parameter<std::string>(
        "input.left_boundary_topic", "/bmp/left_boundary");
    right_path_topic_ = declare_parameter<std::string>(
        "input.right_boundary_topic", "/bmp/right_boundary");
    base_frame_ = declare_parameter<std::string>("frames.base", "base_link");
    map_frame_ = declare_parameter<std::string>("frames.map", "map");
    ego_child_frame_ = declare_parameter<std::string>("frames.ego_child", "cg");

    map_path_ = declare_parameter<std::string>(
        "map.path", "/media/roar/data1/rosbags/Laguna/maps/"
                    "laguna26_master_consistent.pcd");
    map_sha256_expected_ =
        declare_parameter<std::string>("map.sha256", kExpectedMapSha256);
    map_voxel_size_m_ =
        declare_parameter<double>("map.planar_voxel_size_m", 0.25);
    map_bounds_tolerance_m_ =
        declare_parameter<double>("map.bounds_tolerance_m", 0.001);
    map_conformance_median_max_m_ =
        declare_parameter<double>("map.conformance_median_max_m", 2.0);
    map_conformance_p95_max_m_ =
        declare_parameter<double>("map.conformance_p95_max_m", 10.0);

    path_maximum_age_s_ =
        declare_parameter<double>("track.maximum_age_s", 12.0);
    ego_track_margin_m_ = declare_parameter<double>("track.ego_margin_m", 1.0);
    odometry_maximum_side_gap_s_ =
        declare_parameter<double>("timing.odom_maximum_side_gap_s", 0.020);
    odometry_buffer_s_ = declare_parameter<double>("timing.odom_buffer_s", 5.0);
    odometry_wait_timeout_s_ =
        declare_parameter<double>("timing.odom_wait_timeout_s", 0.100);
    const auto pending_cloud_queue_size =
        declare_parameter<std::int64_t>("timing.pending_cloud_queue_size", 8);
    if (pending_cloud_queue_size < 1) {
      throw std::invalid_argument(
          "timing.pending_cloud_queue_size must be positive");
    }
    pending_cloud_queue_size_ =
        static_cast<std::size_t>(pending_cloud_queue_size);

    VehiclePoseEstimationConfig config;
    config.vehicle_length_m =
        declare_parameter<double>("estimator.vehicle_length_m", 4.8666334);
    config.vehicle_width_m =
        declare_parameter<double>("estimator.vehicle_width_m", 2.0241857);
    config.maximum_operating_range_m = declare_parameter<double>(
        "estimator.maximum_operating_range_m", 100.0);
    config.track_margin_m =
        declare_parameter<double>("estimator.track_margin_m", 0.0);
    config.fixed_rectangle_inlier_margin_m = declare_parameter<double>(
        "estimator.fixed_rectangle_inlier_margin_m", 0.0);
    const double search_step_deg =
        declare_parameter<double>("estimator.variance_search_step_deg", 1.0);
    config.variance_search_step_rad =
        search_step_deg * 3.14159265358979323846 / 180.0;
    config.robust_size_gate_enabled =
        declare_parameter<bool>("estimator.robust_size_gate_enabled", true);
    config.robust_size_trim_fraction = declare_parameter<double>(
        "estimator.robust_size_trim_fraction", 0.02);
    config.robust_size_hard_cap_scale = declare_parameter<double>(
        "estimator.robust_size_hard_cap_scale", 1.10);
    config.ego_rear_to_cg_x_m =
        declare_parameter<double>("estimator.ego_rear_to_cg_x_m", 1.248);
    config.soft_boundary_center_enabled =
        declare_parameter<bool>("estimator.soft_boundary_center_enabled", true);
    config.offline_reference_bias_correction_enabled =
        declare_parameter<bool>(
            "estimator.offline_reference_bias_correction_enabled", true);
    config.center_bias_min_range_m =
        declare_parameter<double>("estimator.center_bias_min_range_m", 12.0);
    config.center_bias_max_range_m =
        declare_parameter<double>("estimator.center_bias_max_range_m", 100.0);
    config.radial_bias_intercept_m = declare_parameter<double>(
        "estimator.radial_bias_intercept_m", -0.9048396155951788);
    config.radial_bias_slope = declare_parameter<double>(
        "estimator.radial_bias_slope", 0.007439964410256283);
    config.tangential_bias_intercept_m = declare_parameter<double>(
        "estimator.tangential_bias_intercept_m", -0.11638297193265519);
    config.tangential_bias_slope = declare_parameter<double>(
        "estimator.tangential_bias_slope", 0.02439289343425735);
    config.strong_variance_bias_bypass_enabled = declare_parameter<bool>(
        "estimator.strong_variance_bias_bypass_enabled", true);
    const auto strong_variance_minimum_point_count =
        declare_parameter<std::int64_t>(
            "estimator.strong_variance_bias_bypass_minimum_point_count", 100);
    if (strong_variance_minimum_point_count < 1) {
      throw std::invalid_argument(
          "strong variance bias-bypass point count must be positive");
    }
    config.strong_variance_bias_bypass_minimum_point_count =
        static_cast<std::size_t>(strong_variance_minimum_point_count);
    config.strong_variance_bias_bypass_minimum_gap_ratio =
        declare_parameter<double>(
            "estimator.strong_variance_bias_bypass_minimum_gap_ratio", 0.05);
    config.strong_variance_bias_bypass_minimum_observed_length_m =
        declare_parameter<double>(
            "estimator.strong_variance_bias_bypass_minimum_observed_length_m",
            2.0);
    config.strong_variance_bias_bypass_minimum_observed_width_m =
        declare_parameter<double>(
            "estimator.strong_variance_bias_bypass_minimum_observed_width_m",
            1.0);
    estimator_config_ = config;
    oriented_iou_nms_enabled_ =
        declare_parameter<bool>("postprocess.oriented_iou_nms_enabled", true);
    oriented_iou_threshold_ =
        declare_parameter<double>("postprocess.oriented_iou_threshold", 0.10);
    final_pose_oriented_iou_nms_enabled_ = declare_parameter<bool>(
        "postprocess.final_pose_oriented_iou_nms_enabled", true);
    ego_footprint_filter_enabled_ = declare_parameter<bool>(
        "postprocess.ego_footprint_filter_enabled", true);
    ego_footprint_iou_threshold_ = declare_parameter<double>(
        "postprocess.ego_footprint_iou_threshold", 0.01);

    detections_topic_ = declare_parameter<std::string>(
        "outputs.detections_topic", "/lidar_detection/vehicle_detections");
    markers_topic_ = declare_parameter<std::string>(
        "outputs.markers_topic", "/lidar_detection/vehicle_detection_markers");
    ego_markers_topic_ = declare_parameter<std::string>(
        "outputs.ego_markers_topic", "/lidar_detection/ego_vehicle_markers");
    map_poses_topic_ = declare_parameter<std::string>(
        "outputs.map_poses_topic",
        "/lidar_detection/vehicle_detection_map_poses");
    diagnostics_topic_ = declare_parameter<std::string>(
        "outputs.diagnostics_topic",
        "/lidar_detection/vehicle_detection_diagnostics");
    latency_topic_ = declare_parameter<std::string>(
        "outputs.latency_topic",
        "/lidar_detection/vehicle_detection_latency_ms");
    total_latency_topic_ = declare_parameter<std::string>(
        "outputs.total_latency_topic",
        "/lidar_detection/vehicle_detection_total_latency_ms");

    const std::array<double, 12U> finite_positive{
        map_voxel_size_m_,
        map_bounds_tolerance_m_,
        map_conformance_median_max_m_,
        map_conformance_p95_max_m_,
        path_maximum_age_s_,
        ego_track_margin_m_,
        odometry_maximum_side_gap_s_,
        odometry_buffer_s_,
        odometry_wait_timeout_s_,
        estimator_config_.vehicle_length_m,
        estimator_config_.vehicle_width_m,
        estimator_config_.maximum_operating_range_m};
    if (!std::all_of(
            finite_positive.begin(), finite_positive.end(),
            [](double value) { return std::isfinite(value) && value > 0.0; })) {
      throw std::invalid_argument(
          "Stage B map/timing/dimension/operating-range parameters must be "
          "positive");
    }
    if (base_frame_.empty() || map_frame_.empty() || ego_child_frame_.empty()) {
      throw std::invalid_argument("Stage B frame parameters must not be empty");
    }
    if (!std::isfinite(oriented_iou_threshold_) ||
        oriented_iou_threshold_ <= 0.0 || oriented_iou_threshold_ > 1.0) {
      throw std::invalid_argument(
          "postprocess.oriented_iou_threshold must be in (0,1]");
    }
    if (!std::isfinite(ego_footprint_iou_threshold_) ||
        ego_footprint_iou_threshold_ < 0.0 ||
        ego_footprint_iou_threshold_ >= 1.0) {
      throw std::invalid_argument(
          "postprocess.ego_footprint_iou_threshold must be in [0,1)");
    }
    const std::array<double, 6U> finite_center_bias_parameters{
        estimator_config_.center_bias_min_range_m,
        estimator_config_.center_bias_max_range_m,
        estimator_config_.radial_bias_intercept_m,
        estimator_config_.radial_bias_slope,
        estimator_config_.tangential_bias_intercept_m,
        estimator_config_.tangential_bias_slope};
    if (!std::all_of(
            finite_center_bias_parameters.begin(),
            finite_center_bias_parameters.end(),
            [](double value) { return std::isfinite(value); }) ||
        estimator_config_.center_bias_min_range_m <= 0.0 ||
        estimator_config_.center_bias_max_range_m <=
            estimator_config_.center_bias_min_range_m) {
      throw std::invalid_argument(
          "estimator center-bias parameters must be finite with a positive "
          "increasing range");
    }
    if (!std::isfinite(estimator_config_.robust_size_trim_fraction) ||
        estimator_config_.robust_size_trim_fraction <= 0.0 ||
        estimator_config_.robust_size_trim_fraction >= 0.5 ||
        !std::isfinite(estimator_config_.robust_size_hard_cap_scale) ||
        estimator_config_.robust_size_hard_cap_scale <= 1.0) {
      throw std::invalid_argument(
          "estimator robust-size trim must be in (0,0.5) and hard cap above "
          "one");
    }
    if (estimator_config_.offline_reference_bias_correction_enabled &&
        !estimator_config_.soft_boundary_center_enabled) {
      throw std::invalid_argument(
          "offline-reference bias requires the soft boundary center");
    }
    if (!std::isfinite(
            estimator_config_.strong_variance_bias_bypass_minimum_gap_ratio) ||
        estimator_config_.strong_variance_bias_bypass_minimum_gap_ratio <
            0.0 ||
        estimator_config_.strong_variance_bias_bypass_minimum_gap_ratio >
            1.0 ||
        !std::isfinite(
            estimator_config_
                .strong_variance_bias_bypass_minimum_observed_length_m) ||
        estimator_config_
                .strong_variance_bias_bypass_minimum_observed_length_m <=
            0.0 ||
        !std::isfinite(
            estimator_config_
                .strong_variance_bias_bypass_minimum_observed_width_m) ||
        estimator_config_
                .strong_variance_bias_bypass_minimum_observed_width_m <=
            0.0) {
      throw std::invalid_argument(
          "strong-variance bias-bypass thresholds must be finite and valid");
    }
  }

  void validate_fixed_map() const {
    if (map_sha256_expected_ != kExpectedMapSha256 ||
        map_sha256_actual_ != kExpectedMapSha256) {
      throw std::runtime_error(
          "fixed map SHA-256 changed; refusing an unverified map");
    }
    const auto &stats = map_index_.stats();
    if (stats.raw_point_count != kExpectedMapPoints) {
      throw std::runtime_error(
          "fixed map point count changed; refusing an unverified map");
    }
    const std::array<double, 6U> actual{
        stats.raw_bounds.min_x, stats.raw_bounds.min_y, stats.raw_bounds.min_z,
        stats.raw_bounds.max_x, stats.raw_bounds.max_y, stats.raw_bounds.max_z};
    for (std::size_t index = 0U; index < actual.size(); ++index) {
      if (std::abs(actual[index] - kExpectedMapBounds[index]) >
          map_bounds_tolerance_m_) {
        throw std::runtime_error(
            "fixed map bounds changed; refusing an unverified map");
      }
    }
  }

  void create_publishers() {
    detections_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        detections_topic_, rclcpp::QoS(10U).reliable());
    markers_publisher_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        markers_topic_, rclcpp::QoS(2U).reliable());
    ego_markers_publisher_ =
        create_publisher<visualization_msgs::msg::MarkerArray>(
            ego_markers_topic_, rclcpp::QoS(2U).reliable());
    map_poses_publisher_ = create_publisher<geometry_msgs::msg::PoseArray>(
        map_poses_topic_, rclcpp::QoS(10U).reliable());
    diagnostics_publisher_ =
        create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            diagnostics_topic_, rclcpp::QoS(20U).reliable());
    latency_publisher_ = create_publisher<std_msgs::msg::Float64>(
        latency_topic_, rclcpp::QoS(20U).reliable());
    total_latency_publisher_ = create_publisher<std_msgs::msg::Float64>(
        total_latency_topic_, rclcpp::QoS(20U).reliable());
  }

  void create_subscriptions() {
    cloud_subscription_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        input_topic_, rclcpp::QoS(8U).reliable(),
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) {
          receive_cloud(std::move(cloud));
        });
    odometry_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        odometry_topic_, rclcpp::QoS(rclcpp::KeepLast(1000U)).reliable(),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr odometry) {
          receive_odometry(*odometry);
        });
    // Match race_common's reliable/transient-local boundary publisher so a
    // detector started after the publisher still receives the latched model.
    const auto path_qos = rclcpp::QoS(10U).reliable().transient_local();
    actual_path_subscription_ = create_subscription<nav_msgs::msg::Path>(
        actual_path_topic_, path_qos,
        [this](nav_msgs::msg::Path::ConstSharedPtr path) {
          receive_path(PathKind::kActual, std::move(path));
        });
    left_path_subscription_ = create_subscription<nav_msgs::msg::Path>(
        left_path_topic_, path_qos,
        [this](nav_msgs::msg::Path::ConstSharedPtr path) {
          receive_path(PathKind::kLeft, std::move(path));
        });
    right_path_subscription_ = create_subscription<nav_msgs::msg::Path>(
        right_path_topic_, path_qos,
        [this](nav_msgs::msg::Path::ConstSharedPtr path) {
          receive_path(PathKind::kRight, std::move(path));
        });
  }

  void create_finalize_service() {
    finalize_replay_window_service_ = create_service<std_srvs::srv::Trigger>(
        "/laguna_vehicle_detection/finalize_replay_window",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
          finalize_replay_window(*response);
        });
  }

  void observe_replay_input() {
    last_replay_input_arrival_ = Clock::now();
    finalized_replay_window_state_.reset();
  }

  void finalize_replay_window(std_srvs::srv::Trigger::Response &response) {
    if (finalized_replay_window_state_.has_value()) {
      response.success = finalized_replay_window_state_->success;
      response.message = vehicle_detection_finalize_state_json(
          *finalized_replay_window_state_);
      return;
    }

    VehicleDetectionFinalizeState state;
    state.quiet =
        last_replay_input_arrival_.has_value() &&
        Clock::now() - *last_replay_input_arrival_ >= kFinalizeQuietPeriod;
    state.pending_before = pending_clouds_.size();
    if (state.quiet) {
      const auto drain = drain_pending_clouds(true);
      state.forced_without_pose = drain.forced_without_pose;
    }
    state.pending_after = pending_clouds_.size();
    state.input_clouds = counters_.input_clouds;
    state.processed_frames = counters_.processed_frames;
    state.no_pose_frames = counters_.no_pose_frames;
    state.output_frames = counters_.output_frames;
    state.closed = state.quiet && state.pending_after == 0U;
    state.success = state.closed;
    if (state.closed) {
      finalized_replay_window_state_ = state;
    }
    response.success = state.success;
    response.message = vehicle_detection_finalize_state_json(state);
  }

  void receive_odometry(const nav_msgs::msg::Odometry &message) {
    observe_replay_input();
    (void)observe_ros_time();
    ++counters_.odometry_messages;
    if (normalize_frame(message.header.frame_id) !=
            normalize_frame(map_frame_) ||
        normalize_frame(message.child_frame_id) !=
            normalize_frame(ego_child_frame_)) {
      ++counters_.odometry_frame_errors;
      return;
    }
    const Pose2d pose{message.pose.pose.position.x,
                      message.pose.pose.position.y,
                      quaternion_yaw(message.pose.pose.orientation)};
    if (!std::isfinite(pose.x) || !std::isfinite(pose.y) ||
        !std::isfinite(pose.yaw)) {
      ++counters_.odometry_frame_errors;
      return;
    }
    const TimedPose2d timed{stamp_ns(message.header.stamp), pose};
    if (!odometry_buffer_.empty() &&
        timed.stamp_ns < odometry_buffer_.back().stamp_ns) {
      const auto position = std::upper_bound(
          odometry_buffer_.begin(), odometry_buffer_.end(), timed.stamp_ns,
          [](std::int64_t stamp, const TimedPose2d &sample) {
            return stamp < sample.stamp_ns;
          });
      odometry_buffer_.insert(position, timed);
    } else {
      odometry_buffer_.push_back(timed);
    }
    const auto horizon_ns =
        static_cast<std::int64_t>(std::llround(odometry_buffer_s_ * 1.0e9));
    while (!odometry_buffer_.empty() &&
           odometry_buffer_.back().stamp_ns -
                   odometry_buffer_.front().stamp_ns >
               horizon_ns) {
      odometry_buffer_.pop_front();
    }
    drain_pending_clouds(false);
  }

  void receive_path(PathKind kind, nav_msgs::msg::Path::ConstSharedPtr path) {
    observe_replay_input();
    (void)observe_ros_time();
    ++counters_.path_messages;
    const auto semantic_stamp = stamp_ns(path->header.stamp);
    auto &triplet = pending_paths_[semantic_stamp];
    switch (kind) {
    case PathKind::kActual:
      triplet.actual = std::move(path);
      break;
    case PathKind::kLeft:
      triplet.left = std::move(path);
      break;
    case PathKind::kRight:
      triplet.right = std::move(path);
      break;
    }
    if (triplet.actual && triplet.left && triplet.right) {
      try_activate_path(semantic_stamp, triplet);
      pending_paths_.erase(semantic_stamp);
    }
    while (pending_paths_.size() > 8U) {
      pending_paths_.erase(pending_paths_.begin());
    }
  }

  static std::vector<Point2d> planar_path(const nav_msgs::msg::Path &path,
                                          const std::string &expected_frame) {
    if (normalize_frame(path.header.frame_id) !=
        normalize_frame(expected_frame)) {
      throw std::invalid_argument("track Path frame must be map");
    }
    std::vector<Point2d> output;
    output.reserve(path.poses.size());
    for (const auto &pose : path.poses) {
      const Point2d point{pose.pose.position.x, pose.pose.position.y};
      if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
        throw std::invalid_argument("track Path contains non-finite XY");
      }
      output.push_back(point);
    }
    return output;
  }

  void try_activate_path(std::int64_t semantic_stamp,
                         const PathTriplet &triplet) {
    try {
      const auto actual = planar_path(*triplet.actual, map_frame_);
      const auto left = planar_path(*triplet.left, map_frame_);
      const auto right = planar_path(*triplet.right, map_frame_);
      if (actual.size() != left.size() || left.size() != right.size() ||
          actual.size() < 3U) {
        throw std::invalid_argument(
            "timestamp-paired actual/left/right Paths differ in size");
      }

      TrackSurfaceModel candidate;
      candidate.set_boundaries(left, right);
      if (!candidate.closed()) {
        throw std::invalid_argument("track Path is not closed");
      }
      std::vector<double> map_distances;
      map_distances.reserve(actual.size());
      for (const auto &point : actual) {
        map_distances.push_back(
            map_index_.nearest_xy_distance(point.x, point.y));
      }
      const double median = percentile(map_distances, 0.50);
      const double p95 = percentile(map_distances, 0.95);
      if (median > map_conformance_median_max_m_ ||
          p95 > map_conformance_p95_max_m_) {
        throw std::invalid_argument(
            "track-to-master identity conformance failed");
      }

      auto model = std::make_unique<TimedTrackModel>();
      model->stamp_ns = semantic_stamp;
      model->point_count = actual.size();
      model->map_conformance_median_m = median;
      model->map_conformance_p95_m = p95;
      model->surface = std::move(candidate);
      model->estimator = std::make_unique<VehiclePoseEstimator>(
          estimator_config_, &model->surface, [this](double x, double y) {
            return map_index_.nearest_xy_distance(x, y);
          });
      track_models_[semantic_stamp] = std::move(model);
      while (track_models_.size() > 8U) {
        track_models_.erase(track_models_.begin());
      }
      ++counters_.path_models_accepted;
      RCLCPP_INFO(get_logger(),
                  "Accepted paired track model stamp %.9f, points %zu, "
                  "fixed-map XY median/p95 %.3f/%.3f m",
                  static_cast<double>(semantic_stamp) / 1.0e9, actual.size(),
                  median, p95);
    } catch (const std::exception &error) {
      ++counters_.path_models_rejected;
      RCLCPP_ERROR(get_logger(), "Rejected paired track model at %.9f: %s",
                   static_cast<double>(semantic_stamp) / 1.0e9, error.what());
    }
  }

  const TimedTrackModel *track_model_at_or_before(std::int64_t stamp) const {
    auto iterator = track_models_.upper_bound(stamp);
    if (iterator == track_models_.begin()) {
      return nullptr;
    }
    --iterator;
    return iterator->second.get();
  }

  std::optional<Pose2d> interpolated_ego(std::int64_t cloud_stamp_ns,
                                         double &before_gap_s,
                                         double &after_gap_s) const {
    const std::vector<TimedPose2d> samples(odometry_buffer_.begin(),
                                           odometry_buffer_.end());
    const auto interpolation = interpolate_pose2d(samples, cloud_stamp_ns,
                                                  odometry_maximum_side_gap_s_);
    before_gap_s = interpolation.before_gap_s;
    after_gap_s = interpolation.after_gap_s;
    if (!interpolation.valid) {
      return std::nullopt;
    }
    return interpolation.pose;
  }

  void receive_cloud(sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) {
    observe_replay_input();
    const auto received_ros_ns = observe_ros_time();
    ++counters_.input_clouds;
    const auto received_at = Clock::now();
    const auto cloud_stamp_ns = stamp_ns(cloud->header.stamp);
    const auto *track_model = track_model_at_or_before(cloud_stamp_ns);
    const double path_age_s =
        track_model == nullptr
            ? std::numeric_limits<double>::infinity()
            : static_cast<double>(cloud_stamp_ns - track_model->stamp_ns) /
                  1.0e9;
    if (track_model == nullptr || path_age_s > path_maximum_age_s_) {
      process_cloud(*cloud, received_at);
      return;
    }

    PendingCloud pending{std::move(cloud), received_at, received_ros_ns};
    const auto position = std::upper_bound(
        pending_clouds_.begin(), pending_clouds_.end(), cloud_stamp_ns,
        [](std::int64_t stamp, const PendingCloud &candidate) {
          return stamp < stamp_ns(candidate.cloud->header.stamp);
        });
    pending_clouds_.insert(position, std::move(pending));
    counters_.maximum_pending_cloud_depth =
        std::max(counters_.maximum_pending_cloud_depth, pending_clouds_.size());
    while (pending_clouds_.size() > pending_cloud_queue_size_) {
      auto overflow = std::move(pending_clouds_.front());
      pending_clouds_.pop_front();
      ++counters_.pending_cloud_overflows;
      process_cloud(*overflow.cloud, overflow.received_at);
    }
    drain_pending_clouds(false);
  }

  PendingCloudDrainResult drain_pending_clouds(bool force) {
    PendingCloudDrainResult result;
    const auto now_ros_ns = observe_ros_time();
    const auto timeout_ns = static_cast<std::int64_t>(
        std::llround(odometry_wait_timeout_s_ * 1.0e9));
    while (!pending_clouds_.empty()) {
      const auto &front = pending_clouds_.front();
      const auto cloud_stamp_ns = stamp_ns(front.cloud->header.stamp);
      double before_gap_s = std::numeric_limits<double>::infinity();
      double after_gap_s = std::numeric_limits<double>::infinity();
      const bool ego_interpolation_valid =
          interpolated_ego(cloud_stamp_ns, before_gap_s, after_gap_s)
              .has_value();
      const bool timed_out = now_ros_ns >= front.received_ros_ns &&
                             now_ros_ns - front.received_ros_ns >= timeout_ns;
      const auto action =
          pending_cloud_action(ego_interpolation_valid, timed_out, force);
      if (action == PendingCloudAction::kWait) {
        break;
      }
      auto ready = std::move(pending_clouds_.front());
      pending_clouds_.pop_front();
      account_pending_cloud_action(result, action);
      if (action == PendingCloudAction::kProcessTimedOutWithoutPose) {
        ++counters_.odometry_wait_timeouts;
      }
      process_cloud(*ready.cloud, ready.received_at);
    }
    return result;
  }

  std::int64_t observe_ros_time() {
    const auto current_ns = now().nanoseconds();
    const auto previous_ns = replay_epoch_guard_.last_ros_time_ns();
    if (replay_epoch_guard_.observe(current_ns) ==
        ReplayTimeObservation::kBackwardJump) {
      auto pending = std::move(pending_clouds_);
      pending_clouds_.clear();
      odometry_buffer_.clear();
      pending_paths_.clear();
      track_models_.clear();
      ++counters_.ros_time_epoch_resets;
      while (!pending.empty()) {
        auto cloud = std::move(pending.front());
        pending.pop_front();
        ++counters_.pending_clouds_finalized_on_epoch_reset;
        process_cloud(*cloud.cloud, cloud.received_at);
      }
      publish_epoch_reset_cleanup();
      RCLCPP_WARN(
          get_logger(),
          "ROS time moved backward from %.9f to %.9f; finalized pending "
          "clouds and cleared temporal odometry/track-path state",
          static_cast<double>(*previous_ns) / 1.0e9,
          static_cast<double>(current_ns) / 1.0e9);
    }
    return current_ns;
  }

  void publish_epoch_reset_cleanup() {
    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = base_frame_;
    markers_publisher_->publish(make_markers(header, {}));
    ego_markers_publisher_->publish(make_ego_markers(header, std::nullopt));

    geometry_msgs::msg::PoseArray poses;
    poses.header = header;
    poses.header.frame_id = map_frame_;
    map_poses_publisher_->publish(poses);
  }

  void process_cloud(const sensor_msgs::msg::PointCloud2 &cloud,
                     Clock::time_point received_at) {
    const auto processing_start = Clock::now();
    const double odometry_wait_ms = std::chrono::duration<double, std::milli>(
                                        processing_start - received_at)
                                        .count();
    const auto cloud_stamp_ns = stamp_ns(cloud.header.stamp);
    VehiclePoseEstimationResult estimation;
    StageAClusterAdapterStats adapter_stats;
    double path_age_s = std::numeric_limits<double>::infinity();
    std::int64_t selected_path_stamp_ns = 0;
    std::size_t selected_path_points = 0U;
    double selected_map_conformance_median_m =
        std::numeric_limits<double>::infinity();
    double selected_map_conformance_p95_m =
        std::numeric_limits<double>::infinity();
    double odom_before_gap_s = std::numeric_limits<double>::infinity();
    double odom_after_gap_s = std::numeric_limits<double>::infinity();
    std::optional<Pose2d> ego;
    std::string outcome{"processed"};
    std::uint8_t level = DiagnosticStatus::OK;

    try {
      if (normalize_frame(cloud.header.frame_id) !=
          normalize_frame(base_frame_)) {
        ++counters_.frame_errors;
        outcome = "input frame mismatch";
        level = DiagnosticStatus::ERROR;
      } else {
        ego = interpolated_ego(cloud_stamp_ns, odom_before_gap_s,
                               odom_after_gap_s);
      }
      if (level != DiagnosticStatus::ERROR && track_models_.empty()) {
        ++counters_.no_track_frames;
        outcome = "no timestamp-paired track model";
        level = DiagnosticStatus::WARN;
      } else if (level != DiagnosticStatus::ERROR) {
        const auto *track_model = track_model_at_or_before(cloud_stamp_ns);
        if (track_model == nullptr) {
          ++counters_.stale_track_frames;
          outcome = "no causal track model";
          level = DiagnosticStatus::WARN;
        } else {
          selected_path_stamp_ns = track_model->stamp_ns;
          selected_path_points = track_model->point_count;
          selected_map_conformance_median_m =
              track_model->map_conformance_median_m;
          selected_map_conformance_p95_m = track_model->map_conformance_p95_m;
          path_age_s =
              static_cast<double>(cloud_stamp_ns - selected_path_stamp_ns) /
              1.0e9;
          if (path_age_s > path_maximum_age_s_) {
            ++counters_.stale_track_frames;
            outcome = "track model stale";
            level = DiagnosticStatus::WARN;
          } else {
            if (!ego.has_value()) {
              ++counters_.no_pose_frames;
              outcome = "ego pose interpolation unavailable";
              level = DiagnosticStatus::WARN;
            } else {
              const auto ego_track = track_model->surface.project(
                  Point2d{ego->x, ego->y}, ego_track_margin_m_);
              if (!ego_track.valid || !ego_track.inside) {
                ++counters_.ego_outside_track_frames;
                outcome = "ego outside active track surface";
                level = DiagnosticStatus::WARN;
              } else {
                const auto adapted = cluster_adapter_.adapt(cloud);
                adapter_stats = adapted.stats;
                estimation =
                    track_model->estimator->estimate(adapted.clusters, *ego);
                estimation.stats.duplicate_suppression_candidates =
                    estimation.detections.size();
                if (oriented_iou_nms_enabled_) {
                  estimation.detections = suppress_duplicate_detections(
                      estimation.detections, estimator_config_.vehicle_length_m,
                      estimator_config_.vehicle_width_m,
                      oriented_iou_threshold_,
                      &estimation.stats.duplicate_suppressed);
                }
                estimation.stats.soft_boundary_centers_applied =
                    estimator_config_.soft_boundary_center_enabled
                        ? estimation.detections.size()
                        : 0U;
                std::vector<Point2d> hard_centers;
                hard_centers.reserve(estimation.detections.size());
                for (const auto &detection : estimation.detections) {
                  hard_centers.push_back(Point2d{detection.pose_in_base.x,
                                                 detection.pose_in_base.y});
                }
                estimation.stats.offline_reference_bias_corrections_applied =
                    track_model->estimator->finalize_retained_detections(
                        estimation.detections, *ego);
                for (std::size_t index = 0U;
                     index < estimation.detections.size(); ++index) {
                  const double shift_m =
                      std::hypot(estimation.detections[index].pose_in_base.x -
                                     hard_centers[index].x,
                                 estimation.detections[index].pose_in_base.y -
                                     hard_centers[index].y);
                  estimation.stats.operational_center_shift_sum_m += shift_m;
                  estimation.stats.operational_center_shift_max_m =
                      std::max(
                          estimation.stats.operational_center_shift_max_m,
                          shift_m);
                }
                estimation.stats.ego_footprint_candidates =
                    estimation.detections.size();
                if (ego_footprint_filter_enabled_) {
                  estimation.detections = filter_ego_footprint_overlaps(
                      estimation.detections,
                      Pose2d{estimator_config_.ego_rear_to_cg_x_m, 0.0, 0.0},
                      estimator_config_.vehicle_length_m,
                      estimator_config_.vehicle_width_m,
                      ego_footprint_iou_threshold_,
                      &estimation.stats.ego_footprint_filtered);
                }
                estimation.stats.final_pose_duplicate_suppression_candidates =
                    estimation.detections.size();
                if (final_pose_oriented_iou_nms_enabled_) {
                  estimation.detections = suppress_duplicate_detections(
                      estimation.detections,
                      estimator_config_.vehicle_length_m,
                      estimator_config_.vehicle_width_m,
                      oriented_iou_threshold_,
                      &estimation.stats.final_pose_duplicate_suppressed);
                }
                estimation.stats.strong_variance_bias_bypasses =
                    static_cast<std::size_t>(std::count_if(
                        estimation.detections.begin(),
                        estimation.detections.end(),
                        [](const VehicleDetection2d &detection) {
                          return detection.strong_variance_bias_bypassed;
                        }));
                ++counters_.processed_frames;
                counters_.duplicate_suppression_candidates +=
                    estimation.stats.duplicate_suppression_candidates;
                counters_.duplicate_suppressed +=
                    estimation.stats.duplicate_suppressed;
                counters_.final_pose_duplicate_suppression_candidates +=
                    estimation.stats
                        .final_pose_duplicate_suppression_candidates;
                counters_.final_pose_duplicate_suppressed +=
                    estimation.stats.final_pose_duplicate_suppressed;
                counters_.ego_footprint_candidates +=
                    estimation.stats.ego_footprint_candidates;
                counters_.ego_footprint_filtered +=
                    estimation.stats.ego_footprint_filtered;
                counters_.operating_range_rejected +=
                    estimation.stats.rejected_operating_range;
                counters_.robust_size_accepted +=
                    estimation.stats.accepted_robust_size;
                counters_.soft_boundary_centers_applied +=
                    estimation.stats.soft_boundary_centers_applied;
                counters_.offline_reference_bias_corrections_applied +=
                    estimation.stats
                        .offline_reference_bias_corrections_applied;
                counters_.strong_variance_bias_bypasses +=
                    estimation.stats.strong_variance_bias_bypasses;
                counters_.operational_center_shift_sum_m +=
                    estimation.stats.operational_center_shift_sum_m;
                counters_.operational_center_shift_max_m =
                    std::max(counters_.operational_center_shift_max_m,
                             estimation.stats.operational_center_shift_max_m);
                counters_.detections += estimation.detections.size();
                counters_.reference_selected +=
                    estimation.stats.reference_selected;
                counters_.variance_selected +=
                    estimation.stats.variance_selected;
              }
            }
          }
        }
      }
    } catch (const std::exception &error) {
      ++counters_.processing_errors;
      outcome = error.what();
      level = DiagnosticStatus::ERROR;
      RCLCPP_ERROR(get_logger(), "Stage B frame failed: %s", error.what());
    }

    // One output per Stage A algorithm cloud, including an empty 2D array.
    publish_outputs(cloud.header, estimation.detections, ego);
    ++counters_.output_frames;
    const auto processing_finish = Clock::now();
    const double latency_ms = std::chrono::duration<double, std::milli>(
                                  processing_finish - processing_start)
                                  .count();
    const double total_latency_ms = std::chrono::duration<double, std::milli>(
                                        processing_finish - received_at)
                                        .count();
    counters_.maximum_latency_ms =
        std::max(counters_.maximum_latency_ms, latency_ms);
    counters_.maximum_total_latency_ms =
        std::max(counters_.maximum_total_latency_ms, total_latency_ms);
    std_msgs::msg::Float64 latency;
    latency.data = latency_ms;
    latency_publisher_->publish(latency);
    std_msgs::msg::Float64 total_latency;
    total_latency.data = total_latency_ms;
    total_latency_publisher_->publish(total_latency);
    publish_diagnostics(cloud.header, level, outcome, adapter_stats,
                        estimation.stats, selected_path_stamp_ns,
                        selected_path_points, selected_map_conformance_median_m,
                        selected_map_conformance_p95_m, path_age_s,
                        odom_before_gap_s, odom_after_gap_s, odometry_wait_ms,
                        latency_ms, total_latency_ms);
  }

  sensor_msgs::msg::PointCloud2 make_detection_cloud(
      const std_msgs::msg::Header &input_header,
      const std::vector<VehicleDetection2d> &detections) const {
    using sensor_msgs::msg::PointField;
    constexpr std::uint32_t kPointStep = 84U;
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header = input_header;
    cloud.header.frame_id = base_frame_;
    cloud.height = 1U;
    cloud.width = static_cast<std::uint32_t>(detections.size());
    cloud.fields = {
        point_field("x", 0U, PointField::FLOAT32),
        point_field("y", 4U, PointField::FLOAT32),
        point_field("z", 8U, PointField::FLOAT32),
        point_field("yaw", 12U, PointField::FLOAT32),
        point_field("length", 16U, PointField::FLOAT32),
        point_field("width", 20U, PointField::FLOAT32),
        point_field("map_x", 24U, PointField::FLOAT32),
        point_field("map_y", 28U, PointField::FLOAT32),
        point_field("map_yaw", 32U, PointField::FLOAT32),
        point_field("heading_source", 36U, PointField::UINT32),
        point_field("cluster_label", 40U, PointField::INT32),
        point_field("point_count", 44U, PointField::UINT32),
        point_field("reference_inliers", 48U, PointField::UINT32),
        point_field("variance_inliers", 52U, PointField::UINT32),
        point_field("variance_score", 56U, PointField::FLOAT32),
        point_field("observed_length", 60U, PointField::FLOAT32),
        point_field("observed_width", 64U, PointField::FLOAT32),
        point_field("map_support_distance", 68U, PointField::FLOAT32),
        point_field("track_lateral", 72U, PointField::FLOAT32),
        point_field("track_half_width", 76U, PointField::FLOAT32),
        point_field("measurement_time_offset_s", 80U, PointField::FLOAT32),
    };
    cloud.is_bigendian = false;
    cloud.point_step = kPointStep;
    cloud.row_step = cloud.point_step * cloud.width;
    cloud.data.resize(cloud.row_step);
    cloud.is_dense = true;
    for (std::size_t index = 0U; index < detections.size(); ++index) {
      auto *point = cloud.data.data() + index * kPointStep;
      const auto &detection = detections[index];
      write_value(point, 0U, static_cast<float>(detection.pose_in_base.x));
      write_value(point, 4U, static_cast<float>(detection.pose_in_base.y));
      write_value(point, 8U, 0.0F);
      write_value(point, 12U, static_cast<float>(detection.pose_in_base.yaw));
      write_value(point, 16U,
                  static_cast<float>(estimator_config_.vehicle_length_m));
      write_value(point, 20U,
                  static_cast<float>(estimator_config_.vehicle_width_m));
      write_value(point, 24U, static_cast<float>(detection.pose_in_map.x));
      write_value(point, 28U, static_cast<float>(detection.pose_in_map.y));
      write_value(point, 32U, static_cast<float>(detection.pose_in_map.yaw));
      write_value(point, 36U,
                  static_cast<std::uint32_t>(detection.heading_source));
      write_value(point, 40U, detection.cluster_label);
      write_value(point, 44U,
                  static_cast<std::uint32_t>(detection.point_count));
      write_value(point, 48U,
                  static_cast<std::uint32_t>(detection.reference_inliers));
      write_value(point, 52U,
                  static_cast<std::uint32_t>(detection.variance_inliers));
      write_value(point, 56U, static_cast<float>(detection.variance_score));
      write_value(point, 60U, static_cast<float>(detection.observed_length_m));
      write_value(point, 64U, static_cast<float>(detection.observed_width_m));
      write_value(point, 68U,
                  static_cast<float>(detection.map_support_distance_m));
      write_value(point, 72U, static_cast<float>(detection.track_lateral_m));
      write_value(point, 76U, static_cast<float>(detection.track_half_width_m));
      write_value(point, 80U,
                  static_cast<float>(detection.measurement_time_offset_s));
    }
    return cloud;
  }

  visualization_msgs::msg::MarkerArray
  make_markers(const std_msgs::msg::Header &input_header,
               const std::vector<VehicleDetection2d> &detections) const {
    visualization_msgs::msg::MarkerArray array;
    visualization_msgs::msg::Marker clear;
    clear.header = input_header;
    clear.header.frame_id = base_frame_;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    array.markers.push_back(clear);
    for (std::size_t index = 0U; index < detections.size(); ++index) {
      const auto &detection = detections[index];
      visualization_msgs::msg::Marker box;
      box.header = clear.header;
      box.ns = "stage_b_fixed_2d_box";
      box.id = static_cast<int>(index);
      box.type = visualization_msgs::msg::Marker::LINE_STRIP;
      box.action = visualization_msgs::msg::Marker::ADD;
      box.pose.orientation.w = 1.0;
      box.scale.x = 0.12;
      box.color.r =
          detection.heading_source == HeadingSource::kReference ? 0.1F : 1.0F;
      box.color.g =
          detection.heading_source == HeadingSource::kReference ? 0.8F : 0.3F;
      box.color.b = 0.2F;
      box.color.a = 1.0F;
      const double cosine = std::cos(detection.pose_in_base.yaw);
      const double sine = std::sin(detection.pose_in_base.yaw);
      const double half_length = 0.5 * estimator_config_.vehicle_length_m;
      const double half_width = 0.5 * estimator_config_.vehicle_width_m;
      const std::array<Point2d, 5U> corners{
          Point2d{half_length, half_width}, Point2d{half_length, -half_width},
          Point2d{-half_length, -half_width}, Point2d{-half_length, half_width},
          Point2d{half_length, half_width}};
      for (const auto &corner : corners) {
        geometry_msgs::msg::Point point;
        point.x =
            detection.pose_in_base.x + cosine * corner.x - sine * corner.y;
        point.y =
            detection.pose_in_base.y + sine * corner.x + cosine * corner.y;
        point.z = 0.0;
        box.points.push_back(point);
      }
      array.markers.push_back(box);

      visualization_msgs::msg::Marker heading;
      heading.header = clear.header;
      heading.ns = "stage_b_heading";
      heading.id = static_cast<int>(index);
      heading.type = visualization_msgs::msg::Marker::ARROW;
      heading.action = visualization_msgs::msg::Marker::ADD;
      heading.pose.position.x = detection.pose_in_base.x;
      heading.pose.position.y = detection.pose_in_base.y;
      heading.pose.position.z = 0.0;
      heading.pose.orientation = yaw_quaternion(detection.pose_in_base.yaw);
      heading.scale.x = 0.5 * estimator_config_.vehicle_length_m;
      heading.scale.y = 0.15;
      heading.scale.z = 0.15;
      heading.color = box.color;
      heading.color.a = 1.0F;
      array.markers.push_back(heading);
    }
    return array;
  }

  visualization_msgs::msg::MarkerArray
  make_ego_markers(const std_msgs::msg::Header &input_header,
                   const std::optional<Pose2d> &ego_cg_pose_in_map) const {
    visualization_msgs::msg::MarkerArray array;
    visualization_msgs::msg::Marker clear;
    clear.header = input_header;
    clear.header.frame_id = map_frame_;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    array.markers.push_back(clear);
    if (!ego_cg_pose_in_map.has_value()) {
      return array;
    }

    visualization_msgs::msg::Marker body;
    body.header = clear.header;
    body.ns = "ego_vehicle_body";
    body.id = 0;
    body.type = visualization_msgs::msg::Marker::LINE_LIST;
    body.action = visualization_msgs::msg::Marker::ADD;
    body.pose.position.x = ego_cg_pose_in_map->x;
    body.pose.position.y = ego_cg_pose_in_map->y;
    body.pose.orientation = yaw_quaternion(ego_cg_pose_in_map->yaw);
    body.scale.x = 0.12;
    body.color.r = 0.05F;
    body.color.g = 0.85F;
    body.color.b = 1.0F;
    body.color.a = 1.0F;

    const double half_length = 0.5 * estimator_config_.vehicle_length_m;
    const double half_width = 0.5 * estimator_config_.vehicle_width_m;
    constexpr double kBodyHeightM = 1.0;
    const std::array<std::array<double, 3U>, 8U> corners{{
        {{half_length, half_width, 0.0}},
        {{half_length, -half_width, 0.0}},
        {{-half_length, -half_width, 0.0}},
        {{-half_length, half_width, 0.0}},
        {{half_length, half_width, kBodyHeightM}},
        {{half_length, -half_width, kBodyHeightM}},
        {{-half_length, -half_width, kBodyHeightM}},
        {{-half_length, half_width, kBodyHeightM}},
    }};
    constexpr std::array<std::array<std::size_t, 2U>, 12U> edges{{
        {{0U, 1U}}, {{1U, 2U}}, {{2U, 3U}}, {{3U, 0U}},
        {{4U, 5U}}, {{5U, 6U}}, {{6U, 7U}}, {{7U, 4U}},
        {{0U, 4U}}, {{1U, 5U}}, {{2U, 6U}}, {{3U, 7U}},
    }};
    body.points.reserve(2U * edges.size());
    for (const auto &edge : edges) {
      for (const auto index : edge) {
        geometry_msgs::msg::Point point;
        point.x = corners[index][0U];
        point.y = corners[index][1U];
        point.z = corners[index][2U];
        body.points.push_back(point);
      }
    }
    array.markers.push_back(std::move(body));

    visualization_msgs::msg::Marker heading;
    heading.header = clear.header;
    heading.ns = "ego_vehicle_heading";
    heading.id = 0;
    heading.type = visualization_msgs::msg::Marker::ARROW;
    heading.action = visualization_msgs::msg::Marker::ADD;
    heading.pose.position.x = ego_cg_pose_in_map->x;
    heading.pose.position.y = ego_cg_pose_in_map->y;
    heading.pose.position.z = 0.5 * kBodyHeightM;
    heading.pose.orientation = yaw_quaternion(ego_cg_pose_in_map->yaw);
    heading.scale.x = 0.5 * estimator_config_.vehicle_length_m;
    heading.scale.y = 0.18;
    heading.scale.z = 0.18;
    heading.color.r = 0.05F;
    heading.color.g = 0.85F;
    heading.color.b = 1.0F;
    heading.color.a = 1.0F;
    array.markers.push_back(std::move(heading));

    visualization_msgs::msg::Marker label;
    label.header = clear.header;
    label.ns = "ego_vehicle_label";
    label.id = 0;
    label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    label.action = visualization_msgs::msg::Marker::ADD;
    label.pose.position.x = ego_cg_pose_in_map->x;
    label.pose.position.y = ego_cg_pose_in_map->y;
    label.pose.position.z = kBodyHeightM + 0.8;
    label.pose.orientation.w = 1.0;
    label.scale.z = 0.7;
    label.color.r = 0.05F;
    label.color.g = 0.85F;
    label.color.b = 1.0F;
    label.color.a = 1.0F;
    label.text = "EGO";
    array.markers.push_back(std::move(label));
    return array;
  }

  geometry_msgs::msg::PoseArray
  make_map_poses(const std_msgs::msg::Header &input_header,
                 const std::vector<VehicleDetection2d> &detections) const {
    geometry_msgs::msg::PoseArray poses;
    poses.header = input_header;
    poses.header.frame_id = map_frame_;
    poses.poses.reserve(detections.size());
    for (const auto &detection : detections) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = detection.pose_in_map.x;
      pose.position.y = detection.pose_in_map.y;
      pose.position.z = 0.0;
      pose.orientation = yaw_quaternion(detection.pose_in_map.yaw);
      poses.poses.push_back(pose);
    }
    return poses;
  }

  void publish_outputs(const std_msgs::msg::Header &header,
                       const std::vector<VehicleDetection2d> &detections,
                       const std::optional<Pose2d> &ego_cg_pose_in_map) {
    detections_publisher_->publish(make_detection_cloud(header, detections));
    markers_publisher_->publish(make_markers(header, detections));
    ego_markers_publisher_->publish(
        make_ego_markers(header, ego_cg_pose_in_map));
    map_poses_publisher_->publish(make_map_poses(header, detections));
  }

  void publish_diagnostics(const std_msgs::msg::Header &header,
                           std::uint8_t level, const std::string &outcome,
                           const StageAClusterAdapterStats &adapter,
                           const VehiclePoseEstimationStats &estimation,
                           std::int64_t selected_path_stamp_ns,
                           std::size_t selected_path_points,
                           double selected_map_conformance_median_m,
                           double selected_map_conformance_p95_m,
                           double path_age_s, double odom_before_gap_s,
                           double odom_after_gap_s, double odometry_wait_ms,
                           double latency_ms, double total_latency_ms) {
    diagnostic_msgs::msg::DiagnosticArray message;
    message.header = header;
    message.header.frame_id = base_frame_;
    DiagnosticStatus status;
    status.name = "lidar_detection/vehicle_detection";
    status.hardware_id = "laguna_av24_three_lidar_2d";
    status.level = level;
    status.message = outcome;
    add_value(status, "input_clouds", value_string(counters_.input_clouds));
    add_value(status, "output_frames", value_string(counters_.output_frames));
    add_value(status, "processed_frames",
              value_string(counters_.processed_frames));
    add_value(status, "no_pose_frames", value_string(counters_.no_pose_frames));
    add_value(status, "no_track_frames",
              value_string(counters_.no_track_frames));
    add_value(status, "stale_track_frames",
              value_string(counters_.stale_track_frames));
    add_value(status, "ego_outside_track_frames",
              value_string(counters_.ego_outside_track_frames));
    add_value(status, "frame_errors", value_string(counters_.frame_errors));
    add_value(status, "processing_errors",
              value_string(counters_.processing_errors));
    add_value(status, "odometry_messages",
              value_string(counters_.odometry_messages));
    add_value(status, "odometry_frame_errors",
              value_string(counters_.odometry_frame_errors));
    add_value(status, "pending_cloud_depth",
              value_string(pending_clouds_.size()));
    add_value(status, "maximum_pending_cloud_depth",
              value_string(counters_.maximum_pending_cloud_depth));
    add_value(status, "odometry_wait_timeouts",
              value_string(counters_.odometry_wait_timeouts));
    add_value(status, "pending_cloud_overflows",
              value_string(counters_.pending_cloud_overflows));
    add_value(status, "ros_time_epoch_resets",
              value_string(counters_.ros_time_epoch_resets));
    add_value(status, "pending_clouds_discarded_on_epoch_reset",
              value_string(counters_.pending_clouds_discarded_on_epoch_reset));
    add_value(status, "pending_clouds_finalized_on_epoch_reset",
              value_string(counters_.pending_clouds_finalized_on_epoch_reset));
    add_value(status, "pending_timeout_clock", "ROS_TIME");
    add_value(status, "path_messages", value_string(counters_.path_messages));
    add_value(status, "path_models_accepted",
              value_string(counters_.path_models_accepted));
    add_value(status, "path_models_rejected",
              value_string(counters_.path_models_rejected));
    add_value(status, "active_path_stamp_ns",
              value_string(selected_path_stamp_ns));
    add_value(status, "active_path_points", value_string(selected_path_points));
    add_value(status, "track_models_buffered",
              value_string(track_models_.size()));
    add_value(status, "latest_path_stamp_ns",
              value_string(
                  track_models_.empty() ? 0 : track_models_.rbegin()->first));
    add_value(status, "track_model_age_s", value_string(path_age_s));
    add_value(status, "map_conformance_median_m",
              value_string(selected_map_conformance_median_m));
    add_value(status, "map_conformance_p95_m",
              value_string(selected_map_conformance_p95_m));
    add_value(status, "map_raw_points",
              value_string(map_index_.stats().raw_point_count));
    add_value(status, "map_planar_voxels",
              value_string(map_index_.stats().downsampled_point_count));
    add_value(status, "map_sha256", map_sha256_actual_);
    add_value(status, "odom_before_gap_s", value_string(odom_before_gap_s));
    add_value(status, "odom_after_gap_s", value_string(odom_after_gap_s));
    add_value(status, "input_cluster_points",
              value_string(adapter.cluster_points));
    add_value(status, "input_clusters", value_string(adapter.clusters));
    add_value(status, "rejected_too_few_points",
              value_string(estimation.rejected_too_few_points));
    add_value(status, "rejected_non_finite",
              value_string(estimation.rejected_non_finite));
    add_value(status, "operating_range_gate_origin",
              "laguna_adapter_not_paper_native");
    add_value(status, "operating_range_gate_policy",
              "raw_cluster_xy_centroid_radial_symmetric");
    add_value(status, "maximum_operating_range_m",
              value_string(estimator_config_.maximum_operating_range_m));
    add_value(status, "rejected_operating_range_frame",
              value_string(estimation.rejected_operating_range));
    add_value(status, "rejected_operating_range_total",
              value_string(counters_.operating_range_rejected));
    add_value(status, "rejected_size", value_string(estimation.rejected_size));
    add_value(status, "robust_size_gate_enabled",
              estimator_config_.robust_size_gate_enabled ? "true" : "false");
    add_value(status, "robust_size_quantile_method", "linear");
    add_value(status, "robust_size_trim_fraction",
              value_string(estimator_config_.robust_size_trim_fraction));
    add_value(status, "robust_size_hard_cap_scale",
              value_string(estimator_config_.robust_size_hard_cap_scale));
    add_value(status, "robust_size_accepted_frame",
              value_string(estimation.accepted_robust_size));
    add_value(status, "robust_size_accepted_total",
              value_string(counters_.robust_size_accepted));
    add_value(status, "rejected_track",
              value_string(estimation.rejected_track));
    add_value(status, "rejected_pose_fit",
              value_string(estimation.rejected_pose_fit));
    add_value(status, "reference_selected_frame",
              value_string(estimation.reference_selected));
    add_value(status, "variance_selected_frame",
              value_string(estimation.variance_selected));
    add_value(status, "duplicate_suppression_enabled",
              oriented_iou_nms_enabled_ ? "true" : "false");
    add_value(status, "duplicate_suppression_policy",
              "fixed_planar_oriented_iou");
    add_value(status, "duplicate_oriented_iou_threshold",
              value_string(oriented_iou_threshold_));
    add_value(status, "duplicate_suppression_candidates_frame",
              value_string(estimation.duplicate_suppression_candidates));
    add_value(status, "duplicate_suppressed_frame",
              value_string(estimation.duplicate_suppressed));
    add_value(status, "duplicate_suppression_candidates_total",
              value_string(counters_.duplicate_suppression_candidates));
    add_value(status, "duplicate_suppressed_total",
              value_string(counters_.duplicate_suppressed));
    add_value(status, "final_pose_duplicate_suppression_enabled",
              final_pose_oriented_iou_nms_enabled_ ? "true" : "false");
    add_value(status, "final_pose_duplicate_suppression_policy",
              "fixed_planar_oriented_iou_after_final_pose");
    add_value(
        status, "final_pose_duplicate_suppression_candidates_frame",
        value_string(estimation.final_pose_duplicate_suppression_candidates));
    add_value(status, "final_pose_duplicate_suppressed_frame",
              value_string(estimation.final_pose_duplicate_suppressed));
    add_value(
        status, "final_pose_duplicate_suppression_candidates_total",
        value_string(counters_.final_pose_duplicate_suppression_candidates));
    add_value(status, "final_pose_duplicate_suppressed_total",
              value_string(counters_.final_pose_duplicate_suppressed));
    add_value(status, "ego_footprint_filter_enabled",
              ego_footprint_filter_enabled_ ? "true" : "false");
    add_value(status, "ego_footprint_filter_policy",
              "fixed_base_link_vehicle_footprint");
    add_value(status, "ego_footprint_iou_threshold",
              value_string(ego_footprint_iou_threshold_));
    add_value(status, "ego_footprint_candidates_frame",
              value_string(estimation.ego_footprint_candidates));
    add_value(status, "ego_footprint_filtered_frame",
              value_string(estimation.ego_footprint_filtered));
    add_value(status, "ego_footprint_candidates_total",
              value_string(counters_.ego_footprint_candidates));
    add_value(status, "ego_footprint_filtered_total",
              value_string(counters_.ego_footprint_filtered));
    add_value(status, "soft_boundary_center_policy",
              "inverse_l2_boundary_evidence_after_hard_nms");
    add_value(status, "soft_boundary_center_enabled",
              estimator_config_.soft_boundary_center_enabled ? "true"
                                                              : "false");
    add_value(status, "soft_boundary_centers_applied_frame",
              value_string(estimation.soft_boundary_centers_applied));
    add_value(status, "soft_boundary_centers_applied_total",
              value_string(counters_.soft_boundary_centers_applied));
    add_value(status, "offline_reference_bias_correction_enabled",
              estimator_config_.offline_reference_bias_correction_enabled
                  ? "true"
                  : "false");
    add_value(status, "offline_reference_bias_model",
              "radial_tangential_linear_range");
    add_value(status, "offline_reference_bias_range_policy",
              "smoothstep_from_origin_then_clamped_fit_range");
    add_value(status, "center_bias_min_range_m",
              value_string(estimator_config_.center_bias_min_range_m));
    add_value(status, "center_bias_max_range_m",
              value_string(estimator_config_.center_bias_max_range_m));
    add_value(status, "radial_bias_intercept_m",
              value_string(estimator_config_.radial_bias_intercept_m));
    add_value(status, "radial_bias_slope",
              value_string(estimator_config_.radial_bias_slope));
    add_value(status, "tangential_bias_intercept_m",
              value_string(estimator_config_.tangential_bias_intercept_m));
    add_value(status, "tangential_bias_slope",
              value_string(estimator_config_.tangential_bias_slope));
    add_value(
        status, "offline_reference_bias_corrections_applied_frame",
        value_string(
            estimation.offline_reference_bias_corrections_applied));
    add_value(
        status, "offline_reference_bias_corrections_applied_total",
        value_string(
            counters_.offline_reference_bias_corrections_applied));
    add_value(status, "strong_variance_bias_bypass_enabled",
              estimator_config_.strong_variance_bias_bypass_enabled ? "true"
                                                                    : "false");
    add_value(
        status, "strong_variance_bias_bypass_minimum_point_count",
        value_string(
            estimator_config_.strong_variance_bias_bypass_minimum_point_count));
    add_value(
        status, "strong_variance_bias_bypass_minimum_gap_ratio",
        value_string(
            estimator_config_.strong_variance_bias_bypass_minimum_gap_ratio));
    add_value(status, "strong_variance_bias_bypass_minimum_observed_length_m",
              value_string(
                  estimator_config_
                      .strong_variance_bias_bypass_minimum_observed_length_m));
    add_value(status, "strong_variance_bias_bypass_minimum_observed_width_m",
              value_string(
                  estimator_config_
                      .strong_variance_bias_bypass_minimum_observed_width_m));
    add_value(status, "strong_variance_bias_bypasses_frame",
              value_string(estimation.strong_variance_bias_bypasses));
    add_value(status, "strong_variance_bias_bypasses_total",
              value_string(counters_.strong_variance_bias_bypasses));
    const double frame_mean_center_shift_m =
        estimation.soft_boundary_centers_applied == 0U
            ? 0.0
            : estimation.operational_center_shift_sum_m /
                  static_cast<double>(
                      estimation.soft_boundary_centers_applied);
    const double total_mean_center_shift_m =
        counters_.soft_boundary_centers_applied == 0U
            ? 0.0
            : counters_.operational_center_shift_sum_m /
                  static_cast<double>(
                      counters_.soft_boundary_centers_applied);
    add_value(status, "operational_center_shift_mean_frame_m",
              value_string(frame_mean_center_shift_m));
    add_value(status, "operational_center_shift_max_frame_m",
              value_string(estimation.operational_center_shift_max_m));
    add_value(status, "operational_center_shift_mean_total_m",
              value_string(total_mean_center_shift_m));
    add_value(status, "operational_center_shift_max_total_m",
              value_string(counters_.operational_center_shift_max_m));
    add_value(status, "detections_total", value_string(counters_.detections));
    add_value(status, "reference_selected_total",
              value_string(counters_.reference_selected));
    add_value(status, "variance_selected_total",
              value_string(counters_.variance_selected));
    add_value(status, "latency_ms", value_string(latency_ms));
    add_value(status, "maximum_latency_ms",
              value_string(counters_.maximum_latency_ms));
    add_value(status, "odometry_wait_ms", value_string(odometry_wait_ms));
    add_value(status, "total_latency_ms", value_string(total_latency_ms));
    add_value(status, "maximum_total_latency_ms",
              value_string(counters_.maximum_total_latency_ms));
    add_value(status, "output_is_2d", "true");
    add_value(status, "map_reanchor_applied", "false");
    message.status.push_back(std::move(status));
    diagnostics_publisher_->publish(message);
  }

  std::string input_topic_;
  std::string odometry_topic_;
  std::string actual_path_topic_;
  std::string left_path_topic_;
  std::string right_path_topic_;
  std::string base_frame_;
  std::string map_frame_;
  std::string ego_child_frame_;
  std::string map_path_;
  std::string map_sha256_expected_;
  std::string map_sha256_actual_;
  std::string detections_topic_;
  std::string markers_topic_;
  std::string ego_markers_topic_;
  std::string map_poses_topic_;
  std::string diagnostics_topic_;
  std::string latency_topic_;
  std::string total_latency_topic_;

  double map_voxel_size_m_{0.25};
  double map_bounds_tolerance_m_{0.001};
  double map_conformance_median_max_m_{2.0};
  double map_conformance_p95_max_m_{10.0};
  double path_maximum_age_s_{12.0};
  double ego_track_margin_m_{1.0};
  double odometry_maximum_side_gap_s_{0.020};
  double odometry_buffer_s_{5.0};
  double odometry_wait_timeout_s_{0.100};
  std::size_t pending_cloud_queue_size_{8U};
  VehiclePoseEstimationConfig estimator_config_;
  bool oriented_iou_nms_enabled_{true};
  double oriented_iou_threshold_{0.10};
  bool final_pose_oriented_iou_nms_enabled_{true};
  bool ego_footprint_filter_enabled_{true};
  double ego_footprint_iou_threshold_{0.01};

  MapSurfaceIndex map_index_;
  StageAClusterAdapter cluster_adapter_;
  std::deque<TimedPose2d> odometry_buffer_;
  std::deque<PendingCloud> pending_clouds_;
  std::map<std::int64_t, PathTriplet> pending_paths_;
  std::map<std::int64_t, std::unique_ptr<TimedTrackModel>> track_models_;
  ReplayEpochGuard replay_epoch_guard_;
  DetectionCounters counters_;
  std::optional<Clock::time_point> last_replay_input_arrival_;
  std::optional<VehicleDetectionFinalizeState> finalized_replay_window_state_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr
      cloud_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
      odometry_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr
      actual_path_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr left_path_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr right_path_subscription_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
      detections_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      markers_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      ego_markers_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr
      map_poses_publisher_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr latency_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr total_latency_publisher_;
  rclcpp::TimerBase::SharedPtr pending_cloud_timer_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr
      finalize_replay_window_service_;
};

} // namespace lidar_detection

#ifdef LIDAR_DETECTION_COMPONENT_BUILD
RCLCPP_COMPONENTS_REGISTER_NODE(lidar_detection::VehicleDetectionNode)
#else
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<lidar_detection::VehicleDetectionNode>());
  } catch (const std::exception &error) {
    std::cerr << "vehicle_detection_node failed: " << error.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
#endif
