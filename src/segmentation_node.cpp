#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/message_info.hpp>
#include <rclcpp/rclcpp.hpp>
#ifndef LIDAR_DETECTION_COMPONENT_BUILD
#include <rclcpp/executors/multi_threaded_executor.hpp>
#endif
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#ifdef LIDAR_DETECTION_COMPONENT_BUILD
#include <rclcpp_components/register_node_macro.hpp>
#endif

#include "lidar_detection/deskew_odometry_wait_policy.hpp"
#include "lidar_detection/ego_motion_deskewer.hpp"
#include "lidar_detection/input_transport_timing.hpp"
#include "lidar_detection/multi_sensor_merger.hpp"
#include "lidar_detection/odometry_replay_epoch.hpp"
#include "lidar_detection/perception_ws_luminar_adapter.hpp"
#include "lidar_detection/range_image_segmenter.hpp"
#include "lidar_detection/segmentation_finalize_state.hpp"
#include "lidar_detection/three_sensor_approximate_time_synchronizer.hpp"

namespace lidar_detection {
namespace {

using Cloud = sensor_msgs::msg::PointCloud2;
using CloudConstPtr = Cloud::ConstSharedPtr;
using diagnostic_msgs::msg::DiagnosticStatus;

constexpr std::size_t kSensorCount = 3U;
constexpr std::size_t kFront = 0U;
constexpr std::size_t kLeft = 1U;
constexpr std::size_t kRight = 2U;

struct SensorConfig {
  std::string name;
  std::string topic;
  std::string frame_id;
  std::uint16_t sensor_id{0U};
  RigidTransform3d transform_to_base;
  Eigen::Isometry3d transform_base_sensor{Eigen::Isometry3d::Identity()};
};

struct SynchronizedClouds {
  std::array<CloudConstPtr, kSensorCount> clouds;
  std::int64_t received_ros_ns{0};
  std::chrono::steady_clock::time_point earliest_callback_arrival_steady_time;
  std::chrono::steady_clock::time_point enqueued_steady_time;
  double sync_queue_dwell_ms{0.0};
  double skew_ms{0.0};
};

struct RuntimeCounters {
  std::array<std::uint64_t, kSensorCount> received_messages{};
  std::array<InputTransportTimingStatistics, kSensorCount>
      input_transport_timing{};
  std::array<std::uint64_t, kSensorCount> frame_mismatches{};
  std::array<std::uint64_t, kSensorCount> queue_overflow_drops_by_sensor{};
  std::array<std::uint64_t, kSensorCount> skew_drops_by_sensor{};
  std::array<std::uint64_t, kSensorCount> sync_queue_depths{};
  std::array<std::uint64_t, kSensorCount> maximum_sync_queue_depths{};
  std::array<std::uint64_t, kSensorCount> eof_flushed_unmatched_by_sensor{};
  std::uint64_t queue_overflow_drops{0U};
  std::uint64_t skew_drops{0U};
  std::uint64_t synchronized_sets{0U};
  std::uint64_t processed_sets{0U};
  std::uint64_t published_output_sets{0U};
  std::uint64_t processing_errors{0U};
  std::uint64_t processing_queue_drops{0U};
  std::uint64_t processing_queue_abandoned_on_shutdown{0U};
  std::uint64_t processing_queue_rejected_after_stop{0U};
  std::uint64_t eof_flush_events{0U};
  std::uint64_t maximum_processing_queue_depth{0U};
  std::uint64_t published_visualization_sets{0U};
  std::uint64_t odometry_messages{0U};
  std::uint64_t odometry_frame_errors{0U};
  std::uint64_t odometry_buffer_epoch_resets{0U};
  std::uint64_t odometry_samples_discarded_on_epoch_reset{0U};
  std::uint64_t motion_compensation_applied_sets{0U};
  std::uint64_t motion_compensation_dropped_sets{0U};
  std::uint64_t odometry_wait_timeouts{0U};
  double last_sync_skew_ms{0.0};
  double maximum_sync_skew_ms{0.0};
  double last_latency_ms{0.0};
  double maximum_latency_ms{0.0};
  double last_output_latency_ms{0.0};
  double maximum_output_latency_ms{0.0};
  double last_total_latency_ms{0.0};
  double maximum_total_latency_ms{0.0};
  double last_sync_queue_dwell_ms{0.0};
  double maximum_sync_queue_dwell_ms{0.0};
  double last_processing_queue_wait_ms{0.0};
  double maximum_processing_queue_wait_ms{0.0};
  double last_post_sync_wall_latency_ms{0.0};
  double maximum_post_sync_wall_latency_ms{0.0};
  double last_application_end_to_end_wall_latency_ms{0.0};
  double maximum_application_end_to_end_wall_latency_ms{0.0};
  double maximum_odometry_wait_ms{0.0};
  std::optional<std::int64_t> last_output_header_stamp_ns;
};

struct MotionCompensationFrame {
  bool enabled{false};
  bool applied{false};
  bool dropped{false};
  bool capture_interval_valid{false};
  bool odometry_wait_timed_out{false};
  EgoMotionDeskewFailure failure{EgoMotionDeskewFailure::kNone};
  std::int64_t reference_stamp_ns{0};
  std::int64_t minimum_capture_stamp_ns{0};
  std::int64_t maximum_capture_stamp_ns{0};
  std::uint64_t capture_span_ns{0U};
  double reference_offset_s{0.0};
  double maximum_before_gap_s{0.0};
  double maximum_after_gap_s{0.0};
  double maximum_odometry_sample_gap_s{0.0};
  double maximum_time_quantization_error_s{0.0};
  double odometry_wait_ms{0.0};
  std::size_t deskewed_points{0U};
  std::size_t bucket_count{0U};
};

struct ProcessingPhaseTimings {
  double adapter_latency_ms{0.0};
  double segmentation_latency_ms{0.0};
  double sensor_processing_latency_ms{0.0};
  double motion_compensation_latency_ms{0.0};
  double merge_latency_ms{0.0};
};

struct SensorProcessingResult {
  PerceptionWsLuminarResult adapted;
  std::vector<PointXYZIR> points;
  SegmentationResult segmentation;
  double adapter_latency_ms{0.0};
  double segmentation_latency_ms{0.0};
  double total_latency_ms{0.0};
};

struct DeskewWaitResult {
  EgoMotionDeskewResult deskew;
  bool timed_out{false};
  double wait_ms{0.0};
};

std::int64_t stamp_nanoseconds(const builtin_interfaces::msg::Time &stamp) {
  return static_cast<std::int64_t>(stamp.sec) * 1000000000LL +
         static_cast<std::int64_t>(stamp.nanosec);
}

std::int64_t stamp_nanoseconds(const Cloud &cloud) {
  return stamp_nanoseconds(cloud.header.stamp);
}

std::string normalized_frame_id(std::string frame_id) {
  while (!frame_id.empty() && frame_id.front() == '/') {
    frame_id.erase(frame_id.begin());
  }
  return frame_id;
}

std::size_t checked_size(std::int64_t value, const std::string &parameter) {
  if (value <= 0) {
    throw std::invalid_argument(parameter + " must be greater than zero");
  }
  return static_cast<std::size_t>(value);
}

std::size_t checked_positive_uint32_size(std::int64_t value,
                                         const std::string &parameter) {
  const auto maximum =
      std::min<std::uint64_t>(std::numeric_limits<std::uint32_t>::max(),
                              std::numeric_limits<std::size_t>::max());
  if (value <= 0 || static_cast<std::uint64_t>(value) > maximum) {
    throw std::invalid_argument(parameter +
                                " must be positive and fit uint32 and size_t");
  }
  const auto value_uint32 = static_cast<std::uint32_t>(value);
  return static_cast<std::size_t>(value_uint32);
}

std::uint16_t checked_sensor_id(std::int64_t value,
                                const std::string &parameter) {
  if (value < 0 || value > static_cast<std::int64_t>(
                               std::numeric_limits<std::uint8_t>::max())) {
    throw std::invalid_argument(parameter +
                                " must fit in the decoded uint8 sensor_id");
  }
  return static_cast<std::uint16_t>(value);
}

std::uint8_t checked_uint8(std::int64_t value, const std::string &parameter) {
  if (value < 0 || value > static_cast<std::int64_t>(
                               std::numeric_limits<std::uint8_t>::max())) {
    throw std::invalid_argument(parameter + " must be in [0, 255]");
  }
  return static_cast<std::uint8_t>(value);
}

RigidTransform3d transform_from_parameter(const std::vector<double> &xyz_rpy,
                                          const std::string &parameter) {
  if (xyz_rpy.size() != 6U ||
      !std::all_of(xyz_rpy.begin(), xyz_rpy.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument(parameter +
                                " must contain six finite xyz/rpy values");
  }
  return RigidTransform3d::from_xyz_rpy(xyz_rpy[0U], xyz_rpy[1U], xyz_rpy[2U],
                                        xyz_rpy[3U], xyz_rpy[4U], xyz_rpy[5U]);
}

Eigen::Isometry3d eigen_transform(const RigidTransform3d &transform) {
  Eigen::Isometry3d output = Eigen::Isometry3d::Identity();
  output.linear() << transform.rotation[0U], transform.rotation[1U],
      transform.rotation[2U], transform.rotation[3U], transform.rotation[4U],
      transform.rotation[5U], transform.rotation[6U], transform.rotation[7U],
      transform.rotation[8U];
  output.translation() =
      Eigen::Vector3d(transform.translation[0U], transform.translation[1U],
                      transform.translation[2U]);
  return output;
}

builtin_interfaces::msg::Time ros_stamp(std::int64_t stamp_ns) {
  if (stamp_ns < 0) {
    throw std::invalid_argument("ROS timestamp must be non-negative");
  }
  const auto seconds = stamp_ns / 1000000000LL;
  if (seconds >
      static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::overflow_error("ROS timestamp seconds exceed int32");
  }
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<std::int32_t>(seconds);
  stamp.nanosec = static_cast<std::uint32_t>(stamp_ns % 1000000000LL);
  return stamp;
}

AzimuthSeamSide seam_side(const std::string &value,
                          const std::string &parameter) {
  if (value == "minimum" || value == "min") {
    return AzimuthSeamSide::kMinimum;
  }
  if (value == "maximum" || value == "max") {
    return AzimuthSeamSide::kMaximum;
  }
  throw std::invalid_argument(parameter +
                              " must be minimum/min or maximum/max");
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

template <typename ValueT>
void write_value(std::uint8_t *destination, std::size_t offset, ValueT value) {
  std::memcpy(destination + offset, &value, sizeof(ValueT));
}

template <typename IntegerT> std::string count_string(IntegerT value) {
  return std::to_string(value);
}

std::string number_string(double value) { return std::to_string(value); }

void add_value(DiagnosticStatus &status, const std::string &key,
               const std::string &value) {
  diagnostic_msgs::msg::KeyValue pair;
  pair.key = key;
  pair.value = value;
  status.values.push_back(std::move(pair));
}

} // namespace

class LagunaSegmentationNode : public rclcpp::Node {
public:
  explicit LagunaSegmentationNode(
      const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
      : Node("laguna_segmentation", options) {
    load_parameters();
    create_publishers();
    create_subscriptions();
    create_finalize_service();
    processing_thread_ = std::thread([this]() { processing_loop(); });

    RCLCPP_INFO(
        get_logger(),
        "Stage A ready: sync tolerance %.3f ms, queue %zu, processing queue "
        "%zu, output frame '%s', ego motion compensation %s",
        static_cast<double>(sync_tolerance_ns_) / 1.0e6, sync_queue_size_,
        processing_queue_size_, output_frame_.c_str(),
        motion_compensation_enabled_ ? "enabled" : "disabled");
  }

  ~LagunaSegmentationNode() override {
    std::deque<SynchronizedClouds> abandoned;
    {
      // Linearize stop against every worker publication. A worker already in
      // the gate completes its whole output/diagnostic batch; after this store
      // no Stage A publisher can run.
      std::lock_guard<std::mutex> publish_lock(publish_gate_mutex_);
      stop_processing_.store(true);
    }
    {
      // Linearize shutdown against every producer before abandoning pending
      // work. Normal replay completion must finalize and drain before SIGINT;
      // the destructor never turns teardown into an unbounded hidden drain.
      std::lock_guard<std::mutex> lock(processing_queue_mutex_);
      processing_queue_.swap(abandoned);
    }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      counters_.processing_queue_abandoned_on_shutdown += abandoned.size();
    }
    processing_queue_condition_.notify_all();
    odometry_condition_.notify_all();
    if (processing_thread_.joinable()) {
      processing_thread_.join();
    }
  }

private:
  using SteadyClock = std::chrono::steady_clock;
  static constexpr auto kFinalizeQuietPeriod = std::chrono::milliseconds(1000);
  static constexpr std::size_t kOdometryQosDepth = 4000U;
  static constexpr double kNominalLidarRateHz = 10.0;

  void begin_receive_callback(SteadyClock::time_point arrival) {
    std::lock_guard<std::mutex> lock(finalize_state_mutex_);
    // A later callback starts a new observable replay-window state. No input
    // admission gate is latched, but fresh data must cancel the prior EOF hint
    // so odometry can bracket this new window normally.
    eof_finalization_requested_.store(false);
    ++receive_callbacks_active_;
    ++receive_callbacks_started_;
    last_receive_callback_arrival_ = arrival;
  }

  void finish_receive_callback() noexcept {
    std::lock_guard<std::mutex> lock(finalize_state_mutex_);
    if (receive_callbacks_active_ > 0U) {
      --receive_callbacks_active_;
    }
    ++receive_callbacks_completed_;
  }

  class ReceiveCallbackActivity {
  public:
    ReceiveCallbackActivity(LagunaSegmentationNode &owner,
                            SteadyClock::time_point arrival)
        : owner_(owner) {
      owner_.begin_receive_callback(arrival);
    }
    ReceiveCallbackActivity(const ReceiveCallbackActivity &) = delete;
    ReceiveCallbackActivity &
    operator=(const ReceiveCallbackActivity &) = delete;
    ~ReceiveCallbackActivity() { owner_.finish_receive_callback(); }

  private:
    LagunaSegmentationNode &owner_;
  };

  void finish_processing_set() noexcept {
    std::lock_guard<std::mutex> lock(processing_queue_mutex_);
    if (active_processing_sets_ > 0U) {
      --active_processing_sets_;
    }
    processing_queue_condition_.notify_all();
  }

  class ProcessingActivity {
  public:
    explicit ProcessingActivity(LagunaSegmentationNode &owner)
        : owner_(owner) {}
    ProcessingActivity(const ProcessingActivity &) = delete;
    ProcessingActivity &operator=(const ProcessingActivity &) = delete;
    ~ProcessingActivity() { owner_.finish_processing_set(); }

  private:
    LagunaSegmentationNode &owner_;
  };

  void load_parameters() {
    output_frame_ = declare_parameter<std::string>("output_frame", "base_link");
    if (output_frame_.empty()) {
      throw std::invalid_argument("output_frame must not be empty");
    }

    motion_compensation_enabled_ =
        declare_parameter<bool>("motion_compensation.enabled", true);
    odometry_topic_ = declare_parameter<std::string>(
        "motion_compensation.ego_odometry_topic", "/localization/global/odom");
    map_frame_ =
        declare_parameter<std::string>("motion_compensation.map_frame", "map");
    ego_child_frame_ = declare_parameter<std::string>(
        "motion_compensation.ego_child_frame", "cg");
    odometry_maximum_side_gap_s_ = declare_parameter<double>(
        "motion_compensation.odom_maximum_side_gap_s", 0.020);
    motion_compensation_maximum_capture_span_s_ = declare_parameter<double>(
        "motion_compensation.maximum_capture_span_s", 0.120);
    motion_compensation_bucket_width_s_ =
        declare_parameter<double>("motion_compensation.bucket_width_s", 0.005);
    motion_compensation_reference_time_ = declare_parameter<std::string>(
        "motion_compensation.reference_time", "scan_midpoint");
    odometry_buffer_s_ =
        declare_parameter<double>("motion_compensation.odom_buffer_s", 15.0);
    odometry_wait_timeout_s_ = declare_parameter<double>(
        "motion_compensation.odom_wait_timeout_s", 0.100);
    ego_rear_to_cg_x_m_ = declare_parameter<double>(
        "motion_compensation.ego_rear_to_cg_x_m", 1.248);
    if (odometry_topic_.empty() || map_frame_.empty() ||
        ego_child_frame_.empty()) {
      throw std::invalid_argument(
          "motion-compensation topic and frame parameters must not be empty");
    }
    if (motion_compensation_reference_time_ != "scan_midpoint" &&
        motion_compensation_reference_time_ != "scan_end") {
      throw std::invalid_argument(
          "motion_compensation.reference_time must be scan_midpoint or "
          "scan_end");
    }
    if (!std::isfinite(odometry_maximum_side_gap_s_) ||
        odometry_maximum_side_gap_s_ <= 0.0 ||
        !std::isfinite(motion_compensation_maximum_capture_span_s_) ||
        motion_compensation_maximum_capture_span_s_ <= 0.0 ||
        !std::isfinite(motion_compensation_bucket_width_s_) ||
        motion_compensation_bucket_width_s_ <= 0.0 ||
        !std::isfinite(odometry_buffer_s_) || odometry_buffer_s_ <= 0.0 ||
        !std::isfinite(odometry_wait_timeout_s_) ||
        odometry_wait_timeout_s_ <= 0.0 ||
        !std::isfinite(ego_rear_to_cg_x_m_)) {
      throw std::invalid_argument(
          "motion-compensation timing and cg lever must be finite; timing "
          "parameters must be positive");
    }
    EgoMotionDeskewConfig deskew_config;
    deskew_config.maximum_pose_side_gap_s = odometry_maximum_side_gap_s_;
    deskew_config.maximum_capture_span_s =
        motion_compensation_maximum_capture_span_s_;
    deskew_config.bucket_width_s = motion_compensation_bucket_width_s_;
    deskew_config.reference_time =
        motion_compensation_reference_time_ == "scan_end"
            ? EgoMotionDeskewReferenceTime::kScanEnd
            : EgoMotionDeskewReferenceTime::kScanMidpoint;
    deskew_config.transform_base_cg = Eigen::Isometry3d::Identity();
    deskew_config.transform_base_cg.translation() =
        Eigen::Vector3d(ego_rear_to_cg_x_m_, 0.0, 0.0);
    deskewer_ = std::make_unique<EgoMotionDeskewer>(std::move(deskew_config));

    const auto sync_tolerance_ms =
        declare_parameter<double>("synchronization.tolerance_ms", 1.0);
    if (!std::isfinite(sync_tolerance_ms) || sync_tolerance_ms < 0.0) {
      throw std::invalid_argument(
          "synchronization.tolerance_ms must be finite and non-negative");
    }
    sync_tolerance_ns_ =
        static_cast<std::int64_t>(std::llround(sync_tolerance_ms * 1.0e6));
    sync_queue_size_ = checked_size(
        declare_parameter<std::int64_t>("synchronization.queue_size", 64),
        "synchronization.queue_size");
    input_qos_depth_ = checked_size(
        declare_parameter<std::int64_t>("synchronization.qos_depth", 64),
        "synchronization.qos_depth");
    if (input_qos_depth_ < sync_queue_size_) {
      throw std::invalid_argument(
          "synchronization.qos_depth must be at least "
          "synchronization.queue_size so DDS history cannot truncate the "
          "transport-reordering horizon");
    }
    input_reliability_ = declare_parameter<std::string>(
        "synchronization.input_reliability", "reliable");
    if (input_reliability_ != "reliable" &&
        input_reliability_ != "best_effort") {
      throw std::invalid_argument(
          "synchronization.input_reliability must be reliable or best_effort");
    }
    processing_queue_size_ =
        checked_size(declare_parameter<std::int64_t>(
                         "synchronization.processing_queue_size", 64),
                     "synchronization.processing_queue_size");
    if (processing_queue_size_ < sync_queue_size_) {
      throw std::invalid_argument(
          "synchronization.processing_queue_size must be at least "
          "synchronization.queue_size so complete synchronized bursts do "
          "not enter a smaller downstream queue");
    }
    const auto required_odometry_horizon_s =
        (static_cast<double>(sync_queue_size_) +
         static_cast<double>(processing_queue_size_)) /
            kNominalLidarRateHz +
        motion_compensation_maximum_capture_span_s_;
    if (odometry_buffer_s_ < required_odometry_horizon_s) {
      throw std::invalid_argument(
          "motion_compensation.odom_buffer_s must cover the synchronization "
          "and processing queues plus maximum_capture_span_s");
    }
    strict_input_frame_id_ =
        declare_parameter<bool>("synchronization.strict_input_frame_id", true);
    synchronizer_ =
        std::make_unique<ThreeSensorApproximateTimeSynchronizer<CloudConstPtr>>(
            sync_tolerance_ns_, sync_queue_size_);

    const auto minimum_existence_probability_uint8 = checked_uint8(
        declare_parameter<std::int64_t>(
            "input_adapter.minimum_existence_probability_uint8", 0),
        "input_adapter.minimum_existence_probability_uint8");
    cloud_adapter_ =
        PerceptionWsLuminarAdapter(minimum_existence_probability_uint8);

    RangeImageSegmentationConfig segmentation_config;
    segmentation_config.max_rows = checked_size(
        declare_parameter<std::int64_t>("segmentation.max_rows", 64),
        "segmentation.max_rows");
    segmentation_config.columns = checked_size(
        declare_parameter<std::int64_t>("segmentation.columns", 1100),
        "segmentation.columns");
    segmentation_config.min_azimuth_rad =
        declare_parameter<double>("segmentation.min_azimuth_rad", -1.11);
    segmentation_config.max_azimuth_rad =
        declare_parameter<double>("segmentation.max_azimuth_rad", 1.11);
    segmentation_config.savitzky_golay_window =
        checked_size(declare_parameter<std::int64_t>(
                         "segmentation.savitzky_golay_window", 5),
                     "segmentation.savitzky_golay_window");
    segmentation_config.ground_slope_threshold_rad = declare_parameter<double>(
        "segmentation.ground_slope_threshold_rad", 0.3490658503988659);
    segmentation_config.minimum_ground_pair_distance_m =
        declare_parameter<double>("segmentation.minimum_ground_pair_distance_m",
                                  0.0);
    segmentation_config.segment_beta_threshold_rad = declare_parameter<double>(
        "segmentation.segment_beta_threshold_rad", 0.04363323129985824);
    segmentation_config.ngrir_window = checked_size(
        declare_parameter<std::int64_t>("segmentation.ngrir_window", 9),
        "segmentation.ngrir_window");
    segmentation_config.ngrir_max_range_difference_m =
        declare_parameter<double>("segmentation.ngrir_max_range_difference_m",
                                  5.0);
    segmentation_config.ngrir_observed_recovery.enabled =
        declare_parameter<bool>("segmentation.ngrir_observed_recovery.enabled",
                                false);
    segmentation_config.ngrir_observed_recovery.max_range_delta_m =
        declare_parameter<double>(
            "segmentation.ngrir_observed_recovery.max_range_delta_m", 2.0);
    segmentation_config.ngrir_observed_recovery.max_same_label_3d_distance_m =
        declare_parameter<double>("segmentation.ngrir_observed_recovery."
                                  "max_same_label_3d_distance_m",
                                  0.5);
    segmentation_config.wrap_azimuth =
        declare_parameter<bool>("segmentation.wrap_azimuth", false);
    segmentation_config.collect_debug_images =
        declare_parameter<bool>("segmentation.collect_debug_images", false);

    const std::array<std::string, kSensorCount> names{"front", "left", "right"};
    const std::array<std::string, kSensorCount> default_topics{
        "/luminar_front/points", "/luminar_left/points",
        "/luminar_right/points"};
    const std::array<std::string, kSensorCount> default_frames{
        "luminar_front", "luminar_left", "luminar_right"};
    const std::array<std::vector<double>, kSensorCount> default_extrinsics{{
        {2.222, 0.005, 0.448, 0.0, 0.0, 0.0},
        {1.564, 0.149, 0.535, 0.0, 0.0, 1.9634954084936207},
        {1.574, -0.153, 0.535, 0.0, 0.0, -1.9634954084936207},
    }};

    for (std::size_t index = 0U; index < kSensorCount; ++index) {
      const auto prefix = "sensors." + names[index] + ".";
      sensors_[index].name = names[index];
      sensors_[index].topic = declare_parameter<std::string>(
          prefix + "topic", default_topics[index]);
      sensors_[index].frame_id = declare_parameter<std::string>(
          prefix + "frame_id", default_frames[index]);
      sensors_[index].sensor_id = checked_sensor_id(
          declare_parameter<std::int64_t>(prefix + "sensor_id",
                                          static_cast<std::int64_t>(index)),
          prefix + "sensor_id");
      sensors_[index].transform_to_base = transform_from_parameter(
          declare_parameter<std::vector<double>>(prefix + "extrinsic_xyz_rpy",
                                                 default_extrinsics[index]),
          prefix + "extrinsic_xyz_rpy");
      sensors_[index].transform_base_sensor =
          eigen_transform(sensors_[index].transform_to_base);
      if (sensors_[index].topic.empty() || sensors_[index].frame_id.empty()) {
        throw std::invalid_argument(prefix +
                                    "topic and frame_id must not be empty");
      }
    }
    for (std::size_t first = 0U; first < kSensorCount; ++first) {
      for (std::size_t second = first + 1U; second < kSensorCount; ++second) {
        if (sensors_[first].sensor_id == sensors_[second].sensor_id) {
          throw std::invalid_argument("sensor_id values must be unique");
        }
      }
    }

    MultiSensorMergeConfig merge_config;
    merge_config.maximum_point_distance_m =
        declare_parameter<double>("merge.maximum_point_distance_m", 1.8);
    merge_config.seam_band_rad =
        declare_parameter<double>("merge.seam_band_rad", 0.2617993877991494);
    merge_config.vertical_ground_cleanup.enabled =
        declare_parameter<bool>("merge.vertical_ground_cleanup.enabled", false);
    merge_config.vertical_ground_cleanup.minimum_vertical_span_m =
        declare_parameter<double>(
            "merge.vertical_ground_cleanup.minimum_vertical_span_m", 0.05);
    merge_config.vertical_ground_cleanup.maximum_ground_height_m =
        declare_parameter<double>(
            "merge.vertical_ground_cleanup.maximum_ground_height_m", 0.40);
    merge_config.vertical_ground_cleanup.minimum_elevated_cluster_points =
        checked_positive_uint32_size(
            declare_parameter<std::int64_t>(
                "merge.vertical_ground_cleanup.minimum_elevated_cluster_points",
                1),
            "merge.vertical_ground_cleanup.minimum_elevated_cluster_points");

    if (declare_parameter<bool>("merge.front_left.enabled", true)) {
      merge_config.seams.push_back(SeamDefinition{
          sensors_[kFront].sensor_id,
          seam_side(declare_parameter<std::string>(
                        "merge.front_left.front_side", "maximum"),
                    "merge.front_left.front_side"),
          sensors_[kLeft].sensor_id,
          seam_side(declare_parameter<std::string>("merge.front_left.left_side",
                                                   "minimum"),
                    "merge.front_left.left_side")});
    }
    if (declare_parameter<bool>("merge.front_right.enabled", true)) {
      merge_config.seams.push_back(SeamDefinition{
          sensors_[kFront].sensor_id,
          seam_side(declare_parameter<std::string>(
                        "merge.front_right.front_side", "minimum"),
                    "merge.front_right.front_side"),
          sensors_[kRight].sensor_id,
          seam_side(declare_parameter<std::string>(
                        "merge.front_right.right_side", "maximum"),
                    "merge.front_right.right_side")});
    }
    if (declare_parameter<bool>("merge.rear.enabled", true)) {
      merge_config.seams.push_back(SeamDefinition{
          sensors_[kLeft].sensor_id,
          seam_side(
              declare_parameter<std::string>("merge.rear.left_side", "maximum"),
              "merge.rear.left_side"),
          sensors_[kRight].sensor_id,
          seam_side(declare_parameter<std::string>("merge.rear.right_side",
                                                   "minimum"),
                    "merge.rear.right_side")});
    } else {
      // Declare the side parameters even when an override disables this seam
      // so a YAML override never depends on declaration order.
      (void)declare_parameter<std::string>("merge.rear.left_side", "maximum");
      (void)declare_parameter<std::string>("merge.rear.right_side", "minimum");
    }

    segmented_topic_ = declare_parameter<std::string>(
        "outputs.segmented_points_topic", "/lidar_detection/segmented_points");
    non_ground_topic_ =
        declare_parameter<std::string>("outputs.non_ground_points_topic",
                                       "/lidar_detection/non_ground_points");
    clustered_non_ground_topic_ = declare_parameter<std::string>(
        "outputs.clustered_non_ground_points_topic",
        "/lidar_detection/clustered_non_ground_points");
    markers_topic_ = declare_parameter<std::string>(
        "outputs.cluster_markers_topic", "/lidar_detection/cluster_markers");
    diagnostics_topic_ = declare_parameter<std::string>(
        "outputs.diagnostics_topic",
        "/lidar_detection/segmentation_diagnostics");
    latency_topic_ = declare_parameter<std::string>(
        "outputs.latency_topic", "/lidar_detection/segmentation_latency_ms");
    latency_warning_ms_ =
        declare_parameter<double>("diagnostics.latency_warning_ms", 100.0);
    input_transport_gap_warning_ms_ = declare_parameter<double>(
        "diagnostics.input_transport_gap_warning_ms", 150.0);
    visualization_enabled_ =
        declare_parameter<bool>("visualization.enabled", true);
    marker_alpha_ =
        declare_parameter<double>("visualization.marker_alpha", 0.35);
    marker_minimum_scale_m_ =
        declare_parameter<double>("visualization.marker_minimum_scale_m", 0.05);
    marker_minimum_points_ =
        checked_size(declare_parameter<std::int64_t>(
                         "visualization.marker_minimum_points", 5),
                     "visualization.marker_minimum_points");
    visualization_publish_every_n_sets_ =
        checked_size(declare_parameter<std::int64_t>(
                         "visualization.publish_every_n_sets", 5),
                     "visualization.publish_every_n_sets");
    if (!std::isfinite(latency_warning_ms_) || latency_warning_ms_ <= 0.0) {
      throw std::invalid_argument(
          "diagnostics.latency_warning_ms must be finite and positive");
    }
    if (!std::isfinite(input_transport_gap_warning_ms_) ||
        input_transport_gap_warning_ms_ <= 0.0 ||
        input_transport_gap_warning_ms_ >
            static_cast<double>(std::numeric_limits<std::int64_t>::max()) /
                1.0e6) {
      throw std::invalid_argument(
          "diagnostics.input_transport_gap_warning_ms must be finite and "
          "representable as positive nanoseconds");
    }
    input_transport_gap_warning_ns_ = static_cast<std::int64_t>(
        std::llround(input_transport_gap_warning_ms_ * 1.0e6));
    if (!std::isfinite(marker_alpha_) || marker_alpha_ <= 0.0 ||
        marker_alpha_ > 1.0) {
      throw std::invalid_argument(
          "visualization.marker_alpha must be in (0, 1]");
    }
    if (!std::isfinite(marker_minimum_scale_m_) ||
        marker_minimum_scale_m_ <= 0.0) {
      throw std::invalid_argument(
          "visualization.marker_minimum_scale_m must be finite and positive");
    }

    segmenter_ =
        std::make_unique<RangeImageSegmenter>(std::move(segmentation_config));
    merger_ = std::make_unique<MultiSensorMerger>(std::move(merge_config));
  }

  void create_publishers() {
    // These decimated clouds are Stage A acceptance/Foxglove products rather
    // than fire-and-forget sensor inputs.  Reliable delivery keeps rosbag2
    // recording deterministic without putting the 10 Hz processing path under
    // back-pressure (only every Nth synchronized set is published).
    const auto visualization_cloud_qos = rclcpp::QoS(2U).reliable();
    segmented_publisher_ =
        create_publisher<Cloud>(segmented_topic_, visualization_cloud_qos);
    non_ground_publisher_ =
        create_publisher<Cloud>(non_ground_topic_, visualization_cloud_qos);
    // Stage A exposes its compact non-ground XYZ+label cluster cloud at the
    // algorithm rate. It is distinct from the decimated visualization topic,
    // so Foxglove/recording traffic cannot silently reduce downstream update
    // rates. This is an algorithm boundary, not a visualization stream.
    // Reliable delivery plus the compact schema below prevents large
    // best-effort DDS samples from silently reducing detector input rate.
    clustered_non_ground_publisher_ = create_publisher<Cloud>(
        clustered_non_ground_topic_, rclcpp::QoS(8U).reliable());
    marker_publisher_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        markers_topic_, rclcpp::QoS(1U).reliable());
    diagnostics_publisher_ =
        create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            diagnostics_topic_, rclcpp::QoS(10U).reliable());
    latency_publisher_ = create_publisher<std_msgs::msg::Float64>(
        latency_topic_, rclcpp::QoS(10U).reliable());
  }

  void create_subscriptions() {
    auto qos =
        rclcpp::QoS(rclcpp::KeepLast(input_qos_depth_)).durability_volatile();
    if (input_reliability_ == "reliable") {
      qos.reliable();
    } else {
      qos.best_effort();
    }
    for (std::size_t index = 0U; index < kSensorCount; ++index) {
      lidar_callback_groups_[index] =
          create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      rclcpp::SubscriptionOptions options;
      options.callback_group = lidar_callback_groups_[index];
      subscriptions_[index] = create_subscription<Cloud>(
          sensors_[index].topic, qos,
          [this, index](CloudConstPtr cloud,
                        const rclcpp::MessageInfo &message_info) {
            receive_cloud(index, std::move(cloud), message_info);
          },
          options);
    }
    if (motion_compensation_enabled_) {
      odometry_callback_group_ =
          create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      rclcpp::SubscriptionOptions options;
      options.callback_group = odometry_callback_group_;
      odometry_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
          odometry_topic_,
          rclcpp::QoS(rclcpp::KeepLast(kOdometryQosDepth))
              .reliable()
              .durability_volatile(),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr odometry) {
            receive_odometry(*odometry);
          },
          options);
    }
  }

  void create_finalize_service() {
    finalize_replay_window_service_ = create_service<std_srvs::srv::Trigger>(
        "/laguna_segmentation/finalize_replay_window",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
          finalize_replay_window(*response);
        });
  }

  void finalize_replay_window(std_srvs::srv::Trigger::Response &response) {
    SegmentationFinalizeState state;
    const auto observed_at = SteadyClock::now();
    bool wake_odometry_waiters = false;
    {
      // Lock order is finalize_state -> queue -> processing_queue. Callback
      // admission uses finalize_state only at entry/exit, then queue ->
      // processing_queue for matching. The worker never holds processing_queue
      // while taking queue, so EOF flush and snapshots cannot invert a lock.
      std::lock_guard<std::mutex> finalize_lock(finalize_state_mutex_);
      state.receive_callbacks_active = receive_callbacks_active_;
      state.receive_callbacks_started = receive_callbacks_started_;
      state.receive_callbacks_completed = receive_callbacks_completed_;
      state.quiet =
          last_receive_callback_arrival_.has_value() &&
          receive_callbacks_active_ == 0U &&
          observed_at - *last_receive_callback_arrival_ >= kFinalizeQuietPeriod;
      if (state.quiet) {
        // ROS time can freeze at MCAP EOF. This steady-time EOF hint wakes a
        // pending deskew and makes an unbracketed set fail closed instead of
        // keeping processing_active_sets non-zero forever. A later LiDAR
        // callback clears the hint in begin_receive_callback().
        eof_finalization_requested_.store(true);
        wake_odometry_waiters = true;
      }

      std::lock_guard<std::mutex> queue_lock(queue_mutex_);
      if (state.quiet) {
        // The next accepted LiDAR callback belongs to a new explicitly
        // finalized replay window.  Do not measure rosbag-player teardown and
        // startup time as a transport gap in that window.
        reset_input_transport_timing_on_next_receive_ = true;
        const auto flush = synchronizer_->flush_unmatched();
        for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
          counters_.skew_drops_by_sensor[sensor] += flush.skew_drops[sensor];
          counters_.skew_drops += flush.skew_drops[sensor];
          counters_.sync_queue_depths[sensor] =
              static_cast<std::uint64_t>(flush.queue_depths[sensor]);
          counters_.eof_flushed_unmatched_by_sensor[sensor] +=
              flush.skew_drops[sensor];
        }
        if (flush.total_skew_drops() > 0U) {
          ++counters_.eof_flush_events;
        }
      }

      state.received = counters_.received_messages;
      state.sync_skew_drops = counters_.skew_drops_by_sensor;
      state.sync_queue_overflow_drops =
          counters_.queue_overflow_drops_by_sensor;
      state.frame_mismatches = counters_.frame_mismatches;
      state.sync_queue_depths = counters_.sync_queue_depths;
      state.eof_flushed_unmatched = counters_.eof_flushed_unmatched_by_sensor;
      state.eof_flush_events = counters_.eof_flush_events;
      state.synchronized_sets = counters_.synchronized_sets;
      state.processed_sets = counters_.processed_sets;
      state.published_output_sets = counters_.published_output_sets;
      state.processing_errors = counters_.processing_errors;
      state.processing_queue_drops = counters_.processing_queue_drops;
      state.motion_compensation_dropped_sets =
          counters_.motion_compensation_dropped_sets;
      state.odometry_wait_timeouts = counters_.odometry_wait_timeouts;
      state.last_output_header_stamp_ns = counters_.last_output_header_stamp_ns;

      std::lock_guard<std::mutex> processing_lock(processing_queue_mutex_);
      state.processing_queue_depth =
          static_cast<std::uint64_t>(processing_queue_.size());
      state.processing_active_sets = active_processing_sets_;
      state.closed =
          state.quiet && state.receive_callbacks_active == 0U &&
          std::all_of(state.sync_queue_depths.begin(),
                      state.sync_queue_depths.end(),
                      [](std::uint64_t depth) { return depth == 0U; }) &&
          state.processing_queue_depth == 0U &&
          state.processing_active_sets == 0U;
    }
    if (wake_odometry_waiters) {
      odometry_condition_.notify_all();
    }
    response.success = state.closed;
    response.message = segmentation_finalize_state_json(state);
  }

  void receive_odometry(const nav_msgs::msg::Odometry &message) {
    const auto current_ros_time_ns = now().nanoseconds();
    OdometryReplayEpochUpdate epoch_update;
    {
      std::lock_guard<std::mutex> lock(odometry_mutex_);
      epoch_update = observe_odometry_replay_epoch(
          odometry_replay_epoch_guard_, current_ros_time_ns,
          odometry_buffer_);
    }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      ++counters_.odometry_messages;
      if (epoch_update.reset_required()) {
        ++counters_.odometry_buffer_epoch_resets;
        counters_.odometry_samples_discarded_on_epoch_reset +=
            epoch_update.discarded_pose_samples;
      }
    }
    if (epoch_update.reset_required()) {
      odometry_condition_.notify_all();
      RCLCPP_WARN(
          get_logger(),
          "ROS time moved backward from %.9f to %.9f; cleared %zu Stage A "
          "odometry pose samples without changing closed output accounting",
          static_cast<double>(*epoch_update.previous_ros_time_ns) / 1.0e9,
          static_cast<double>(current_ros_time_ns) / 1.0e9,
          epoch_update.discarded_pose_samples);
    }
    if (normalized_frame_id(message.header.frame_id) !=
            normalized_frame_id(map_frame_) ||
        normalized_frame_id(message.child_frame_id) !=
            normalized_frame_id(ego_child_frame_)) {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      ++counters_.odometry_frame_errors;
      return;
    }

    const auto &position = message.pose.pose.position;
    const auto &orientation = message.pose.pose.orientation;
    TimedPose3d sample;
    sample.stamp_ns = stamp_nanoseconds(message.header.stamp);
    sample.pose.translation =
        Eigen::Vector3d(position.x, position.y, position.z);
    sample.pose.orientation = Eigen::Quaterniond(orientation.w, orientation.x,
                                                 orientation.y, orientation.z);
    const double quaternion_norm = sample.pose.orientation.norm();
    if (sample.stamp_ns < 0 ||
        !sample.pose.translation.array().isFinite().all() ||
        !sample.pose.orientation.coeffs().array().isFinite().all() ||
        !std::isfinite(quaternion_norm) || quaternion_norm <= 1.0e-12) {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      ++counters_.odometry_frame_errors;
      return;
    }
    sample.pose.orientation.normalize();

    {
      std::lock_guard<std::mutex> lock(odometry_mutex_);
      if (!odometry_buffer_.empty() &&
          sample.stamp_ns < odometry_buffer_.back().stamp_ns) {
        const auto insertion = std::upper_bound(
            odometry_buffer_.begin(), odometry_buffer_.end(), sample.stamp_ns,
            [](std::int64_t stamp, const TimedPose3d &candidate) {
              return stamp < candidate.stamp_ns;
            });
        odometry_buffer_.insert(insertion, std::move(sample));
      } else {
        odometry_buffer_.push_back(std::move(sample));
      }
      const auto horizon_ns =
          static_cast<std::int64_t>(std::llround(odometry_buffer_s_ * 1.0e9));
      while (!odometry_buffer_.empty() &&
             odometry_buffer_.back().stamp_ns -
                     odometry_buffer_.front().stamp_ns >
                 horizon_ns) {
        odometry_buffer_.pop_front();
      }
    }
    odometry_condition_.notify_all();
  }

  void receive_cloud(std::size_t sensor_index, CloudConstPtr cloud,
                     const rclcpp::MessageInfo &message_info) {
    // Capture arrival before either application mutex. This is the observable
    // application boundary; DDS transport and executor delay before callback
    // entry remain intentionally outside the reported application latency.
    const auto callback_arrival_steady_time = SteadyClock::now();
    const auto callback_arrival_steady_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            callback_arrival_steady_time.time_since_epoch())
            .count();
    const auto &rmw_message_info = message_info.get_rmw_message_info();
    const auto publisher_source_timestamp_ns =
        static_cast<std::int64_t>(rmw_message_info.source_timestamp);
    const auto rmw_received_timestamp_ns =
        static_cast<std::int64_t>(rmw_message_info.received_timestamp);
    ReceiveCallbackActivity callback_activity(*this,
                                              callback_arrival_steady_time);
    bool processing_queue_changed = false;
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      if (reset_input_transport_timing_on_next_receive_) {
        for (auto &timing : counters_.input_transport_timing) {
          timing.reset_replay_window_epoch();
        }
        reset_input_transport_timing_on_next_receive_ = false;
      }
      ++counters_.received_messages[sensor_index];
      counters_.input_transport_timing[sensor_index].observe(
          publisher_source_timestamp_ns, rmw_received_timestamp_ns,
          callback_arrival_steady_ns, input_transport_gap_warning_ns_);

      if (strict_input_frame_id_ &&
          normalized_frame_id(cloud->header.frame_id) !=
              normalized_frame_id(sensors_[sensor_index].frame_id)) {
        ++counters_.frame_mismatches[sensor_index];
        ++counters_.skew_drops;
        ++counters_.skew_drops_by_sensor[sensor_index];
        RCLCPP_WARN(get_logger(),
                    "Dropping %s cloud with frame_id '%s' (expected '%s')",
                    sensors_[sensor_index].name.c_str(),
                    cloud->header.frame_id.c_str(),
                    sensors_[sensor_index].frame_id.c_str());
        return;
      }

      const auto stamp_ns = stamp_nanoseconds(*cloud);
      auto update =
          synchronizer_->push(sensor_index, stamp_ns, std::move(cloud),
                              callback_arrival_steady_time);
      for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
        counters_.queue_overflow_drops_by_sensor[sensor] +=
            update.queue_overflow_drops[sensor];
        counters_.skew_drops_by_sensor[sensor] += update.skew_drops[sensor];
        counters_.queue_overflow_drops += update.queue_overflow_drops[sensor];
        counters_.skew_drops += update.skew_drops[sensor];
        counters_.sync_queue_depths[sensor] =
            static_cast<std::uint64_t>(update.queue_depths[sensor]);
        counters_.maximum_sync_queue_depths[sensor] =
            static_cast<std::uint64_t>(update.maximum_queue_depths[sensor]);
      }

      // Parallel subscription callbacks serialize timestamp matching under
      // queue_mutex_ and enqueue under the same outer lock. This preserves the
      // synchronized stamp order even if an earlier callback is descheduled
      // before it reaches the processing queue. The worker releases
      // processing_queue_mutex_ before taking queue_mutex_, so the only nested
      // lock order is queue_mutex_ -> processing_queue_mutex_.
      std::lock_guard<std::mutex> processing_lock(processing_queue_mutex_);
      if (stop_processing_.load()) {
        counters_.processing_queue_rejected_after_stop +=
            update.synchronized_sets.size();
        return;
      }
      for (auto &matched : update.synchronized_sets) {
        SynchronizedClouds synchronized;
        synchronized.clouds = std::move(matched.items);
        synchronized.received_ros_ns = now().nanoseconds();
        synchronized.earliest_callback_arrival_steady_time =
            matched.earliest_arrival_steady_time;
        synchronized.skew_ms =
            static_cast<double>(matched.span_nanoseconds) / 1.0e6;
        ++counters_.synchronized_sets;
        counters_.last_sync_skew_ms = synchronized.skew_ms;
        counters_.maximum_sync_skew_ms =
            std::max(counters_.maximum_sync_skew_ms, synchronized.skew_ms);
        if (processing_queue_.size() >= processing_queue_size_) {
          ++counters_.processing_queue_drops;
          continue;
        }
        synchronized.enqueued_steady_time = std::chrono::steady_clock::now();
        synchronized.sync_queue_dwell_ms =
            std::chrono::duration<double, std::milli>(
                synchronized.enqueued_steady_time -
                matched.earliest_arrival_steady_time)
                .count();
        processing_queue_.push_back(std::move(synchronized));
        counters_.maximum_processing_queue_depth =
            std::max(counters_.maximum_processing_queue_depth,
                     static_cast<std::uint64_t>(processing_queue_.size()));
        processing_queue_changed = true;
      }
    }
    if (processing_queue_changed) {
      processing_queue_condition_.notify_one();
    }
  }

  void processing_loop() {
    while (true) {
      SynchronizedClouds synchronized;
      SteadyClock::time_point processing_start;
      {
        std::unique_lock<std::mutex> lock(processing_queue_mutex_);
        processing_queue_condition_.wait(lock, [this]() {
          return stop_processing_.load() || !processing_queue_.empty();
        });
        if (stop_processing_.load()) {
          return;
        }
        synchronized = std::move(processing_queue_.front());
        processing_queue_.pop_front();
        processing_start = SteadyClock::now();
        ++active_processing_sets_;
      }
      ProcessingActivity processing_activity(*this);
      const auto processing_queue_wait_ms =
          std::chrono::duration<double, std::milli>(
              processing_start - synchronized.enqueued_steady_time)
              .count();
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        counters_.last_sync_queue_dwell_ms = synchronized.sync_queue_dwell_ms;
        counters_.maximum_sync_queue_dwell_ms =
            std::max(counters_.maximum_sync_queue_dwell_ms,
                     synchronized.sync_queue_dwell_ms);
        counters_.last_processing_queue_wait_ms = processing_queue_wait_ms;
        counters_.maximum_processing_queue_wait_ms =
            std::max(counters_.maximum_processing_queue_wait_ms,
                     processing_queue_wait_ms);
      }
      process_synchronized_set(synchronized, processing_start,
                               processing_queue_wait_ms);
    }
  }

  std::size_t processing_queue_depth() const {
    std::lock_guard<std::mutex> lock(processing_queue_mutex_);
    return processing_queue_.size();
  }

  DeskewWaitResult
  deskew_with_odometry_wait(const std::vector<DeskewSensorCloud> &inputs,
                            std::int64_t received_ros_ns) {
    DeskewWaitResult output;
    std::chrono::duration<double, std::milli> blocked_duration{0.0};
    const auto timeout_ns = static_cast<std::int64_t>(
        std::llround(odometry_wait_timeout_s_ * 1.0e9));

    while (true) {
      std::vector<TimedPose3d> samples;
      {
        std::lock_guard<std::mutex> lock(odometry_mutex_);
        samples.assign(odometry_buffer_.begin(), odometry_buffer_.end());
      }
      output.deskew = deskewer_->deskew(inputs, samples);
      if (output.deskew.valid) {
        break;
      }

      const auto current_ros_ns = now().nanoseconds();
      const auto decision = deskew_odometry_wait_decision(
          output.deskew.failure, current_ros_ns, received_ros_ns, timeout_ns,
          eof_finalization_requested_.load(), stop_processing_.load());
      if (decision == DeskewOdometryWaitDecision::kRosTimeTimeout ||
          decision == DeskewOdometryWaitDecision::kEndOfInput) {
        output.timed_out = true;
        break;
      }
      if (decision != DeskewOdometryWaitDecision::kWaitForCoverage) {
        break;
      }
      std::unique_lock<std::mutex> lock(odometry_mutex_);
      const auto blocked_start = std::chrono::steady_clock::now();
      odometry_condition_.wait_for(lock, std::chrono::milliseconds(2));
      blocked_duration += std::chrono::steady_clock::now() - blocked_start;
    }
    output.wait_ms = blocked_duration.count();
    return output;
  }

  void process_synchronized_set(const SynchronizedClouds &synchronized,
                                SteadyClock::time_point processing_start,
                                double processing_queue_wait_ms) {
    if (stop_processing_.load()) {
      return;
    }
    const auto start = processing_start;
    std::array<PerceptionWsLuminarResult, kSensorCount> adapted;
    std::array<std::vector<PointXYZIR>, kSensorCount> points;
    std::array<SegmentationResult, kSensorCount> segmentations;
    MotionCompensationFrame motion;
    ProcessingPhaseTimings phase_timings;
    motion.enabled = motion_compensation_enabled_;

    try {
      // Adaptation and range-image segmentation are independent for all three
      // sensors. Keep the two operations in the same task so the wall clock is
      // max(adapter + segment) instead of sum(adapter) + max(segment).
      const auto sensor_processing_start = std::chrono::steady_clock::now();
      std::array<std::future<SensorProcessingResult>, kSensorCount> futures;
      for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
        const auto cloud = synchronized.clouds[sensor];
        const auto sensor_id = sensors_[sensor].sensor_id;
        futures[sensor] = std::async(std::launch::async, [this, cloud,
                                                          sensor_id]() {
          SensorProcessingResult result;
          const auto task_start = std::chrono::steady_clock::now();
          result.adapted = cloud_adapter_.adapt(*cloud, sensor_id);
          const auto adapter_finish = std::chrono::steady_clock::now();
          result.points = std::move(result.adapted.points);
          result.segmentation = segmenter_->segment(
              result.points, result.adapted.layer_median_elevation_rad);
          const auto segmentation_finish = std::chrono::steady_clock::now();
          result.adapter_latency_ms = std::chrono::duration<double, std::milli>(
                                          adapter_finish - task_start)
                                          .count();
          result.segmentation_latency_ms =
              std::chrono::duration<double, std::milli>(segmentation_finish -
                                                        adapter_finish)
                  .count();
          result.total_latency_ms = std::chrono::duration<double, std::milli>(
                                        segmentation_finish - task_start)
                                        .count();
          return result;
        });
      }
      std::size_t critical_sensor = 0U;
      std::array<SensorProcessingResult, kSensorCount> sensor_processing;
      for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
        sensor_processing[sensor] = futures[sensor].get();
        if (sensor_processing[sensor].total_latency_ms >
            sensor_processing[critical_sensor].total_latency_ms) {
          critical_sensor = sensor;
        }
      }
      for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
        adapted[sensor] = std::move(sensor_processing[sensor].adapted);
        points[sensor] = std::move(sensor_processing[sensor].points);
        segmentations[sensor] =
            std::move(sensor_processing[sensor].segmentation);
      }
      const auto segmentation_finish = std::chrono::steady_clock::now();
      phase_timings.adapter_latency_ms =
          sensor_processing[critical_sensor].adapter_latency_ms;
      phase_timings.segmentation_latency_ms =
          sensor_processing[critical_sensor].segmentation_latency_ms;
      phase_timings.sensor_processing_latency_ms =
          std::chrono::duration<double, std::milli>(segmentation_finish -
                                                    sensor_processing_start)
              .count();

      // Applies to both motion-enabled and motion-disabled processing paths.
      // A set already popped when shutdown linearized is abandoned before any
      // Stage A output is published.
      if (stop_processing_.load()) {
        return;
      }

      auto header = synchronized.clouds[kFront]->header;
      header.frame_id = output_frame_;
      if (motion_compensation_enabled_) {
        const auto motion_compensation_start = std::chrono::steady_clock::now();
        std::vector<DeskewSensorCloud> deskew_inputs;
        deskew_inputs.reserve(kSensorCount);
        for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
          deskew_inputs.push_back(DeskewSensorCloud{
              stamp_nanoseconds(*synchronized.clouds[sensor]),
              sensors_[sensor].transform_base_sensor, &points[sensor],
              adapted[sensor].minimum_emitted_ray_relative_time_s,
              adapted[sensor].maximum_emitted_ray_relative_time_s});
        }
        auto waited = deskew_with_odometry_wait(deskew_inputs,
                                                synchronized.received_ros_ns);
        motion.failure = waited.deskew.failure;
        motion.capture_interval_valid = waited.deskew.capture_interval_valid;
        motion.reference_stamp_ns = waited.deskew.reference_stamp_ns;
        motion.minimum_capture_stamp_ns =
            waited.deskew.minimum_capture_stamp_ns;
        motion.maximum_capture_stamp_ns =
            waited.deskew.maximum_capture_stamp_ns;
        motion.capture_span_ns = waited.deskew.capture_span_ns;
        motion.reference_offset_s =
            static_cast<double>(
                static_cast<long double>(motion.reference_stamp_ns) -
                static_cast<long double>(
                    stamp_nanoseconds(*synchronized.clouds[kFront]))) /
            1.0e9;
        motion.maximum_before_gap_s = waited.deskew.maximum_before_gap_s;
        motion.maximum_after_gap_s = waited.deskew.maximum_after_gap_s;
        motion.maximum_odometry_sample_gap_s =
            waited.deskew.maximum_odometry_sample_gap_s;
        motion.maximum_time_quantization_error_s =
            waited.deskew.maximum_time_quantization_error_s;
        motion.odometry_wait_ms = waited.wait_ms;
        motion.odometry_wait_timed_out = waited.timed_out;
        motion.deskewed_points = waited.deskew.deskewed_points;
        motion.bucket_count = waited.deskew.bucket_count;
        phase_timings.motion_compensation_latency_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - motion_compensation_start)
                .count();

        if (stop_processing_.load()) {
          return;
        }
        if (!waited.deskew.valid) {
          motion.dropped = true;
          if (waited.deskew.capture_interval_valid) {
            header.stamp = ros_stamp(waited.deskew.reference_stamp_ns);
          }
          const auto algorithm_finish = std::chrono::steady_clock::now();
          const auto latency_ms = std::chrono::duration<double, std::milli>(
                                      algorithm_finish - start)
                                      .count();
          if (stop_processing_.load()) {
            return;
          }
          const auto sequence = counter_snapshot().processed_sets + 1U;
          const std::string reason =
              std::string("motion compensation dropped synchronized set: ") +
              ego_motion_deskew_failure_name(waited.deskew.failure);

          const bool publish_visualization =
              visualization_enabled_ &&
              (sequence - 1U) % visualization_publish_every_n_sets_ == 0U;
          const MultiSensorMergeResult empty;
          const auto clustered_non_ground_cloud =
              make_cluster_input_cloud(empty, header);
          Cloud segmented_cloud;
          Cloud non_ground_cloud;
          visualization_msgs::msg::MarkerArray marker_message;
          if (publish_visualization) {
            segmented_cloud = make_cloud(empty, header, false);
            non_ground_cloud = make_cloud(empty, header, true);
            marker_message = make_markers(empty, header);
          }
          std::unique_lock<std::mutex> publish_lock(publish_gate_mutex_);
          if (stop_processing_.load()) {
            return;
          }
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            ++counters_.processed_sets;
            ++counters_.motion_compensation_dropped_sets;
            counters_.odometry_wait_timeouts += waited.timed_out ? 1U : 0U;
            counters_.last_latency_ms = latency_ms;
            counters_.maximum_latency_ms =
                std::max(counters_.maximum_latency_ms, latency_ms);
            counters_.maximum_odometry_wait_ms =
                std::max(counters_.maximum_odometry_wait_ms, waited.wait_ms);
          }
          const auto output_start = std::chrono::steady_clock::now();
          clustered_non_ground_publisher_->publish(clustered_non_ground_cloud);
          {
            // This compact cloud is the mandatory Stage-A algorithm boundary
            // consumed by Stage B.  Account it immediately after the publish
            // succeeds; optional visualization/diagnostic failures must not
            // make the authoritative output counter lag a delivered sample.
            std::lock_guard<std::mutex> lock(queue_mutex_);
            ++counters_.published_output_sets;
            counters_.last_output_header_stamp_ns =
                stamp_nanoseconds(header.stamp);
          }
          if (publish_visualization) {
            segmented_publisher_->publish(segmented_cloud);
            non_ground_publisher_->publish(non_ground_cloud);
            marker_publisher_->publish(marker_message);
          }
          const auto output_finish = std::chrono::steady_clock::now();
          const auto output_latency_ms =
              std::chrono::duration<double, std::milli>(output_finish -
                                                        output_start)
                  .count();
          const auto total_latency_ms =
              std::chrono::duration<double, std::milli>(output_finish - start)
                  .count();
          const auto post_sync_wall_latency_ms =
              std::chrono::duration<double, std::milli>(
                  output_finish - synchronized.enqueued_steady_time)
                  .count();
          const auto application_end_to_end_wall_latency_ms =
              std::chrono::duration<double, std::milli>(
                  output_finish -
                  synchronized.earliest_callback_arrival_steady_time)
                  .count();
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            counters_.published_visualization_sets +=
                publish_visualization ? 1U : 0U;
            counters_.last_output_latency_ms = output_latency_ms;
            counters_.maximum_output_latency_ms = std::max(
                counters_.maximum_output_latency_ms, output_latency_ms);
            counters_.last_total_latency_ms = total_latency_ms;
            counters_.maximum_total_latency_ms =
                std::max(counters_.maximum_total_latency_ms, total_latency_ms);
            counters_.last_post_sync_wall_latency_ms =
                post_sync_wall_latency_ms;
            counters_.maximum_post_sync_wall_latency_ms =
                std::max(counters_.maximum_post_sync_wall_latency_ms,
                         post_sync_wall_latency_ms);
            counters_.last_application_end_to_end_wall_latency_ms =
                application_end_to_end_wall_latency_ms;
            counters_.maximum_application_end_to_end_wall_latency_ms = std::max(
                counters_.maximum_application_end_to_end_wall_latency_ms,
                application_end_to_end_wall_latency_ms);
          }
          std_msgs::msg::Float64 latency_message;
          latency_message.data = latency_ms;
          latency_publisher_->publish(latency_message);
          publish_motion_compensation_drop_diagnostic(
              header, synchronized.skew_ms, reason, motion, latency_ms,
              output_latency_ms, total_latency_ms, processing_queue_wait_ms,
              synchronized.sync_queue_dwell_ms, post_sync_wall_latency_ms,
              application_end_to_end_wall_latency_ms, publish_visualization,
              phase_timings);
          publish_lock.unlock();
          RCLCPP_WARN(get_logger(), "%s", reason.c_str());
          return;
        }
        motion.applied = true;
        header.stamp = ros_stamp(waited.deskew.reference_stamp_ns);
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          ++counters_.motion_compensation_applied_sets;
          counters_.maximum_odometry_wait_ms =
              std::max(counters_.maximum_odometry_wait_ms, waited.wait_ms);
        }
      }

      const auto next_sequence = counter_snapshot().processed_sets + 1U;
      const bool publish_visualization =
          visualization_enabled_ &&
          (next_sequence - 1U) % visualization_publish_every_n_sets_ == 0U;
      const auto merge_start = std::chrono::steady_clock::now();
      std::vector<SensorSegmentation> sensor_results;
      sensor_results.reserve(kSensorCount);
      for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
        SensorSegmentation result;
        result.sensor_id = sensors_[sensor].sensor_id;
        result.min_azimuth_rad = segmenter_->config().min_azimuth_rad;
        result.max_azimuth_rad = segmenter_->config().max_azimuth_rad;
        result.transform_to_output = motion.applied
                                         ? RigidTransform3d{}
                                         : sensors_[sensor].transform_to_base;
        result.points = std::move(points[sensor]);
        result.segmentation = std::move(segmentations[sensor]);
        sensor_results.push_back(std::move(result));
      }
      const auto merged = merger_->merge(sensor_results, publish_visualization);
      phase_timings.merge_latency_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - merge_start)
              .count();

      const auto algorithm_finish = std::chrono::steady_clock::now();
      const auto latency_ms =
          std::chrono::duration<double, std::milli>(algorithm_finish - start)
              .count();
      if (stop_processing_.load()) {
        return;
      }
      const auto clustered_non_ground_cloud =
          make_cluster_input_cloud(merged, header);
      Cloud segmented_cloud;
      Cloud non_ground_cloud;
      visualization_msgs::msg::MarkerArray marker_message;
      if (publish_visualization) {
        segmented_cloud = make_cloud(merged, header, false);
        non_ground_cloud = make_cloud(merged, header, true);
        marker_message = make_markers(merged, header);
      }
      std::unique_lock<std::mutex> publish_lock(publish_gate_mutex_);
      if (stop_processing_.load()) {
        return;
      }
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        ++counters_.processed_sets;
        counters_.last_latency_ms = latency_ms;
        counters_.maximum_latency_ms =
            std::max(counters_.maximum_latency_ms, latency_ms);
      }
      const auto output_start = std::chrono::steady_clock::now();
      clustered_non_ground_publisher_->publish(clustered_non_ground_cloud);
      {
        // Keep the finalizer's mandatory-output accounting linearized to the
        // actual Stage-A boundary publication, before optional products.
        std::lock_guard<std::mutex> lock(queue_mutex_);
        ++counters_.published_output_sets;
        counters_.last_output_header_stamp_ns = stamp_nanoseconds(header.stamp);
      }
      if (publish_visualization) {
        segmented_publisher_->publish(segmented_cloud);
        non_ground_publisher_->publish(non_ground_cloud);
        marker_publisher_->publish(marker_message);
      }
      const auto output_finish = std::chrono::steady_clock::now();
      const auto output_latency_ms = std::chrono::duration<double, std::milli>(
                                         output_finish - output_start)
                                         .count();
      const auto total_latency_ms =
          std::chrono::duration<double, std::milli>(output_finish - start)
              .count();
      const auto post_sync_wall_latency_ms =
          std::chrono::duration<double, std::milli>(
              output_finish - synchronized.enqueued_steady_time)
              .count();
      const auto application_end_to_end_wall_latency_ms =
          std::chrono::duration<double, std::milli>(
              output_finish -
              synchronized.earliest_callback_arrival_steady_time)
              .count();
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        counters_.published_visualization_sets +=
            publish_visualization ? 1U : 0U;
        counters_.last_output_latency_ms = output_latency_ms;
        counters_.maximum_output_latency_ms =
            std::max(counters_.maximum_output_latency_ms, output_latency_ms);
        counters_.last_total_latency_ms = total_latency_ms;
        counters_.maximum_total_latency_ms =
            std::max(counters_.maximum_total_latency_ms, total_latency_ms);
        counters_.last_post_sync_wall_latency_ms = post_sync_wall_latency_ms;
        counters_.maximum_post_sync_wall_latency_ms =
            std::max(counters_.maximum_post_sync_wall_latency_ms,
                     post_sync_wall_latency_ms);
        counters_.last_application_end_to_end_wall_latency_ms =
            application_end_to_end_wall_latency_ms;
        counters_.maximum_application_end_to_end_wall_latency_ms =
            std::max(counters_.maximum_application_end_to_end_wall_latency_ms,
                     application_end_to_end_wall_latency_ms);
      }

      std_msgs::msg::Float64 latency_message;
      latency_message.data = latency_ms;
      latency_publisher_->publish(latency_message);
      publish_diagnostics(
          header, adapted, sensor_results, merged, synchronized.skew_ms,
          latency_ms, output_latency_ms, total_latency_ms,
          processing_queue_wait_ms, synchronized.sync_queue_dwell_ms,
          post_sync_wall_latency_ms, application_end_to_end_wall_latency_ms,
          publish_visualization, motion, phase_timings);
      publish_lock.unlock();
    } catch (const std::exception &error) {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        ++counters_.processing_errors;
      }
      auto header = synchronized.clouds[kFront]->header;
      header.frame_id = output_frame_;
      std::unique_lock<std::mutex> publish_lock(publish_gate_mutex_);
      if (stop_processing_.load()) {
        return;
      }
      publish_error_diagnostic(header, synchronized.skew_ms, error.what(),
                               motion, synchronized.sync_queue_dwell_ms,
                               processing_queue_wait_ms);
      publish_lock.unlock();
      RCLCPP_ERROR(get_logger(), "Stage A set failed: %s", error.what());
    }
  }

  Cloud make_cloud(const MultiSensorMergeResult &merged,
                   const std_msgs::msg::Header &header,
                   bool non_ground_only) const {
    using sensor_msgs::msg::PointField;
    constexpr std::uint32_t kPointStep = 48U;

    const auto point_count =
        non_ground_only
            ? static_cast<std::size_t>(std::count_if(
                  merged.points.begin(), merged.points.end(),
                  [](const MergedPoint &point) { return point.label >= 0; }))
            : merged.points.size();

    Cloud cloud;
    cloud.header = header;
    cloud.height = 1U;
    cloud.width = static_cast<std::uint32_t>(point_count);
    cloud.fields = {
        point_field("x", 0U, PointField::FLOAT32),
        point_field("y", 4U, PointField::FLOAT32),
        point_field("z", 8U, PointField::FLOAT32),
        point_field("intensity", 12U, PointField::FLOAT32),
        point_field("label", 16U, PointField::INT32),
        point_field("sensor_id", 20U, PointField::UINT16),
        point_field("class", 22U, PointField::UINT8),
        point_field("ring", 24U, PointField::UINT16),
        point_field("range", 28U, PointField::FLOAT32),
        point_field("azimuth", 32U, PointField::FLOAT32),
        point_field("elevation", 36U, PointField::FLOAT32),
        point_field("timestamp", 40U, PointField::FLOAT64),
    };
    cloud.is_bigendian = false;
    cloud.point_step = kPointStep;
    cloud.row_step = cloud.point_step * cloud.width;
    cloud.data.resize(static_cast<std::size_t>(cloud.row_step), 0U);
    cloud.is_dense = true;

    std::size_t output_index = 0U;
    for (const auto &point : merged.points) {
      if (non_ground_only && point.label < 0) {
        continue;
      }
      auto *output = cloud.data.data() + output_index * kPointStep;
      write_value(output, 0U, static_cast<float>(point.x));
      write_value(output, 4U, static_cast<float>(point.y));
      write_value(output, 8U, static_cast<float>(point.z));
      write_value(output, 12U, static_cast<float>(point.intensity));
      write_value(output, 16U, point.label);
      write_value(output, 20U, point.sensor_id);
      write_value(output, 22U, static_cast<std::uint8_t>(point.point_class));
      write_value(output, 24U, point.ring);
      write_value(output, 28U, static_cast<float>(point.range));
      write_value(output, 32U, static_cast<float>(point.azimuth));
      write_value(output, 36U, static_cast<float>(point.elevation));
      write_value(output, 40U, point.relative_time_s);
      ++output_index;
    }
    return cloud;
  }

  Cloud make_cluster_input_cloud(const MultiSensorMergeResult &merged,
                                 const std_msgs::msg::Header &header) const {
    using sensor_msgs::msg::PointField;
    constexpr std::uint32_t kPointStep = 20U;
    const auto point_count = static_cast<std::size_t>(std::count_if(
        merged.points.begin(), merged.points.end(),
        [](const MergedPoint &point) { return point.label >= 0; }));

    Cloud cloud;
    cloud.header = header;
    cloud.height = 1U;
    cloud.width = static_cast<std::uint32_t>(point_count);
    cloud.fields = {
        point_field("x", 0U, PointField::FLOAT32),
        point_field("y", 4U, PointField::FLOAT32),
        point_field("z", 8U, PointField::FLOAT32),
        point_field("label", 12U, PointField::INT32),
        point_field("relative_time_s", 16U, PointField::FLOAT32),
    };
    cloud.is_bigendian = false;
    cloud.point_step = kPointStep;
    cloud.row_step = cloud.point_step * cloud.width;
    cloud.data.resize(static_cast<std::size_t>(cloud.row_step), 0U);
    cloud.is_dense = true;

    std::size_t output_index = 0U;
    for (const auto &point : merged.points) {
      if (point.label < 0) {
        continue;
      }
      auto *output = cloud.data.data() + output_index * kPointStep;
      write_value(output, 0U, static_cast<float>(point.x));
      write_value(output, 4U, static_cast<float>(point.y));
      write_value(output, 8U, static_cast<float>(point.z));
      write_value(output, 12U, point.label);
      write_value(output, 16U, static_cast<float>(point.relative_time_s));
      ++output_index;
    }
    return cloud;
  }

  visualization_msgs::msg::MarkerArray
  make_markers(const MultiSensorMergeResult &merged,
               const std_msgs::msg::Header &header) const {
    visualization_msgs::msg::MarkerArray output;
    visualization_msgs::msg::Marker clear;
    clear.header = header;
    clear.ns = "segmentation_aabb";
    clear.id = 0;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    output.markers.push_back(std::move(clear));

    output.markers.reserve(merged.clusters.size() + 1U);
    for (const auto &cluster : merged.clusters) {
      if (cluster.point_offsets.size() < marker_minimum_points_) {
        continue;
      }
      visualization_msgs::msg::Marker marker;
      marker.header = header;
      marker.ns = "segmentation_aabb";
      marker.id = cluster.label;
      marker.type = visualization_msgs::msg::Marker::CUBE;
      marker.action = visualization_msgs::msg::Marker::ADD;
      marker.pose.position.x =
          0.5 * (cluster.minimum[0U] + cluster.maximum[0U]);
      marker.pose.position.y =
          0.5 * (cluster.minimum[1U] + cluster.maximum[1U]);
      marker.pose.position.z =
          0.5 * (cluster.minimum[2U] + cluster.maximum[2U]);
      marker.pose.orientation.w = 1.0;
      marker.scale.x = std::max(marker_minimum_scale_m_,
                                cluster.maximum[0U] - cluster.minimum[0U]);
      marker.scale.y = std::max(marker_minimum_scale_m_,
                                cluster.maximum[1U] - cluster.minimum[1U]);
      marker.scale.z = std::max(marker_minimum_scale_m_,
                                cluster.maximum[2U] - cluster.minimum[2U]);

      const auto color_seed =
          static_cast<std::uint32_t>(cluster.label >= 0 ? cluster.label : 0);
      marker.color.r =
          static_cast<float>(64U + (53U * color_seed) % 192U) / 255.0F;
      marker.color.g =
          static_cast<float>(64U + (97U * color_seed) % 192U) / 255.0F;
      marker.color.b =
          static_cast<float>(64U + (193U * color_seed) % 192U) / 255.0F;
      marker.color.a = static_cast<float>(marker_alpha_);
      output.markers.push_back(std::move(marker));
    }
    return output;
  }

  RuntimeCounters counter_snapshot() const {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    return counters_;
  }

  static bool
  publisher_source_timing_degraded(const RuntimeCounters &counters) noexcept {
    return std::any_of(
        counters.input_transport_timing.begin(),
        counters.input_transport_timing.end(),
        [](const auto &timing) { return timing.publisher_source.degraded(); });
  }

  static bool
  rmw_received_timing_degraded(const RuntimeCounters &counters) noexcept {
    return std::any_of(
        counters.input_transport_timing.begin(),
        counters.input_transport_timing.end(),
        [](const auto &timing) { return timing.rmw_received.degraded(); });
  }

  static bool
  callback_entry_timing_degraded(const RuntimeCounters &counters) noexcept {
    return std::any_of(counters.input_transport_timing.begin(),
                       counters.input_transport_timing.end(),
                       [](const auto &timing) {
                         return timing.callback_entry_steady.degraded();
                       });
  }

  static bool
  input_transport_timing_degraded(const RuntimeCounters &counters) noexcept {
    return publisher_source_timing_degraded(counters) ||
           rmw_received_timing_degraded(counters) ||
           callback_entry_timing_degraded(counters);
  }

  static std::string
  input_transport_timing_state(const RuntimeCounters &counters) {
    if (publisher_source_timing_degraded(counters)) {
      return "publisher_source_gap_or_timestamp_anomaly";
    }
    if (rmw_received_timing_degraded(counters)) {
      return "rmw_receive_gap_or_timestamp_anomaly_without_publisher_source_"
             "issue";
    }
    if (callback_entry_timing_degraded(counters)) {
      return "executor_callback_entry_gap_without_rmw_receive_issue";
    }
    return "ok";
  }

  static void
  add_timestamp_gap_values(DiagnosticStatus &status, const std::string &prefix,
                           const TimestampGapStatistics &statistics) {
    add_value(status, prefix + "observations",
              count_string(statistics.observations));
    add_value(status, prefix + "positive_timestamps",
              count_string(statistics.positive_timestamps));
    add_value(status, prefix + "non_positive_timestamps",
              count_string(statistics.non_positive_timestamps));
    add_value(status, prefix + "non_strict_order_transitions",
              count_string(statistics.non_strict_order_transitions));
    add_value(status, prefix + "last_gap_ms",
              number_string(
                  timing_nanoseconds_to_milliseconds(statistics.last_gap_ns)));
    add_value(status, prefix + "maximum_gap_ms",
              number_string(timing_nanoseconds_to_milliseconds(
                  statistics.maximum_gap_ns)));
    add_value(status, prefix + "gaps_over_threshold",
              count_string(statistics.gaps_over_threshold));
  }

  void
  add_input_transport_timing_values(DiagnosticStatus &status,
                                    const RuntimeCounters &counters) const {
    add_value(status, "input_transport_gap_warning_ms",
              number_string(input_transport_gap_warning_ms_));
    add_value(
        status, "input_transport_timing_contract",
        "publisher_source_and_rmw_received_from_rclcpp_message_info;callback_"
        "entry_from_steady_clock_before_application_mutexes;per_sensor_"
        "bounded_scalar_state_only");
    add_value(status, "input_transport_timing_state",
              input_transport_timing_state(counters));
    for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
      const auto prefix = sensors_[sensor].name + ".";
      const auto &timing = counters.input_transport_timing[sensor];
      add_timestamp_gap_values(status, prefix + "publisher_source_timestamp_",
                               timing.publisher_source);
      add_timestamp_gap_values(status, prefix + "rmw_received_timestamp_",
                               timing.rmw_received);
      add_timestamp_gap_values(status, prefix + "callback_entry_steady_",
                               timing.callback_entry_steady);
    }
  }

  void
  add_motion_compensation_values(DiagnosticStatus &status,
                                 const RuntimeCounters &counters,
                                 const MotionCompensationFrame &motion) const {
    add_value(status, "motion_compensation_enabled",
              motion.enabled ? "true" : "false");
    add_value(status, "motion_compensation_applied",
              motion.applied ? "true" : "false");
    add_value(status, "motion_compensation_drop",
              motion.dropped ? "true" : "false");
    add_value(status, "motion_compensation_failure",
              ego_motion_deskew_failure_name(motion.failure));
    add_value(status, "motion_compensation_applied_sets",
              count_string(counters.motion_compensation_applied_sets));
    add_value(status, "motion_compensation_dropped_sets",
              count_string(counters.motion_compensation_dropped_sets));
    add_value(status, "motion_compensation_reference_stamp_ns",
              count_string(motion.reference_stamp_ns));
    add_value(status, "motion_compensation_capture_interval_valid",
              motion.capture_interval_valid ? "true" : "false");
    add_value(status, "motion_compensation_reference_time",
              motion_compensation_reference_time_);
    add_value(status, "motion_compensation_reference_interval_source",
              "ALL_FINITE_EMITTED_RAY_TIMESTAMPS_BEFORE_RETURN_FILTERING");
    add_value(status, "motion_compensation_reference_offset_s",
              number_string(motion.reference_offset_s));
    add_value(
        status, "motion_compensation_capture_span_s",
        number_string(static_cast<double>(motion.capture_span_ns) / 1.0e9));
    add_value(status, "motion_compensation_maximum_capture_span_limit_s",
              number_string(motion_compensation_maximum_capture_span_s_));
    add_value(status, "motion_compensation_bucket_width_s",
              number_string(motion_compensation_bucket_width_s_));
    add_value(status, "motion_compensation_bucket_count",
              count_string(motion.bucket_count));
    add_value(status, "motion_compensation_maximum_time_quantization_error_s",
              number_string(motion.maximum_time_quantization_error_s));
    add_value(status, "motion_compensation_deskewed_points",
              count_string(motion.deskewed_points));
    add_value(status, "odometry_messages",
              count_string(counters.odometry_messages));
    add_value(status, "odometry_frame_errors",
              count_string(counters.odometry_frame_errors));
    add_value(status, "odometry_buffer_epoch_resets",
              count_string(counters.odometry_buffer_epoch_resets));
    add_value(status, "odometry_samples_discarded_on_epoch_reset",
              count_string(
                  counters.odometry_samples_discarded_on_epoch_reset));
    add_value(status, "odometry_epoch_reset_clock", "ROS_TIME");
    add_value(status, "odometry_buffer_s", number_string(odometry_buffer_s_));
    add_value(status, "odometry_buffer_coverage_contract",
              "canonical_15.0s_exceeds_two_64_frame_queues_at_10hz_plus_0.12s_"
              "scan_span_equals_12.92s");
    add_value(status, "odometry_buffer_runtime_invariant",
              "buffer_seconds_at_least_(sync_queue_size+processing_queue_"
              "size)/10hz+maximum_capture_span_s");
    add_value(status, "odometry_subscription_qos_depth",
              count_string(kOdometryQosDepth));
    add_value(status, "odometry_subscription_qos_coverage_contract",
              "4000_samples_covers_20s_at_approximately_200hz_and_exceeds_"
              "the_canonical_15s_buffer");
    add_value(status, "odom_maximum_side_gap_limit_s",
              number_string(odometry_maximum_side_gap_s_));
    add_value(status, "odom_before_gap_s",
              number_string(motion.maximum_before_gap_s));
    add_value(status, "odom_after_gap_s",
              number_string(motion.maximum_after_gap_s));
    add_value(status, "odom_maximum_sample_gap_s",
              number_string(motion.maximum_odometry_sample_gap_s));
    add_value(status, "odometry_wait_ms",
              number_string(motion.odometry_wait_ms));
    add_value(status, "maximum_odometry_wait_ms",
              number_string(counters.maximum_odometry_wait_ms));
    add_value(status, "odometry_wait_timed_out",
              motion.odometry_wait_timed_out ? "true" : "false");
    add_value(status, "odometry_wait_timeouts",
              count_string(counters.odometry_wait_timeouts));
    add_value(status, "motion_compensation_output_policy",
              "fail_closed_empty_algorithm_cloud");
  }

  void publish_diagnostics(
      const std_msgs::msg::Header &header,
      const std::array<PerceptionWsLuminarResult, kSensorCount> &adapted,
      const std::vector<SensorSegmentation> &sensor_results,
      const MultiSensorMergeResult &merged, double skew_ms, double latency_ms,
      double output_latency_ms, double total_latency_ms,
      double processing_queue_wait_ms, double sync_queue_dwell_ms,
      double post_sync_wall_latency_ms,
      double application_end_to_end_wall_latency_ms,
      bool visualization_published, const MotionCompensationFrame &motion,
      const ProcessingPhaseTimings &phase_timings) {
    const auto counters = counter_snapshot();
    diagnostic_msgs::msg::DiagnosticArray message;
    message.header = header;
    DiagnosticStatus status;
    status.name = "lidar_detection/point_cloud_segmentation";
    status.hardware_id = "laguna_av24_perception_ws_three_lidar";
    const bool synchronization_degraded = counters.queue_overflow_drops > 0U ||
                                          counters.skew_drops > 0U ||
                                          counters.processing_queue_drops > 0U;
    const bool transport_timing_degraded =
        input_transport_timing_degraded(counters);
    const bool latency_degraded = latency_ms >= latency_warning_ms_;
    status.level = (synchronization_degraded || transport_timing_degraded ||
                    latency_degraded)
                       ? DiagnosticStatus::WARN
                       : DiagnosticStatus::OK;
    if (synchronization_degraded) {
      status.message = "three-LiDAR synchronization dropped input clouds";
    } else if (transport_timing_degraded) {
      status.message = "three-LiDAR input transport timing degraded: " +
                       input_transport_timing_state(counters);
    } else if (latency_degraded) {
      status.message = "segmentation exceeded the 100 ms Laguna frame period";
    } else {
      status.message = motion.applied ? "three-LiDAR set segmented and deskewed"
                                      : "three-LiDAR set segmented";
    }
    add_value(status, "pixel_collision_policy",
              "highest_reflectance_unique_return");
    add_value(status, "column_hole_fill_policy",
              "nearest_same_column_non_empty_arithmetic_mean");
    add_value(status, "ground_pair_observability_policy",
              "minimum_3d_connecting_vector_distance");
    add_value(status, "ngrir_observed_recovery_policy",
              segmenter_->config().ngrir_observed_recovery.enabled
                  ? "original_observed_return_supported_by_original_non_ground_"
                    "same_final_bfs_label"
                  : "disabled");
    add_value(status, "ngrir_observed_recovery_enabled",
              segmenter_->config().ngrir_observed_recovery.enabled ? "true"
                                                                   : "false");
    add_value(
        status, "ngrir_observed_recovery_max_range_delta_m",
        number_string(
            segmenter_->config().ngrir_observed_recovery.max_range_delta_m));
    add_value(status, "ngrir_observed_recovery_max_same_label_3d_distance_m",
              number_string(
                  segmenter_->config()
                      .ngrir_observed_recovery.max_same_label_3d_distance_m));
    add_value(status, "input_existence_probability_policy",
              "sdk_existence_probability_minimum_uint8");
    add_value(status, "merged_vertical_ground_cleanup_policy",
              merger_->config().vertical_ground_cleanup.enabled
                  ? "post_merge_thin_cluster_low_or_under_supported_"
                    "reclassify_ground"
                  : "disabled");
    add_value(status, "merged_vertical_ground_cleanup_enabled",
              merger_->config().vertical_ground_cleanup.enabled ? "true"
                                                                : "false");
    add_value(
        status, "merged_minimum_vertical_span_m",
        number_string(
            merger_->config().vertical_ground_cleanup.minimum_vertical_span_m));
    add_value(
        status, "merged_maximum_ground_height_m",
        number_string(
            merger_->config().vertical_ground_cleanup.maximum_ground_height_m));
    add_value(
        status, "merged_minimum_elevated_cluster_points",
        count_string(
            merger_->config()
                .vertical_ground_cleanup.minimum_elevated_cluster_points));
    add_value(
        status, "minimum_existence_probability_uint8",
        count_string(cloud_adapter_.minimum_existence_probability_percent()));
    add_value(
        status, "minimum_ground_pair_distance_m",
        number_string(segmenter_->config().minimum_ground_pair_distance_m));
    add_value(status, "sync_transport_reorder_buffer_contract",
              "bounded_per_sensor_header_stamp_sorted_queue");
    add_value(status, "sync_queue_capacity", count_string(sync_queue_size_));
    add_value(status, "sync_input_qos_depth", count_string(input_qos_depth_));
    add_value(status, "lidar_subscription_callback_group_policy",
              "one_mutually_exclusive_group_per_sensor");
    add_value(status, "odometry_subscription_callback_group_policy",
              motion_compensation_enabled_ ? "separate_mutually_exclusive_group"
                                           : "disabled");
    add_motion_compensation_values(status, counters, motion);
    add_input_transport_timing_values(status, counters);

    for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
      const auto prefix = sensors_[sensor].name + ".";
      add_value(status, prefix + "received_messages",
                count_string(counters.received_messages[sensor]));
      add_value(status, prefix + "frame_mismatches",
                count_string(counters.frame_mismatches[sensor]));
      add_value(status, prefix + "sync_queue_depth",
                count_string(counters.sync_queue_depths[sensor]));
      add_value(status, prefix + "maximum_sync_queue_depth",
                count_string(counters.maximum_sync_queue_depths[sensor]));
      add_value(status, prefix + "sync_queue_overflow_drops",
                count_string(counters.queue_overflow_drops_by_sensor[sensor]));
      add_value(status, prefix + "sync_skew_drops",
                count_string(counters.skew_drops_by_sensor[sensor]));
      add_value(status, prefix + "input_points",
                count_string(adapted[sensor].stats.input_points));
      add_value(status, prefix + "valid_points",
                count_string(adapted[sensor].stats.valid_points));
      add_value(
          status, prefix + "zero_or_negative_depth",
          count_string(adapted[sensor].stats.zero_or_negative_depth_points));
      add_value(status, prefix + "non_finite_points",
                count_string(adapted[sensor].stats.non_finite_points));
      add_value(
          status, prefix + "rejected_existence_probability_points",
          count_string(
              adapted[sensor].stats.rejected_existence_probability_points));
      add_value(status, prefix + "maximum_ring",
                count_string(adapted[sensor].stats.maximum_ring));
      add_value(status, prefix + "scan_time_min_s",
                number_string(adapted[sensor].stats.minimum_relative_time_s));
      add_value(status, prefix + "scan_time_max_s",
                number_string(adapted[sensor].stats.maximum_relative_time_s));
      add_value(status, prefix + "emitted_ray_time_min_s",
                adapted[sensor].minimum_emitted_ray_relative_time_s.has_value()
                    ? number_string(
                          *adapted[sensor].minimum_emitted_ray_relative_time_s)
                    : "unavailable");
      add_value(status, prefix + "emitted_ray_time_max_s",
                adapted[sensor].maximum_emitted_ray_relative_time_s.has_value()
                    ? number_string(
                          *adapted[sensor].maximum_emitted_ray_relative_time_s)
                    : "unavailable");
      add_value(
          status, prefix + "clusters",
          count_string(sensor_results[sensor].segmentation.stats.clusters));
      add_value(status, prefix + "clustered_points",
                count_string(sensor_results[sensor]
                                 .segmentation.stats.clustered_input_points));
      add_value(
          status, prefix + "ground_points",
          count_string(
              sensor_results[sensor].segmentation.stats.ground_input_points));
      add_value(
          status, prefix + "raw_slope_samples",
          count_string(
              sensor_results[sensor].segmentation.stats.raw_slope_samples));
      add_value(
          status, prefix + "observed_ground_pairs_below_minimum_distance",
          count_string(sensor_results[sensor]
                           .segmentation.stats
                           .observed_ground_pairs_below_minimum_distance));
      add_value(status, prefix + "ground_guard_zero_support_observed_pixels",
                count_string(sensor_results[sensor]
                                 .segmentation.stats
                                 .ground_guard_zero_support_observed_pixels));
      add_value(status, prefix + "smoothed_slope_samples",
                count_string(sensor_results[sensor]
                                 .segmentation.stats.smoothed_slope_samples));
      add_value(
          status, prefix + "pixel_collisions",
          count_string(
              sensor_results[sensor].segmentation.stats.pixel_collisions));
      add_value(status, prefix + "discarded_collision_points",
                count_string(
                    sensor_results[sensor]
                        .segmentation.stats.discarded_collision_input_points));
      add_value(
          status, prefix + "ngrir_repaired_observed_pixels",
          count_string(sensor_results[sensor]
                           .segmentation.stats.ngrir_repaired_observed_pixels));
      add_value(
          status, prefix + "ngrir_observed_recovery_range_rejected_pixels",
          count_string(sensor_results[sensor]
                           .segmentation.stats
                           .ngrir_observed_recovery_range_rejected_pixels));
      add_value(status,
                prefix + "ngrir_observed_recovery_no_same_label_support_pixels",
                count_string(
                    sensor_results[sensor]
                        .segmentation.stats
                        .ngrir_observed_recovery_no_same_label_support_pixels));
      add_value(
          status, prefix + "ngrir_observed_recovery_distance_rejected_pixels",
          count_string(sensor_results[sensor]
                           .segmentation.stats
                           .ngrir_observed_recovery_distance_rejected_pixels));
      add_value(status, prefix + "ngrir_recovered_observed_pixels",
                count_string(
                    sensor_results[sensor]
                        .segmentation.stats.ngrir_recovered_observed_pixels));
      add_value(
          status, prefix + "ngrir_observed_recovery_hash_voxels",
          count_string(
              sensor_results[sensor]
                  .segmentation.stats.ngrir_observed_recovery_hash_voxels));
      add_value(
          status, prefix + "ngrir_observed_recovery_exact_distance_checks",
          count_string(sensor_results[sensor]
                           .segmentation.stats
                           .ngrir_observed_recovery_exact_distance_checks));
    }

    add_value(status, "synchronized_sets",
              count_string(counters.synchronized_sets));
    add_value(status, "processed_sets", count_string(counters.processed_sets));
    add_value(status, "published_output_sets",
              count_string(counters.published_output_sets));
    add_value(status, "processing_errors",
              count_string(counters.processing_errors));
    add_value(status, "processing_queue_depth",
              count_string(processing_queue_depth()));
    add_value(status, "processing_queue_capacity",
              count_string(processing_queue_size_));
    add_value(status, "maximum_processing_queue_depth",
              count_string(counters.maximum_processing_queue_depth));
    add_value(status, "processing_queue_drops",
              count_string(counters.processing_queue_drops));
    add_value(status, "processing_queue_abandoned_on_shutdown",
              count_string(counters.processing_queue_abandoned_on_shutdown));
    add_value(status, "processing_queue_rejected_after_stop",
              count_string(counters.processing_queue_rejected_after_stop));
    add_value(status, "processing_shutdown_contract",
              "stop_linearized_under_processing_queue_mutex;pending_sets_"
              "abandoned;normal_tail_requires_explicit_pre_sigint_drain");
    add_value(status, "sync_queue_dwell_ms",
              number_string(sync_queue_dwell_ms));
    add_value(status, "maximum_sync_queue_dwell_ms",
              number_string(counters.maximum_sync_queue_dwell_ms));
    add_value(status, "processing_queue_wait_ms",
              number_string(processing_queue_wait_ms));
    add_value(status, "maximum_processing_queue_wait_ms",
              number_string(counters.maximum_processing_queue_wait_ms));
    add_value(
        status, "sync_drops_total",
        count_string(counters.queue_overflow_drops + counters.skew_drops));
    add_value(status, "sync_queue_overflow_drops",
              count_string(counters.queue_overflow_drops));
    add_value(status, "sync_skew_drops", count_string(counters.skew_drops));
    add_value(status, "sync_skew_ms", number_string(skew_ms));
    add_value(status, "maximum_sync_skew_ms",
              number_string(counters.maximum_sync_skew_ms));
    add_value(status, "latency_ms", number_string(latency_ms));
    add_value(status, "maximum_latency_ms",
              number_string(counters.maximum_latency_ms));
    add_value(
        status, "phase_timing_contract",
        "sensor_processing_wall_with_critical_sensor_adapter_and_segment");
    add_value(status, "adapter_latency_ms",
              number_string(phase_timings.adapter_latency_ms));
    add_value(status, "segmentation_latency_ms",
              number_string(phase_timings.segmentation_latency_ms));
    add_value(status, "sensor_processing_latency_ms",
              number_string(phase_timings.sensor_processing_latency_ms));
    add_value(status, "motion_compensation_latency_ms",
              number_string(phase_timings.motion_compensation_latency_ms));
    add_value(status, "merge_latency_ms",
              number_string(phase_timings.merge_latency_ms));
    add_value(status, "unattributed_algorithm_latency_ms",
              number_string(std::max(
                  0.0, latency_ms - phase_timings.sensor_processing_latency_ms -
                           phase_timings.motion_compensation_latency_ms -
                           phase_timings.merge_latency_ms)));
    add_value(status, "output_latency_ms", number_string(output_latency_ms));
    add_value(status, "maximum_output_latency_ms",
              number_string(counters.maximum_output_latency_ms));
    add_value(status, "total_latency_ms", number_string(total_latency_ms));
    add_value(status, "maximum_total_latency_ms",
              number_string(counters.maximum_total_latency_ms));
    add_value(status, "post_sync_wall_latency_ms",
              number_string(post_sync_wall_latency_ms));
    add_value(status, "maximum_post_sync_wall_latency_ms",
              number_string(counters.maximum_post_sync_wall_latency_ms));
    add_value(status, "application_end_to_end_wall_latency_ms",
              number_string(application_end_to_end_wall_latency_ms));
    add_value(
        status, "maximum_application_end_to_end_wall_latency_ms",
        number_string(counters.maximum_application_end_to_end_wall_latency_ms));
    add_value(status, "latency_scope_contract",
              "latency_ms_and_total_latency_ms_exclude_sync_and_processing_"
              "queue_wait;post_sync_wall_latency_ms=output_finish_minus_"
              "processing_enqueue_steady_time;application_end_to_end_wall_"
              "latency_ms=output_finish_minus_earliest_lidar_callback_arrival_"
              "steady_time");
    add_value(status, "application_latency_boundary",
              "starts_at_earliest_lidar_subscription_callback_arrival;"
              "excludes_dds_transport_and_executor_delay_before_callback");
    add_value(status, "visualization_published",
              visualization_published ? "true" : "false");
    add_value(status, "visualization_enabled",
              visualization_enabled_ ? "true" : "false");
    add_value(status, "visualization_publish_every_n_sets",
              count_string(visualization_publish_every_n_sets_));
    add_value(status, "published_visualization_sets",
              count_string(counters.published_visualization_sets));
    add_value(status, "merged_clusters",
              count_string(merged.stats.output_clusters));
    add_value(status, "cross_sensor_cluster_unions",
              count_string(merged.stats.cluster_unions));
    add_value(status, "merged_valid_points",
              count_string(merged.stats.valid_input_points));
    add_value(status, "merged_retained_points",
              count_string(merged.stats.retained_points));
    add_value(status, "merged_ngrir_recovered_input_points",
              count_string(merged.stats.recovered_input_points));
    add_value(
        status,
        "merged_vertical_ground_cleanup_retained_ngrir_recovered_points",
        count_string(
            merged.stats.vertical_ground_cleanup_retained_recovered_points));
    add_value(
        status,
        "merged_vertical_ground_cleanup_reclassified_ngrir_recovered_points",
        count_string(
            merged.stats
                .vertical_ground_cleanup_reclassified_recovered_points));
    add_value(
        status, "merged_vertical_ground_cleanup_candidate_clusters",
        count_string(merged.stats.vertical_ground_cleanup_candidate_clusters));
    add_value(status, "merged_vertical_ground_cleanup_reclassified_clusters",
              count_string(
                  merged.stats.vertical_ground_cleanup_reclassified_clusters));
    add_value(
        status, "merged_vertical_ground_cleanup_reclassified_points",
        count_string(merged.stats.vertical_ground_cleanup_reclassified_points));
    message.status.push_back(std::move(status));
    diagnostics_publisher_->publish(message);
  }

  void publish_motion_compensation_drop_diagnostic(
      const std_msgs::msg::Header &header, double skew_ms,
      const std::string &error, const MotionCompensationFrame &motion,
      double latency_ms, double output_latency_ms, double total_latency_ms,
      double processing_queue_wait_ms, double sync_queue_dwell_ms,
      double post_sync_wall_latency_ms,
      double application_end_to_end_wall_latency_ms,
      bool visualization_published,
      const ProcessingPhaseTimings &phase_timings) {
    const auto counters = counter_snapshot();
    diagnostic_msgs::msg::DiagnosticArray message;
    message.header = header;
    DiagnosticStatus status;
    status.name = "lidar_detection/point_cloud_segmentation";
    status.hardware_id = "laguna_av24_perception_ws_three_lidar";
    status.level = DiagnosticStatus::ERROR;
    status.message = error;
    add_motion_compensation_values(status, counters, motion);
    add_input_transport_timing_values(status, counters);
    add_value(status, "empty_algorithm_output_published", "true");
    add_value(status, "synchronized_sets",
              count_string(counters.synchronized_sets));
    add_value(status, "processed_sets", count_string(counters.processed_sets));
    add_value(status, "published_output_sets",
              count_string(counters.published_output_sets));
    add_value(status, "processing_queue_depth",
              count_string(processing_queue_depth()));
    add_value(status, "processing_queue_capacity",
              count_string(processing_queue_size_));
    add_value(status, "sync_queue_dwell_ms",
              number_string(sync_queue_dwell_ms));
    add_value(status, "maximum_sync_queue_dwell_ms",
              number_string(counters.maximum_sync_queue_dwell_ms));
    add_value(status, "processing_queue_wait_ms",
              number_string(processing_queue_wait_ms));
    add_value(status, "maximum_processing_queue_wait_ms",
              number_string(counters.maximum_processing_queue_wait_ms));
    add_value(status, "sync_skew_ms", number_string(skew_ms));
    add_value(status, "latency_ms", number_string(latency_ms));
    add_value(
        status, "phase_timing_contract",
        "sensor_processing_wall_with_critical_sensor_adapter_and_segment");
    add_value(status, "adapter_latency_ms",
              number_string(phase_timings.adapter_latency_ms));
    add_value(status, "segmentation_latency_ms",
              number_string(phase_timings.segmentation_latency_ms));
    add_value(status, "sensor_processing_latency_ms",
              number_string(phase_timings.sensor_processing_latency_ms));
    add_value(status, "motion_compensation_latency_ms",
              number_string(phase_timings.motion_compensation_latency_ms));
    add_value(status, "merge_latency_ms",
              number_string(phase_timings.merge_latency_ms));
    add_value(status, "output_latency_ms", number_string(output_latency_ms));
    add_value(status, "total_latency_ms", number_string(total_latency_ms));
    add_value(status, "post_sync_wall_latency_ms",
              number_string(post_sync_wall_latency_ms));
    add_value(status, "maximum_post_sync_wall_latency_ms",
              number_string(counters.maximum_post_sync_wall_latency_ms));
    add_value(status, "application_end_to_end_wall_latency_ms",
              number_string(application_end_to_end_wall_latency_ms));
    add_value(
        status, "maximum_application_end_to_end_wall_latency_ms",
        number_string(counters.maximum_application_end_to_end_wall_latency_ms));
    add_value(status, "latency_scope_contract",
              "latency_ms_and_total_latency_ms_exclude_sync_and_processing_"
              "queue_wait;post_sync_wall_latency_ms=output_finish_minus_"
              "processing_enqueue_steady_time;application_end_to_end_wall_"
              "latency_ms=output_finish_minus_earliest_lidar_callback_arrival_"
              "steady_time");
    add_value(status, "application_latency_boundary",
              "starts_at_earliest_lidar_subscription_callback_arrival;"
              "excludes_dds_transport_and_executor_delay_before_callback");
    add_value(status, "visualization_published",
              visualization_published ? "true" : "false");
    add_value(status, "visualization_enabled",
              visualization_enabled_ ? "true" : "false");
    message.status.push_back(std::move(status));
    diagnostics_publisher_->publish(message);
  }

  void publish_error_diagnostic(const std_msgs::msg::Header &header,
                                double skew_ms, const std::string &error,
                                const MotionCompensationFrame &motion,
                                double sync_queue_dwell_ms,
                                double processing_queue_wait_ms) {
    const auto counters = counter_snapshot();
    diagnostic_msgs::msg::DiagnosticArray message;
    message.header = header;
    DiagnosticStatus status;
    status.name = "lidar_detection/point_cloud_segmentation";
    status.hardware_id = "laguna_av24_perception_ws_three_lidar";
    status.level = DiagnosticStatus::ERROR;
    status.message = error;
    add_motion_compensation_values(status, counters, motion);
    add_input_transport_timing_values(status, counters);
    add_value(status, "synchronized_sets",
              count_string(counters.synchronized_sets));
    add_value(status, "processed_sets", count_string(counters.processed_sets));
    add_value(status, "published_output_sets",
              count_string(counters.published_output_sets));
    add_value(status, "processing_errors",
              count_string(counters.processing_errors));
    add_value(status, "sync_queue_dwell_ms",
              number_string(sync_queue_dwell_ms));
    add_value(status, "maximum_sync_queue_dwell_ms",
              number_string(counters.maximum_sync_queue_dwell_ms));
    add_value(status, "processing_queue_wait_ms",
              number_string(processing_queue_wait_ms));
    add_value(status, "maximum_processing_queue_wait_ms",
              number_string(counters.maximum_processing_queue_wait_ms));
    add_value(status, "post_sync_wall_latency_ms",
              "unavailable_processing_error_before_output");
    add_value(status, "maximum_post_sync_wall_latency_ms",
              number_string(counters.maximum_post_sync_wall_latency_ms));
    add_value(status, "application_end_to_end_wall_latency_ms",
              "unavailable_processing_error_before_output");
    add_value(
        status, "maximum_application_end_to_end_wall_latency_ms",
        number_string(counters.maximum_application_end_to_end_wall_latency_ms));
    add_value(status, "latency_scope_contract",
              "latency_ms_and_total_latency_ms_exclude_sync_and_processing_"
              "queue_wait;post_sync_wall_latency_ms=output_finish_minus_"
              "processing_enqueue_steady_time;application_end_to_end_wall_"
              "latency_ms=output_finish_minus_earliest_lidar_callback_arrival_"
              "steady_time");
    add_value(status, "application_latency_boundary",
              "starts_at_earliest_lidar_subscription_callback_arrival;"
              "excludes_dds_transport_and_executor_delay_before_callback");
    add_value(status, "sync_skew_ms", number_string(skew_ms));
    message.status.push_back(std::move(status));
    diagnostics_publisher_->publish(message);
  }

  std::array<SensorConfig, kSensorCount> sensors_;
  PerceptionWsLuminarAdapter cloud_adapter_;
  std::unique_ptr<RangeImageSegmenter> segmenter_;
  std::unique_ptr<MultiSensorMerger> merger_;
  std::unique_ptr<EgoMotionDeskewer> deskewer_;
  std::unique_ptr<ThreeSensorApproximateTimeSynchronizer<CloudConstPtr>>
      synchronizer_;

  std::string output_frame_;
  std::string odometry_topic_;
  std::string map_frame_;
  std::string ego_child_frame_;
  std::int64_t sync_tolerance_ns_{1000000LL};
  std::size_t sync_queue_size_{64U};
  std::size_t input_qos_depth_{64U};
  std::size_t processing_queue_size_{64U};
  std::string input_reliability_{"reliable"};
  bool strict_input_frame_id_{true};
  bool motion_compensation_enabled_{true};
  double odometry_maximum_side_gap_s_{0.020};
  double motion_compensation_maximum_capture_span_s_{0.120};
  double motion_compensation_bucket_width_s_{0.005};
  std::string motion_compensation_reference_time_{"scan_midpoint"};
  double odometry_buffer_s_{15.0};
  double odometry_wait_timeout_s_{0.100};
  double ego_rear_to_cg_x_m_{1.248};
  double latency_warning_ms_{100.0};
  double input_transport_gap_warning_ms_{150.0};
  std::int64_t input_transport_gap_warning_ns_{150000000LL};
  double marker_alpha_{0.35};
  double marker_minimum_scale_m_{0.05};
  std::size_t marker_minimum_points_{5U};
  bool visualization_enabled_{true};
  std::size_t visualization_publish_every_n_sets_{5U};

  std::string segmented_topic_;
  std::string non_ground_topic_;
  std::string clustered_non_ground_topic_;
  std::string markers_topic_;
  std::string diagnostics_topic_;
  std::string latency_topic_;

  std::array<rclcpp::CallbackGroup::SharedPtr, kSensorCount>
      lidar_callback_groups_;
  std::array<rclcpp::Subscription<Cloud>::SharedPtr, kSensorCount>
      subscriptions_;
  rclcpp::CallbackGroup::SharedPtr odometry_callback_group_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
      odometry_subscription_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr
      finalize_replay_window_service_;
  rclcpp::Publisher<Cloud>::SharedPtr segmented_publisher_;
  rclcpp::Publisher<Cloud>::SharedPtr non_ground_publisher_;
  rclcpp::Publisher<Cloud>::SharedPtr clustered_non_ground_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      marker_publisher_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr latency_publisher_;

  mutable std::mutex queue_mutex_;
  RuntimeCounters counters_;
  // Protected by queue_mutex_.  Set only by an explicit quiet finalization;
  // consumed by the first callback admitted for the following replay window.
  bool reset_input_transport_timing_on_next_receive_{false};

  mutable std::mutex finalize_state_mutex_;
  std::uint64_t receive_callbacks_active_{0U};
  std::uint64_t receive_callbacks_started_{0U};
  std::uint64_t receive_callbacks_completed_{0U};
  std::optional<SteadyClock::time_point> last_receive_callback_arrival_;
  std::atomic<bool> eof_finalization_requested_{false};

  mutable std::mutex odometry_mutex_;
  std::condition_variable odometry_condition_;
  std::deque<TimedPose3d> odometry_buffer_;
  ReplayEpochGuard odometry_replay_epoch_guard_;

  mutable std::mutex processing_queue_mutex_;
  std::condition_variable processing_queue_condition_;
  std::deque<SynchronizedClouds> processing_queue_;
  std::uint64_t active_processing_sets_{0U};
  mutable std::mutex publish_gate_mutex_;
  std::atomic<bool> stop_processing_{false};
  std::thread processing_thread_;
};

} // namespace lidar_detection

#ifdef LIDAR_DETECTION_COMPONENT_BUILD
RCLCPP_COMPONENTS_REGISTER_NODE(lidar_detection::LagunaSegmentationNode)
#else
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<lidar_detection::LagunaSegmentationNode>();
    // Three independent LiDAR callback groups, odometry, and the default
    // service group must be able to make progress concurrently during 1x bag
    // replay. The component build remains governed by its container executor.
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions{},
                                                      5U);
    executor.add_node(node);
    executor.spin();
    executor.remove_node(node);
  } catch (const std::exception &error) {
    RCLCPP_FATAL(rclcpp::get_logger("laguna_segmentation"), "Fatal error: %s",
                 error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
#endif
