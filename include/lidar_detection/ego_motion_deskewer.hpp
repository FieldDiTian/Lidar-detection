#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Geometry>

#include "lidar_detection/segmentation_types.hpp"

namespace lidar_detection {

/// A rigid map <- child pose sampled at a ROS timestamp.
struct Pose3d {
  Eigen::Vector3d translation{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
};

struct TimedPose3d {
  std::int64_t stamp_ns{0};
  Pose3d pose;
};

/// One decoded sensor cloud. `transform_base_sensor` maps sensor-frame points
/// into base_link at the point's capture instant.
struct DeskewSensorCloud {
  std::int64_t header_stamp_ns{0};
  Eigen::Isometry3d transform_base_sensor{Eigen::Isometry3d::Identity()};
  std::vector<PointXYZIR> *points{nullptr};
};

struct EgoMotionDeskewConfig {
  /// Each side of every interpolation bracket is bounded independently.
  double maximum_pose_side_gap_s{0.020};

  /// Perception-ws-compatible motion-transform bucket width. Each point uses
  /// the nearest bucket center, so the maximum temporal quantization error is
  /// one half-width (2.5 ms for the Laguna 5 ms setting).
  double bucket_width_s{0.005};

  /// AV-24 static base_link <- cg transform. The Laguna default places cg
  /// 1.248 m forward of the rear-axle base_link origin.
  Eigen::Isometry3d transform_base_cg{Eigen::Isometry3d::Identity()};
};

enum class EgoMotionDeskewFailure {
  kNone,
  kNoSensorClouds,
  kNullPointCloud,
  kNoPoints,
  kInvalidPoint,
  kInvalidRelativeTime,
  kTimestampOverflow,
  kInvalidTransform,
  kNoPoseSamples,
  kInvalidPose,
  kUnbracketedPose,
  kPoseSideGap,
};

struct EgoMotionDeskewResult {
  bool valid{false};
  EgoMotionDeskewFailure failure{EgoMotionDeskewFailure::kNoSensorClouds};

  std::int64_t minimum_capture_stamp_ns{0};
  std::int64_t maximum_capture_stamp_ns{0};
  std::int64_t reference_stamp_ns{0};

  double maximum_before_gap_s{std::numeric_limits<double>::infinity()};
  double maximum_after_gap_s{std::numeric_limits<double>::infinity()};

  std::size_t input_points{0U};
  std::size_t deskewed_points{0U};
  std::size_t bucket_count{0U};
  double maximum_time_quantization_error_s{0.0};
  double maximum_odometry_sample_gap_s{0.0};
};

/// Motion-compensate decoded returns into one base_link frame.
///
/// Input odometry poses are T_map_cg. For a point captured at t_i, the
/// implementation applies
///
///   p_base(ref) = T_map_base(ref)^-1 T_map_base(t_i)
///                 T_base_sensor p_sensor(t_i)
///
/// where T_map_base = T_map_cg T_cg_base. Translation is linearly
/// interpolated and orientation uses quaternion slerp. Extrapolation is never
/// permitted. The operation is transactional: all point times, poses, and
/// bucket transforms are validated before any input point is changed. On
/// success only x/y/z and relative_time_s are updated in place; range-image
/// fields retain their raw sensor convention.
class EgoMotionDeskewer {
public:
  explicit EgoMotionDeskewer(EgoMotionDeskewConfig config);

  [[nodiscard]] const EgoMotionDeskewConfig &config() const noexcept {
    return config_;
  }

  [[nodiscard]] EgoMotionDeskewResult
  deskew(const std::vector<DeskewSensorCloud> &sensors,
         const std::vector<TimedPose3d> &map_to_cg_samples) const;

private:
  EgoMotionDeskewConfig config_;
};

[[nodiscard]] const char *
ego_motion_deskew_failure_name(EgoMotionDeskewFailure failure) noexcept;

} // namespace lidar_detection
