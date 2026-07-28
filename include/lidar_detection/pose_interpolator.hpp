#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "lidar_detection/vehicle_pose_estimator.hpp"

namespace lidar_detection {

struct TimedPose2d {
  std::int64_t stamp_ns{0};
  Pose2d pose;
};

enum class PoseInterpolationFailure {
  kNone,
  kNoSamples,
  kUnbracketed,
  kInvalidBracket,
  kSideGap,
  kNonFinite,
};

struct PoseInterpolationResult {
  bool valid{false};
  Pose2d pose;
  double before_gap_s{std::numeric_limits<double>::infinity()};
  double after_gap_s{std::numeric_limits<double>::infinity()};
  PoseInterpolationFailure failure{PoseInterpolationFailure::kNoSamples};
};

/// Interpolate XY and shortest-arc yaw at a semantic header timestamp.
/// Samples may be unsorted and duplicated; the final value at a duplicate
/// stamp wins. Extrapolation is forbidden and each side of the bracket is
/// independently bounded.
PoseInterpolationResult
interpolate_pose2d(const std::vector<TimedPose2d> &samples,
                   std::int64_t requested_stamp_ns,
                   double maximum_side_gap_s);

} // namespace lidar_detection
