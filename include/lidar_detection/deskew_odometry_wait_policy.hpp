#pragma once

#include <cstdint>

#include "lidar_detection/ego_motion_deskewer.hpp"

namespace lidar_detection {

enum class DeskewOdometryWaitDecision {
  kWaitForCoverage,
  kFailClosed,
  kRosTimeTimeout,
  kEndOfInput,
  kStopped,
};

/// Decide whether a failed deskew can still be recovered by a late odometry
/// sample. Buffer endpoints are not delivery watermarks: reliable DDS delivery
/// can still insert missing older or intermediate poses into the
/// timestamp-ordered buffer.
[[nodiscard]] inline DeskewOdometryWaitDecision deskew_odometry_wait_decision(
    EgoMotionDeskewFailure failure, std::int64_t current_ros_ns,
    std::int64_t received_ros_ns, std::int64_t timeout_ns,
    bool end_of_input, bool stopped) noexcept {
  if (stopped) {
    return DeskewOdometryWaitDecision::kStopped;
  }

  const bool recoverable_coverage_failure =
      failure == EgoMotionDeskewFailure::kNoPoseSamples ||
      failure == EgoMotionDeskewFailure::kUnbracketedPose ||
      failure == EgoMotionDeskewFailure::kPoseSideGap;
  if (!recoverable_coverage_failure) {
    return DeskewOdometryWaitDecision::kFailClosed;
  }
  if (end_of_input) {
    return DeskewOdometryWaitDecision::kEndOfInput;
  }

  // Buffer endpoints are not delivery watermarks. RELIABLE callbacks may be
  // scheduled out of timestamp order, so no-pose, unbracketed, and side-gap
  // coverage can all be repaired until the ROS-time budget expires.
  if (current_ros_ns < received_ros_ns ||
      current_ros_ns - received_ros_ns >= timeout_ns) {
    return DeskewOdometryWaitDecision::kRosTimeTimeout;
  }
  return DeskewOdometryWaitDecision::kWaitForCoverage;
}

} // namespace lidar_detection
