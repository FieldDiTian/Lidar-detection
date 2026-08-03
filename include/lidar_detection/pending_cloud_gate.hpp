#pragma once

#include <cstddef>

namespace lidar_detection {

enum class PendingCloudAction {
  kWait,
  kProcessWithPose,
  kProcessTimedOutWithoutPose,
  kProcessForcedWithoutPose,
};

struct PendingCloudDrainResult {
  std::size_t processed{0U};
  std::size_t with_pose{0U};
  std::size_t timed_out_without_pose{0U};
  std::size_t forced_without_pose{0U};
};

/// Decide whether a Stage B cloud has reached a terminal pending state.
/// Merely receiving odometry newer than the cloud is not sufficient: the
/// bounded interpolation itself must be valid.  A ROS-time timeout or an
/// explicitly forced drain is the only fail-closed path without a pose.
[[nodiscard]] constexpr PendingCloudAction
pending_cloud_action(bool ego_interpolation_valid, bool ros_time_timed_out,
                     bool force) noexcept {
  if (ego_interpolation_valid) {
    return PendingCloudAction::kProcessWithPose;
  }
  if (force) {
    return PendingCloudAction::kProcessForcedWithoutPose;
  }
  if (ros_time_timed_out) {
    return PendingCloudAction::kProcessTimedOutWithoutPose;
  }
  return PendingCloudAction::kWait;
}

constexpr void
account_pending_cloud_action(PendingCloudDrainResult &result,
                             PendingCloudAction action) noexcept {
  if (action == PendingCloudAction::kWait) {
    return;
  }
  ++result.processed;
  switch (action) {
  case PendingCloudAction::kProcessWithPose:
    ++result.with_pose;
    break;
  case PendingCloudAction::kProcessTimedOutWithoutPose:
    ++result.timed_out_without_pose;
    break;
  case PendingCloudAction::kProcessForcedWithoutPose:
    ++result.forced_without_pose;
    break;
  case PendingCloudAction::kWait:
    break;
  }
}

} // namespace lidar_detection
