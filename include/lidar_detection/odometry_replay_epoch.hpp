#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "lidar_detection/replay_epoch_guard.hpp"

namespace lidar_detection {

struct OdometryReplayEpochUpdate {
  ReplayTimeObservation observation{ReplayTimeObservation::kInitialized};
  std::optional<std::int64_t> previous_ros_time_ns;
  std::size_t discarded_pose_samples{0U};

  [[nodiscard]] bool reset_required() const noexcept {
    return observation == ReplayTimeObservation::kBackwardJump;
  }
};

/// Observe the node's ROS clock and clear pose history only on a proven replay
/// epoch rewind. The caller must serialize both the guard and buffer. Sensor
/// header stamps deliberately do not enter this decision, so ordinary DDS
/// callback reordering remains recoverable by timestamp-sorted insertion.
template <typename PoseBuffer>
OdometryReplayEpochUpdate observe_odometry_replay_epoch(
    ReplayEpochGuard &guard, std::int64_t current_ros_time_ns,
    PoseBuffer &pose_buffer) {
  OdometryReplayEpochUpdate update;
  update.previous_ros_time_ns = guard.last_ros_time_ns();
  update.observation = guard.observe(current_ros_time_ns);
  if (update.reset_required()) {
    update.discarded_pose_samples = pose_buffer.size();
    pose_buffer.clear();
  }
  return update;
}

} // namespace lidar_detection
