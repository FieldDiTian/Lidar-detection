#pragma once

#include <cstdint>
#include <optional>

namespace lidar_detection {

enum class ReplayTimeObservation {
  kInitialized,
  kMonotonic,
  kBackwardJump,
};

/// Classify ROS-time observations without treating a large forward gap as a
/// replay epoch change.
///
/// A forward discontinuity can be a legitimate bag seek, a sparse /clock
/// stream, or an intentional multi-window pre-roll. It is therefore not
/// sufficient evidence for clearing already-prefilled path state. A strictly
/// decreasing timestamp is unambiguous and starts a fresh temporal epoch.
class ReplayEpochGuard {
public:
  ReplayTimeObservation observe(std::int64_t ros_time_ns) noexcept {
    if (!last_ros_time_ns_.has_value()) {
      last_ros_time_ns_ = ros_time_ns;
      return ReplayTimeObservation::kInitialized;
    }
    const bool backward = ros_time_ns < *last_ros_time_ns_;
    last_ros_time_ns_ = ros_time_ns;
    return backward ? ReplayTimeObservation::kBackwardJump
                    : ReplayTimeObservation::kMonotonic;
  }

  [[nodiscard]] std::optional<std::int64_t> last_ros_time_ns() const noexcept {
    return last_ros_time_ns_;
  }

private:
  std::optional<std::int64_t> last_ros_time_ns_;
};

} // namespace lidar_detection
