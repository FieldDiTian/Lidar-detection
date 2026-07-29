#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace lidar_detection {

enum class SensorTimeObservation {
  kInitialized,
  kMonotonic,
  kBackwardJump,
  kForwardGap,
  kForcedReset,
};

struct SensorTimeEpochUpdate {
  SensorTimeObservation observation{SensorTimeObservation::kInitialized};
  bool reset_required{false};
  std::uint32_t epoch{0U};
  std::int64_t delta_nanoseconds{0};
};

/// Track explicit measurement-time epochs for the Stage C filter.
///
/// Unlike ReplayEpochGuard, a sufficiently large forward gap is deliberately
/// a new epoch: the formal Laguna result bag concatenates disjoint replay
/// windows, and propagating a CVTR state across those gaps is not meaningful.
/// The comparison is strict, so a gap exactly equal to the configured maximum
/// remains in the current epoch.
class SensorTimeEpochGuard {
public:
  explicit SensorTimeEpochGuard(std::int64_t maximum_forward_gap_nanoseconds)
      : maximum_forward_gap_nanoseconds_(maximum_forward_gap_nanoseconds) {
    if (maximum_forward_gap_nanoseconds_ <= 0) {
      throw std::invalid_argument(
          "maximum forward sensor-time gap must be positive");
    }
  }

  SensorTimeEpochUpdate observe(std::int64_t stamp_nanoseconds) {
    if (!last_stamp_nanoseconds_.has_value()) {
      last_stamp_nanoseconds_ = stamp_nanoseconds;
      return SensorTimeEpochUpdate{SensorTimeObservation::kInitialized, false,
                                   epoch_, 0};
    }

    // Saturating subtraction is unnecessary for normal ROS timestamps but an
    // adversarial int64 pair must not overflow before it is classified.
    std::int64_t delta = 0;
    if (stamp_nanoseconds >= *last_stamp_nanoseconds_) {
      const auto unsigned_delta =
          static_cast<std::uint64_t>(stamp_nanoseconds) -
          static_cast<std::uint64_t>(*last_stamp_nanoseconds_);
      delta = unsigned_delta > static_cast<std::uint64_t>(
                                   std::numeric_limits<std::int64_t>::max())
                  ? std::numeric_limits<std::int64_t>::max()
                  : static_cast<std::int64_t>(unsigned_delta);
    } else {
      const auto unsigned_magnitude =
          static_cast<std::uint64_t>(*last_stamp_nanoseconds_) -
          static_cast<std::uint64_t>(stamp_nanoseconds);
      delta = unsigned_magnitude > static_cast<std::uint64_t>(
                                       std::numeric_limits<std::int64_t>::max())
                  ? std::numeric_limits<std::int64_t>::min()
                  : -static_cast<std::int64_t>(unsigned_magnitude);
    }

    SensorTimeObservation observation = SensorTimeObservation::kMonotonic;
    const bool backward = stamp_nanoseconds < *last_stamp_nanoseconds_;
    const bool large_forward_gap =
        !backward && delta > maximum_forward_gap_nanoseconds_;
    if (backward || large_forward_gap) {
      increment_epoch();
      observation = backward ? SensorTimeObservation::kBackwardJump
                             : SensorTimeObservation::kForwardGap;
    }
    last_stamp_nanoseconds_ = stamp_nanoseconds;
    return SensorTimeEpochUpdate{observation, backward || large_forward_gap,
                                 epoch_, delta};
  }

  SensorTimeEpochUpdate force_new_epoch() {
    increment_epoch();
    last_stamp_nanoseconds_.reset();
    return SensorTimeEpochUpdate{SensorTimeObservation::kForcedReset, true,
                                 epoch_, 0};
  }

  [[nodiscard]] std::uint32_t epoch() const noexcept { return epoch_; }

  [[nodiscard]] std::optional<std::int64_t>
  last_stamp_nanoseconds() const noexcept {
    return last_stamp_nanoseconds_;
  }

  [[nodiscard]] std::int64_t maximum_forward_gap_nanoseconds() const noexcept {
    return maximum_forward_gap_nanoseconds_;
  }

private:
  void increment_epoch() {
    if (epoch_ == std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("Stage C sensor-time epoch overflow");
    }
    ++epoch_;
  }

  std::int64_t maximum_forward_gap_nanoseconds_{0};
  std::optional<std::int64_t> last_stamp_nanoseconds_;
  std::uint32_t epoch_{0U};
};

} // namespace lidar_detection
