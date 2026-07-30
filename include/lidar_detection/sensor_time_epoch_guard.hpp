#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace lidar_detection {

class SensorTimeEpochGuard;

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

/// Non-mutating classification of one proposed sensor timestamp.
///
/// A transaction is bound to both the guard instance and the exact guard
/// revision that produced it. It may therefore be discarded safely after an
/// adapter/tracker rejection, while stale or double commits fail closed.
class SensorTimeEpochTransaction {
public:
  [[nodiscard]] const SensorTimeEpochUpdate &update() const noexcept {
    return update_;
  }

  [[nodiscard]] std::int64_t stamp_nanoseconds() const noexcept {
    return stamp_nanoseconds_;
  }

private:
  friend class SensorTimeEpochGuard;

  SensorTimeEpochTransaction(const SensorTimeEpochGuard *owner,
                             std::uint64_t revision,
                             std::int64_t stamp_nanoseconds,
                             SensorTimeEpochUpdate update)
      : owner_(owner), revision_(revision),
        stamp_nanoseconds_(stamp_nanoseconds), update_(update) {}

  const SensorTimeEpochGuard *owner_{nullptr};
  std::uint64_t revision_{0U};
  std::int64_t stamp_nanoseconds_{0};
  SensorTimeEpochUpdate update_;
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

  /// Classify a timestamp without changing the committed epoch or stamp.
  ///
  /// The caller may run all fallible adapter/tracker work after preview().
  /// commit() must be called only after that work succeeds.
  [[nodiscard]] SensorTimeEpochTransaction
  preview(std::int64_t stamp_nanoseconds) const {
    ensure_revision_can_advance();
    return SensorTimeEpochTransaction{
        this, revision_, stamp_nanoseconds, classify(stamp_nanoseconds)};
  }

  /// Commit a previously previewed timestamp exactly once.
  SensorTimeEpochUpdate
  commit(const SensorTimeEpochTransaction &transaction) {
    if (transaction.owner_ != this) {
      throw std::invalid_argument(
          "sensor-time transaction belongs to another guard");
    }
    if (transaction.revision_ != revision_) {
      throw std::logic_error("sensor-time transaction is stale");
    }

    // Recompute from the still-current state instead of trusting a caller-
    // visible preview result. revision_ guarantees this classification is
    // identical to the one returned by preview().
    const auto update = classify(transaction.stamp_nanoseconds_);
    if (update.reset_required) {
      increment_epoch();
    }
    last_stamp_nanoseconds_ = transaction.stamp_nanoseconds_;
    ++revision_;
    return update;
  }

  /// Compatibility convenience API. Runtime Stage C processing uses the
  /// explicit preview/commit transaction so rejected frames cannot mutate
  /// sensor-time state.
  SensorTimeEpochUpdate observe(std::int64_t stamp_nanoseconds) {
    const auto transaction = preview(stamp_nanoseconds);
    return commit(transaction);
  }

  SensorTimeEpochUpdate force_new_epoch() {
    ensure_revision_can_advance();
    increment_epoch();
    last_stamp_nanoseconds_.reset();
    ++revision_;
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
  [[nodiscard]] SensorTimeEpochUpdate
  classify(std::int64_t stamp_nanoseconds) const {
    if (!last_stamp_nanoseconds_.has_value()) {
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
      if (epoch_ == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Stage C sensor-time epoch overflow");
      }
      observation = backward ? SensorTimeObservation::kBackwardJump
                             : SensorTimeObservation::kForwardGap;
    }
    return SensorTimeEpochUpdate{observation, backward || large_forward_gap,
                                 epoch_ +
                                     static_cast<std::uint32_t>(
                                         backward || large_forward_gap),
                                 delta};
  }

  void ensure_revision_can_advance() const {
    if (revision_ == std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("Stage C sensor-time transaction overflow");
    }
  }

  void increment_epoch() {
    if (epoch_ == std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("Stage C sensor-time epoch overflow");
    }
    ++epoch_;
  }

  std::int64_t maximum_forward_gap_nanoseconds_{0};
  std::optional<std::int64_t> last_stamp_nanoseconds_;
  std::uint32_t epoch_{0U};
  std::uint64_t revision_{0U};
};

} // namespace lidar_detection
