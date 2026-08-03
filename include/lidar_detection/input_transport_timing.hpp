#pragma once

#include <algorithm>
#include <cstdint>

namespace lidar_detection {

/// Bounded scalar timing state for one timestamp source.
///
/// The tracker deliberately retains no event history. A positive timestamp is
/// compared with the previous positive observation; invalid timestamps are
/// counted but do not destroy the last valid comparison boundary.
struct TimestampGapStatistics {
  std::uint64_t observations{0U};
  std::uint64_t positive_timestamps{0U};
  std::uint64_t non_positive_timestamps{0U};
  std::uint64_t non_strict_order_transitions{0U};
  std::uint64_t gaps_over_threshold{0U};
  std::int64_t last_timestamp_ns{0};
  std::int64_t last_gap_ns{0};
  std::int64_t maximum_gap_ns{0};
  bool has_previous_positive_timestamp{false};

  void observe(std::int64_t timestamp_ns, std::int64_t gap_threshold_ns) {
    ++observations;
    if (timestamp_ns <= 0) {
      ++non_positive_timestamps;
      return;
    }

    ++positive_timestamps;
    if (has_previous_positive_timestamp) {
      const auto gap_ns = timestamp_ns - last_timestamp_ns;
      last_gap_ns = gap_ns;
      maximum_gap_ns = std::max(maximum_gap_ns, gap_ns);
      if (timestamp_ns <= last_timestamp_ns) {
        ++non_strict_order_transitions;
      }
      if (gap_ns > gap_threshold_ns) {
        ++gaps_over_threshold;
      }
    }
    last_timestamp_ns = timestamp_ns;
    has_previous_positive_timestamp = true;
  }

  [[nodiscard]] bool degraded() const noexcept {
    return non_positive_timestamps > 0U ||
           non_strict_order_transitions > 0U || gaps_over_threshold > 0U;
  }
};

/// Publisher, middleware receive, and subscription callback-entry timing for
/// one LiDAR input. All fields are fixed-size scalars and observation is O(1).
struct InputTransportTimingStatistics {
  TimestampGapStatistics publisher_source;
  TimestampGapStatistics rmw_received;
  TimestampGapStatistics callback_entry_steady;

  /// Start an explicitly finalized replay-window epoch.
  ///
  /// rosbag2 creates a fresh publisher for every window.  The wall-time gap
  /// between two players is orchestration downtime, not an input transport
  /// stall, so none of the prior window's timing extrema or failure state may
  /// leak into the next window.
  void reset_replay_window_epoch() noexcept {
    publisher_source = TimestampGapStatistics{};
    rmw_received = TimestampGapStatistics{};
    callback_entry_steady = TimestampGapStatistics{};
  }

  void observe(std::int64_t publisher_source_timestamp_ns,
               std::int64_t rmw_received_timestamp_ns,
               std::int64_t callback_entry_steady_ns,
               std::int64_t gap_threshold_ns) {
    publisher_source.observe(publisher_source_timestamp_ns, gap_threshold_ns);
    rmw_received.observe(rmw_received_timestamp_ns, gap_threshold_ns);
    callback_entry_steady.observe(callback_entry_steady_ns, gap_threshold_ns);
  }
};

inline double timing_nanoseconds_to_milliseconds(std::int64_t value_ns) {
  return static_cast<double>(value_ns) / 1.0e6;
}

} // namespace lidar_detection
