#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lidar_detection {

/// One timestamp-aligned set produced by the three-sensor synchronizer.
template <typename Item> struct ThreeSensorSynchronizedSet {
  std::array<Item, 3U> items;
  std::array<std::int64_t, 3U> stamps_nanoseconds{};
  std::chrono::steady_clock::time_point earliest_arrival_steady_time;
  std::int64_t span_nanoseconds{0};
};

/// Per-push changes and queue state exposed to runtime diagnostics.
template <typename Item> struct ThreeSensorSynchronizationUpdate {
  std::vector<ThreeSensorSynchronizedSet<Item>> synchronized_sets;
  std::array<std::uint64_t, 3U> queue_overflow_drops{};
  std::array<std::uint64_t, 3U> skew_drops{};
  std::array<std::size_t, 3U> queue_depths{};
  std::array<std::size_t, 3U> maximum_queue_depths{};
};

/// Explicit end-of-input accounting for unmatched queue tails.
struct ThreeSensorSynchronizationFlush {
  std::array<std::uint64_t, 3U> skew_drops{};
  std::array<std::size_t, 3U> queue_depths{};

  [[nodiscard]] std::uint64_t total_skew_drops() const noexcept {
    return skew_drops[0U] + skew_drops[1U] + skew_drops[2U];
  }
};

struct ThreeSensorTimestampMatch {
  std::array<std::size_t, 3U> indices{};
  std::int64_t span_nanoseconds{0};
  std::int64_t latest_nanoseconds{0};
};

/// Find the minimum timestamp interval containing one entry from each sorted
/// queue in O(n0 + n1 + n2) time.
///
/// `stamp_of` maps one queue element to int64 nanoseconds. Equal spans use the
/// earliest latest timestamp, matching the deterministic policy used before
/// the transport-reordering buffer was enlarged.
template <typename QueueArray, typename StampAccessor>
[[nodiscard]] std::optional<ThreeSensorTimestampMatch>
find_best_three_sensor_timestamp_match(const QueueArray &queues,
                                       std::int64_t tolerance_nanoseconds,
                                       StampAccessor stamp_of) {
  if (tolerance_nanoseconds < 0) {
    throw std::invalid_argument(
        "synchronization tolerance must be non-negative");
  }
  if (std::any_of(queues.begin(), queues.end(),
                  [](const auto &queue) { return queue.empty(); })) {
    return std::nullopt;
  }

  std::array<std::size_t, 3U> indices{};
  std::optional<ThreeSensorTimestampMatch> best;
  while (true) {
    bool all_queues_have_candidate = true;
    for (std::size_t sensor = 0U; sensor < indices.size(); ++sensor) {
      all_queues_have_candidate =
          all_queues_have_candidate && indices[sensor] < queues[sensor].size();
    }
    if (!all_queues_have_candidate) {
      break;
    }
    std::array<std::int64_t, 3U> stamps{};
    for (std::size_t sensor = 0U; sensor < stamps.size(); ++sensor) {
      stamps[sensor] = stamp_of(queues[sensor][indices[sensor]]);
    }
    const auto earliest = *std::min_element(stamps.begin(), stamps.end());
    const auto latest = *std::max_element(stamps.begin(), stamps.end());
    const auto difference = static_cast<std::uint64_t>(latest) -
                            static_cast<std::uint64_t>(earliest);
    if (difference <= static_cast<std::uint64_t>(tolerance_nanoseconds)) {
      const auto span = static_cast<std::int64_t>(difference);
      if (!best.has_value() || span < best->span_nanoseconds ||
          (span == best->span_nanoseconds &&
           latest < best->latest_nanoseconds)) {
        best = ThreeSensorTimestampMatch{indices, span, latest};
      }
    }

    // Advancing a queue whose current entry is not the minimum cannot reduce
    // the covering interval. For equal minima choose the lowest sensor index
    // so the selection is deterministic.
    const auto oldest = static_cast<std::size_t>(std::distance(
        stamps.begin(), std::min_element(stamps.begin(), stamps.end())));
    ++indices[oldest];
  }
  return best;
}

/// Bounded approximate-time synchronizer for three independently delivered
/// sensor streams.
///
/// Items are sorted by their sensor timestamp within each stream, rather than
/// by callback arrival order. The queue capacity is a transport-reordering
/// horizon: it must be large enough for one reliable DDS stream to arrive in a
/// burst while another large-message stream catches up. It does not alter the
/// timestamp tolerance or invent missing measurements.
template <typename Item> class ThreeSensorApproximateTimeSynchronizer {
public:
  static constexpr std::size_t kSensorCount = 3U;

  ThreeSensorApproximateTimeSynchronizer(std::int64_t tolerance_nanoseconds,
                                         std::size_t queue_capacity)
      : tolerance_nanoseconds_(tolerance_nanoseconds),
        queue_capacity_(queue_capacity) {
    if (tolerance_nanoseconds_ < 0) {
      throw std::invalid_argument(
          "synchronization tolerance must be non-negative");
    }
    if (queue_capacity_ == 0U) {
      throw std::invalid_argument(
          "synchronization queue capacity must be positive");
    }
  }

  [[nodiscard]] ThreeSensorSynchronizationUpdate<Item>
  push(std::size_t sensor_index, std::int64_t stamp_nanoseconds, Item item,
       std::chrono::steady_clock::time_point arrival_steady_time =
           std::chrono::steady_clock::now()) {
    if (sensor_index >= kSensorCount) {
      throw std::out_of_range("three-sensor synchronizer index out of range");
    }

    ThreeSensorSynchronizationUpdate<Item> update;
    auto &queue = queues_[sensor_index];
    const auto insertion =
        std::upper_bound(queue.begin(), queue.end(), stamp_nanoseconds,
                         [](std::int64_t stamp, const Entry &candidate) {
                           return stamp < candidate.stamp_nanoseconds;
                         });
    queue.insert(insertion, Entry{stamp_nanoseconds, arrival_steady_time,
                                  std::move(item)});
    while (queue.size() > queue_capacity_) {
      queue.pop_front();
      ++update.queue_overflow_drops[sensor_index];
    }

    while (true) {
      auto synchronized = extract_synchronized(update.skew_drops);
      if (!synchronized.has_value()) {
        break;
      }
      update.synchronized_sets.push_back(std::move(*synchronized));
    }
    for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
      update.queue_depths[sensor] = queues_[sensor].size();
      maximum_queue_depths_[sensor] =
          std::max(maximum_queue_depths_[sensor], queues_[sensor].size());
      update.maximum_queue_depths[sensor] = maximum_queue_depths_[sensor];
    }
    return update;
  }

  [[nodiscard]] std::int64_t tolerance_nanoseconds() const noexcept {
    return tolerance_nanoseconds_;
  }

  [[nodiscard]] std::size_t queue_capacity() const noexcept {
    return queue_capacity_;
  }

  /// Account every unmatched end-of-input entry as a sensor-attributed skew
  /// drop and leave all queues empty. Calling this again without a new push is
  /// idempotent and returns zero drops.
  [[nodiscard]] ThreeSensorSynchronizationFlush flush_unmatched() {
    ThreeSensorSynchronizationFlush result;
    for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
      result.skew_drops[sensor] =
          static_cast<std::uint64_t>(queues_[sensor].size());
      queues_[sensor].clear();
      result.queue_depths[sensor] = queues_[sensor].size();
    }
    return result;
  }

private:
  struct Entry {
    std::int64_t stamp_nanoseconds{0};
    std::chrono::steady_clock::time_point arrival_steady_time;
    Item item;
  };

  [[nodiscard]] bool within_tolerance(std::int64_t earliest,
                                      std::int64_t latest) const noexcept {
    if (latest < earliest) {
      return false;
    }
    // Unsigned subtraction represents the exact non-negative mathematical
    // difference even when the signed endpoints straddle zero.
    const auto difference = static_cast<std::uint64_t>(latest) -
                            static_cast<std::uint64_t>(earliest);
    if (difference > static_cast<std::uint64_t>(tolerance_nanoseconds_)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] std::optional<ThreeSensorSynchronizedSet<Item>>
  extract_synchronized(std::array<std::uint64_t, 3U> &skew_drops) {
    while (std::all_of(queues_.begin(), queues_.end(),
                       [](const auto &queue) { return !queue.empty(); })) {
      const auto match = find_best_three_sensor_timestamp_match(
          queues_, tolerance_nanoseconds_,
          [](const Entry &entry) { return entry.stamp_nanoseconds; });
      if (match.has_value()) {
        ThreeSensorSynchronizedSet<Item> synchronized;
        synchronized.span_nanoseconds = match->span_nanoseconds;
        synchronized.earliest_arrival_steady_time =
            queues_[0U][match->indices[0U]].arrival_steady_time;
        for (std::size_t sensor = 0U; sensor < kSensorCount; ++sensor) {
          skew_drops[sensor] += match->indices[sensor];
          auto &selected = queues_[sensor][match->indices[sensor]];
          synchronized.earliest_arrival_steady_time =
              std::min(synchronized.earliest_arrival_steady_time,
                       selected.arrival_steady_time);
          synchronized.stamps_nanoseconds[sensor] = selected.stamp_nanoseconds;
          synchronized.items[sensor] = std::move(selected.item);
          queues_[sensor].erase(
              queues_[sensor].begin(),
              queues_[sensor].begin() +
                  static_cast<std::ptrdiff_t>(match->indices[sensor] + 1U));
        }
        return synchronized;
      }

      std::size_t oldest_sensor = 0U;
      auto oldest_stamp = queues_[0U].front().stamp_nanoseconds;
      auto latest_stamp = oldest_stamp;
      for (std::size_t sensor = 1U; sensor < kSensorCount; ++sensor) {
        const auto stamp = queues_[sensor].front().stamp_nanoseconds;
        if (stamp < oldest_stamp) {
          oldest_stamp = stamp;
          oldest_sensor = sensor;
        }
        latest_stamp = std::max(latest_stamp, stamp);
      }

      if (!within_tolerance(oldest_stamp, latest_stamp)) {
        queues_[oldest_sensor].pop_front();
        ++skew_drops[oldest_sensor];
        continue;
      }
      break;
    }
    return std::nullopt;
  }

  std::int64_t tolerance_nanoseconds_{0};
  std::size_t queue_capacity_{0U};
  std::array<std::deque<Entry>, kSensorCount> queues_;
  std::array<std::size_t, kSensorCount> maximum_queue_depths_{};
};

} // namespace lidar_detection
