#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "lidar_detection/three_sensor_approximate_time_synchronizer.hpp"

namespace lidar_detection {
namespace {

using TimestampQueues = std::array<std::deque<std::int64_t>, 3U>;

std::optional<ThreeSensorTimestampMatch>
brute_force_match(const TimestampQueues &queues,
                  std::int64_t tolerance_nanoseconds) {
  std::optional<ThreeSensorTimestampMatch> best;
  for (std::size_t first = 0U; first < queues[0U].size(); ++first) {
    for (std::size_t second = 0U; second < queues[1U].size(); ++second) {
      for (std::size_t third = 0U; third < queues[2U].size(); ++third) {
        const std::array<std::int64_t, 3U> stamps{
            queues[0U][first], queues[1U][second], queues[2U][third]};
        const auto earliest = *std::min_element(stamps.begin(), stamps.end());
        const auto latest = *std::max_element(stamps.begin(), stamps.end());
        const auto difference = static_cast<std::uint64_t>(latest) -
                                static_cast<std::uint64_t>(earliest);
        if (difference > static_cast<std::uint64_t>(tolerance_nanoseconds)) {
          continue;
        }
        const auto span = static_cast<std::int64_t>(difference);
        if (!best.has_value() || span < best->span_nanoseconds ||
            (span == best->span_nanoseconds &&
             latest < best->latest_nanoseconds)) {
          best =
              ThreeSensorTimestampMatch{{first, second, third}, span, latest};
        }
      }
    }
  }
  return best;
}

TEST(ThreeSensorApproximateTimeSynchronizerTest,
     LinearMinimumRangeMatchesBruteForceOracle) {
  std::mt19937 generator(0x4c414755U);
  std::uniform_int_distribution<int> queue_length(1, 7);
  std::uniform_int_distribution<int> initial_stamp(-8, 8);
  std::uniform_int_distribution<int> increment(1, 6);
  std::uniform_int_distribution<int> tolerance(0, 15);

  for (std::size_t trial = 0U; trial < 5000U; ++trial) {
    TimestampQueues queues;
    for (auto &queue : queues) {
      std::int64_t stamp = initial_stamp(generator);
      const auto size = queue_length(generator);
      for (int index = 0; index < size; ++index) {
        queue.push_back(stamp);
        stamp += increment(generator);
      }
    }
    const auto selected_tolerance =
        static_cast<std::int64_t>(tolerance(generator));
    const auto expected = brute_force_match(queues, selected_tolerance);
    const auto actual = find_best_three_sensor_timestamp_match(
        queues, selected_tolerance, [](std::int64_t stamp) { return stamp; });

    ASSERT_EQ(actual.has_value(), expected.has_value()) << "trial=" << trial;
    if (!expected.has_value()) {
      continue;
    }
    EXPECT_EQ(actual->span_nanoseconds, expected->span_nanoseconds)
        << "trial=" << trial;
    EXPECT_EQ(actual->latest_nanoseconds, expected->latest_nanoseconds)
        << "trial=" << trial;
    std::array<std::int64_t, 3U> expected_stamps{};
    std::array<std::int64_t, 3U> actual_stamps{};
    for (std::size_t sensor = 0U; sensor < 3U; ++sensor) {
      expected_stamps[sensor] = queues[sensor][expected->indices[sensor]];
      actual_stamps[sensor] = queues[sensor][actual->indices[sensor]];
    }
    EXPECT_EQ(*std::min_element(actual_stamps.begin(), actual_stamps.end()),
              *std::min_element(expected_stamps.begin(), expected_stamps.end()))
        << "trial=" << trial;
    EXPECT_EQ(*std::max_element(actual_stamps.begin(), actual_stamps.end()),
              *std::max_element(expected_stamps.begin(), expected_stamps.end()))
        << "trial=" << trial;
  }
}

TEST(ThreeSensorApproximateTimeSynchronizerTest,
     TopicBurstsBeyondEightFramesRetainEverySynchronizedSet) {
  constexpr std::int64_t kFramePeriodNanoseconds = 100'000'000LL;
  constexpr std::int64_t kFrontOffsetNanoseconds = 190'000LL;
  constexpr std::int64_t kRightOffsetNanoseconds = 27'000LL;
  ThreeSensorApproximateTimeSynchronizer<int> synchronizer(1'000'000LL, 64U);

  std::uint64_t overflows = 0U;
  std::uint64_t skew_drops = 0U;
  std::vector<ThreeSensorSynchronizedSet<int>> synchronized;
  auto collect = [&](ThreeSensorSynchronizationUpdate<int> update) {
    for (std::size_t sensor = 0U; sensor < 3U; ++sensor) {
      overflows += update.queue_overflow_drops[sensor];
      skew_drops += update.skew_drops[sensor];
    }
    for (auto &set : update.synchronized_sets) {
      synchronized.push_back(std::move(set));
    }
  };

  // This topic-blocked callback order reproduces the transport condition that
  // overflowed the former eight-frame application queue during full replay.
  for (int frame = 0; frame < 32; ++frame) {
    collect(synchronizer.push(
        0U, frame * kFramePeriodNanoseconds + kFrontOffsetNanoseconds, frame));
  }
  for (int frame = 0; frame < 32; ++frame) {
    collect(
        synchronizer.push(1U, frame * kFramePeriodNanoseconds, 1000 + frame));
  }
  for (int frame = 0; frame < 32; ++frame) {
    collect(synchronizer.push(
        2U, frame * kFramePeriodNanoseconds + kRightOffsetNanoseconds,
        2000 + frame));
  }

  ASSERT_EQ(synchronized.size(), 32U);
  EXPECT_EQ(overflows, 0U);
  EXPECT_EQ(skew_drops, 0U);
  for (std::size_t frame = 0U; frame < synchronized.size(); ++frame) {
    EXPECT_EQ(synchronized[frame].items[0U], static_cast<int>(frame));
    EXPECT_EQ(synchronized[frame].items[1U], 1000 + static_cast<int>(frame));
    EXPECT_EQ(synchronized[frame].items[2U], 2000 + static_cast<int>(frame));
    EXPECT_EQ(synchronized[frame].span_nanoseconds, kFrontOffsetNanoseconds);
  }
}

TEST(ThreeSensorApproximateTimeSynchronizerTest,
     BurstMatchCarriesEarliestInjectedCallbackArrivalForDwellAccounting) {
  using Clock = std::chrono::steady_clock;
  using namespace std::chrono_literals;

  constexpr std::int64_t kFramePeriodNanoseconds = 100'000'000LL;
  const auto base = Clock::time_point{} + 10s;
  ThreeSensorApproximateTimeSynchronizer<int> synchronizer(1'000'000LL, 64U);

  // The front callback burst arrives first. Later left and right bursts match
  // by sensor timestamp, so every output must retain its own earliest callback
  // arrival instead of the arrival of the callback that completed the match.
  for (int frame = 0; frame < 3; ++frame) {
    const auto update = synchronizer.push(
        0U, frame * kFramePeriodNanoseconds + 190'000LL, frame,
        base + (1 + frame) * 1ms);
    EXPECT_TRUE(update.synchronized_sets.empty());
  }
  for (int frame = 0; frame < 3; ++frame) {
    const auto update = synchronizer.push(
        1U, frame * kFramePeriodNanoseconds, 100 + frame,
        base + (11 + frame) * 1ms);
    EXPECT_TRUE(update.synchronized_sets.empty());
  }

  for (int frame = 0; frame < 3; ++frame) {
    const auto match_observed_at = base + (31 + 10 * frame) * 1ms;
    const auto update = synchronizer.push(
        2U, frame * kFramePeriodNanoseconds + 27'000LL, 200 + frame,
        match_observed_at);
    ASSERT_EQ(update.synchronized_sets.size(), 1U);
    const auto &matched = update.synchronized_sets.front();
    const auto expected_earliest = base + (1 + frame) * 1ms;
    EXPECT_EQ(matched.earliest_arrival_steady_time, expected_earliest);
    EXPECT_EQ(std::chrono::duration_cast<std::chrono::milliseconds>(
                  match_observed_at - matched.earliest_arrival_steady_time),
              std::chrono::milliseconds(30 + 9 * frame));
  }
}

TEST(ThreeSensorApproximateTimeSynchronizerTest,
     CapacityBoundsAStalledStreamAndAttributesOverflow) {
  constexpr std::int64_t kPeriod = 100'000'000LL;
  ThreeSensorApproximateTimeSynchronizer<int> synchronizer(1'000'000LL, 4U);
  std::array<std::uint64_t, 3U> overflows{};
  std::array<std::size_t, 3U> maximum_depths{};
  std::size_t synchronized_sets = 0U;
  auto collect = [&](ThreeSensorSynchronizationUpdate<int> update) {
    synchronized_sets += update.synchronized_sets.size();
    for (std::size_t sensor = 0U; sensor < 3U; ++sensor) {
      overflows[sensor] += update.queue_overflow_drops[sensor];
      maximum_depths[sensor] = update.maximum_queue_depths[sensor];
      EXPECT_LE(update.queue_depths[sensor], 4U);
    }
  };

  for (int frame = 0; frame < 6; ++frame) {
    collect(synchronizer.push(0U, frame * kPeriod, frame));
  }
  for (int frame = 2; frame < 6; ++frame) {
    collect(synchronizer.push(1U, frame * kPeriod, 100 + frame));
    collect(synchronizer.push(2U, frame * kPeriod, 200 + frame));
  }

  EXPECT_EQ(overflows, (std::array<std::uint64_t, 3U>{2U, 0U, 0U}));
  EXPECT_EQ(maximum_depths[0U], 4U);
  EXPECT_EQ(synchronized_sets, 4U);
}

TEST(ThreeSensorApproximateTimeSynchronizerTest,
     TrulyUnmatchableStampsAreDroppedAndRecoveryIsBounded) {
  ThreeSensorApproximateTimeSynchronizer<int> synchronizer(1'000'000LL, 8U);
  std::array<std::uint64_t, 3U> skew_drops{};
  std::vector<ThreeSensorSynchronizedSet<int>> synchronized;
  auto collect = [&](ThreeSensorSynchronizationUpdate<int> update) {
    for (std::size_t sensor = 0U; sensor < 3U; ++sensor) {
      skew_drops[sensor] += update.skew_drops[sensor];
    }
    for (auto &set : update.synchronized_sets) {
      synchronized.push_back(std::move(set));
    }
  };

  collect(synchronizer.push(0U, 0LL, 0));
  collect(synchronizer.push(1U, 0LL, 10));
  collect(synchronizer.push(2U, 5'000'000LL, 25));
  collect(synchronizer.push(0U, 5'000'000LL, 5));
  collect(synchronizer.push(1U, 5'000'000LL, 15));

  EXPECT_EQ(skew_drops, (std::array<std::uint64_t, 3U>{1U, 1U, 0U}));
  ASSERT_EQ(synchronized.size(), 1U);
  EXPECT_EQ(synchronized.front().items, (std::array<int, 3U>{5, 15, 25}));
  EXPECT_EQ(synchronized.front().span_nanoseconds, 0LL);
}

TEST(ThreeSensorApproximateTimeSynchronizerTest,
     FlushUnmatchedAttributesEveryEofTailAndIsIdempotent) {
  ThreeSensorApproximateTimeSynchronizer<int> synchronizer(1'000'000LL, 8U);

  EXPECT_TRUE(synchronizer.push(0U, 100LL, 1).synchronized_sets.empty());
  EXPECT_TRUE(synchronizer.push(0U, 200LL, 2).synchronized_sets.empty());
  EXPECT_TRUE(synchronizer.push(1U, 150LL, 3).synchronized_sets.empty());

  const auto first = synchronizer.flush_unmatched();
  EXPECT_EQ(first.skew_drops,
            (std::array<std::uint64_t, 3U>{2U, 1U, 0U}));
  EXPECT_EQ(first.queue_depths, (std::array<std::size_t, 3U>{0U, 0U, 0U}));
  EXPECT_EQ(first.total_skew_drops(), 3U);

  const auto second = synchronizer.flush_unmatched();
  EXPECT_EQ(second.skew_drops,
            (std::array<std::uint64_t, 3U>{0U, 0U, 0U}));
  EXPECT_EQ(second.queue_depths, (std::array<std::size_t, 3U>{0U, 0U, 0U}));
  EXPECT_EQ(second.total_skew_drops(), 0U);

  // A later callback starts a new observable state and is flushed exactly
  // once rather than being hidden by the prior successful finalization.
  EXPECT_TRUE(synchronizer.push(2U, 300LL, 4).synchronized_sets.empty());
  const auto late = synchronizer.flush_unmatched();
  EXPECT_EQ(late.skew_drops,
            (std::array<std::uint64_t, 3U>{0U, 0U, 1U}));
  EXPECT_EQ(late.total_skew_drops(), 1U);
}

TEST(ThreeSensorApproximateTimeSynchronizerTest, RejectsInvalidConfiguration) {
  EXPECT_THROW((ThreeSensorApproximateTimeSynchronizer<int>(-1LL, 8U)),
               std::invalid_argument);
  EXPECT_THROW((ThreeSensorApproximateTimeSynchronizer<int>(1LL, 0U)),
               std::invalid_argument);
  ThreeSensorApproximateTimeSynchronizer<int> synchronizer(1LL, 8U);
  EXPECT_THROW((void)synchronizer.push(3U, 0LL, 0), std::out_of_range);
}

} // namespace
} // namespace lidar_detection
