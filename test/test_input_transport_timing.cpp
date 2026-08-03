#include <gtest/gtest.h>

#include <cstdint>

#include "lidar_detection/input_transport_timing.hpp"

namespace lidar_detection {
namespace {

constexpr std::int64_t kThresholdNs = 150000000LL;

TEST(TimestampGapStatistics, CountsOnlyStrictlyOverThresholdGaps) {
  TimestampGapStatistics statistics;

  statistics.observe(1000000000LL, kThresholdNs);
  statistics.observe(1150000000LL, kThresholdNs);
  statistics.observe(1300000001LL, kThresholdNs);

  EXPECT_EQ(statistics.observations, 3U);
  EXPECT_EQ(statistics.positive_timestamps, 3U);
  EXPECT_EQ(statistics.non_positive_timestamps, 0U);
  EXPECT_EQ(statistics.non_strict_order_transitions, 0U);
  EXPECT_EQ(statistics.gaps_over_threshold, 1U);
  EXPECT_EQ(statistics.last_gap_ns, 150000001LL);
  EXPECT_EQ(statistics.maximum_gap_ns, 150000001LL);
}

TEST(TimestampGapStatistics, CountsInvalidAndNonStrictObservations) {
  TimestampGapStatistics statistics;

  statistics.observe(0, kThresholdNs);
  statistics.observe(-1, kThresholdNs);
  statistics.observe(1000, kThresholdNs);
  statistics.observe(1000, kThresholdNs);
  statistics.observe(900, kThresholdNs);
  statistics.observe(2000, kThresholdNs);

  EXPECT_EQ(statistics.observations, 6U);
  EXPECT_EQ(statistics.positive_timestamps, 4U);
  EXPECT_EQ(statistics.non_positive_timestamps, 2U);
  EXPECT_EQ(statistics.non_strict_order_transitions, 2U);
  EXPECT_EQ(statistics.gaps_over_threshold, 0U);
  EXPECT_EQ(statistics.last_gap_ns, 1100);
  EXPECT_EQ(statistics.maximum_gap_ns, 1100);
  EXPECT_TRUE(statistics.degraded());
}

TEST(TimestampGapStatistics, InvalidSamplePreservesLastValidBoundary) {
  TimestampGapStatistics statistics;

  statistics.observe(1000000000LL, kThresholdNs);
  statistics.observe(0, kThresholdNs);
  statistics.observe(1200000000LL, kThresholdNs);

  EXPECT_EQ(statistics.gaps_over_threshold, 1U);
  EXPECT_EQ(statistics.last_gap_ns, 200000000LL);
  EXPECT_EQ(statistics.last_timestamp_ns, 1200000000LL);
}

TEST(InputTransportTimingStatistics, KeepsThreeTimingLayersIndependent) {
  InputTransportTimingStatistics statistics;

  statistics.observe(1000000000LL, 2000000000LL, 3000000000LL, kThresholdNs);
  statistics.observe(1100000000LL, 2210000000LL, 3410000000LL, kThresholdNs);

  EXPECT_EQ(statistics.publisher_source.gaps_over_threshold, 0U);
  EXPECT_EQ(statistics.rmw_received.gaps_over_threshold, 1U);
  EXPECT_EQ(statistics.callback_entry_steady.gaps_over_threshold, 1U);
  EXPECT_EQ(statistics.publisher_source.last_gap_ns, 100000000LL);
  EXPECT_EQ(statistics.rmw_received.last_gap_ns, 210000000LL);
  EXPECT_EQ(statistics.callback_entry_steady.last_gap_ns, 410000000LL);
}

TEST(InputTransportTimingStatistics,
     ExplicitReplayWindowResetDoesNotBridgePlayerDowntime) {
  InputTransportTimingStatistics statistics;

  statistics.observe(1000000000LL, 2000000000LL, 3000000000LL, kThresholdNs);
  statistics.observe(1200000000LL, 2200000000LL, 3200000000LL, kThresholdNs);
  ASSERT_TRUE(statistics.publisher_source.degraded());
  ASSERT_TRUE(statistics.rmw_received.degraded());
  ASSERT_TRUE(statistics.callback_entry_steady.degraded());

  statistics.reset_replay_window_epoch();
  statistics.observe(9000000000LL, 10000000000LL, 11000000000LL,
                     kThresholdNs);

  EXPECT_EQ(statistics.publisher_source.observations, 1U);
  EXPECT_EQ(statistics.rmw_received.observations, 1U);
  EXPECT_EQ(statistics.callback_entry_steady.observations, 1U);
  EXPECT_EQ(statistics.publisher_source.gaps_over_threshold, 0U);
  EXPECT_EQ(statistics.rmw_received.gaps_over_threshold, 0U);
  EXPECT_EQ(statistics.callback_entry_steady.gaps_over_threshold, 0U);
  EXPECT_FALSE(statistics.publisher_source.degraded());
  EXPECT_FALSE(statistics.rmw_received.degraded());
  EXPECT_FALSE(statistics.callback_entry_steady.degraded());
}

TEST(InputTransportTimingStatistics, StateRemainsFixedSizeScalarStorage) {
  EXPECT_LT(sizeof(InputTransportTimingStatistics), 256U);
}

} // namespace
} // namespace lidar_detection
