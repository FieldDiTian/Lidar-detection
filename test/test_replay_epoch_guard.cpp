#include "lidar_detection/replay_epoch_guard.hpp"

#include <cstdint>

#include <gtest/gtest.h>

namespace lidar_detection {
namespace {

TEST(ReplayEpochGuard, InitializesThenAcceptsEqualAndIncreasingTime) {
  ReplayEpochGuard guard;
  EXPECT_EQ(guard.observe(100),
            ReplayTimeObservation::kInitialized);
  EXPECT_EQ(guard.observe(100), ReplayTimeObservation::kMonotonic);
  EXPECT_EQ(guard.observe(101), ReplayTimeObservation::kMonotonic);
  ASSERT_TRUE(guard.last_ros_time_ns().has_value());
  EXPECT_EQ(*guard.last_ros_time_ns(), 101);
}

TEST(ReplayEpochGuard, LargeForwardGapIsNotAnEpochReset) {
  ReplayEpochGuard guard;
  EXPECT_EQ(guard.observe(10), ReplayTimeObservation::kInitialized);
  EXPECT_EQ(guard.observe(10'000'000'000LL),
            ReplayTimeObservation::kMonotonic);
}

TEST(ReplayEpochGuard, OneNanosecondBackwardJumpStartsNewEpoch) {
  ReplayEpochGuard guard;
  EXPECT_EQ(guard.observe(1'000), ReplayTimeObservation::kInitialized);
  EXPECT_EQ(guard.observe(999),
            ReplayTimeObservation::kBackwardJump);
  EXPECT_EQ(guard.observe(999), ReplayTimeObservation::kMonotonic);
  EXPECT_EQ(guard.observe(1'001), ReplayTimeObservation::kMonotonic);
}

} // namespace
} // namespace lidar_detection
