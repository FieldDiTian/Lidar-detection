#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>

#include "lidar_detection/sensor_time_epoch_guard.hpp"

namespace lidar_detection {
namespace {

constexpr std::int64_t kHalfSecondNanoseconds = 500'000'000LL;

TEST(SensorTimeEpochGuardTest, SameAndSmallIncreasingStampsStayInEpoch) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  const auto initialized = guard.observe(1'000'000'000LL);
  EXPECT_EQ(initialized.observation, SensorTimeObservation::kInitialized);
  EXPECT_FALSE(initialized.reset_required);
  EXPECT_EQ(initialized.epoch, 0U);

  const auto same = guard.observe(1'000'000'000LL);
  EXPECT_EQ(same.observation, SensorTimeObservation::kMonotonic);
  EXPECT_FALSE(same.reset_required);
  EXPECT_EQ(same.delta_nanoseconds, 0);

  const auto increasing = guard.observe(1'100'000'000LL);
  EXPECT_EQ(increasing.observation, SensorTimeObservation::kMonotonic);
  EXPECT_FALSE(increasing.reset_required);
  EXPECT_EQ(increasing.epoch, 0U);
  EXPECT_EQ(increasing.delta_nanoseconds, 100'000'000LL);
}

TEST(SensorTimeEpochGuardTest, ExactForwardGapBoundaryDoesNotReset) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  guard.observe(2'000'000'000LL);
  const auto boundary = guard.observe(2'500'000'000LL);
  EXPECT_EQ(boundary.observation, SensorTimeObservation::kMonotonic);
  EXPECT_FALSE(boundary.reset_required);
  EXPECT_EQ(boundary.epoch, 0U);
  EXPECT_EQ(boundary.delta_nanoseconds, kHalfSecondNanoseconds);
}

TEST(SensorTimeEpochGuardTest, LargerForwardGapResetsBeforeNewEpochStep) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  guard.observe(3'000'000'000LL);
  const auto gap = guard.observe(3'500'000'001LL);
  EXPECT_EQ(gap.observation, SensorTimeObservation::kForwardGap);
  EXPECT_TRUE(gap.reset_required);
  EXPECT_EQ(gap.epoch, 1U);
  EXPECT_EQ(gap.delta_nanoseconds, kHalfSecondNanoseconds + 1LL);
}

TEST(SensorTimeEpochGuardTest, StrictBackwardStampStartsAnotherEpoch) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  guard.observe(4'000'000'000LL);
  guard.observe(4'600'000'000LL);
  const auto backward = guard.observe(4'599'999'999LL);
  EXPECT_EQ(backward.observation, SensorTimeObservation::kBackwardJump);
  EXPECT_TRUE(backward.reset_required);
  EXPECT_EQ(backward.epoch, 2U);
  EXPECT_EQ(backward.delta_nanoseconds, -1LL);
}

TEST(SensorTimeEpochGuardTest, ForcedResetPreservesCompositeIdUniqueness) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  guard.observe(5'000'000'000LL);
  const auto forced = guard.force_new_epoch();
  EXPECT_EQ(forced.observation, SensorTimeObservation::kForcedReset);
  EXPECT_TRUE(forced.reset_required);
  EXPECT_EQ(forced.epoch, 1U);
  EXPECT_FALSE(guard.last_stamp_nanoseconds().has_value());

  const auto initialized = guard.observe(100LL);
  EXPECT_EQ(initialized.observation, SensorTimeObservation::kInitialized);
  EXPECT_FALSE(initialized.reset_required);
  EXPECT_EQ(initialized.epoch, 1U);
}

TEST(SensorTimeEpochGuardTest, RejectsNonpositiveMaximumGap) {
  EXPECT_THROW(SensorTimeEpochGuard(0), std::invalid_argument);
  EXPECT_THROW(SensorTimeEpochGuard(-1), std::invalid_argument);
}

} // namespace
} // namespace lidar_detection
