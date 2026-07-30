#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "lidar_detection/cvtr_tracker.hpp"
#include "lidar_detection/prediction_horizon_guard.hpp"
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

TEST(SensorTimeEpochGuardTest, PreviewIsNonMutatingAndMayBeDiscarded) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  guard.observe(1'000'000'000LL);

  const auto discarded = guard.preview(1'500'000'001LL);
  EXPECT_EQ(discarded.update().observation,
            SensorTimeObservation::kForwardGap);
  EXPECT_TRUE(discarded.update().reset_required);
  EXPECT_EQ(discarded.update().epoch, 1U);
  EXPECT_EQ(guard.epoch(), 0U);
  ASSERT_TRUE(guard.last_stamp_nanoseconds().has_value());
  EXPECT_EQ(*guard.last_stamp_nanoseconds(), 1'000'000'000LL);

  const auto accepted = guard.preview(1'100'000'000LL);
  EXPECT_EQ(accepted.update().observation,
            SensorTimeObservation::kMonotonic);
  const auto committed = guard.commit(accepted);
  EXPECT_EQ(committed.epoch, 0U);
  EXPECT_EQ(guard.epoch(), 0U);
  ASSERT_TRUE(guard.last_stamp_nanoseconds().has_value());
  EXPECT_EQ(*guard.last_stamp_nanoseconds(), 1'100'000'000LL);
}

TEST(SensorTimeEpochGuardTest, ResetTransactionCommitsExactlyOnce) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  guard.observe(2'000'000'000LL);

  const auto transaction = guard.preview(2'500'000'001LL);
  const auto committed = guard.commit(transaction);
  EXPECT_TRUE(committed.reset_required);
  EXPECT_EQ(committed.observation, SensorTimeObservation::kForwardGap);
  EXPECT_EQ(committed.epoch, 1U);
  EXPECT_EQ(guard.epoch(), 1U);
  ASSERT_TRUE(guard.last_stamp_nanoseconds().has_value());
  EXPECT_EQ(*guard.last_stamp_nanoseconds(), 2'500'000'001LL);

  EXPECT_THROW((void)guard.commit(transaction), std::logic_error);
  EXPECT_EQ(guard.epoch(), 1U);
  EXPECT_EQ(*guard.last_stamp_nanoseconds(), 2'500'000'001LL);
}

TEST(SensorTimeEpochGuardTest, TransactionCannotCommitToAnotherGuard) {
  SensorTimeEpochGuard first(kHalfSecondNanoseconds);
  SensorTimeEpochGuard second(kHalfSecondNanoseconds);
  const auto transaction = first.preview(123LL);

  EXPECT_THROW((void)second.commit(transaction), std::invalid_argument);
  EXPECT_EQ(first.epoch(), 0U);
  EXPECT_EQ(second.epoch(), 0U);
  EXPECT_FALSE(first.last_stamp_nanoseconds().has_value());
  EXPECT_FALSE(second.last_stamp_nanoseconds().has_value());
}

TEST(SensorTimeEpochGuardTest,
     RejectedGapCandidateDoesNotAdvanceLiveTrackingEpochOrPredictionState) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  CvtrTracker tracker;
  PredictionHorizonGuard prediction_guard(50LL);
  const CvtrMeasurement valid{10.0, 5.0, 7};

  tracker.step_nanoseconds(1'000LL, {valid});
  guard.observe(1'000LL);
  EXPECT_EQ(prediction_guard.decide(1'051LL, 1'000LL).action,
            PredictionHorizonAction::kPublishExpirationClear);
  EXPECT_EQ(prediction_guard.decide(1'052LL, 1'000LL).action,
            PredictionHorizonAction::kSkipExpired);

  const auto rejected_transaction = guard.preview(600'001'001LL);
  ASSERT_TRUE(rejected_transaction.update().reset_required);
  CvtrTracker rejected_candidate(tracker.config());
  auto invalid = valid;
  invalid.time_offset_s = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(
      (void)rejected_candidate.step_nanoseconds(600'001'001LL, {invalid}),
      std::invalid_argument);

  // The transaction is deliberately discarded, exactly as the runtime does
  // when its reset-epoch candidate tracker rejects a frame.
  EXPECT_EQ(guard.epoch(), 0U);
  ASSERT_TRUE(guard.last_stamp_nanoseconds().has_value());
  EXPECT_EQ(*guard.last_stamp_nanoseconds(), 1'000LL);
  ASSERT_TRUE(tracker.stamp_nanoseconds().has_value());
  EXPECT_EQ(*tracker.stamp_nanoseconds(), 1'000LL);
  ASSERT_EQ(tracker.estimates(false).size(), 1U);
  EXPECT_EQ(tracker.estimates(false).front().id, 1U);
  EXPECT_EQ(prediction_guard.decide(1'053LL, 1'000LL).action,
            PredictionHorizonAction::kSkipExpired);

  const auto next_transaction = guard.preview(2'000LL);
  ASSERT_FALSE(next_transaction.update().reset_required);
  tracker.step_nanoseconds(2'000LL, {valid});
  guard.commit(next_transaction);
  EXPECT_EQ(guard.epoch(), 0U);
  ASSERT_EQ(tracker.estimates(false).size(), 1U);
  EXPECT_EQ(tracker.estimates(false).front().id, 1U);
  EXPECT_EQ(prediction_guard.decide(2'001LL, 2'000LL).action,
            PredictionHorizonAction::kPredict);
}

TEST(SensorTimeEpochGuardTest,
     RejectedMonotonicTrackerStepLeavesLiveTransactionStateUntouched) {
  SensorTimeEpochGuard guard(kHalfSecondNanoseconds);
  CvtrTracker tracker;
  PredictionHorizonGuard prediction_guard(50LL);
  const CvtrMeasurement valid{1.0, 2.0, 3};
  tracker.step_nanoseconds(10'000LL, {valid});
  guard.observe(10'000LL);
  EXPECT_EQ(prediction_guard.decide(10'051LL, 10'000LL).action,
            PredictionHorizonAction::kPublishExpirationClear);

  const auto rejected_transaction = guard.preview(20'000LL);
  ASSERT_FALSE(rejected_transaction.update().reset_required);
  auto invalid = valid;
  invalid.x = std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)tracker.step_nanoseconds(20'000LL, {invalid}),
               std::invalid_argument);

  EXPECT_EQ(guard.epoch(), 0U);
  ASSERT_TRUE(guard.last_stamp_nanoseconds().has_value());
  EXPECT_EQ(*guard.last_stamp_nanoseconds(), 10'000LL);
  ASSERT_TRUE(tracker.stamp_nanoseconds().has_value());
  EXPECT_EQ(*tracker.stamp_nanoseconds(), 10'000LL);
  ASSERT_EQ(tracker.estimates(false).size(), 1U);
  EXPECT_EQ(tracker.estimates(false).front().id, 1U);
  EXPECT_EQ(prediction_guard.decide(10'052LL, 10'000LL).action,
            PredictionHorizonAction::kSkipExpired);

  const auto accepted_transaction = guard.preview(20'000LL);
  tracker.step_nanoseconds(20'000LL, {valid});
  guard.commit(accepted_transaction);
  ASSERT_EQ(tracker.estimates(false).size(), 1U);
  EXPECT_EQ(tracker.estimates(false).front().id, 1U);
  EXPECT_EQ(guard.epoch(), 0U);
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
