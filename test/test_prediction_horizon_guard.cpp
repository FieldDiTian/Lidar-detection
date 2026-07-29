#include "lidar_detection/prediction_horizon_guard.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace lidar_detection {
namespace {

TEST(PredictionHorizonGuardTest, RejectsNonpositiveHorizon) {
  EXPECT_THROW((void)PredictionHorizonGuard{0}, std::invalid_argument);
  EXPECT_THROW((void)PredictionHorizonGuard{-1}, std::invalid_argument);
}

TEST(PredictionHorizonGuardTest, PredictsThroughInclusiveHorizon) {
  PredictionHorizonGuard guard(500);
  EXPECT_EQ(guard.decide(999, 1000).action,
            PredictionHorizonAction::kClockBeforeMeasurement);
  EXPECT_EQ(guard.decide(1000, 1000).action,
            PredictionHorizonAction::kPredict);
  EXPECT_EQ(guard.decide(1500, 1000).action,
            PredictionHorizonAction::kPredict);
}

TEST(PredictionHorizonGuardTest, ClearsOnceThenStaysSilent) {
  PredictionHorizonGuard guard(500);
  const auto clear = guard.decide(1501, 1000);
  EXPECT_EQ(clear.action, PredictionHorizonAction::kPublishExpirationClear);
  EXPECT_EQ(clear.publication_stamp_ns, 1501);
  EXPECT_EQ(guard.decide(1600, 1000).action,
            PredictionHorizonAction::kSkipExpired);
  EXPECT_EQ(guard.decide(2000, 1000).action,
            PredictionHorizonAction::kSkipExpired);

  EXPECT_EQ(guard.decide(2001, 1800).action,
            PredictionHorizonAction::kPredict);
  EXPECT_EQ(guard.decide(2301, 1800).action,
            PredictionHorizonAction::kPublishExpirationClear);
}

TEST(PredictionHorizonGuardTest, ResetAllowsASecondClearForSameStamp) {
  PredictionHorizonGuard guard(10);
  EXPECT_EQ(guard.decide(11, 0).action,
            PredictionHorizonAction::kPublishExpirationClear);
  EXPECT_EQ(guard.decide(12, 0).action,
            PredictionHorizonAction::kSkipExpired);
  guard.reset();
  EXPECT_EQ(guard.decide(13, 0).action,
            PredictionHorizonAction::kPublishExpirationClear);
}

TEST(PredictionHorizonGuardTest, SaturatesAtSignedNanosecondMaximum) {
  PredictionHorizonGuard guard(500);
  const auto near_max = std::numeric_limits<std::int64_t>::max() - 100;
  EXPECT_EQ(guard.decide(std::numeric_limits<std::int64_t>::max(), near_max)
                .action,
            PredictionHorizonAction::kPredict);
}

} // namespace
} // namespace lidar_detection
