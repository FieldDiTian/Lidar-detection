#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "lidar_detection/pose_interpolator.hpp"

namespace lidar_detection {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

TEST(PoseInterpolator, UsesHeaderTimeAndShortestYawArc) {
  const std::vector<TimedPose2d> samples{
      TimedPose2d{1'020'000'000LL, Pose2d{2.0, 4.0, -179.0 * kPi / 180.0}},
      TimedPose2d{1'000'000'000LL, Pose2d{0.0, 0.0, 179.0 * kPi / 180.0}}};
  const auto result =
      interpolate_pose2d(samples, 1'010'000'000LL, 0.020);
  ASSERT_TRUE(result.valid);
  EXPECT_NEAR(result.pose.x, 1.0, 1.0e-12);
  EXPECT_NEAR(result.pose.y, 2.0, 1.0e-12);
  EXPECT_NEAR(std::abs(result.pose.yaw), kPi, 1.0e-12);
  EXPECT_NEAR(result.before_gap_s, 0.010, 1.0e-12);
  EXPECT_NEAR(result.after_gap_s, 0.010, 1.0e-12);
}

TEST(PoseInterpolator, RejectsExtrapolationAndWideSideGap) {
  const std::vector<TimedPose2d> samples{
      TimedPose2d{1'000'000'000LL, Pose2d{}},
      TimedPose2d{1'100'000'000LL, Pose2d{1.0, 0.0, 0.0}}};
  auto result = interpolate_pose2d(samples, 900'000'000LL, 0.1);
  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, PoseInterpolationFailure::kUnbracketed);

  result = interpolate_pose2d(samples, 1'050'000'000LL, 0.020);
  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, PoseInterpolationFailure::kSideGap);
}

TEST(PoseInterpolator, ExactDuplicateStampUsesFinalSample) {
  const std::vector<TimedPose2d> samples{
      TimedPose2d{1'000'000'000LL, Pose2d{1.0, 2.0, 0.1}},
      TimedPose2d{1'000'000'000LL, Pose2d{3.0, 4.0, 0.2}}};
  const auto result =
      interpolate_pose2d(samples, 1'000'000'000LL, 0.020);
  ASSERT_TRUE(result.valid);
  EXPECT_DOUBLE_EQ(result.pose.x, 3.0);
  EXPECT_DOUBLE_EQ(result.pose.y, 4.0);
  EXPECT_DOUBLE_EQ(result.pose.yaw, 0.2);
}

} // namespace
} // namespace lidar_detection
