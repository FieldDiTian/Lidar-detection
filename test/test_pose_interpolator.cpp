#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "lidar_detection/pending_cloud_gate.hpp"
#include "lidar_detection/pose_interpolator.hpp"
#include "lidar_detection/vehicle_detection_finalize_state.hpp"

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

TEST(PendingCloudGate, WaitsForLateIntermediatePoseWithinTwentyMilliseconds) {
  constexpr std::int64_t cloud_stamp_ns = 1'000'000'000LL;
  std::vector<TimedPose2d> samples{
      TimedPose2d{cloud_stamp_ns - 10'000'000LL, Pose2d{}},
      TimedPose2d{cloud_stamp_ns + 30'000'000LL, Pose2d{4.0, 0.0, 0.0}}};

  auto interpolation = interpolate_pose2d(samples, cloud_stamp_ns, 0.020);
  ASSERT_FALSE(interpolation.valid);
  EXPECT_EQ(interpolation.failure, PoseInterpolationFailure::kSideGap);
  EXPECT_EQ(pending_cloud_action(interpolation.valid, false, false),
            PendingCloudAction::kWait);

  // This pose arrives out of timestamp order after the newer +30 ms sample.
  // The pending cloud must still be present so it can now be recovered.
  samples.push_back(
      TimedPose2d{cloud_stamp_ns + 10'000'000LL, Pose2d{2.0, 0.0, 0.0}});
  interpolation = interpolate_pose2d(samples, cloud_stamp_ns, 0.020);
  ASSERT_TRUE(interpolation.valid);
  EXPECT_EQ(pending_cloud_action(interpolation.valid, false, false),
            PendingCloudAction::kProcessWithPose);
}

TEST(PendingCloudGate, TimeoutIsTheTerminalFailClosedAction) {
  EXPECT_EQ(pending_cloud_action(false, false, false),
            PendingCloudAction::kWait);
  EXPECT_EQ(pending_cloud_action(false, true, false),
            PendingCloudAction::kProcessTimedOutWithoutPose);
  EXPECT_EQ(pending_cloud_action(false, false, true),
            PendingCloudAction::kProcessForcedWithoutPose);
}

TEST(PendingCloudGate, AccountsEachTerminalCloudExactlyOnce) {
  PendingCloudDrainResult result;
  account_pending_cloud_action(result, PendingCloudAction::kWait);
  EXPECT_EQ(result.processed, 0UL);
  account_pending_cloud_action(result,
                               PendingCloudAction::kProcessTimedOutWithoutPose);
  EXPECT_EQ(result.processed, 1UL);
  EXPECT_EQ(result.timed_out_without_pose, 1UL);
  EXPECT_EQ(result.forced_without_pose, 0UL);
}

TEST(VehicleDetectionFinalizeState, SerializesStableRunnerContract) {
  VehicleDetectionFinalizeState state;
  state.success = true;
  state.quiet = true;
  state.closed = true;
  state.pending_before = 1U;
  state.pending_after = 0U;
  state.forced_without_pose = 1U;
  state.input_clouds = 10U;
  state.processed_frames = 8U;
  state.no_pose_frames = 2U;
  state.output_frames = 10U;
  const std::string expected =
      "{\"schema_version\":1,\"service\":\"/laguna_vehicle_detection/"
      "finalize_replay_window\",\"success\":true,\"quiet\":true,"
      "\"quiet_required_ms\":1000,\"closed\":true,\"pending_before\":1,"
      "\"pending_after\":0,\"forced_without_pose\":1,\"input_clouds\":10,"
      "\"processed_frames\":8,\"no_pose_frames\":2,\"output_frames\":10}";
  EXPECT_EQ(vehicle_detection_finalize_state_json(state), expected);
  EXPECT_EQ(vehicle_detection_finalize_state_json(state),
            vehicle_detection_finalize_state_json(state));
}

} // namespace
} // namespace lidar_detection
