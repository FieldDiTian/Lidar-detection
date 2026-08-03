#include "lidar_detection/ego_motion_deskewer.hpp"
#include "lidar_detection/deskew_odometry_wait_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace lidar_detection {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::int64_t kSecond = 1000000000LL;

Pose3d pose(double x, double y, double z, double roll = 0.0,
            double pitch = 0.0, double yaw = 0.0) {
  Pose3d output;
  output.translation = Eigen::Vector3d(x, y, z);
  output.orientation =
      Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
      Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
      Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
  return output;
}

PointXYZIR point(double x, double y, double z, double relative_time_s) {
  PointXYZIR output;
  output.x = x;
  output.y = y;
  output.z = z;
  output.range = std::sqrt(x * x + y * y + z * z);
  output.azimuth = std::atan2(y, x);
  output.elevation = std::atan2(z, std::hypot(x, y));
  output.relative_time_s = relative_time_s;
  return output;
}

Eigen::Isometry3d transform(double x, double y, double z, double roll = 0.0,
                           double pitch = 0.0, double yaw = 0.0) {
  Eigen::Isometry3d output = Eigen::Isometry3d::Identity();
  output.linear() =
      (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  output.translation() = Eigen::Vector3d(x, y, z);
  return output;
}

std::vector<TimedPose3d> stationary_samples(std::int64_t start,
                                             std::int64_t end) {
  return {{start, pose(0.0, 0.0, 0.0)},
          {end, pose(0.0, 0.0, 0.0)}};
}

TEST(EgoMotionDeskewer, IdentityMotionPreservesXyzAndAbsoluteTimestamps) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  config.transform_base_cg = transform(1.248, 0.0, 0.0);
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 10 * kSecond;
  std::vector<PointXYZIR> front{
      point(1.0, 2.0, 3.0, 0.000),
      point(-4.0, 5.0, -6.0, 0.010),
  };
  const auto original = front;
  const std::vector<DeskewSensorCloud> sensors{
      {header, Eigen::Isometry3d::Identity(), &front}};
  const auto result =
      deskewer.deskew(sensors,
                      stationary_samples(header - 10'000'000LL,
                                         header + 20'000'000LL));

  ASSERT_TRUE(result.valid);
  EXPECT_EQ(result.reference_stamp_ns, header + 5'000'000LL);
  EXPECT_EQ(result.bucket_count, 3U);
  for (std::size_t index = 0U; index < front.size(); ++index) {
    const auto &actual = front[index];
    EXPECT_NEAR(actual.x, original[index].x, 1.0e-12);
    EXPECT_NEAR(actual.y, original[index].y, 1.0e-12);
    EXPECT_NEAR(actual.z, original[index].z, 1.0e-12);
    const double old_absolute =
        static_cast<double>(header) / 1.0e9 +
        original[index].relative_time_s;
    const double new_absolute =
        static_cast<double>(result.reference_stamp_ns) / 1.0e9 +
        actual.relative_time_s;
    EXPECT_NEAR(new_absolute, old_absolute, 1.0e-12);
  }
  EXPECT_NEAR(front[0].relative_time_s, -0.005, 1.0e-12);
  EXPECT_NEAR(front[1].relative_time_s, 0.005, 1.0e-12);
}

TEST(EgoMotionDeskewer, ScanEndReferenceMakesEveryPointTimeCausal) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  config.reference_time = EgoMotionDeskewReferenceTime::kScanEnd;
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 15 * kSecond;
  std::vector<PointXYZIR> points{
      point(10.0, 0.0, 0.0, 0.000),
      point(9.0, 0.0, 0.0, 0.010),
  };
  const std::vector<TimedPose3d> samples{
      {header, pose(0.0, 0.0, 0.0)},
      {header + 10'000'000LL, pose(1.0, 0.0, 0.0)},
  };

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);

  ASSERT_TRUE(result.valid);
  EXPECT_EQ(result.reference_stamp_ns, header + 10'000'000LL);
  EXPECT_NEAR(points[0].x, 9.0, 1.0e-12);
  EXPECT_NEAR(points[1].x, 9.0, 1.0e-12);
  EXPECT_NEAR(points[0].relative_time_s, -0.010, 1.0e-12);
  EXPECT_NEAR(points[1].relative_time_s, 0.0, 1.0e-12);
}

TEST(EgoMotionDeskewer,
     ScanEndUsesEmittedRayBoundsAfterTrailingNoReturnFiltering) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  config.reference_time = EgoMotionDeskewReferenceTime::kScanEnd;
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 16 * kSecond;
  std::vector<PointXYZIR> retained_returns{
      point(10.0, 0.0, 0.0, 0.000),
      point(9.0, 0.0, 0.0, 0.010),
  };
  const std::vector<TimedPose3d> samples{
      {header, pose(0.0, 0.0, 0.0)},
      {header + 10'000'000LL, pose(1.0, 0.0, 0.0)},
      {header + 20'000'000LL, pose(2.0, 0.0, 0.0)},
  };

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &retained_returns, 0.0,
        0.020}},
      samples);

  ASSERT_TRUE(result.valid);
  EXPECT_EQ(result.maximum_capture_stamp_ns, header + 20'000'000LL);
  EXPECT_EQ(result.reference_stamp_ns, header + 20'000'000LL);
  EXPECT_NEAR(retained_returns[0].x, 8.0, 1.0e-12);
  EXPECT_NEAR(retained_returns[1].x, 8.0, 1.0e-12);
  EXPECT_NEAR(retained_returns[0].relative_time_s, -0.020, 1.0e-12);
  EXPECT_NEAR(retained_returns[1].relative_time_s, -0.010, 1.0e-12);
}

TEST(EgoMotionDeskewer,
     EmptyRetainedCloudPreservesPhysicalScanEndReference) {
  EgoMotionDeskewConfig config;
  config.reference_time = EgoMotionDeskewReferenceTime::kScanEnd;
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 17 * kSecond;
  std::vector<PointXYZIR> no_retained_returns;
  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &no_retained_returns, 0.0,
        0.100}},
      {});

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kNoPoints);
  EXPECT_EQ(result.input_points, 0U);
  EXPECT_TRUE(result.capture_interval_valid);
  EXPECT_EQ(result.minimum_capture_stamp_ns, header);
  EXPECT_EQ(result.maximum_capture_stamp_ns, header + 100'000'000LL);
  EXPECT_EQ(result.capture_span_ns, 100'000'000U);
  EXPECT_EQ(result.reference_stamp_ns, header + 100'000'000LL);
}

TEST(EgoMotionDeskewer, RejectsFiniteRelativeTimeOutsideInt64Nanoseconds) {
  EgoMotionDeskewConfig config;
  const EgoMotionDeskewer deskewer(config);
  std::vector<PointXYZIR> points{
      point(1.0, 0.0, 0.0, std::ldexp(1.0, 63) / 1.0e9)};

  ASSERT_TRUE(std::isfinite(points.front().relative_time_s));
  const auto result = deskewer.deskew(
      {{0, Eigen::Isometry3d::Identity(), &points}}, {});

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kTimestampOverflow);
  EXPECT_FALSE(result.capture_interval_valid);
}

TEST(EgoMotionDeskewer, RejectsCaptureSpanAboveConfiguredMaximum) {
  EgoMotionDeskewConfig config;
  config.maximum_capture_span_s = 0.120;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 18 * kSecond;
  std::vector<PointXYZIR> points{
      point(1.0, 0.0, 0.0, 0.0),
      point(1.0, 0.0, 0.0, 0.120000001),
  };
  const auto original = points;

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, {});

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kInvalidRelativeTime);
  EXPECT_FALSE(result.capture_interval_valid);
  EXPECT_EQ(result.deskewed_points, 0U);
  EXPECT_DOUBLE_EQ(points.back().relative_time_s,
                   original.back().relative_time_s);
}

TEST(EgoMotionDeskewer, RejectsInvalidMaximumCaptureSpanConfiguration) {
  EgoMotionDeskewConfig config;
  config.maximum_capture_span_s = 0.0;
  EXPECT_THROW(EgoMotionDeskewer{config}, std::invalid_argument);

  config.maximum_capture_span_s =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW(EgoMotionDeskewer{config}, std::invalid_argument);

  config.maximum_capture_span_s = std::ldexp(1.0, 63) / 1.0e9;
  EXPECT_THROW(EgoMotionDeskewer{config}, std::invalid_argument);
}

TEST(EgoMotionDeskewer, PureTranslationAlignsOneStaticWorldPoint) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 20 * kSecond;
  // Ego moves +1 m along map X over 10 ms. A static map point at x=10 is
  // observed at x=10 and x=9 in the capture-time base frames.
  std::vector<PointXYZIR> points{
      point(10.0, 0.0, 0.0, 0.000),
      point(9.0, 0.0, 0.0, 0.010),
  };
  const std::vector<TimedPose3d> samples{
      {header, pose(0.0, 0.0, 0.0)},
      {header + 10'000'000LL, pose(1.0, 0.0, 0.0)},
  };
  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);

  ASSERT_TRUE(result.valid);
  EXPECT_NEAR(points[0].x, 9.5, 1.0e-12);
  EXPECT_NEAR(points[1].x, 9.5, 1.0e-12);
  EXPECT_NEAR(points[0].y, 0.0, 1.0e-12);
  EXPECT_NEAR(points[1].y, 0.0, 1.0e-12);
  EXPECT_NEAR(result.maximum_time_quantization_error_s, 0.0, 1.0e-12);
}

TEST(EgoMotionDeskewer, FullSe3SlerpHonorsSensorExtrinsicAndCgLever) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  config.transform_base_cg = transform(1.248, 0.2, 0.1, 0.02, -0.03, 0.04);
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 30 * kSecond;
  const Eigen::Isometry3d transform_base_sensor =
      transform(2.0, -0.3, 0.5, -0.1, 0.2, 0.4);
  std::vector<PointXYZIR> points{
      point(3.0, -1.0, 0.2, 0.000),
      point(3.0, -1.0, 0.2, 0.020),
  };
  const Eigen::Vector3d raw(points.back().x, points.back().y, points.back().z);
  const Pose3d first = pose(5.0, 2.0, 1.0, 0.1, -0.2, 3.10);
  const Pose3d second = pose(7.0, -1.0, 2.0, -0.2, 0.3, -3.10);
  const std::vector<TimedPose3d> samples{
      {header, first},
      {header + 20'000'000LL, second},
  };

  const auto result =
      deskewer.deskew({{header, transform_base_sensor, &points}}, samples);
  ASSERT_TRUE(result.valid);
  ASSERT_EQ(result.reference_stamp_ns, header + 10'000'000LL);

  const Pose3d midpoint{
      0.5 * (first.translation + second.translation),
      first.orientation.slerp(0.5, second.orientation).normalized()};
  const Eigen::Isometry3d transform_cg_base =
      config.transform_base_cg.inverse();

  Eigen::Isometry3d map_cg_reference = Eigen::Isometry3d::Identity();
  map_cg_reference.linear() = midpoint.orientation.toRotationMatrix();
  map_cg_reference.translation() = midpoint.translation;
  Eigen::Isometry3d map_cg_capture = Eigen::Isometry3d::Identity();
  map_cg_capture.linear() = second.orientation.toRotationMatrix();
  map_cg_capture.translation() = second.translation;
  const Eigen::Vector3d analytic =
      (map_cg_reference * transform_cg_base).inverse() *
      (map_cg_capture * transform_cg_base) * transform_base_sensor * raw;

  const auto &actual = points.back();
  EXPECT_NEAR(actual.x, analytic.x(), 1.0e-11);
  EXPECT_NEAR(actual.y, analytic.y(), 1.0e-11);
  EXPECT_NEAR(actual.z, analytic.z(), 1.0e-11);
}

TEST(EgoMotionDeskewer, UsesEachSensorHeaderForCommonReference) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);

  const std::int64_t header = 40 * kSecond;
  std::vector<PointXYZIR> first{point(10.0, 0.0, 0.0, 0.010)};
  std::vector<PointXYZIR> second{point(10.0, 0.0, 0.0, 0.009)};
  std::vector<PointXYZIR> third{point(10.0, 0.0, 0.0, 0.008)};
  const std::vector<DeskewSensorCloud> sensors{
      {header, Eigen::Isometry3d::Identity(), &first},
      {header + 1'000'000LL, Eigen::Isometry3d::Identity(), &second},
      {header + 2'000'000LL, Eigen::Isometry3d::Identity(), &third},
  };
  const std::vector<TimedPose3d> samples{
      {header, pose(0.0, 0.0, 0.0)},
      {header + 20'000'000LL, pose(2.0, 0.0, 0.0)},
  };

  const auto result = deskewer.deskew(sensors, samples);
  ASSERT_TRUE(result.valid);
  EXPECT_EQ(result.minimum_capture_stamp_ns, header + 10'000'000LL);
  EXPECT_EQ(result.maximum_capture_stamp_ns, header + 10'000'000LL);
  EXPECT_EQ(result.reference_stamp_ns, header + 10'000'000LL);
  EXPECT_NEAR(first.front().x, 10.0, 1.0e-12);
  EXPECT_NEAR(second.front().x, 10.0, 1.0e-12);
  EXPECT_NEAR(third.front().x, 10.0, 1.0e-12);
  EXPECT_NEAR(first.front().relative_time_s, 0.0, 1.0e-12);
  EXPECT_NEAR(second.front().relative_time_s, 0.0, 1.0e-12);
  EXPECT_NEAR(third.front().relative_time_s, 0.0, 1.0e-12);
}

TEST(EgoMotionDeskewer, RejectsUnbracketedCaptureWithoutPartialOutput) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 50 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.010)};
  const auto original = points;

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}},
      {{header, pose(0.0, 0.0, 0.0)}});

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kUnbracketedPose);
  EXPECT_EQ(result.deskewed_points, 0U);
  EXPECT_DOUBLE_EQ(points.front().x, original.front().x);
  EXPECT_DOUBLE_EQ(points.front().relative_time_s,
                   original.front().relative_time_s);
}

TEST(EgoMotionDeskewer, RejectsInvalidOrInconsistentEmittedRayBounds) {
  EgoMotionDeskewConfig config;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 55 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.010)};
  const auto samples =
      stationary_samples(header, header + 30'000'000LL);

  auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points, 0.0,
        std::nullopt}},
      samples);
  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kInvalidRelativeTime);

  result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points, 0.020, 0.005}},
      samples);
  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kInvalidRelativeTime);

  result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points, 0.020, 0.030}},
      samples);
  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kInvalidRelativeTime);
}

TEST(EgoMotionDeskewer, RejectsEitherInterpolationSideBeyondTwentyMs) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 60 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.030)};
  const auto original = points;

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}},
      {{header, pose(0.0, 0.0, 0.0)},
       {header + 40'000'000LL, pose(1.0, 0.0, 0.0)}});

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kPoseSideGap);
  EXPECT_NEAR(result.maximum_before_gap_s, 0.030, 1.0e-12);
  EXPECT_NEAR(result.maximum_after_gap_s, 0.010, 1.0e-12);
  EXPECT_DOUBLE_EQ(points.front().x, original.front().x);
  EXPECT_DOUBLE_EQ(points.front().relative_time_s,
                   original.front().relative_time_s);
}

TEST(DeskewOdometryWaitPolicy,
     RecoversWhenIntermediatePoseArrivesAfterScanEndCoverage) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 61 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.030)};
  std::vector<TimedPose3d> samples{
      {header, pose(0.0, 0.0, 0.0)},
      {header + 40'000'000LL, pose(0.4, 0.0, 0.0)},
  };

  const auto missing_middle = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);
  ASSERT_FALSE(missing_middle.valid);
  ASSERT_EQ(missing_middle.failure, EgoMotionDeskewFailure::kPoseSideGap);
  ASSERT_GE(samples.back().stamp_ns,
            missing_middle.maximum_capture_stamp_ns);

  constexpr std::int64_t kReceivedRosNs = 100 * kSecond;
  constexpr std::int64_t kTimeoutNs = 100'000'000LL;
  EXPECT_EQ(deskew_odometry_wait_decision(
                missing_middle.failure,
                kReceivedRosNs + 50'000'000LL, kReceivedRosNs, kTimeoutNs,
                false, false),
            DeskewOdometryWaitDecision::kWaitForCoverage);

  // RELIABLE delivery may insert this causally-late pose between already
  // buffered endpoints. Both interpolation sides are now within the unchanged
  // 20 ms fail-closed bound.
  samples.insert(samples.begin() + 1,
                 {header + 20'000'000LL, pose(0.2, 0.0, 0.0)});
  const auto recovered = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);
  EXPECT_TRUE(recovered.valid);
  EXPECT_EQ(recovered.failure, EgoMotionDeskewFailure::kNone);
  EXPECT_LE(recovered.maximum_before_gap_s, 0.020);
  EXPECT_LE(recovered.maximum_after_gap_s, 0.020);
}

TEST(DeskewOdometryWaitPolicy,
     RecoversUnbracketedCaptureWhenOlderPoseArrivesLate) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 61 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.030)};
  std::vector<TimedPose3d> samples{
      {header + 40'000'000LL, pose(0.4, 0.0, 0.0)},
  };

  const auto missing_older = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);
  ASSERT_FALSE(missing_older.valid);
  ASSERT_EQ(missing_older.failure, EgoMotionDeskewFailure::kUnbracketedPose);
  ASSERT_GT(samples.front().stamp_ns,
            missing_older.minimum_capture_stamp_ns);
  ASSERT_GE(samples.back().stamp_ns,
            missing_older.maximum_capture_stamp_ns);

  constexpr std::int64_t kReceivedRosNs = 150 * kSecond;
  constexpr std::int64_t kTimeoutNs = 100'000'000LL;
  EXPECT_EQ(deskew_odometry_wait_decision(
                missing_older.failure, kReceivedRosNs + 50'000'000LL,
                kReceivedRosNs, kTimeoutNs, false, false),
            DeskewOdometryWaitDecision::kWaitForCoverage);

  samples.insert(samples.begin(),
                 {header + 20'000'000LL, pose(0.2, 0.0, 0.0)});
  const auto recovered = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);
  EXPECT_TRUE(recovered.valid);
  EXPECT_EQ(recovered.failure, EgoMotionDeskewFailure::kNone);
}

TEST(DeskewOdometryWaitPolicy, TruePoseHoleTimesOutOrExitsAtEofAndStop) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 62 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.030)};
  const auto original = points;
  const std::vector<TimedPose3d> samples{
      {header, pose(0.0, 0.0, 0.0)},
      {header + 40'000'000LL, pose(0.4, 0.0, 0.0)},
  };
  const auto hole = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}}, samples);
  ASSERT_FALSE(hole.valid);
  ASSERT_EQ(hole.failure, EgoMotionDeskewFailure::kPoseSideGap);
  EXPECT_DOUBLE_EQ(deskewer.config().maximum_pose_side_gap_s, 0.020);
  EXPECT_DOUBLE_EQ(points.front().x, original.front().x);

  constexpr std::int64_t kReceivedRosNs = 200 * kSecond;
  constexpr std::int64_t kTimeoutNs = 100'000'000LL;
  EXPECT_EQ(deskew_odometry_wait_decision(
                hole.failure, kReceivedRosNs + 99'000'000LL, kReceivedRosNs,
                kTimeoutNs, false, false),
            DeskewOdometryWaitDecision::kWaitForCoverage);
  EXPECT_EQ(deskew_odometry_wait_decision(
                hole.failure, kReceivedRosNs + kTimeoutNs, kReceivedRosNs,
                kTimeoutNs, false, false),
            DeskewOdometryWaitDecision::kRosTimeTimeout);
  EXPECT_EQ(deskew_odometry_wait_decision(
                hole.failure, kReceivedRosNs + 50'000'000LL, kReceivedRosNs,
                kTimeoutNs, true, false),
            DeskewOdometryWaitDecision::kEndOfInput);
  EXPECT_EQ(deskew_odometry_wait_decision(
                hole.failure, kReceivedRosNs + 50'000'000LL, kReceivedRosNs,
                kTimeoutNs, false, true),
            DeskewOdometryWaitDecision::kStopped);
}

TEST(DeskewOdometryWaitPolicy, NonCoverageFailureRemainsFailClosedAtEof) {
  constexpr std::int64_t kReceivedRosNs = 300 * kSecond;
  constexpr std::int64_t kTimeoutNs = 100'000'000LL;
  EXPECT_EQ(deskew_odometry_wait_decision(
                EgoMotionDeskewFailure::kInvalidPose,
                kReceivedRosNs + 50'000'000LL, kReceivedRosNs, kTimeoutNs,
                true, false),
            DeskewOdometryWaitDecision::kFailClosed);
  EXPECT_EQ(deskew_odometry_wait_decision(
                EgoMotionDeskewFailure::kInvalidRelativeTime,
                kReceivedRosNs + kTimeoutNs, kReceivedRosNs, kTimeoutNs,
                true, false),
            DeskewOdometryWaitDecision::kFailClosed);
}

TEST(EgoMotionDeskewer, RejectsNonFiniteQuaternionTransactionally) {
  EgoMotionDeskewConfig config;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 70 * kSecond;
  std::vector<PointXYZIR> points{point(1.0, 0.0, 0.0, 0.010)};
  Pose3d invalid = pose(0.0, 0.0, 0.0);
  invalid.orientation.w() = std::numeric_limits<double>::quiet_NaN();

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}},
      {{header, pose(0.0, 0.0, 0.0)},
       {header + 20'000'000LL, invalid}});

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.failure, EgoMotionDeskewFailure::kInvalidPose);
  EXPECT_DOUBLE_EQ(points.front().x, 1.0);
  EXPECT_DOUBLE_EQ(points.front().relative_time_s, 0.010);
}

TEST(EgoMotionDeskewer, AcceptsDecodedPacketTimeRegressions) {
  EgoMotionDeskewConfig config;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 75 * kSecond;
  std::vector<PointXYZIR> points{
      point(1.0, 0.0, 0.0, 0.000000),
      point(2.0, 0.0, 0.0, 0.005000),
      point(3.0, 0.0, 0.0, 0.002878),
      point(4.0, 0.0, 0.0, 0.010000),
  };
  const auto original = points;

  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}},
      {{header, pose(0.0, 0.0, 0.0)},
       {header + 10'000'000LL, pose(0.0, 0.0, 0.0)}});

  ASSERT_TRUE(result.valid);
  EXPECT_EQ(result.minimum_capture_stamp_ns, header);
  EXPECT_EQ(result.maximum_capture_stamp_ns, header + 10'000'000LL);
  EXPECT_EQ(result.deskewed_points, points.size());
  for (std::size_t index = 0U; index < points.size(); ++index) {
    EXPECT_DOUBLE_EQ(points[index].x, original[index].x);
  }
}

TEST(EgoMotionDeskewer, FiveMsBucketsUseNearestCenterWithinTwoPointFiveMs) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  config.bucket_width_s = 0.005;
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 80 * kSecond;
  std::vector<PointXYZIR> points{
      point(0.0, 0.0, 0.0, 0.000000),
      point(0.0, 0.0, 0.0, 0.002499),
      point(0.0, 0.0, 0.0, 0.002500),
      point(0.0, 0.0, 0.0, 0.002501),
      point(0.0, 0.0, 0.0, 0.010000),
  };
  const auto result = deskewer.deskew(
      {{header, Eigen::Isometry3d::Identity(), &points}},
      {{header, pose(0.0, 0.0, 0.0)},
       {header + 10'000'000LL, pose(10.0, 0.0, 0.0)}});

  ASSERT_TRUE(result.valid);
  EXPECT_EQ(result.bucket_count, 3U);
  EXPECT_NEAR(result.maximum_time_quantization_error_s, 0.0025, 1.0e-12);
  EXPECT_LE(result.maximum_time_quantization_error_s,
            0.5 * config.bucket_width_s + 1.0e-12);
  EXPECT_NEAR(points[0].x, -5.0, 1.0e-12);
  EXPECT_NEAR(points[1].x, -5.0, 1.0e-12);
  EXPECT_NEAR(points[2].x, -5.0, 1.0e-12);
  EXPECT_NEAR(points[3].x, 0.0, 1.0e-12);
  EXPECT_NEAR(points[4].x, 5.0, 1.0e-12);
}

TEST(EgoMotionDeskewer, LagunaSizedRepeatedBenchmark) {
  EgoMotionDeskewConfig config;
  config.maximum_pose_side_gap_s = 0.020;
  config.bucket_width_s = 0.005;
  config.transform_base_cg = transform(1.248, 0.0, 0.0);
  const EgoMotionDeskewer deskewer(config);
  const std::int64_t header = 90 * kSecond;

  constexpr std::size_t kPointsPerSensor = 52000U;
  std::vector<PointXYZIR> base_points;
  base_points.reserve(kPointsPerSensor);
  for (std::size_t index = 0U; index < kPointsPerSensor; ++index) {
    const double fraction =
        static_cast<double>(index) /
        static_cast<double>(kPointsPerSensor - 1U);
    base_points.push_back(
        point(20.0 + 0.01 * static_cast<double>(index % 100U),
              static_cast<double>(index % 31U) * 0.02, 0.5,
              0.080 * fraction));
  }

  std::vector<TimedPose3d> poses;
  for (std::int64_t offset_ms = -10; offset_ms <= 100; offset_ms += 5) {
    poses.push_back(
        {header + offset_ms * 1'000'000LL,
         pose(0.01 * static_cast<double>(offset_ms), 0.0, 0.0)});
  }

  std::vector<double> elapsed_ms;
  constexpr std::size_t kRepetitions = 20U;
  elapsed_ms.reserve(kRepetitions);
  for (std::size_t repetition = 0U; repetition < kRepetitions + 1U;
       ++repetition) {
    auto front = base_points;
    auto left = base_points;
    auto right = base_points;
    const std::vector<DeskewSensorCloud> sensors{
        {header, Eigen::Isometry3d::Identity(), &front},
        {header + 100'000LL, Eigen::Isometry3d::Identity(), &left},
        {header + 200'000LL, Eigen::Isometry3d::Identity(), &right},
    };
    const auto start = std::chrono::steady_clock::now();
    const auto result = deskewer.deskew(sensors, poses);
    const double duration_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count();
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.deskewed_points, 3U * kPointsPerSensor);
    if (repetition > 0U) {
      elapsed_ms.push_back(duration_ms);
    }
  }
  std::sort(elapsed_ms.begin(), elapsed_ms.end());
  const double mean =
      std::accumulate(elapsed_ms.begin(), elapsed_ms.end(), 0.0) /
      static_cast<double>(elapsed_ms.size());
  const auto p95_index = static_cast<std::size_t>(
      std::ceil(0.95 * static_cast<double>(elapsed_ms.size())) - 1.0);
  const double p95 = elapsed_ms[p95_index];
  std::cerr << "[deskew benchmark] points=" << 3U * kPointsPerSensor
            << " repetitions=" << kRepetitions << " mean_ms=" << mean
            << " p95_ms=" << p95 << '\n';
  RecordProperty("points", 3U * kPointsPerSensor);
  RecordProperty("repetitions", kRepetitions);
  RecordProperty("mean_ms", mean);
  RecordProperty("p95_ms", p95);
}

} // namespace
} // namespace lidar_detection
