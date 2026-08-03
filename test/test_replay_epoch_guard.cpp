#include "lidar_detection/replay_epoch_guard.hpp"
#include "lidar_detection/odometry_replay_epoch.hpp"

#include <cstdint>
#include <deque>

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

TEST(OdometryReplayEpoch, ClearsFuturePoseHistoryOnRosClockRewind) {
  ReplayEpochGuard guard;
  std::deque<std::int64_t> odometry_pose_stamps{2'000, 2'100, 2'200};

  const auto initialized =
      observe_odometry_replay_epoch(guard, 2'200, odometry_pose_stamps);
  EXPECT_FALSE(initialized.reset_required());
  EXPECT_EQ(odometry_pose_stamps.size(), 3U);

  const auto rewound =
      observe_odometry_replay_epoch(guard, 1'000, odometry_pose_stamps);
  EXPECT_TRUE(rewound.reset_required());
  EXPECT_EQ(rewound.previous_ros_time_ns, 2'200);
  EXPECT_EQ(rewound.discarded_pose_samples, 3U);
  EXPECT_TRUE(odometry_pose_stamps.empty());

  // The first valid raw-prefill pose in the new epoch can now become the
  // buffer back; no future pose from the prior epoch can prune it.
  odometry_pose_stamps.push_back(900);
  EXPECT_EQ(odometry_pose_stamps,
            (std::deque<std::int64_t>{900}));
}

TEST(OdometryReplayEpoch, OutOfOrderSensorHeaderDoesNotResetMonotonicClock) {
  ReplayEpochGuard guard;
  std::deque<std::int64_t> odometry_pose_stamps{2'000};
  EXPECT_FALSE(observe_odometry_replay_epoch(
                   guard, 10'000, odometry_pose_stamps)
                   .reset_required());

  // A causally-late callback carries an older sensor header, but the helper
  // observes only the monotonic ROS clock. Stage A remains free to insert the
  // header into its timestamp-sorted pose buffer.
  odometry_pose_stamps.push_front(1'900);
  const auto update =
      observe_odometry_replay_epoch(guard, 10'001, odometry_pose_stamps);
  EXPECT_FALSE(update.reset_required());
  EXPECT_EQ(update.discarded_pose_samples, 0U);
  EXPECT_EQ(odometry_pose_stamps,
            (std::deque<std::int64_t>{1'900, 2'000}));
}

} // namespace
} // namespace lidar_detection
