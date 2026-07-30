#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "lidar_detection/stable_ui_target_selector.hpp"

namespace lidar_detection {
namespace {

CvtrTrackEstimate track(
    std::uint32_t id, bool associated = true,
    TrackLifecycle lifecycle = TrackLifecycle::kConfirmed,
    std::size_t hits_in_window = 6U, std::size_t history_size = 6U,
    std::size_t total_hits = 6U, std::size_t age_iterations = 6U,
    std::size_t consecutive_misses = 0U,
    double position_covariance = 1.0) {
  CvtrTrackEstimate estimate;
  estimate.id = id;
  estimate.lifecycle = lifecycle;
  estimate.stamp_s = 1.0;
  estimate.x = static_cast<double>(id);
  estimate.y = -static_cast<double>(id);
  estimate.speed_mps = 20.0;
  estimate.course_rad = 0.1;
  estimate.yaw_rate_radps = 0.01;
  estimate.covariance.fill(0.0);
  estimate.covariance[0U] = position_covariance;
  estimate.covariance[6U] = position_covariance;
  estimate.age_iterations = age_iterations;
  estimate.total_hits = total_hits;
  estimate.hits_in_window = hits_in_window;
  estimate.history_size = history_size;
  estimate.consecutive_misses = consecutive_misses;
  estimate.kinematics_initialized = true;
  estimate.associated_this_iteration = associated;
  estimate.source_index = associated ? static_cast<std::int32_t>(id) : -1;
  return estimate;
}

StableUiTargetDetectionMetadata detection(std::int32_t source_index,
                                          double relative_x_m = 20.0,
                                          double relative_y_m = 0.0,
                                          double body_yaw_rad = 0.4,
                                          double length_m = 4.8,
                                          double width_m = 2.0) {
  return StableUiTargetDetectionMetadata{
      source_index, relative_x_m, relative_y_m, body_yaw_rad, length_m,
      width_m};
}

std::vector<std::uint32_t>
selected_ids(const StableUiTargetSelection &selection) {
  std::vector<std::uint32_t> ids;
  ids.reserve(selection.tracks.size());
  for (const auto &selected : selection.tracks) {
    ids.push_back(selected.estimate.id);
  }
  return ids;
}

TEST(StableUiTargetSelector, ImplementsTruthFreeQualityScoreAndRangePenalties) {
  auto candidate = track(1U, true, TrackLifecycle::kConfirmed, 8U, 10U, 12U,
                         15U, 0U, 5.0);
  const auto normal = detection(1, 20.0, 0.0);
  const double expected =
      2.0 + 1.5 * 0.8 + 12.0 / 15.0 + 0.75 * 0.6 -
      0.25 * std::log1p(10.0 / 5.0);
  EXPECT_NEAR(stable_ui_target_score(candidate, &normal), expected, 1.0e-12);

  const auto near_ego = detection(1, 2.0, 1.0);
  EXPECT_NEAR(stable_ui_target_score(candidate, &near_ego), expected - 1.5,
              1.0e-12);
  const auto beyond_range = detection(1, 101.0, 0.0);
  EXPECT_NEAR(stable_ui_target_score(candidate, &beyond_range), expected - 1.0,
              1.0e-12);

  candidate.associated_this_iteration = false;
  candidate.source_index = -1;
  candidate.consecutive_misses = 7U;
  EXPECT_NEAR(stable_ui_target_score(candidate), expected - 2.0 - 0.75,
              1.0e-12);
}

TEST(StableUiTargetSelector, SelectsAtMostTwoConfirmedFreshBestScores) {
  StableUiTargetSelector selector;
  const std::vector<CvtrTrackEstimate> tracks{
      track(1U),
      track(2U),
      track(3U),
      track(4U, true, TrackLifecycle::kConfirmed, 20U, 20U, 20U, 20U, 0U,
            0.1),
      track(5U, true, TrackLifecycle::kTentative, 20U, 20U, 20U, 20U, 0U,
            0.1),
      track(6U, false),
  };
  const auto selection = selector.select(
      7U, 10.0, tracks,
      {
          detection(1, 2.0, 1.0),
          detection(2),
          detection(3, 101.0, 0.0),
          detection(4),
          detection(5),
      });

  EXPECT_EQ(selected_ids(selection),
            (std::vector<std::uint32_t>{4U, 2U}));
  EXPECT_EQ(selection.reserved_slots, 2U);
  ASSERT_EQ(selection.tracks.size(), 2U);
  EXPECT_EQ(selection.tracks[0].slot, 0U);
  EXPECT_EQ(selection.tracks[1].slot, 1U);
  EXPECT_TRUE(selection.tracks[0].fresh);
  EXPECT_TRUE(selection.tracks[1].fresh);
}

TEST(StableUiTargetSelector,
     ReplacesOnlyAfterMinimumIncumbencyAndConsecutiveMarginWins) {
  StableUiTargetSelector selector(StableUiTargetSelectorConfig{
      1U, 0.30, 5U, 2U, 0.30, 2U});
  const auto incumbent = track(1U);
  const auto challenger =
      track(2U, true, TrackLifecycle::kConfirmed, 20U, 20U, 20U, 20U, 0U,
            0.1);
  ASSERT_EQ(selector.select(1U, 0.00, {incumbent},
                            {detection(1, 2.0, 1.0)})
                .tracks.front()
                .estimate.id,
            1U);

  for (const double stamp : {0.05, 0.10, 0.15, 0.20}) {
    const auto selection =
        selector.select(1U, stamp, {incumbent, challenger},
                        {detection(1, 2.0, 1.0), detection(2)});
    ASSERT_EQ(selection.tracks.size(), 1U);
    EXPECT_EQ(selection.tracks.front().estimate.id, 1U);
    EXPECT_EQ(selection.replacements, 0U);
  }

  const auto replaced =
      selector.select(1U, 0.25, {incumbent, challenger},
                      {detection(1, 2.0, 1.0), detection(2)});
  ASSERT_EQ(replaced.tracks.size(), 1U);
  EXPECT_EQ(replaced.tracks.front().estimate.id, 2U);
  EXPECT_EQ(replaced.replacements, 1U);
}

TEST(StableUiTargetSelector,
     CoastsWithCachedBodyWithoutExtendingLastSeenSensorTime) {
  StableUiTargetSelector selector(StableUiTargetSelectorConfig{
      1U, 0.30, 5U, 2U, 0.30, 2U});
  auto selection =
      selector.select(3U, 5.0, {track(7U)}, {detection(7, 20.0, 0.0, 0.45)});
  ASSERT_EQ(selection.tracks.size(), 1U);
  EXPECT_NEAR(selection.tracks.front().body.yaw_in_map_rad, 0.45, 1.0e-12);

  auto coasting = track(7U, false, TrackLifecycle::kConfirmed, 6U, 7U, 6U,
                        7U, 1U);
  coasting.x = 70.0;
  selection = selector.select(3U, 5.20, {coasting}, {});
  ASSERT_EQ(selection.tracks.size(), 1U);
  EXPECT_FALSE(selection.tracks.front().fresh);
  EXPECT_DOUBLE_EQ(selection.tracks.front().estimate.x, 70.0);
  EXPECT_NEAR(selection.tracks.front().body.yaw_in_map_rad, 0.45, 1.0e-12);

  selection = selector.select(3U, 5.29, {coasting}, {});
  ASSERT_EQ(selection.tracks.size(), 1U);
  selection = selector.select(3U, 5.31, {coasting}, {});
  EXPECT_TRUE(selection.tracks.empty());
  EXPECT_EQ(selection.reserved_slots, 0U);
}

TEST(StableUiTargetSelector, ReleasesDisappearedOrOverMissedTracksImmediately) {
  StableUiTargetSelector selector(StableUiTargetSelectorConfig{
      1U, 0.30, 5U, 2U, 0.30, 2U});
  ASSERT_EQ(selector.select(4U, 1.0, {track(1U)}, {detection(1)})
                .tracks.size(),
            1U);
  auto selection =
      selector.select(4U, 1.05, {track(2U)}, {detection(2)});
  ASSERT_EQ(selection.tracks.size(), 1U);
  EXPECT_EQ(selection.tracks.front().estimate.id, 2U);

  auto missed = track(2U, false, TrackLifecycle::kConfirmed, 6U, 9U, 6U, 9U,
                      3U);
  selection = selector.select(4U, 1.10, {missed, track(3U)},
                              {detection(3)});
  ASSERT_EQ(selection.tracks.size(), 1U);
  EXPECT_EQ(selection.tracks.front().estimate.id, 3U);
}

TEST(StableUiTargetSelector, EpochChangeClearsSlotsAndAllowsBackwardStamp) {
  StableUiTargetSelector selector(StableUiTargetSelectorConfig{
      1U, 0.30, 5U, 2U, 0.30, 2U});
  ASSERT_EQ(selector.select(8U, 100.0, {track(9U)}, {detection(9)})
                .tracks.size(),
            1U);
  EXPECT_THROW(selector.select(8U, 99.0, {track(9U)}, {detection(9)}),
               std::invalid_argument);

  const auto selection =
      selector.select(9U, 1.0, {track(2U)}, {detection(2)});
  ASSERT_EQ(selection.tracks.size(), 1U);
  EXPECT_EQ(selection.tracks.front().estimate.id, 2U);
}

TEST(StableUiTargetSelector, RejectsInvalidConfigurationAndMetadata) {
  EXPECT_THROW(
      StableUiTargetSelector(StableUiTargetSelectorConfig{
          0U, 0.30, 5U, 2U, 0.30, 2U}),
      std::invalid_argument);
  EXPECT_THROW(
      StableUiTargetSelector(StableUiTargetSelectorConfig{
          3U, 0.30, 5U, 2U, 0.30, 2U}),
      std::invalid_argument);
  EXPECT_THROW(StableUiTargetSelector(StableUiTargetSelectorConfig{
                   2U, std::numeric_limits<double>::infinity(), 5U, 2U, 0.30,
                   2U}),
               std::invalid_argument);

  StableUiTargetSelector selector;
  auto invalid = track(1U);
  invalid.x = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(selector.select(1U, 1.0, {invalid}, {detection(1)}),
               std::invalid_argument);
  auto invalid_detection = detection(1);
  invalid_detection.width_m = 0.0;
  EXPECT_THROW(selector.select(1U, 1.0, {track(1U)}, {invalid_detection}),
               std::invalid_argument);
}

} // namespace
} // namespace lidar_detection
