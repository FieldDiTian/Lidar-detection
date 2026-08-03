#include "lidar_detection/cvtr_tracker.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lidar_detection {
namespace {

constexpr double kPi = 3.14159265358979323846;

CvtrMeasurement measurement(double x, double y,
                            std::int32_t source_index = 0,
                            std::uint32_t point_count = 20U,
                            double time_offset_s = 0.0,
                            double observed_length_m = 0.0,
                            double observed_width_m = 0.0) {
  CvtrMeasurement value;
  value.x = x;
  value.y = y;
  value.source_index = source_index;
  value.point_count = point_count;
  value.observed_length_m = observed_length_m;
  value.observed_width_m = observed_width_m;
  value.time_offset_s = time_offset_s;
  return value;
}

double angle_error(double first, double second) {
  return std::abs(std::remainder(first - second, 2.0 * kPi));
}

TEST(CvtrTrackerTest, DefaultsMatchPaperTableAndConservativeLibraryGate) {
  const CvtrTracker tracker;
  const auto &config = tracker.config();
  EXPECT_EQ(config.process_noise_diagonal,
            (std::array<double, 5U>{0.005, 0.005, 0.5, 0.005,
                                    0.0005}));
  EXPECT_EQ(config.measurement_noise_diagonal,
            (std::array<double, 2U>{5.0, 5.0}));
  EXPECT_TRUE(config.point_count_measurement_noise_enabled);
  EXPECT_EQ(config.point_count_reference_count, 20U);
  EXPECT_DOUBLE_EQ(config.point_count_minimum_noise_scale, 0.2);
  EXPECT_DOUBLE_EQ(config.point_count_maximum_noise_scale, 4.0);
  EXPECT_EQ(config.management_window, 20U);
  EXPECT_EQ(config.confirmation_hits, 6U);
  EXPECT_EQ(config.elimination_hits, 5U);
  EXPECT_DOUBLE_EQ(config.process_noise_reference_period_s, 0.05);
  EXPECT_NEAR(config.mahalanobis_gate_squared, 9.210340371976184,
              1.0e-15);
  EXPECT_FALSE(config.gaussian_likelihood_association_cost_enabled);
  EXPECT_DOUBLE_EQ(
      config.association_covariance_log_determinant_weight, 1.0);
  EXPECT_DOUBLE_EQ(config.association_miss_cost_per_iteration, 0.05);
  EXPECT_FALSE(config.canonical_reportability_enabled);
  EXPECT_EQ(config.canonical_reportability_history_frames, 12U);
  EXPECT_EQ(config.canonical_reportability_motion_minimum_point_count, 3U);
  EXPECT_EQ(config.canonical_reportability_motion_minimum_samples, 8U);
  EXPECT_DOUBLE_EQ(config.canonical_reportability_motion_minimum_span_s, 0.5);
  EXPECT_DOUBLE_EQ(config.canonical_reportability_motion_maximum_sample_gap_s,
                   0.2);
  EXPECT_DOUBLE_EQ(config.canonical_reportability_motion_minimum_speed_mps,
                   2.0);
  EXPECT_DOUBLE_EQ(
      config.canonical_reportability_motion_maximum_model_residual_m, 1.25);
  EXPECT_EQ(config.canonical_reportability_motion_required_consecutive_fits,
            2U);
  EXPECT_TRUE(config.canonical_reportability_strong_geometry_enabled);
  EXPECT_EQ(config.canonical_reportability_strong_geometry_required_hits, 8U);
  EXPECT_EQ(
      config.canonical_reportability_strong_geometry_minimum_point_count, 20U);
  EXPECT_DOUBLE_EQ(
      config
          .canonical_reportability_strong_geometry_minimum_observed_area_m2,
      1.5);
  EXPECT_DOUBLE_EQ(
      config.canonical_reportability_strong_geometry_minimum_observed_span_m,
      2.0);
  EXPECT_EQ(config.canonical_reportability_maximum_coasting_misses, 20U);
  EXPECT_FALSE(config.canonical_reportability_mature_coasting_enabled);
  EXPECT_EQ(config.canonical_reportability_mature_minimum_total_hits, 20U);
  EXPECT_EQ(
      config.canonical_reportability_mature_maximum_coasting_misses, 20U);
  EXPECT_FALSE(config.canonical_conflict_suppression_enabled);
  EXPECT_DOUBLE_EQ(config.canonical_conflict_maximum_center_distance_m, 2.25);
  EXPECT_DOUBLE_EQ(
      config.canonical_conflict_maximum_lateral_separation_m, 1.8);
  EXPECT_DOUBLE_EQ(config.canonical_conflict_minimum_speed_mps, 2.0);
  EXPECT_DOUBLE_EQ(config.canonical_conflict_maximum_speed_difference_mps,
                   3.0);
  EXPECT_DOUBLE_EQ(config.canonical_conflict_maximum_course_difference_rad,
                   0.2617993877991494);
  EXPECT_EQ(
      config.canonical_conflict_minimum_age_difference_iterations, 5U);
  EXPECT_EQ(config.bootstrap_minimum_samples, 5U);
  EXPECT_EQ(config.bootstrap_maximum_samples, 64U);
  EXPECT_DOUBLE_EQ(config.bootstrap_minimum_span_s, 0.30);
  EXPECT_DOUBLE_EQ(config.bootstrap_maximum_sample_age_s, 0.50);
  EXPECT_DOUBLE_EQ(config.bootstrap_maximum_sample_gap_s, 0.20);
  EXPECT_DOUBLE_EQ(config.bootstrap_maximum_model_residual_m, 0.0);
  EXPECT_NEAR(config.bootstrap_maximum_speed_mps,
              310.0 / 3.6, 1.0e-12);
  EXPECT_FALSE(config.provisional_association_enabled);
  EXPECT_EQ(config.provisional_association_minimum_samples, 3U);
  EXPECT_DOUBLE_EQ(config.provisional_association_minimum_span_s, 0.20);
  EXPECT_DOUBLE_EQ(config.provisional_association_maximum_sample_gap_s, 0.20);
  EXPECT_DOUBLE_EQ(config.provisional_association_minimum_speed_mps, 2.0);
  EXPECT_DOUBLE_EQ(
      config.provisional_association_maximum_model_residual_m, 2.0);
  EXPECT_EQ(config.provisional_association_required_consecutive_fits, 2U);
  EXPECT_EQ(
      config.provisional_association_strong_geometry_minimum_point_count,
      20U);
  EXPECT_DOUBLE_EQ(
      config
          .provisional_association_strong_geometry_minimum_observed_area_m2,
      1.5);
  EXPECT_DOUBLE_EQ(
      config
          .provisional_association_strong_geometry_minimum_observed_span_m,
      2.0);
}

TEST(CvtrTrackerTest, RejectsInvalidConfigurationAndMeasurements) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 5U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.measurement_noise_diagonal[0] = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.point_count_reference_count = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.point_count_minimum_noise_scale = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.point_count_minimum_noise_scale = 4.1;
  config.point_count_maximum_noise_scale = 4.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.association_covariance_log_determinant_weight = -0.1;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.association_miss_cost_per_iteration =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.initial_speed_mps = -1.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_minimum_samples = 4U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_samples = 4U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_sample_age_s = 0.2;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_sample_gap_s = 0.6;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_model_residual_m = -0.1;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_model_residual_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_model_residual_m =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.bootstrap_maximum_speed_mps = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_minimum_samples = 2U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_minimum_samples = 5U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_minimum_span_s = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_maximum_sample_gap_s = 0.21;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_minimum_speed_mps =
      config.bootstrap_maximum_speed_mps + 1.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_maximum_model_residual_m = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_maximum_model_residual_m = 1.0;
  config.provisional_association_maximum_model_residual_m = 1.01;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_required_consecutive_fits = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_strong_geometry_minimum_point_count = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_strong_geometry_minimum_observed_area_m2 =
      0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.provisional_association_strong_geometry_minimum_observed_span_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_history_frames = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_motion_minimum_samples = 13U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config
      .canonical_reportability_motion_maximum_sample_gap_s = 0.6;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_motion_minimum_speed_mps = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_motion_maximum_model_residual_m = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_maximum_coasting_misses = 21U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_mature_coasting_enabled = true;
  config.canonical_reportability_mature_minimum_total_hits = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_mature_coasting_enabled = true;
  config.canonical_reportability_mature_maximum_coasting_misses = 21U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_maximum_coasting_misses = 2U;
  config.canonical_reportability_mature_coasting_enabled = true;
  config.canonical_reportability_mature_maximum_coasting_misses = 1U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_strong_geometry_required_hits = 13U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_strong_geometry_minimum_observed_area_m2 = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_reportability_strong_geometry_minimum_observed_span_m = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_conflict_maximum_center_distance_m = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_conflict_maximum_lateral_separation_m = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_conflict_minimum_speed_mps = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_conflict_maximum_speed_difference_mps = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_conflict_maximum_course_difference_rad = 0.0;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);
  config = CvtrTrackerConfig{};
  config.canonical_conflict_minimum_age_difference_iterations = 0U;
  EXPECT_THROW((void)CvtrTracker{config}, std::invalid_argument);

  CvtrTracker tracker;
  auto invalid = measurement(0.0, 0.0);
  invalid.x = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(tracker.step(1.0, {invalid}), std::invalid_argument);
  invalid = measurement(0.0, 0.0);
  invalid.y = std::numeric_limits<double>::infinity();
  EXPECT_THROW(tracker.step(1.0, {invalid}), std::invalid_argument);
  invalid = measurement(0.0, 0.0);
  invalid.time_offset_s =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(tracker.step(1.0, {invalid}), std::invalid_argument);
  invalid = measurement(0.0, 0.0);
  invalid.observed_length_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW(tracker.step(1.0, {invalid}), std::invalid_argument);
  invalid = measurement(0.0, 0.0);
  invalid.observed_width_m = -0.1;
  EXPECT_THROW(tracker.step(1.0, {invalid}), std::invalid_argument);
}

TEST(CvtrTrackerTest, MeasurementTimesAreCausalWithOneNanosecondTolerance) {
  CvtrTracker future;
  const double just_future =
      std::nextafter(1.0e-9,
                     std::numeric_limits<double>::infinity());
  EXPECT_THROW(
      future.step(1.0, {measurement(0.0, 0.0, 0, 20U,
                                    just_future)}),
      std::invalid_argument);
  EXPECT_EQ(future.track_count(), 0U);
  EXPECT_FALSE(future.stamp_s().has_value());

  // A sub-tolerance positive offset is a floating-point boundary artifact:
  // it is clamped to the frame rather than advancing filter time.
  const auto clamped_future =
      future.step(1.0, {measurement(0.0, 0.0, 0, 20U,
                                    0.5e-9)});
  EXPECT_EQ(clamped_future.created_tracks, 1U);
  ASSERT_EQ(future.estimates().size(), 1U);
  EXPECT_DOUBLE_EQ(future.estimates()[0].stamp_s, 1.0);

  CvtrTracker past;
  past.step(1.0, {measurement(0.0, 0.0)});
  const auto clamped_past =
      past.step(1.1, {measurement(0.0, 0.0, 0, 20U,
                                  -0.1000000005)});
  EXPECT_EQ(clamped_past.associations, 1U);
  EXPECT_DOUBLE_EQ(past.estimates()[0].stamp_s, 1.1);

  CvtrTracker too_old;
  too_old.step(1.0, {measurement(0.0, 0.0)});
  EXPECT_THROW(
      too_old.step(1.1, {measurement(0.0, 0.0, 0, 20U,
                                     -0.100000002)}),
      std::invalid_argument);
  ASSERT_EQ(too_old.estimates().size(), 1U);
  EXPECT_DOUBLE_EQ(too_old.estimates()[0].stamp_s, 1.0);

  CvtrTracker overflow;
  EXPECT_THROW(
      overflow.step(-std::numeric_limits<double>::max(),
                    {measurement(0.0, 0.0, 0, 20U,
                                 -std::numeric_limits<double>::max())}),
      std::invalid_argument);
}

TEST(CvtrTrackerTest,
     EpochTimestampAcceptsMeasurementExactlyAtPreviousFrame) {
  // Regression for epoch-scale double cancellation. The FLOAT32 wire offset
  // rounds once to exactly -106216840 ns, so this measurement is exactly at
  // the previous filter state and must not be rejected as stale.
  constexpr std::int64_t kPreviousStampNs = 1785083901047620282LL;
  constexpr std::int64_t kFrameDtNs = 106216840LL;
  constexpr float kWireOffsetS = -0.106216840F;
  ASSERT_EQ(
      std::llround(static_cast<double>(kWireOffsetS) * 1.0e9),
      -kFrameDtNs);

  CvtrTracker tracker;
  tracker.step_nanoseconds(kPreviousStampNs,
                           {measurement(0.0, 0.0)});
  const auto result = tracker.step_nanoseconds(
      kPreviousStampNs + kFrameDtNs,
      {measurement(0.0, 0.0, 0, 20U,
                   static_cast<double>(kWireOffsetS))});

  EXPECT_EQ(result.associations, 1U);
  EXPECT_EQ(result.created_tracks, 0U);
  ASSERT_EQ(tracker.stamp_nanoseconds(),
            kPreviousStampNs + kFrameDtNs);
  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_EQ(tracks[0].stamp_ns, kPreviousStampNs + kFrameDtNs);

  constexpr std::int64_t kPredictionDtNs = 50000000LL;
  const auto predictions = tracker.predicted_estimates_nanoseconds(
      kPreviousStampNs + kFrameDtNs + kPredictionDtNs);
  ASSERT_EQ(predictions.size(), 1U);
  EXPECT_EQ(predictions[0].stamp_ns,
            kPreviousStampNs + kFrameDtNs + kPredictionDtNs);
  EXPECT_EQ(tracker.stamp_nanoseconds(),
            kPreviousStampNs + kFrameDtNs);
}

TEST(CvtrTrackerTest, DelayedConstantVelocityMeasurementsReduceFrameError) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 3U;
  config.elimination_hits = 2U;
  config.mahalanobis_gate_squared = 100.0;
  config.measurement_noise_diagonal = {0.05, 0.05};
  config.point_count_measurement_noise_enabled = false;
  CvtrTracker synchronous(config);
  CvtrTracker acquisition_timed(config);

  constexpr double kSpeedMps = 10.0;
  constexpr double kFramePeriodS = 0.1;
  constexpr double kAcquisitionDelayS = 0.08;
  double frame_stamp_s = 0.0;
  for (std::size_t index = 0U; index < 100U; ++index) {
    frame_stamp_s =
        0.1 + kFramePeriodS * static_cast<double>(index);
    const double acquisition_stamp_s =
        frame_stamp_s - kAcquisitionDelayS;
    const double observed_x = kSpeedMps * acquisition_stamp_s;
    synchronous.step(
        frame_stamp_s, {measurement(observed_x, 0.0)});
    acquisition_timed.step(
        frame_stamp_s,
        {measurement(observed_x, 0.0, 0, 20U,
                     -kAcquisitionDelayS)});
  }

  const auto synchronous_tracks = synchronous.estimates(true);
  const auto timed_tracks = acquisition_timed.estimates(true);
  ASSERT_EQ(synchronous_tracks.size(), 1U);
  ASSERT_EQ(timed_tracks.size(), 1U);
  const double truth_x = kSpeedMps * frame_stamp_s;
  const double synchronous_error =
      std::abs(synchronous_tracks[0].x - truth_x);
  const double timed_error =
      std::abs(timed_tracks[0].x - truth_x);
  EXPECT_LT(timed_error, 0.25);
  EXPECT_LT(timed_error, 0.4 * synchronous_error);
  EXPECT_NEAR(timed_tracks[0].speed_mps, kSpeedMps, 0.5);
  EXPECT_DOUBLE_EQ(timed_tracks[0].stamp_s, frame_stamp_s);
}

TEST(CvtrTrackerTest,
     EpochNanosecondDelayedConstantVelocityReducesFrameError) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 3U;
  config.elimination_hits = 2U;
  config.mahalanobis_gate_squared = 100.0;
  config.measurement_noise_diagonal = {0.05, 0.05};
  config.point_count_measurement_noise_enabled = false;
  CvtrTracker synchronous(config);
  CvtrTracker acquisition_timed(config);

  constexpr std::int64_t kEpochNs = 1785083901000000000LL;
  constexpr std::int64_t kFramePeriodNs = 100000000LL;
  constexpr float kWireOffsetS = -0.08F;
  const auto offset_ns = static_cast<std::int64_t>(
      std::llround(static_cast<double>(kWireOffsetS) * 1.0e9));
  constexpr double kSpeedMps = 10.0;
  std::int64_t frame_stamp_ns = kEpochNs;
  for (std::size_t index = 0U; index < 100U; ++index) {
    const auto frame_elapsed_ns =
        static_cast<std::int64_t>(index + 1U) * kFramePeriodNs;
    frame_stamp_ns = kEpochNs + frame_elapsed_ns;
    const double acquisition_elapsed_s =
        static_cast<double>(frame_elapsed_ns + offset_ns) / 1.0e9;
    const double observed_x = kSpeedMps * acquisition_elapsed_s;
    synchronous.step_nanoseconds(
        frame_stamp_ns, {measurement(observed_x, 0.0)});
    acquisition_timed.step_nanoseconds(
        frame_stamp_ns,
        {measurement(observed_x, 0.0, 0, 20U,
                     static_cast<double>(kWireOffsetS))});
  }

  const auto synchronous_tracks = synchronous.estimates(true);
  const auto timed_tracks = acquisition_timed.estimates(true);
  ASSERT_EQ(synchronous_tracks.size(), 1U);
  ASSERT_EQ(timed_tracks.size(), 1U);
  const double truth_x =
      kSpeedMps *
      (static_cast<double>(frame_stamp_ns - kEpochNs) / 1.0e9);
  const double synchronous_error =
      std::abs(synchronous_tracks[0].x - truth_x);
  const double timed_error =
      std::abs(timed_tracks[0].x - truth_x);
  EXPECT_LT(timed_error, 0.25);
  EXPECT_LT(timed_error, 0.4 * synchronous_error);
  EXPECT_NEAR(timed_tracks[0].speed_mps, kSpeedMps, 0.5);
  EXPECT_EQ(timed_tracks[0].stamp_ns, frame_stamp_ns);
  EXPECT_EQ(acquisition_timed.stamp_nanoseconds(), frame_stamp_ns);
}

TEST(CvtrTrackerTest,
     MixedMeasurementTimesPreserveMultiTrackAssignmentAndLifecycle) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 3U;
  config.elimination_hits = 2U;
  config.mahalanobis_gate_squared = 100.0;
  config.measurement_noise_diagonal = {0.1, 0.1};
  config.point_count_measurement_noise_enabled = false;
  CvtrTracker tracker(config);

  constexpr double kFirstSpeedMps = 5.0;
  constexpr double kSecondSpeedMps = 8.0;
  constexpr double kFirstDelayS = 0.02;
  constexpr double kSecondDelayS = 0.08;
  double frame_stamp_s = 0.0;
  for (std::size_t index = 0U; index < 12U; ++index) {
    frame_stamp_s = 0.1 * static_cast<double>(index + 1U);
    const auto first = measurement(
        kFirstSpeedMps * (frame_stamp_s - kFirstDelayS), 0.0,
        static_cast<std::int32_t>(1000U + index), 20U,
        -kFirstDelayS);
    const auto second = measurement(
        kSecondSpeedMps * (frame_stamp_s - kSecondDelayS), 20.0,
        static_cast<std::int32_t>(2000U + index), 20U,
        -kSecondDelayS);
    const auto result =
        (index % 2U) == 0U
            ? tracker.step(frame_stamp_s, {first, second})
            : tracker.step(frame_stamp_s, {second, first});
    if (index > 0U) {
      EXPECT_EQ(result.associations, 2U);
      EXPECT_EQ(result.created_tracks, 0U);
    }
  }

  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 2U);
  const auto first =
      std::find_if(tracks.begin(), tracks.end(),
                   [](const CvtrTrackEstimate &track) {
                     return track.y < 10.0;
                   });
  const auto second =
      std::find_if(tracks.begin(), tracks.end(),
                   [](const CvtrTrackEstimate &track) {
                     return track.y > 10.0;
                   });
  ASSERT_NE(first, tracks.end());
  ASSERT_NE(second, tracks.end());
  EXPECT_EQ(first->total_hits, 12U);
  EXPECT_EQ(second->total_hits, 12U);
  EXPECT_EQ(first->source_index, 1011);
  EXPECT_EQ(second->source_index, 2011);
  EXPECT_TRUE(first->associated_this_iteration);
  EXPECT_TRUE(second->associated_this_iteration);
  EXPECT_DOUBLE_EQ(first->stamp_s, frame_stamp_s);
  EXPECT_DOUBLE_EQ(second->stamp_s, frame_stamp_s);
  EXPECT_NEAR(first->x, kFirstSpeedMps * frame_stamp_s, 0.5);
  EXPECT_NEAR(second->x, kSecondSpeedMps * frame_stamp_s, 0.5);
  EXPECT_NEAR(first->speed_mps, kFirstSpeedMps, 0.75);
  EXPECT_NEAR(second->speed_mps, kSecondSpeedMps, 0.75);
}

TEST(CvtrTrackerTest, DelayedBirthIsPredictedToTheCommonFrameStamp) {
  auto config = CvtrTrackerConfig{};
  config.initial_speed_mps = 10.0;
  config.initial_course_rad = 0.0;
  CvtrTracker tracker(config);

  const auto result =
      tracker.step(1.0, {measurement(4.0, -2.0, 7, 20U, -0.05)});
  EXPECT_EQ(result.created_tracks, 1U);
  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_DOUBLE_EQ(tracks[0].stamp_s, 1.0);
  EXPECT_NEAR(tracks[0].x, 4.5, 1.0e-12);
  EXPECT_NEAR(tracks[0].y, -2.0, 1.0e-12);
  EXPECT_EQ(tracks[0].source_index, 7);
  EXPECT_EQ(tracks[0].age_iterations, 1U);
}

TEST(CvtrTrackerTest,
     RobustBootstrapUsesFivePositionsInAnArbitraryDirection) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  CvtrTracker tracker(config);
  tracker.step(1.0, {measurement(10.0, 5.0, 7)});
  auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_NEAR(tracks[0].course_rad, config.initial_course_rad, 1.0e-12);
  EXPECT_EQ(tracks[0].source_index, 7);

  tracker.step(1.1, {measurement(9.4, 5.8, 8)});
  tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);

  tracker.step(1.2, {measurement(8.8, 6.6, 9)});
  tracker.step(1.3, {measurement(8.2, 7.4, 10)});
  tracker.step(1.4, {measurement(7.6, 8.2, 11)});
  tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_NEAR(tracks[0].course_rad, std::atan2(8.0, -6.0),
              1.0e-12);
  EXPECT_NEAR(tracks[0].speed_mps, 10.0, 1.0e-10);
  EXPECT_EQ(tracks[0].source_index, 11);
}

TEST(CvtrTrackerTest, BadSecondPointCannotHardInitializeVelocity) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);

  tracker.step(0.0, {measurement(0.0, 0.0)});
  tracker.step(0.05, {measurement(8.0, 0.0)});
  auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);
  EXPECT_LT(tracks[0].speed_mps,
            config.bootstrap_maximum_speed_mps);

  for (std::size_t index = 1U; index <= 8U; ++index) {
    const double stamp = 0.1 * static_cast<double>(index);
    tracker.step(stamp, {measurement(10.0 * stamp, 0.0)});
  }
  tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_NEAR(tracks[0].speed_mps, 10.0, 1.0);
  EXPECT_LT(angle_error(tracks[0].course_rad, 0.0), 0.1);
}

TEST(CvtrTrackerTest, StationaryPositionNoiseInitializesWithoutFakeFastMotion) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);
  const std::array<double, 6U> x_offsets{
      0.05, -0.05, 0.04, -0.04, 0.02, -0.02};
  const std::array<double, 6U> y_offsets{
      -0.03, 0.03, -0.02, 0.02, -0.01, 0.01};
  for (std::size_t index = 0U; index < x_offsets.size(); ++index) {
    tracker.step(
        0.1 * static_cast<double>(index),
        {measurement(10.0 + x_offsets[index],
                     -3.0 + y_offsets[index])});
  }

  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_LT(tracks[0].speed_mps, 0.5);
  EXPECT_NEAR(tracks[0].x, 10.0, 0.15);
  EXPECT_NEAR(tracks[0].y, -3.0, 0.15);
}

TEST(CvtrTrackerTest, SubMillisecondSamplesCannotSatisfyBootstrapSpan) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  CvtrTracker tracker(config);
  for (std::size_t index = 0U; index < 12U; ++index) {
    const double stamp = 1.0e-4 * static_cast<double>(index);
    tracker.step(stamp, {measurement(0.02 * index, 0.0)});
  }

  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest, LongMissedGapRestartsTheRecentBootstrapWindow) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);
  for (std::size_t index = 0U; index < 4U; ++index) {
    tracker.step(0.1 * static_cast<double>(index),
                 {measurement(2.0, -1.0)});
  }
  tracker.step(0.4, {});
  tracker.step(0.5, {});
  tracker.step(0.6, {});

  for (std::size_t index = 0U; index < 4U; ++index) {
    tracker.step(0.7 + 0.1 * static_cast<double>(index),
                 {measurement(2.0, -1.0)});
  }
  auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);

  tracker.step(1.1, {measurement(2.0, -1.0)});
  tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kConfirmed);
}

TEST(CvtrTrackerTest, ResidualOutlierMustAgeOutBeforeInitialization) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);
  for (std::size_t index = 0U; index <= 7U; ++index) {
    const double stamp = 0.1 * static_cast<double>(index);
    const double y = index == 2U ? 8.0 : 0.0;
    tracker.step(stamp, {measurement(5.0 * stamp, y)});
  }

  auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);

  tracker.step(0.8, {measurement(4.0, 0.0)});
  tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_NEAR(tracks[0].speed_mps, 5.0, 0.5);
}

TEST(CvtrTrackerTest,
     ProjectBootstrapResidualCapRejectsNisFeasibleHoppingUntilClean) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  config.bootstrap_maximum_model_residual_m = 1.0;
  CvtrTracker tracker(config);

  const std::array<double, 5U> contaminated_y{
      0.0, 0.0, 2.0, 0.0, 0.0};
  for (std::size_t index = 0U; index < contaminated_y.size(); ++index) {
    const double stamp = 0.1 * static_cast<double>(index);
    tracker.step(stamp, {measurement(5.0 * stamp,
                                     contaminated_y[index])});
  }
  auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);

  for (std::size_t index = 5U; index <= 8U; ++index) {
    const double stamp = 0.1 * static_cast<double>(index);
    tracker.step(stamp, {measurement(5.0 * stamp, 0.0)});
  }
  tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_NEAR(tracks[0].speed_mps, 5.0, 0.5);
}

TEST(CvtrTrackerTest, ProjectBootstrapResidualCapHasInclusiveBoundary) {
  const auto run = [](double cap_m) {
    auto config = CvtrTrackerConfig{};
    config.confirmation_hits = 5U;
    config.elimination_hits = 2U;
    config.bootstrap_maximum_model_residual_m = cap_m;
    CvtrTracker tracker(config);
    const std::array<double, 5U> y{0.0, 0.0, 2.0, 0.0, 0.0};
    for (std::size_t index = 0U; index < y.size(); ++index) {
      const double stamp = 0.1 * static_cast<double>(index);
      tracker.step(stamp, {measurement(5.0 * stamp, y[index])});
    }
    return tracker.estimates().front().kinematics_initialized;
  };

  EXPECT_TRUE(run(2.0));
  EXPECT_FALSE(run(std::nextafter(2.0, 0.0)));
}

TEST(CvtrTrackerTest, PublishedAv21SpeedEnvelopeRejectsImpossibleBirth) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  config.mahalanobis_gate_squared = 100.0;
  CvtrTracker tracker(config);
  for (std::size_t index = 0U; index <= 40U; ++index) {
    const double stamp = 0.01 * static_cast<double>(index);
    tracker.step(stamp, {measurement(100.0 * stamp, 0.0)});
  }

  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationNeedsTwoStrongFitsAndNeverPublishesVelocity) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 0.5;
  config.bootstrap_maximum_sample_age_s = 0.6;
  config.mahalanobis_gate_squared = 2.0;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 4U; ++frame) {
    const auto result = tracker.step(
        0.1 * static_cast<double>(frame),
        {measurement(0.0, 1.5 * static_cast<double>(frame), 0, 30U, 0.0,
                     4.0, 2.0)});
    EXPECT_EQ(result.provisional_association_tracks, 0U);
    EXPECT_EQ(result.provisional_association_pairs, 0U);
  }

  auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].kinematics_initialized);
  EXPECT_DOUBLE_EQ(internal[0].speed_mps, config.initial_speed_mps);
  EXPECT_TRUE(internal[0].provisional_association_active);
  EXPECT_EQ(internal[0].provisional_association_consecutive_fits, 2U);

  const auto assisted = tracker.step(
      0.4, {measurement(0.0, 6.0, 0, 30U, 0.0, 4.0, 2.0)});
  EXPECT_EQ(assisted.provisional_association_tracks, 1U);
  EXPECT_EQ(assisted.provisional_association_pairs, 1U);
  EXPECT_EQ(assisted.provisional_associations, 1U);
  EXPECT_EQ(assisted.associations, 1U);
  EXPECT_EQ(assisted.created_tracks, 0U);
  internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].kinematics_initialized);
  EXPECT_DOUBLE_EQ(internal[0].speed_mps, config.initial_speed_mps);
  EXPECT_GT(internal[0].innovation_squared,
            config.mahalanobis_gate_squared);
  EXPECT_FALSE(internal[0].provisional_association_active);
  EXPECT_EQ(internal[0].provisional_association_consecutive_fits, 0U);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationCountsOnlyDistinctTimestampFits) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 1.0;
  config.bootstrap_maximum_sample_age_s = 1.1;
  config.mahalanobis_gate_squared = 100.0;
  CvtrTracker tracker(config);

  tracker.step(0.0, {measurement(0.0, 0.0, 0, 30U, 0.0, 4.0, 2.0)});
  tracker.step(0.1, {measurement(0.0, 1.0, 0, 30U, 0.0, 4.0, 2.0)});
  tracker.step(0.2, {measurement(0.0, 2.0, 0, 30U, 0.0, 4.0, 2.0)});
  auto track = tracker.estimates(false).front();
  EXPECT_FALSE(track.provisional_association_active);
  EXPECT_EQ(track.provisional_association_consecutive_fits, 1U);

  tracker.step(0.2, {measurement(0.0, 2.0, 0, 30U, 0.0, 4.0, 2.0)});
  track = tracker.estimates(false).front();
  EXPECT_FALSE(track.provisional_association_active);
  EXPECT_EQ(track.provisional_association_consecutive_fits, 1U);

  tracker.step(0.3, {measurement(0.0, 3.0, 0, 30U, 0.0, 4.0, 2.0)});
  track = tracker.estimates(false).front();
  EXPECT_TRUE(track.provisional_association_active);
  EXPECT_EQ(track.provisional_association_consecutive_fits, 2U);
}

TEST(CvtrTrackerTest,
     ProvisionalGeometryThresholdsAreIndependentOfCanonicalReportability) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 0.5;
  config.bootstrap_maximum_sample_age_s = 0.6;
  config.mahalanobis_gate_squared = 2.0;
  config.canonical_reportability_enabled = false;
  config.canonical_reportability_strong_geometry_minimum_point_count = 1000U;
  config.canonical_reportability_strong_geometry_minimum_observed_area_m2 =
      1000.0;
  config.canonical_reportability_strong_geometry_minimum_observed_span_m =
      1000.0;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 4U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(0.0, 1.5 * static_cast<double>(frame), 0, 30U,
                              0.0, 4.0, 2.0)});
  }

  const auto tracks = tracker.estimates(false);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].provisional_association_active);
  EXPECT_EQ(tracks[0].provisional_association_consecutive_fits, 2U);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationCandidateResidualCapHasInclusiveBoundary) {
  const auto run = [](double candidate_residual_m) {
    auto config = CvtrTrackerConfig{};
    config.provisional_association_enabled = true;
    config.bootstrap_minimum_span_s = 0.5;
    config.bootstrap_maximum_sample_age_s = 0.6;
    config.bootstrap_maximum_model_residual_m = 2.0;
    config.provisional_association_maximum_model_residual_m = 2.0;
    config.mahalanobis_gate_squared = 2.0;
    CvtrTracker tracker(config);
    for (std::size_t frame = 0U; frame < 4U; ++frame) {
      tracker.step(0.1 * static_cast<double>(frame),
                   {measurement(0.0, 1.5 * static_cast<double>(frame), 0,
                                30U, 0.0, 4.0, 2.0)});
    }
    const auto result = tracker.step(
        0.4, {measurement(candidate_residual_m, 6.0, 0, 30U, 0.0, 4.0,
                          2.0)});
    return result;
  };

  const auto boundary = run(2.0);
  EXPECT_EQ(boundary.provisional_association_pairs, 1U);
  EXPECT_EQ(boundary.provisional_associations, 1U);
  EXPECT_EQ(boundary.created_tracks, 0U);

  const auto just_outside =
      run(std::nextafter(2.0, std::numeric_limits<double>::infinity()));
  EXPECT_EQ(just_outside.provisional_association_pairs, 0U);
  EXPECT_EQ(just_outside.provisional_associations, 0U);
  EXPECT_EQ(just_outside.created_tracks, 1U);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationRejectsStrongGeometrySplashBeyondResidualCap) {
  for (const double candidate_residual_m : {2.5, 3.0, 5.0}) {
    auto config = CvtrTrackerConfig{};
    config.provisional_association_enabled = true;
    config.bootstrap_minimum_span_s = 0.5;
    config.bootstrap_maximum_sample_age_s = 0.6;
    config.bootstrap_maximum_model_residual_m = 2.0;
    config.provisional_association_maximum_model_residual_m = 2.0;
    // All three candidates are infeasible under the official zero-speed
    // tentative mean at this 95% two-dimensional gate, while the old
    // provisional-only Mahalanobis path accepted them.
    config.mahalanobis_gate_squared = 5.991;
    CvtrTracker tracker(config);
    for (std::size_t frame = 0U; frame < 4U; ++frame) {
      tracker.step(0.1 * static_cast<double>(frame),
                   {measurement(0.0, 1.5 * static_cast<double>(frame), 0,
                                30U, 0.0, 4.0, 2.0)});
    }
    const auto result = tracker.step(
        0.4, {measurement(0.0, 6.0 + candidate_residual_m, 0, 30U, 0.0,
                          4.0, 2.0)});
    EXPECT_EQ(result.provisional_association_tracks, 0U)
        << "candidate residual " << candidate_residual_m;
    EXPECT_EQ(result.provisional_association_pairs, 0U)
        << "candidate residual " << candidate_residual_m;
    EXPECT_EQ(result.provisional_associations, 0U)
        << "candidate residual " << candidate_residual_m;
    EXPECT_EQ(result.associations, 0U)
        << "candidate residual " << candidate_residual_m;
    EXPECT_EQ(result.created_tracks, 1U)
        << "candidate residual " << candidate_residual_m;
  }
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationCannotCreateAnImmortalTentativeSink) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_maximum_model_residual_m = 2.0;
  config.provisional_association_maximum_model_residual_m = 2.0;
  config.mahalanobis_gate_squared = 5.991464547107979;
  CvtrTracker tracker(config);
  const std::array<double, 5U> rescue_history{0.0, -1.0, 1.0, 5.5, 8.0};
  std::size_t provisional_associations = 0U;
  for (std::size_t frame = 0U; frame < rescue_history.size(); ++frame) {
    const auto result = tracker.step(
        0.1 * static_cast<double>(frame),
        {measurement(0.0, rescue_history[frame], 0, 30U, 0.0, 4.0, 2.0)});
    provisional_associations += result.provisional_associations;
  }
  EXPECT_EQ(provisional_associations, 1U);
  auto tracks = tracker.estimates(false);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_EQ(tracks[0].total_hits, 5U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_FALSE(tracks[0].provisional_association_active);
  EXPECT_EQ(tracks[0].provisional_association_consecutive_fits, 0U);

  // A rescue that failed formal initialization cannot recursively arm the
  // same provisional motion on the next frame. The new inconsistent return
  // must remain unassigned and form a separate tentative birth.
  const auto next = tracker.step(
      0.5, {measurement(0.0, 10.5, 0, 30U, 0.0, 4.0, 2.0)});
  EXPECT_EQ(next.provisional_associations, 0U);
  EXPECT_EQ(next.associations, 0U);
  EXPECT_EQ(next.created_tracks, 1U);
  tracks = tracker.estimates(false);
  ASSERT_EQ(tracks.size(), 2U);
  EXPECT_EQ(tracks[0].total_hits, 5U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[1].total_hits, 1U);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationCannotUseAWeakFifthMeasurement) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 0.5;
  config.bootstrap_maximum_sample_age_s = 0.6;
  config.mahalanobis_gate_squared = 2.0;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 4U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(0.0, 1.5 * static_cast<double>(frame), 0,
                              30U, 0.0, 4.0, 2.0)});
  }
  const auto weak = tracker.step(
      0.4, {measurement(0.0, 6.0, 0, 18U, 0.0, 1.4, 0.22)});
  EXPECT_EQ(weak.provisional_association_tracks, 0U);
  EXPECT_EQ(weak.provisional_association_pairs, 0U);
  EXPECT_EQ(weak.provisional_associations, 0U);
  EXPECT_EQ(weak.associations, 0U);
  EXPECT_EQ(weak.created_tracks, 1U);
  const auto tracks = tracker.estimates(false);
  ASSERT_EQ(tracks.size(), 2U);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_FALSE(tracks[1].kinematics_initialized);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationNeverCompetesWithAnyOfficialFeasibleEdge) {
  const auto run = [](bool reverse_measurements) {
    auto config = CvtrTrackerConfig{};
    config.provisional_association_enabled = true;
    config.bootstrap_minimum_span_s = 0.5;
    config.bootstrap_maximum_sample_age_s = 0.6;
    config.mahalanobis_gate_squared = 2.0;
    CvtrTracker tracker(config);
    for (std::size_t frame = 0U; frame < 4U; ++frame) {
      tracker.step(0.1 * static_cast<double>(frame),
                   {measurement(0.0, 1.5 * static_cast<double>(frame), 0,
                                30U, 0.0, 4.0, 2.0)});
    }
    const auto official =
        measurement(0.0, 2.4634, 100, 30U, 0.0, 4.0, 2.0);
    const auto clutter =
        measurement(0.0, 6.0, 200, 30U, 0.0, 4.0, 2.0);
    const auto result = tracker.step(
        0.4,
        reverse_measurements
            ? std::vector<CvtrMeasurement>{clutter, official}
            : std::vector<CvtrMeasurement>{official, clutter});
    return std::pair{result, tracker.estimates(false)};
  };

  for (const bool reverse : {false, true}) {
    const auto [result, tracks] = run(reverse);
    EXPECT_EQ(result.provisional_association_tracks, 0U);
    EXPECT_EQ(result.provisional_associations, 0U);
    EXPECT_EQ(result.associations, 1U);
    EXPECT_EQ(result.created_tracks, 1U);
    const auto original = std::find_if(
        tracks.begin(), tracks.end(),
        [](const CvtrTrackEstimate &track) { return track.id == 1U; });
    ASSERT_NE(original, tracks.end());
    EXPECT_EQ(original->source_index, 100);
  }
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationCannotStealAnotherTracksOfficialMeasurement) {
  const auto run = [](bool reverse_birth_order) {
    auto config = CvtrTrackerConfig{};
    config.provisional_association_enabled = true;
    config.bootstrap_minimum_span_s = 1.0;
    config.bootstrap_maximum_sample_age_s = 1.1;
    config.mahalanobis_gate_squared = 2.0;
    CvtrTracker tracker(config);
    for (std::size_t frame = 0U; frame < 4U; ++frame) {
      const auto moving =
          measurement(0.0, 1.5 * static_cast<double>(frame), 10, 30U, 0.0,
                      4.0, 2.0);
      const auto stationary =
          measurement(0.0, 6.0, 20, 30U, 0.0, 4.0, 2.0);
      tracker.step(
          0.1 * static_cast<double>(frame),
          reverse_birth_order
              ? std::vector<CvtrMeasurement>{stationary, moving}
              : std::vector<CvtrMeasurement>{moving, stationary});
    }
    const auto result = tracker.step(
        0.4, {measurement(0.0, 6.0, 999, 30U, 0.0, 4.0, 2.0)});
    return std::pair{result, tracker.estimates(false)};
  };

  for (const bool reverse : {false, true}) {
    const auto [result, tracks] = run(reverse);
    EXPECT_EQ(result.provisional_associations, 0U);
    EXPECT_EQ(result.associations, 1U);
    const auto associated = std::find_if(
        tracks.begin(), tracks.end(),
        [](const CvtrTrackEstimate &track) {
          return track.source_index == 999;
        });
    ASSERT_NE(associated, tracks.end());
    EXPECT_EQ(associated->id, reverse ? 1U : 2U);
  }
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationRejectsStationaryAndWeakGeometryFragments) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 1.0;
  config.bootstrap_maximum_sample_age_s = 1.1;
  config.mahalanobis_gate_squared = 2.0;

  CvtrTracker stationary(config);
  CvtrTracker weak_fragment(config);
  for (std::size_t frame = 0U; frame < 6U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    const double jitter = frame % 2U == 0U ? 0.02 : -0.02;
    const auto stationary_result = stationary.step(
        stamp, {measurement(4.0 + jitter, -2.0, 0, 30U, 0.0, 4.0, 2.0)});
    const auto weak_result = weak_fragment.step(
        stamp,
        {measurement(15.0 * stamp, 3.0, 0, 18U, 0.0, 1.4, 0.22)});
    EXPECT_EQ(stationary_result.provisional_association_tracks, 0U);
    EXPECT_EQ(stationary_result.provisional_association_pairs, 0U);
    EXPECT_EQ(weak_result.provisional_association_tracks, 0U);
    EXPECT_EQ(weak_result.provisional_association_pairs, 0U);
  }
  const auto stationary_tracks = stationary.estimates(false);
  const auto weak_tracks = weak_fragment.estimates(false);
  ASSERT_EQ(stationary_tracks.size(), 1U);
  ASSERT_EQ(weak_tracks.size(), 1U);
  EXPECT_FALSE(stationary_tracks[0].provisional_association_active);
  EXPECT_EQ(stationary_tracks[0].provisional_association_consecutive_fits,
            0U);
  EXPECT_FALSE(weak_tracks[0].provisional_association_active);
  EXPECT_EQ(weak_tracks[0].provisional_association_consecutive_fits, 0U);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationRejectsOutliersAndImpossibleSpeed) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 1.0;
  config.bootstrap_maximum_sample_age_s = 1.1;
  config.mahalanobis_gate_squared = 1000.0;

  CvtrTracker outlier(config);
  const std::array<double, 5U> outlier_y{0.0, 2.0, 14.0, 6.0, 8.0};
  for (std::size_t frame = 0U; frame < outlier_y.size(); ++frame) {
    const auto result = outlier.step(
        0.1 * static_cast<double>(frame),
        {measurement(0.0, outlier_y[frame], 0, 30U, 0.0, 4.0, 2.0)});
    EXPECT_EQ(result.provisional_association_tracks, 0U);
  }
  const auto outlier_tracks = outlier.estimates(false);
  ASSERT_EQ(outlier_tracks.size(), 1U);
  EXPECT_FALSE(outlier_tracks[0].provisional_association_active);
  EXPECT_EQ(outlier_tracks[0].provisional_association_consecutive_fits, 0U);

  CvtrTracker impossible(config);
  for (std::size_t frame = 0U; frame < 5U; ++frame) {
    const auto result = impossible.step(
        0.1 * static_cast<double>(frame),
        {measurement(10.0 * static_cast<double>(frame), 0.0, 0, 30U, 0.0,
                     4.0, 2.0)});
    EXPECT_EQ(result.provisional_association_tracks, 0U);
  }
  const auto impossible_tracks = impossible.estimates(false);
  ASSERT_EQ(impossible_tracks.size(), 1U);
  EXPECT_FALSE(impossible_tracks[0].provisional_association_active);
  EXPECT_EQ(impossible_tracks[0].provisional_association_consecutive_fits,
            0U);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationInvalidatesOnMissGapAndReset) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 1.0;
  config.bootstrap_maximum_sample_age_s = 1.1;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 4U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(0.0, 2.0 * static_cast<double>(frame), 0, 30U,
                              0.0, 4.0, 2.0)});
  }
  const auto miss = tracker.step(0.4, {});
  EXPECT_EQ(miss.provisional_association_tracks, 0U);
  const auto after_miss = tracker.step(
      0.5, {measurement(0.0, 10.0, 0, 30U, 0.0, 4.0, 2.0)});
  EXPECT_EQ(after_miss.provisional_association_tracks, 0U);

  tracker.reset();
  const auto after_reset = tracker.step(
      1.0, {measurement(0.0, 20.0, 0, 30U, 0.0, 4.0, 2.0)});
  EXPECT_EQ(after_reset.provisional_association_tracks, 0U);
  EXPECT_EQ(after_reset.provisional_association_pairs, 0U);
  ASSERT_EQ(tracker.estimates(false).size(), 1U);
  EXPECT_EQ(tracker.estimates(false)[0].id, 1U);

  CvtrTracker stale(config);
  for (std::size_t frame = 0U; frame < 4U; ++frame) {
    stale.step(0.1 * static_cast<double>(frame),
               {measurement(0.0, 2.0 * static_cast<double>(frame), 0, 30U,
                            0.0, 4.0, 2.0)});
  }
  const auto after_gap = stale.step(
      0.6, {measurement(0.0, 12.0, 0, 30U, 0.0, 4.0, 2.0)});
  EXPECT_EQ(after_gap.provisional_association_tracks, 0U);
  EXPECT_EQ(after_gap.provisional_association_pairs, 0U);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationPreservesTwoParallelTargetIdentifiers) {
  auto config = CvtrTrackerConfig{};
  config.provisional_association_enabled = true;
  config.bootstrap_minimum_span_s = 1.0;
  config.bootstrap_maximum_sample_age_s = 1.1;
  config.mahalanobis_gate_squared = 2.0;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 5U; ++frame) {
    const double offset = 1.5 * static_cast<double>(frame);
    const auto result = tracker.step(
        0.1 * static_cast<double>(frame),
        {measurement(0.0, offset, 100 + static_cast<std::int32_t>(frame),
                     30U, 0.0, 4.0, 2.0),
         measurement(20.0, offset,
                     200 + static_cast<std::int32_t>(frame), 30U, 0.0, 4.0,
                     2.0)});
    if (frame == 4U) {
      EXPECT_EQ(result.provisional_association_tracks, 2U);
      EXPECT_EQ(result.provisional_associations, 2U);
      EXPECT_EQ(result.associations, 2U);
      EXPECT_EQ(result.created_tracks, 0U);
    }
  }
  const auto tracks = tracker.estimates(false);
  ASSERT_EQ(tracks.size(), 2U);
  EXPECT_EQ(tracks[0].id, 1U);
  EXPECT_EQ(tracks[1].id, 2U);
  EXPECT_LT(tracks[0].x, tracks[1].x);
  EXPECT_FALSE(tracks[0].kinematics_initialized);
  EXPECT_FALSE(tracks[1].kinematics_initialized);
}

TEST(CvtrTrackerTest,
     ProvisionalAssociationDoesNotChangeFormalFiveSampleBootstrap) {
  auto run = [](bool enabled) {
    auto config = CvtrTrackerConfig{};
    config.provisional_association_enabled = enabled;
    config.mahalanobis_gate_squared = enabled ? 2.0 : 100.0;
    CvtrTracker tracker(config);
    CvtrStepStats final_stats;
    for (std::size_t frame = 0U; frame < 5U; ++frame) {
      const double stamp = 0.1 * static_cast<double>(frame);
      final_stats = tracker.step(
          stamp, {measurement(0.0, 15.0 * stamp, 0, 30U, 0.0, 4.0, 2.0)});
    }
    return std::pair{tracker.estimates(false).front(), final_stats};
  };

  const auto [disabled, disabled_stats] = run(false);
  const auto [enabled, enabled_stats] = run(true);
  EXPECT_EQ(disabled_stats.provisional_associations, 0U);
  EXPECT_EQ(enabled_stats.provisional_associations, 1U);
  EXPECT_EQ(disabled_stats.associations, 1U);
  EXPECT_EQ(enabled_stats.associations, 1U);
  EXPECT_EQ(disabled_stats.created_tracks, 0U);
  EXPECT_EQ(enabled_stats.created_tracks, 0U);
  EXPECT_TRUE(disabled.kinematics_initialized);
  EXPECT_TRUE(enabled.kinematics_initialized);
  EXPECT_EQ(disabled.lifecycle, enabled.lifecycle);
  EXPECT_EQ(disabled.total_hits, enabled.total_hits);
  EXPECT_EQ(disabled.hits_in_window, enabled.hits_in_window);
  EXPECT_EQ(disabled.reportable, enabled.reportable);
  EXPECT_NEAR(disabled.x, enabled.x, 1.0e-12);
  EXPECT_NEAR(disabled.y, enabled.y, 1.0e-12);
  EXPECT_NEAR(disabled.speed_mps, enabled.speed_mps, 1.0e-12);
  EXPECT_NEAR(disabled.course_rad, enabled.course_rad, 1.0e-12);
  for (std::size_t index = 0U; index < disabled.covariance.size(); ++index) {
    EXPECT_NEAR(disabled.covariance[index], enabled.covariance[index],
                1.0e-12);
  }
}

TEST(CvtrTrackerTest,
     KinematicInitializationDoesNotBypassPaperMOverNConfirmation) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 6U;
  config.elimination_hits = 5U;
  CvtrTracker tracker(config);
  for (std::size_t index = 0U; index < 5U; ++index) {
    const double stamp = 0.1 * static_cast<double>(index);
    tracker.step(stamp, {measurement(4.0 * stamp, 0.0)});
  }
  auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_TRUE(tracks[0].kinematics_initialized);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);
  EXPECT_TRUE(tracker.estimates(true).empty());

  tracker.step(0.5, {measurement(2.0, 0.0)});
  tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_EQ(tracks[0].total_hits, 6U);
  EXPECT_EQ(tracks[0].hits_in_window, 6U);
}

TEST(CvtrTrackerTest, VariableRateStraightMotionConvergesSpeed) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 3U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);

  const std::array<double, 8U> steps{
      0.08, 0.12, 0.09, 0.11, 0.10, 0.07, 0.13, 0.10};
  double stamp = 0.0;
  for (std::size_t index = 0U; index < 120U; ++index) {
    if (index > 0U) {
      stamp += steps[index % steps.size()];
    }
    tracker.step(stamp,
                 {measurement(12.0 * stamp, 2.0,
                              static_cast<std::int32_t>(index))});
  }

  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_NEAR(tracks[0].x, 12.0 * stamp, 0.75);
  EXPECT_NEAR(tracks[0].y, 2.0, 0.25);
  EXPECT_NEAR(tracks[0].speed_mps, 12.0, 1.0);
  EXPECT_LT(angle_error(tracks[0].course_rad, 0.0), 0.1);
  EXPECT_EQ(tracks[0].total_hits, 120U);
  EXPECT_EQ(tracks[0].hits_in_window, 20U);
}

TEST(CvtrTrackerTest, CoordinatedTurnConvergesToFinitePlanarState) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 3U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);

  constexpr double speed = 10.0;
  constexpr double yaw_rate = 0.18;
  constexpr double dt = 0.1;
  for (std::size_t index = 0U; index < 180U; ++index) {
    const double time = static_cast<double>(index) * dt;
    const double course = yaw_rate * time;
    const double x = speed / yaw_rate * std::sin(course);
    const double y =
        speed / yaw_rate * (1.0 - std::cos(course));
    tracker.step(time, {measurement(x, y)});
  }

  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_NEAR(tracks[0].speed_mps, speed, 1.5);
  EXPECT_NEAR(tracks[0].yaw_rate_radps, yaw_rate, 0.12);
  EXPECT_LT(angle_error(tracks[0].course_rad,
                        yaw_rate * 17.9),
            0.25);
  for (std::size_t row = 0U; row < 5U; ++row) {
    EXPECT_GE(tracks[0].covariance[row * 5U + row], 0.0);
    for (std::size_t column = 0U; column < 5U; ++column) {
      EXPECT_TRUE(
          std::isfinite(tracks[0].covariance[row * 5U + column]));
      EXPECT_NEAR(tracks[0].covariance[row * 5U + column],
                  tracks[0].covariance[column * 5U + row],
                  1.0e-10);
    }
  }
}

TEST(CvtrTrackerTest, MunkresChoosesGlobalAssignmentNotRowGreedy) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.mahalanobis_gate_squared = 100.0;
  CvtrTracker tracker(config);

  tracker.step(1.0, {measurement(0.0, 0.0, 0),
                     measurement(2.0, 0.0, 1)});
  const auto stats = tracker.step(
      1.0, {measurement(1.0, 0.0, 10), measurement(0.0, 2.0, 20)});
  EXPECT_EQ(stats.associations, 2U);
  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 2U);

  // Greedy row order would give track 1 the common measurement at (1,0)
  // and force track 2 to (0,2). Global cost is lower with the reverse.
  EXPECT_EQ(tracks[0].source_index, 20);
  EXPECT_EQ(tracks[1].source_index, 10);
  EXPECT_GT(tracks[0].y, 0.0);
  EXPECT_LT(tracks[1].x, 2.0);
}

TEST(CvtrTrackerTest,
     GaussianLikelihoodCostLetsDiffuseStaleTrackLoseToNewBirth) {
  auto config = CvtrTrackerConfig{};
  config.gaussian_likelihood_association_cost_enabled = true;
  config.mahalanobis_gate_squared = 5.991464547107979;
  config.initial_covariance_diagonal = {
      1000.0, 1000.0, 100.0, 9.869604401089358, 1.0};
  CvtrTracker tracker(config);

  tracker.step(0.0, {measurement(0.0, 0.0, 1)});
  for (std::size_t iteration = 1U; iteration <= 11U; ++iteration) {
    const auto miss =
        tracker.step(0.1 * static_cast<double>(iteration), {});
    ASSERT_EQ(miss.deleted_tracks, 0U);
  }

  const auto result =
      tracker.step(1.2, {measurement(22.7, 0.0, 99)});
  EXPECT_EQ(result.feasible_association_pairs, 1U);
  EXPECT_EQ(result.noncompetitive_association_pairs, 1U);
  EXPECT_EQ(result.associations, 0U);
  EXPECT_EQ(result.created_tracks, 1U);

  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 2U);
  EXPECT_FALSE(tracks[0].associated_this_iteration);
  EXPECT_EQ(tracks[0].source_index, -1);
  EXPECT_TRUE(tracks[1].associated_this_iteration);
  EXPECT_EQ(tracks[1].source_index, 99);
}

TEST(CvtrTrackerTest,
     LikelihoodCostPreservesTwoCloseParallelVehiclesAndSparseReturns) {
  auto config = CvtrTrackerConfig{};
  config.gaussian_likelihood_association_cost_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t iteration = 0U; iteration < 40U; ++iteration) {
    const double stamp = 0.1 * static_cast<double>(iteration);
    const double x = 12.0 * stamp;
    const auto result = tracker.step(
        stamp, {measurement(x, 0.0, 10, 3U),
                measurement(x, 2.2, 20, 3U)});
    if (iteration > 0U) {
      EXPECT_EQ(result.associations, 2U);
      EXPECT_EQ(result.created_tracks, 0U);
    }
  }

  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 2U);
  EXPECT_EQ(tracks[0].id, 1U);
  EXPECT_EQ(tracks[1].id, 2U);
  EXPECT_EQ(tracks[0].total_hits, 40U);
  EXPECT_EQ(tracks[1].total_hits, 40U);
  EXPECT_NEAR(tracks[0].y, 0.0, 0.25);
  EXPECT_NEAR(tracks[1].y, 2.2, 0.25);
}

TEST(CvtrTrackerTest,
     LikelihoodCostDoesNotImposeAnImplicitTargetCountLimit) {
  auto config = CvtrTrackerConfig{};
  config.gaussian_likelihood_association_cost_enabled = true;
  CvtrTracker tracker(config);
  constexpr std::size_t kTargetCount = 20U;

  for (std::size_t iteration = 0U; iteration < 8U; ++iteration) {
    const double stamp = 0.1 * static_cast<double>(iteration);
    std::vector<CvtrMeasurement> measurements;
    measurements.reserve(kTargetCount);
    for (std::size_t target = 0U; target < kTargetCount; ++target) {
      measurements.push_back(
          measurement(5.0 * stamp, 10.0 * static_cast<double>(target),
                      static_cast<std::int32_t>(target), 3U));
    }
    tracker.step(stamp, measurements);
  }

  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), kTargetCount);
  for (const auto &track : tracks) {
    EXPECT_EQ(track.total_hits, 8U);
    EXPECT_TRUE(track.associated_this_iteration);
  }
}

TEST(CvtrTrackerTest, MahalanobisGateLeavesTrackAndMeasurementUnassigned) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.mahalanobis_gate_squared = 1.0;
  config.initial_covariance_diagonal = {0.01, 0.01, 1.0, 1.0, 1.0};
  config.measurement_noise_diagonal = {0.01, 0.01};
  CvtrTracker tracker(config);

  tracker.step(0.0, {measurement(0.0, 0.0, 1)});
  const auto stats =
      tracker.step(0.1, {measurement(100.0, 100.0, 2)});
  EXPECT_EQ(stats.associations, 0U);
  EXPECT_EQ(stats.created_tracks, 1U);
  EXPECT_EQ(tracker.track_count(), 2U);
  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 2U);
  EXPECT_FALSE(tracks[0].associated_this_iteration);
  EXPECT_EQ(tracks[0].source_index, -1);
  EXPECT_TRUE(tracks[1].associated_this_iteration);
  EXPECT_EQ(tracks[1].source_index, 2);
}

TEST(CvtrTrackerTest, ThreeStateMOverNConfirmationAndEliminationAreExact) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 6U;
  config.confirmation_hits = 5U;
  config.elimination_hits = 2U;
  CvtrTracker tracker(config);

  for (std::size_t iteration = 0U; iteration < 4U; ++iteration) {
    tracker.step(0.1 * static_cast<double>(iteration),
                 {measurement(0.0, 0.0)});
  }
  ASSERT_EQ(tracker.estimates().size(), 1U);
  EXPECT_FALSE(tracker.estimates()[0].kinematics_initialized);
  EXPECT_EQ(tracker.estimates()[0].lifecycle,
            TrackLifecycle::kTentative);

  tracker.step(0.4, {measurement(0.0, 0.0)});
  ASSERT_EQ(tracker.estimates(true).size(), 1U);

  tracker.step(0.5, {});
  tracker.step(0.6, {});
  tracker.step(0.7, {});
  tracker.step(0.8, {});
  ASSERT_EQ(tracker.track_count(), 1U);
  EXPECT_EQ(tracker.estimates()[0].hits_in_window, 2U);

  const auto deletion = tracker.step(0.9, {});
  EXPECT_EQ(deletion.deleted_tracks, 1U);
  ASSERT_EQ(deletion.deleted_track_ids.size(), 1U);
  EXPECT_EQ(deletion.deleted_track_ids[0], 1U);
  EXPECT_EQ(tracker.track_count(), 0U);
}

TEST(CvtrTrackerTest, EmptyFramesCountAsManagementIterations) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 4U;
  config.confirmation_hits = 3U;
  config.elimination_hits = 1U;
  CvtrTracker tracker(config);

  tracker.step(0.0, {measurement(0.0, 0.0)});
  tracker.step(0.1, {});
  tracker.step(0.2, {});
  const auto threshold = tracker.step(0.3, {});
  EXPECT_EQ(threshold.deleted_tracks, 0U);
  EXPECT_EQ(tracker.track_count(), 1U);

  // Exactly one hit in the last four iterations is retained.  One further
  // miss makes the window contain zero hits, which is strictly below Me=1.
  const auto final = tracker.step(0.4, {});
  EXPECT_EQ(final.deleted_tracks, 1U);
  EXPECT_EQ(tracker.track_count(), 0U);
}

TEST(CvtrTrackerTest, ExactEliminationThresholdIsRetained) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 20U;
  config.confirmation_hits = 6U;
  config.elimination_hits = 5U;
  CvtrTracker tracker(config);

  for (std::size_t iteration = 0U; iteration < 20U; ++iteration) {
    const bool hit = iteration < 6U;
    tracker.step(
        0.1 * static_cast<double>(iteration),
        hit ? std::vector<CvtrMeasurement>{measurement(0.0, 0.0)}
            : std::vector<CvtrMeasurement>{});
  }
  ASSERT_EQ(tracker.track_count(), 1U);
  EXPECT_EQ(tracker.estimates()[0].hits_in_window, 6U);

  const auto five_hits = tracker.step(2.0, {});
  EXPECT_EQ(five_hits.deleted_tracks, 0U);
  ASSERT_EQ(tracker.track_count(), 1U);
  EXPECT_EQ(tracker.estimates()[0].hits_in_window, 5U);

  const auto four_hits = tracker.step(2.1, {});
  EXPECT_EQ(four_hits.deleted_tracks, 1U);
  EXPECT_EQ(tracker.track_count(), 0U);
}

TEST(CvtrTrackerTest,
     AssociatedMeasurementIsRebornWhenMatchedTrackIsEliminated) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 20U;
  config.confirmation_hits = 6U;
  config.elimination_hits = 5U;
  CvtrTracker tracker(config);

  // Enter the final management iteration with three hits in a 19-sample
  // history. The current association is the fourth hit, so the old track
  // must still fail the strict Me=5 elimination threshold.
  tracker.step(0.0, {measurement(0.0, 0.0, 100)});
  tracker.step(0.1, {measurement(0.0, 0.0, 101)});
  tracker.step(0.2, {measurement(0.0, 0.0, 102)});
  for (std::size_t iteration = 3U; iteration < 19U; ++iteration) {
    const auto miss =
        tracker.step(0.1 * static_cast<double>(iteration), {});
    ASSERT_EQ(miss.deleted_tracks, 0U);
  }
  ASSERT_EQ(tracker.track_count(), 1U);
  ASSERT_EQ(tracker.estimates()[0].history_size, 19U);
  ASSERT_EQ(tracker.estimates()[0].hits_in_window, 3U);

  const auto rollover =
      tracker.step(1.9, {measurement(0.0, 0.0, 547)});

  EXPECT_EQ(rollover.associations, 1U);
  EXPECT_EQ(rollover.deleted_tracks, 1U);
  ASSERT_EQ(rollover.deleted_track_ids.size(), 1U);
  EXPECT_EQ(rollover.deleted_track_ids[0], 1U);
  EXPECT_EQ(rollover.released_associated_measurements, 1U);
  ASSERT_EQ(rollover.released_measurement_indices.size(), 1U);
  EXPECT_EQ(rollover.released_measurement_indices[0], 0U);
  EXPECT_EQ(rollover.created_tracks, 1U);
  ASSERT_EQ(rollover.created_track_ids.size(), 1U);
  EXPECT_EQ(rollover.created_track_ids[0], 2U);

  const auto tracks = tracker.estimates();
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_EQ(tracks[0].id, 2U);
  EXPECT_EQ(tracks[0].lifecycle, TrackLifecycle::kTentative);
  EXPECT_TRUE(tracks[0].associated_this_iteration);
  EXPECT_EQ(tracks[0].source_index, 547);
  EXPECT_EQ(tracks[0].age_iterations, 1U);
  EXPECT_EQ(tracks[0].hits_in_window, 1U);
}

TEST(CvtrTrackerTest, NearZeroTurnRateIsContinuous) {
  auto straight_config = CvtrTrackerConfig{};
  straight_config.confirmation_hits = 2U;
  straight_config.elimination_hits = 1U;
  straight_config.initial_speed_mps = 15.0;
  straight_config.initial_course_rad = 0.7;
  straight_config.initial_yaw_rate_radps = 0.0;
  CvtrTracker straight(straight_config);
  straight.step(1.0, {measurement(4.0, -2.0)});

  auto turning_config = straight_config;
  turning_config.initial_yaw_rate_radps =
      1.01 * turning_config.turn_rate_epsilon_radps;
  CvtrTracker turning(turning_config);
  turning.step(1.0, {measurement(4.0, -2.0)});

  const auto straight_prediction = straight.predicted_estimates(1.05);
  const auto turning_prediction = turning.predicted_estimates(1.05);
  ASSERT_EQ(straight_prediction.size(), 1U);
  ASSERT_EQ(turning_prediction.size(), 1U);
  EXPECT_NEAR(straight_prediction[0].x, turning_prediction[0].x,
              2.0e-6);
  EXPECT_NEAR(straight_prediction[0].y, turning_prediction[0].y,
              2.0e-6);
  EXPECT_NEAR(straight_prediction[0].course_rad,
              turning_prediction[0].course_rad, 6.0e-6);
}

TEST(CvtrTrackerTest, NonzeroTurnPredictionMatchesExactCvtrArcAndWrapsCourse) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.initial_speed_mps = 11.0;
  config.initial_course_rad = kPi - 0.02;
  config.initial_yaw_rate_radps = 0.4;
  CvtrTracker tracker(config);
  tracker.step(4.0, {measurement(7.0, -3.0)});

  constexpr double dt = 0.2;
  const double unwrapped_course =
      config.initial_course_rad + config.initial_yaw_rate_radps * dt;
  const double expected_x =
      7.0 + config.initial_speed_mps / config.initial_yaw_rate_radps *
                (std::sin(unwrapped_course) -
                 std::sin(config.initial_course_rad));
  const double expected_y =
      -3.0 + config.initial_speed_mps / config.initial_yaw_rate_radps *
                 (std::cos(config.initial_course_rad) -
                  std::cos(unwrapped_course));
  const auto prediction = tracker.predicted_estimates(4.0 + dt);
  ASSERT_EQ(prediction.size(), 1U);
  EXPECT_NEAR(prediction[0].x, expected_x, 1.0e-12);
  EXPECT_NEAR(prediction[0].y, expected_y, 1.0e-12);
  EXPECT_NEAR(
      angle_error(prediction[0].course_rad, unwrapped_course), 0.0,
      1.0e-12);
  EXPECT_GT(prediction[0].course_rad, -kPi);
  EXPECT_LE(prediction[0].course_rad, kPi);
}

TEST(CvtrTrackerTest, PaperProcessNoiseIsExactAtFiftyMilliseconds) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.initial_covariance_diagonal = {
      1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12};
  config.initial_speed_mps = 0.0;
  config.initial_yaw_rate_radps = 0.0;
  CvtrTracker tracker(config);
  tracker.step(3.0, {measurement(0.0, 0.0)});

  const auto prediction = tracker.predicted_estimates(3.05);
  ASSERT_EQ(prediction.size(), 1U);
  for (std::size_t index = 0U; index < 5U; ++index) {
    EXPECT_NEAR(
        prediction[0].covariance[index * 5U + index],
        config.process_noise_diagonal[index], 2.0e-12);
  }
}

TEST(CvtrTrackerTest, MahalanobisSquaredGateIncludesItsBoundary) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.mahalanobis_gate_squared = 9.0;
  config.initial_covariance_diagonal = {1.0, 1.0, 1.0, 1.0, 1.0};
  config.measurement_noise_diagonal = {1.0, 1.0};

  CvtrTracker boundary(config);
  boundary.step(0.0, {measurement(0.0, 0.0)});
  const auto accepted =
      boundary.step(0.0, {measurement(std::sqrt(18.0), 0.0)});
  EXPECT_EQ(accepted.feasible_association_pairs, 1U);
  EXPECT_EQ(accepted.associations, 1U);
  EXPECT_EQ(accepted.created_tracks, 0U);

  CvtrTracker outside(config);
  outside.step(0.0, {measurement(0.0, 0.0)});
  const auto rejected = outside.step(
      0.0, {measurement(std::nextafter(std::sqrt(18.0),
                                      std::numeric_limits<double>::infinity()),
                        0.0)});
  EXPECT_EQ(rejected.feasible_association_pairs, 0U);
  EXPECT_EQ(rejected.associations, 0U);
  EXPECT_EQ(rejected.created_tracks, 1U);
}

TEST(CvtrTrackerTest,
     PointCountWeightsAssignedUpdateButDoesNotCreateAPointClassifier) {
  const auto updated_track = [](std::uint32_t point_count) {
    CvtrTracker tracker;
    tracker.step(0.0, {measurement(0.0, 0.0)});
    const auto stats =
        tracker.step(0.0, {measurement(2.0, 0.0, 0, point_count)});
    EXPECT_EQ(stats.feasible_association_pairs, 1U);
    EXPECT_EQ(stats.associations, 1U);
    EXPECT_EQ(stats.created_tracks, 0U);
    const auto tracks = tracker.estimates();
    EXPECT_EQ(tracks.size(), 1U);
    return tracks.front();
  };

  const auto dense = updated_track(100U);    // scale clamps to 0.2
  const auto reference = updated_track(20U); // scale is 1.0
  const auto sparse = updated_track(5U);     // scale clamps to 4.0
  const auto zero = updated_track(0U);       // limiting low-support case

  EXPECT_GT(dense.x, reference.x);
  EXPECT_GT(reference.x, sparse.x);
  EXPECT_NEAR(dense.x, 5.0 / 6.0 * 2.0, 1.0e-12);
  EXPECT_NEAR(reference.x, 0.5 * 2.0, 1.0e-12);
  EXPECT_NEAR(sparse.x, 0.2 * 2.0, 1.0e-12);
  EXPECT_NEAR(zero.x, sparse.x, 1.0e-12);
  EXPECT_LT(dense.covariance[0U], reference.covariance[0U]);
  EXPECT_LT(reference.covariance[0U], sparse.covariance[0U]);
  EXPECT_NEAR(zero.covariance[0U], sparse.covariance[0U], 1.0e-12);
}

TEST(CvtrTrackerTest,
     OneSidedSparseWeightingNeverOverweightsDenseMeasurements) {
  const auto updated_track = [](std::uint32_t point_count) {
    auto config = CvtrTrackerConfig{};
    config.point_count_minimum_noise_scale = 1.0;
    CvtrTracker tracker(config);
    tracker.step(0.0, {measurement(0.0, 0.0)});
    const auto stats =
        tracker.step(0.0, {measurement(2.0, 0.0, 0, point_count)});
    EXPECT_EQ(stats.feasible_association_pairs, 1U);
    EXPECT_EQ(stats.associations, 1U);
    EXPECT_EQ(stats.created_tracks, 0U);
    return std::pair{tracker.estimates().front(), stats};
  };

  const auto [dense, dense_stats] = updated_track(100U);
  const auto [reference, reference_stats] = updated_track(20U);
  const auto [sparse, sparse_stats] = updated_track(5U);

  EXPECT_DOUBLE_EQ(dense.innovation_squared, reference.innovation_squared);
  EXPECT_DOUBLE_EQ(reference.innovation_squared, sparse.innovation_squared);
  EXPECT_EQ(dense_stats.feasible_association_pairs,
            sparse_stats.feasible_association_pairs);
  EXPECT_EQ(dense_stats.noncompetitive_association_pairs,
            sparse_stats.noncompetitive_association_pairs);
  EXPECT_NEAR(dense.x, reference.x, 1.0e-12);
  EXPECT_NEAR(dense.covariance[0U], reference.covariance[0U], 1.0e-12);
  EXPECT_GT(reference.x, sparse.x);
  EXPECT_LT(reference.covariance[0U], sparse.covariance[0U]);
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityRejectsDenseStationarySmallGeometry) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 60U; ++frame) {
    const double jitter = (frame % 2U == 0U) ? 0.01 : -0.01;
    tracker.step(
        0.1 * static_cast<double>(frame),
        {measurement(10.0 + jitter, -3.0 - jitter, 0, 60U, 0.0,
                     1.0, 1.0)});
  }
  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_quality_hits, 0U);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 0U);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityAdmitsMovingSparsePartialGeometryOnlyThroughMapMotion) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 8U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp,
                 {measurement(12.0 * stamp, 4.0, 0,
                              static_cast<std::uint32_t>(3U + frame % 6U), 0.0,
                              1.4, 0.22)});
  }

  auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_quality_hits, 0U);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 1U);
  EXPECT_TRUE(tracker.estimates(true).empty());

  tracker.step(0.8, {measurement(9.6, 4.0, 0, 5U, 0.0, 1.4, 0.22)});
  internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_TRUE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_quality_hits, 0U);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits,
            config.canonical_reportability_motion_required_consecutive_fits);
  EXPECT_NEAR(internal[0].reportability_motion_speed_mps, 12.0, 1.0e-10);

  ASSERT_EQ(tracker.estimates(true).size(), 1U);
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityRequiresCurrentFrameMotionSupportForEachFit) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_motion_minimum_samples = 6U;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 6U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(
        stamp, {measurement(12.0 * stamp, 4.0, 0, 3U, 0.0, 0.2, 0.1)});
  }
  auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 1U);

  tracker.step(0.6, {measurement(7.2, 4.0, 0, 2U, 0.0, 0.2, 0.1)});
  internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 0U);

  tracker.step(0.7, {measurement(8.4, 4.0, 0, 3U, 0.0, 0.2, 0.1)});
  internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 1U);

  tracker.step(0.8, {measurement(9.6, 4.0, 0, 3U, 0.0, 0.2, 0.1)});
  EXPECT_EQ(tracker.estimates(true).size(), 1U);
}

TEST(CvtrTrackerTest, CanonicalReportabilityAdmitsStoppedVehicleScaleGeometry) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 8U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(6.0, -2.0, 0, 20U, 0.0, 2.0, 0.8)});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_TRUE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_quality_hits, 8U);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 0U);
  EXPECT_EQ(tracker.estimates(true).size(), 1U);
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityCanDisableStoppedStrongGeometryAdmission) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_strong_geometry_enabled = false;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 20U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(6.0, -2.0, 0, 40U, 0.0, 2.0, 0.8)});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_EQ(internal[0].reportability_quality_hits, 12U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityRejectsStationaryPartialElongatedGeometry) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 20U; ++frame) {
    const double jitter = (frame % 2U == 0U) ? 0.02 : -0.02;
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(6.0 + jitter, -2.0, 0, 18U, 0.0, 1.4,
                              0.22)});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_quality_hits, 0U);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 0U);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityRejectsPartialLineAndLowSupportFragments) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;

  for (const auto &candidate : {
           measurement(6.0, -2.0, 0, 18U, 0.0, 1.4, 0.0),
           measurement(6.0, -2.0, 0, 17U, 0.0, 1.4, 0.22),
       }) {
    CvtrTracker tracker(config);
    for (std::size_t frame = 0U; frame < 20U; ++frame) {
      tracker.step(0.1 * static_cast<double>(frame), {candidate});
    }
    const auto internal = tracker.estimates(false);
    ASSERT_EQ(internal.size(), 1U);
    EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
    EXPECT_FALSE(internal[0].reportable);
    EXPECT_TRUE(tracker.estimates(true).empty());
  }
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityUsesRollingGeometryWindowNotLifetimeHits) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 60U; ++frame) {
    const bool strong = frame % 2U == 0U;
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(8.0, 1.0, 0, 20U, 0.0, strong ? 2.0 : 0.3,
                              strong ? 0.8 : 0.2)});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_LE(internal[0].reportability_quality_hits, 6U);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityRejectsFastInconsistentPositionHops) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.mahalanobis_gate_squared = 1000.0;
  CvtrTracker tracker(config);
  const std::array<double, 12U> offsets{0.0,  2.0, -2.0, 2.5, -2.5, 2.0,
                                        -2.0, 2.5, -2.5, 2.0, -2.0, 0.0};

  for (std::size_t frame = 0U; frame < offsets.size(); ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp, {measurement(10.0 * stamp, offsets[frame], 0, 3U, 0.0,
                                     0.2, 0.1)});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_EQ(internal[0].reportability_motion_consecutive_fits, 0U);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest, CanonicalReportabilityLatchSurvivesTargetSlowingToZero) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  double position = 0.0;
  for (std::size_t frame = 0U; frame < 9U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    position = 4.0 * stamp;
    tracker.step(stamp, {measurement(position, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
  }
  ASSERT_EQ(tracker.estimates(true).size(), 1U);

  for (std::size_t frame = 9U; frame < 20U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(position, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
    ASSERT_EQ(tracker.estimates(true).size(), 1U);
  }
  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_TRUE(internal[0].reportable);
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityLatchSurvivesMissesThenResetsOnRebirth) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 8U; ++frame) {
    tracker.step(0.1 * static_cast<double>(frame),
                 {measurement(6.0, -2.0, 0, 20U, 0.0, 2.0, 0.8)});
  }
  auto canonical = tracker.estimates(true);
  ASSERT_EQ(canonical.size(), 1U);
  EXPECT_EQ(canonical[0].id, 1U);

  for (std::size_t miss = 0U; miss < 15U; ++miss) {
    tracker.step(0.8 + 0.1 * static_cast<double>(miss), {});
    canonical = tracker.estimates(true);
    ASSERT_EQ(canonical.size(), 1U);
    EXPECT_EQ(canonical[0].id, 1U);
  }

  const auto deletion = tracker.step(2.3, {});
  ASSERT_EQ(deletion.deleted_track_ids.size(), 1U);
  EXPECT_EQ(deletion.deleted_track_ids[0], 1U);
  EXPECT_TRUE(tracker.estimates(true).empty());

  const auto rebirth = tracker.step(
      2.4, {measurement(6.0, -2.0, 0, 20U, 0.0, 2.0, 0.8)});
  ASSERT_EQ(rebirth.created_track_ids.size(), 1U);
  EXPECT_EQ(rebirth.created_track_ids[0], 2U);
  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_FALSE(internal[0].reportable);
  EXPECT_TRUE(tracker.estimates(true).empty());
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityBoundsCanonicalCoastWithoutDeletingTrackOrId) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_strong_geometry_enabled = false;
  config.canonical_reportability_maximum_coasting_misses = 2U;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 9U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp,
                 {measurement(4.0 * stamp, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
  }
  ASSERT_EQ(tracker.estimates(true).size(), 1U);
  EXPECT_EQ(tracker.estimates(true)[0].id, 1U);
  EXPECT_TRUE(tracker.estimates(false)[0].canonical_publication_eligible);

  tracker.step(0.9, {});
  ASSERT_EQ(tracker.estimates(true).size(), 1U);
  tracker.step(1.0, {});
  ASSERT_EQ(tracker.estimates(true).size(), 1U);
  tracker.step(1.1, {});
  EXPECT_TRUE(tracker.estimates(true).empty());
  ASSERT_EQ(tracker.estimates(false).size(), 1U);
  EXPECT_EQ(tracker.estimates(false)[0].id, 1U);
  EXPECT_EQ(tracker.estimates(false)[0].lifecycle,
            TrackLifecycle::kConfirmed);
  EXPECT_TRUE(tracker.estimates(false)[0].reportable);
  EXPECT_FALSE(
      tracker.estimates(false)[0].canonical_publication_eligible);

  const auto reacquired = tracker.step(
      1.2, {measurement(4.8, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
  EXPECT_EQ(reacquired.associations, 1U);
  ASSERT_EQ(tracker.estimates(true).size(), 1U);
  EXPECT_EQ(tracker.estimates(true)[0].id, 1U);
  EXPECT_TRUE(tracker.estimates(false)[0].canonical_publication_eligible);
}

TEST(CvtrTrackerTest,
     DisabledCanonicalReportabilityPreservesConfirmedCoastingOutput) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 30U;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 9U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(
        stamp, {measurement(4.0 * stamp, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
  }
  ASSERT_EQ(tracker.estimates(true).size(), 1U);

  for (std::size_t miss = 1U; miss <= 21U; ++miss) {
    tracker.step(0.8 + 0.1 * static_cast<double>(miss), {});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].lifecycle, TrackLifecycle::kConfirmed);
  EXPECT_EQ(internal[0].consecutive_misses, 21U);
  EXPECT_TRUE(internal[0].canonical_publication_eligible);
  ASSERT_EQ(tracker.estimates(true).size(), 1U);
  EXPECT_EQ(tracker.estimates(true)[0].id, internal[0].id);
  ASSERT_EQ(tracker.predicted_estimates(3.0, true).size(), 1U);
  EXPECT_EQ(tracker.predicted_estimates(3.0, true)[0].id, internal[0].id);
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityUsesLongerBoundedCoastOnlyForMatureTracks) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_reportability_strong_geometry_enabled = false;
  config.canonical_reportability_maximum_coasting_misses = 2U;
  config.canonical_reportability_mature_coasting_enabled = true;
  config.canonical_reportability_mature_minimum_total_hits = 20U;
  config.canonical_reportability_mature_maximum_coasting_misses = 7U;

  CvtrTracker weak_tracker(config);
  for (std::size_t frame = 0U; frame < 19U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    weak_tracker.step(
        stamp, {measurement(4.0 * stamp, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
  }
  ASSERT_EQ(weak_tracker.estimates(true).size(), 1U);
  EXPECT_EQ(weak_tracker.estimates(false)[0].total_hits, 19U);
  weak_tracker.step(1.9, {});
  weak_tracker.step(2.0, {});
  ASSERT_EQ(weak_tracker.estimates(true).size(), 1U);
  weak_tracker.step(2.1, {});
  EXPECT_TRUE(weak_tracker.estimates(true).empty());
  ASSERT_EQ(weak_tracker.estimates(false).size(), 1U);
  EXPECT_FALSE(
      weak_tracker.estimates(false)[0].canonical_publication_eligible);

  CvtrTracker mature_tracker(config);
  for (std::size_t frame = 0U; frame < 20U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    mature_tracker.step(
        stamp, {measurement(4.0 * stamp, 0.0, 0, 3U, 0.0, 0.2, 0.1)});
  }
  ASSERT_EQ(mature_tracker.estimates(true).size(), 1U);
  EXPECT_EQ(mature_tracker.estimates(false)[0].total_hits, 20U);
  for (std::size_t miss = 1U; miss <= 7U; ++miss) {
    mature_tracker.step(
        1.9 + 0.1 * static_cast<double>(miss), {});
    ASSERT_EQ(mature_tracker.estimates(true).size(), 1U);
    EXPECT_TRUE(
        mature_tracker.estimates(false)[0].canonical_publication_eligible);
  }
  mature_tracker.step(2.7, {});
  EXPECT_TRUE(mature_tracker.estimates(true).empty());
  ASSERT_EQ(mature_tracker.estimates(false).size(), 1U);
  EXPECT_FALSE(
      mature_tracker.estimates(false)[0].canonical_publication_eligible);
}

TEST(CvtrTrackerTest, CanonicalReportabilityKeepsParallelSameSpeedTargets) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_conflict_suppression_enabled = true;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 9U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp,
                 {
                     measurement(12.0 * stamp, 0.0, 0, 3U, 0.0, 0.2, 0.1),
                     measurement(12.0 * stamp, 2.2, 1, 3U, 0.0, 0.2, 0.1),
                 });
  }

  const auto canonical = tracker.estimates(true);
  ASSERT_EQ(canonical.size(), 2U);
  EXPECT_LT(std::abs(canonical[0].y - canonical[1].y), 3.0);
  EXPECT_GT(std::abs(canonical[0].y - canonical[1].y), 1.5);
}

TEST(CvtrTrackerTest,
     CanonicalConflictSuppressesOldCoastWhenNearbyRebirthIsAdmitted) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_conflict_suppression_enabled = true;
  config.mahalanobis_gate_squared = 0.05;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 8U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp,
                 {measurement(4.0 * stamp, 0.0, 0, 20U, 0.0, 2.0,
                              0.8)});
  }
  ASSERT_EQ(tracker.estimates(true).size(), 1U);

  for (std::size_t frame = 8U; frame < 16U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp,
                 {measurement(4.0 * stamp + 2.2, 0.0, 1, 20U, 0.0,
                              2.0, 0.8)});
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 2U);
  EXPECT_TRUE(internal[0].reportable);
  EXPECT_TRUE(internal[1].reportable);
  EXPECT_GT(internal[0].age_iterations, internal[1].age_iterations);
  EXPECT_FALSE(internal[0].associated_this_iteration);
  EXPECT_TRUE(internal[1].associated_this_iteration);

  const auto canonical = tracker.estimates(true);
  ASSERT_EQ(canonical.size(), 1U);
  EXPECT_EQ(canonical[0].id, internal[1].id);
  EXPECT_EQ(tracker.predicted_estimates(1.5, true).size(), 1U);
}

TEST(CvtrTrackerTest,
     CanonicalConflictKeepsLaterParallelTargetOutsidePhysicalWidth) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_conflict_suppression_enabled = true;
  config.mahalanobis_gate_squared = 0.05;
  CvtrTracker tracker(config);

  for (std::size_t frame = 0U; frame < 8U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(stamp,
                 {measurement(4.0 * stamp, 0.0, 0, 20U, 0.0, 2.0,
                              0.8)});
  }
  for (std::size_t frame = 8U; frame < 16U; ++frame) {
    const double stamp = 0.1 * static_cast<double>(frame);
    tracker.step(
        stamp,
        {
            measurement(4.0 * stamp, 0.0, 0, 20U, 0.0, 2.0, 0.8),
            measurement(4.0 * stamp, 2.2, 1, 20U, 0.0, 2.0, 0.8),
        });
  }

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 2U);
  EXPECT_GE(
      std::max(internal[0].age_iterations, internal[1].age_iterations) -
          std::min(internal[0].age_iterations, internal[1].age_iterations),
      config.canonical_conflict_minimum_age_difference_iterations);
  const auto canonical = tracker.estimates(true);
  ASSERT_EQ(canonical.size(), 2U);
  EXPECT_NEAR(std::abs(canonical[0].y - canonical[1].y), 2.2, 1.0e-6);
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityHasNoTrackCountLimitForTwentyMovingTargets) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  config.canonical_conflict_suppression_enabled = true;
  config.mahalanobis_gate_squared = 100.0;
  CvtrTracker tracker(config);

  CvtrStepStats final_stats;
  for (std::size_t frame = 0U; frame < 9U; ++frame) {
    std::vector<CvtrMeasurement> measurements;
    measurements.reserve(20U);
    for (std::size_t target = 0U; target < 20U; ++target) {
      measurements.push_back(measurement(
          20.0 * static_cast<double>(target) +
              0.5 * static_cast<double>(frame),
          5.0 * static_cast<double>(target),
          static_cast<std::int32_t>(target),
          3U, 0.0, 0.2, 0.1));
    }
    final_stats =
        tracker.step(0.1 * static_cast<double>(frame), measurements);
  }

  EXPECT_EQ(final_stats.confirmed_tracks, 20U);
  const auto internal = tracker.estimates(false);
  const auto canonical = tracker.estimates(true);
  const auto prediction = tracker.predicted_estimates(0.8, true);
  ASSERT_EQ(internal.size(), 20U);
  ASSERT_EQ(canonical.size(), 20U);
  ASSERT_EQ(prediction.size(), 20U);
  for (const auto &track : internal) {
    EXPECT_TRUE(track.reportable);
    EXPECT_EQ(track.reportability_quality_hits, 0U);
  }
}

TEST(CvtrTrackerTest,
     CanonicalReportabilityRejectsFiniteExtentsWhoseAreaOverflows) {
  auto config = CvtrTrackerConfig{};
  config.canonical_reportability_enabled = true;
  CvtrTracker tracker(config);

  tracker.step(
      0.0,
      {measurement(0.0, 0.0, 0, 20U, 0.0,
                   std::numeric_limits<double>::max(), 2.0)});

  const auto internal = tracker.estimates(false);
  ASSERT_EQ(internal.size(), 1U);
  EXPECT_EQ(internal[0].reportability_quality_hits, 0U);
  EXPECT_FALSE(internal[0].reportable);
}

TEST(CvtrTrackerTest, AssociationGateAlwaysUsesUnscaledPaperBaseNoise) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.mahalanobis_gate_squared = 1.0;
  config.initial_covariance_diagonal = {1.0, 1.0, 1.0, 1.0, 1.0};
  config.measurement_noise_diagonal = {1.0, 1.0};

  // Base-R d^2=1.2^2/(1+1)=0.72 is feasible. A dense-count R_update
  // would give d^2=1.2 and incorrectly reject it if used for association.
  CvtrTracker dense(config);
  dense.step(0.0, {measurement(0.0, 0.0)});
  const auto dense_result =
      dense.step(0.0, {measurement(1.2, 0.0, 0, 100U)});
  EXPECT_EQ(dense_result.feasible_association_pairs, 1U);
  EXPECT_EQ(dense_result.associations, 1U);
  EXPECT_EQ(dense_result.created_tracks, 0U);

  // Base-R d^2=1.5^2/(1+1)=1.125 is infeasible. A sparse-count R_update
  // would give d^2=0.45 and incorrectly accept it if used for association.
  CvtrTracker sparse(config);
  sparse.step(0.0, {measurement(0.0, 0.0)});
  const auto sparse_result =
      sparse.step(0.0, {measurement(1.5, 0.0, 0, 1U)});
  EXPECT_EQ(sparse_result.feasible_association_pairs, 0U);
  EXPECT_EQ(sparse_result.associations, 0U);
  EXPECT_EQ(sparse_result.created_tracks, 1U);
}

TEST(CvtrTrackerTest, InfeasibleEdgeCannotAssociateForAnExtremePublicGate) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  config.mahalanobis_gate_squared = 1.0e13;
  config.initial_covariance_diagonal = {0.01, 0.01, 1.0, 1.0, 1.0};
  config.measurement_noise_diagonal = {0.01, 0.01};
  CvtrTracker tracker(config);

  tracker.step(0.0, {measurement(0.0, 0.0)});
  // At equal time Sxx=0.02. This produces d^2=1.1e13, outside the gate,
  // while reproducing the old bug where a fixed 1e12 sentinel looked valid.
  const double outside_x = std::sqrt(0.02 * 1.1e13);
  const auto result =
      tracker.step(0.0, {measurement(outside_x, 0.0)});
  EXPECT_EQ(result.feasible_association_pairs, 0U);
  EXPECT_EQ(result.associations, 0U);
  EXPECT_EQ(result.created_tracks, 1U);
  EXPECT_EQ(tracker.track_count(), 2U);
}

TEST(CvtrTrackerTest, BootstrapAndUpdatesKeepSpeedNonnegative) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  CvtrTracker tracker(config);

  for (std::size_t index = 0U; index < 100U; ++index) {
    const double time = 0.1 * static_cast<double>(index);
    tracker.step(time, {measurement(8.0 * time, 0.0)});
  }
  const auto tracks = tracker.estimates(true);
  ASSERT_EQ(tracks.size(), 1U);
  EXPECT_GE(tracks[0].speed_mps, 0.0);
  EXPECT_NEAR(tracks[0].speed_mps, 8.0, 1.0);
  EXPECT_LT(angle_error(tracks[0].course_rad, 0.0), 0.15);
}

TEST(CvtrTrackerTest, PredictionSnapshotDoesNotMutateFilterOrHistory) {
  auto config = CvtrTrackerConfig{};
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  CvtrTracker tracker(config);
  tracker.step(2.0, {measurement(1.0, 2.0)});
  const auto before = tracker.estimates();
  const auto predicted = tracker.predicted_estimates(2.5);
  const auto after = tracker.estimates();
  ASSERT_EQ(before.size(), 1U);
  ASSERT_EQ(predicted.size(), 1U);
  ASSERT_EQ(after.size(), 1U);
  EXPECT_EQ(before[0].history_size, after[0].history_size);
  EXPECT_EQ(before[0].total_hits, after[0].total_hits);
  EXPECT_DOUBLE_EQ(before[0].stamp_s, after[0].stamp_s);
  EXPECT_DOUBLE_EQ(before[0].x, after[0].x);
  EXPECT_DOUBLE_EQ(predicted[0].stamp_s, 2.5);
}

TEST(CvtrTrackerTest, RejectsBackwardTimeAndResetRestoresIdentifiers) {
  CvtrTracker tracker;
  tracker.step(5.0, {measurement(0.0, 0.0)});
  EXPECT_THROW(tracker.step(4.9, {}), std::invalid_argument);
  EXPECT_THROW(tracker.predicted_estimates(4.9), std::invalid_argument);

  tracker.reset();
  EXPECT_EQ(tracker.track_count(), 0U);
  EXPECT_FALSE(tracker.stamp_s().has_value());
  const auto stats =
      tracker.step(1.0, {measurement(1.0, 1.0)});
  ASSERT_EQ(stats.created_track_ids.size(), 1U);
  EXPECT_EQ(stats.created_track_ids[0], 1U);
}

TEST(CvtrTrackerTest, EmptyTrackerStillRejectsBackwardPublicationTime) {
  auto config = CvtrTrackerConfig{};
  config.management_window = 2U;
  config.confirmation_hits = 2U;
  config.elimination_hits = 1U;
  CvtrTracker tracker(config);
  tracker.step(1.0, {measurement(0.0, 0.0)});
  tracker.step(1.1, {});
  const auto deletion = tracker.step(1.2, {});
  ASSERT_EQ(deletion.deleted_tracks, 1U);
  ASSERT_EQ(tracker.track_count(), 0U);

  EXPECT_THROW((void)tracker.predicted_estimates(1.1),
               std::invalid_argument);
  EXPECT_TRUE(tracker.predicted_estimates(1.2).empty());
}

}  // namespace
}  // namespace lidar_detection
