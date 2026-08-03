#include "lidar_detection/multi_sensor_merger.hpp"
#include "lidar_detection/range_image_segmenter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace lidar_detection {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

RangeImageSegmentationConfig testConfig(std::size_t rows = 8U,
                                        std::size_t columns = 12U) {
  RangeImageSegmentationConfig config;
  config.max_rows = rows;
  config.columns = columns;
  config.min_azimuth_rad = -0.12;
  config.max_azimuth_rad = 0.12;
  config.savitzky_golay_window = 5U;
  config.ground_slope_threshold_rad = 20.0 * kPi / 180.0;
  config.minimum_ground_pair_distance_m = 0.0;
  config.segment_beta_threshold_rad = 2.5 * kPi / 180.0;
  config.ngrir_window = 9U;
  config.ngrir_max_range_difference_m = 5.0;
  return config;
}

double azimuthForColumn(const RangeImageSegmentationConfig &config,
                        std::size_t column) {
  const double resolution = (config.max_azimuth_rad - config.min_azimuth_rad) /
                            static_cast<double>(config.columns);
  return config.min_azimuth_rad +
         (static_cast<double>(column) + 0.5) * resolution;
}

PointXYZIR makePoint(double planar_range, double z, double azimuth,
                     std::uint32_t ring, double intensity,
                     std::size_t input_index) {
  PointXYZIR point;
  point.x = planar_range * std::cos(azimuth);
  point.y = planar_range * std::sin(azimuth);
  point.z = z;
  point.range = std::hypot(planar_range, z);
  point.azimuth = azimuth;
  point.elevation = std::atan2(z, planar_range);
  point.intensity = intensity;
  point.ring = ring;
  point.sensor_id = 0U;
  point.input_index = input_index;
  return point;
}

void appendVerticalPair(std::vector<PointXYZIR> &points,
                        const RangeImageSegmentationConfig &config,
                        std::size_t column, double planar_range,
                        std::size_t first_input_index) {
  const double azimuth = azimuthForColumn(config, column);
  points.push_back(
      makePoint(planar_range, 2.0, azimuth, 0U, 10.0, first_input_index));
  points.push_back(
      makePoint(planar_range, 0.0, azimuth, 1U, 10.0, first_input_index + 1U));
}

void appendGroundPair(std::vector<PointXYZIR> &points,
                      const RangeImageSegmentationConfig &config,
                      std::size_t column, double first_planar_range,
                      std::size_t first_input_index) {
  const double azimuth = azimuthForColumn(config, column);
  points.push_back(
      makePoint(first_planar_range, 0.0, azimuth, 0U, 10.0, first_input_index));
  points.push_back(makePoint(first_planar_range + 5.0, 0.0, azimuth, 1U, 10.0,
                             first_input_index + 1U));
}

struct RecoveryFixture {
  std::vector<PointXYZIR> points;
  std::size_t first_candidate{0U};
  std::size_t second_candidate{0U};
};

RangeImageSegmentationConfig recoveryConfig(std::size_t columns = 12U) {
  auto config = testConfig(2U, columns);
  config.savitzky_golay_window = 1U;
  config.ngrir_window = 3U;
  config.ngrir_observed_recovery.enabled = true;
  config.ngrir_observed_recovery.max_range_delta_m = 2.0;
  config.ngrir_observed_recovery.max_same_label_3d_distance_m = 0.5;
  return config;
}

RecoveryFixture
twoCandidateRecoveryFixture(const RangeImageSegmentationConfig &config) {
  RecoveryFixture fixture;
  appendVerticalPair(fixture.points, config, 3U, 20.0, fixture.points.size());
  fixture.first_candidate = fixture.points.size();
  const double first_azimuth = azimuthForColumn(config, 4U);
  fixture.points.push_back(
      makePoint(20.0, 2.0, first_azimuth, 0U, 10.0, fixture.points.size()));
  fixture.points.push_back(
      makePoint(25.0, 2.0, first_azimuth, 1U, 10.0, fixture.points.size()));
  appendVerticalPair(fixture.points, config, 5U, 20.0, fixture.points.size());
  fixture.second_candidate = fixture.points.size();
  const double second_azimuth = azimuthForColumn(config, 6U);
  fixture.points.push_back(
      makePoint(20.0, 2.0, second_azimuth, 0U, 10.0, fixture.points.size()));
  fixture.points.push_back(
      makePoint(25.0, 2.0, second_azimuth, 1U, 10.0, fixture.points.size()));
  appendVerticalPair(fixture.points, config, 7U, 20.0, fixture.points.size());

  // Keep the range/azimuth/elevation image internally smooth while arranging
  // original sensor-frame XYZ so candidate A is exactly 0.5 m from one
  // original endpoint and candidate B is exactly 0.5 m from A but 1.0 m from
  // the nearest original endpoint. This binds both the inclusive distance
  // boundary and the frozen, non-cascading support set.
  fixture.points[0U].x = -0.5;
  fixture.points[0U].y = 0.0;
  fixture.points[0U].z = 2.0;
  fixture.points[1U].x = -0.5;
  fixture.points[1U].y = 0.0;
  fixture.points[1U].z = 0.0;
  fixture.points[fixture.first_candidate].x = 0.0;
  fixture.points[fixture.first_candidate].y = 0.0;
  fixture.points[fixture.first_candidate].z = 2.0;
  fixture.points[fixture.first_candidate + 1U].x = 5.0;
  fixture.points[fixture.first_candidate + 1U].y = 0.0;
  fixture.points[fixture.first_candidate + 1U].z = 2.0;
  fixture.points[4U].x = 10.0;
  fixture.points[4U].y = 0.0;
  fixture.points[4U].z = 2.0;
  fixture.points[5U].x = 10.0;
  fixture.points[5U].y = 0.0;
  fixture.points[5U].z = 0.0;
  fixture.points[fixture.second_candidate].x = 0.5;
  fixture.points[fixture.second_candidate].y = 0.0;
  fixture.points[fixture.second_candidate].z = 2.0;
  fixture.points[fixture.second_candidate + 1U].x = 5.5;
  fixture.points[fixture.second_candidate + 1U].y = 0.0;
  fixture.points[fixture.second_candidate + 1U].z = 2.0;
  fixture.points[8U].x = 11.0;
  fixture.points[8U].y = 0.0;
  fixture.points[8U].z = 2.0;
  fixture.points[9U].x = 11.0;
  fixture.points[9U].y = 0.0;
  fixture.points[9U].z = 0.0;
  return fixture;
}

void expectValidPointAccounting(const SegmentationResult &result) {
  EXPECT_EQ(result.stats.valid_points,
            result.stats.clustered_input_points +
                result.stats.ground_input_points +
                result.stats.discarded_collision_input_points);
  EXPECT_EQ(result.stats.input_points,
            result.stats.valid_points + result.stats.invalid_input_points);
}

TEST(RangeImageSegmenterTest, OnlyHighestIntensityReturnIsRetainedPerPixel) {
  const RangeImageSegmentationConfig config = testConfig();
  const double azimuth = azimuthForColumn(config, 5U);
  std::vector<PointXYZIR> points{
      makePoint(20.0, 2.0, azimuth, 0U, 2.0, 100U),
      makePoint(20.0, 2.0, azimuth, 0U, 50.0, 101U),
      makePoint(20.0, 0.0, azimuth, 1U, 10.0, 102U),
  };

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);
  const std::size_t pixel = 5U;

  ASSERT_EQ(result.rows, 2U);
  ASSERT_EQ(result.labels_by_input.size(), points.size());
  EXPECT_EQ(result.stats.pixel_collisions, 1U);
  EXPECT_EQ(result.stats.intensity_replacements, 1U);
  EXPECT_EQ(result.stats.discarded_collision_input_points, 1U);
  EXPECT_EQ(result.debug.representative_input_offsets[pixel], 1U);
  EXPECT_EQ(result.labels_by_input[0U], kInvalidLabel);
  EXPECT_EQ(result.classes_by_input[0U], InputPointClass::kInvalid);
  ASSERT_GE(result.labels_by_input[1U], 0);
  EXPECT_EQ(result.labels_by_input[2U], kGroundLabel);
  ASSERT_EQ(result.clusters.size(), 1U);
  EXPECT_EQ(result.clusters.front().input_indices,
            (std::vector<std::size_t>{101U}));
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest,
     EqualIntensityCollisionDeterministicallyRetainsFirstInput) {
  const RangeImageSegmentationConfig config = testConfig();
  const double azimuth = azimuthForColumn(config, 5U);
  const std::vector<PointXYZIR> points{
      makePoint(20.0, 2.0, azimuth, 0U, 50.0, 200U),
      makePoint(20.0, 2.0, azimuth, 0U, 50.0, 201U),
      makePoint(20.0, 0.0, azimuth, 1U, 10.0, 202U),
  };

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  EXPECT_EQ(result.stats.pixel_collisions, 1U);
  EXPECT_EQ(result.stats.intensity_replacements, 0U);
  EXPECT_EQ(result.stats.discarded_collision_input_points, 1U);
  EXPECT_EQ(result.debug.representative_input_offsets[5U], 0U);
  ASSERT_GE(result.labels_by_input[0U], 0);
  EXPECT_EQ(result.labels_by_input[1U], kInvalidLabel);
  EXPECT_EQ(result.classes_by_input[1U], InputPointClass::kInvalid);
  ASSERT_EQ(result.clusters.size(), 1U);
  EXPECT_EQ(result.clusters.front().input_indices,
            (std::vector<std::size_t>{200U}));
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest,
     BoundedMultiRowHolesUseNearestEndpointArithmeticMean) {
  const RangeImageSegmentationConfig config = testConfig(4U, 8U);
  const std::size_t column = 3U;
  const double center_azimuth = azimuthForColumn(config, column);
  const double resolution = (config.max_azimuth_rad - config.min_azimuth_rad) /
                            static_cast<double>(config.columns);
  const std::vector<PointXYZIR> points{
      makePoint(10.0, 3.0, center_azimuth + 0.2 * resolution, 0U, 10.0, 300U),
      makePoint(40.0, 0.0, center_azimuth - 0.2 * resolution, 3U, 10.0, 301U),
  };
  const std::vector<double> layer_medians{0.3, 0.2, 0.1, 0.0};

  const SegmentationResult result =
      RangeImageSegmenter(config).segment(points, layer_medians);

  ASSERT_EQ(result.rows, 4U);
  ASSERT_EQ(result.stats.column_hole_fills, 2U);
  const double expected_range = 0.5 * (points[0U].range + points[1U].range);
  const double expected_elevation =
      0.5 * (points[0U].elevation + points[1U].elevation);
  const std::size_t first_hole = config.columns + column;
  const std::size_t second_hole = 2U * config.columns + column;
  EXPECT_NEAR(result.debug.range_m[first_hole], expected_range, 1.0e-12);
  EXPECT_NEAR(result.debug.range_m[second_hole], expected_range, 1.0e-12);
  EXPECT_NEAR(result.debug.elevation_rad[first_hole], expected_elevation,
              1.0e-12);
  EXPECT_NEAR(result.debug.elevation_rad[second_hole], expected_elevation,
              1.0e-12);

  const double cos_elevation = std::cos(expected_elevation);
  const double filled_x =
      expected_range * cos_elevation * std::cos(center_azimuth);
  const double filled_y =
      expected_range * cos_elevation * std::sin(center_azimuth);
  const double filled_z = expected_range * std::sin(expected_elevation);
  const double expected_slope =
      std::atan2(std::abs(points[0U].z - filled_z),
                 std::hypot(points[0U].x - filled_x, points[0U].y - filled_y));
  EXPECT_NEAR(result.debug.raw_slope_rad[column], expected_slope, 1.0e-12);
  EXPECT_FALSE(std::isfinite(result.debug.raw_slope_rad[first_hole]));
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest, EdgeHolesCopyOnlyObservedSameColumnNeighbor) {
  const RangeImageSegmentationConfig config = testConfig(4U, 8U);
  const std::size_t column = 3U;
  const double center_azimuth = azimuthForColumn(config, column);
  const double resolution = (config.max_azimuth_rad - config.min_azimuth_rad) /
                            static_cast<double>(config.columns);
  const std::vector<PointXYZIR> points{
      makePoint(20.0, 2.0, center_azimuth + 0.25 * resolution, 2U, 10.0, 400U),
  };
  const std::vector<double> layer_medians{0.3, 0.2, 0.1, 0.0};

  const SegmentationResult result =
      RangeImageSegmenter(config).segment(points, layer_medians);

  ASSERT_EQ(result.rows, 4U);
  EXPECT_EQ(result.stats.column_hole_fills, 3U);
  for (const std::size_t row : {0U, 1U, 3U}) {
    const std::size_t pixel = row * config.columns + column;
    EXPECT_NEAR(result.debug.range_m[pixel], points[0U].range, 1.0e-12);
    EXPECT_NEAR(result.debug.elevation_rad[pixel], points[0U].elevation,
                1.0e-12);
  }
  // Synthetic copies are reconstructed at the column-center azimuth. They
  // therefore have a finite zero slope to the same-range/elevation observed
  // return even though that return lies away from the bin center.
  EXPECT_NEAR(result.debug.raw_slope_rad[config.columns + column], 0.0,
              1.0e-12);
  EXPECT_NEAR(result.debug.raw_slope_rad[2U * config.columns + column], 0.0,
              1.0e-12);
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest, FinalBottomRowAlwaysRemainsGround) {
  const RangeImageSegmentationConfig config = testConfig(2U, 8U);
  const std::size_t column = 3U;
  const double azimuth = azimuthForColumn(config, column);
  const std::vector<PointXYZIR> points{
      makePoint(20.0, 3.0, azimuth, 0U, 10.0, 500U),
      makePoint(20.0, 0.0, azimuth, 1U, 10.0, 501U),
  };

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);
  const std::size_t bottom_pixel = config.columns + column;

  ASSERT_GE(result.labels_by_input[0U], 0);
  EXPECT_EQ(result.labels_by_input[1U], kGroundLabel);
  EXPECT_EQ(result.classes_by_input[1U], InputPointClass::kGround);
  EXPECT_TRUE(result.debug.observed[bottom_pixel]);
  EXPECT_FALSE(result.debug.non_ground[bottom_pixel]);
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest,
     AccountingSeparatesInvalidInputsFromDiscardedCollisions) {
  const RangeImageSegmentationConfig config = testConfig();
  const double azimuth = azimuthForColumn(config, 5U);
  std::vector<PointXYZIR> points{
      makePoint(20.0, 2.0, azimuth, 0U, 2.0, 600U),
      makePoint(20.0, 2.0, azimuth, 0U, 50.0, 601U),
      makePoint(20.0, 0.0, azimuth, 1U, 10.0, 602U),
      makePoint(30.0, 0.0, azimuth, 1U, 10.0, 603U),
  };
  points.back().x = std::numeric_limits<double>::quiet_NaN();

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  EXPECT_EQ(result.stats.input_points, 4U);
  EXPECT_EQ(result.stats.valid_points, 3U);
  EXPECT_EQ(result.stats.invalid_input_points, 1U);
  EXPECT_EQ(result.stats.clustered_input_points, 1U);
  EXPECT_EQ(result.stats.ground_input_points, 1U);
  EXPECT_EQ(result.stats.discarded_collision_input_points, 1U);
  EXPECT_EQ(result.labels_by_input[0U], kInvalidLabel);
  EXPECT_EQ(result.classes_by_input[0U], InputPointClass::kInvalid);
  EXPECT_EQ(result.labels_by_input[3U], kInvalidLabel);
  EXPECT_EQ(result.classes_by_input[3U], InputPointClass::kInvalid);
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest, GeometricSlopeSeparatesGroundFromWall) {
  const RangeImageSegmentationConfig config = testConfig();

  const double ground_azimuth = azimuthForColumn(config, 2U);
  const std::vector<PointXYZIR> ground_points{
      makePoint(10.0, 0.0, ground_azimuth, 0U, 10.0, 0U),
      makePoint(15.0, 0.0, ground_azimuth, 1U, 10.0, 1U),
  };
  const SegmentationResult ground =
      RangeImageSegmenter(config).segment(ground_points);
  EXPECT_EQ(ground.labels_by_input[0U], kGroundLabel);
  EXPECT_EQ(ground.labels_by_input[1U], kGroundLabel);
  EXPECT_NEAR(ground.debug.raw_slope_rad[2U], 0.0, 1.0e-12);

  const double wall_azimuth = azimuthForColumn(config, 8U);
  const std::vector<PointXYZIR> wall_points{
      makePoint(20.0, 3.0, wall_azimuth, 0U, 10.0, 2U),
      makePoint(20.0, 0.0, wall_azimuth, 1U, 10.0, 3U),
  };
  const SegmentationResult wall =
      RangeImageSegmenter(config).segment(wall_points);
  EXPECT_GE(wall.labels_by_input[0U], 0);
  EXPECT_EQ(wall.labels_by_input[1U], kGroundLabel);
  EXPECT_NEAR(wall.debug.raw_slope_rad[8U], kPi / 2.0, 1.0e-12);
}

TEST(RangeImageSegmenterTest,
     MinimumGroundPairDistanceRejectsOnlySubPrecisionVector) {
  RangeImageSegmentationConfig baseline_config = testConfig(3U, 8U);
  baseline_config.savitzky_golay_window = 3U;
  const std::size_t column = 3U;
  const double azimuth = azimuthForColumn(baseline_config, column);

  // The first two returns differ by only 8 mm in 3D but independent
  // horizontal/vertical quantization makes their connecting vector exceed the
  // 20-degree slope threshold. The third return provides an observable,
  // horizontal support sample for the local SG estimate.
  const std::vector<PointXYZIR> points{
      makePoint(10.000, 0.006, azimuth, 0U, 10.0, 0U),
      makePoint(10.006, 0.001, azimuth, 1U, 10.0, 1U),
      makePoint(15.006, 0.001, azimuth, 2U, 10.0, 2U),
  };
  const SegmentationResult baseline =
      RangeImageSegmenter(baseline_config).segment(points);
  const std::size_t first_pixel = column;
  ASSERT_TRUE(std::isfinite(baseline.debug.raw_slope_rad[first_pixel]));
  EXPECT_GT(baseline.debug.raw_slope_rad[first_pixel],
            baseline_config.ground_slope_threshold_rad);
  EXPECT_EQ(baseline.stats.observed_ground_pairs_below_minimum_distance, 0U);

  RangeImageSegmentationConfig guarded_config = baseline_config;
  guarded_config.minimum_ground_pair_distance_m = 0.01;
  const SegmentationResult guarded =
      RangeImageSegmenter(guarded_config).segment(points);
  EXPECT_FALSE(std::isfinite(guarded.debug.raw_slope_rad[first_pixel]));
  EXPECT_EQ(guarded.stats.observed_ground_pairs_below_minimum_distance, 1U);
  EXPECT_EQ(guarded.stats.ground_guard_zero_support_observed_pixels, 0U);
  EXPECT_TRUE(std::isfinite(guarded.debug.smoothed_slope_rad[first_pixel]));
  EXPECT_EQ(guarded.labels_by_input[0U], kGroundLabel);
  EXPECT_EQ(guarded.labels_by_input[1U], kGroundLabel);
  EXPECT_EQ(guarded.labels_by_input[2U], kGroundLabel);
}

TEST(RangeImageSegmenterTest,
     MinimumGroundPairDistanceUsesStrictLowerBoundaryAndPreservesWall) {
  RangeImageSegmentationConfig config = testConfig(2U, 8U);
  config.savitzky_golay_window = 1U;
  config.minimum_ground_pair_distance_m = 0.01;
  const double ground_azimuth = azimuthForColumn(config, 2U);
  std::vector<PointXYZIR> boundary_ground{
      makePoint(10.0, 0.0, ground_azimuth, 0U, 10.0, 0U),
      makePoint(10.01, 0.0, ground_azimuth, 1U, 10.0, 1U),
  };
  // Make the connecting vector exactly equal to the configured double value
  // so this test binds the strict '<' boundary without trigonometric
  // round-off from makePoint().
  boundary_ground[0U].x = 0.0;
  boundary_ground[0U].y = 0.0;
  boundary_ground[0U].range = 10.0;
  boundary_ground[1U].x = config.minimum_ground_pair_distance_m;
  boundary_ground[1U].y = 0.0;
  boundary_ground[1U].range = 10.01;
  const SegmentationResult boundary =
      RangeImageSegmenter(config).segment(boundary_ground);
  EXPECT_TRUE(std::isfinite(boundary.debug.raw_slope_rad[2U]));
  EXPECT_EQ(boundary.stats.observed_ground_pairs_below_minimum_distance, 0U);

  const double wall_azimuth = azimuthForColumn(config, 6U);
  const std::vector<PointXYZIR> wall{
      makePoint(20.0, 0.02, wall_azimuth, 0U, 10.0, 2U),
      makePoint(20.0, 0.00, wall_azimuth, 1U, 10.0, 3U),
  };
  const SegmentationResult wall_result =
      RangeImageSegmenter(config).segment(wall);
  EXPECT_TRUE(std::isfinite(wall_result.debug.raw_slope_rad[6U]));
  EXPECT_NEAR(wall_result.debug.raw_slope_rad[6U], kPi / 2.0, 1.0e-12);
  EXPECT_GE(wall_result.labels_by_input[0U], 0);
  EXPECT_EQ(wall_result.stats.observed_ground_pairs_below_minimum_distance, 0U);
}

TEST(RangeImageSegmenterTest,
     MinimumGroundPairDistanceLeavesMeanFilledPairsOnPaperPath) {
  RangeImageSegmentationConfig config = testConfig(3U, 8U);
  config.savitzky_golay_window = 1U;
  config.minimum_ground_pair_distance_m = 0.01;
  const std::size_t column = 3U;
  const double azimuth = azimuthForColumn(config, column);
  const std::vector<PointXYZIR> points{
      makePoint(10.000, 0.006, azimuth, 0U, 10.0, 0U),
      makePoint(10.012, 0.000, azimuth, 2U, 10.0, 1U),
  };
  const std::vector<double> layer_medians{
      points[0U].elevation,
      0.5 * (points[0U].elevation + points[1U].elevation),
      points[1U].elevation,
  };

  const SegmentationResult result =
      RangeImageSegmenter(config).segment(points, layer_medians);

  ASSERT_EQ(result.stats.column_hole_fills, 1U);
  EXPECT_EQ(result.stats.observed_ground_pairs_below_minimum_distance, 0U);
  EXPECT_TRUE(std::isfinite(result.debug.raw_slope_rad[column]));
  EXPECT_TRUE(
      std::isfinite(result.debug.raw_slope_rad[config.columns + column]));
}

TEST(RangeImageSegmenterTest, RejectsInvalidMinimumGroundPairDistance) {
  RangeImageSegmentationConfig negative = testConfig();
  negative.minimum_ground_pair_distance_m = -0.01;
  EXPECT_THROW(static_cast<void>(RangeImageSegmenter{negative}),
               std::invalid_argument);

  RangeImageSegmentationConfig non_finite = testConfig();
  non_finite.minimum_ground_pair_distance_m =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(static_cast<void>(RangeImageSegmenter{non_finite}),
               std::invalid_argument);
}

TEST(RangeImageSegmenterTest, NgrirBridgesOnlySimilarDepthComponents) {
  const RangeImageSegmentationConfig config = testConfig();

  std::vector<PointXYZIR> similar_depth;
  appendVerticalPair(similar_depth, config, 2U, 20.0, 0U);
  appendVerticalPair(similar_depth, config, 3U, 20.0, 2U);
  appendVerticalPair(similar_depth, config, 5U, 23.0, 4U);
  appendVerticalPair(similar_depth, config, 6U, 23.0, 6U);
  const SegmentationResult repaired =
      RangeImageSegmenter(config).segment(similar_depth);
  EXPECT_EQ(repaired.stats.ngrir_bridge_pairs, 2U);
  EXPECT_EQ(repaired.stats.ngrir_filled_pixels, 1U);
  EXPECT_EQ(repaired.clusters.size(), 1U);
  EXPECT_EQ(repaired.labels_by_input[0U], repaired.labels_by_input[4U]);
  const double expected_mean_range =
      0.25 * (similar_depth[0U].range + similar_depth[2U].range +
              similar_depth[4U].range + similar_depth[6U].range);
  EXPECT_NEAR(repaired.debug.range_m[4U], expected_mean_range, 1.0e-12);

  std::vector<PointXYZIR> depth_jump;
  appendVerticalPair(depth_jump, config, 2U, 20.0, 0U);
  appendVerticalPair(depth_jump, config, 4U, 25.0, 2U);
  // Equation (3) uses a strict "< thr" check: exactly 5 m must not bridge.
  depth_jump[2U].range = depth_jump[0U].range + 5.0;
  ASSERT_DOUBLE_EQ(depth_jump[2U].range - depth_jump[0U].range, 5.0);
  const SegmentationResult not_repaired =
      RangeImageSegmenter(config).segment(depth_jump);
  EXPECT_EQ(not_repaired.stats.ngrir_bridge_pairs, 0U);
  EXPECT_EQ(not_repaired.stats.ngrir_filled_pixels, 0U);
  EXPECT_EQ(not_repaired.clusters.size(), 2U);
  EXPECT_NE(not_repaired.labels_by_input[0U], not_repaired.labels_by_input[2U]);
}

TEST(RangeImageSegmenterTest,
     NgrirVirtualBridgeDoesNotRelabelADeeperObservedReturn) {
  const RangeImageSegmentationConfig config = testConfig();
  std::vector<PointXYZIR> points;
  appendVerticalPair(points, config, 2U, 20.0, points.size());
  appendVerticalPair(points, config, 3U, 20.0, points.size());

  // A real, horizontal return is visible through the object gap.  NGRIR may
  // use this pixel as a virtual bridge at about 20 m, but the original 50 m
  // return must remain ground rather than stretching the object cluster.
  const double middle_azimuth = azimuthForColumn(config, 4U);
  const std::size_t deeper_offset = points.size();
  points.push_back(
      makePoint(50.0, 0.0, middle_azimuth, 0U, 10.0, points.size()));
  points.push_back(
      makePoint(55.0, 0.0, middle_azimuth, 1U, 10.0, points.size()));

  appendVerticalPair(points, config, 5U, 20.0, points.size());
  appendVerticalPair(points, config, 6U, 20.0, points.size());

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);
  ASSERT_EQ(result.stats.ngrir_bridge_pairs, 2U);
  ASSERT_EQ(result.stats.ngrir_repaired_observed_pixels, 1U);
  EXPECT_EQ(result.stats.ngrir_recovered_observed_pixels, 0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_range_rejected_pixels, 0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_no_same_label_support_pixels,
            0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_distance_rejected_pixels, 0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_hash_voxels, 0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_exact_distance_checks, 0U);
  ASSERT_EQ(result.clusters.size(), 1U);
  EXPECT_EQ(result.labels_by_input[0U], result.labels_by_input[6U]);
  EXPECT_EQ(result.labels_by_input[deeper_offset], kGroundLabel);
  EXPECT_EQ(result.classes_by_input[deeper_offset], InputPointClass::kGround);
}

TEST(RangeImageSegmenterTest,
     NgrirDoesNotFillAnAsymmetricTwoCellGapFromFacingEndpoints) {
  const RangeImageSegmentationConfig config = testConfig();
  std::vector<PointXYZIR> points;
  appendVerticalPair(points, config, 3U, 20.0, points.size());
  appendVerticalPair(points, config, 6U, 23.0, points.size());

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  EXPECT_EQ(result.stats.ngrir_bridge_pairs, 0U);
  EXPECT_EQ(result.stats.ngrir_filled_pixels, 0U);
  ASSERT_EQ(result.clusters.size(), 2U);
  EXPECT_NE(result.labels_by_input[0U], result.labels_by_input[2U]);
}

TEST(RangeImageSegmenterTest,
     NgrirWindowSizeNineUsesRadiusFourAndExcludesRadiusFive) {
  RangeImageSegmentationConfig config = testConfig(2U, 13U);

  std::vector<PointXYZIR> radius_four;
  appendVerticalPair(radius_four, config, 2U, 20.0, radius_four.size());
  appendGroundPair(radius_four, config, 6U, 50.0, radius_four.size());
  appendVerticalPair(radius_four, config, 10U, 20.0, radius_four.size());
  const SegmentationResult inside =
      RangeImageSegmenter(config).segment(radius_four);
  EXPECT_EQ(inside.stats.ngrir_bridge_pairs, 1U);
  EXPECT_EQ(inside.stats.ngrir_filled_pixels, 1U);
  EXPECT_TRUE(inside.debug.ngrir_repaired[6U]);

  std::vector<PointXYZIR> radius_five;
  appendVerticalPair(radius_five, config, 1U, 20.0, radius_five.size());
  appendGroundPair(radius_five, config, 6U, 50.0, radius_five.size());
  appendVerticalPair(radius_five, config, 11U, 20.0, radius_five.size());
  const SegmentationResult outside =
      RangeImageSegmenter(config).segment(radius_five);
  EXPECT_EQ(outside.stats.ngrir_bridge_pairs, 0U);
  EXPECT_EQ(outside.stats.ngrir_filled_pixels, 0U);
  EXPECT_FALSE(outside.debug.ngrir_repaired[6U]);
}

TEST(RangeImageSegmenterTest, NgrirMeanUsesOnlyEligibleSymmetricPairMembers) {
  RangeImageSegmentationConfig config = testConfig(2U, 13U);
  std::vector<PointXYZIR> points;
  appendVerticalPair(points, config, 4U, 100.0, points.size());
  appendVerticalPair(points, config, 5U, 20.0, points.size());
  appendGroundPair(points, config, 6U, 50.0, points.size());
  appendVerticalPair(points, config, 7U, 22.0, points.size());

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  ASSERT_EQ(result.stats.ngrir_bridge_pairs, 1U);
  ASSERT_TRUE(result.debug.ngrir_repaired[6U]);
  EXPECT_NEAR(result.debug.range_m[6U],
              0.5 * (points[2U].range + points[6U].range), 1.0e-12);
}

TEST(RangeImageSegmenterTest, NgrirRepairsAreNonCascading) {
  RangeImageSegmentationConfig config = testConfig(2U, 10U);
  std::vector<PointXYZIR> points;
  appendVerticalPair(points, config, 2U, 20.0, points.size());
  appendVerticalPair(points, config, 4U, 20.0, points.size());
  appendVerticalPair(points, config, 7U, 20.0, points.size());

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  ASSERT_TRUE(result.debug.ngrir_repaired[3U]);
  // Column 5 would gain a +/-2 pair only by reusing repaired column 3.
  EXPECT_FALSE(result.debug.ngrir_repaired[5U]);
}

TEST(RangeImageSegmenterTest, NgrirPreservesObservedTargetElevation) {
  RangeImageSegmentationConfig config = testConfig(2U, 10U);
  std::vector<PointXYZIR> points;
  appendVerticalPair(points, config, 3U, 20.0, points.size());
  const std::size_t target_offset = points.size();
  appendGroundPair(points, config, 4U, 50.0, points.size());
  appendVerticalPair(points, config, 5U, 20.0, points.size());
  const double measured_elevation = points[target_offset].elevation;

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  ASSERT_TRUE(result.debug.ngrir_repaired[4U]);
  EXPECT_DOUBLE_EQ(result.debug.elevation_rad[4U], measured_elevation);
  EXPECT_EQ(result.labels_by_input[target_offset], kGroundLabel);
  EXPECT_EQ(result.classes_by_input[target_offset], InputPointClass::kGround);
}

TEST(RangeImageSegmenterTest,
     NgrirObservedRecoveryUsesInclusiveFrozenOriginalSupport) {
  const auto config = recoveryConfig();
  const auto fixture = twoCandidateRecoveryFixture(config);
  const auto original_first = fixture.points[fixture.first_candidate];

  const SegmentationResult result =
      RangeImageSegmenter(config).segment(fixture.points);

  ASSERT_EQ(result.stats.ngrir_repaired_observed_pixels, 2U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_range_rejected_pixels, 0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_no_same_label_support_pixels,
            0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_distance_rejected_pixels, 1U);
  EXPECT_EQ(result.stats.ngrir_recovered_observed_pixels, 1U);
  EXPECT_GT(result.stats.ngrir_observed_recovery_hash_voxels, 0U);
  EXPECT_GT(result.stats.ngrir_observed_recovery_exact_distance_checks, 0U);

  const auto recovered_label = result.labels_by_input[fixture.first_candidate];
  ASSERT_GE(recovered_label, 0);
  EXPECT_EQ(result.classes_by_input[fixture.first_candidate],
            InputPointClass::kNgrirRecovered);
  EXPECT_EQ(result.labels_by_input[fixture.second_candidate], kGroundLabel);
  EXPECT_EQ(result.classes_by_input[fixture.second_candidate],
            InputPointClass::kGround);
  EXPECT_EQ(recovered_label, result.labels_by_input[0U]);
  ASSERT_LT(static_cast<std::size_t>(recovered_label), result.clusters.size());
  const auto &members =
      result.clusters[static_cast<std::size_t>(recovered_label)].input_offsets;
  EXPECT_EQ(std::count(members.begin(), members.end(), fixture.first_candidate),
            1);
  EXPECT_EQ(
      std::count(members.begin(), members.end(), fixture.second_candidate), 0);
  // segment() accepts a const point vector: recovery labels the untouched
  // original return and never substitutes repaired synthetic geometry.
  EXPECT_DOUBLE_EQ(fixture.points[fixture.first_candidate].x, original_first.x);
  EXPECT_DOUBLE_EQ(fixture.points[fixture.first_candidate].range,
                   original_first.range);
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest,
     NgrirObservedRecoveryPreservesOriginalPointThroughMergeCleanupModes) {
  const auto segmentation_config = recoveryConfig();
  auto fixture = twoCandidateRecoveryFixture(segmentation_config);
  // Keep this measured range distinct from the synthetic NGRIR mean while
  // remaining inside the recovery gate. This makes a repaired-range leak into
  // the merged output observable rather than accidentally value-equivalent.
  fixture.points[fixture.first_candidate].range += 1.0;
  // Give the recovered measured return a real 10 cm vertical extent relative
  // to its nearby original support, while keeping their 3-D distance well
  // inside the 0.5 m frozen-support radius. The retained cleanup branch is
  // therefore exercised by measured geometry rather than a synthetic cell.
  fixture.points[fixture.first_candidate].x = -0.4;
  fixture.points[fixture.first_candidate].z = 2.1;
  const PointXYZIR original = fixture.points[fixture.first_candidate];

  const SegmentationResult segmentation =
      RangeImageSegmenter(segmentation_config).segment(fixture.points);
  ASSERT_EQ(segmentation.stats.ngrir_recovered_observed_pixels, 1U);
  ASSERT_EQ(segmentation.classes_by_input[fixture.first_candidate],
            InputPointClass::kNgrirRecovered);
  ASSERT_GE(segmentation.labels_by_input[fixture.first_candidate], 0);

  SensorSegmentation sensor;
  sensor.sensor_id = 0U;
  sensor.min_azimuth_rad = segmentation_config.min_azimuth_rad;
  sensor.max_azimuth_rad = segmentation_config.max_azimuth_rad;
  sensor.points = fixture.points;
  sensor.segmentation = segmentation;

  MultiSensorMergeConfig retained_config;
  retained_config.seams.clear();
  retained_config.vertical_ground_cleanup.enabled = true;
  retained_config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  ASSERT_EQ(
      retained_config.vertical_ground_cleanup.minimum_elevated_cluster_points,
      1U);
  const MultiSensorMerger retained_merger(retained_config);
  const auto retained_full = retained_merger.merge({sensor}, true);
  const auto retained_compact = retained_merger.merge({sensor}, false);

  for (const auto *result : {&retained_full, &retained_compact}) {
    EXPECT_EQ(result->stats.recovered_input_points, 1U);
    EXPECT_EQ(
        result->stats.vertical_ground_cleanup_retained_recovered_points, 1U);
    EXPECT_EQ(
        result->stats.vertical_ground_cleanup_reclassified_recovered_points,
        0U);
    EXPECT_EQ(
        result->stats.recovered_input_points,
        result->stats.vertical_ground_cleanup_retained_recovered_points +
            result->stats
                .vertical_ground_cleanup_reclassified_recovered_points);

    const auto recovered =
        std::find_if(result->points.begin(), result->points.end(),
                     [&original](const MergedPoint &point) {
                       return point.source_index == original.input_index;
                     });
    ASSERT_NE(recovered, result->points.end());
    EXPECT_DOUBLE_EQ(recovered->x, original.x);
    EXPECT_DOUBLE_EQ(recovered->y, original.y);
    EXPECT_DOUBLE_EQ(recovered->z, original.z);
    EXPECT_DOUBLE_EQ(recovered->range, original.range);
    EXPECT_EQ(recovered->point_class, InputPointClass::kNgrirRecovered);
    EXPECT_GE(recovered->label, 0);
  }

  // Exercise the other cleanup branch with the same real recovery result.
  // Every measured fixture cluster spans far less than 100 m vertically.
  MultiSensorMergeConfig reclassified_config = retained_config;
  reclassified_config.vertical_ground_cleanup.minimum_vertical_span_m = 100.0;
  reclassified_config.vertical_ground_cleanup.maximum_ground_height_m = 100.0;
  const MultiSensorMerger reclassified_merger(reclassified_config);
  const auto reclassified_full = reclassified_merger.merge({sensor}, true);
  const auto reclassified_compact = reclassified_merger.merge({sensor}, false);

  for (const auto *result : {&reclassified_full, &reclassified_compact}) {
    EXPECT_EQ(result->stats.recovered_input_points, 1U);
    EXPECT_EQ(
        result->stats.vertical_ground_cleanup_retained_recovered_points, 0U);
    EXPECT_EQ(
        result->stats.vertical_ground_cleanup_reclassified_recovered_points,
        1U);
    EXPECT_EQ(
        result->stats.recovered_input_points,
        result->stats.vertical_ground_cleanup_retained_recovered_points +
            result->stats
                .vertical_ground_cleanup_reclassified_recovered_points);
  }

  const auto reclassified =
      std::find_if(reclassified_full.points.begin(),
                   reclassified_full.points.end(),
                   [&original](const MergedPoint &point) {
                     return point.source_index == original.input_index;
                   });
  ASSERT_NE(reclassified, reclassified_full.points.end());
  EXPECT_DOUBLE_EQ(reclassified->x, original.x);
  EXPECT_DOUBLE_EQ(reclassified->y, original.y);
  EXPECT_DOUBLE_EQ(reclassified->z, original.z);
  EXPECT_DOUBLE_EQ(reclassified->range, original.range);
  EXPECT_EQ(reclassified->point_class, InputPointClass::kGround);
  EXPECT_EQ(reclassified->label, kGroundLabel);
  EXPECT_EQ(std::count_if(reclassified_compact.points.begin(),
                          reclassified_compact.points.end(),
                          [&original](const MergedPoint &point) {
                            return point.source_index == original.input_index;
                          }),
            0);
}

TEST(RangeImageSegmenterTest, NgrirObservedRecoveryRangeBoundaryIsInclusive) {
  auto config = recoveryConfig();
  auto fixture = twoCandidateRecoveryFixture(config);
  const double repaired_mean =
      0.5 * (fixture.points[0U].range + fixture.points[4U].range);
  fixture.points[fixture.first_candidate].range =
      repaired_mean + config.ngrir_observed_recovery.max_range_delta_m;
  fixture.points[fixture.second_candidate].range = repaired_mean + 3.0;

  const auto boundary = RangeImageSegmenter(config).segment(fixture.points);
  EXPECT_EQ(boundary.classes_by_input[fixture.first_candidate],
            InputPointClass::kNgrirRecovered);
  EXPECT_EQ(boundary.classes_by_input[fixture.second_candidate],
            InputPointClass::kGround);
  EXPECT_EQ(boundary.stats.ngrir_recovered_observed_pixels, 1U);
  EXPECT_EQ(boundary.stats.ngrir_observed_recovery_range_rejected_pixels, 1U);

  fixture.points[fixture.first_candidate].range = std::nextafter(
      repaired_mean + config.ngrir_observed_recovery.max_range_delta_m,
      std::numeric_limits<double>::infinity());
  const auto above = RangeImageSegmenter(config).segment(fixture.points);
  EXPECT_EQ(above.classes_by_input[fixture.first_candidate],
            InputPointClass::kGround);
  EXPECT_EQ(above.stats.ngrir_recovered_observed_pixels, 0U);
  EXPECT_EQ(above.stats.ngrir_observed_recovery_range_rejected_pixels, 2U);
}

TEST(RangeImageSegmenterTest,
     NgrirObservedRecoveryRejectsNearbyPointFromDifferentBfsLabel) {
  auto config = recoveryConfig(13U);
  config.ngrir_window = 9U;
  std::vector<PointXYZIR> points;
  appendVerticalPair(points, config, 2U, 20.0, points.size());
  const std::size_t candidate = points.size();
  const double target_azimuth = azimuthForColumn(config, 6U);
  points.push_back(
      makePoint(20.0, 2.0, target_azimuth, 0U, 10.0, points.size()));
  points.push_back(
      makePoint(25.0, 2.0, target_azimuth, 1U, 10.0, points.size()));
  appendVerticalPair(points, config, 10U, 20.0, points.size());
  // Make an original endpoint spatially identical to the candidate. The four
  // empty image columns still leave it in a different BFS component.
  points[0U].x = points[candidate].x;
  points[0U].y = points[candidate].y;
  points[0U].z = points[candidate].z;
  points[1U].x = points[candidate].x;
  points[1U].y = points[candidate].y;
  points[1U].z = 0.0;

  const auto result = RangeImageSegmenter(config).segment(points);

  ASSERT_EQ(result.stats.ngrir_repaired_observed_pixels, 1U);
  EXPECT_EQ(result.stats.ngrir_recovered_observed_pixels, 0U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_no_same_label_support_pixels,
            1U);
  EXPECT_EQ(result.stats.ngrir_observed_recovery_distance_rejected_pixels, 0U);
  EXPECT_EQ(result.labels_by_input[candidate], kGroundLabel);
  EXPECT_EQ(result.classes_by_input[candidate], InputPointClass::kGround);
}

TEST(RangeImageSegmenterTest,
     NgrirObservedRecoveryProductionOutputIgnoresDebugCollection) {
  auto debug_config = recoveryConfig();
  debug_config.collect_debug_images = true;
  const auto fixture = twoCandidateRecoveryFixture(debug_config);
  const auto debug = RangeImageSegmenter(debug_config).segment(fixture.points);

  auto compact_config = debug_config;
  compact_config.collect_debug_images = false;
  const auto compact =
      RangeImageSegmenter(compact_config).segment(fixture.points);

  EXPECT_EQ(compact.labels_by_input, debug.labels_by_input);
  EXPECT_EQ(compact.classes_by_input, debug.classes_by_input);
  ASSERT_EQ(compact.clusters.size(), debug.clusters.size());
  for (std::size_t label = 0U; label < compact.clusters.size(); ++label) {
    EXPECT_EQ(compact.clusters[label].input_offsets,
              (std::vector<std::size_t>{}));
    EXPECT_EQ(compact.clusters[label].input_indices,
              (std::vector<std::size_t>{}));
    EXPECT_FALSE(debug.clusters[label].input_offsets.empty());
  }
  EXPECT_TRUE(compact.debug.observed.empty());
  EXPECT_EQ(compact.stats.ngrir_repaired_observed_pixels,
            debug.stats.ngrir_repaired_observed_pixels);
  EXPECT_EQ(compact.stats.ngrir_recovered_observed_pixels,
            debug.stats.ngrir_recovered_observed_pixels);
  EXPECT_EQ(compact.stats.clustered_input_points,
            debug.stats.clustered_input_points);
  EXPECT_EQ(compact.stats.ground_input_points, debug.stats.ground_input_points);
  expectValidPointAccounting(compact);
}

TEST(RangeImageSegmenterTest,
     NgrirObservedRecoveryDoesNotRelabelDiscardedCollisionReturn) {
  const auto config = recoveryConfig();
  auto fixture = twoCandidateRecoveryFixture(config);
  PointXYZIR weaker_collision = fixture.points[fixture.first_candidate];
  weaker_collision.intensity =
      fixture.points[fixture.first_candidate].intensity - 1.0;
  weaker_collision.input_index = fixture.points.size();
  const std::size_t collision_offset = fixture.points.size();
  fixture.points.push_back(weaker_collision);

  const auto result = RangeImageSegmenter(config).segment(fixture.points);

  ASSERT_EQ(result.stats.pixel_collisions, 1U);
  ASSERT_EQ(result.stats.discarded_collision_input_points, 1U);
  EXPECT_EQ(result.stats.ngrir_recovered_observed_pixels, 1U);
  EXPECT_EQ(result.classes_by_input[fixture.first_candidate],
            InputPointClass::kNgrirRecovered);
  EXPECT_GE(result.labels_by_input[fixture.first_candidate], 0);
  EXPECT_EQ(result.classes_by_input[collision_offset],
            InputPointClass::kInvalid);
  EXPECT_EQ(result.labels_by_input[collision_offset], kInvalidLabel);
  expectValidPointAccounting(result);
}

TEST(RangeImageSegmenterTest,
     NgrirObservedRecoveryUsesResolvedRangeFallbackAndStillAppliesGate) {
  const auto config = recoveryConfig();

  for (const double invalid_raw_range :
       {std::numeric_limits<double>::quiet_NaN(), 0.0}) {
    auto fixture = twoCandidateRecoveryFixture(config);
    fixture.points[0U].x = 19.5;
    fixture.points[1U].x = 19.5;
    fixture.points[fixture.first_candidate].x = 20.0;
    fixture.points[fixture.first_candidate].range = invalid_raw_range;

    const auto result = RangeImageSegmenter(config).segment(fixture.points);

    EXPECT_EQ(result.classes_by_input[fixture.first_candidate],
              InputPointClass::kNgrirRecovered);
    EXPECT_EQ(result.stats.ngrir_recovered_observed_pixels, 1U);
    EXPECT_EQ(result.stats.ngrir_observed_recovery_range_rejected_pixels, 0U);
  }

  auto beyond_limit = twoCandidateRecoveryFixture(config);
  beyond_limit.points[0U].x = 22.5;
  beyond_limit.points[1U].x = 22.5;
  beyond_limit.points[beyond_limit.first_candidate].x = 23.0;
  beyond_limit.points[beyond_limit.first_candidate].range =
      std::numeric_limits<double>::quiet_NaN();

  const auto rejected =
      RangeImageSegmenter(config).segment(beyond_limit.points);

  EXPECT_EQ(rejected.classes_by_input[beyond_limit.first_candidate],
            InputPointClass::kGround);
  EXPECT_EQ(rejected.stats.ngrir_recovered_observed_pixels, 0U);
  EXPECT_GE(rejected.stats.ngrir_observed_recovery_range_rejected_pixels, 1U);
}

TEST(RangeImageSegmenterTest, RejectsInvalidNgrirObservedRecoveryConfig) {
  auto negative_range = recoveryConfig();
  negative_range.ngrir_observed_recovery.enabled = false;
  negative_range.ngrir_observed_recovery.max_range_delta_m = -0.01;
  EXPECT_THROW(static_cast<void>(RangeImageSegmenter{negative_range}),
               std::invalid_argument);

  auto non_finite_range = recoveryConfig();
  non_finite_range.ngrir_observed_recovery.max_range_delta_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW(static_cast<void>(RangeImageSegmenter{non_finite_range}),
               std::invalid_argument);

  auto zero_distance = recoveryConfig();
  zero_distance.ngrir_observed_recovery.max_same_label_3d_distance_m = 0.0;
  EXPECT_THROW(static_cast<void>(RangeImageSegmenter{zero_distance}),
               std::invalid_argument);

  auto non_finite_distance = recoveryConfig();
  non_finite_distance.ngrir_observed_recovery.max_same_label_3d_distance_m =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(static_cast<void>(RangeImageSegmenter{non_finite_distance}),
               std::invalid_argument);
}

TEST(RangeImageSegmenterTest, ContinuousSurfaceClustersAndDepthStepSplits) {
  const RangeImageSegmentationConfig config = testConfig();

  std::vector<PointXYZIR> continuous;
  for (std::size_t column = 2U; column <= 8U; ++column) {
    appendVerticalPair(continuous, config, column, 20.0, continuous.size());
  }
  const SegmentationResult one_surface =
      RangeImageSegmenter(config).segment(continuous);
  ASSERT_EQ(one_surface.clusters.size(), 1U);
  for (std::size_t offset = 0U; offset < continuous.size(); offset += 2U) {
    EXPECT_EQ(one_surface.labels_by_input[offset],
              one_surface.clusters.front().label);
  }

  std::vector<PointXYZIR> stepped;
  for (std::size_t column = 2U; column <= 8U; ++column) {
    const double range = column <= 5U ? 20.0 : 40.0;
    appendVerticalPair(stepped, config, column, range, stepped.size());
  }
  const SegmentationResult two_surfaces =
      RangeImageSegmenter(config).segment(stepped);
  ASSERT_EQ(two_surfaces.clusters.size(), 2U);
  EXPECT_EQ(two_surfaces.labels_by_input[0U], two_surfaces.labels_by_input[6U]);
  EXPECT_EQ(two_surfaces.labels_by_input[8U],
            two_surfaces.labels_by_input[12U]);
  EXPECT_NE(two_surfaces.labels_by_input[6U], two_surfaces.labels_by_input[8U]);
}

TEST(RangeImageSegmenterTest, InfersAndProcessesAllSixtyFourRings) {
  RangeImageSegmentationConfig config = testConfig(64U, 4U);
  std::vector<PointXYZIR> points;
  points.reserve(64U);
  const double azimuth = azimuthForColumn(config, 1U);
  for (std::size_t ring = 0U; ring < 64U; ++ring) {
    points.push_back(makePoint(10.0 + static_cast<double>(ring), 0.0, azimuth,
                               static_cast<std::uint32_t>(ring), 1.0,
                               1000U + ring));
  }

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);
  EXPECT_EQ(result.rows, 64U);
  EXPECT_EQ(result.columns, 4U);
  EXPECT_EQ(result.stats.valid_points, 64U);
  EXPECT_EQ(result.stats.rejected_ring, 0U);
  EXPECT_EQ(result.debug.observed.size(), 64U * 4U);
  EXPECT_TRUE(
      std::all_of(result.labels_by_input.begin(), result.labels_by_input.end(),
                  [](std::int32_t label) { return label == kGroundLabel; }));
}

TEST(RangeImageSegmenterTest, OrdersInterlacedLineIndicesByMeasuredElevation) {
  const RangeImageSegmentationConfig config = testConfig(3U, 8U);
  const std::size_t column = 3U;
  const double azimuth = azimuthForColumn(config, column);
  const std::vector<PointXYZIR> points{
      // Laguna line_index is not ordered by elevation: ring 0 is the bottom
      // layer, ring 1 the top layer, and ring 2 the middle layer here.
      makePoint(15.0, 0.0, azimuth, 0U, 10.0, 0U),
      makePoint(10.0, 2.0, azimuth, 1U, 10.0, 1U),
      makePoint(12.0, 1.0, azimuth, 2U, 10.0, 2U),
  };

  const SegmentationResult result = RangeImageSegmenter(config).segment(points);

  ASSERT_EQ(result.rows, 3U);
  const auto representative_at_row = [&](std::size_t row) {
    return result.debug
        .representative_input_offsets[row * config.columns + column];
  };
  EXPECT_EQ(representative_at_row(0U), 1U);
  EXPECT_EQ(representative_at_row(1U), 2U);
  EXPECT_EQ(representative_at_row(2U), 0U);
}

TEST(RangeImageSegmenterTest,
     UsesAllRayLayerMetadataInsteadOfReturnBiasedOrdering) {
  const RangeImageSegmentationConfig config = testConfig(3U, 8U);
  const std::size_t column = 3U;
  const double azimuth = azimuthForColumn(config, column);
  const std::vector<PointXYZIR> points{
      makePoint(15.0, 0.0, azimuth, 0U, 10.0, 0U),
      makePoint(10.0, 2.0, azimuth, 1U, 10.0, 1U),
      makePoint(12.0, 1.0, azimuth, 2U, 10.0, 2U),
  };

  // Depth-zero rays omitted from `points` establish a different, stable
  // scan-layer order: ring 2 is top, ring 0 middle, ring 1 bottom.
  const std::vector<double> all_ray_medians{0.1, -0.2, 0.3};
  const SegmentationResult result =
      RangeImageSegmenter(config).segment(points, all_ray_medians);

  const auto representative_at_row = [&](std::size_t row) {
    return result.debug
        .representative_input_offsets[row * config.columns + column];
  };
  EXPECT_EQ(representative_at_row(0U), 2U);
  EXPECT_EQ(representative_at_row(1U), 0U);
  EXPECT_EQ(representative_at_row(2U), 1U);
}

} // namespace
} // namespace lidar_detection
