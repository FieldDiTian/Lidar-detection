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
