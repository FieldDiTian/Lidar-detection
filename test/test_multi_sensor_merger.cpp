#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "lidar_detection/multi_sensor_merger.hpp"

namespace {

lidar_detection::SensorSegmentation make_sensor(std::uint16_t sensor_id,
                                                double azimuth, double x,
                                                double transform_x,
                                                std::int32_t label = 0) {
  lidar_detection::SensorSegmentation sensor;
  sensor.sensor_id = sensor_id;
  sensor.min_azimuth_rad = -1.1;
  sensor.max_azimuth_rad = 1.1;
  sensor.transform_to_output = lidar_detection::RigidTransform3d::from_xyz_rpy(
      transform_x, 0.0, 0.0, 0.0, 0.0, 0.0);
  sensor.points.push_back(lidar_detection::PointXYZIR{
      x, 0.0, 0.0, x, azimuth, 0.0, 1.0, 0U, sensor_id, 0U});
  sensor.segmentation.labels_by_input = {label};
  sensor.segmentation.classes_by_input = {
      lidar_detection::InputPointClass::kNonGround};
  if (label >= 0) {
    lidar_detection::SegmentationCluster cluster;
    cluster.label = label;
    cluster.input_offsets = {0U};
    cluster.input_indices = {0U};
    sensor.segmentation.clusters = {cluster};
  }
  return sensor;
}

lidar_detection::MultiSensorMergeConfig default_config() {
  lidar_detection::MultiSensorMergeConfig config;
  config.maximum_point_distance_m = 1.8;
  config.seam_band_rad = 0.2;
  config.seams = {lidar_detection::SeamDefinition{
      0U, lidar_detection::AzimuthSeamSide::kMaximum, 1U,
      lidar_detection::AzimuthSeamSide::kMinimum}};
  return config;
}

TEST(MultiSensorMerger, MergesOnlyNearbyClustersAcrossConfiguredSeam) {
  const auto first = make_sensor(0U, 1.05, 5.0, 0.0);
  const auto second = make_sensor(1U, -1.05, 4.0, 1.2);

  const lidar_detection::MultiSensorMerger merger(default_config());
  const auto result = merger.merge({first, second});

  ASSERT_EQ(result.points.size(), 2U);
  ASSERT_EQ(result.clusters.size(), 1U);
  EXPECT_EQ(result.points[0].label, result.points[1].label);
  EXPECT_EQ(result.clusters[0].sensor_mask, 0b11U);
  EXPECT_EQ(result.stats.cluster_unions, 1U);
}

TEST(MultiSensorMerger, KeepsSeparatedObjectsSeparate) {
  const auto first = make_sensor(0U, 1.05, 5.0, 0.0);
  const auto second = make_sensor(1U, -1.05, 10.0, 0.0);

  const lidar_detection::MultiSensorMerger merger(default_config());
  const auto result = merger.merge({first, second});

  ASSERT_EQ(result.clusters.size(), 2U);
  EXPECT_NE(result.points[0].label, result.points[1].label);
  EXPECT_EQ(result.stats.cluster_unions, 0U);
}

TEST(MultiSensorMerger, DoesNotMergeAwayFromSensorSeams) {
  const auto first = make_sensor(0U, 0.0, 5.0, 0.0);
  const auto second = make_sensor(1U, 0.0, 5.1, 0.0);

  const lidar_detection::MultiSensorMerger merger(default_config());
  const auto result = merger.merge({first, second});

  ASSERT_EQ(result.clusters.size(), 2U);
  EXPECT_EQ(result.stats.seam_candidate_points, 0U);
  EXPECT_EQ(result.stats.cluster_unions, 0U);
}

TEST(MultiSensorMerger, PreservesGroundClassificationAndTransform) {
  auto sensor = make_sensor(0U, 0.0, 2.0, 3.0, lidar_detection::kGroundLabel);
  sensor.segmentation.classes_by_input = {
      lidar_detection::InputPointClass::kGround};

  lidar_detection::MultiSensorMergeConfig config;
  config.seams = {};
  const lidar_detection::MultiSensorMerger merger(config);
  const auto result = merger.merge({sensor});

  ASSERT_EQ(result.points.size(), 1U);
  EXPECT_DOUBLE_EQ(result.points[0].x, 5.0);
  EXPECT_EQ(result.points[0].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(result.points[0].point_class,
            lidar_detection::InputPointClass::kGround);
  EXPECT_TRUE(result.clusters.empty());
}

TEST(MultiSensorMerger, OmitsDiscardedPixelCollisionFromSegmentedOutput) {
  auto sensor = make_sensor(0U, 0.0, 2.0, 0.0);
  sensor.points.push_back(lidar_detection::PointXYZIR{2.0, 0.0, 0.0, 2.0, 0.0,
                                                      0.0, 0.5, 0U, 0U, 1U});
  sensor.segmentation.labels_by_input.push_back(lidar_detection::kInvalidLabel);
  sensor.segmentation.classes_by_input.push_back(
      lidar_detection::InputPointClass::kInvalid);

  lidar_detection::MultiSensorMergeConfig config;
  config.seams = {};
  const lidar_detection::MultiSensorMerger merger(config);
  const auto result = merger.merge({sensor});

  ASSERT_EQ(result.points.size(), 1U);
  EXPECT_EQ(result.points.front().source_index, 0U);
  ASSERT_EQ(result.clusters.size(), 1U);
  EXPECT_EQ(result.clusters.front().point_offsets,
            (std::vector<std::size_t>{0U}));
}

} // namespace
