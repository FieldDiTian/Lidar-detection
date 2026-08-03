#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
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

lidar_detection::SensorSegmentation
make_vertical_span_sensor(const std::vector<double> &vertical_spans) {
  lidar_detection::SensorSegmentation sensor;
  sensor.sensor_id = 0U;
  sensor.min_azimuth_rad = -1.1;
  sensor.max_azimuth_rad = 1.1;
  for (std::size_t label = 0U; label < vertical_spans.size(); ++label) {
    const auto x = 5.0 + 4.0 * static_cast<double>(label);
    const auto input_offset = sensor.points.size();
    sensor.points.push_back(lidar_detection::PointXYZIR{
        x, 0.0, -0.4, x, 0.0, 0.0, 1.0, 0.0, 0U, 0U, input_offset});
    sensor.points.push_back(lidar_detection::PointXYZIR{
        x + 0.2, 0.1, -0.4 + vertical_spans[label], x + 0.2, 0.0, 0.0, 1.0, 0.0,
        1U, 0U, input_offset + 1U});
    sensor.segmentation.labels_by_input.push_back(
        static_cast<std::int32_t>(label));
    sensor.segmentation.labels_by_input.push_back(
        static_cast<std::int32_t>(label));
    sensor.segmentation.classes_by_input.push_back(
        lidar_detection::InputPointClass::kNonGround);
    sensor.segmentation.classes_by_input.push_back(
        lidar_detection::InputPointClass::kNonGround);
    lidar_detection::SegmentationCluster cluster;
    cluster.label = static_cast<std::int32_t>(label);
    cluster.input_offsets = {input_offset, input_offset + 1U};
    cluster.input_indices = {input_offset, input_offset + 1U};
    sensor.segmentation.clusters.push_back(std::move(cluster));
  }
  sensor.segmentation.stats.clustered_input_points = sensor.points.size();
  return sensor;
}

lidar_detection::SensorSegmentation
make_two_point_cluster_sensor(std::uint16_t sensor_id, double first_azimuth,
                              double second_azimuth, double minimum_z,
                              double maximum_z) {
  auto sensor = make_sensor(sensor_id, first_azimuth, 5.0, 0.0);
  sensor.points[0U].z = minimum_z;
  auto second = sensor.points[0U];
  second.x = 5.1;
  second.z = maximum_z;
  second.azimuth = second_azimuth;
  second.input_index = 1U;
  sensor.points.push_back(second);
  sensor.segmentation.labels_by_input.push_back(0);
  sensor.segmentation.classes_by_input.push_back(
      lidar_detection::InputPointClass::kNonGround);
  sensor.segmentation.clusters[0U].input_offsets.push_back(1U);
  sensor.segmentation.clusters[0U].input_indices.push_back(1U);
  sensor.segmentation.stats.clustered_input_points = 2U;
  return sensor;
}

void append_point_to_cluster(lidar_detection::SensorSegmentation &sensor,
                             std::size_t label, double z) {
  ASSERT_LT(label, sensor.segmentation.clusters.size());
  ASSERT_FALSE(sensor.segmentation.clusters[label].input_offsets.empty());
  const auto input_offset = sensor.points.size();
  auto point =
      sensor.points[sensor.segmentation.clusters[label].input_offsets.front()];
  point.x += 0.05 * static_cast<double>(input_offset + 1U);
  point.z = z;
  point.input_index = input_offset;
  sensor.points.push_back(point);
  sensor.segmentation.labels_by_input.push_back(
      static_cast<std::int32_t>(label));
  sensor.segmentation.classes_by_input.push_back(
      lidar_detection::InputPointClass::kNonGround);
  sensor.segmentation.clusters[label].input_offsets.push_back(input_offset);
  sensor.segmentation.clusters[label].input_indices.push_back(input_offset);
  ++sensor.segmentation.stats.clustered_input_points;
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

TEST(MultiSensorMerger,
     CompactModePreservesClusterProjectionAndAccountsSkippedGround) {
  auto sensor = make_sensor(0U, 0.0, 2.0, 3.0);
  sensor.points.push_back(lidar_detection::PointXYZIR{8.0, 1.0, -0.5, 8.0, 0.0,
                                                      0.0, 0.25, 1U, 0U, 1U});
  sensor.segmentation.labels_by_input.push_back(lidar_detection::kGroundLabel);
  sensor.segmentation.classes_by_input.push_back(
      lidar_detection::InputPointClass::kGround);

  lidar_detection::MultiSensorMergeConfig config;
  config.seams = {};
  const lidar_detection::MultiSensorMerger merger(config);
  const auto full = merger.merge({sensor});
  const auto compact = merger.merge({sensor}, false);

  ASSERT_EQ(full.points.size(), 2U);
  ASSERT_EQ(compact.points.size(), 1U);
  EXPECT_EQ(full.stats.valid_input_points, 2U);
  EXPECT_EQ(full.stats.retained_points, 2U);
  EXPECT_EQ(compact.stats.valid_input_points, 2U);
  EXPECT_EQ(compact.stats.retained_points, 1U);
  EXPECT_EQ(compact.points.front().label, full.points.front().label);
  EXPECT_EQ(compact.points.front().source_index,
            full.points.front().source_index);
  EXPECT_EQ(std::memcmp(&compact.points.front().x, &full.points.front().x,
                        sizeof(double) * 3U),
            0);
  EXPECT_TRUE(compact.clusters.empty());
  EXPECT_EQ(compact.stats.output_clusters, full.stats.output_clusters);
}

TEST(MultiSensorMerger, GenericConfigurationLeavesFlatClustersUnchanged) {
  auto config = default_config();
  config.seams.clear();
  ASSERT_FALSE(config.vertical_ground_cleanup.enabled);

  const lidar_detection::MultiSensorMerger merger(config);
  const auto result = merger.merge({make_vertical_span_sensor({0.02})});

  ASSERT_EQ(result.clusters.size(), 1U);
  ASSERT_EQ(result.points.size(), 2U);
  EXPECT_EQ(result.stats.output_clusters, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_candidate_clusters, 0U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_points, 0U);
  EXPECT_EQ(result.points[0U].label, 0);
  EXPECT_EQ(result.points[1U].label, 0);
}

TEST(MultiSensorMerger, VerticalCleanupPreservesSyntheticEmptyNgrirClusters) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const lidar_detection::MultiSensorMerger merger(config);

  auto sensor = make_vertical_span_sensor({0.30});
  lidar_detection::SegmentationCluster synthetic_bridge;
  synthetic_bridge.label = 1;
  sensor.segmentation.clusters.push_back(std::move(synthetic_bridge));

  const auto full = merger.merge({sensor});
  const auto compact = merger.merge({sensor}, false);

  EXPECT_EQ(full.stats.vertical_ground_cleanup_candidate_clusters, 2U);
  EXPECT_EQ(full.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
  EXPECT_EQ(full.stats.output_clusters, 2U);
  ASSERT_EQ(full.clusters.size(), 2U);
  EXPECT_EQ(full.clusters[0U].point_offsets.size(), 2U);
  EXPECT_TRUE(full.clusters[1U].point_offsets.empty());
  EXPECT_EQ(compact.stats.output_clusters, 2U);
  EXPECT_EQ(compact.points.size(), 2U);
}

TEST(MultiSensorMerger,
     LagunaVerticalCleanupKeepsPartialVehiclesAndRemovesRoadLeakage) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const lidar_detection::MultiSensorMerger merger(config);
  const auto sensor = make_vertical_span_sensor({0.02, 0.30, 0.46});

  const auto full = merger.merge({sensor});
  const auto compact = merger.merge({sensor}, false);

  ASSERT_EQ(full.points.size(), 6U);
  ASSERT_EQ(full.clusters.size(), 2U);
  EXPECT_EQ(full.stats.valid_input_points, 6U);
  EXPECT_EQ(full.stats.retained_points, 6U);
  EXPECT_EQ(full.stats.output_clusters, 2U);
  EXPECT_EQ(full.stats.vertical_ground_cleanup_candidate_clusters, 3U);
  EXPECT_EQ(full.stats.vertical_ground_cleanup_reclassified_clusters, 1U);
  EXPECT_EQ(full.stats.vertical_ground_cleanup_reclassified_points, 2U);
  EXPECT_EQ(full.points[0U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[1U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[0U].point_class,
            lidar_detection::InputPointClass::kGround);
  EXPECT_EQ(full.points[1U].point_class,
            lidar_detection::InputPointClass::kGround);
  EXPECT_EQ(full.points[2U].label, 0);
  EXPECT_EQ(full.points[3U].label, 0);
  EXPECT_EQ(full.points[4U].label, 1);
  EXPECT_EQ(full.points[5U].label, 1);
  EXPECT_EQ(full.clusters[0U].point_offsets,
            (std::vector<std::size_t>{2U, 3U}));
  EXPECT_EQ(full.clusters[1U].point_offsets,
            (std::vector<std::size_t>{4U, 5U}));
  EXPECT_DOUBLE_EQ(
      full.clusters[0U].maximum[2U] - full.clusters[0U].minimum[2U], 0.30);
  EXPECT_DOUBLE_EQ(
      full.clusters[1U].maximum[2U] - full.clusters[1U].minimum[2U], 0.46);

  ASSERT_EQ(compact.points.size(), 4U);
  EXPECT_TRUE(compact.clusters.empty());
  EXPECT_EQ(compact.stats.valid_input_points, full.stats.valid_input_points);
  EXPECT_EQ(compact.stats.retained_points, 4U);
  EXPECT_EQ(compact.stats.output_clusters, full.stats.output_clusters);
  EXPECT_EQ(compact.stats.vertical_ground_cleanup_candidate_clusters, 3U);
  EXPECT_EQ(compact.stats.vertical_ground_cleanup_reclassified_clusters, 1U);
  EXPECT_EQ(compact.stats.vertical_ground_cleanup_reclassified_points, 2U);
  for (std::size_t compact_offset = 0U; compact_offset < compact.points.size();
       ++compact_offset) {
    const auto &compact_point = compact.points[compact_offset];
    const auto &full_point = full.points[compact_offset + 2U];
    EXPECT_EQ(compact_point.label, full_point.label);
    EXPECT_EQ(compact_point.point_class, full_point.point_class);
    EXPECT_EQ(compact_point.source_index, full_point.source_index);
    EXPECT_EQ(std::memcmp(&compact_point.x, &full_point.x, sizeof(double) * 3U),
              0);
  }
}

TEST(MultiSensorMerger,
     AccountsRecoveredPointsRetainedAndReclassifiedByCleanup) {
  auto sensor = make_vertical_span_sensor({0.02, 0.30});
  sensor.segmentation.classes_by_input[0U] =
      lidar_detection::InputPointClass::kNgrirRecovered;
  sensor.segmentation.classes_by_input[2U] =
      lidar_detection::InputPointClass::kNgrirRecovered;
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const lidar_detection::MultiSensorMerger merger(config);

  const auto full = merger.merge({sensor});
  const auto compact = merger.merge({sensor}, false);

  for (const auto *result : {&full, &compact}) {
    EXPECT_EQ(result->stats.recovered_input_points, 2U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_retained_recovered_points,
              1U);
    EXPECT_EQ(
        result->stats.vertical_ground_cleanup_reclassified_recovered_points,
        1U);
    EXPECT_EQ(result->stats.recovered_input_points,
              result->stats.vertical_ground_cleanup_retained_recovered_points +
                  result->stats
                      .vertical_ground_cleanup_reclassified_recovered_points);
  }
  ASSERT_EQ(full.points.size(), 4U);
  EXPECT_EQ(full.points[0U].point_class,
            lidar_detection::InputPointClass::kGround);
  EXPECT_EQ(full.points[0U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[2U].point_class,
            lidar_detection::InputPointClass::kNgrirRecovered);
  EXPECT_GE(full.points[2U].label, 0);
  ASSERT_EQ(compact.points.size(), 2U);
  EXPECT_EQ(compact.points[0U].point_class,
            lidar_detection::InputPointClass::kNgrirRecovered);
}

TEST(MultiSensorMerger, RecoveredPointCanMakeClusterPassVerticalCleanup) {
  auto sensor = make_vertical_span_sensor({0.02});
  auto recovered = sensor.points.front();
  recovered.x += 0.1;
  recovered.z = -0.34;
  recovered.input_index = 2U;
  sensor.points.push_back(recovered);
  sensor.segmentation.labels_by_input.push_back(0);
  sensor.segmentation.classes_by_input.push_back(
      lidar_detection::InputPointClass::kNgrirRecovered);
  sensor.segmentation.clusters.front().input_offsets.push_back(2U);
  sensor.segmentation.clusters.front().input_indices.push_back(2U);
  ++sensor.segmentation.stats.clustered_input_points;

  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const auto result =
      lidar_detection::MultiSensorMerger(config).merge({sensor});

  EXPECT_EQ(result.stats.vertical_ground_cleanup_candidate_clusters, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
  EXPECT_EQ(result.stats.recovered_input_points, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_retained_recovered_points, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_recovered_points,
            0U);
  ASSERT_EQ(result.clusters.size(), 1U);
  ASSERT_EQ(result.points.size(), 3U);
  EXPECT_DOUBLE_EQ(result.clusters.front().maximum[2U] -
                       result.clusters.front().minimum[2U],
                   0.06);
}

TEST(MultiSensorMerger, DisabledCleanupStillAccountsRecoveredRetention) {
  auto sensor = make_sensor(0U, 0.0, 2.0, 0.0);
  sensor.segmentation.classes_by_input[0U] =
      lidar_detection::InputPointClass::kNgrirRecovered;
  auto config = default_config();
  config.seams.clear();
  ASSERT_FALSE(config.vertical_ground_cleanup.enabled);

  const auto result =
      lidar_detection::MultiSensorMerger(config).merge({sensor});

  EXPECT_EQ(result.stats.recovered_input_points, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_retained_recovered_points, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_recovered_points,
            0U);
  ASSERT_EQ(result.points.size(), 1U);
  EXPECT_EQ(result.points.front().point_class,
            lidar_detection::InputPointClass::kNgrirRecovered);
}

TEST(MultiSensorMerger, VerticalSpanIsEvaluatedAfterThreeSensorSeamMerge) {
  const auto front = make_two_point_cluster_sensor(0U, 1.05, 1.05, 0.00, 0.02);
  const auto left = make_two_point_cluster_sensor(1U, -1.05, 1.05, 0.14, 0.16);
  const auto right =
      make_two_point_cluster_sensor(2U, -1.05, -1.05, 0.28, 0.30);
  auto config = default_config();
  config.seams.push_back(lidar_detection::SeamDefinition{
      1U, lidar_detection::AzimuthSeamSide::kMaximum, 2U,
      lidar_detection::AzimuthSeamSide::kMinimum});
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const lidar_detection::MultiSensorMerger merger(config);

  const auto full = merger.merge({front, left, right});
  const auto compact = merger.merge({front, left, right}, false);

  EXPECT_EQ(full.stats.cluster_unions, 2U);
  EXPECT_EQ(full.stats.vertical_ground_cleanup_candidate_clusters, 1U);
  EXPECT_EQ(full.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
  EXPECT_EQ(full.stats.output_clusters, 1U);
  ASSERT_EQ(full.clusters.size(), 1U);
  EXPECT_EQ(full.clusters[0U].sensor_mask, 0b111U);
  EXPECT_EQ(full.clusters[0U].point_offsets.size(), 6U);
  EXPECT_DOUBLE_EQ(
      full.clusters[0U].maximum[2U] - full.clusters[0U].minimum[2U], 0.30);
  EXPECT_EQ(compact.points.size(), 6U);
  EXPECT_EQ(compact.stats.output_clusters, full.stats.output_clusters);
  EXPECT_EQ(compact.stats.vertical_ground_cleanup_candidate_clusters, 1U);
  EXPECT_EQ(compact.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
}

TEST(MultiSensorMerger,
     VerticalCleanupCountsElevatedSupportAfterSeamMergeInBothModes) {
  auto config = default_config();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.03;
  config.vertical_ground_cleanup.maximum_ground_height_m = 0.40;
  config.vertical_ground_cleanup.minimum_elevated_cluster_points = 3U;
  const lidar_detection::MultiSensorMerger merger(config);

  auto retained_front = make_sensor(0U, 1.05, 5.0, 0.0);
  retained_front.points[0U].z = 0.60;
  auto retained_left =
      make_two_point_cluster_sensor(1U, -1.05, -1.04, 0.605, 0.61);
  const auto retained_full =
      merger.merge({retained_front, retained_left}, true);
  const auto retained_compact =
      merger.merge({retained_front, retained_left}, false);

  for (const auto *result : {&retained_full, &retained_compact}) {
    EXPECT_EQ(result->stats.cluster_unions, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_candidate_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_clusters, 0U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_points, 0U);
    EXPECT_EQ(result->stats.output_clusters, 1U);
    EXPECT_EQ(result->points.size(), 3U);
  }
  ASSERT_EQ(retained_full.clusters.size(), 1U);
  EXPECT_EQ(retained_full.clusters[0U].point_offsets.size(), 3U);
  EXPECT_EQ(retained_full.clusters[0U].sensor_mask, 0b11U);

  auto rejected_front = make_sensor(0U, 1.05, 5.0, 0.0);
  rejected_front.points[0U].z = 0.60;
  auto rejected_left = make_sensor(1U, -1.05, 5.1, 0.0);
  rejected_left.points[0U].z = 0.61;
  const auto rejected_full =
      merger.merge({rejected_front, rejected_left}, true);
  const auto rejected_compact =
      merger.merge({rejected_front, rejected_left}, false);

  for (const auto *result : {&rejected_full, &rejected_compact}) {
    EXPECT_EQ(result->stats.cluster_unions, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_candidate_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_points, 2U);
    EXPECT_EQ(result->stats.output_clusters, 0U);
  }
  ASSERT_EQ(rejected_full.points.size(), 2U);
  EXPECT_EQ(rejected_full.points[0U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(rejected_full.points[1U].label, lidar_detection::kGroundLabel);
  EXPECT_TRUE(rejected_full.clusters.empty());
  EXPECT_TRUE(rejected_compact.points.empty());
}

TEST(MultiSensorMerger, VerticalCleanupUsesStrictMinimumSpanBoundary) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const lidar_detection::MultiSensorMerger merger(config);

  auto sensor = make_vertical_span_sensor({0.05});
  sensor.points[0U].z = 0.0;
  sensor.points[1U].z = 0.05;
  const auto result = merger.merge({sensor});

  EXPECT_EQ(result.stats.output_clusters, 1U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
  ASSERT_EQ(result.clusters.size(), 1U);
}

TEST(MultiSensorMerger, VerticalCleanupUsesStrictMaximumHeightBoundary) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.03;
  config.vertical_ground_cleanup.maximum_ground_height_m = 0.40;
  ASSERT_EQ(config.vertical_ground_cleanup.minimum_elevated_cluster_points, 1U);
  const lidar_detection::MultiSensorMerger merger(config);

  auto sensor = make_vertical_span_sensor({0.01, 0.01, 0.01});
  const std::vector<double> maximum_heights{0.399, 0.400, 0.401};
  for (std::size_t label = 0U; label < maximum_heights.size(); ++label) {
    sensor.points[2U * label].z = maximum_heights[label] - 0.01;
    sensor.points[2U * label + 1U].z = maximum_heights[label];
  }

  const auto full = merger.merge({sensor}, true);
  const auto compact = merger.merge({sensor}, false);

  for (const auto *result : {&full, &compact}) {
    EXPECT_EQ(result->stats.vertical_ground_cleanup_candidate_clusters, 3U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_points, 2U);
    EXPECT_EQ(result->stats.output_clusters, 2U);
  }
  ASSERT_EQ(full.points.size(), 6U);
  EXPECT_EQ(full.points[0U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[1U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[2U].label, 0);
  EXPECT_EQ(full.points[3U].label, 0);
  EXPECT_EQ(full.points[4U].label, 1);
  EXPECT_EQ(full.points[5U].label, 1);
  ASSERT_EQ(compact.points.size(), 4U);
  EXPECT_EQ(compact.points[0U].source_index, 2U);
  EXPECT_EQ(compact.points[1U].source_index, 3U);
  EXPECT_EQ(compact.points[2U].source_index, 4U);
  EXPECT_EQ(compact.points[3U].source_index, 5U);
}

TEST(MultiSensorMerger,
     VerticalCleanupUsesStrictElevatedPointSupportBoundaryInBothModes) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.03;
  config.vertical_ground_cleanup.maximum_ground_height_m = 0.40;
  config.vertical_ground_cleanup.minimum_elevated_cluster_points = 3U;
  const lidar_detection::MultiSensorMerger merger(config);

  auto sensor = make_vertical_span_sensor({0.01, 0.01});
  sensor.points[0U].z = 0.60;
  sensor.points[1U].z = 0.61;
  sensor.points[2U].z = 0.70;
  sensor.points[3U].z = 0.71;
  append_point_to_cluster(sensor, 1U, 0.705);

  const auto full = merger.merge({sensor}, true);
  const auto compact = merger.merge({sensor}, false);

  for (const auto *result : {&full, &compact}) {
    EXPECT_EQ(result->stats.vertical_ground_cleanup_candidate_clusters, 2U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_points, 2U);
    EXPECT_EQ(result->stats.output_clusters, 1U);
  }

  ASSERT_EQ(full.points.size(), 5U);
  EXPECT_EQ(full.points[0U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[1U].label, lidar_detection::kGroundLabel);
  EXPECT_EQ(full.points[2U].label, 0);
  EXPECT_EQ(full.points[3U].label, 0);
  EXPECT_EQ(full.points[4U].label, 0);
  ASSERT_EQ(full.clusters.size(), 1U);
  EXPECT_EQ(full.clusters[0U].point_offsets,
            (std::vector<std::size_t>{2U, 3U, 4U}));

  ASSERT_EQ(compact.points.size(), 3U);
  EXPECT_EQ(compact.points[0U].source_index, 2U);
  EXPECT_EQ(compact.points[1U].source_index, 3U);
  EXPECT_EQ(compact.points[2U].source_index, 4U);
}

TEST(MultiSensorMerger,
     VerticalCleanupStillReclassifiesSupportedLowThinClusterInBothModes) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.03;
  config.vertical_ground_cleanup.maximum_ground_height_m = 0.40;
  config.vertical_ground_cleanup.minimum_elevated_cluster_points = 3U;
  const lidar_detection::MultiSensorMerger merger(config);

  auto sensor = make_vertical_span_sensor({0.01});
  sensor.points[0U].z = 0.20;
  sensor.points[1U].z = 0.21;
  append_point_to_cluster(sensor, 0U, 0.205);

  const auto full = merger.merge({sensor}, true);
  const auto compact = merger.merge({sensor}, false);

  for (const auto *result : {&full, &compact}) {
    EXPECT_EQ(result->stats.vertical_ground_cleanup_candidate_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_clusters, 1U);
    EXPECT_EQ(result->stats.vertical_ground_cleanup_reclassified_points, 3U);
    EXPECT_EQ(result->stats.output_clusters, 0U);
  }
  ASSERT_EQ(full.points.size(), 3U);
  EXPECT_TRUE(std::all_of(full.points.begin(), full.points.end(),
                          [](const lidar_detection::MergedPoint &point) {
                            return point.label == lidar_detection::kGroundLabel;
                          }));
  EXPECT_TRUE(compact.points.empty());
}

TEST(MultiSensorMerger, VerticalCleanupMaximumHeightUsesOutputFrame) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.03;
  config.vertical_ground_cleanup.maximum_ground_height_m = 0.40;

  auto low_sensor = make_vertical_span_sensor({0.01});
  const auto low_result =
      lidar_detection::MultiSensorMerger(config).merge({low_sensor}, false);
  EXPECT_EQ(low_result.stats.vertical_ground_cleanup_reclassified_clusters,
            1U);
  EXPECT_TRUE(low_result.points.empty());

  auto elevated_sensor = low_sensor;
  elevated_sensor.transform_to_output =
      lidar_detection::RigidTransform3d::from_xyz_rpy(0.0, 0.0, 1.0, 0.0,
                                                       0.0, 0.0);
  const auto elevated_result = lidar_detection::MultiSensorMerger(config).merge(
      {elevated_sensor}, false);
  EXPECT_EQ(
      elevated_result.stats.vertical_ground_cleanup_reclassified_clusters,
      0U);
  ASSERT_EQ(elevated_result.points.size(), 2U);
  EXPECT_DOUBLE_EQ(elevated_result.points[0U].z, 0.6);
  EXPECT_DOUBLE_EQ(elevated_result.points[1U].z, 0.61);
}

TEST(MultiSensorMerger, VerticalCleanupDoesNotLimitDisjointTargetCount) {
  auto config = default_config();
  config.seams.clear();
  config.vertical_ground_cleanup.enabled = true;
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  const lidar_detection::MultiSensorMerger merger(config);

  const auto result = merger.merge(
      {make_vertical_span_sensor({0.30, 0.46, 0.30, 0.46, 0.30, 0.46})});

  EXPECT_EQ(result.stats.vertical_ground_cleanup_candidate_clusters, 6U);
  EXPECT_EQ(result.stats.vertical_ground_cleanup_reclassified_clusters, 0U);
  EXPECT_EQ(result.stats.output_clusters, 6U);
  EXPECT_EQ(result.clusters.size(), 6U);
}

TEST(MultiSensorMerger, RejectsInvalidVerticalCleanupThreshold) {
  auto config = default_config();
  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.0;
  EXPECT_THROW((void)lidar_detection::MultiSensorMerger(config),
               std::invalid_argument);

  config.vertical_ground_cleanup.minimum_vertical_span_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)lidar_detection::MultiSensorMerger(config),
               std::invalid_argument);

  config.vertical_ground_cleanup.minimum_vertical_span_m = 0.05;
  config.vertical_ground_cleanup.maximum_ground_height_m =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)lidar_detection::MultiSensorMerger(config),
               std::invalid_argument);

  config.vertical_ground_cleanup.maximum_ground_height_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)lidar_detection::MultiSensorMerger(config),
               std::invalid_argument);

  config.vertical_ground_cleanup.maximum_ground_height_m =
      -std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)lidar_detection::MultiSensorMerger(config),
               std::invalid_argument);

  config.vertical_ground_cleanup.maximum_ground_height_m = -0.5;
  EXPECT_NO_THROW((void)lidar_detection::MultiSensorMerger(config));

  config.vertical_ground_cleanup.minimum_elevated_cluster_points = 0U;
  EXPECT_THROW((void)lidar_detection::MultiSensorMerger(config),
               std::invalid_argument);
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

TEST(MultiSensorMerger,
     PreservesLabelPointAndXyzSemanticsForArbitrarySensorIds) {
  auto first = make_sensor(65000U, 0.0, 2.0, 3.0);
  first.points.front().y = 1.25;
  first.points.front().z = -0.5;
  auto second_point = first.points.front();
  second_point.x = 4.5;
  second_point.y = -2.0;
  second_point.z = 0.75;
  second_point.input_index = 91U;
  first.points.push_back(second_point);
  first.segmentation.labels_by_input.push_back(1);
  first.segmentation.classes_by_input.push_back(
      lidar_detection::InputPointClass::kNonGround);
  lidar_detection::SegmentationCluster second_cluster;
  second_cluster.label = 1;
  second_cluster.input_offsets = {1U};
  second_cluster.input_indices = {91U};
  first.segmentation.clusters.push_back(second_cluster);
  // Cluster vector order is independent of the dense local label. Preserve
  // the original global-label assignment order while indexing by local label.
  std::swap(first.segmentation.clusters[0U], first.segmentation.clusters[1U]);

  auto second = make_sensor(17U, 0.0, -6.0, 0.25);
  second.points.front().y = 3.0;
  second.points.front().z = 1.5;

  lidar_detection::MultiSensorMergeConfig config;
  config.seams = {};
  const lidar_detection::MultiSensorMerger merger(config);
  const auto result = merger.merge({first, second});

  ASSERT_EQ(result.points.size(), 3U);
  ASSERT_EQ(result.clusters.size(), 3U);
  EXPECT_EQ(result.points[0U].sensor_id, 65000U);
  EXPECT_EQ(result.points[0U].source_index, 0U);
  EXPECT_EQ(result.points[0U].label, 1);
  EXPECT_EQ(result.points[1U].sensor_id, 65000U);
  EXPECT_EQ(result.points[1U].source_index, 91U);
  EXPECT_EQ(result.points[1U].label, 0);
  EXPECT_EQ(result.points[2U].sensor_id, 17U);
  EXPECT_EQ(result.points[2U].source_index, 0U);
  EXPECT_EQ(result.points[2U].label, 2);

  const auto first_expected = first.transform_to_output.apply(
      first.points[0U].x, first.points[0U].y, first.points[0U].z);
  const auto second_expected = first.transform_to_output.apply(
      first.points[1U].x, first.points[1U].y, first.points[1U].z);
  const auto third_expected = second.transform_to_output.apply(
      second.points[0U].x, second.points[0U].y, second.points[0U].z);
  EXPECT_EQ(
      std::memcmp(&result.points[0U].x, &first_expected[0U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[0U].y, &first_expected[1U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[0U].z, &first_expected[2U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[1U].x, &second_expected[0U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[1U].y, &second_expected[1U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[1U].z, &second_expected[2U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[2U].x, &third_expected[0U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[2U].y, &third_expected[1U], sizeof(double)),
      0);
  EXPECT_EQ(
      std::memcmp(&result.points[2U].z, &third_expected[2U], sizeof(double)),
      0);
  EXPECT_EQ(result.clusters[0U].point_offsets, (std::vector<std::size_t>{1U}));
  EXPECT_EQ(result.clusters[1U].point_offsets, (std::vector<std::size_t>{0U}));
  EXPECT_EQ(result.clusters[2U].point_offsets, (std::vector<std::size_t>{2U}));
  EXPECT_EQ(result.clusters[0U].sensor_mask, 0U);
  EXPECT_EQ(result.clusters[1U].sensor_mask, 0U);
  EXPECT_EQ(result.clusters[2U].sensor_mask, std::uint64_t{1U} << 17U);
}

TEST(MultiSensorMerger, ResolvesArbitrarySensorIdsInSeamDefinitions) {
  const auto first = make_sensor(65000U, 1.05, 5.0, 0.0);
  const auto second = make_sensor(17U, -1.05, 4.0, 1.2);
  auto config = default_config();
  config.seams = {lidar_detection::SeamDefinition{
      65000U, lidar_detection::AzimuthSeamSide::kMaximum, 17U,
      lidar_detection::AzimuthSeamSide::kMinimum}};

  const lidar_detection::MultiSensorMerger merger(config);
  const auto result = merger.merge({first, second});

  ASSERT_EQ(result.points.size(), 2U);
  ASSERT_EQ(result.clusters.size(), 1U);
  EXPECT_EQ(result.points[0U].label, result.points[1U].label);
  EXPECT_EQ(result.stats.cluster_unions, 1U);
}

TEST(MultiSensorMerger, RejectsSparseLocalClusterLabelsWithoutHugeAllocation) {
  auto sensor = make_sensor(4095U, 0.0, 2.0, 0.0);
  lidar_detection::SegmentationCluster sparse_cluster;
  sparse_cluster.label = std::numeric_limits<std::int32_t>::max();
  sensor.segmentation.clusters.push_back(sparse_cluster);

  lidar_detection::MultiSensorMergeConfig config;
  config.seams = {};
  const lidar_detection::MultiSensorMerger merger(config);
  EXPECT_THROW((void)merger.merge({sensor}), std::runtime_error);
}

TEST(MultiSensorMerger, RejectsMalformedPointAndClusterLabelsFailClosed) {
  lidar_detection::MultiSensorMergeConfig config;
  config.seams = {};
  const lidar_detection::MultiSensorMerger merger(config);

  auto unknown_point_label = make_sensor(511U, 0.0, 2.0, 0.0);
  unknown_point_label.segmentation.labels_by_input[0U] = 1;
  EXPECT_THROW((void)merger.merge({unknown_point_label}), std::runtime_error);

  auto illegal_negative_label = make_sensor(512U, 0.0, 2.0, 0.0);
  illegal_negative_label.segmentation.labels_by_input[0U] = -3;
  EXPECT_THROW((void)merger.merge({illegal_negative_label}),
               std::runtime_error);

  auto negative_cluster_label = make_sensor(513U, 0.0, 2.0, 0.0);
  negative_cluster_label.segmentation.clusters[0U].label =
      lidar_detection::kGroundLabel;
  EXPECT_THROW((void)merger.merge({negative_cluster_label}),
               std::runtime_error);
}

} // namespace
