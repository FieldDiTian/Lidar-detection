#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <sensor_msgs/msg/point_field.hpp>

#include <lum_drivers_lidar_iris_codecs/combined_layer_codec.h>
#include <lum_drivers_lidar_iris_types/point_cloud_layer.h>

#include "lidar_detection/perception_ws_luminar_adapter.hpp"

namespace {

using SdkCloud =
    lum::drivers::lidar::iris::types::point_cloud::UnstructuredCombinedLayer;
using PointField = sensor_msgs::msg::PointField;

sensor_msgs::msg::PointCloud2 encode_as_perception_ws_cloud(
    const SdkCloud &sdk_cloud, const std::vector<double> &relative_times) {
  if (sdk_cloud.size() != relative_times.size()) {
    throw std::runtime_error(
        "relative time count must match the SDK cloud size");
  }

  auto cloud = lum::com::UnstructuredCombinedPointCloudCodec::encode(sdk_cloud);
  cloud.header.frame_id = "luminar_front";

  std::size_t timestamp_offset = 0U;
  bool timestamp_found = false;
  for (auto &field : cloud.fields) {
    if (field.name == "timestamp") {
      timestamp_offset = field.offset;
      field.datatype = PointField::FLOAT64;
      field.count = 1U;
      timestamp_found = true;
      break;
    }
  }
  if (!timestamp_found) {
    throw std::runtime_error("SDK cloud did not register timestamp");
  }

  for (std::size_t index = 0U; index < relative_times.size(); ++index) {
    std::memcpy(cloud.data.data() + index * cloud.point_step + timestamp_offset,
                &relative_times[index], sizeof(relative_times[index]));
  }
  return cloud;
}

void set_finite_return(
    lum::drivers::lidar::iris::types::point::CombinedData &point, float x,
    float elevation, std::uint16_t line_index,
    std::uint8_t existence_probability_percent) {
  point.common_data.x = decltype(point.common_data.x){x};
  point.common_data.y = decltype(point.common_data.y){0.0F};
  point.common_data.z = decltype(point.common_data.z){0.0F};
  point.common_data.reflectance = 0.5F;
  point.polar_data.azimuth = decltype(point.polar_data.azimuth){0.0F};
  point.polar_data.elevation =
      decltype(point.polar_data.elevation){elevation};
  point.polar_data.depth = decltype(point.polar_data.depth){x};
  point.lidar_data.line_index = line_index;
  point.lidar_data.existence_probability_percent =
      existence_probability_percent;
}

sensor_msgs::msg::PointCloud2 make_perception_ws_cloud() {
  SdkCloud sdk_cloud(3U);

  auto &valid = sdk_cloud.atNoCheck(0U);
  valid.common_data.timestamp = std::chrono::nanoseconds(1000);
  valid.common_data.x = decltype(valid.common_data.x){3.0F};
  valid.common_data.y = decltype(valid.common_data.y){4.0F};
  valid.common_data.z = decltype(valid.common_data.z){0.5F};
  valid.common_data.reflectance = 0.8F;
  valid.common_data.return_index = 1U;
  valid.common_data.last_return_index = 1U;
  valid.polar_data.azimuth = decltype(valid.polar_data.azimuth){0.25F};
  valid.polar_data.elevation = decltype(valid.polar_data.elevation){0.1F};
  valid.polar_data.depth = decltype(valid.polar_data.depth){5.0249376F};
  valid.lidar_data.line_index = 3U;

  auto &empty = sdk_cloud.atNoCheck(1U);
  empty.common_data.timestamp = std::chrono::nanoseconds(2000);
  empty.common_data.x = decltype(empty.common_data.x){0.0F};
  empty.common_data.y = decltype(empty.common_data.y){0.0F};
  empty.common_data.z = decltype(empty.common_data.z){0.0F};
  empty.common_data.reflectance = 0.0F;
  empty.polar_data.elevation = decltype(empty.polar_data.elevation){-0.2F};
  empty.polar_data.depth = decltype(empty.polar_data.depth){0.0F};
  empty.lidar_data.line_index = 4U;

  auto &malformed = sdk_cloud.atNoCheck(2U);
  malformed.common_data.timestamp = std::chrono::nanoseconds(3000);
  malformed.common_data.x = decltype(malformed.common_data.x){
      std::numeric_limits<float>::quiet_NaN()};
  malformed.common_data.y = decltype(malformed.common_data.y){1.0F};
  malformed.common_data.z = decltype(malformed.common_data.z){1.0F};
  malformed.common_data.reflectance = 0.2F;
  malformed.polar_data.azimuth = decltype(malformed.polar_data.azimuth){0.0F};
  malformed.polar_data.elevation =
      decltype(malformed.polar_data.elevation){0.3F};
  malformed.polar_data.depth = decltype(malformed.polar_data.depth){2.0F};
  malformed.lidar_data.line_index = 5U;

  return encode_as_perception_ws_cloud(sdk_cloud, {0.0, 0.049, 0.099});
}

sensor_msgs::msg::PointCloud2 make_confidence_boundary_cloud() {
  SdkCloud sdk_cloud(3U);

  auto &below = sdk_cloud.atNoCheck(0U);
  set_finite_return(below, 5.0F, -0.4F, 2U, 127U);

  auto &at_threshold = sdk_cloud.atNoCheck(1U);
  set_finite_return(at_threshold, 6.0F, 0.2F, 2U, 128U);

  auto &no_return = sdk_cloud.atNoCheck(2U);
  set_finite_return(no_return, 0.0F, 0.6F, 2U, 0U);

  return encode_as_perception_ws_cloud(sdk_cloud, {0.0, 0.01, 0.02});
}

} // namespace

TEST(PerceptionWsLuminarAdapter,
     ReusesExactCodecAndFiltersDecoderPlaceholders) {
  const lidar_detection::PerceptionWsLuminarAdapter adapter;
  const auto result = adapter.adapt(make_perception_ws_cloud(), 7U);

  ASSERT_EQ(result.points.size(), 1U);
  const auto &point = result.points.front();
  EXPECT_DOUBLE_EQ(point.x, 3.0);
  EXPECT_DOUBLE_EQ(point.y, 4.0);
  EXPECT_DOUBLE_EQ(point.z, 0.5);
  EXPECT_NEAR(point.range, 5.0249376, 1.0e-6);
  EXPECT_NEAR(point.intensity, 0.8, 1.0e-6);
  EXPECT_NEAR(point.azimuth, 0.25, 1.0e-6);
  EXPECT_NEAR(point.elevation, 0.1, 1.0e-6);
  EXPECT_DOUBLE_EQ(point.relative_time_s, 0.0);
  EXPECT_EQ(point.ring, 3U);
  EXPECT_EQ(point.sensor_id, 7U);
  EXPECT_EQ(point.input_index, 0U);

  EXPECT_EQ(result.stats.input_points, 3U);
  EXPECT_EQ(result.stats.valid_points, 1U);
  EXPECT_EQ(result.stats.zero_or_negative_depth_points, 1U);
  EXPECT_EQ(result.stats.non_finite_points, 1U);
  EXPECT_EQ(result.stats.rejected_existence_probability_points, 0U);
  EXPECT_EQ(result.stats.input_points,
            result.stats.valid_points +
                result.stats.zero_or_negative_depth_points +
                result.stats.non_finite_points +
                result.stats.rejected_existence_probability_points);
  EXPECT_EQ(result.stats.maximum_ring, 3U);
  EXPECT_DOUBLE_EQ(result.stats.minimum_relative_time_s, 0.0);
  EXPECT_DOUBLE_EQ(result.stats.maximum_relative_time_s, 0.0);
  ASSERT_TRUE(result.minimum_emitted_ray_relative_time_s.has_value());
  ASSERT_TRUE(result.maximum_emitted_ray_relative_time_s.has_value());
  EXPECT_DOUBLE_EQ(*result.minimum_emitted_ray_relative_time_s, 0.0);
  EXPECT_DOUBLE_EQ(*result.maximum_emitted_ray_relative_time_s, 0.099);
  ASSERT_EQ(result.layer_median_elevation_rad.size(), 6U);
  EXPECT_TRUE(std::isnan(result.layer_median_elevation_rad[0U]));
  EXPECT_NEAR(result.layer_median_elevation_rad[3U], 0.1, 1.0e-6);
  EXPECT_NEAR(result.layer_median_elevation_rad[4U], -0.2, 1.0e-6);
  EXPECT_NEAR(result.layer_median_elevation_rad[5U], 0.3, 1.0e-6);
}

TEST(PerceptionWsLuminarAdapter,
     AppliesInclusiveSdkProbabilityBoundaryAndRetainsRayMetadata) {
  const lidar_detection::PerceptionWsLuminarAdapter adapter(128U);
  const auto result = adapter.adapt(make_confidence_boundary_cloud(), 9U);

  ASSERT_EQ(result.points.size(), 1U);
  EXPECT_DOUBLE_EQ(result.points.front().x, 6.0);
  EXPECT_EQ(result.points.front().ring, 2U);
  EXPECT_EQ(result.points.front().sensor_id, 9U);
  EXPECT_EQ(result.points.front().input_index, 1U);

  EXPECT_EQ(adapter.minimum_existence_probability_percent(), 128U);
  EXPECT_EQ(result.stats.input_points, 3U);
  EXPECT_EQ(result.stats.valid_points, 1U);
  EXPECT_EQ(result.stats.zero_or_negative_depth_points, 1U);
  EXPECT_EQ(result.stats.non_finite_points, 0U);
  EXPECT_EQ(result.stats.rejected_existence_probability_points, 1U);
  EXPECT_EQ(result.stats.input_points,
            result.stats.valid_points +
                result.stats.zero_or_negative_depth_points +
                result.stats.non_finite_points +
                result.stats.rejected_existence_probability_points);
  ASSERT_TRUE(result.minimum_emitted_ray_relative_time_s.has_value());
  ASSERT_TRUE(result.maximum_emitted_ray_relative_time_s.has_value());
  EXPECT_DOUBLE_EQ(*result.minimum_emitted_ray_relative_time_s, 0.0);
  EXPECT_DOUBLE_EQ(*result.maximum_emitted_ray_relative_time_s, 0.02);

  // The accepted return, the SDK-rejected return, and the explicit no-return
  // ray all retain finite elevation metadata. Their median is 0.2 rad.
  ASSERT_EQ(result.layer_median_elevation_rad.size(), 3U);
  EXPECT_NEAR(result.layer_median_elevation_rad[2U], 0.2, 1.0e-6);
}

TEST(PerceptionWsLuminarAdapter, DefaultProbabilityThresholdPreservesReturns) {
  const lidar_detection::PerceptionWsLuminarAdapter adapter;
  const auto result = adapter.adapt(make_confidence_boundary_cloud(), 9U);

  EXPECT_EQ(adapter.minimum_existence_probability_percent(), 0U);
  EXPECT_EQ(result.stats.valid_points, 2U);
  EXPECT_EQ(result.stats.rejected_existence_probability_points, 0U);
}

TEST(PerceptionWsLuminarAdapter, RejectsSchemaNotProducedByPerceptionWs) {
  auto cloud = make_perception_ws_cloud();
  cloud.fields.at(11U).name = "ring";

  const lidar_detection::PerceptionWsLuminarAdapter adapter;
  EXPECT_THROW(adapter.adapt(cloud, 0U), std::runtime_error);
}

TEST(PerceptionWsLuminarAdapter, RejectsReorderedPerceptionWsMetadata) {
  auto cloud = make_perception_ws_cloud();
  std::swap(cloud.fields.at(10U), cloud.fields.at(11U));

  const lidar_detection::PerceptionWsLuminarAdapter adapter;
  EXPECT_THROW(adapter.adapt(cloud, 0U), std::runtime_error);
}

TEST(PerceptionWsLuminarAdapter, RejectsBigEndianCloud) {
  auto cloud = make_perception_ws_cloud();
  cloud.is_bigendian = true;

  const lidar_detection::PerceptionWsLuminarAdapter adapter;
  EXPECT_THROW(adapter.adapt(cloud, 0U), std::runtime_error);
}
