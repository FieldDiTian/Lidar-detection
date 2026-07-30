#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include "lidar_detection/vehicle_detection_measurement_adapter.hpp"

namespace lidar_detection {
namespace {

using PointCloud2 = sensor_msgs::msg::PointCloud2;
using PointField = sensor_msgs::msg::PointField;

sensor_msgs::msg::PointField
field(const std::string &name, std::uint32_t offset, std::uint8_t datatype) {
  sensor_msgs::msg::PointField output;
  output.name = name;
  output.offset = offset;
  output.datatype = datatype;
  output.count = 1U;
  return output;
}

template <typename Value>
void write_value(PointCloud2 &cloud, std::size_t index, std::uint32_t offset,
                 Value value) {
  std::memcpy(cloud.data.data() + index * cloud.point_step + offset, &value,
              sizeof(Value));
}

PointCloud2 exact_stage_b_cloud(std::uint32_t width = 2U) {
  PointCloud2 cloud;
  cloud.header.stamp.sec = 123;
  cloud.header.stamp.nanosec = 456789123U;
  cloud.header.frame_id = "base_link";
  cloud.height = 1U;
  cloud.width = width;
  cloud.fields = {
      field("x", 0U, PointField::FLOAT32),
      field("y", 4U, PointField::FLOAT32),
      field("z", 8U, PointField::FLOAT32),
      field("yaw", 12U, PointField::FLOAT32),
      field("length", 16U, PointField::FLOAT32),
      field("width", 20U, PointField::FLOAT32),
      field("map_x", 24U, PointField::FLOAT32),
      field("map_y", 28U, PointField::FLOAT32),
      field("map_yaw", 32U, PointField::FLOAT32),
      field("heading_source", 36U, PointField::UINT32),
      field("cluster_label", 40U, PointField::INT32),
      field("point_count", 44U, PointField::UINT32),
      field("reference_inliers", 48U, PointField::UINT32),
      field("variance_inliers", 52U, PointField::UINT32),
      field("variance_score", 56U, PointField::FLOAT32),
      field("observed_length", 60U, PointField::FLOAT32),
      field("observed_width", 64U, PointField::FLOAT32),
      field("map_support_distance", 68U, PointField::FLOAT32),
      field("track_lateral", 72U, PointField::FLOAT32),
      field("track_half_width", 76U, PointField::FLOAT32),
      field("measurement_time_offset_s", 80U, PointField::FLOAT32),
  };
  cloud.is_bigendian = false;
  cloud.point_step = 84U;
  cloud.row_step = cloud.point_step * cloud.width;
  cloud.data.resize(cloud.row_step);
  cloud.is_dense = true;

  for (std::size_t index = 0U; index < width; ++index) {
    write_value(cloud, index, 0U,
                static_cast<float>(5.0 + static_cast<double>(index)));
    write_value(cloud, index, 4U,
                static_cast<float>(-1.0 - static_cast<double>(index)));
    write_value(cloud, index, 16U, 4.8F);
    write_value(cloud, index, 20U, 2.0F);
    write_value(cloud, index, 24U,
                static_cast<float>(10.25 + static_cast<double>(index)));
    write_value(cloud, index, 28U,
                static_cast<float>(-2.5 - static_cast<double>(index)));
    write_value(cloud, index, 32U,
                static_cast<float>(0.1 + static_cast<double>(index)));
    write_value(cloud, index, 40U, static_cast<std::int32_t>(100 + index));
    write_value(cloud, index, 44U,
                static_cast<std::uint32_t>(20U + index));
    write_value(cloud, index, 60U,
                static_cast<float>(2.5 + static_cast<double>(index)));
    write_value(cloud, index, 64U,
                static_cast<float>(0.5 + 0.25 * static_cast<double>(index)));
    write_value(cloud, index, 80U,
                index == 0U ? -0.04F : 0.0075F);
  }
  return cloud;
}

TEST(VehicleDetectionMeasurementAdapter,
     ParsesExactStageBMapPositionsAndSourceIndices) {
  const auto measurements =
      VehicleDetectionMeasurementAdapter{}.adapt(exact_stage_b_cloud());
  ASSERT_EQ(measurements.size(), 2U);
  EXPECT_DOUBLE_EQ(measurements[0].x, 10.25);
  EXPECT_DOUBLE_EQ(measurements[0].y, -2.5);
  EXPECT_EQ(measurements[0].source_index, 0);
  EXPECT_EQ(measurements[0].point_count, 20U);
  EXPECT_DOUBLE_EQ(measurements[0].observed_length_m, 2.5);
  EXPECT_DOUBLE_EQ(measurements[0].observed_width_m, 0.5);
  EXPECT_DOUBLE_EQ(measurements[0].time_offset_s, 0.0);
  EXPECT_DOUBLE_EQ(measurements[1].x, 11.25);
  EXPECT_DOUBLE_EQ(measurements[1].y, -3.5);
  EXPECT_EQ(measurements[1].source_index, 1);
  EXPECT_EQ(measurements[1].point_count, 21U);
  EXPECT_DOUBLE_EQ(measurements[1].observed_length_m, 3.5);
  EXPECT_DOUBLE_EQ(measurements[1].observed_width_m, 0.75);
  EXPECT_DOUBLE_EQ(measurements[1].time_offset_s, 0.0);
}

TEST(VehicleDetectionMeasurementAdapter,
     PreservesRawPositiveAndNegativeMeasurementTimingSeparately) {
  const auto cloud = exact_stage_b_cloud();
  const auto measurements = VehicleDetectionMeasurementAdapter{}.adapt(cloud);
  const auto timing =
      VehicleDetectionMeasurementAdapter{}.adapt_measurement_timing(cloud);
  ASSERT_EQ(timing.size(), measurements.size());
  EXPECT_EQ(timing[0].source_index, measurements[0].source_index);
  EXPECT_NEAR(timing[0].measurement_time_offset_s, -0.04, 1.0e-8);
  EXPECT_EQ(timing[1].source_index, measurements[1].source_index);
  EXPECT_NEAR(timing[1].measurement_time_offset_s, 0.0075, 1.0e-8);
}

TEST(VehicleDetectionMeasurementAdapter,
     ParsesUiMetadataWithoutChangingCanonicalMeasurements) {
  const auto cloud = exact_stage_b_cloud();
  const auto measurements = VehicleDetectionMeasurementAdapter{}.adapt(cloud);
  const auto metadata =
      VehicleDetectionMeasurementAdapter{}.adapt_ui_metadata(cloud);
  ASSERT_EQ(metadata.size(), measurements.size());
  EXPECT_EQ(metadata[0].source_index, measurements[0].source_index);
  EXPECT_DOUBLE_EQ(metadata[0].relative_x_m, 5.0);
  EXPECT_DOUBLE_EQ(metadata[0].relative_y_m, -1.0);
  EXPECT_NEAR(metadata[0].body_yaw_in_map_rad, 0.1, 1.0e-6);
  EXPECT_NEAR(metadata[0].length_m, 4.8, 1.0e-6);
  EXPECT_DOUBLE_EQ(metadata[0].width_m, 2.0);

  auto invalid_geometry = cloud;
  write_value(invalid_geometry, 0U, 32U,
              std::numeric_limits<float>::quiet_NaN());
  EXPECT_NO_THROW(
      (void)VehicleDetectionMeasurementAdapter{}.adapt(invalid_geometry));
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt_ui_metadata(
                   invalid_geometry),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter,
     PreservesOriginalHeaderStampAndRejectsNonCanonicalStamp) {
  auto cloud = exact_stage_b_cloud();
  EXPECT_EQ(VehicleDetectionMeasurementAdapter::stamp_nanoseconds(cloud),
            123456789123LL);
  EXPECT_DOUBLE_EQ(VehicleDetectionMeasurementAdapter::stamp_seconds(cloud),
                   123.456789123);

  cloud.header.stamp.nanosec = 1000000000U;
  EXPECT_THROW(
      (void)VehicleDetectionMeasurementAdapter::stamp_nanoseconds(cloud),
      std::invalid_argument);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter,
     AcceptsExactEmptyPublisherSchemaWithoutInventingMeasurements) {
  const auto cloud = exact_stage_b_cloud(0U);
  const auto measurements = VehicleDetectionMeasurementAdapter{}.adapt(cloud);
  EXPECT_TRUE(measurements.empty());
  EXPECT_EQ(cloud.height, 1U);
  EXPECT_EQ(cloud.point_step, 84U);
  EXPECT_EQ(cloud.row_step, 0U);
  EXPECT_TRUE(cloud.data.empty());
}

TEST(VehicleDetectionMeasurementAdapter,
     IgnoresBodyHeadingMapYawAndPerFrameClusterLabel) {
  auto first = exact_stage_b_cloud(1U);
  auto second = first;
  write_value(first, 0U, 12U, -2.4F);
  write_value(first, 0U, 32U, -1.2F);
  write_value(first, 0U, 40U, static_cast<std::int32_t>(7));
  write_value(second, 0U, 12U, std::numeric_limits<float>::quiet_NaN());
  write_value(second, 0U, 32U, std::numeric_limits<float>::quiet_NaN());
  write_value(second, 0U, 40U, static_cast<std::int32_t>(987654));

  const auto a = VehicleDetectionMeasurementAdapter{}.adapt(first);
  const auto b = VehicleDetectionMeasurementAdapter{}.adapt(second);
  ASSERT_EQ(a.size(), 1U);
  ASSERT_EQ(b.size(), 1U);
  EXPECT_DOUBLE_EQ(a[0].x, b[0].x);
  EXPECT_DOUBLE_EQ(a[0].y, b[0].y);
  EXPECT_EQ(a[0].source_index, b[0].source_index);
}

TEST(VehicleDetectionMeasurementAdapter,
     PropagatesPointCountWithoutApplyingAMinimumPointGate) {
  auto cloud = exact_stage_b_cloud(1U);
  write_value(cloud, 0U, 44U, std::uint32_t{1U});
  auto measurements = VehicleDetectionMeasurementAdapter{}.adapt(cloud);
  ASSERT_EQ(measurements.size(), 1U);
  EXPECT_EQ(measurements[0].point_count, 1U);

  // Zero is impossible for a real Stage B cluster, but the adapter still
  // treats point_count as uncertainty metadata rather than a classifier.
  write_value(cloud, 0U, 44U, std::uint32_t{0U});
  measurements = VehicleDetectionMeasurementAdapter{}.adapt(cloud);
  ASSERT_EQ(measurements.size(), 1U);
  EXPECT_EQ(measurements[0].point_count, 0U);
}

TEST(VehicleDetectionMeasurementAdapter,
     RejectsMissingReorderedOrRenamedFieldsAndWrongCount) {
  auto cloud = exact_stage_b_cloud();
  cloud.fields.pop_back();
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  std::swap(cloud.fields[6], cloud.fields[7]);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.fields[6].name = "map_position_x";
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.fields[6].count = 2U;
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter,
     RejectsWrongDatatypeOrOffsetIncludingMapFields) {
  auto cloud = exact_stage_b_cloud();
  cloud.fields[6].datatype = PointField::FLOAT64;
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.fields[7].offset = 29U;
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.fields[10].datatype = PointField::UINT32;
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter,
     RejectsPointAndRowPaddingAndIncorrectDataSize) {
  auto cloud = exact_stage_b_cloud();
  cloud.point_step = 88U;
  cloud.row_step = cloud.point_step * cloud.width;
  cloud.data.resize(cloud.row_step);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.row_step += 8U;
  cloud.data.resize(cloud.row_step);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.data.pop_back();
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.data.push_back(0U);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter,
     RejectsOrganizedOrNonDenseCloudAndWrongFrame) {
  auto cloud = exact_stage_b_cloud();
  cloud.height = 2U;
  cloud.data.resize(static_cast<std::size_t>(cloud.row_step) * cloud.height);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.is_dense = false;
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  cloud.header.frame_id = "map";
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter, RejectsBigEndianStorage) {
  auto cloud = exact_stage_b_cloud();
  cloud.is_bigendian = true;
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter, RejectsNonFiniteMapPositionOnly) {
  auto cloud = exact_stage_b_cloud();
  write_value(cloud, 0U, 24U, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  write_value(cloud, 1U, 28U, std::numeric_limits<float>::infinity());
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(VehicleDetectionMeasurementAdapter,
     RejectsInvalidObservedExtentSupportMetadata) {
  auto cloud = exact_stage_b_cloud();
  write_value(cloud, 0U, 60U,
              std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  write_value(cloud, 0U, 64U, -0.1F);
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = exact_stage_b_cloud();
  write_value(cloud, 0U, 60U, 0.0F);
  write_value(cloud, 0U, 64U, 0.0F);
  const auto measurements =
      VehicleDetectionMeasurementAdapter{}.adapt(cloud);
  ASSERT_EQ(measurements.size(), 2U);
  EXPECT_DOUBLE_EQ(measurements[0].observed_length_m, 0.0);
  EXPECT_DOUBLE_EQ(measurements[0].observed_width_m, 0.0);
}

TEST(VehicleDetectionMeasurementAdapter,
     RejectsNonFiniteMeasurementTimeOffset) {
  auto cloud = exact_stage_b_cloud();
  write_value(cloud, 0U, 80U, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
  EXPECT_THROW(
      (void)VehicleDetectionMeasurementAdapter{}.adapt_measurement_timing(
          cloud),
      std::invalid_argument);

  cloud = exact_stage_b_cloud();
  write_value(cloud, 1U, 80U, std::numeric_limits<float>::infinity());
  EXPECT_THROW((void)VehicleDetectionMeasurementAdapter{}.adapt(cloud),
               std::invalid_argument);
}

} // namespace
} // namespace lidar_detection
