#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include "lidar_detection/stage_a_cluster_adapter.hpp"

namespace lidar_detection {
namespace {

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
void write_value(sensor_msgs::msg::PointCloud2 &cloud, std::size_t index,
                 std::uint32_t offset, Value value) {
  std::memcpy(cloud.data.data() + index * cloud.point_step + offset, &value,
              sizeof(Value));
}

sensor_msgs::msg::PointCloud2 valid_cloud() {
  using sensor_msgs::msg::PointField;
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = "base_link";
  cloud.height = 1U;
  cloud.width = 4U;
  cloud.point_step = 20U;
  cloud.row_step = cloud.width * cloud.point_step;
  cloud.fields = {field("x", 0U, PointField::FLOAT32),
                  field("y", 4U, PointField::FLOAT32),
                  field("z", 8U, PointField::FLOAT32),
                  field("label", 12U, PointField::INT32),
                  field("relative_time_s", 16U, PointField::FLOAT32)};
  cloud.is_dense = true;
  cloud.data.resize(cloud.row_step);
  const float xyz[4][3]{{1.0F, 2.0F, 3.0F},
                        {4.0F, 5.0F, 6.0F},
                        {7.0F, 8.0F, 9.0F},
                        {10.0F, 11.0F, 12.0F}};
  const std::int32_t labels[4]{2, -1, 1, 2};
  const float relative_times_s[4]{-0.04F, -0.02F, 0.01F, 0.04F};
  for (std::size_t index = 0U; index < 4U; ++index) {
    write_value(cloud, index, 0U, xyz[index][0]);
    write_value(cloud, index, 4U, xyz[index][1]);
    write_value(cloud, index, 8U, xyz[index][2]);
    write_value(cloud, index, 12U, labels[index]);
    write_value(cloud, index, 16U, relative_times_s[index]);
  }
  return cloud;
}

sensor_msgs::msg::PointCloud2
cloud_with_labels(const std::vector<std::int32_t> &labels) {
  using sensor_msgs::msg::PointField;
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = "base_link";
  cloud.height = 1U;
  cloud.width = static_cast<std::uint32_t>(labels.size());
  cloud.point_step = 20U;
  cloud.row_step = cloud.width * cloud.point_step;
  cloud.fields = {field("x", 0U, PointField::FLOAT32),
                  field("y", 4U, PointField::FLOAT32),
                  field("z", 8U, PointField::FLOAT32),
                  field("label", 12U, PointField::INT32),
                  field("relative_time_s", 16U, PointField::FLOAT32)};
  cloud.is_dense = true;
  cloud.data.resize(cloud.row_step);
  for (std::size_t index = 0U; index < labels.size(); ++index) {
    write_value(cloud, index, 0U, static_cast<float>(index));
    write_value(cloud, index, 4U, static_cast<float>(index + 1U));
    write_value(cloud, index, 8U, static_cast<float>(index + 2U));
    write_value(cloud, index, 12U, labels[index]);
    write_value(cloud, index, 16U,
                static_cast<float>(index) * 0.01F - 0.03F);
  }
  return cloud;
}

TEST(StageAClusterAdapter, GroupsNonGroundLabelsDeterministically) {
  const auto result = StageAClusterAdapter{}.adapt(valid_cloud());
  EXPECT_EQ(result.frame_id, "base_link");
  ASSERT_EQ(result.clusters.size(), 2U);
  EXPECT_EQ(result.clusters[0].label, 1);
  ASSERT_EQ(result.clusters[0].points.size(), 1U);
  EXPECT_DOUBLE_EQ(result.clusters[0].points[0].x, 7.0);
  EXPECT_NEAR(result.clusters[0].mean_relative_time_s, 0.01, 1.0e-8);
  EXPECT_EQ(result.clusters[1].label, 2);
  ASSERT_EQ(result.clusters[1].points.size(), 2U);
  EXPECT_DOUBLE_EQ(result.clusters[1].points[1].z, 12.0);
  EXPECT_NEAR(result.clusters[1].mean_relative_time_s, 0.0, 1.0e-8);
  EXPECT_EQ(result.stats.input_points, 4U);
  EXPECT_EQ(result.stats.ignored_negative_labels, 1U);
  EXPECT_EQ(result.stats.cluster_points, 3U);
  EXPECT_EQ(result.stats.clusters, 2U);
}

TEST(StageAClusterAdapter, DenseGroupingPreservesLabelAndPointOrder) {
  const auto result = StageAClusterAdapter{}.adapt(
      cloud_with_labels({2, 0, 1, 2, -1, 0, 1, 2}));

  ASSERT_EQ(result.clusters.size(), 3U);
  for (std::size_t label = 0U; label < result.clusters.size(); ++label) {
    EXPECT_EQ(result.clusters[label].label, static_cast<std::int32_t>(label));
  }
  ASSERT_EQ(result.clusters[0].points.size(), 2U);
  EXPECT_DOUBLE_EQ(result.clusters[0].points[0].x, 1.0);
  EXPECT_DOUBLE_EQ(result.clusters[0].points[1].x, 5.0);
  EXPECT_NEAR(result.clusters[0].mean_relative_time_s, 0.0, 1.0e-8);
  ASSERT_EQ(result.clusters[1].points.size(), 2U);
  EXPECT_DOUBLE_EQ(result.clusters[1].points[0].x, 2.0);
  EXPECT_DOUBLE_EQ(result.clusters[1].points[1].x, 6.0);
  EXPECT_NEAR(result.clusters[1].mean_relative_time_s, 0.01, 1.0e-8);
  ASSERT_EQ(result.clusters[2].points.size(), 3U);
  EXPECT_DOUBLE_EQ(result.clusters[2].points[0].x, 0.0);
  EXPECT_DOUBLE_EQ(result.clusters[2].points[1].x, 3.0);
  EXPECT_DOUBLE_EQ(result.clusters[2].points[2].x, 7.0);
  EXPECT_NEAR(result.clusters[2].mean_relative_time_s,
              (-0.03 + 0.0 + 0.04) / 3.0, 1.0e-8);
  EXPECT_EQ(result.stats.input_points, 8U);
  EXPECT_EQ(result.stats.ignored_negative_labels, 1U);
  EXPECT_EQ(result.stats.cluster_points, 7U);
  EXPECT_EQ(result.stats.clusters, 3U);
}

TEST(StageAClusterAdapter, SparseAndHugeLabelsUseBoundedFallbackSemantics) {
  constexpr auto huge_label = std::numeric_limits<std::int32_t>::max();
  const auto result = StageAClusterAdapter{}.adapt(
      cloud_with_labels({huge_label, 7, 0, huge_label, 7}));

  ASSERT_EQ(result.clusters.size(), 3U);
  EXPECT_EQ(result.clusters[0].label, 0);
  ASSERT_EQ(result.clusters[0].points.size(), 1U);
  EXPECT_DOUBLE_EQ(result.clusters[0].points[0].x, 2.0);
  EXPECT_NEAR(result.clusters[0].mean_relative_time_s, -0.01, 1.0e-8);
  EXPECT_EQ(result.clusters[1].label, 7);
  ASSERT_EQ(result.clusters[1].points.size(), 2U);
  EXPECT_DOUBLE_EQ(result.clusters[1].points[0].x, 1.0);
  EXPECT_DOUBLE_EQ(result.clusters[1].points[1].x, 4.0);
  EXPECT_NEAR(result.clusters[1].mean_relative_time_s, -0.005, 1.0e-8);
  EXPECT_EQ(result.clusters[2].label, huge_label);
  ASSERT_EQ(result.clusters[2].points.size(), 2U);
  EXPECT_DOUBLE_EQ(result.clusters[2].points[0].x, 0.0);
  EXPECT_DOUBLE_EQ(result.clusters[2].points[1].x, 3.0);
  EXPECT_NEAR(result.clusters[2].mean_relative_time_s, -0.015, 1.0e-8);
  EXPECT_EQ(result.stats.cluster_points, 5U);
  EXPECT_EQ(result.stats.clusters, 3U);
}

TEST(StageAClusterAdapter, RejectsSchemaAndDataViolations) {
  auto cloud = valid_cloud();
  cloud.fields.pop_back();
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  cloud.row_step -= 1U;
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  write_value(cloud, 0U, 0U, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  write_value(cloud, 1U, 0U, std::numeric_limits<float>::quiet_NaN());
  write_value(cloud, 1U, 16U, std::numeric_limits<float>::quiet_NaN());
  EXPECT_NO_THROW((void)StageAClusterAdapter{}.adapt(cloud));

  cloud = valid_cloud();
  write_value(cloud, 0U, 16U, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  cloud.fields[4].datatype = sensor_msgs::msg::PointField::FLOAT64;
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  cloud.fields[3].offset = 16U;
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  cloud.point_step = 24U;
  cloud.row_step = cloud.point_step * cloud.width;
  cloud.data.resize(cloud.row_step);
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  cloud.is_dense = false;
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);

  cloud = valid_cloud();
  cloud.is_bigendian = true;
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(cloud),
               std::invalid_argument);
}

TEST(StageAClusterAdapter, AcceptsAnEmptyCloudWithoutInventingClusters) {
  auto cloud = valid_cloud();
  cloud.width = 0U;
  cloud.row_step = 0U;
  cloud.data.clear();
  const auto result = StageAClusterAdapter{}.adapt(cloud);
  EXPECT_TRUE(result.clusters.empty());
  EXPECT_EQ(result.stats.input_points, 0U);

  sensor_msgs::msg::PointCloud2 malformed_empty;
  malformed_empty.header.frame_id = "base_link";
  EXPECT_THROW((void)StageAClusterAdapter{}.adapt(malformed_empty),
               std::invalid_argument);
}

} // namespace
} // namespace lidar_detection
