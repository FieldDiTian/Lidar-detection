#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include <gtest/gtest.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include "lidar_detection/stage_a_cluster_adapter.hpp"

namespace lidar_detection {
namespace {

sensor_msgs::msg::PointField field(const std::string &name,
                                   std::uint32_t offset,
                                   std::uint8_t datatype) {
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
                  field("label", 16U, PointField::INT32)};
  cloud.data.resize(cloud.row_step);
  const float xyz[4][3]{{1.0F, 2.0F, 3.0F}, {4.0F, 5.0F, 6.0F},
                        {7.0F, 8.0F, 9.0F}, {10.0F, 11.0F, 12.0F}};
  const std::int32_t labels[4]{2, -1, 1, 2};
  for (std::size_t index = 0U; index < 4U; ++index) {
    write_value(cloud, index, 0U, xyz[index][0]);
    write_value(cloud, index, 4U, xyz[index][1]);
    write_value(cloud, index, 8U, xyz[index][2]);
    write_value(cloud, index, 16U, labels[index]);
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
  EXPECT_EQ(result.clusters[1].label, 2);
  ASSERT_EQ(result.clusters[1].points.size(), 2U);
  EXPECT_DOUBLE_EQ(result.clusters[1].points[1].z, 12.0);
  EXPECT_EQ(result.stats.input_points, 4U);
  EXPECT_EQ(result.stats.ignored_negative_labels, 1U);
  EXPECT_EQ(result.stats.cluster_points, 3U);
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
}

TEST(StageAClusterAdapter, AcceptsAnEmptyCloudWithoutInventingClusters) {
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = "base_link";
  const auto result = StageAClusterAdapter{}.adapt(cloud);
  EXPECT_TRUE(result.clusters.empty());
  EXPECT_EQ(result.stats.input_points, 0U);
}

} // namespace
} // namespace lidar_detection
