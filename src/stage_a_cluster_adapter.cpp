#include "lidar_detection/stage_a_cluster_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#include <sensor_msgs/msg/point_field.hpp>

namespace lidar_detection {
namespace {

sensor_msgs::msg::PointField
required_field(const sensor_msgs::msg::PointCloud2 &cloud,
               const std::string &name, std::uint8_t datatype) {
  for (const auto &field : cloud.fields) {
    if (field.name == name) {
      if (field.datatype != datatype || field.count != 1U) {
        throw std::invalid_argument("Stage A field '" + name +
                                    "' has the wrong datatype/count");
      }
      return field;
    }
  }
  throw std::invalid_argument("Stage A cloud is missing field '" + name + "'");
}

template <typename Value>
Value read_value(const std::uint8_t *point, std::uint32_t offset) {
  Value value{};
  std::memcpy(&value, point + offset, sizeof(Value));
  return value;
}

void validate_offset(const sensor_msgs::msg::PointField &field,
                     std::uint32_t point_step, std::size_t value_size) {
  if (field.offset > point_step ||
      value_size > static_cast<std::size_t>(point_step - field.offset)) {
    throw std::invalid_argument("Stage A field '" + field.name +
                                "' exceeds point_step");
  }
}

} // namespace

StageAClusterAdapterResult
StageAClusterAdapter::adapt(const sensor_msgs::msg::PointCloud2 &cloud) const {
  using sensor_msgs::msg::PointField;
  if (cloud.is_bigendian) {
    throw std::invalid_argument(
        "big-endian Stage A PointCloud2 is not supported");
  }
  if (cloud.height == 0U || cloud.width == 0U) {
    StageAClusterAdapterResult empty;
    empty.frame_id = cloud.header.frame_id;
    return empty;
  }
  if (cloud.point_step == 0U) {
    throw std::invalid_argument("Stage A point_step must be positive");
  }
  const std::size_t minimum_row_step =
      static_cast<std::size_t>(cloud.point_step) * cloud.width;
  if (cloud.row_step < minimum_row_step ||
      cloud.data.size() <
          static_cast<std::size_t>(cloud.row_step) * cloud.height) {
    throw std::invalid_argument("Stage A cloud data/row_step is truncated");
  }

  const auto x_field = required_field(cloud, "x", PointField::FLOAT32);
  const auto y_field = required_field(cloud, "y", PointField::FLOAT32);
  const auto z_field = required_field(cloud, "z", PointField::FLOAT32);
  const auto label_field =
      required_field(cloud, "label", PointField::INT32);
  validate_offset(x_field, cloud.point_step, sizeof(float));
  validate_offset(y_field, cloud.point_step, sizeof(float));
  validate_offset(z_field, cloud.point_step, sizeof(float));
  validate_offset(label_field, cloud.point_step, sizeof(std::int32_t));

  StageAClusterAdapterResult result;
  result.frame_id = cloud.header.frame_id;
  result.stats.input_points =
      static_cast<std::size_t>(cloud.width) * cloud.height;
  std::map<std::int32_t, std::vector<Point3d>> grouped;
  for (std::uint32_t row = 0U; row < cloud.height; ++row) {
    const auto *row_data =
        cloud.data.data() + static_cast<std::size_t>(row) * cloud.row_step;
    for (std::uint32_t column = 0U; column < cloud.width; ++column) {
      const auto *point =
          row_data + static_cast<std::size_t>(column) * cloud.point_step;
      const auto label =
          read_value<std::int32_t>(point, label_field.offset);
      if (label < 0) {
        ++result.stats.ignored_negative_labels;
        continue;
      }
      const Point3d xyz{
          static_cast<double>(read_value<float>(point, x_field.offset)),
          static_cast<double>(read_value<float>(point, y_field.offset)),
          static_cast<double>(read_value<float>(point, z_field.offset))};
      if (!std::isfinite(xyz.x) || !std::isfinite(xyz.y) ||
          !std::isfinite(xyz.z)) {
        throw std::invalid_argument(
            "Stage A cluster cloud contains non-finite XYZ");
      }
      grouped[label].push_back(xyz);
      ++result.stats.cluster_points;
    }
  }

  result.clusters.reserve(grouped.size());
  for (auto &[label, points] : grouped) {
    ClusterObservation cluster;
    cluster.label = label;
    cluster.points = std::move(points);
    result.clusters.push_back(std::move(cluster));
  }
  result.stats.clusters = result.clusters.size();
  return result;
}

} // namespace lidar_detection
