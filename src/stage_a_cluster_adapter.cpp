#include "lidar_detection/stage_a_cluster_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#include <sensor_msgs/msg/point_field.hpp>

namespace lidar_detection {
namespace {

// Stage A assigns dense labels from zero, but this adapter is also a public ROS
// message boundary and must remain safe for malformed or foreign publishers.
// Keeping the dense table bounded prevents a single large int32 label from
// turning into an allocation proportional to the label value.
constexpr std::size_t kMaximumDenseLabelSlots = 1U << 16U;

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
  const auto label_field = required_field(cloud, "label", PointField::INT32);
  validate_offset(x_field, cloud.point_step, sizeof(float));
  validate_offset(y_field, cloud.point_step, sizeof(float));
  validate_offset(z_field, cloud.point_step, sizeof(float));
  validate_offset(label_field, cloud.point_step, sizeof(std::int32_t));

  StageAClusterAdapterResult result;
  result.frame_id = cloud.header.frame_id;
  result.stats.input_points =
      static_cast<std::size_t>(cloud.width) * cloud.height;

  // The accepted Stage A output uses dense nonnegative labels. Count those
  // labels while validating the cloud, then reserve every cluster exactly
  // before the grouping pass. A sparse or oversized label fails over to the
  // ordered-map implementation below without changing the wire semantics.
  const auto dense_slot_limit =
      std::min(result.stats.input_points, kMaximumDenseLabelSlots);
  std::vector<std::size_t> dense_point_counts;
  bool dense_candidate = true;
  for (std::uint32_t row = 0U; row < cloud.height; ++row) {
    const auto *row_data =
        cloud.data.data() + static_cast<std::size_t>(row) * cloud.row_step;
    for (std::uint32_t column = 0U; column < cloud.width; ++column) {
      const auto *point =
          row_data + static_cast<std::size_t>(column) * cloud.point_step;
      const auto label = read_value<std::int32_t>(point, label_field.offset);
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
      ++result.stats.cluster_points;
      if (dense_candidate) {
        const auto label_index = static_cast<std::size_t>(label);
        if (label_index >= dense_slot_limit) {
          dense_candidate = false;
          dense_point_counts.clear();
          continue;
        }
        if (label_index >= dense_point_counts.size()) {
          dense_point_counts.resize(label_index + 1U, 0U);
        }
        ++dense_point_counts[label_index];
      }
    }
  }

  if (dense_candidate) {
    dense_candidate =
        std::all_of(dense_point_counts.begin(), dense_point_counts.end(),
                    [](std::size_t count) { return count != 0U; });
  }

  if (dense_candidate) {
    result.clusters.reserve(dense_point_counts.size());
    for (std::size_t label = 0U; label < dense_point_counts.size(); ++label) {
      ClusterObservation cluster;
      cluster.label = static_cast<std::int32_t>(label);
      cluster.points.reserve(dense_point_counts[label]);
      result.clusters.push_back(std::move(cluster));
    }

    for (std::uint32_t row = 0U; row < cloud.height; ++row) {
      const auto *row_data =
          cloud.data.data() + static_cast<std::size_t>(row) * cloud.row_step;
      for (std::uint32_t column = 0U; column < cloud.width; ++column) {
        const auto *point =
            row_data + static_cast<std::size_t>(column) * cloud.point_step;
        const auto label = read_value<std::int32_t>(point, label_field.offset);
        if (label < 0) {
          continue;
        }
        result.clusters[static_cast<std::size_t>(label)].points.push_back(
            {static_cast<double>(read_value<float>(point, x_field.offset)),
             static_cast<double>(read_value<float>(point, y_field.offset)),
             static_cast<double>(read_value<float>(point, z_field.offset))});
      }
    }
  } else {
    std::map<std::int32_t, std::vector<Point3d>> grouped;
    for (std::uint32_t row = 0U; row < cloud.height; ++row) {
      const auto *row_data =
          cloud.data.data() + static_cast<std::size_t>(row) * cloud.row_step;
      for (std::uint32_t column = 0U; column < cloud.width; ++column) {
        const auto *point =
            row_data + static_cast<std::size_t>(column) * cloud.point_step;
        const auto label = read_value<std::int32_t>(point, label_field.offset);
        if (label < 0) {
          continue;
        }
        grouped[label].push_back(
            {static_cast<double>(read_value<float>(point, x_field.offset)),
             static_cast<double>(read_value<float>(point, y_field.offset)),
             static_cast<double>(read_value<float>(point, z_field.offset))});
      }
    }

    result.clusters.reserve(grouped.size());
    for (auto &[label, points] : grouped) {
      ClusterObservation cluster;
      cluster.label = label;
      cluster.points = std::move(points);
      result.clusters.push_back(std::move(cluster));
    }
  }
  result.stats.clusters = result.clusters.size();
  return result;
}

} // namespace lidar_detection
