#include "lidar_detection/stage_a_cluster_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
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
constexpr std::uint32_t kStageAPointStep = 20U;
constexpr std::uint32_t kXOffset = 0U;
constexpr std::uint32_t kYOffset = 4U;
constexpr std::uint32_t kZOffset = 8U;
constexpr std::uint32_t kLabelOffset = 12U;
constexpr std::uint32_t kRelativeTimeOffset = 16U;

struct ExpectedField {
  const char *name;
  std::uint32_t offset;
  std::uint8_t datatype;
};

constexpr std::array<ExpectedField, 5U> kExpectedFields{{
    {"x", kXOffset, sensor_msgs::msg::PointField::FLOAT32},
    {"y", kYOffset, sensor_msgs::msg::PointField::FLOAT32},
    {"z", kZOffset, sensor_msgs::msg::PointField::FLOAT32},
    {"label", kLabelOffset, sensor_msgs::msg::PointField::INT32},
    {"relative_time_s", kRelativeTimeOffset,
     sensor_msgs::msg::PointField::FLOAT32},
}};

template <typename Value>
Value read_value(const std::uint8_t *point, std::uint32_t offset) {
  Value value{};
  std::memcpy(&value, point + offset, sizeof(Value));
  return value;
}

void validate_schema_and_storage(const sensor_msgs::msg::PointCloud2 &cloud) {
  if (cloud.is_bigendian) {
    throw std::invalid_argument(
        "big-endian Stage A PointCloud2 is not supported");
  }
  if (cloud.height != 1U) {
    throw std::invalid_argument(
        "Stage A cluster cloud must be an unorganized height=1 cloud");
  }
  if (!cloud.is_dense) {
    throw std::invalid_argument(
        "Stage A cluster cloud must retain the dense publisher contract");
  }
  if (cloud.point_step != kStageAPointStep) {
    throw std::invalid_argument(
        "Stage A cluster cloud point_step must equal 20 bytes");
  }
  if (cloud.fields.size() != kExpectedFields.size()) {
    throw std::invalid_argument(
        "Stage A cluster cloud field count does not match the publisher");
  }
  for (std::size_t index = 0U; index < kExpectedFields.size(); ++index) {
    const auto &actual = cloud.fields[index];
    const auto &expected = kExpectedFields[index];
    if (actual.name != expected.name || actual.offset != expected.offset ||
        actual.datatype != expected.datatype || actual.count != 1U) {
      throw std::invalid_argument(
          "Stage A cluster cloud field mismatch at index " +
          std::to_string(index) + " ('" + expected.name + "')");
    }
  }

  const auto width = static_cast<std::size_t>(cloud.width);
  if (width > std::numeric_limits<std::size_t>::max() /
                  static_cast<std::size_t>(kStageAPointStep)) {
    throw std::invalid_argument(
        "Stage A cluster cloud dimensions overflow size_t");
  }
  const auto expected_row_step =
      width * static_cast<std::size_t>(kStageAPointStep);
  if (expected_row_step >
          static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
      cloud.row_step != static_cast<std::uint32_t>(expected_row_step)) {
    throw std::invalid_argument(
        "Stage A cluster cloud row_step must equal width * point_step");
  }
  if (cloud.data.size() != expected_row_step) {
    throw std::invalid_argument(
        "Stage A cluster cloud data size does not match its dimensions");
  }
}

} // namespace

StageAClusterAdapterResult
StageAClusterAdapter::adapt(const sensor_msgs::msg::PointCloud2 &cloud) const {
  validate_schema_and_storage(cloud);

  StageAClusterAdapterResult result;
  result.frame_id = cloud.header.frame_id;
  result.stats.input_points = static_cast<std::size_t>(cloud.width);
  if (cloud.width == 0U) {
    return result;
  }

  // The accepted Stage A output uses dense nonnegative labels. Count those
  // labels while validating the cloud, then reserve every cluster exactly
  // before the grouping pass. A sparse or oversized label fails over to the
  // ordered-map implementation below without changing the wire semantics.
  const auto dense_slot_limit =
      std::min(result.stats.input_points, kMaximumDenseLabelSlots);
  std::vector<std::size_t> dense_point_counts;
  std::vector<double> dense_time_sums;
  bool dense_candidate = true;
  for (std::uint32_t column = 0U; column < cloud.width; ++column) {
    const auto *point =
        cloud.data.data() + static_cast<std::size_t>(column) * kStageAPointStep;
    const auto label = read_value<std::int32_t>(point, kLabelOffset);
    if (label < 0) {
      ++result.stats.ignored_negative_labels;
      continue;
    }
    const Point3d xyz{
        static_cast<double>(read_value<float>(point, kXOffset)),
        static_cast<double>(read_value<float>(point, kYOffset)),
        static_cast<double>(read_value<float>(point, kZOffset))};
    const auto relative_time_s =
        static_cast<double>(read_value<float>(point, kRelativeTimeOffset));
    if (!std::isfinite(xyz.x) || !std::isfinite(xyz.y) ||
        !std::isfinite(xyz.z)) {
      throw std::invalid_argument(
          "Stage A cluster cloud contains non-finite XYZ");
    }
    if (!std::isfinite(relative_time_s)) {
      throw std::invalid_argument(
          "Stage A cluster cloud contains non-finite relative_time_s");
    }
    ++result.stats.cluster_points;
    if (dense_candidate) {
      const auto label_index = static_cast<std::size_t>(label);
      if (label_index >= dense_slot_limit) {
        dense_candidate = false;
        dense_point_counts.clear();
        dense_time_sums.clear();
        continue;
      }
      if (label_index >= dense_point_counts.size()) {
        dense_point_counts.resize(label_index + 1U, 0U);
        dense_time_sums.resize(label_index + 1U, 0.0);
      }
      ++dense_point_counts[label_index];
      dense_time_sums[label_index] += relative_time_s;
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
      cluster.mean_relative_time_s =
          dense_time_sums[label] /
          static_cast<double>(dense_point_counts[label]);
      result.clusters.push_back(std::move(cluster));
    }

    for (std::uint32_t column = 0U; column < cloud.width; ++column) {
      const auto *point = cloud.data.data() +
                          static_cast<std::size_t>(column) * kStageAPointStep;
      const auto label = read_value<std::int32_t>(point, kLabelOffset);
      if (label < 0) {
        continue;
      }
      result.clusters[static_cast<std::size_t>(label)].points.push_back(
          {static_cast<double>(read_value<float>(point, kXOffset)),
           static_cast<double>(read_value<float>(point, kYOffset)),
           static_cast<double>(read_value<float>(point, kZOffset))});
    }
  } else {
    struct ClusterAccumulator {
      std::vector<Point3d> points;
      double relative_time_sum_s{0.0};
    };
    std::map<std::int32_t, ClusterAccumulator> grouped;
    for (std::uint32_t column = 0U; column < cloud.width; ++column) {
      const auto *point = cloud.data.data() +
                          static_cast<std::size_t>(column) * kStageAPointStep;
      const auto label = read_value<std::int32_t>(point, kLabelOffset);
      if (label < 0) {
        continue;
      }
      auto &cluster = grouped[label];
      cluster.points.push_back(
          {static_cast<double>(read_value<float>(point, kXOffset)),
           static_cast<double>(read_value<float>(point, kYOffset)),
           static_cast<double>(read_value<float>(point, kZOffset))});
      cluster.relative_time_sum_s +=
          static_cast<double>(read_value<float>(point, kRelativeTimeOffset));
    }

    result.clusters.reserve(grouped.size());
    for (auto &[label, accumulator] : grouped) {
      ClusterObservation cluster;
      cluster.label = label;
      cluster.mean_relative_time_s =
          accumulator.relative_time_sum_s /
          static_cast<double>(accumulator.points.size());
      cluster.points = std::move(accumulator.points);
      result.clusters.push_back(std::move(cluster));
    }
  }
  result.stats.clusters = result.clusters.size();
  return result;
}

} // namespace lidar_detection
