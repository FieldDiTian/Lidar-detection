#include "lidar_detection/vehicle_detection_measurement_adapter.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include <sensor_msgs/msg/point_field.hpp>

namespace lidar_detection {
namespace {

using PointCloud2 = sensor_msgs::msg::PointCloud2;
using PointField = sensor_msgs::msg::PointField;

constexpr std::uint32_t kStageBPointStep = 84U;
constexpr std::uint32_t kBaseXOffset = 0U;
constexpr std::uint32_t kBaseYOffset = 4U;
constexpr std::uint32_t kLengthOffset = 16U;
constexpr std::uint32_t kWidthOffset = 20U;
constexpr std::uint32_t kMapXOffset = 24U;
constexpr std::uint32_t kMapYOffset = 28U;
constexpr std::uint32_t kMapYawOffset = 32U;
constexpr std::uint32_t kPointCountOffset = 44U;
constexpr std::uint32_t kObservedLengthOffset = 60U;
constexpr std::uint32_t kObservedWidthOffset = 64U;
constexpr std::uint32_t kMeasurementTimeOffset = 80U;
constexpr std::uint32_t kNanosecondsPerSecond = 1000000000U;

struct ExpectedField {
  const char *name;
  std::uint32_t offset;
  std::uint8_t datatype;
};

// This is deliberately the complete schema emitted by
// VehicleDetectionNode::make_detection_cloud(), rather than a permissive
// search for two conveniently named fields. A Stage B wire change must be
// reviewed explicitly before it can silently affect Stage C.
constexpr std::array<ExpectedField, 21U> kExpectedFields{{
    {"x", 0U, PointField::FLOAT32},
    {"y", 4U, PointField::FLOAT32},
    {"z", 8U, PointField::FLOAT32},
    {"yaw", 12U, PointField::FLOAT32},
    {"length", 16U, PointField::FLOAT32},
    {"width", 20U, PointField::FLOAT32},
    {"map_x", kMapXOffset, PointField::FLOAT32},
    {"map_y", kMapYOffset, PointField::FLOAT32},
    {"map_yaw", 32U, PointField::FLOAT32},
    {"heading_source", 36U, PointField::UINT32},
    {"cluster_label", 40U, PointField::INT32},
    {"point_count", kPointCountOffset, PointField::UINT32},
    {"reference_inliers", 48U, PointField::UINT32},
    {"variance_inliers", 52U, PointField::UINT32},
    {"variance_score", 56U, PointField::FLOAT32},
    {"observed_length", 60U, PointField::FLOAT32},
    {"observed_width", 64U, PointField::FLOAT32},
    {"map_support_distance", 68U, PointField::FLOAT32},
    {"track_lateral", 72U, PointField::FLOAT32},
    {"track_half_width", 76U, PointField::FLOAT32},
    {"measurement_time_offset_s", kMeasurementTimeOffset,
     PointField::FLOAT32},
}};

template <typename Value>
Value read_value(const std::uint8_t *point, std::uint32_t offset) {
  Value value{};
  std::memcpy(&value, point + offset, sizeof(Value));
  return value;
}

void validate_schema_and_storage(const PointCloud2 &cloud) {
  if (cloud.header.frame_id != "base_link") {
    throw std::invalid_argument(
        "Stage B vehicle detections must use frame_id 'base_link'");
  }
  if (cloud.is_bigendian) {
    throw std::invalid_argument(
        "big-endian Stage B vehicle detections are not supported");
  }
  if (cloud.height != 1U) {
    throw std::invalid_argument(
        "Stage B vehicle detections must be an unorganized height=1 cloud");
  }
  if (!cloud.is_dense) {
    throw std::invalid_argument(
        "Stage B vehicle detections must retain the dense publisher contract");
  }
  if (cloud.point_step != kStageBPointStep) {
    throw std::invalid_argument(
        "Stage B vehicle detection point_step must equal 84 bytes");
  }
  if (cloud.fields.size() != kExpectedFields.size()) {
    throw std::invalid_argument(
        "Stage B vehicle detection field count does not match the publisher");
  }
  for (std::size_t index = 0U; index < kExpectedFields.size(); ++index) {
    const auto &actual = cloud.fields[index];
    const auto &expected = kExpectedFields[index];
    if (actual.name != expected.name || actual.offset != expected.offset ||
        actual.datatype != expected.datatype || actual.count != 1U) {
      throw std::invalid_argument(
          "Stage B vehicle detection field mismatch at index " +
          std::to_string(index) + " ('" + expected.name + "')");
    }
  }

  const auto width = static_cast<std::size_t>(cloud.width);
  if (width > std::numeric_limits<std::size_t>::max() /
                  static_cast<std::size_t>(kStageBPointStep)) {
    throw std::invalid_argument(
        "Stage B vehicle detection dimensions overflow size_t");
  }
  if (width >
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument(
        "Stage B vehicle detection point index exceeds source_index range");
  }
  const auto expected_row_step =
      width * static_cast<std::size_t>(kStageBPointStep);
  if (expected_row_step >
          static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) ||
      cloud.row_step != static_cast<std::uint32_t>(expected_row_step)) {
    throw std::invalid_argument(
        "Stage B vehicle detection row_step must equal width * point_step");
  }
  if (cloud.data.size() != expected_row_step) {
    throw std::invalid_argument(
        "Stage B vehicle detection data size does not match its dimensions");
  }
}

} // namespace

std::int64_t VehicleDetectionMeasurementAdapter::stamp_nanoseconds(
    const PointCloud2 &cloud) {
  if (cloud.header.stamp.nanosec >= kNanosecondsPerSecond) {
    throw std::invalid_argument(
        "Stage B vehicle detection header has a non-canonical nanosecond "
        "field");
  }
  return static_cast<std::int64_t>(cloud.header.stamp.sec) *
             static_cast<std::int64_t>(kNanosecondsPerSecond) +
         static_cast<std::int64_t>(cloud.header.stamp.nanosec);
}

double
VehicleDetectionMeasurementAdapter::stamp_seconds(const PointCloud2 &cloud) {
  return static_cast<double>(stamp_nanoseconds(cloud)) /
         static_cast<double>(kNanosecondsPerSecond);
}

std::vector<CvtrMeasurement>
VehicleDetectionMeasurementAdapter::adapt(const PointCloud2 &cloud) const {
  // Validate the timestamp at the same fail-closed boundary even though the
  // vector element intentionally contains only position plus uncertainty
  // metadata.
  (void)stamp_nanoseconds(cloud);
  validate_schema_and_storage(cloud);

  std::vector<CvtrMeasurement> measurements;
  measurements.reserve(static_cast<std::size_t>(cloud.width));
  for (std::size_t index = 0U; index < cloud.width; ++index) {
    const auto *point =
        cloud.data.data() + index * static_cast<std::size_t>(kStageBPointStep);
    const auto map_x =
        static_cast<double>(read_value<float>(point, kMapXOffset));
    const auto map_y =
        static_cast<double>(read_value<float>(point, kMapYOffset));
    const auto point_count =
        read_value<std::uint32_t>(point, kPointCountOffset);
    const auto observed_length_m = static_cast<double>(
        read_value<float>(point, kObservedLengthOffset));
    const auto observed_width_m = static_cast<double>(
        read_value<float>(point, kObservedWidthOffset));
    const auto measurement_time_offset_s = static_cast<double>(
        read_value<float>(point, kMeasurementTimeOffset));
    if (!std::isfinite(map_x) || !std::isfinite(map_y) ||
        !std::isfinite(observed_length_m) ||
        !std::isfinite(observed_width_m) || observed_length_m < 0.0 ||
        observed_width_m < 0.0) {
      throw std::invalid_argument(
          "Stage B vehicle detection contains invalid map position or "
          "observed extent");
    }
    if (!std::isfinite(measurement_time_offset_s)) {
      throw std::invalid_argument(
          "Stage B vehicle detection contains non-finite "
          "measurement_time_offset_s");
    }
    CvtrMeasurement measurement;
    measurement.x = map_x;
    measurement.y = map_y;
    measurement.source_index = static_cast<std::int32_t>(index);
    measurement.point_count = point_count;
    measurement.observed_length_m = observed_length_m;
    measurement.observed_width_m = observed_width_m;
    measurements.push_back(measurement);
  }
  return measurements;
}

std::vector<VehicleDetectionMeasurementTiming>
VehicleDetectionMeasurementAdapter::adapt_measurement_timing(
    const PointCloud2 &cloud) const {
  (void)stamp_nanoseconds(cloud);
  validate_schema_and_storage(cloud);

  std::vector<VehicleDetectionMeasurementTiming> timing;
  timing.reserve(static_cast<std::size_t>(cloud.width));
  for (std::size_t index = 0U; index < cloud.width; ++index) {
    const auto *point =
        cloud.data.data() + index * static_cast<std::size_t>(kStageBPointStep);
    const auto measurement_time_offset_s = static_cast<double>(
        read_value<float>(point, kMeasurementTimeOffset));
    if (!std::isfinite(measurement_time_offset_s)) {
      throw std::invalid_argument(
          "Stage B vehicle detection contains non-finite "
          "measurement_time_offset_s");
    }
    timing.push_back(VehicleDetectionMeasurementTiming{
        static_cast<std::int32_t>(index), measurement_time_offset_s});
  }
  return timing;
}

std::vector<StableUiTargetDetectionMetadata>
VehicleDetectionMeasurementAdapter::adapt_ui_metadata(
    const PointCloud2 &cloud) const {
  (void)stamp_nanoseconds(cloud);
  validate_schema_and_storage(cloud);

  std::vector<StableUiTargetDetectionMetadata> metadata;
  metadata.reserve(static_cast<std::size_t>(cloud.width));
  for (std::size_t index = 0U; index < cloud.width; ++index) {
    const auto *point =
        cloud.data.data() + index * static_cast<std::size_t>(kStageBPointStep);
    const auto relative_x_m =
        static_cast<double>(read_value<float>(point, kBaseXOffset));
    const auto relative_y_m =
        static_cast<double>(read_value<float>(point, kBaseYOffset));
    const auto body_yaw_in_map_rad =
        static_cast<double>(read_value<float>(point, kMapYawOffset));
    const auto length_m =
        static_cast<double>(read_value<float>(point, kLengthOffset));
    const auto width_m =
        static_cast<double>(read_value<float>(point, kWidthOffset));
    const std::array<double, 5U> values{
        relative_x_m, relative_y_m, body_yaw_in_map_rad, length_m, width_m};
    if (!std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); }) ||
        length_m <= 0.0 || width_m <= 0.0) {
      throw std::invalid_argument(
          "Stage B UI metadata requires finite relative pose/body geometry "
          "and positive dimensions");
    }
    metadata.push_back(StableUiTargetDetectionMetadata{
        static_cast<std::int32_t>(index), relative_x_m, relative_y_m,
        body_yaw_in_map_rad, length_m, width_m});
  }
  return metadata;
}

} // namespace lidar_detection
