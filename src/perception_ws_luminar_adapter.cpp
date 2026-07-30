#include "lidar_detection/perception_ws_luminar_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include <sensor_msgs/msg/point_field.hpp>

#include <lum_common_ros_2_com_pointcloud/utils/point_registration.h>
#include <lum_drivers_lidar_iris_codecs/combined_layer_codec.h>
#include <lum_drivers_lidar_iris_types/point_cloud_layer.h>

namespace lidar_detection {
namespace {

using PointField = sensor_msgs::msg::PointField;
using SdkPoint = lum::drivers::lidar::iris::types::point::CombinedData;
using SdkCloud =
    lum::drivers::lidar::iris::types::point_cloud::UnstructuredCombinedLayer;

const sensor_msgs::msg::PointCloud2::_fields_type &
perception_ws_fields() {
  // Luminar's PointFields::getFields() lazily mutates a static vector without
  // synchronization. Stage A adapts all three sensors concurrently, so put
  // that one-time SDK registration behind C++'s thread-safe function-static
  // initialization and expose only the immutable cached result.
  static const auto fields =
      lum::common::swc::point_registration::PointFields<SdkPoint>::getFields();
  return fields;
}

const PointField &
validate_perception_ws_schema(const sensor_msgs::msg::PointCloud2 &cloud) {
  if (cloud.is_bigendian) {
    throw std::runtime_error(
        "perception-ws Luminar output must be little-endian");
  }
  if (cloud.height != 1U || !cloud.is_dense) {
    throw std::runtime_error("perception-ws Luminar output must be an "
                             "unstructured dense-layout cloud");
  }
  if (cloud.point_step != sizeof(SdkPoint)) {
    throw std::runtime_error("PointCloud2 point_step does not match "
                             "perception-ws Luminar CombinedData");
  }

  const auto &expected = perception_ws_fields();
  if (cloud.fields.size() != expected.size()) {
    throw std::runtime_error(
        "PointCloud2 field count does not match perception-ws Luminar decoder");
  }

  const PointField *timestamp = nullptr;
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    const auto &actual = cloud.fields[index];
    const auto &sdk = expected[index];
    if (actual.name != sdk.name || actual.offset != sdk.offset) {
      throw std::runtime_error(
          "PointCloud2 field order/offset does not match perception-ws at '" +
          sdk.name + "'");
    }

    if (sdk.name == "timestamp") {
      // perception-ws intentionally changes the SDK's raw UINT8[8] timestamp
      // metadata and bytes to one FLOAT64 relative time after codec encoding.
      if (actual.datatype != PointField::FLOAT64 || actual.count != 1U) {
        throw std::runtime_error("perception-ws timestamp must be FLOAT64[1]");
      }
      timestamp = &actual;
    } else if (actual.datatype != sdk.datatype || actual.count != sdk.count) {
      throw std::runtime_error(
          "PointCloud2 datatype/count does not match perception-ws at '" +
          sdk.name + "'");
    }
  }
  if (timestamp == nullptr) {
    throw std::runtime_error("perception-ws timestamp field is missing");
  }

  const auto point_count = static_cast<std::size_t>(cloud.width) *
                           static_cast<std::size_t>(cloud.height);
  if (cloud.width != 0U &&
      point_count / static_cast<std::size_t>(cloud.width) != cloud.height) {
    throw std::runtime_error("PointCloud2 dimensions overflow size_t");
  }
  const auto expected_row_step =
      static_cast<std::size_t>(cloud.point_step) * cloud.width;
  if (cloud.row_step != expected_row_step ||
      cloud.data.size() != point_count * sizeof(SdkPoint)) {
    throw std::runtime_error(
        "PointCloud2 storage size does not match perception-ws Luminar output");
  }
  return *timestamp;
}

double read_relative_time(const sensor_msgs::msg::PointCloud2 &cloud,
                          const PointField &timestamp, std::size_t index) {
  double seconds = 0.0;
  const auto byte_offset =
      index * static_cast<std::size_t>(cloud.point_step) + timestamp.offset;
  std::memcpy(&seconds, cloud.data.data() + byte_offset, sizeof(seconds));
  return seconds;
}

} // namespace

PerceptionWsLuminarResult
PerceptionWsLuminarAdapter::adapt(const sensor_msgs::msg::PointCloud2 &cloud,
                                  std::uint16_t source_sensor_id) const {
  const auto &timestamp = validate_perception_ws_schema(cloud);

  const auto input_points = static_cast<std::size_t>(cloud.width) *
                            static_cast<std::size_t>(cloud.height);
  // Reuse the same SDK container/layout and zero-copy-compatible raw-buffer
  // contract that perception-ws's PointCloudCodec uses. Calling the full
  // decode() helper would reject perception-ws's intentional timestamp
  // metadata rewrite; restoring that metadata on a temporary ROS message
  // would copy every multi-megabyte cloud.
  SdkCloud sdk_cloud(input_points);
  sdk_cloud.deserializeFromBuffer(cloud.data.data(), cloud.data.size());

  PerceptionWsLuminarResult result;
  result.stats.input_points = input_points;
  result.points.reserve(input_points);
  std::vector<std::vector<double>> elevations_by_ring;
  result.stats.minimum_relative_time_s =
      std::numeric_limits<double>::infinity();
  result.stats.maximum_relative_time_s =
      -std::numeric_limits<double>::infinity();

  for (std::size_t index = 0U; index < sdk_cloud.size(); ++index) {
    const auto &input = sdk_cloud.data()[index];
    const auto x = static_cast<double>(input.common_data.x.inMeters());
    const auto y = static_cast<double>(input.common_data.y.inMeters());
    const auto z = static_cast<double>(input.common_data.z.inMeters());
    const auto intensity = static_cast<double>(input.common_data.reflectance);
    const auto range = static_cast<double>(input.polar_data.depth.inMeters());
    const auto azimuth =
        static_cast<double>(input.polar_data.azimuth.inRadians());
    const auto elevation =
        static_cast<double>(input.polar_data.elevation.inRadians());
    const auto relative_time_s = read_relative_time(cloud, timestamp, index);

    // The physical scan interval is defined by emitted decoder records, not
    // by whichever returns survive scene-dependent depth/authenticity
    // filtering. A finite timestamp remains usable even when the associated
    // return is a no-return placeholder or has malformed geometry.
    if (std::isfinite(relative_time_s)) {
      if (!result.minimum_emitted_ray_relative_time_s.has_value()) {
        result.minimum_emitted_ray_relative_time_s = relative_time_s;
        result.maximum_emitted_ray_relative_time_s = relative_time_s;
      } else {
        *result.minimum_emitted_ray_relative_time_s =
            std::min(*result.minimum_emitted_ray_relative_time_s,
                     relative_time_s);
        *result.maximum_emitted_ray_relative_time_s =
            std::max(*result.maximum_emitted_ray_relative_time_s,
                     relative_time_s);
      }
    }

    // Explicit depth-zero records still describe a real emitted ray.  Retain
    // their finite line/elevation metadata for stable MEMS layer ordering,
    // while continuing to exclude them from the point cloud below.
    if (std::isfinite(elevation)) {
      const auto ring = static_cast<std::size_t>(input.lidar_data.line_index);
      if (elevations_by_ring.size() <= ring) {
        elevations_by_ring.resize(ring + 1U);
      }
      elevations_by_ring[ring].push_back(elevation);
    }

    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        !std::isfinite(intensity) || !std::isfinite(range) ||
        !std::isfinite(azimuth) || !std::isfinite(elevation) ||
        !std::isfinite(relative_time_s)) {
      ++result.stats.non_finite_points;
      continue;
    }
    // XYZ is already finite.  A Euclidean norm is non-positive exactly when
    // every component is zero, so avoid two square roots on every decoded
    // return while preserving the zero-return contract.
    if (range <= 0.0 || (x == 0.0 && y == 0.0 && z == 0.0)) {
      ++result.stats.zero_or_negative_depth_points;
      continue;
    }
    // This is the Luminar SDK's sensor-authenticity probability in the
    // already-decoded input domain, not the paper's B classifier.  Apply it
    // only to otherwise finite, positive-depth returns so the accounting
    // categories remain mutually exclusive.  Their emitted-ray elevation was
    // intentionally retained above for MEMS layer ordering.
    if (input.lidar_data.existence_probability_percent <
        minimum_existence_probability_percent_) {
      ++result.stats.rejected_existence_probability_points;
      continue;
    }

    PointXYZIR output;
    output.x = x;
    output.y = y;
    output.z = z;
    output.range = range;
    output.azimuth = azimuth;
    output.elevation = elevation;
    output.intensity = intensity;
    output.relative_time_s = relative_time_s;
    output.ring = input.lidar_data.line_index;
    output.sensor_id = source_sensor_id;
    output.input_index = index;
    result.points.push_back(output);

    result.stats.maximum_ring =
        std::max(result.stats.maximum_ring, output.ring);
    result.stats.minimum_relative_time_s =
        std::min(result.stats.minimum_relative_time_s, relative_time_s);
    result.stats.maximum_relative_time_s =
        std::max(result.stats.maximum_relative_time_s, relative_time_s);
  }

  result.stats.valid_points = result.points.size();
  result.layer_median_elevation_rad.assign(
      elevations_by_ring.size(), std::numeric_limits<double>::quiet_NaN());
  for (std::size_t ring = 0U; ring < elevations_by_ring.size(); ++ring) {
    auto &elevations = elevations_by_ring[ring];
    if (elevations.empty()) {
      continue;
    }
    const std::size_t middle = elevations.size() / 2U;
    std::nth_element(elevations.begin(), elevations.begin() + middle,
                     elevations.end());
    double median = elevations[middle];
    if (elevations.size() % 2U == 0U) {
      median = 0.5 * (median + *std::max_element(elevations.begin(),
                                                 elevations.begin() + middle));
    }
    result.layer_median_elevation_rad[ring] = median;
  }
  if (result.points.empty()) {
    result.stats.minimum_relative_time_s = 0.0;
    result.stats.maximum_relative_time_s = 0.0;
  }
  return result;
}

} // namespace lidar_detection
