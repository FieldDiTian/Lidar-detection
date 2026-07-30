#pragma once

#include <cstdint>
#include <vector>

#include <sensor_msgs/msg/point_cloud2.hpp>

#include "lidar_detection/cvtr_tracker.hpp"
#include "lidar_detection/stable_ui_target_selector.hpp"

namespace lidar_detection {

/// Fail-closed boundary between the accepted Stage B detection wire format and
/// the paper-aligned Stage C position-only measurement model.
///
/// Stage B intentionally publishes a base_link-framed PointCloud2 containing
/// both base-frame pose fields and map-frame pose fields. Stage C consumes only
/// map_x/map_y. In particular, map_yaw (body heading) and cluster_label (a
/// per-frame segmentation label) are never interpreted as tracker measurements
/// or persistent identities.
class VehicleDetectionMeasurementAdapter {
public:
  /// Return the original ROS header stamp without first passing through a
  /// floating-point representation.
  [[nodiscard]] static std::int64_t
  stamp_nanoseconds(const sensor_msgs::msg::PointCloud2 &cloud);

  /// Convenience conversion for CvtrTracker's seconds-based time interface.
  [[nodiscard]] static double
  stamp_seconds(const sensor_msgs::msg::PointCloud2 &cloud);

  /// Validate the exact Stage B PointCloud2 contract and convert every point
  /// into one [map_x, map_y] measurement. source_index is the zero-based point
  /// index in the input message.
  [[nodiscard]] std::vector<CvtrMeasurement>
  adapt(const sensor_msgs::msg::PointCloud2 &cloud) const;

  /// Parse display-only relative position and body geometry from the same
  /// fail-closed Stage B cloud. This metadata must never enter CvtrTracker's
  /// position-only measurement or association model.
  [[nodiscard]] std::vector<StableUiTargetDetectionMetadata>
  adapt_ui_metadata(const sensor_msgs::msg::PointCloud2 &cloud) const;
};

} // namespace lidar_detection
