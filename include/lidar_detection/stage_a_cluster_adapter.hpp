#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <sensor_msgs/msg/point_cloud2.hpp>

#include "lidar_detection/vehicle_pose_estimator.hpp"

namespace lidar_detection {

struct StageAClusterAdapterStats {
  std::size_t input_points{0U};
  std::size_t ignored_negative_labels{0U};
  std::size_t cluster_points{0U};
  std::size_t clusters{0U};
};

struct StageAClusterAdapterResult {
  std::string frame_id;
  std::vector<ClusterObservation> clusters;
  StageAClusterAdapterStats stats;
};

/// Parse the exact PointCloud2 boundary published by this package's accepted
/// Stage A. This is an adapter for an already-decoded/segmented ROS message;
/// it is intentionally not a LiDAR or PCAP decoder. The compact schema is
/// x/y/z FLOAT32, label INT32, and relative_time_s FLOAT32 with a 20-byte
/// point_step.
class StageAClusterAdapter {
public:
  StageAClusterAdapterResult
  adapt(const sensor_msgs::msg::PointCloud2 &cloud) const;
};

} // namespace lidar_detection
