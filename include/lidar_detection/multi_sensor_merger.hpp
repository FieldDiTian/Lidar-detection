#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "lidar_detection/segmentation_types.hpp"

namespace lidar_detection {

enum class AzimuthSeamSide : std::uint8_t {
  kMinimum = 0U,
  kMaximum = 1U,
};

struct RigidTransform3d {
  std::array<double, 9U> rotation{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  std::array<double, 3U> translation{0.0, 0.0, 0.0};

  static RigidTransform3d from_xyz_rpy(double x, double y, double z,
                                       double roll, double pitch, double yaw);

  [[nodiscard]] std::array<double, 3U> apply(double x, double y,
                                             double z) const;
};

struct SensorSegmentation {
  std::uint16_t sensor_id{0U};
  double min_azimuth_rad{-1.1};
  double max_azimuth_rad{1.1};
  RigidTransform3d transform_to_output;
  std::vector<PointXYZIR> points;
  SegmentationResult segmentation;
};

struct SeamDefinition {
  std::uint16_t first_sensor_id{0U};
  AzimuthSeamSide first_side{AzimuthSeamSide::kMaximum};
  std::uint16_t second_sensor_id{1U};
  AzimuthSeamSide second_side{AzimuthSeamSide::kMinimum};
};

struct MultiSensorMergeConfig {
  double maximum_point_distance_m{1.8};
  double seam_band_rad{0.2617993877991494}; // 15 degrees
  std::vector<SeamDefinition> seams;
};

struct MergedPoint {
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double intensity{0.0};
  double azimuth{0.0};
  double elevation{0.0};
  double range{0.0};
  double relative_time_s{0.0};
  std::uint16_t ring{0U};
  std::uint16_t sensor_id{0U};
  std::size_t source_index{0U};
  InputPointClass point_class{InputPointClass::kInvalid};
  std::int32_t label{kInvalidLabel};
};

struct MergedCluster {
  std::int32_t label{kInvalidLabel};
  std::vector<std::size_t> point_offsets;
  std::uint64_t sensor_mask{0U};
  std::array<double, 3U> minimum{0.0, 0.0, 0.0};
  std::array<double, 3U> maximum{0.0, 0.0, 0.0};
};

struct MultiSensorMergeStats {
  std::size_t input_sensors{0U};
  std::size_t input_clusters{0U};
  std::size_t valid_input_points{0U};
  std::size_t retained_points{0U};
  std::size_t seam_candidate_points{0U};
  std::size_t seam_distance_matches{0U};
  std::size_t cluster_unions{0U};
  std::size_t output_clusters{0U};
};

struct MultiSensorMergeResult {
  std::vector<MergedPoint> points;
  std::vector<MergedCluster> clusters;
  MultiSensorMergeStats stats;
};

class MultiSensorMerger {
public:
  explicit MultiSensorMerger(MultiSensorMergeConfig config);

  /// `retain_visualization_data=false` emits only labelled points and omits
  /// per-cluster geometry. The label remap, seam unions, point order and
  /// `stats.output_clusters` remain identical for the Stage B input cloud.
  [[nodiscard]] MultiSensorMergeResult
  merge(const std::vector<SensorSegmentation> &sensors,
        bool retain_visualization_data = true) const;

private:
  MultiSensorMergeConfig config_;
};

} // namespace lidar_detection
