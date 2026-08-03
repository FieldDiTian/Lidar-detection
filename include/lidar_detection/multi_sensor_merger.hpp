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

struct VerticalGroundCleanupConfig {
  // Disabled by default so generic/paper-aligned configurations retain their
  // existing Stage A semantics.
  bool enabled{false};
  double minimum_vertical_span_m{0.05};
  // Signed height in the merger output frame. A geometrically flat cluster
  // below this value is low road leakage. Elevated thin clusters instead use
  // the post-merge point-support threshold below.
  double maximum_ground_height_m{0.40};
  // Elevated thin clusters need this many measured returns to remain
  // non-ground. The generic default of one preserves the original height-only
  // cleanup behavior; dataset-specific configurations may require stronger
  // support to reject isolated elevated speckle.
  std::size_t minimum_elevated_cluster_points{1U};
};

struct MultiSensorMergeConfig {
  double maximum_point_distance_m{1.8};
  double seam_band_rad{0.2617993877991494}; // 15 degrees
  std::vector<SeamDefinition> seams;
  VerticalGroundCleanupConfig vertical_ground_cleanup;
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
  std::size_t recovered_input_points{0U};
  std::size_t vertical_ground_cleanup_retained_recovered_points{0U};
  std::size_t vertical_ground_cleanup_reclassified_recovered_points{0U};
  std::size_t seam_candidate_points{0U};
  std::size_t seam_distance_matches{0U};
  std::size_t cluster_unions{0U};
  std::size_t vertical_ground_cleanup_candidate_clusters{0U};
  std::size_t vertical_ground_cleanup_reclassified_clusters{0U};
  std::size_t vertical_ground_cleanup_reclassified_points{0U};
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
  /// per-cluster geometry. Post-merge ground cleanup, the non-ground label
  /// remap, seam unions, non-ground point order and `stats.output_clusters`
  /// remain identical for the Stage B input cloud. In full mode, points
  /// reclassified by the cleanup remain available as ground visualization
  /// points; compact mode omits them like every other ground point.
  [[nodiscard]] MultiSensorMergeResult
  merge(const std::vector<SensorSegmentation> &sensors,
        bool retain_visualization_data = true) const;

  [[nodiscard]] const MultiSensorMergeConfig &config() const noexcept {
    return config_;
  }

private:
  MultiSensorMergeConfig config_;
};

} // namespace lidar_detection
