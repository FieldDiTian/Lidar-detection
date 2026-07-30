#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <sensor_msgs/msg/point_cloud2.hpp>

#include "lidar_detection/segmentation_types.hpp"

namespace lidar_detection {

/// Accounting produced while adapting the exact PointCloud2 schema emitted by
/// perception-ws/src/pcap's Luminar Iris decoder.
struct PerceptionWsLuminarStats {
  std::size_t input_points{0U};
  std::size_t valid_points{0U};
  std::size_t zero_or_negative_depth_points{0U};
  std::size_t non_finite_points{0U};
  std::size_t rejected_existence_probability_points{0U};
  std::uint32_t maximum_ring{0U};
  double minimum_relative_time_s{0.0};
  double maximum_relative_time_s{0.0};
};

struct PerceptionWsLuminarResult {
  std::vector<PointXYZIR> points;
  /// Finite acquisition-time bounds across every emitted decoder record,
  /// including explicit no-return rays and returns later rejected by the
  /// existence-probability filter. These bounds make a scan reference
  /// independent of scene content and filtering.
  std::optional<double> minimum_emitted_ray_relative_time_s;
  std::optional<double> maximum_emitted_ray_relative_time_s;
  /// Median elevation per decoded line_index, using every emitted scan ray.
  ///
  /// perception-ws preserves polar metadata on explicit depth-zero no-return
  /// records.  Those records must influence MEMS layer ordering even though
  /// they never enter the segmented/output point cloud.  Missing ring entries
  /// are NaN.
  std::vector<double> layer_median_elevation_rad;
  PerceptionWsLuminarStats stats;
};

/// Thin consumer adapter for the already-decoded Laguna Luminar clouds.
///
/// Point layout/registration and raw-buffer storage reuse the Luminar SDK
/// vendored and exercised by the sibling perception-ws repository. This class
/// only:
///   * validates perception-ws's exact post-decode schema;
///   * interprets its documented FLOAT64 relative timestamp rewrite; and
///   * filters explicit no-return placeholders before the paper algorithm; and
///   * optionally filters returns using the sensor SDK's own existence
///     probability metadata.
///
/// The existence-probability threshold is an input-domain sensor authenticity
/// filter. It is not the paper's B classifier.
class PerceptionWsLuminarAdapter {
public:
  /// `minimum_existence_probability_percent` is the inclusive minimum in the
  /// SDK's raw uint8 domain (0..255), not a floating-point percentage.
  /// The default of zero preserves the pre-filter behavior.
  explicit PerceptionWsLuminarAdapter(
      std::uint8_t minimum_existence_probability_percent = 0U) noexcept
      : minimum_existence_probability_percent_(
            minimum_existence_probability_percent) {}

  [[nodiscard]] std::uint8_t
  minimum_existence_probability_percent() const noexcept {
    return minimum_existence_probability_percent_;
  }

  [[nodiscard]] PerceptionWsLuminarResult
  adapt(const sensor_msgs::msg::PointCloud2 &cloud,
        std::uint16_t source_sensor_id) const;

private:
  std::uint8_t minimum_existence_probability_percent_{0U};
};

} // namespace lidar_detection
