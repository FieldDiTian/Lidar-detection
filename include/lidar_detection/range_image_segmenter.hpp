#pragma once

#include <vector>

#include "lidar_detection/segmentation_types.hpp"

namespace lidar_detection {

class RangeImageSegmenter {
public:
  explicit RangeImageSegmenter(
      RangeImageSegmentationConfig config = RangeImageSegmentationConfig{});

  [[nodiscard]] const RangeImageSegmentationConfig &config() const noexcept;

  [[nodiscard]] SegmentationResult
  segment(const std::vector<PointXYZIR> &points,
          const std::vector<double> &layer_median_elevation_rad = {}) const;

private:
  RangeImageSegmentationConfig config_;
};

} // namespace lidar_detection
