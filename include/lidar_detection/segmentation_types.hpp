#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace lidar_detection {

inline constexpr std::int32_t kInvalidLabel = -2;
inline constexpr std::int32_t kGroundLabel = -1;
inline constexpr std::size_t kNoInputOffset =
    std::numeric_limits<std::size_t>::max();

/// A decoded LiDAR return in the sensor frame.
///
/// `range`, `azimuth`, and `elevation` are expected in metres and radians.
/// When one of them is not finite, the segmenter derives it from x/y/z.
/// `input_index` is carried into the output clusters unchanged; labels_by_input
/// is deliberately indexed by the point's offset in the input vector so sparse
/// or repeated input_index values cannot make the output unbounded.
struct PointXYZIR {
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double range{std::numeric_limits<double>::quiet_NaN()};
  double azimuth{std::numeric_limits<double>::quiet_NaN()};
  double elevation{std::numeric_limits<double>::quiet_NaN()};
  double intensity{0.0};
  double relative_time_s{0.0};
  std::uint32_t ring{0U};
  std::uint16_t sensor_id{0U};
  std::size_t input_index{0U};
};

struct RangeImageSegmentationConfig {
  /// Upper bound accepted for ring + 1. The actual row count is inferred.
  std::size_t max_rows{64U};
  std::size_t columns{857U};
  double min_azimuth_rad{-1.0471975511965976}; // -60 degrees
  double max_azimuth_rad{1.0471975511965976};  // +60 degrees

  /// Odd Savitzky-Golay window; a quadratic fit is used when possible.
  std::size_t savitzky_golay_window{5U};
  double ground_slope_threshold_rad{0.3490658503988659}; // 20 degrees
  /// Do not estimate the direction in Equation (1) from two observed returns
  /// whose connecting vector is shorter than this spatial baseline. Mean-
  /// filled cells retain the paper path. Zero preserves the equation exactly;
  /// a positive value must be justified by the sensor's range precision and
  /// disclosed as an input adaptation.
  double minimum_ground_pair_distance_m{0.0};
  double segment_beta_threshold_rad{0.04363323129985824}; // 2.5 degrees

  /// Odd horizontal window width centered on the candidate NGRIR cell. A
  /// width of 9 tests symmetric endpoint pairs one through four columns away:
  /// the endpoints are at most eight columns apart, with seven interior cells.
  std::size_t ngrir_window{9U};
  double ngrir_max_range_difference_m{5.0};

  /// Laguna adapter for mapping a repaired *observed* NGRIR cell back to its
  /// original measured return. The paper's repaired range remains a
  /// synthetic BFS aid; recovery is allowed only when the original range is
  /// close to that repair and the original XYZ is locally supported by an
  /// original-non-ground representative in the same final BFS component.
  /// Disabled by default so the generic/paper baseline is unchanged.
  struct NgrirObservedRecoveryConfig {
    bool enabled{false};
    double max_range_delta_m{2.0};
    double max_same_label_3d_distance_m{0.5};
  } ngrir_observed_recovery;

  /// Set for a 360-degree scan whose first and last columns are neighbors.
  bool wrap_azimuth{false};

  /// Dense intermediate images and per-cluster member lists are useful for
  /// unit/offline audits but are not required by the online merger. Disable
  /// them in the replay node to avoid copying large nested containers and nine
  /// full range images per synchronized three-LiDAR set.
  bool collect_debug_images{true};
};

enum class InputPointClass : std::uint8_t {
  kInvalid = 0U,
  kGround = 1U,
  kNonGround = 2U,
  /// Original measured return recovered from an observed NGRIR-repaired cell
  /// by the optional same-final-BFS-label spatial-support policy. Its XYZ and
  /// range are measured values; the repaired cell remains only a BFS aid.
  kNgrirRecovered = 3U,
};

struct PixelCoordinate {
  std::size_t row{0U};
  std::size_t column{0U};
};

struct SegmentationCluster {
  std::int32_t label{kInvalidLabel};

  /// Offsets into the vector passed to RangeImageSegmenter::segment().
  /// Only the highest-intensity representative of each range-image pixel can
  /// be retained. Other valid returns in that pixel stay explicitly invalid
  /// and are accounted by SegmentationStats::discarded_collision_input_points.
  /// Member vectors stay empty when collect_debug_images is false; downstream
  /// production code uses labels_by_input/classes_by_input instead.
  std::vector<std::size_t> input_offsets;

  /// PointXYZIR::input_index values in the same order as input_offsets.
  std::vector<std::size_t> input_indices;

  /// Traversed range-image pixels, including synthetic NGRIR bridge pixels.
  std::vector<PixelCoordinate> pixels;
};

struct SegmentationStats {
  std::size_t input_points{0U};
  std::size_t valid_points{0U};
  std::size_t rejected_non_finite_xyz{0U};
  std::size_t rejected_invalid_range{0U};
  std::size_t rejected_ring{0U};
  std::size_t rejected_azimuth{0U};

  std::size_t populated_pixels{0U};
  std::size_t empty_pixels{0U};
  std::size_t pixel_collisions{0U};
  std::size_t intensity_replacements{0U};
  std::size_t column_hole_fills{0U};

  std::size_t raw_slope_samples{0U};
  std::size_t observed_ground_pairs_below_minimum_distance{0U};
  /// Observed, non-bottom pixels whose SG neighborhood lost every raw slope
  /// sample and contained at least one pair rejected by the distance guard.
  /// A non-zero value means the adapter removed all local Equation (1)
  /// support and must fail dataset acceptance rather than silently suppressing
  /// points as ground.
  std::size_t ground_guard_zero_support_observed_pixels{0U};
  std::size_t smoothed_slope_samples{0U};
  std::size_t ground_pixels{0U};
  std::size_t non_ground_pixels{0U};

  std::size_t ngrir_bridge_pairs{0U};
  std::size_t ngrir_filled_pixels{0U};
  /// Observed cells whose range was replaced by an NGRIR synthetic repair.
  std::size_t ngrir_repaired_observed_pixels{0U};
  std::size_t ngrir_observed_recovery_range_rejected_pixels{0U};
  std::size_t ngrir_observed_recovery_no_same_label_support_pixels{0U};
  std::size_t ngrir_observed_recovery_distance_rejected_pixels{0U};
  /// Observed repaired returns actually mapped back to original XYZ/range.
  std::size_t ngrir_recovered_observed_pixels{0U};
  std::size_t ngrir_observed_recovery_hash_voxels{0U};
  std::size_t ngrir_observed_recovery_exact_distance_checks{0U};

  std::size_t clusters{0U};
  std::size_t clustered_pixels{0U};
  std::size_t clustered_input_points{0U};
  std::size_t ground_input_points{0U};
  /// Valid inputs discarded because another return was the final
  /// highest-intensity representative of the same range-image pixel.
  std::size_t discarded_collision_input_points{0U};
  std::size_t invalid_input_points{0U};
};

/// Dense, row-major diagnostic images. They expose the exact intermediate
/// values used by the algorithm and make dataset-level validation auditable.
struct SegmentationDebugImages {
  std::size_t rows{0U};
  std::size_t columns{0U};

  /// Original winning return per pixel. Synthetic cells use kNoInputOffset.
  std::vector<std::size_t> representative_input_offsets;
  std::vector<double> range_m;
  std::vector<double> elevation_rad;

  /// Stored at the upper endpoint row of each vertical pair. The final row and
  /// unsupported samples are NaN.
  std::vector<double> raw_slope_rad;
  std::vector<double> smoothed_slope_rad;

  std::vector<std::uint8_t> observed;
  /// Pre-NGRIR slope-threshold mask (`Cell::original_non_ground`). Consult
  /// classes_by_input for the final class, including kNgrirRecovered.
  std::vector<std::uint8_t> non_ground;
  std::vector<std::uint8_t> ngrir_repaired;
  std::vector<std::int32_t> pixel_labels;
};

struct SegmentationResult {
  std::size_t rows{0U};
  std::size_t columns{0U};

  /// One entry per point supplied to segment(), in the same order.
  /// Values are kInvalidLabel, kGroundLabel, or a non-negative cluster label.
  std::vector<std::int32_t> labels_by_input;
  std::vector<InputPointClass> classes_by_input;
  std::vector<SegmentationCluster> clusters;
  SegmentationStats stats;
  SegmentationDebugImages debug;
};

} // namespace lidar_detection
