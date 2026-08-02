#include "lidar_detection/range_image_segmenter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lidar_detection {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kGeometryEpsilon = 1.0e-12;

bool finite(double value) { return std::isfinite(value); }

double intensityForComparison(double intensity) {
  return finite(intensity) ? intensity
                           : -std::numeric_limits<double>::infinity();
}

double clampSlope(double value) { return std::clamp(value, 0.0, kPi / 2.0); }

struct ResolvedPoint {
  bool valid{false};
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double range{0.0};
  double azimuth{0.0};
  double elevation{0.0};
  std::size_t row{0U};
  std::size_t column{0U};
};

struct Cell {
  bool observed{false};
  bool column_supported{false};
  bool original_non_ground{false};
  bool ngrir_repaired{false};
  bool ngrir_recovered_original{false};
  bool traversable{false};
  bool ground_pair_below_minimum_distance{false};

  std::size_t representative_input_offset{kNoInputOffset};
  double x{std::numeric_limits<double>::quiet_NaN()};
  double y{std::numeric_limits<double>::quiet_NaN()};
  double z{std::numeric_limits<double>::quiet_NaN()};
  double range{std::numeric_limits<double>::quiet_NaN()};
  double azimuth{std::numeric_limits<double>::quiet_NaN()};
  double elevation{std::numeric_limits<double>::quiet_NaN()};
  double raw_slope{std::numeric_limits<double>::quiet_NaN()};
  double smoothed_slope{std::numeric_limits<double>::quiet_NaN()};
  std::int32_t label{kInvalidLabel};
};

struct RecoveryGridKey {
  std::int32_t label{kInvalidLabel};
  std::int64_t x{0};
  std::int64_t y{0};
  std::int64_t z{0};

  bool operator==(const RecoveryGridKey &other) const noexcept {
    return label == other.label && x == other.x && y == other.y && z == other.z;
  }
};

struct RecoveryGridKeyHash {
  std::size_t operator()(const RecoveryGridKey &key) const noexcept {
    const auto hash_label = std::hash<std::int32_t>{}(key.label);
    const auto hash_x = std::hash<std::int64_t>{}(key.x);
    const auto hash_y = std::hash<std::int64_t>{}(key.y);
    const auto hash_z = std::hash<std::int64_t>{}(key.z);
    return hash_label ^ (hash_x << 1U) ^ (hash_y << 3U) ^ (hash_z << 7U);
  }
};

std::int64_t recoveryGridCoordinate(double coordinate, double cell_size) {
  const long double scaled = std::floor(static_cast<long double>(coordinate) /
                                        static_cast<long double>(cell_size));
  // Reserve one cell at both integer limits because queries visit +/-1
  // neighboring voxels.
  if (scaled < static_cast<long double>(
                   std::numeric_limits<std::int64_t>::min() + 1) ||
      scaled > static_cast<long double>(
                   std::numeric_limits<std::int64_t>::max() - 1)) {
    throw std::runtime_error(
        "NGRIR recovery coordinate exceeds spatial-hash range");
  }
  return static_cast<std::int64_t>(scaled);
}

RecoveryGridKey recoveryGridKey(std::int32_t label, const PointXYZIR &point,
                                double cell_size) {
  return RecoveryGridKey{label, recoveryGridCoordinate(point.x, cell_size),
                         recoveryGridCoordinate(point.y, cell_size),
                         recoveryGridCoordinate(point.z, cell_size)};
}

std::size_t flatIndex(std::size_t row, std::size_t column,
                      std::size_t columns) {
  return row * columns + column;
}

double columnAzimuth(std::size_t column,
                     const RangeImageSegmentationConfig &config) {
  const double resolution = (config.max_azimuth_rad - config.min_azimuth_rad) /
                            static_cast<double>(config.columns);
  return config.min_azimuth_rad +
         (static_cast<double>(column) + 0.5) * resolution;
}

void validateConfig(const RangeImageSegmentationConfig &config) {
  if (config.max_rows == 0U) {
    throw std::invalid_argument("max_rows must be greater than zero");
  }
  if (config.columns == 0U) {
    throw std::invalid_argument("columns must be greater than zero");
  }
  if (!finite(config.min_azimuth_rad) || !finite(config.max_azimuth_rad) ||
      config.max_azimuth_rad <= config.min_azimuth_rad) {
    throw std::invalid_argument(
        "azimuth bounds must be finite and strictly increasing");
  }
  if (config.savitzky_golay_window == 0U ||
      config.savitzky_golay_window % 2U == 0U) {
    throw std::invalid_argument(
        "savitzky_golay_window must be a non-zero odd number");
  }
  if (!finite(config.ground_slope_threshold_rad) ||
      config.ground_slope_threshold_rad < 0.0 ||
      config.ground_slope_threshold_rad > kPi / 2.0) {
    throw std::invalid_argument(
        "ground_slope_threshold_rad must be in [0, pi/2]");
  }
  if (!finite(config.minimum_ground_pair_distance_m) ||
      config.minimum_ground_pair_distance_m < 0.0) {
    throw std::invalid_argument(
        "minimum_ground_pair_distance_m must be finite and non-negative");
  }
  if (!finite(config.segment_beta_threshold_rad) ||
      config.segment_beta_threshold_rad < 0.0 ||
      config.segment_beta_threshold_rad >= kPi) {
    throw std::invalid_argument(
        "segment_beta_threshold_rad must be in [0, pi)");
  }
  if (config.ngrir_window == 0U || config.ngrir_window % 2U == 0U) {
    throw std::invalid_argument("ngrir_window must be a non-zero odd number");
  }
  if (!finite(config.ngrir_max_range_difference_m) ||
      config.ngrir_max_range_difference_m <= 0.0) {
    throw std::invalid_argument(
        "ngrir_max_range_difference_m must be finite and positive");
  }
  if (!finite(config.ngrir_observed_recovery.max_range_delta_m) ||
      config.ngrir_observed_recovery.max_range_delta_m < 0.0) {
    throw std::invalid_argument(
        "ngrir_observed_recovery.max_range_delta_m must be finite and "
        "non-negative");
  }
  if (!finite(config.ngrir_observed_recovery.max_same_label_3d_distance_m) ||
      config.ngrir_observed_recovery.max_same_label_3d_distance_m <= 0.0) {
    throw std::invalid_argument(
        "ngrir_observed_recovery.max_same_label_3d_distance_m must be finite "
        "and positive");
  }
}

/// Evaluate a local least-squares polynomial at x=0. With five symmetric
/// samples and degree two this is the standard [-3, 12, 17, 12, -3] / 35
/// Savitzky-Golay smoother. Missing samples and image borders are handled by
/// reducing the polynomial degree instead of inventing angle measurements.
double localSavitzkyGolay(const std::vector<Cell> &cells,
                          std::size_t target_row, std::size_t column,
                          std::size_t rows, std::size_t columns,
                          std::size_t window) {
  if (rows < 2U) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const std::size_t angle_rows = rows - 1U;
  const std::size_t half_window = window / 2U;

  // Laguna uses the paper's five-sample quadratic SG window.  The generic
  // least-squares solver below is still required at image borders and across
  // missing slope samples, but a complete interior window has the fixed
  // closed-form coefficients [-3, 12, 17, 12, -3] / 35.
  if (window == 5U && target_row >= 2U &&
      target_row + 2U < angle_rows) {
    const double minus_two =
        cells[flatIndex(target_row - 2U, column, columns)].raw_slope;
    const double minus_one =
        cells[flatIndex(target_row - 1U, column, columns)].raw_slope;
    const double center =
        cells[flatIndex(target_row, column, columns)].raw_slope;
    const double plus_one =
        cells[flatIndex(target_row + 1U, column, columns)].raw_slope;
    const double plus_two =
        cells[flatIndex(target_row + 2U, column, columns)].raw_slope;
    if (finite(minus_two) && finite(minus_one) && finite(center) &&
        finite(plus_one) && finite(plus_two)) {
      return clampSlope((-3.0 * minus_two + 12.0 * minus_one +
                         17.0 * center + 12.0 * plus_one -
                         3.0 * plus_two) /
                        35.0);
    }
  }

  const std::size_t begin =
      target_row > half_window ? target_row - half_window : 0U;
  const std::size_t end = std::min(angle_rows - 1U, target_row + half_window);

  std::size_t sample_count = 0U;
  double s0 = 0.0;
  double s1 = 0.0;
  double s2 = 0.0;
  double s3 = 0.0;
  double s4 = 0.0;
  double b0 = 0.0;
  double b1 = 0.0;
  double b2 = 0.0;
  for (std::size_t row = begin; row <= end; ++row) {
    const double value = cells[flatIndex(row, column, columns)].raw_slope;
    if (finite(value)) {
      const double x =
          static_cast<double>(row) - static_cast<double>(target_row);
      const double x2 = x * x;
      ++sample_count;
      s0 += 1.0;
      s1 += x;
      s2 += x2;
      s3 += x2 * x;
      s4 += x2 * x2;
      b0 += value;
      b1 += x * value;
      b2 += x2 * value;
    }
  }

  if (sample_count == 0U) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (sample_count == 1U) {
    return clampSlope(b0);
  }

  if (sample_count == 2U) {
    const double determinant = s0 * s2 - s1 * s1;
    if (std::abs(determinant) <= kGeometryEpsilon) {
      return clampSlope(b0 / s0);
    }
    const double intercept = (b0 * s2 - b1 * s1) / determinant;
    return clampSlope(intercept);
  }

  std::array<std::array<double, 4>, 3> augmented{{
      {{s0, s1, s2, b0}},
      {{s1, s2, s3, b1}},
      {{s2, s3, s4, b2}},
  }};

  for (std::size_t pivot = 0U; pivot < 3U; ++pivot) {
    std::size_t best = pivot;
    for (std::size_t row = pivot + 1U; row < 3U; ++row) {
      if (std::abs(augmented[row][pivot]) > std::abs(augmented[best][pivot])) {
        best = row;
      }
    }
    if (std::abs(augmented[best][pivot]) <= kGeometryEpsilon) {
      return clampSlope(b0 / s0);
    }
    if (best != pivot) {
      std::swap(augmented[best], augmented[pivot]);
    }

    const double divisor = augmented[pivot][pivot];
    for (std::size_t column_index = pivot; column_index < 4U; ++column_index) {
      augmented[pivot][column_index] /= divisor;
    }
    for (std::size_t row = 0U; row < 3U; ++row) {
      if (row == pivot) {
        continue;
      }
      const double factor = augmented[row][pivot];
      for (std::size_t column_index = pivot; column_index < 4U;
           ++column_index) {
        augmented[row][column_index] -= factor * augmented[pivot][column_index];
      }
    }
  }

  return clampSlope(augmented[0U][3U]);
}

bool localWindowContainsGuardedPair(const std::vector<Cell> &cells,
                                    std::size_t target_row, std::size_t column,
                                    std::size_t rows, std::size_t columns,
                                    std::size_t window) {
  if (rows < 2U) {
    return false;
  }
  const std::size_t angle_rows = rows - 1U;
  const std::size_t half_window = window / 2U;
  const std::size_t begin =
      target_row > half_window ? target_row - half_window : 0U;
  const std::size_t end = std::min(angle_rows - 1U, target_row + half_window);
  for (std::size_t row = begin; row <= end; ++row) {
    if (cells[flatIndex(row, column, columns)]
            .ground_pair_below_minimum_distance) {
      return true;
    }
  }
  return false;
}

bool betaConnects(const Cell &first, const Cell &second,
                  bool horizontal_neighbors, double horizontal_resolution,
                  double horizontal_sin, double horizontal_cos,
                  double threshold) {
  if (!finite(first.range) || !finite(second.range) || first.range <= 0.0 ||
      second.range <= 0.0) {
    return false;
  }

  double alpha = horizontal_neighbors
                     ? horizontal_resolution
                     : std::abs(first.elevation - second.elevation);
  if (!finite(alpha)) {
    return false;
  }
  alpha = std::fmod(alpha, 2.0 * kPi);
  if (alpha > kPi) {
    alpha = 2.0 * kPi - alpha;
  }
  if (alpha <= kGeometryEpsilon) {
    return false;
  }

  // Standard range-image segmentation angle from Bogoslavskyi & Stachniss:
  // d1 is the farther return and d2 the nearer return. Smooth surfaces yield a
  // large beta, while a depth discontinuity yields a small beta.
  const double d1 = std::max(first.range, second.range);
  const double d2 = std::min(first.range, second.range);
  const double sin_alpha =
      horizontal_neighbors ? horizontal_sin : std::sin(alpha);
  const double cos_alpha =
      horizontal_neighbors ? horizontal_cos : std::cos(alpha);
  const double beta =
      std::atan2(d2 * sin_alpha, d1 - d2 * cos_alpha);
  return finite(beta) && beta > threshold;
}

} // namespace

RangeImageSegmenter::RangeImageSegmenter(RangeImageSegmentationConfig config)
    : config_(std::move(config)) {
  validateConfig(config_);
}

const RangeImageSegmentationConfig &
RangeImageSegmenter::config() const noexcept {
  return config_;
}

SegmentationResult RangeImageSegmenter::segment(
    const std::vector<PointXYZIR> &points,
    const std::vector<double> &layer_median_elevation_rad) const {
  if (layer_median_elevation_rad.size() > config_.max_rows) {
    throw std::invalid_argument(
        "layer elevation metadata exceeds configured max_rows");
  }

  SegmentationResult result;
  result.columns = config_.columns;
  result.labels_by_input.assign(points.size(), kInvalidLabel);
  result.classes_by_input.assign(points.size(), InputPointClass::kInvalid);
  result.stats.input_points = points.size();

  const double azimuth_span = config_.max_azimuth_rad - config_.min_azimuth_rad;
  std::vector<double> column_azimuth(config_.columns);
  std::vector<double> column_cos_azimuth(config_.columns);
  std::vector<double> column_sin_azimuth(config_.columns);
  for (std::size_t column = 0U; column < config_.columns; ++column) {
    column_azimuth[column] = columnAzimuth(column, config_);
    column_cos_azimuth[column] = std::cos(column_azimuth[column]);
    column_sin_azimuth[column] = std::sin(column_azimuth[column]);
  }
  std::vector<ResolvedPoint> resolved(points.size());
  std::vector<std::vector<double>> elevations_by_ring(config_.max_rows);

  for (std::size_t offset = 0U; offset < points.size(); ++offset) {
    const PointXYZIR &point = points[offset];
    if (!finite(point.x) || !finite(point.y) || !finite(point.z)) {
      ++result.stats.rejected_non_finite_xyz;
      continue;
    }

    double range = point.range;
    if (!finite(range) || range <= 0.0) {
      range =
          std::sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
    }
    if (!finite(range) || range <= 0.0) {
      ++result.stats.rejected_invalid_range;
      continue;
    }
    if (static_cast<std::size_t>(point.ring) >= config_.max_rows) {
      ++result.stats.rejected_ring;
      continue;
    }

    double azimuth =
        finite(point.azimuth) ? point.azimuth : std::atan2(point.y, point.x);
    if (config_.wrap_azimuth) {
      while (azimuth < config_.min_azimuth_rad) {
        azimuth += 2.0 * kPi;
      }
      while (azimuth >= config_.max_azimuth_rad) {
        azimuth -= 2.0 * kPi;
      }
    }
    if (!finite(azimuth) || azimuth < config_.min_azimuth_rad ||
        azimuth > config_.max_azimuth_rad) {
      ++result.stats.rejected_azimuth;
      continue;
    }

    double elevation = point.elevation;
    if (!finite(elevation)) {
      elevation = std::atan2(point.z, std::hypot(point.x, point.y));
    }
    if (!finite(elevation)) {
      ++result.stats.rejected_invalid_range;
      continue;
    }

    const double normalized =
        (azimuth - config_.min_azimuth_rad) / azimuth_span;
    const std::size_t column =
        std::min(config_.columns - 1U,
                 static_cast<std::size_t>(std::floor(
                     normalized * static_cast<double>(config_.columns))));

    ResolvedPoint &output = resolved[offset];
    output.valid = true;
    output.x = point.x;
    output.y = point.y;
    output.z = point.z;
    output.range = range;
    output.azimuth = azimuth;
    output.elevation = elevation;
    output.row = static_cast<std::size_t>(point.ring);
    output.column = column;
    // perception-ws already provides a robust median for every emitted
    // Luminar layer.  Retain the generic per-point fallback only for layers
    // whose metadata is absent or non-finite.
    if (output.row >= layer_median_elevation_rad.size() ||
        !finite(layer_median_elevation_rad[output.row])) {
      elevations_by_ring[output.row].push_back(elevation);
    }
    ++result.stats.valid_points;
  }

  // Luminar line_index identifies a scan layer but the Laguna decoder data
  // proves that its numeric order is interlaced rather than top-to-bottom.
  // Equation (1) requires spatially adjacent elevation layers and defines the
  // final (bottom) row as ground. Build that row order from the per-frame
  // median elevation while still retaining every point's measured elevation
  // in the Elevation Image.
  std::vector<std::pair<double, std::size_t>> ordered_layers;
  ordered_layers.reserve(config_.max_rows);
  for (std::size_t ring = 0U; ring < config_.max_rows; ++ring) {
    if (ring < layer_median_elevation_rad.size() &&
        finite(layer_median_elevation_rad[ring])) {
      ordered_layers.emplace_back(layer_median_elevation_rad[ring], ring);
      continue;
    }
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
    ordered_layers.emplace_back(median, ring);
  }
  std::sort(ordered_layers.begin(), ordered_layers.end(),
            [](const auto &first, const auto &second) {
              if (first.first != second.first) {
                return first.first > second.first;
              }
              return first.second < second.second;
            });

  const std::size_t rows = ordered_layers.size();
  std::vector<std::size_t> row_by_ring(config_.max_rows, kNoInputOffset);
  for (std::size_t row = 0U; row < ordered_layers.size(); ++row) {
    row_by_ring[ordered_layers[row].second] = row;
  }
  for (ResolvedPoint &point : resolved) {
    if (point.valid) {
      point.row = row_by_ring[point.row];
    }
  }

  result.rows = rows;
  result.stats.invalid_input_points =
      result.stats.input_points - result.stats.valid_points;
  result.debug.rows = rows;
  result.debug.columns = config_.columns;
  if (rows == 0U) {
    return result;
  }

  const std::size_t pixel_count = rows * config_.columns;
  std::vector<Cell> cells(pixel_count);
  std::vector<std::size_t> input_pixel(points.size(), kNoInputOffset);

  for (std::size_t offset = 0U; offset < points.size(); ++offset) {
    if (!resolved[offset].valid) {
      continue;
    }
    const ResolvedPoint &point = resolved[offset];
    const std::size_t pixel =
        flatIndex(point.row, point.column, config_.columns);
    input_pixel[offset] = pixel;
    Cell &cell = cells[pixel];

    if (!cell.observed) {
      cell.observed = true;
      cell.column_supported = true;
      cell.representative_input_offset = offset;
      cell.x = point.x;
      cell.y = point.y;
      cell.z = point.z;
      cell.range = point.range;
      cell.azimuth = point.azimuth;
      cell.elevation = point.elevation;
      ++result.stats.populated_pixels;
      continue;
    }

    ++result.stats.pixel_collisions;
    const std::size_t previous_offset = cell.representative_input_offset;
    if (intensityForComparison(points[offset].intensity) >
        intensityForComparison(points[previous_offset].intensity)) {
      cell.representative_input_offset = offset;
      cell.x = point.x;
      cell.y = point.y;
      cell.z = point.z;
      cell.range = point.range;
      cell.azimuth = point.azimuth;
      cell.elevation = point.elevation;
      ++result.stats.intensity_replacements;
    }
  }
  result.stats.empty_pixels = pixel_count - result.stats.populated_pixels;

  // Fill holes column-wise for slope estimation. The paper specifies a mean
  // filter over non-empty neighbors in the same column, but does not publish
  // its kernel size. Use the minimal deterministic interpretation: every
  // bounded hole takes the arithmetic mean of its nearest observed upper and
  // lower neighbors, while an edge hole copies its only observed neighbor.
  // Reconstruct XYZ from the resulting range/elevation at the column-center
  // azimuth so the synthetic spherical and Cartesian representations agree.
  std::vector<std::size_t> nearest_above(rows, kNoInputOffset);
  std::vector<std::size_t> nearest_below(rows, kNoInputOffset);
  for (std::size_t column = 0U; column < config_.columns; ++column) {
    std::size_t nearest = kNoInputOffset;
    for (std::size_t row = 0U; row < rows; ++row) {
      nearest_above[row] = nearest;
      if (cells[flatIndex(row, column, config_.columns)].observed) {
        nearest = row;
      }
    }
    nearest = kNoInputOffset;
    for (std::size_t row = rows; row-- > 0U;) {
      nearest_below[row] = nearest;
      if (cells[flatIndex(row, column, config_.columns)].observed) {
        nearest = row;
      }
    }

    for (std::size_t row = 0U; row < rows; ++row) {
      Cell &cell = cells[flatIndex(row, column, config_.columns)];
      if (cell.observed) {
        continue;
      }
      const std::size_t upper = nearest_above[row];
      const std::size_t lower = nearest_below[row];
      if (upper == kNoInputOffset && lower == kNoInputOffset) {
        continue;
      }

      if (upper != kNoInputOffset && lower != kNoInputOffset) {
        const Cell &first = cells[flatIndex(upper, column, config_.columns)];
        const Cell &second = cells[flatIndex(lower, column, config_.columns)];
        cell.range = 0.5 * (first.range + second.range);
        cell.elevation = 0.5 * (first.elevation + second.elevation);
      } else {
        const std::size_t source_row = upper != kNoInputOffset ? upper : lower;
        const Cell &source =
            cells[flatIndex(source_row, column, config_.columns)];
        cell.range = source.range;
        cell.elevation = source.elevation;
      }
      cell.azimuth = column_azimuth[column];
      const double cos_elevation = std::cos(cell.elevation);
      cell.x = cell.range * cos_elevation * column_cos_azimuth[column];
      cell.y = cell.range * cos_elevation * column_sin_azimuth[column];
      cell.z = cell.range * std::sin(cell.elevation);
      cell.column_supported = true;
      ++result.stats.column_hole_fills;
    }
  }

  // Equation (1) is interpreted geometrically. The paper's printed atan
  // fraction appears inverted for a slope angle; atan2(|dz|, horizontal)
  // correctly maps horizontal ground to 0 and a wall to pi/2.
  if (rows >= 2U) {
    const double minimum_ground_pair_distance_squared =
        config_.minimum_ground_pair_distance_m *
        config_.minimum_ground_pair_distance_m;
    for (std::size_t column = 0U; column < config_.columns; ++column) {
      for (std::size_t row = 0U; row + 1U < rows; ++row) {
        Cell &first = cells[flatIndex(row, column, config_.columns)];
        const Cell &second =
            cells[flatIndex(row + 1U, column, config_.columns)];
        if (!first.column_supported || !second.column_supported) {
          continue;
        }
        const double dx = first.x - second.x;
        const double dy = first.y - second.y;
        const double dz = first.z - second.z;
        const double horizontal = std::hypot(dx, dy);
        const double pair_distance_squared =
            horizontal * horizontal + dz * dz;
        // Equation (1) estimates the direction of the vector connecting two
        // adjacent-layer returns.  When that vector is shorter than the
        // sensor's spatial precision, its direction is not observable: tiny
        // independent XYZ quantization errors can turn a flat surface into an
        // arbitrary near-vertical slope.  The default threshold is zero, so
        // this guard is an explicit sensor adapter rather than a hidden
        // modification of the paper method.
        // The precision contract applies only to two independent measured
        // returns. Mean-filled cells are deterministic products of the
        // paper's hole-fill step and must continue through Equation (1)
        // unchanged.
        if (first.observed && second.observed &&
            pair_distance_squared <
                minimum_ground_pair_distance_squared) {
          first.ground_pair_below_minimum_distance = true;
          ++result.stats.observed_ground_pairs_below_minimum_distance;
          continue;
        }
        if (horizontal <= kGeometryEpsilon &&
            std::abs(dz) <= kGeometryEpsilon) {
          continue;
        }
        first.raw_slope = std::atan2(std::abs(dz), horizontal);
        ++result.stats.raw_slope_samples;
      }
    }

    for (std::size_t column = 0U; column < config_.columns; ++column) {
      for (std::size_t row = 0U; row + 1U < rows; ++row) {
        Cell &cell = cells[flatIndex(row, column, config_.columns)];
        cell.smoothed_slope =
            localSavitzkyGolay(cells, row, column, rows, config_.columns,
                               config_.savitzky_golay_window);
        if (finite(cell.smoothed_slope)) {
          ++result.stats.smoothed_slope_samples;
        } else if (cell.observed &&
                   localWindowContainsGuardedPair(
                       cells, row, column, rows, config_.columns,
                       config_.savitzky_golay_window)) {
          ++result.stats.ground_guard_zero_support_observed_pixels;
        }
      }
    }
  }

  // A has one fewer row than R. Following the method, the final row stays
  // ground by default.
  for (Cell &cell : cells) {
    if (!cell.observed) {
      continue;
    }
    cell.original_non_ground =
        finite(cell.smoothed_slope) &&
        cell.smoothed_slope > config_.ground_slope_threshold_rad;
    if (cell.original_non_ground) {
      cell.traversable = true;
      ++result.stats.non_ground_pixels;
    } else {
      cell.label = kGroundLabel;
      ++result.stats.ground_pixels;
    }
  }

  // Non-Ground Range Image Reparation, Equation (3). For every ground cell,
  // collect original non-ground elements from equal-offset pairs to its left
  // and right whose ranges differ by strictly less than thr_r. The repaired
  // range is the mean of all accepted pair endpoints. Decisions never use
  // repaired cells, so the filter cannot cascade through unrelated
  // components. In particular, two facing run endpoints do not justify
  // filling an entire asymmetric gap.
  if (config_.ngrir_window >= 3U) {
    const std::size_t half_window = config_.ngrir_window / 2U;
    for (std::size_t row = 0U; row < rows; ++row) {
      for (std::size_t column = 0U; column < config_.columns; ++column) {
        Cell &cell = cells[flatIndex(row, column, config_.columns)];
        if (cell.original_non_ground) {
          continue;
        }

        double range_sum = 0.0;
        double elevation_sum = 0.0;
        std::size_t range_support_count = 0U;
        std::size_t elevation_support_count = 0U;
        std::size_t accepted_pairs = 0U;
        for (std::size_t offset = 1U; offset <= half_window; ++offset) {
          if (column < offset || column + offset >= config_.columns) {
            continue;
          }
          const Cell &left =
              cells[flatIndex(row, column - offset, config_.columns)];
          const Cell &right =
              cells[flatIndex(row, column + offset, config_.columns)];
          if (!left.original_non_ground || !right.original_non_ground ||
              !finite(left.range) || !finite(right.range) ||
              std::abs(left.range - right.range) >=
                  config_.ngrir_max_range_difference_m) {
            continue;
          }

          range_sum += left.range + right.range;
          range_support_count += 2U;
          if (finite(left.elevation)) {
            elevation_sum += left.elevation;
            ++elevation_support_count;
          }
          if (finite(right.elevation)) {
            elevation_sum += right.elevation;
            ++elevation_support_count;
          }
          ++accepted_pairs;
        }
        if (accepted_pairs == 0U) {
          continue;
        }

        result.stats.ngrir_bridge_pairs += accepted_pairs;
        cell.range = range_sum / static_cast<double>(range_support_count);
        if (!finite(cell.elevation) && elevation_support_count > 0U) {
          cell.elevation =
              elevation_sum / static_cast<double>(elevation_support_count);
        }
        if (!finite(cell.elevation)) {
          continue;
        }
        cell.azimuth = column_azimuth[column];
        const double cos_elevation = std::cos(cell.elevation);
        cell.x = cell.range * cos_elevation * column_cos_azimuth[column];
        cell.y = cell.range * cos_elevation * column_sin_azimuth[column];
        cell.z = cell.range * std::sin(cell.elevation);
        cell.column_supported = true;
        cell.ngrir_repaired = true;
        cell.traversable = true;
        cell.label = kInvalidLabel;
        ++result.stats.ngrir_filled_pixels;
        if (cell.observed) {
          ++result.stats.ngrir_repaired_observed_pixels;
        }
      }
    }
  }

  const double horizontal_resolution =
      azimuth_span / static_cast<double>(config_.columns);
  double normalized_horizontal_resolution =
      std::fmod(horizontal_resolution, 2.0 * kPi);
  if (normalized_horizontal_resolution > kPi) {
    normalized_horizontal_resolution =
        2.0 * kPi - normalized_horizontal_resolution;
  }
  const double horizontal_sin =
      std::sin(normalized_horizontal_resolution);
  const double horizontal_cos =
      std::cos(normalized_horizontal_resolution);
  const std::array<std::array<int, 2>, 4> neighbor_offsets{{
      {{-1, 0}},
      {{1, 0}},
      {{0, -1}},
      {{0, 1}},
  }};
  result.clusters.reserve(std::min<std::size_t>(pixel_count, 4096U));
  std::vector<PixelCoordinate> queue;
  queue.reserve(pixel_count);

  for (std::size_t start_row = 0U; start_row < rows; ++start_row) {
    for (std::size_t start_column = 0U; start_column < config_.columns;
         ++start_column) {
      Cell &start = cells[flatIndex(start_row, start_column, config_.columns)];
      if (!start.traversable || start.label >= 0) {
        continue;
      }

      const std::int32_t label =
          static_cast<std::int32_t>(result.clusters.size());
      result.clusters.emplace_back();
      SegmentationCluster &cluster = result.clusters.back();
      cluster.label = label;

      queue.clear();
      std::size_t queue_head = 0U;
      start.label = label;
      queue.push_back(PixelCoordinate{start_row, start_column});
      while (queue_head < queue.size()) {
        const PixelCoordinate current = queue[queue_head++];
        if (config_.collect_debug_images) {
          cluster.pixels.push_back(current);
        }
        ++result.stats.clustered_pixels;

        const Cell &current_cell =
            cells[flatIndex(current.row, current.column, config_.columns)];
        for (const auto &offset : neighbor_offsets) {
          const int next_row_signed =
              static_cast<int>(current.row) + offset[0U];
          if (next_row_signed < 0 ||
              next_row_signed >= static_cast<int>(rows)) {
            continue;
          }

          int next_column_signed =
              static_cast<int>(current.column) + offset[1U];
          if (next_column_signed < 0 ||
              next_column_signed >= static_cast<int>(config_.columns)) {
            if (!config_.wrap_azimuth || offset[1U] == 0) {
              continue;
            }
            next_column_signed = next_column_signed < 0
                                     ? static_cast<int>(config_.columns) - 1
                                     : 0;
          }

          const std::size_t next_row =
              static_cast<std::size_t>(next_row_signed);
          const std::size_t next_column =
              static_cast<std::size_t>(next_column_signed);
          Cell &neighbor =
              cells[flatIndex(next_row, next_column, config_.columns)];
          if (!neighbor.traversable || neighbor.label >= 0) {
            continue;
          }

          const bool horizontal_neighbors = offset[1U] != 0;
          if (!betaConnects(current_cell, neighbor, horizontal_neighbors,
                            horizontal_resolution,
                            horizontal_sin, horizontal_cos,
                            config_.segment_beta_threshold_rad)) {
            continue;
          }

          neighbor.label = label;
          queue.push_back(PixelCoordinate{next_row, next_column});
        }
      }
    }
  }

  // Freeze spatial support only after BFS has assigned the final per-sensor
  // labels, and before any repaired observed return can be recovered. The
  // support set therefore contains exclusively original non-ground
  // representatives; recovered candidates can never validate one another.
  if (config_.ngrir_observed_recovery.enabled &&
      result.stats.ngrir_repaired_observed_pixels > 0U) {
    const double maximum_distance =
        config_.ngrir_observed_recovery.max_same_label_3d_distance_m;
    const double maximum_distance_squared = maximum_distance * maximum_distance;
    std::unordered_map<RecoveryGridKey, std::vector<std::size_t>,
                       RecoveryGridKeyHash>
        original_support;
    original_support.reserve(result.stats.non_ground_pixels);
    std::vector<std::uint8_t> label_has_original_support(result.clusters.size(),
                                                         0U);
    for (const Cell &cell : cells) {
      if (!cell.original_non_ground || cell.label < 0 ||
          cell.representative_input_offset == kNoInputOffset) {
        continue;
      }
      const auto input_offset = cell.representative_input_offset;
      label_has_original_support[static_cast<std::size_t>(cell.label)] = 1U;
      original_support[recoveryGridKey(cell.label, points[input_offset],
                                       maximum_distance)]
          .push_back(input_offset);
    }
    result.stats.ngrir_observed_recovery_hash_voxels = original_support.size();

    for (Cell &cell : cells) {
      if (!cell.observed || !cell.ngrir_repaired ||
          cell.representative_input_offset == kNoInputOffset) {
        continue;
      }
      const auto input_offset = cell.representative_input_offset;
      const PointXYZIR &original = points[input_offset];
      // Use the representative's pre-NGRIR resolved range. PointXYZIR::range
      // may be absent/invalid even though segment() accepted the return after
      // deriving a finite positive range from XYZ.
      const double original_resolved_range = resolved[input_offset].range;
      if (std::abs(original_resolved_range - cell.range) >
          config_.ngrir_observed_recovery.max_range_delta_m) {
        ++result.stats.ngrir_observed_recovery_range_rejected_pixels;
        continue;
      }
      if (cell.label < 0 ||
          static_cast<std::size_t>(cell.label) >=
              label_has_original_support.size() ||
          label_has_original_support[static_cast<std::size_t>(cell.label)] ==
              0U) {
        ++result.stats.ngrir_observed_recovery_no_same_label_support_pixels;
        continue;
      }

      const RecoveryGridKey center =
          recoveryGridKey(cell.label, original, maximum_distance);
      bool supported = false;
      for (std::int64_t dx = -1; dx <= 1 && !supported; ++dx) {
        for (std::int64_t dy = -1; dy <= 1 && !supported; ++dy) {
          for (std::int64_t dz = -1; dz <= 1 && !supported; ++dz) {
            const auto bucket = original_support.find(RecoveryGridKey{
                cell.label, center.x + dx, center.y + dy, center.z + dz});
            if (bucket == original_support.end()) {
              continue;
            }
            for (const auto support_offset : bucket->second) {
              const PointXYZIR &support = points[support_offset];
              const double delta_x = original.x - support.x;
              const double delta_y = original.y - support.y;
              const double delta_z = original.z - support.z;
              const double distance_squared =
                  delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
              ++result.stats.ngrir_observed_recovery_exact_distance_checks;
              if (distance_squared <= maximum_distance_squared) {
                supported = true;
                break;
              }
            }
          }
        }
      }
      if (!supported) {
        ++result.stats.ngrir_observed_recovery_distance_rejected_pixels;
        continue;
      }

      cell.ngrir_recovered_original = true;
      --result.stats.ground_pixels;
      ++result.stats.non_ground_pixels;
      ++result.stats.ngrir_recovered_observed_pixels;
    }
    const std::size_t classified_repaired_observed =
        result.stats.ngrir_observed_recovery_range_rejected_pixels +
        result.stats.ngrir_observed_recovery_no_same_label_support_pixels +
        result.stats.ngrir_observed_recovery_distance_rejected_pixels +
        result.stats.ngrir_recovered_observed_pixels;
    if (classified_repaired_observed !=
        result.stats.ngrir_repaired_observed_pixels) {
      throw std::logic_error(
          "NGRIR observed recovery accounting invariant violated");
    }
  }

  for (std::size_t offset = 0U; offset < points.size(); ++offset) {
    const std::size_t pixel = input_pixel[offset];
    if (pixel == kNoInputOffset) {
      continue;
    }
    const Cell &cell = cells[pixel];
    if (cell.representative_input_offset != offset) {
      // The paper requires a unique Range Image value and retains only the
      // largest-intensity return. Keep every other valid collision explicitly
      // invalid instead of inheriting the representative pixel's class/label.
      ++result.stats.discarded_collision_input_points;
      continue;
    }
    // The repaired range remains synthetic. If the optional observed-return
    // recovery accepted this pixel, map the BFS label to the untouched
    // original point rather than emitting the repaired XYZ/range.
    if ((cell.original_non_ground || cell.ngrir_recovered_original) &&
        cell.label >= 0) {
      result.labels_by_input[offset] = cell.label;
      result.classes_by_input[offset] = cell.ngrir_recovered_original
                                            ? InputPointClass::kNgrirRecovered
                                            : InputPointClass::kNonGround;
      if (config_.collect_debug_images) {
        SegmentationCluster &cluster =
            result.clusters[static_cast<std::size_t>(cell.label)];
        cluster.input_offsets.push_back(offset);
        cluster.input_indices.push_back(points[offset].input_index);
      }
      ++result.stats.clustered_input_points;
    } else {
      result.labels_by_input[offset] = kGroundLabel;
      result.classes_by_input[offset] = InputPointClass::kGround;
      ++result.stats.ground_input_points;
    }
  }
  if (result.stats.valid_points !=
          result.stats.clustered_input_points +
              result.stats.ground_input_points +
              result.stats.discarded_collision_input_points ||
      result.stats.pixel_collisions !=
          result.stats.discarded_collision_input_points) {
    throw std::logic_error("valid point accounting invariant violated");
  }
  result.stats.clusters = result.clusters.size();

  if (!config_.collect_debug_images) {
    return result;
  }

  result.debug.representative_input_offsets.resize(pixel_count, kNoInputOffset);
  result.debug.range_m.resize(pixel_count,
                              std::numeric_limits<double>::quiet_NaN());
  result.debug.elevation_rad.resize(pixel_count,
                                    std::numeric_limits<double>::quiet_NaN());
  result.debug.raw_slope_rad.resize(pixel_count,
                                    std::numeric_limits<double>::quiet_NaN());
  result.debug.smoothed_slope_rad.resize(
      pixel_count, std::numeric_limits<double>::quiet_NaN());
  result.debug.observed.resize(pixel_count, 0U);
  result.debug.non_ground.resize(pixel_count, 0U);
  result.debug.ngrir_repaired.resize(pixel_count, 0U);
  result.debug.pixel_labels.resize(pixel_count, kInvalidLabel);
  for (std::size_t pixel = 0U; pixel < pixel_count; ++pixel) {
    const Cell &cell = cells[pixel];
    result.debug.representative_input_offsets[pixel] =
        cell.representative_input_offset;
    result.debug.range_m[pixel] = cell.range;
    result.debug.elevation_rad[pixel] = cell.elevation;
    result.debug.raw_slope_rad[pixel] = cell.raw_slope;
    result.debug.smoothed_slope_rad[pixel] = cell.smoothed_slope;
    result.debug.observed[pixel] = static_cast<std::uint8_t>(cell.observed);
    result.debug.non_ground[pixel] =
        static_cast<std::uint8_t>(cell.original_non_ground);
    result.debug.ngrir_repaired[pixel] =
        static_cast<std::uint8_t>(cell.ngrir_repaired);
    result.debug.pixel_labels[pixel] = cell.label;
  }

  return result;
}

} // namespace lidar_detection
