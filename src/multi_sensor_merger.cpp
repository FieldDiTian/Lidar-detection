#include "lidar_detection/multi_sensor_merger.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lidar_detection {
namespace {

class DisjointSet {
public:
  explicit DisjointSet(std::size_t size) : parent_(size), rank_(size, 0U) {
    for (std::size_t index = 0U; index < size; ++index) {
      parent_[index] = index;
    }
  }

  std::size_t find(std::size_t index) {
    if (parent_[index] != index) {
      parent_[index] = find(parent_[index]);
    }
    return parent_[index];
  }

  bool join(std::size_t first, std::size_t second) {
    auto first_root = find(first);
    auto second_root = find(second);
    if (first_root == second_root) {
      return false;
    }
    if (rank_[first_root] < rank_[second_root]) {
      std::swap(first_root, second_root);
    }
    parent_[second_root] = first_root;
    if (rank_[first_root] == rank_[second_root]) {
      ++rank_[first_root];
    }
    return true;
  }

private:
  std::vector<std::size_t> parent_;
  std::vector<std::uint8_t> rank_;
};

inline constexpr std::size_t kNoClusterIndex =
    std::numeric_limits<std::size_t>::max();

struct SensorLabelMap {
  std::vector<std::size_t> cluster_indices_by_local_label;
  std::vector<std::int32_t> merged_labels_by_local_label;
};

struct GridKey {
  std::int64_t x{0};
  std::int64_t y{0};
  std::int64_t z{0};

  bool operator==(const GridKey &other) const noexcept {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct GridKeyHash {
  std::size_t operator()(const GridKey &key) const noexcept {
    const auto hash_x = std::hash<std::int64_t>{}(key.x);
    const auto hash_y = std::hash<std::int64_t>{}(key.y);
    const auto hash_z = std::hash<std::int64_t>{}(key.z);
    return hash_x ^ (hash_y << 1U) ^ (hash_z << 7U);
  }
};

struct SeamPoint {
  std::array<double, 3U> position{};
  std::size_t cluster_index{0U};
};

struct ClusterPair {
  std::size_t first{0U};
  std::size_t second{0U};

  bool operator==(const ClusterPair &other) const noexcept {
    return first == other.first && second == other.second;
  }
};

struct SeamMatchResult {
  std::size_t candidate_points{0U};
  std::size_t distance_matches{0U};
  std::vector<ClusterPair> cluster_edges;
};

struct GridClusterGroup {
  std::size_t cluster_index{0U};
  std::size_t begin{0U};
  std::size_t end{0U};
};

struct SeamGridCell {
  std::vector<std::size_t> point_indices;
  std::vector<GridClusterGroup> cluster_groups;
};

bool in_seam_band(const PointXYZIR &point, const SensorSegmentation &sensor,
                  AzimuthSeamSide side, double seam_band_rad) {
  if (side == AzimuthSeamSide::kMinimum) {
    return point.azimuth <= sensor.min_azimuth_rad + seam_band_rad;
  }
  return point.azimuth >= sensor.max_azimuth_rad - seam_band_rad;
}

GridKey grid_key(const std::array<double, 3U> &point, double cell_size) {
  return GridKey{static_cast<std::int64_t>(std::floor(point[0] / cell_size)),
                 static_cast<std::int64_t>(std::floor(point[1] / cell_size)),
                 static_cast<std::int64_t>(std::floor(point[2] / cell_size))};
}

std::size_t find_sensor_index(
    const std::unordered_map<std::uint16_t, std::size_t> &sensor_indices,
    std::uint16_t sensor_id) {
  const auto iterator = sensor_indices.find(sensor_id);
  if (iterator == sensor_indices.end()) {
    throw std::runtime_error("Seam references an unavailable sensor_id");
  }
  return iterator->second;
}

std::vector<SeamPoint> collect_seam_points(
    const SensorSegmentation &sensor, AzimuthSeamSide side,
    double seam_band_rad,
    const std::vector<std::size_t> &cluster_indices_by_local_label) {
  std::vector<SeamPoint> candidates;
  for (std::size_t point_offset = 0U; point_offset < sensor.points.size();
       ++point_offset) {
    const auto label = sensor.segmentation.labels_by_input[point_offset];
    if (label < 0 || !in_seam_band(sensor.points[point_offset], sensor, side,
                                   seam_band_rad)) {
      continue;
    }
    const auto local_label = static_cast<std::size_t>(label);
    if (local_label >= cluster_indices_by_local_label.size() ||
        cluster_indices_by_local_label[local_label] == kNoClusterIndex) {
      throw std::runtime_error("Segmentation label has no cluster record");
    }
    candidates.push_back(SeamPoint{
        sensor.transform_to_output.apply(sensor.points[point_offset].x,
                                         sensor.points[point_offset].y,
                                         sensor.points[point_offset].z),
        cluster_indices_by_local_label[local_label]});
  }
  return candidates;
}

SeamMatchResult
match_seam(const std::vector<SensorSegmentation> &sensors,
           const std::unordered_map<std::uint16_t, std::size_t> &sensor_indices,
           const std::vector<SensorLabelMap> &sensor_label_maps,
           const SeamDefinition &seam, double seam_band_rad,
           double maximum_point_distance_m, std::size_t input_cluster_count) {
  const auto first_sensor_index =
      find_sensor_index(sensor_indices, seam.first_sensor_id);
  const auto second_sensor_index =
      find_sensor_index(sensor_indices, seam.second_sensor_id);
  const auto &first_sensor = sensors[first_sensor_index];
  const auto &second_sensor = sensors[second_sensor_index];
  const auto first_points = collect_seam_points(
      first_sensor, seam.first_side, seam_band_rad,
      sensor_label_maps[first_sensor_index].cluster_indices_by_local_label);
  const auto second_points = collect_seam_points(
      second_sensor, seam.second_side, seam_band_rad,
      sensor_label_maps[second_sensor_index].cluster_indices_by_local_label);

  SeamMatchResult output;
  output.candidate_points = first_points.size() + second_points.size();
  const auto threshold_squared =
      maximum_point_distance_m * maximum_point_distance_m;
  std::unordered_map<GridKey, SeamGridCell, GridKeyHash> grid;
  grid.reserve(second_points.size());
  for (std::size_t index = 0U; index < second_points.size(); ++index) {
    grid[grid_key(second_points[index].position, maximum_point_distance_m)]
        .point_indices.push_back(index);
  }
  for (auto &[key, cell] : grid) {
    (void)key;
    std::sort(cell.point_indices.begin(), cell.point_indices.end(),
              [&second_points](std::size_t first, std::size_t second) {
                if (second_points[first].cluster_index !=
                    second_points[second].cluster_index) {
                  return second_points[first].cluster_index <
                         second_points[second].cluster_index;
                }
                return first < second;
              });
    std::size_t begin = 0U;
    while (begin < cell.point_indices.size()) {
      const auto cluster_index =
          second_points[cell.point_indices[begin]].cluster_index;
      std::size_t end = begin + 1U;
      while (end < cell.point_indices.size() &&
             second_points[cell.point_indices[end]].cluster_index ==
                 cluster_index) {
        ++end;
      }
      cell.cluster_groups.push_back(
          GridClusterGroup{cluster_index, begin, end});
      begin = end;
    }
  }

  DisjointSet seam_components(input_cluster_count);
  for (const auto &first_point : first_points) {
    const auto key = grid_key(first_point.position, maximum_point_distance_m);
    for (std::int64_t dx = -1; dx <= 1; ++dx) {
      for (std::int64_t dy = -1; dy <= 1; ++dy) {
        for (std::int64_t dz = -1; dz <= 1; ++dz) {
          const auto cell =
              grid.find(GridKey{key.x + dx, key.y + dy, key.z + dz});
          if (cell == grid.end()) {
            continue;
          }
          for (const auto &group : cell->second.cluster_groups) {
            if (seam_components.find(first_point.cluster_index) ==
                seam_components.find(group.cluster_index)) {
              // One matching point pair is sufficient to connect two
              // components. Avoid repeating distance arithmetic for the many
              // remaining point pairs belonging to an already-connected
              // cluster component.
              continue;
            }
            for (std::size_t position = group.begin; position < group.end;
                 ++position) {
              const auto second_index = cell->second.point_indices[position];
              const auto &second_point = second_points[second_index];
              const auto delta_x =
                  first_point.position[0] - second_point.position[0];
              const auto delta_y =
                  first_point.position[1] - second_point.position[1];
              const auto delta_z =
                  first_point.position[2] - second_point.position[2];
              const auto distance_squared =
                  delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
              if (distance_squared >= threshold_squared) {
                continue;
              }
              ++output.distance_matches;
              const ClusterPair edge{std::min(first_point.cluster_index,
                                              second_point.cluster_index),
                                     std::max(first_point.cluster_index,
                                              second_point.cluster_index)};
              if (seam_components.join(edge.first, edge.second)) {
                output.cluster_edges.push_back(edge);
              }
              break;
            }
          }
        }
      }
    }
  }
  return output;
}

} // namespace

RigidTransform3d RigidTransform3d::from_xyz_rpy(double x, double y, double z,
                                                double roll, double pitch,
                                                double yaw) {
  const auto cr = std::cos(roll);
  const auto sr = std::sin(roll);
  const auto cp = std::cos(pitch);
  const auto sp = std::sin(pitch);
  const auto cy = std::cos(yaw);
  const auto sy = std::sin(yaw);

  RigidTransform3d transform;
  transform.rotation = {cy * cp,
                        cy * sp * sr - sy * cr,
                        cy * sp * cr + sy * sr,
                        sy * cp,
                        sy * sp * sr + cy * cr,
                        sy * sp * cr - cy * sr,
                        -sp,
                        cp * sr,
                        cp * cr};
  transform.translation = {x, y, z};
  return transform;
}

std::array<double, 3U> RigidTransform3d::apply(double x, double y,
                                               double z) const {
  return {rotation[0] * x + rotation[1] * y + rotation[2] * z + translation[0],
          rotation[3] * x + rotation[4] * y + rotation[5] * z + translation[1],
          rotation[6] * x + rotation[7] * y + rotation[8] * z + translation[2]};
}

MultiSensorMerger::MultiSensorMerger(MultiSensorMergeConfig config)
    : config_(std::move(config)) {
  if (!std::isfinite(config_.maximum_point_distance_m) ||
      config_.maximum_point_distance_m <= 0.0) {
    throw std::invalid_argument(
        "maximum_point_distance_m must be finite and positive");
  }
  if (!std::isfinite(config_.seam_band_rad) || config_.seam_band_rad <= 0.0) {
    throw std::invalid_argument("seam_band_rad must be finite and positive");
  }
  if (!std::isfinite(config_.vertical_ground_cleanup.minimum_vertical_span_m) ||
      config_.vertical_ground_cleanup.minimum_vertical_span_m <= 0.0) {
    throw std::invalid_argument(
        "vertical_ground_cleanup.minimum_vertical_span_m must be finite and "
        "positive");
  }
  if (!std::isfinite(config_.vertical_ground_cleanup.maximum_ground_height_m)) {
    throw std::invalid_argument(
        "vertical_ground_cleanup.maximum_ground_height_m must be finite");
  }
  if (config_.vertical_ground_cleanup.minimum_elevated_cluster_points < 1U) {
    throw std::invalid_argument(
        "vertical_ground_cleanup.minimum_elevated_cluster_points must be at "
        "least one");
  }
}

MultiSensorMergeResult
MultiSensorMerger::merge(const std::vector<SensorSegmentation> &sensors,
                         bool retain_visualization_data) const {
  MultiSensorMergeResult output;
  output.stats.input_sensors = sensors.size();

  std::unordered_map<std::uint16_t, std::size_t> sensor_indices;
  sensor_indices.reserve(sensors.size());
  std::vector<SensorLabelMap> sensor_label_maps(sensors.size());
  std::size_t input_cluster_count = 0U;
  for (std::size_t sensor_index = 0U; sensor_index < sensors.size();
       ++sensor_index) {
    const auto &sensor = sensors[sensor_index];
    if (!sensor_indices.emplace(sensor.sensor_id, sensor_index).second) {
      throw std::runtime_error("Duplicate sensor_id in merge input");
    }
    if (sensor.segmentation.labels_by_input.size() != sensor.points.size() ||
        sensor.segmentation.classes_by_input.size() != sensor.points.size()) {
      throw std::runtime_error(
          "Segmentation result size does not match sensor points");
    }

    const auto cluster_count = sensor.segmentation.clusters.size();
    if (cluster_count >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) +
            1U) {
      throw std::runtime_error(
          "Segmentation has too many clusters for int32 labels");
    }
    if (cluster_count >
        std::numeric_limits<std::size_t>::max() - input_cluster_count) {
      throw std::runtime_error("Input cluster count overflows size_t");
    }
    const auto maximum_merged_cluster_count =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U;
    if (cluster_count > maximum_merged_cluster_count - input_cluster_count) {
      throw std::runtime_error(
          "Merged cluster count exceeds nonnegative int32 labels");
    }
    auto &cluster_indices =
        sensor_label_maps[sensor_index].cluster_indices_by_local_label;
    cluster_indices.assign(cluster_count, kNoClusterIndex);
    for (const auto &cluster : sensor.segmentation.clusters) {
      if (cluster.label < 0) {
        throw std::runtime_error(
            "Segmentation cluster labels must be nonnegative");
      }
      const auto local_label = static_cast<std::size_t>(cluster.label);
      if (local_label >= cluster_indices.size()) {
        throw std::runtime_error(
            "Segmentation cluster labels must be dense from zero");
      }
      if (cluster_indices[local_label] != kNoClusterIndex) {
        throw std::runtime_error("Duplicate sensor/local cluster label");
      }
      cluster_indices[local_label] = input_cluster_count;
      ++input_cluster_count;
    }
    if (std::find(cluster_indices.begin(), cluster_indices.end(),
                  kNoClusterIndex) != cluster_indices.end()) {
      throw std::runtime_error(
          "Segmentation cluster labels must be dense from zero");
    }
  }
  output.stats.input_clusters = input_cluster_count;
  DisjointSet disjoint_set(input_cluster_count);

  std::vector<std::future<SeamMatchResult>> seam_futures;
  seam_futures.reserve(config_.seams.size());
  for (const auto &seam : config_.seams) {
    seam_futures.push_back(std::async(
        std::launch::async,
        [&sensors, &sensor_indices, &sensor_label_maps, seam,
         seam_band_rad = config_.seam_band_rad,
         maximum_point_distance_m = config_.maximum_point_distance_m,
         input_cluster_count]() {
          return match_seam(sensors, sensor_indices, sensor_label_maps, seam,
                            seam_band_rad, maximum_point_distance_m,
                            input_cluster_count);
        }));
  }
  for (auto &future : seam_futures) {
    const auto seam = future.get();
    output.stats.seam_candidate_points += seam.candidate_points;
    output.stats.seam_distance_matches += seam.distance_matches;
    for (const auto &edge : seam.cluster_edges) {
      if (disjoint_set.join(edge.first, edge.second)) {
        ++output.stats.cluster_unions;
      }
    }
  }

  std::vector<std::int32_t> labels_by_root(input_cluster_count, kInvalidLabel);
  std::size_t output_cluster_count = 0U;
  for (std::size_t cluster_index = 0U; cluster_index < input_cluster_count;
       ++cluster_index) {
    const auto root = disjoint_set.find(cluster_index);
    if (labels_by_root[root] == kInvalidLabel) {
      labels_by_root[root] = static_cast<std::int32_t>(output_cluster_count++);
    }
  }

  for (auto &sensor_label_map : sensor_label_maps) {
    const auto &cluster_indices =
        sensor_label_map.cluster_indices_by_local_label;
    auto &merged_labels = sensor_label_map.merged_labels_by_local_label;
    merged_labels.resize(cluster_indices.size(), kInvalidLabel);
    for (std::size_t local_label = 0U; local_label < cluster_indices.size();
         ++local_label) {
      const auto root = disjoint_set.find(cluster_indices[local_label]);
      merged_labels[local_label] = labels_by_root[root];
    }
  }

  std::size_t total_points = 0U;
  for (const auto &sensor : sensors) {
    total_points += retain_visualization_data
                        ? sensor.points.size()
                        : sensor.segmentation.stats.clustered_input_points;
  }
  output.points.reserve(total_points);

  for (std::size_t sensor_index = 0U; sensor_index < sensors.size();
       ++sensor_index) {
    const auto &sensor = sensors[sensor_index];
    const auto &merged_labels =
        sensor_label_maps[sensor_index].merged_labels_by_local_label;
    const bool identity_transform =
        sensor.transform_to_output.rotation ==
            std::array<double, 9U>{1.0, 0.0, 0.0, 0.0, 1.0,
                                   0.0, 0.0, 0.0, 1.0} &&
        sensor.transform_to_output.translation ==
            std::array<double, 3U>{0.0, 0.0, 0.0};
    for (std::size_t input_offset = 0U; input_offset < sensor.points.size();
         ++input_offset) {
      const auto local_label =
          sensor.segmentation.labels_by_input[input_offset];
      auto merged_label = local_label;
      if (local_label >= 0) {
        const auto label_offset = static_cast<std::size_t>(local_label);
        if (label_offset >= merged_labels.size() ||
            merged_labels[label_offset] < 0) {
          throw std::runtime_error(
              "Segmentation label has no merged cluster record");
        }
        merged_label = merged_labels[label_offset];
      } else if (local_label != kGroundLabel && local_label != kInvalidLabel) {
        throw std::runtime_error("Segmentation contains an invalid label");
      }
      if (sensor.segmentation.classes_by_input[input_offset] ==
          InputPointClass::kInvalid) {
        // Section III-A retains only one return per Range Image pixel.
        // Invalid inputs include the explicitly accounted weaker collision
        // returns and must not reappear in the merged segmented Point Cloud.
        continue;
      }
      if (sensor.segmentation.classes_by_input[input_offset] ==
          InputPointClass::kNgrirRecovered) {
        if (merged_label < 0) {
          throw std::runtime_error(
              "NGRIR-recovered input must have a nonnegative label");
        }
        ++output.stats.recovered_input_points;
      }
      ++output.stats.valid_input_points;
      if (!retain_visualization_data && merged_label < 0) {
        // The production output consumed by Stage B contains only labelled
        // non-ground points. Avoid transforming/copying ground points on
        // frames where the decimated full-cloud visualizations are not due.
        continue;
      }
      const auto &input = sensor.points[input_offset];
      const auto transformed =
          identity_transform
              ? std::array<double, 3U>{input.x, input.y, input.z}
              : sensor.transform_to_output.apply(input.x, input.y, input.z);
      output.points.push_back(MergedPoint{
          transformed[0], transformed[1], transformed[2], input.intensity,
          input.azimuth, input.elevation, input.range, input.relative_time_s,
          static_cast<std::uint16_t>(input.ring), sensor.sensor_id,
          input.input_index, sensor.segmentation.classes_by_input[input_offset],
          merged_label});
    }
  }

  if (config_.vertical_ground_cleanup.enabled) {
    output.stats.vertical_ground_cleanup_candidate_clusters =
        output_cluster_count;
    std::vector<double> minimum_z(output_cluster_count,
                                  std::numeric_limits<double>::infinity());
    std::vector<double> maximum_z(output_cluster_count,
                                  -std::numeric_limits<double>::infinity());
    std::vector<std::size_t> point_counts(output_cluster_count, 0U);
    for (const auto &point : output.points) {
      if (point.label < 0) {
        continue;
      }
      const auto label = static_cast<std::size_t>(point.label);
      if (label >= output_cluster_count) {
        throw std::runtime_error("Merged point label exceeds cluster count");
      }
      minimum_z[label] = std::min(minimum_z[label], point.z);
      maximum_z[label] = std::max(maximum_z[label], point.z);
      ++point_counts[label];
    }

    std::vector<std::int32_t> retained_labels(output_cluster_count,
                                              kGroundLabel);
    std::size_t retained_cluster_count = 0U;
    for (std::size_t label = 0U; label < output_cluster_count; ++label) {
      if (point_counts[label] == 0U) {
        // NGRIR can create a synthetic bridge component with no original
        // observed non-ground return.  Stage A historically keeps that empty
        // cluster record, so it has no measured vertical span to classify and
        // must pass through unchanged.  It contributes no PointCloud2 points
        // and therefore cannot become a Stage B proposal.
        retained_labels[label] =
            static_cast<std::int32_t>(retained_cluster_count++);
        continue;
      }
      const auto vertical_span = maximum_z[label] - minimum_z[label];
      const bool is_thin =
          vertical_span <
          config_.vertical_ground_cleanup.minimum_vertical_span_m;
      const bool is_low =
          maximum_z[label] <
          config_.vertical_ground_cleanup.maximum_ground_height_m;
      const bool is_under_supported =
          point_counts[label] <
          config_.vertical_ground_cleanup.minimum_elevated_cluster_points;
      if (is_thin && (is_low || is_under_supported)) {
        ++output.stats.vertical_ground_cleanup_reclassified_clusters;
        output.stats.vertical_ground_cleanup_reclassified_points +=
            point_counts[label];
        continue;
      }
      retained_labels[label] =
          static_cast<std::int32_t>(retained_cluster_count++);
    }

    std::vector<MergedPoint> cleaned_points;
    cleaned_points.reserve(
        output.points.size() -
        (retain_visualization_data
             ? 0U
             : output.stats.vertical_ground_cleanup_reclassified_points));
    for (auto &point : output.points) {
      if (point.label < 0) {
        cleaned_points.push_back(std::move(point));
        continue;
      }
      const auto retained_label =
          retained_labels[static_cast<std::size_t>(point.label)];
      if (retained_label == kGroundLabel) {
        if (point.point_class == InputPointClass::kNgrirRecovered) {
          ++output.stats.vertical_ground_cleanup_reclassified_recovered_points;
        }
        if (retain_visualization_data) {
          point.label = kGroundLabel;
          point.point_class = InputPointClass::kGround;
          cleaned_points.push_back(std::move(point));
        }
        continue;
      }
      if (point.point_class == InputPointClass::kNgrirRecovered) {
        ++output.stats.vertical_ground_cleanup_retained_recovered_points;
      }
      point.label = retained_label;
      cleaned_points.push_back(std::move(point));
    }
    output.points = std::move(cleaned_points);
    output_cluster_count = retained_cluster_count;
  } else {
    output.stats.vertical_ground_cleanup_retained_recovered_points =
        output.stats.recovered_input_points;
  }
  if (output.stats.recovered_input_points !=
      output.stats.vertical_ground_cleanup_retained_recovered_points +
          output.stats.vertical_ground_cleanup_reclassified_recovered_points) {
    throw std::logic_error(
        "NGRIR recovered merge accounting invariant violated");
  }

  if (retain_visualization_data) {
    output.clusters.resize(output_cluster_count);
    for (std::size_t label = 0U; label < output.clusters.size(); ++label) {
      output.clusters[label].label = static_cast<std::int32_t>(label);
      output.clusters[label].minimum = {
          std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity()};
      output.clusters[label].maximum = {
          -std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()};
    }

    for (std::size_t point_offset = 0U; point_offset < output.points.size();
         ++point_offset) {
      const auto &point = output.points[point_offset];
      if (point.label < 0) {
        continue;
      }
      auto &cluster = output.clusters[static_cast<std::size_t>(point.label)];
      cluster.point_offsets.push_back(point_offset);
      if (point.sensor_id < 64U) {
        cluster.sensor_mask |= std::uint64_t{1U} << point.sensor_id;
      }
      cluster.minimum[0] = std::min(cluster.minimum[0], point.x);
      cluster.minimum[1] = std::min(cluster.minimum[1], point.y);
      cluster.minimum[2] = std::min(cluster.minimum[2], point.z);
      cluster.maximum[0] = std::max(cluster.maximum[0], point.x);
      cluster.maximum[1] = std::max(cluster.maximum[1], point.y);
      cluster.maximum[2] = std::max(cluster.maximum[2], point.z);
    }
  }

  output.stats.retained_points = output.points.size();
  output.stats.output_clusters = output_cluster_count;
  return output;
}

} // namespace lidar_detection
