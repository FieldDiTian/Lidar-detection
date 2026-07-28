#include "lidar_detection/multi_sensor_merger.hpp"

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

struct ClusterKey {
  std::uint16_t sensor_id{0U};
  std::int32_t local_label{kInvalidLabel};

  bool operator==(const ClusterKey &other) const noexcept {
    return sensor_id == other.sensor_id && local_label == other.local_label;
  }
};

struct ClusterKeyHash {
  std::size_t operator()(const ClusterKey &key) const noexcept {
    const auto first = static_cast<std::size_t>(key.sensor_id);
    const auto second =
        static_cast<std::size_t>(static_cast<std::uint32_t>(key.local_label));
    return (first << 32U) ^ second;
  }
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

const SensorSegmentation &
find_sensor(const std::vector<SensorSegmentation> &sensors,
            std::uint16_t sensor_id) {
  const auto iterator =
      std::find_if(sensors.begin(), sensors.end(),
                   [sensor_id](const SensorSegmentation &sensor) {
                     return sensor.sensor_id == sensor_id;
                   });
  if (iterator == sensors.end()) {
    throw std::runtime_error("Seam references an unavailable sensor_id");
  }
  return *iterator;
}

std::vector<SeamPoint> collect_seam_points(
    const SensorSegmentation &sensor, AzimuthSeamSide side,
    double seam_band_rad,
    const std::unordered_map<ClusterKey, std::size_t, ClusterKeyHash>
        &cluster_indices) {
  std::vector<SeamPoint> candidates;
  for (std::size_t point_offset = 0U; point_offset < sensor.points.size();
       ++point_offset) {
    const auto label = sensor.segmentation.labels_by_input[point_offset];
    if (label < 0 || !in_seam_band(sensor.points[point_offset], sensor, side,
                                   seam_band_rad)) {
      continue;
    }
    const auto cluster_iterator =
        cluster_indices.find(ClusterKey{sensor.sensor_id, label});
    if (cluster_iterator == cluster_indices.end()) {
      throw std::runtime_error("Segmentation label has no cluster record");
    }
    candidates.push_back(SeamPoint{
        sensor.transform_to_output.apply(sensor.points[point_offset].x,
                                         sensor.points[point_offset].y,
                                         sensor.points[point_offset].z),
        cluster_iterator->second});
  }
  return candidates;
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
}

MultiSensorMergeResult
MultiSensorMerger::merge(const std::vector<SensorSegmentation> &sensors) const {
  MultiSensorMergeResult output;
  output.stats.input_sensors = sensors.size();

  std::unordered_map<ClusterKey, std::size_t, ClusterKeyHash> cluster_indices;
  for (const auto &sensor : sensors) {
    if (sensor.segmentation.labels_by_input.size() != sensor.points.size() ||
        sensor.segmentation.classes_by_input.size() != sensor.points.size()) {
      throw std::runtime_error(
          "Segmentation result size does not match sensor points");
    }
    for (const auto &cluster : sensor.segmentation.clusters) {
      const auto inserted = cluster_indices.emplace(
          ClusterKey{sensor.sensor_id, cluster.label}, cluster_indices.size());
      if (!inserted.second) {
        throw std::runtime_error("Duplicate sensor/local cluster label");
      }
    }
  }
  output.stats.input_clusters = cluster_indices.size();
  DisjointSet disjoint_set(cluster_indices.size());

  const auto threshold_squared =
      config_.maximum_point_distance_m * config_.maximum_point_distance_m;
  for (const auto &seam : config_.seams) {
    const auto &first_sensor = find_sensor(sensors, seam.first_sensor_id);
    const auto &second_sensor = find_sensor(sensors, seam.second_sensor_id);
    const auto first_points = collect_seam_points(
        first_sensor, seam.first_side, config_.seam_band_rad, cluster_indices);
    const auto second_points =
        collect_seam_points(second_sensor, seam.second_side,
                            config_.seam_band_rad, cluster_indices);
    output.stats.seam_candidate_points +=
        first_points.size() + second_points.size();

    std::unordered_map<GridKey, std::vector<std::size_t>, GridKeyHash> grid;
    for (std::size_t index = 0U; index < second_points.size(); ++index) {
      grid[grid_key(second_points[index].position,
                    config_.maximum_point_distance_m)]
          .push_back(index);
    }

    for (const auto &first_point : first_points) {
      const auto key =
          grid_key(first_point.position, config_.maximum_point_distance_m);
      for (std::int64_t dx = -1; dx <= 1; ++dx) {
        for (std::int64_t dy = -1; dy <= 1; ++dy) {
          for (std::int64_t dz = -1; dz <= 1; ++dz) {
            const auto cell =
                grid.find(GridKey{key.x + dx, key.y + dy, key.z + dz});
            if (cell == grid.end()) {
              continue;
            }
            for (const auto second_index : cell->second) {
              const auto &second_point = second_points[second_index];
              const auto delta_x =
                  first_point.position[0] - second_point.position[0];
              const auto delta_y =
                  first_point.position[1] - second_point.position[1];
              const auto delta_z =
                  first_point.position[2] - second_point.position[2];
              const auto distance_squared =
                  delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
              if (distance_squared < threshold_squared) {
                ++output.stats.seam_distance_matches;
                if (disjoint_set.join(first_point.cluster_index,
                                      second_point.cluster_index)) {
                  ++output.stats.cluster_unions;
                }
              }
            }
          }
        }
      }
    }
  }

  std::unordered_map<std::size_t, std::int32_t> labels_by_root;
  for (std::size_t cluster_index = 0U; cluster_index < cluster_indices.size();
       ++cluster_index) {
    const auto root = disjoint_set.find(cluster_index);
    if (labels_by_root.count(root) == 0U) {
      labels_by_root.emplace(root,
                             static_cast<std::int32_t>(labels_by_root.size()));
    }
  }

  std::unordered_map<ClusterKey, std::int32_t, ClusterKeyHash> merged_labels;
  for (const auto &entry : cluster_indices) {
    const auto root = disjoint_set.find(entry.second);
    merged_labels.emplace(entry.first, labels_by_root.at(root));
  }

  std::size_t total_points = 0U;
  for (const auto &sensor : sensors) {
    total_points += sensor.points.size();
  }
  output.points.reserve(total_points);

  for (const auto &sensor : sensors) {
    for (std::size_t input_offset = 0U; input_offset < sensor.points.size();
         ++input_offset) {
      if (sensor.segmentation.classes_by_input[input_offset] ==
          InputPointClass::kInvalid) {
        // Section III-A retains only one return per Range Image pixel.
        // Invalid inputs include the explicitly accounted weaker collision
        // returns and must not reappear in the merged segmented Point Cloud.
        continue;
      }
      const auto &input = sensor.points[input_offset];
      const auto transformed =
          sensor.transform_to_output.apply(input.x, input.y, input.z);
      const auto local_label =
          sensor.segmentation.labels_by_input[input_offset];
      auto merged_label = local_label;
      if (local_label >= 0) {
        merged_label =
            merged_labels.at(ClusterKey{sensor.sensor_id, local_label});
      }
      output.points.push_back(MergedPoint{
          transformed[0], transformed[1], transformed[2], input.intensity,
          input.azimuth, input.elevation, input.range, input.relative_time_s,
          static_cast<std::uint16_t>(input.ring), sensor.sensor_id,
          input.input_index, sensor.segmentation.classes_by_input[input_offset],
          merged_label});
    }
  }

  output.clusters.resize(labels_by_root.size());
  for (std::size_t label = 0U; label < output.clusters.size(); ++label) {
    output.clusters[label].label = static_cast<std::int32_t>(label);
    output.clusters[label].minimum = {std::numeric_limits<double>::infinity(),
                                      std::numeric_limits<double>::infinity(),
                                      std::numeric_limits<double>::infinity()};
    output.clusters[label].maximum = {-std::numeric_limits<double>::infinity(),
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

  output.stats.output_clusters = output.clusters.size();
  return output;
}

} // namespace lidar_detection
