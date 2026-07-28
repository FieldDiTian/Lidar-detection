#include "lidar_detection/map_surface_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <Eigen/Core>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/pcl/pcl_point_traits.hpp>
#include <small_gicp/util/downsampling.hpp>

namespace lidar_detection {
namespace {

using Point = pcl::PointXYZ;
using PointCloud = pcl::PointCloud<Point>;
using KdTree = small_gicp::KdTree<PointCloud>;

constexpr double kMinimumVoxelCoordinate = -1048576.0;
constexpr double kMaximumVoxelCoordinate = 1048575.0;

bool finite(double value) { return std::isfinite(value); }

void validateVoxelCoordinate(double coordinate, double voxel_size_m,
                             const std::string &axis_name) {
  const double scaled = coordinate / voxel_size_m;
  if (!finite(scaled)) {
    throw std::invalid_argument("map " + axis_name +
                                " coordinate cannot be represented at the "
                                "requested voxel size");
  }

  const double voxel_coordinate = std::floor(scaled);
  if (voxel_coordinate < kMinimumVoxelCoordinate ||
      voxel_coordinate > kMaximumVoxelCoordinate) {
    throw std::invalid_argument(
        "map " + axis_name +
        " coordinate is outside small_gicp's 21-bit voxel range");
  }
}

MapSurfaceBounds computeBoundsAndValidate(const PointCloud &cloud) {
  if (cloud.empty()) {
    throw std::runtime_error("fixed map PCD contains no points");
  }

  const Point &first = cloud.front();
  if (!finite(first.x) || !finite(first.y) || !finite(first.z)) {
    throw std::runtime_error("fixed map PCD contains non-finite XYZ");
  }

  MapSurfaceBounds bounds;
  bounds.min_x = first.x;
  bounds.min_y = first.y;
  bounds.min_z = first.z;
  bounds.max_x = first.x;
  bounds.max_y = first.y;
  bounds.max_z = first.z;

  for (const Point &point : cloud) {
    if (!finite(point.x) || !finite(point.y) || !finite(point.z)) {
      throw std::runtime_error("fixed map PCD contains non-finite XYZ");
    }
    bounds.min_x = std::min(bounds.min_x, static_cast<double>(point.x));
    bounds.min_y = std::min(bounds.min_y, static_cast<double>(point.y));
    bounds.min_z = std::min(bounds.min_z, static_cast<double>(point.z));
    bounds.max_x = std::max(bounds.max_x, static_cast<double>(point.x));
    bounds.max_y = std::max(bounds.max_y, static_cast<double>(point.y));
    bounds.max_z = std::max(bounds.max_z, static_cast<double>(point.z));
  }

  return bounds;
}

void flattenForPlanarIndex(PointCloud &cloud, double voxel_size_m) {
  for (Point &point : cloud) {
    validateVoxelCoordinate(point.x, voxel_size_m, "x");
    validateVoxelCoordinate(point.y, voxel_size_m, "y");
    point.z = 0.0F;
  }
  cloud.is_dense = true;
}

} // namespace

struct MapSurfaceIndex::Impl {
  explicit Impl(std::shared_ptr<const PointCloud> points)
      : tree(std::move(points)) {}

  KdTree tree;
};

MapSurfaceIndex::MapSurfaceIndex() = default;
MapSurfaceIndex::~MapSurfaceIndex() = default;
MapSurfaceIndex::MapSurfaceIndex(MapSurfaceIndex &&) noexcept = default;
MapSurfaceIndex &
MapSurfaceIndex::operator=(MapSurfaceIndex &&) noexcept = default;

void MapSurfaceIndex::load(const std::string &pcd_path, double voxel_size_m) {
  if (pcd_path.empty()) {
    throw std::invalid_argument("fixed map PCD path must not be empty");
  }
  if (!finite(voxel_size_m) || voxel_size_m <= 0.0) {
    throw std::invalid_argument(
        "map voxel size must be finite and strictly positive");
  }

  MapSurfaceIndexStats candidate_stats;
  std::shared_ptr<PointCloud> downsampled;
  {
    PointCloud raw;
    if (pcl::io::loadPCDFile<Point>(pcd_path, raw) < 0) {
      throw std::runtime_error("failed to load fixed map PCD: " + pcd_path);
    }

    candidate_stats.source_path = pcd_path;
    candidate_stats.raw_point_count = raw.size();
    candidate_stats.raw_bounds = computeBoundsAndValidate(raw);
    candidate_stats.voxel_size_m = voxel_size_m;

    // Reuse the loaded storage rather than duplicating the 32-million-point
    // Laguna map. Raw Z bounds were captured above; the actual index is 2D.
    flattenForPlanarIndex(raw, voxel_size_m);
    downsampled = small_gicp::voxelgrid_sampling(raw, voxel_size_m);
  }

  if (!downsampled || downsampled->empty()) {
    throw std::runtime_error("fixed map produced an empty planar voxel index");
  }

  for (Point &point : *downsampled) {
    if (!finite(point.x) || !finite(point.y)) {
      throw std::runtime_error("fixed map produced a non-finite planar voxel");
    }
    point.z = 0.0F;
  }
  downsampled->is_dense = true;

  candidate_stats.downsampled_point_count = downsampled->size();
  // small_gicp initially sizes its output to the raw point count. Compact it
  // before building the tree so the owning production index does not retain
  // that unused capacity.
  auto compacted = std::make_shared<PointCloud>();
  PointCloud::VectorType compact_points(downsampled->points.begin(),
                                        downsampled->points.end());
  compacted->points.swap(compact_points);
  compacted->width = downsampled->width;
  compacted->height = downsampled->height;
  compacted->is_dense = true;
  downsampled.reset();

  std::shared_ptr<const PointCloud> indexed_points = std::move(compacted);
  auto candidate_impl = std::make_unique<Impl>(std::move(indexed_points));

  impl_ = std::move(candidate_impl);
  stats_ = std::move(candidate_stats);
}

bool MapSurfaceIndex::loaded() const noexcept { return impl_ != nullptr; }

const MapSurfaceIndexStats &MapSurfaceIndex::stats() const noexcept {
  return stats_;
}

double MapSurfaceIndex::nearest_xy_distance(double x, double y) const {
  if (!impl_) {
    throw std::logic_error("fixed map index has not been loaded");
  }
  if (!finite(x) || !finite(y)) {
    throw std::invalid_argument("map nearest-neighbor query must be finite");
  }

  const Eigen::Vector4d query{x, y, 0.0, 1.0};
  std::size_t nearest_index = 0U;
  double squared_distance = std::numeric_limits<double>::quiet_NaN();
  const std::size_t found = impl_->tree.nearest_neighbor_search(
      query, &nearest_index, &squared_distance);
  if (found != 1U || !finite(squared_distance) || squared_distance < 0.0) {
    throw std::runtime_error(
        "fixed map nearest-neighbor search returned no valid result");
  }

  return std::sqrt(squared_distance);
}

} // namespace lidar_detection
