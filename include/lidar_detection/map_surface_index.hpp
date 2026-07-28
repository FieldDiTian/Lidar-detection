#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace lidar_detection {

struct MapSurfaceBounds {
  double min_x{0.0};
  double min_y{0.0};
  double min_z{0.0};
  double max_x{0.0};
  double max_y{0.0};
  double max_z{0.0};
};

struct MapSurfaceIndexStats {
  std::string source_path;
  std::size_t raw_point_count{0U};
  std::size_t downsampled_point_count{0U};
  MapSurfaceBounds raw_bounds;
  double voxel_size_m{0.0};
};

/// A deterministic, owning 2D nearest-neighbor index over a fixed PCD map.
///
/// The input coordinates are consumed exactly as stored. In particular, this
/// class deliberately performs no datum conversion or re-anchoring: the
/// Laguna master map is already expressed in the TTL/map frame. Z is retained
/// only for raw-map statistics and is set to zero before downsampling and
/// indexing so nearest_xy_distance() is strictly planar.
class MapSurfaceIndex {
public:
  MapSurfaceIndex();
  ~MapSurfaceIndex();

  MapSurfaceIndex(MapSurfaceIndex &&) noexcept;
  MapSurfaceIndex &operator=(MapSurfaceIndex &&) noexcept;

  MapSurfaceIndex(const MapSurfaceIndex &) = delete;
  MapSurfaceIndex &operator=(const MapSurfaceIndex &) = delete;

  /// Load and index a PCD file.
  ///
  /// Throws std::invalid_argument for an empty path, an invalid voxel size, or
  /// coordinates outside small_gicp's supported voxel range. Throws
  /// std::runtime_error when the PCD cannot be read, is empty, or contains any
  /// non-finite XYZ coordinate. A failed reload leaves any previously loaded
  /// index intact.
  void load(const std::string &pcd_path, double voxel_size_m);

  [[nodiscard]] bool loaded() const noexcept;
  [[nodiscard]] const MapSurfaceIndexStats &stats() const noexcept;

  /// Return the Euclidean distance in the XY plane to the indexed map.
  ///
  /// Throws std::logic_error before a successful load and
  /// std::invalid_argument for a non-finite query.
  [[nodiscard]] double nearest_xy_distance(double x, double y) const;

private:
  struct Impl;

  std::unique_ptr<Impl> impl_;
  MapSurfaceIndexStats stats_;
};

} // namespace lidar_detection
