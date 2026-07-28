#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace lidar_detection {

struct Point3d {
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

struct Point2d {
  double x{0.0};
  double y{0.0};
};

struct Pose2d {
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

struct ClusterObservation {
  std::int32_t label{-1};
  std::vector<Point3d> points;
};

struct MinimumBoundingRectangle2d {
  bool valid{false};
  Point2d center;
  double yaw{0.0};
  double length{0.0};
  double width{0.0};
  double area{0.0};
};

struct FixedRectangleFit {
  bool valid{false};
  Point2d center;
  double yaw{0.0};
  double length{0.0};
  double width{0.0};
  std::size_t inlier_count{0U};
  double mean_outside_squared_m2{
      std::numeric_limits<double>::infinity()};
  double mean_edge_distance_m{std::numeric_limits<double>::infinity()};
};

struct VarianceHeadingFit {
  bool valid{false};
  double yaw{0.0};
  double score{-std::numeric_limits<double>::infinity()};
};

struct TrackProjection {
  bool valid{false};
  std::size_t index{0U};
  Point2d center;
  double tangent_yaw{0.0};
  double half_width_m{0.0};
  double signed_lateral_m{0.0};
  double center_distance_m{std::numeric_limits<double>::infinity()};
  bool inside{false};
};

/// Directed Laguna track-surface model derived from the paired left/right
/// `/bmp` boundaries. The fixed PCD remains the geometric map authority; these
/// paths provide the semantic "inside the track" information that a raw XYZ
/// map does not encode.
class TrackSurfaceModel {
public:
  void set_boundaries(const std::vector<Point2d> &left,
                      const std::vector<Point2d> &right);

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool closed() const noexcept;
  [[nodiscard]] TrackProjection project(const Point2d &point,
                                        double margin_m) const;
  [[nodiscard]] const std::vector<Point2d> &centerline() const noexcept;

private:
  struct SpatialIndex;

  std::vector<Point2d> left_;
  std::vector<Point2d> right_;
  std::vector<Point2d> centerline_;
  std::vector<double> tangent_yaw_;
  std::vector<double> half_width_m_;
  std::shared_ptr<const SpatialIndex> spatial_index_;
  bool closed_{false};
};

enum class HeadingSource : std::uint8_t {
  kReference = 0U,
  kVariance = 1U,
};

struct VehicleDetection2d {
  std::int32_t cluster_label{-1};
  Pose2d pose_in_base;
  Pose2d pose_in_map;
  HeadingSource heading_source{HeadingSource::kReference};
  std::size_t point_count{0U};
  std::size_t reference_inliers{0U};
  std::size_t variance_inliers{0U};
  double variance_score{-std::numeric_limits<double>::infinity()};
  double observed_length_m{0.0};
  double observed_width_m{0.0};
  double map_support_distance_m{std::numeric_limits<double>::infinity()};
  double track_lateral_m{0.0};
  double track_half_width_m{0.0};
};

struct VehiclePoseEstimationConfig {
  /// Operational AV-24 body prior. It is configurable because the Laguna
  /// metadata does not provide a surveyed full-body length/width.
  double vehicle_length_m{4.8666334};
  double vehicle_width_m{2.0241857};

  double track_margin_m{0.0};
  double fixed_rectangle_inlier_margin_m{0.0};
  double variance_search_step_rad{0.017453292519943295}; // one degree

  /// `/localization/global/odom` is map->cg while Stage A points are in
  /// base_link/rear-axle coordinates.
  double ego_rear_to_cg_x_m{1.248};
};

struct VehiclePoseEstimationStats {
  std::size_t input_clusters{0U};
  std::size_t rejected_too_few_points{0U};
  std::size_t rejected_non_finite{0U};
  std::size_t rejected_size{0U};
  std::size_t rejected_track{0U};
  std::size_t rejected_pose_fit{0U};
  std::size_t reference_selected{0U};
  std::size_t variance_selected{0U};
};

struct VehiclePoseEstimationResult {
  std::vector<VehicleDetection2d> detections;
  VehiclePoseEstimationStats stats;
};

double wrap_angle(double angle);
double axial_angle_distance(double first, double second);

MinimumBoundingRectangle2d
minimum_bounding_rectangle(const std::vector<Point2d> &points);

VarianceHeadingFit variance_minimizing_heading(
    const std::vector<Point2d> &points, double search_step_rad);

FixedRectangleFit place_fixed_rectangle(const std::vector<Point2d> &points,
                                        double yaw, double length_m,
                                        double width_m,
                                        double inlier_margin_m);

/// Paper Section III-B estimator. `map_nearest_xy_distance` must query the
/// already TTL-native Laguna master map. No datum transform is performed here.
class VehiclePoseEstimator {
public:
  using MapDistanceFunction =
      std::function<double(double map_x, double map_y)>;

  VehiclePoseEstimator(VehiclePoseEstimationConfig config,
                       const TrackSurfaceModel *track_surface,
                       MapDistanceFunction map_nearest_xy_distance);

  [[nodiscard]] const VehiclePoseEstimationConfig &config() const noexcept;

  [[nodiscard]] VehiclePoseEstimationResult
  estimate(const std::vector<ClusterObservation> &clusters,
           const Pose2d &ego_cg_pose_in_map) const;

private:
  VehiclePoseEstimationConfig config_;
  const TrackSurfaceModel *track_surface_{nullptr};
  MapDistanceFunction map_nearest_xy_distance_;
};

} // namespace lidar_detection
