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
  /// Arithmetic mean of the cluster points' capture-time offsets relative to
  /// the common Stage A output/header reference stamp.
  double mean_relative_time_s{0.0};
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
  /// Continuous boundary-evidence center used only after the paper-aligned
  /// hard-corner fit has completed heading selection and duplicate removal.
  Point2d soft_boundary_center;
  double yaw{0.0};
  double length{0.0};
  double width{0.0};
  std::size_t inlier_count{0U};
  double mean_outside_squared_m2{std::numeric_limits<double>::infinity()};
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
  /// Capture-time offset of the source cluster relative to this frame's
  /// common Stage B output/header reference stamp.
  double measurement_time_offset_s{0.0};
  Pose2d pose_in_base;
  Pose2d pose_in_map;
  Point2d soft_boundary_center_in_base;
  HeadingSource heading_source{HeadingSource::kReference};
  /// True when a strong variance-selected vehicle-scale fit kept the
  /// point-cloud-only soft fixed-rectangle center but deliberately skipped
  /// the frozen polar calibration, whose development support was
  /// REF-dominant.
  bool strong_variance_bias_bypassed{false};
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

  /// Laguna operational-range adapter. Section III-B does not define
  /// a detection-range cutoff. Runtime applies this symmetric radial limit to
  /// the unmodified cluster XY centroid before convex-hull/MBR work. It is not
  /// a front/rear/side target-count policy.
  double maximum_operating_range_m{100.0};

  double track_margin_m{0.0};
  double fixed_rectangle_inlier_margin_m{0.0};
  double variance_search_step_rad{0.017453292519943295}; // one degree

  /// Laguna robustness extension for clusters whose extreme XY MBR is only
  /// slightly longer than the known body. Both projected 2%-98% spans must
  /// still fit the nominal vehicle and the untrimmed MBR retains a hard cap.
  bool robust_size_gate_enabled{true};
  double robust_size_trim_fraction{0.02};
  double robust_size_hard_cap_scale{1.10};

  /// `/localization/global/odom` is map->cg while Stage A points are in
  /// base_link/rear-axle coordinates.
  double ego_rear_to_cg_x_m{1.248};

  /// Laguna operational correction fitted offline against `/transponder/in`.
  /// Runtime evaluation remains point-cloud-only: the frozen model consumes
  /// only the current detection's soft boundary center in base_link.
  bool soft_boundary_center_enabled{true};
  bool offline_reference_bias_correction_enabled{true};
  double center_bias_min_range_m{12.0};
  double center_bias_max_range_m{100.0};
  double radial_bias_intercept_m{-0.9048396155951788};
  double radial_bias_slope{0.007439964410256283};
  double tangential_bias_intercept_m{-0.11638297193265519};
  double tangential_bias_slope{0.02439289343425735};

  /// Applicability guard for the frozen polar center calibration. A
  /// vehicle-scale cluster for which the variance heading wins Equation (5)
  /// by a material fraction keeps the selected soft fixed-W/L center without
  /// applying the REF-dominant calibration. The decision is per-frame and
  /// consumes only Stage B evidence; no GT, target ID, or history is used.
  bool strong_variance_bias_bypass_enabled{true};
  std::size_t strong_variance_bias_bypass_minimum_point_count{100U};
  double strong_variance_bias_bypass_minimum_gap_ratio{0.05};
  double strong_variance_bias_bypass_minimum_observed_length_m{2.0};
  double strong_variance_bias_bypass_minimum_observed_width_m{1.0};
};

struct VehiclePoseEstimationStats {
  std::size_t input_clusters{0U};
  std::size_t rejected_too_few_points{0U};
  std::size_t rejected_non_finite{0U};
  std::size_t rejected_operating_range{0U};
  std::size_t rejected_size{0U};
  std::size_t accepted_robust_size{0U};
  std::size_t rejected_track{0U};
  std::size_t rejected_pose_fit{0U};
  std::size_t reference_selected{0U};
  std::size_t variance_selected{0U};
  std::size_t ego_footprint_candidates{0U};
  std::size_t ego_footprint_filtered{0U};
  std::size_t duplicate_suppression_candidates{0U};
  std::size_t duplicate_suppressed{0U};
  std::size_t final_pose_duplicate_suppression_candidates{0U};
  std::size_t final_pose_duplicate_suppressed{0U};
  std::size_t soft_boundary_centers_applied{0U};
  std::size_t offline_reference_bias_corrections_applied{0U};
  std::size_t strong_variance_bias_bypasses{0U};
  double operational_center_shift_sum_m{0.0};
  double operational_center_shift_max_m{0.0};
};

struct VehiclePoseEstimationResult {
  std::vector<VehicleDetection2d> detections;
  VehiclePoseEstimationStats stats;
};

double wrap_angle(double angle);
double axial_angle_distance(double first, double second);

MinimumBoundingRectangle2d
minimum_bounding_rectangle(const std::vector<Point2d> &points);

VarianceHeadingFit
variance_minimizing_heading(const std::vector<Point2d> &points,
                            double search_step_rad);

FixedRectangleFit place_fixed_rectangle(const std::vector<Point2d> &points,
                                        double yaw, double length_m,
                                        double width_m, double inlier_margin_m);

/// Longest lower/upper-quantile span in axes aligned with `yaw`. Quantiles use
/// NumPy-compatible linear interpolation at (n-1)*q.
double trimmed_longest_planar_span(const std::vector<Point2d> &points,
                                   double yaw, double trim_fraction);

/// Intersection-over-union of two fixed planar vehicle footprints.
double oriented_vehicle_iou(const Pose2d &first, const Pose2d &second,
                            double length_m, double width_m);

/// Remove detections whose fixed planar footprint overlaps the ego footprint.
/// All poses are expressed in base_link. A detection is removed only when its
/// oriented IoU is strictly greater than `oriented_iou_threshold`; retained
/// detections preserve their input order.
std::vector<VehicleDetection2d> filter_ego_footprint_overlaps(
    const std::vector<VehicleDetection2d> &detections,
    const Pose2d &ego_footprint_pose_in_base, double length_m, double width_m,
    double oriented_iou_threshold,
    std::size_t *filtered_count = nullptr);

/// Deterministic greedy NMS over fixed planar vehicle footprints. Quality is
/// ordered by point/inlier support and then by stable Stage B evidence fields;
/// retained detections are returned in their original cluster order.
std::vector<VehicleDetection2d>
suppress_duplicate_detections(const std::vector<VehicleDetection2d> &detections,
                              double length_m, double width_m,
                              double oriented_iou_threshold,
                              std::size_t *suppressed_count = nullptr);

/// Paper Section III-B estimator. `map_nearest_xy_distance` must query the
/// already TTL-native Laguna master map. No datum transform is performed here.
class VehiclePoseEstimator {
public:
  using MapDistanceFunction = std::function<double(double map_x, double map_y)>;

  VehiclePoseEstimator(VehiclePoseEstimationConfig config,
                       const TrackSurfaceModel *track_surface,
                       MapDistanceFunction map_nearest_xy_distance);

  [[nodiscard]] const VehiclePoseEstimationConfig &config() const noexcept;

  [[nodiscard]] VehiclePoseEstimationResult
  estimate(const std::vector<ClusterObservation> &clusters,
           const Pose2d &ego_cg_pose_in_map) const;

  /// Finalize retained detections after hard-pose oriented-IoU NMS. The soft
  /// boundary center is applied to every retained detection. Frozen bias
  /// coefficients use a smooth origin ramp and clamp their fitted range at the
  /// validated bounds, avoiding discontinuous position/velocity output. No
  /// ground-truth data is accepted by this API.
  [[nodiscard]] std::size_t finalize_retained_detections(
      std::vector<VehicleDetection2d> &detections,
      const Pose2d &ego_cg_pose_in_map) const;

private:
  VehiclePoseEstimationConfig config_;
  const TrackSurfaceModel *track_surface_{nullptr};
  MapDistanceFunction map_nearest_xy_distance_;
};

} // namespace lidar_detection
