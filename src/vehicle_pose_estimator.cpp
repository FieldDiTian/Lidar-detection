#include "lidar_detection/vehicle_pose_estimator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <boost/geometry.hpp>
#include <boost/geometry/index/rtree.hpp>

namespace lidar_detection {
namespace {

namespace bg = boost::geometry;
namespace bgi = boost::geometry::index;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kEpsilon = 1.0e-12;
constexpr double kPolygonIndexTolerance = 1.0e-6;

using BoostPoint = bg::model::point<double, 2, bg::cs::cartesian>;
using BoostSegment = bg::model::segment<BoostPoint>;
using IndexedSegment = std::pair<BoostSegment, std::size_t>;
using SegmentTree = bgi::rtree<IndexedSegment, bgi::quadratic<16>>;

BoostPoint boost_point(const Point2d &point) {
  return BoostPoint{point.x, point.y};
}

BoostSegment boost_segment(const Point2d &first, const Point2d &second) {
  return BoostSegment{boost_point(first), boost_point(second)};
}

bool finite(const Point2d &point) {
  return std::isfinite(point.x) && std::isfinite(point.y);
}

bool finite(const Point3d &point) {
  return std::isfinite(point.x) && std::isfinite(point.y) &&
         std::isfinite(point.z);
}

double squared_distance(const Point2d &first, const Point2d &second) {
  const double dx = first.x - second.x;
  const double dy = first.y - second.y;
  return dx * dx + dy * dy;
}

bool point_on_segment(const Point2d &point, const Point2d &first,
                      const Point2d &second) {
  const double dx = second.x - first.x;
  const double dy = second.y - first.y;
  const double length_squared = dx * dx + dy * dy;
  if (length_squared <= kEpsilon) {
    return squared_distance(point, first) <= kEpsilon;
  }
  const double cross_value =
      (point.x - first.x) * dy - (point.y - first.y) * dx;
  if (cross_value * cross_value > kEpsilon * length_squared) {
    return false;
  }
  const double projection = (point.x - first.x) * dx + (point.y - first.y) * dy;
  return projection >= -kEpsilon && projection <= length_squared + kEpsilon;
}

bool point_in_polygon_indexed(const Point2d &point,
                              const std::vector<Point2d> &polygon,
                              const SegmentTree &segments,
                              const Point2d &minimum, const Point2d &maximum) {
  if (polygon.size() < 3U || point.x < minimum.x - kPolygonIndexTolerance ||
      point.x > maximum.x + kPolygonIndexTolerance ||
      point.y < minimum.y - kPolygonIndexTolerance ||
      point.y > maximum.y + kPolygonIndexTolerance) {
    return false;
  }

  // The original ray-crossing predicate only needs polygon edges whose
  // bounding boxes intersect the horizontal ray to +X. Querying those edges
  // from the R-tree preserves the exact predicate while avoiding a complete
  // scan of the 3600-point Laguna boundary for every cluster.
  const bg::model::box<BoostPoint> ray_box{
      BoostPoint{point.x - kPolygonIndexTolerance,
                 point.y - kPolygonIndexTolerance},
      BoostPoint{maximum.x + kPolygonIndexTolerance,
                 point.y + kPolygonIndexTolerance}};
  std::vector<IndexedSegment> candidates;
  segments.query(bgi::intersects(ray_box), std::back_inserter(candidates));

  bool inside = false;
  for (const auto &candidate : candidates) {
    const std::size_t current = candidate.second;
    const std::size_t previous =
        current == 0U ? polygon.size() - 1U : current - 1U;
    const auto &first = polygon[previous];
    const auto &second = polygon[current];
    if (point_on_segment(point, first, second)) {
      return true;
    }
    const bool crosses = (first.y > point.y) != (second.y > point.y);
    if (!crosses) {
      continue;
    }
    const double crossing_x = first.x + (point.y - first.y) *
                                            (second.x - first.x) /
                                            (second.y - first.y);
    if (point.x < crossing_x) {
      inside = !inside;
    }
  }
  return inside;
}

double cross(const Point2d &origin, const Point2d &first,
             const Point2d &second) {
  return (first.x - origin.x) * (second.y - origin.y) -
         (first.y - origin.y) * (second.x - origin.x);
}

std::vector<Point2d> convex_hull(std::vector<Point2d> points) {
  std::sort(points.begin(), points.end(),
            [](const auto &first, const auto &second) {
              return std::tie(first.x, first.y) < std::tie(second.x, second.y);
            });
  points.erase(std::unique(points.begin(), points.end(),
                           [](const auto &first, const auto &second) {
                             return std::abs(first.x - second.x) <= kEpsilon &&
                                    std::abs(first.y - second.y) <= kEpsilon;
                           }),
               points.end());
  if (points.size() <= 2U) {
    return points;
  }

  std::vector<Point2d> hull;
  hull.reserve(points.size() * 2U);
  for (const auto &point : points) {
    while (hull.size() >= 2U &&
           cross(hull[hull.size() - 2U], hull.back(), point) <= 0.0) {
      hull.pop_back();
    }
    hull.push_back(point);
  }
  const auto lower_size = hull.size();
  for (auto iterator = points.rbegin() + 1; iterator != points.rend();
       ++iterator) {
    while (hull.size() > lower_size &&
           cross(hull[hull.size() - 2U], hull.back(), *iterator) <= 0.0) {
      hull.pop_back();
    }
    hull.push_back(*iterator);
  }
  hull.pop_back();
  return hull;
}

double population_variance(const std::vector<double> &values) {
  if (values.empty()) {
    return std::numeric_limits<double>::infinity();
  }
  if (values.size() == 1U) {
    return 0.0;
  }
  const double mean =
      std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  double sum = 0.0;
  for (const double value : values) {
    const double difference = value - mean;
    sum += difference * difference;
  }
  return sum / values.size();
}

double normalize_axial_near(double angle, double reference) {
  double candidate = wrap_angle(angle);
  while (candidate - reference > kHalfPi) {
    candidate -= kPi;
  }
  while (candidate - reference < -kHalfPi) {
    candidate += kPi;
  }
  return wrap_angle(candidate);
}

Point2d base_to_map(const Point2d &point_in_base,
                    const Pose2d &ego_cg_pose_in_map, double rear_to_cg_x_m) {
  const double cosine = std::cos(ego_cg_pose_in_map.yaw);
  const double sine = std::sin(ego_cg_pose_in_map.yaw);
  const double x_from_cg = point_in_base.x - rear_to_cg_x_m;
  return Point2d{
      ego_cg_pose_in_map.x + cosine * x_from_cg - sine * point_in_base.y,
      ego_cg_pose_in_map.y + sine * x_from_cg + cosine * point_in_base.y};
}

std::array<Point2d, 4U> rectangle_corners(const Pose2d &pose, double length_m,
                                          double width_m) {
  const double cosine = std::cos(pose.yaw);
  const double sine = std::sin(pose.yaw);
  const double half_length = 0.5 * length_m;
  const double half_width = 0.5 * width_m;
  const auto transform = [&](double longitudinal, double lateral) {
    return Point2d{pose.x + cosine * longitudinal - sine * lateral,
                   pose.y + sine * longitudinal + cosine * lateral};
  };
  return {
      transform(-half_length, -half_width),
      transform(half_length, -half_width),
      transform(half_length, half_width),
      transform(-half_length, half_width),
  };
}

Point2d line_intersection(const Point2d &start, const Point2d &end,
                          const Point2d &first, const Point2d &second) {
  const double direction_x = end.x - start.x;
  const double direction_y = end.y - start.y;
  const double edge_x = second.x - first.x;
  const double edge_y = second.y - first.y;
  const double denominator = direction_x * edge_y - direction_y * edge_x;
  if (std::abs(denominator) < 1.0e-14) {
    return end;
  }
  const double fraction =
      ((first.x - start.x) * edge_y - (first.y - start.y) * edge_x) /
      denominator;
  return Point2d{start.x + fraction * direction_x,
                 start.y + fraction * direction_y};
}

std::vector<Point2d>
clip_convex_polygon(std::vector<Point2d> subject,
                    const std::array<Point2d, 4U> &clipper) {
  constexpr double kInsideTolerance = 1.0e-10;
  for (std::size_t edge = 0U; edge < clipper.size(); ++edge) {
    const auto &first = clipper[edge];
    const auto &second = clipper[(edge + 1U) % clipper.size()];
    const auto input = std::move(subject);
    subject.clear();
    if (input.empty()) {
      break;
    }
    auto start = input.back();
    bool start_inside = cross(first, second, start) >= -kInsideTolerance;
    for (const auto &end : input) {
      const bool end_inside = cross(first, second, end) >= -kInsideTolerance;
      if (end_inside) {
        if (!start_inside) {
          subject.push_back(line_intersection(start, end, first, second));
        }
        subject.push_back(end);
      } else if (start_inside) {
        subject.push_back(line_intersection(start, end, first, second));
      }
      start = end;
      start_inside = end_inside;
    }
  }
  return subject;
}

double polygon_area(const std::vector<Point2d> &polygon) {
  if (polygon.size() < 3U) {
    return 0.0;
  }
  double doubled_area = 0.0;
  for (std::size_t index = 0U; index < polygon.size(); ++index) {
    const auto &first = polygon[index];
    const auto &second = polygon[(index + 1U) % polygon.size()];
    doubled_area += first.x * second.y - first.y * second.x;
  }
  return 0.5 * std::abs(doubled_area);
}

double finite_or(double value, double fallback) {
  return std::isfinite(value) ? value : fallback;
}

double linear_quantile(std::vector<double> values, double probability) {
  const double position =
      probability * static_cast<double>(values.size() - 1U);
  const auto lower = static_cast<std::size_t>(std::floor(position));
  const auto upper = static_cast<std::size_t>(std::ceil(position));
  std::nth_element(values.begin(), values.begin() + lower, values.end());
  const double lower_value = values[lower];
  if (lower == upper) {
    return lower_value;
  }
  std::nth_element(values.begin(), values.begin() + upper, values.end());
  const double upper_value = values[upper];
  const double fraction = position - static_cast<double>(lower);
  return lower_value + fraction * (upper_value - lower_value);
}

void validate_config(const VehiclePoseEstimationConfig &config) {
  const std::array<double, 4U> positive_values{
      config.vehicle_length_m, config.vehicle_width_m,
      config.maximum_operating_range_m, config.variance_search_step_rad};
  if (!std::all_of(
          positive_values.begin(), positive_values.end(),
          [](double value) { return std::isfinite(value) && value > 0.0; })) {
    throw std::invalid_argument(
        "vehicle pose estimation parameters must be finite and positive");
  }
  if (!std::isfinite(config.track_margin_m) || config.track_margin_m < 0.0 ||
      !std::isfinite(config.fixed_rectangle_inlier_margin_m) ||
      config.fixed_rectangle_inlier_margin_m < 0.0 ||
      !std::isfinite(config.robust_size_trim_fraction) ||
      !std::isfinite(config.robust_size_hard_cap_scale) ||
      !std::isfinite(config.ego_rear_to_cg_x_m) ||
      !std::isfinite(config.center_bias_min_range_m) ||
      !std::isfinite(config.center_bias_max_range_m) ||
      !std::isfinite(config.radial_bias_intercept_m) ||
      !std::isfinite(config.radial_bias_slope) ||
      !std::isfinite(config.tangential_bias_intercept_m) ||
      !std::isfinite(config.tangential_bias_slope) ||
      !std::isfinite(config.strong_variance_bias_bypass_minimum_gap_ratio) ||
      !std::isfinite(
          config.strong_variance_bias_bypass_minimum_observed_length_m) ||
      !std::isfinite(
          config.strong_variance_bias_bypass_minimum_observed_width_m)) {
    throw std::invalid_argument(
        "margins, CG offset, and center-bias parameters must be finite");
  }
  if (config.variance_search_step_rad >= kHalfPi) {
    throw std::invalid_argument(
        "variance_search_step_rad must be smaller than pi/2");
  }
  if (config.robust_size_trim_fraction <= 0.0 ||
      config.robust_size_trim_fraction >= 0.5 ||
      config.robust_size_hard_cap_scale <= 1.0) {
    throw std::invalid_argument(
        "robust size trim must be in (0,0.5) and hard cap above one");
  }
  if (config.center_bias_min_range_m <= 0.0 ||
      config.center_bias_max_range_m <= config.center_bias_min_range_m) {
    throw std::invalid_argument(
        "center-bias range must be positive and strictly increasing");
  }
  if (config.strong_variance_bias_bypass_minimum_point_count == 0U ||
      config.strong_variance_bias_bypass_minimum_gap_ratio < 0.0 ||
      config.strong_variance_bias_bypass_minimum_gap_ratio > 1.0 ||
      config.strong_variance_bias_bypass_minimum_observed_length_m <= 0.0 ||
      config.strong_variance_bias_bypass_minimum_observed_width_m <= 0.0) {
    throw std::invalid_argument(
        "strong-variance bias-bypass thresholds are invalid");
  }
  if (config.offline_reference_bias_correction_enabled &&
      !config.soft_boundary_center_enabled) {
    throw std::invalid_argument(
        "offline-reference bias requires the soft boundary center");
  }
}

} // namespace

struct TrackSurfaceModel::SpatialIndex {
  SegmentTree centerline_segments;
  SegmentTree left_segments;
  SegmentTree right_segments;
  Point2d left_minimum;
  Point2d left_maximum;
  Point2d right_minimum;
  Point2d right_maximum;
};

double wrap_angle(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

double axial_angle_distance(double first, double second) {
  const double difference = std::abs(wrap_angle(first - second));
  return std::min(difference, kPi - difference);
}

void TrackSurfaceModel::set_boundaries(const std::vector<Point2d> &left,
                                       const std::vector<Point2d> &right) {
  if (left.size() != right.size() || left.size() < 3U) {
    throw std::invalid_argument(
        "track boundaries must have the same size and at least three points");
  }
  const auto finite_point = [](const Point2d &point) { return finite(point); };
  if (!std::all_of(left.begin(), left.end(), finite_point) ||
      !std::all_of(right.begin(), right.end(), finite_point)) {
    throw std::invalid_argument("track boundaries contain non-finite points");
  }

  left_ = left;
  right_ = right;
  centerline_.resize(left.size());
  half_width_m_.resize(left.size());
  for (std::size_t index = 0U; index < left.size(); ++index) {
    centerline_[index] = Point2d{0.5 * (left[index].x + right[index].x),
                                 0.5 * (left[index].y + right[index].y)};
    half_width_m_[index] =
        0.5 * std::sqrt(squared_distance(left[index], right[index]));
    if (!(half_width_m_[index] > 0.0)) {
      throw std::invalid_argument("track boundary width must be positive");
    }
  }

  const double endpoint_spacing =
      std::sqrt(squared_distance(centerline_.front(), centerline_.back()));
  std::vector<double> neighbor_spacing;
  neighbor_spacing.reserve(centerline_.size() - 1U);
  for (std::size_t index = 1U; index < centerline_.size(); ++index) {
    neighbor_spacing.push_back(std::sqrt(
        squared_distance(centerline_[index - 1U], centerline_[index])));
  }
  const auto middle = neighbor_spacing.begin() +
                      static_cast<std::ptrdiff_t>(neighbor_spacing.size() / 2U);
  std::nth_element(neighbor_spacing.begin(), middle, neighbor_spacing.end());
  const double median_spacing = *middle;
  closed_ = endpoint_spacing <= std::max(1.5 * median_spacing, 5.0);

  tangent_yaw_.resize(centerline_.size());
  for (std::size_t index = 0U; index < centerline_.size(); ++index) {
    const std::size_t previous =
        index == 0U ? (closed_ ? centerline_.size() - 1U : 0U) : index - 1U;
    const std::size_t next = index + 1U == centerline_.size()
                                 ? (closed_ ? 0U : centerline_.size() - 1U)
                                 : index + 1U;
    const double dx = centerline_[next].x - centerline_[previous].x;
    const double dy = centerline_[next].y - centerline_[previous].y;
    if (std::hypot(dx, dy) <= kEpsilon) {
      throw std::invalid_argument("track centerline has a degenerate tangent");
    }
    tangent_yaw_[index] = std::atan2(dy, dx);
  }

  auto index = std::make_shared<SpatialIndex>();
  std::vector<IndexedSegment> centerline_segments;
  std::vector<IndexedSegment> left_segments;
  std::vector<IndexedSegment> right_segments;
  const std::size_t centerline_segment_count =
      closed_ ? centerline_.size() : centerline_.size() - 1U;
  centerline_segments.reserve(centerline_segment_count);
  for (std::size_t segment = 0U; segment < centerline_segment_count;
       ++segment) {
    const std::size_t next = (segment + 1U) % centerline_.size();
    centerline_segments.emplace_back(
        boost_segment(centerline_[segment], centerline_[next]), segment);
  }
  left_segments.reserve(left_.size());
  right_segments.reserve(right_.size());
  for (std::size_t current = 0U; current < left_.size(); ++current) {
    const std::size_t previous =
        current == 0U ? left_.size() - 1U : current - 1U;
    left_segments.emplace_back(boost_segment(left_[previous], left_[current]),
                               current);
    right_segments.emplace_back(
        boost_segment(right_[previous], right_[current]), current);
  }
  index->centerline_segments =
      SegmentTree(centerline_segments.begin(), centerline_segments.end());
  index->left_segments =
      SegmentTree(left_segments.begin(), left_segments.end());
  index->right_segments =
      SegmentTree(right_segments.begin(), right_segments.end());

  const auto bounds = [](const std::vector<Point2d> &points) {
    Point2d minimum{std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    Point2d maximum{-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    for (const auto &point : points) {
      minimum.x = std::min(minimum.x, point.x);
      minimum.y = std::min(minimum.y, point.y);
      maximum.x = std::max(maximum.x, point.x);
      maximum.y = std::max(maximum.y, point.y);
    }
    return std::pair{minimum, maximum};
  };
  std::tie(index->left_minimum, index->left_maximum) = bounds(left_);
  std::tie(index->right_minimum, index->right_maximum) = bounds(right_);
  spatial_index_ = std::move(index);
}

bool TrackSurfaceModel::ready() const noexcept {
  return centerline_.size() >= 3U &&
         centerline_.size() == tangent_yaw_.size() &&
         centerline_.size() == half_width_m_.size() &&
         spatial_index_ != nullptr &&
         !spatial_index_->centerline_segments.empty();
}

std::size_t TrackSurfaceModel::size() const noexcept {
  return centerline_.size();
}

bool TrackSurfaceModel::closed() const noexcept { return closed_; }

TrackProjection TrackSurfaceModel::project(const Point2d &point,
                                           double margin_m) const {
  if (!ready() || !finite(point) || !std::isfinite(margin_m) ||
      margin_m < 0.0) {
    return {};
  }
  const BoostPoint query_point = boost_point(point);
  std::vector<IndexedSegment> nearest_seed;
  spatial_index_->centerline_segments.query(bgi::nearest(query_point, 1U),
                                            std::back_inserter(nearest_seed));
  if (nearest_seed.empty()) {
    return {};
  }

  // The nearest-segment query supplies an upper bound. Any segment capable of
  // tying or improving that bound must have a bounding box intersecting the
  // corresponding square. Re-query that square and retain the old
  // lowest-index tie rule, making the indexed result equivalent to the
  // exhaustive projection rather than an approximate K-nearest shortcut.
  const double seed_distance =
      bg::distance(query_point, nearest_seed.front().first);
  const bg::model::box<BoostPoint> candidate_box{
      BoostPoint{point.x - seed_distance - kPolygonIndexTolerance,
                 point.y - seed_distance - kPolygonIndexTolerance},
      BoostPoint{point.x + seed_distance + kPolygonIndexTolerance,
                 point.y + seed_distance + kPolygonIndexTolerance}};
  std::vector<IndexedSegment> candidate_segments;
  spatial_index_->centerline_segments.query(
      bgi::intersects(candidate_box), std::back_inserter(candidate_segments));
  std::sort(candidate_segments.begin(), candidate_segments.end(),
            [](const auto &first, const auto &second) {
              return first.second < second.second;
            });

  std::size_t nearest = 0U;
  double nearest_fraction = 0.0;
  Point2d nearest_point = centerline_.front();
  double nearest_squared = std::numeric_limits<double>::infinity();
  for (const auto &candidate : candidate_segments) {
    const std::size_t index = candidate.second;
    const std::size_t next = (index + 1U) % centerline_.size();
    const double segment_x = centerline_[next].x - centerline_[index].x;
    const double segment_y = centerline_[next].y - centerline_[index].y;
    const double segment_squared =
        segment_x * segment_x + segment_y * segment_y;
    if (segment_squared <= kEpsilon) {
      continue;
    }
    const double fraction =
        std::clamp(((point.x - centerline_[index].x) * segment_x +
                    (point.y - centerline_[index].y) * segment_y) /
                       segment_squared,
                   0.0, 1.0);
    const Point2d projected{centerline_[index].x + fraction * segment_x,
                            centerline_[index].y + fraction * segment_y};
    const double distance_squared = squared_distance(point, projected);
    if (distance_squared < nearest_squared) {
      nearest = index;
      nearest_fraction = fraction;
      nearest_point = projected;
      nearest_squared = distance_squared;
    }
  }
  if (!std::isfinite(nearest_squared)) {
    return {};
  }

  const std::size_t next = (nearest + 1U) % centerline_.size();
  const double tangent_yaw =
      std::atan2(centerline_[next].y - centerline_[nearest].y,
                 centerline_[next].x - centerline_[nearest].x);
  const double half_width =
      half_width_m_[nearest] +
      nearest_fraction * (half_width_m_[next] - half_width_m_[nearest]);
  const double cosine = std::cos(tangent_yaw);
  const double sine = std::sin(tangent_yaw);
  const double dx = point.x - nearest_point.x;
  const double dy = point.y - nearest_point.y;
  const double signed_lateral = -sine * dx + cosine * dy;

  TrackProjection projection;
  projection.valid = true;
  projection.index = nearest;
  projection.center = nearest_point;
  projection.tangent_yaw = tangent_yaw;
  projection.half_width_m = half_width;
  projection.signed_lateral_m = signed_lateral;
  projection.center_distance_m = std::sqrt(nearest_squared);
  const bool inside_track_surface =
      closed_ ? point_in_polygon_indexed(point, left_,
                                         spatial_index_->left_segments,
                                         spatial_index_->left_minimum,
                                         spatial_index_->left_maximum) !=
                    point_in_polygon_indexed(point, right_,
                                             spatial_index_->right_segments,
                                             spatial_index_->right_minimum,
                                             spatial_index_->right_maximum)
              : std::abs(signed_lateral) <= half_width;
  projection.inside =
      inside_track_surface ||
      (margin_m > 0.0 && std::abs(signed_lateral) <= half_width + margin_m);
  return projection;
}

const std::vector<Point2d> &TrackSurfaceModel::centerline() const noexcept {
  return centerline_;
}

MinimumBoundingRectangle2d
minimum_bounding_rectangle(const std::vector<Point2d> &points) {
  if (points.size() < 3U ||
      !std::all_of(points.begin(), points.end(),
                   [](const Point2d &point) { return finite(point); })) {
    return {};
  }
  const auto hull = convex_hull(points);
  if (hull.size() < 3U) {
    return {};
  }

  MinimumBoundingRectangle2d best;
  for (std::size_t edge = 0U; edge < hull.size(); ++edge) {
    const auto &first = hull[edge];
    const auto &second = hull[(edge + 1U) % hull.size()];
    const double yaw = std::atan2(second.y - first.y, second.x - first.x);
    const double cosine = std::cos(yaw);
    const double sine = std::sin(yaw);
    double minimum_u = std::numeric_limits<double>::infinity();
    double maximum_u = -std::numeric_limits<double>::infinity();
    double minimum_v = std::numeric_limits<double>::infinity();
    double maximum_v = -std::numeric_limits<double>::infinity();
    for (const auto &point : hull) {
      const double u = cosine * point.x + sine * point.y;
      const double v = -sine * point.x + cosine * point.y;
      minimum_u = std::min(minimum_u, u);
      maximum_u = std::max(maximum_u, u);
      minimum_v = std::min(minimum_v, v);
      maximum_v = std::max(maximum_v, v);
    }
    const double extent_u = maximum_u - minimum_u;
    const double extent_v = maximum_v - minimum_v;
    const double area = extent_u * extent_v;
    if (!best.valid || area < best.area - kEpsilon) {
      const bool u_is_long = extent_u >= extent_v;
      const double long_yaw = u_is_long ? yaw : yaw + kHalfPi;
      const double center_u = 0.5 * (minimum_u + maximum_u);
      const double center_v = 0.5 * (minimum_v + maximum_v);
      best.valid = true;
      best.center = Point2d{cosine * center_u - sine * center_v,
                            sine * center_u + cosine * center_v};
      best.yaw = wrap_angle(long_yaw);
      best.length = std::max(extent_u, extent_v);
      best.width = std::min(extent_u, extent_v);
      best.area = area;
    }
  }
  return best;
}

VarianceHeadingFit
variance_minimizing_heading(const std::vector<Point2d> &points,
                            double search_step_rad) {
  if (points.size() < 3U ||
      !std::all_of(points.begin(), points.end(),
                   [](const Point2d &point) { return finite(point); }) ||
      !std::isfinite(search_step_rad) || search_step_rad <= 0.0 ||
      search_step_rad >= kHalfPi) {
    return {};
  }

  VarianceHeadingFit best;
  std::vector<double> first_projection(points.size());
  std::vector<double> second_projection(points.size());
  std::vector<double> first_to_min(points.size());
  std::vector<double> first_to_max(points.size());
  std::vector<double> second_to_min(points.size());
  std::vector<double> second_to_max(points.size());
  std::vector<double> first_edge;
  std::vector<double> second_edge;
  first_edge.reserve(points.size());
  second_edge.reserve(points.size());
  for (double yaw = 0.0; yaw <= kHalfPi - search_step_rad + kEpsilon;
       yaw += search_step_rad) {
    const double cosine = std::cos(yaw);
    const double sine = std::sin(yaw);
    for (std::size_t index = 0U; index < points.size(); ++index) {
      first_projection[index] =
          cosine * points[index].x + sine * points[index].y;
      second_projection[index] =
          -sine * points[index].x + cosine * points[index].y;
    }

    const auto [first_minimum, first_maximum] =
        std::minmax_element(first_projection.begin(), first_projection.end());
    const auto [second_minimum, second_maximum] =
        std::minmax_element(second_projection.begin(), second_projection.end());
    for (std::size_t index = 0U; index < points.size(); ++index) {
      first_to_min[index] = first_projection[index] - *first_minimum;
      first_to_max[index] = *first_maximum - first_projection[index];
      second_to_min[index] = second_projection[index] - *second_minimum;
      second_to_max[index] = *second_maximum - second_projection[index];
    }
    const auto squared_norm = [](const std::vector<double> &values) {
      return std::inner_product(values.begin(), values.end(), values.begin(),
                                0.0);
    };
    const auto &first_distances =
        squared_norm(first_to_min) <= squared_norm(first_to_max) ? first_to_min
                                                                 : first_to_max;
    const auto &second_distances =
        squared_norm(second_to_min) <= squared_norm(second_to_max)
            ? second_to_min
            : second_to_max;

    first_edge.clear();
    second_edge.clear();
    for (std::size_t index = 0U; index < points.size(); ++index) {
      if (first_distances[index] < second_distances[index]) {
        first_edge.push_back(first_distances[index]);
      } else if (second_distances[index] < first_distances[index]) {
        second_edge.push_back(second_distances[index]);
      }
    }
    const double score =
        -population_variance(first_edge) - population_variance(second_edge);
    if (std::isfinite(score) &&
        (!best.valid || score > best.score + kEpsilon)) {
      best.valid = true;
      best.yaw = wrap_angle(yaw);
      best.score = score;
    }
  }
  return best;
}

FixedRectangleFit place_fixed_rectangle(const std::vector<Point2d> &points,
                                        double yaw, double length_m,
                                        double width_m,
                                        double inlier_margin_m) {
  if (points.empty() ||
      !std::all_of(points.begin(), points.end(),
                   [](const Point2d &point) { return finite(point); }) ||
      !std::isfinite(yaw) || !std::isfinite(length_m) ||
      !std::isfinite(width_m) || !std::isfinite(inlier_margin_m) ||
      length_m <= 0.0 || width_m <= 0.0 || inlier_margin_m < 0.0) {
    return {};
  }
  const double cosine = std::cos(yaw);
  const double sine = std::sin(yaw);
  std::vector<double> longitudinal;
  std::vector<double> lateral;
  longitudinal.reserve(points.size());
  lateral.reserve(points.size());
  for (const auto &point : points) {
    longitudinal.push_back(cosine * point.x + sine * point.y);
    lateral.push_back(-sine * point.x + cosine * point.y);
  }
  const auto [minimum_u, maximum_u] =
      std::minmax_element(longitudinal.begin(), longitudinal.end());
  const auto [minimum_v, maximum_v] =
      std::minmax_element(lateral.begin(), lateral.end());

  double u_to_min_squared = 0.0;
  double u_to_max_squared = 0.0;
  double v_to_min_squared = 0.0;
  double v_to_max_squared = 0.0;
  for (std::size_t index = 0U; index < points.size(); ++index) {
    const double u_to_min = longitudinal[index] - *minimum_u;
    const double u_to_max = *maximum_u - longitudinal[index];
    const double v_to_min = lateral[index] - *minimum_v;
    const double v_to_max = *maximum_v - lateral[index];
    u_to_min_squared += u_to_min * u_to_min;
    u_to_max_squared += u_to_max * u_to_max;
    v_to_min_squared += v_to_min * v_to_min;
    v_to_max_squared += v_to_max * v_to_max;
  }

  // Reuse the L2-nearest-boundary rule from Xiao et al. Algorithm 5 on each
  // projected axis. The paper under implementation does not spell out how its
  // fixed W/L rectangle is translated after fitting p_c, so intersecting those
  // two selected boundaries and imposing known L/W once is this project's
  // disclosed corner-placement interpretation. Choosing among all four
  // corners by inlier count would reuse Equation (5)'s score before the
  // REF/VAR comparison.
  const bool u_corner_is_min = u_to_min_squared <= u_to_max_squared;
  const bool v_corner_is_min = v_to_min_squared <= v_to_max_squared;
  const double minimum_corner_u = *minimum_u + 0.5 * length_m;
  const double maximum_corner_u = *maximum_u - 0.5 * length_m;
  const double minimum_corner_v = *minimum_v + 0.5 * width_m;
  const double maximum_corner_v = *maximum_v - 0.5 * width_m;
  const double candidate_u =
      u_corner_is_min ? minimum_corner_u : maximum_corner_u;
  const double candidate_v =
      v_corner_is_min ? minimum_corner_v : maximum_corner_v;

  // Hard argmin changes the inferred center by almost a full vehicle length
  // when sparse boundary evidence crosses a tie. Preserve that hard corner
  // for the paper's inlier comparison and for NMS, while also computing a
  // continuous inverse-L2 blend for the operational output center. Equal
  // evidence falls back to the observed midpoint.
  const double u_to_min_norm = std::sqrt(u_to_min_squared);
  const double u_to_max_norm = std::sqrt(u_to_max_squared);
  const double v_to_min_norm = std::sqrt(v_to_min_squared);
  const double v_to_max_norm = std::sqrt(v_to_max_squared);
  const auto soft_axis_center = [](double minimum_corner,
                                   double maximum_corner,
                                   double distance_to_min_norm,
                                   double distance_to_max_norm) {
    const double norm_sum = distance_to_min_norm + distance_to_max_norm;
    if (norm_sum <= kEpsilon) {
      return 0.5 * (minimum_corner + maximum_corner);
    }
    return (distance_to_max_norm * minimum_corner +
            distance_to_min_norm * maximum_corner) /
           norm_sum;
  };
  const double soft_u =
      soft_axis_center(minimum_corner_u, maximum_corner_u, u_to_min_norm,
                       u_to_max_norm);
  const double soft_v =
      soft_axis_center(minimum_corner_v, maximum_corner_v, v_to_min_norm,
                       v_to_max_norm);

  FixedRectangleFit fit;
  fit.valid = true;
  fit.yaw = wrap_angle(yaw);
  fit.length = length_m;
  fit.width = width_m;
  fit.center = Point2d{cosine * candidate_u - sine * candidate_v,
                       sine * candidate_u + cosine * candidate_v};
  fit.soft_boundary_center =
      Point2d{cosine * soft_u - sine * soft_v,
              sine * soft_u + cosine * soft_v};
  double outside_squared_sum = 0.0;
  double edge_distance_sum = 0.0;
  for (std::size_t index = 0U; index < points.size(); ++index) {
    const double du = std::abs(longitudinal[index] - candidate_u);
    const double dv = std::abs(lateral[index] - candidate_v);
    const double outside_u =
        std::max(0.0, du - 0.5 * length_m - inlier_margin_m);
    const double outside_v =
        std::max(0.0, dv - 0.5 * width_m - inlier_margin_m);
    if (outside_u <= kEpsilon && outside_v <= kEpsilon) {
      ++fit.inlier_count;
    }
    outside_squared_sum += outside_u * outside_u + outside_v * outside_v;
    edge_distance_sum +=
        std::min(std::abs(du - 0.5 * length_m), std::abs(dv - 0.5 * width_m));
  }
  fit.mean_outside_squared_m2 = outside_squared_sum / points.size();
  fit.mean_edge_distance_m = edge_distance_sum / points.size();
  return fit;
}

double trimmed_longest_planar_span(const std::vector<Point2d> &points,
                                   double yaw, double trim_fraction) {
  if (points.empty() ||
      !std::all_of(points.begin(), points.end(),
                   [](const Point2d &point) { return finite(point); }) ||
      !std::isfinite(yaw) || !std::isfinite(trim_fraction) ||
      trim_fraction <= 0.0 || trim_fraction >= 0.5) {
    throw std::invalid_argument(
        "trimmed span requires finite points/yaw and trim in (0,0.5)");
  }
  const double cosine = std::cos(yaw);
  const double sine = std::sin(yaw);
  std::vector<double> longitudinal;
  std::vector<double> lateral;
  longitudinal.reserve(points.size());
  lateral.reserve(points.size());
  for (const auto &point : points) {
    longitudinal.push_back(cosine * point.x + sine * point.y);
    lateral.push_back(-sine * point.x + cosine * point.y);
  }
  const double lower_probability = trim_fraction;
  const double upper_probability = 1.0 - trim_fraction;
  const double longitudinal_span =
      linear_quantile(longitudinal, upper_probability) -
      linear_quantile(longitudinal, lower_probability);
  const double lateral_span =
      linear_quantile(lateral, upper_probability) -
      linear_quantile(lateral, lower_probability);
  return std::max(longitudinal_span, lateral_span);
}

double oriented_vehicle_iou(const Pose2d &first, const Pose2d &second,
                            double length_m, double width_m) {
  const std::array<double, 8U> values{first.x,  first.y,    first.yaw, second.x,
                                      second.y, second.yaw, length_m,  width_m};
  if (!std::all_of(values.begin(), values.end(),
                   [](double value) { return std::isfinite(value); }) ||
      length_m <= 0.0 || width_m <= 0.0) {
    throw std::invalid_argument(
        "oriented vehicle IoU requires finite poses and positive dimensions");
  }

  const double center_dx = first.x - second.x;
  const double center_dy = first.y - second.y;
  if (center_dx * center_dx + center_dy * center_dy >
      length_m * length_m + width_m * width_m) {
    return 0.0;
  }

  const auto first_corners = rectangle_corners(first, length_m, width_m);
  const auto second_corners = rectangle_corners(second, length_m, width_m);
  const std::vector<Point2d> first_polygon(first_corners.begin(),
                                           first_corners.end());
  const double intersection_area =
      polygon_area(clip_convex_polygon(first_polygon, second_corners));
  if (intersection_area <= 0.0) {
    return 0.0;
  }
  const double footprint_area = length_m * width_m;
  const double union_area = 2.0 * footprint_area - intersection_area;
  if (union_area <= 0.0) {
    return 0.0;
  }
  return std::clamp(intersection_area / union_area, 0.0, 1.0);
}

std::vector<VehicleDetection2d> filter_ego_footprint_overlaps(
    const std::vector<VehicleDetection2d> &detections,
    const Pose2d &ego_footprint_pose_in_base, double length_m, double width_m,
    double oriented_iou_threshold, std::size_t *filtered_count) {
  const std::array<double, 6U> contract_values{
      ego_footprint_pose_in_base.x, ego_footprint_pose_in_base.y,
      ego_footprint_pose_in_base.yaw, length_m, width_m,
      oriented_iou_threshold};
  if (!std::all_of(contract_values.begin(), contract_values.end(),
                   [](double value) { return std::isfinite(value); }) ||
      length_m <= 0.0 || width_m <= 0.0 ||
      oriented_iou_threshold < 0.0 || oriented_iou_threshold >= 1.0) {
    throw std::invalid_argument(
        "ego footprint filtering requires a finite ego pose, positive "
        "dimensions, and IoU threshold in [0,1)");
  }
  if (!std::all_of(
          detections.begin(), detections.end(),
          [](const VehicleDetection2d &detection) {
            return std::isfinite(detection.pose_in_base.x) &&
                   std::isfinite(detection.pose_in_base.y) &&
                   std::isfinite(detection.pose_in_base.yaw);
          })) {
    throw std::invalid_argument(
        "ego footprint filtering requires finite detection poses");
  }

  std::vector<VehicleDetection2d> retained;
  retained.reserve(detections.size());
  std::size_t removed = 0U;
  for (const auto &detection : detections) {
    if (oriented_vehicle_iou(detection.pose_in_base,
                             ego_footprint_pose_in_base, length_m, width_m) >
        oriented_iou_threshold) {
      ++removed;
      continue;
    }
    retained.push_back(detection);
  }
  if (filtered_count != nullptr) {
    *filtered_count = removed;
  }
  return retained;
}

std::vector<VehicleDetection2d>
suppress_duplicate_detections(const std::vector<VehicleDetection2d> &detections,
                              double length_m, double width_m,
                              double oriented_iou_threshold,
                              std::size_t *suppressed_count) {
  if (!std::isfinite(length_m) || !std::isfinite(width_m) ||
      !std::isfinite(oriented_iou_threshold) || length_m <= 0.0 ||
      width_m <= 0.0 || oriented_iou_threshold <= 0.0 ||
      oriented_iou_threshold > 1.0) {
    throw std::invalid_argument(
        "duplicate suppression requires positive dimensions and IoU in (0,1]");
  }
  if (suppressed_count != nullptr) {
    *suppressed_count = 0U;
  }
  if (detections.size() < 2U) {
    return detections;
  }

  std::vector<std::size_t> quality_order(detections.size());
  std::iota(quality_order.begin(), quality_order.end(), 0U);
  const auto higher_quality = [&detections](std::size_t first_index,
                                            std::size_t second_index) {
    const auto &first = detections[first_index];
    const auto &second = detections[second_index];
    if (first.point_count != second.point_count) {
      return first.point_count > second.point_count;
    }
    const auto first_selected_inliers =
        std::max(first.reference_inliers, first.variance_inliers);
    const auto second_selected_inliers =
        std::max(second.reference_inliers, second.variance_inliers);
    if (first_selected_inliers != second_selected_inliers) {
      return first_selected_inliers > second_selected_inliers;
    }
    if (first.reference_inliers != second.reference_inliers) {
      return first.reference_inliers > second.reference_inliers;
    }
    if (first.variance_inliers != second.variance_inliers) {
      return first.variance_inliers > second.variance_inliers;
    }
    const double first_variance = finite_or(
        first.variance_score, -std::numeric_limits<double>::infinity());
    const double second_variance = finite_or(
        second.variance_score, -std::numeric_limits<double>::infinity());
    if (first_variance != second_variance) {
      return first_variance > second_variance;
    }
    if (first.cluster_label != second.cluster_label) {
      return first.cluster_label < second.cluster_label;
    }
    return first_index < second_index;
  };
  std::stable_sort(quality_order.begin(), quality_order.end(), higher_quality);

  std::vector<std::size_t> retained_indices;
  retained_indices.reserve(detections.size());
  for (const auto candidate_index : quality_order) {
    bool overlaps_retained = false;
    for (const auto retained_index : retained_indices) {
      if (oriented_vehicle_iou(detections[candidate_index].pose_in_base,
                               detections[retained_index].pose_in_base,
                               length_m, width_m) >= oriented_iou_threshold) {
        overlaps_retained = true;
        break;
      }
    }
    if (!overlaps_retained) {
      retained_indices.push_back(candidate_index);
    }
  }
  std::sort(retained_indices.begin(), retained_indices.end());

  std::vector<VehicleDetection2d> retained;
  retained.reserve(retained_indices.size());
  for (const auto index : retained_indices) {
    retained.push_back(detections[index]);
  }
  if (suppressed_count != nullptr) {
    *suppressed_count = detections.size() - retained.size();
  }
  return retained;
}

VehiclePoseEstimator::VehiclePoseEstimator(
    VehiclePoseEstimationConfig config, const TrackSurfaceModel *track_surface,
    MapDistanceFunction map_nearest_xy_distance)
    : config_(std::move(config)), track_surface_(track_surface),
      map_nearest_xy_distance_(std::move(map_nearest_xy_distance)) {
  validate_config(config_);
  if (track_surface_ == nullptr || !track_surface_->ready()) {
    throw std::invalid_argument("track surface must be ready");
  }
  if (!map_nearest_xy_distance_) {
    throw std::invalid_argument("map distance function must be provided");
  }
}

const VehiclePoseEstimationConfig &
VehiclePoseEstimator::config() const noexcept {
  return config_;
}

VehiclePoseEstimationResult
VehiclePoseEstimator::estimate(const std::vector<ClusterObservation> &clusters,
                               const Pose2d &ego_cg_pose_in_map) const {
  if (!std::isfinite(ego_cg_pose_in_map.x) ||
      !std::isfinite(ego_cg_pose_in_map.y) ||
      !std::isfinite(ego_cg_pose_in_map.yaw)) {
    throw std::invalid_argument("ego pose must be finite");
  }

  VehiclePoseEstimationResult result;
  result.stats.input_clusters = clusters.size();
  result.detections.reserve(clusters.size());
  for (const auto &cluster : clusters) {
    // This implementation treats fewer than three points as a degenerate
    // pose-estimation domain. It is not a configurable semantic/return-count
    // classifier, and Section III-B does not publish such a threshold.
    if (cluster.points.size() < 3U) {
      ++result.stats.rejected_too_few_points;
      continue;
    }
    if (!std::isfinite(cluster.mean_relative_time_s) ||
        !std::all_of(cluster.points.begin(), cluster.points.end(),
                     [](const Point3d &point) { return finite(point); })) {
      ++result.stats.rejected_non_finite;
      continue;
    }

    std::vector<Point2d> planar_points;
    planar_points.reserve(cluster.points.size());
    Point2d centroid;
    for (const auto &point : cluster.points) {
      planar_points.push_back(Point2d{point.x, point.y});
      centroid.x += point.x;
      centroid.y += point.y;
    }
    centroid.x /= cluster.points.size();
    centroid.y /= cluster.points.size();

    // Laguna operational adapter, not a paper Section III-B predicate. Use
    // the original cluster's all-return XY centroid so this remains radial,
    // direction-independent, and independent of any later robust-size trim.
    // The maximum is inclusive; only centroids strictly beyond it are
    // rejected. No target-count or front/rear/side quota is applied.
    const double centroid_range_m = std::hypot(centroid.x, centroid.y);
    if (centroid_range_m > config_.maximum_operating_range_m) {
      ++result.stats.rejected_operating_range;
      continue;
    }

    // Evaluate the paper-aligned track-surface centroid predicate before the
    // more expensive convex hull, MBR, and REF/VAR fits. This is only a gate
    // reorder: the centroid, map transform, margin, and inside predicate are
    // unchanged.
    const Point2d centroid_map =
        base_to_map(centroid, ego_cg_pose_in_map, config_.ego_rear_to_cg_x_m);
    const auto track =
        track_surface_->project(centroid_map, config_.track_margin_m);
    if (!track.valid || !track.inside) {
      ++result.stats.rejected_track;
      continue;
    }

    const auto observed = minimum_bounding_rectangle(planar_points);
    // Section III-B says to discard a cluster whose "longest dimension"
    // exceeds the known vehicle size, but does not explicitly say XY or XYZ.
    // Its downstream target model is the planar {x,y,psi,W,L} rectangle and
    // supplies no height, so use the longest XY MBR edge as a disclosed
    // operational interpretation. Width, height, minimum extent, and 3D-box
    // heuristics are deliberately not added.
    if (!observed.valid) {
      ++result.stats.rejected_pose_fit;
      continue;
    }
    if (observed.length > config_.vehicle_length_m) {
      const bool inside_hard_cap =
          config_.robust_size_gate_enabled &&
          observed.length <= config_.robust_size_hard_cap_scale *
                                 config_.vehicle_length_m;
      const bool robust_span_fits =
          inside_hard_cap &&
          trimmed_longest_planar_span(
              planar_points, observed.yaw,
              config_.robust_size_trim_fraction) <= config_.vehicle_length_m;
      if (!robust_span_fits) {
        ++result.stats.rejected_size;
        continue;
      }
      ++result.stats.accepted_robust_size;
    }

    const double map_distance =
        map_nearest_xy_distance_(centroid_map.x, centroid_map.y);
    // The XYZ master map is required as the fixed map/frame authority, but it
    // has no semantic road mask. The paired `/bmp` boundaries above implement
    // the paper's track-surface membership test. Nearest PCD distance is kept
    // as an auditable conformance diagnostic and must not become an
    // undocumented vehicle-classification heuristic.

    const double reference_yaw =
        wrap_angle(track.tangent_yaw - ego_cg_pose_in_map.yaw);
    const auto reference_fit = place_fixed_rectangle(
        planar_points, reference_yaw, config_.vehicle_length_m,
        config_.vehicle_width_m, config_.fixed_rectangle_inlier_margin_m);
    const auto variance_heading = variance_minimizing_heading(
        planar_points, config_.variance_search_step_rad);
    if (!reference_fit.valid || !variance_heading.valid) {
      ++result.stats.rejected_pose_fit;
      continue;
    }

    const double variance_cosine = std::cos(variance_heading.yaw);
    const double variance_sine = std::sin(variance_heading.yaw);
    double variance_minimum_u = std::numeric_limits<double>::infinity();
    double variance_maximum_u = -std::numeric_limits<double>::infinity();
    double variance_minimum_v = std::numeric_limits<double>::infinity();
    double variance_maximum_v = -std::numeric_limits<double>::infinity();
    for (const auto &point : planar_points) {
      const double u = variance_cosine * point.x + variance_sine * point.y;
      const double v = -variance_sine * point.x + variance_cosine * point.y;
      variance_minimum_u = std::min(variance_minimum_u, u);
      variance_maximum_u = std::max(variance_maximum_u, u);
      variance_minimum_v = std::min(variance_minimum_v, v);
      variance_maximum_v = std::max(variance_maximum_v, v);
    }
    const bool first_axis_is_long = variance_maximum_u - variance_minimum_u >=
                                    variance_maximum_v - variance_minimum_v;
    const double variance_vehicle_yaw = normalize_axial_near(
        variance_heading.yaw + (first_axis_is_long ? 0.0 : kHalfPi),
        reference_yaw);
    const auto variance_fit = place_fixed_rectangle(
        planar_points, variance_vehicle_yaw, config_.vehicle_length_m,
        config_.vehicle_width_m, config_.fixed_rectangle_inlier_margin_m);
    if (!variance_fit.valid) {
      ++result.stats.rejected_pose_fit;
      continue;
    }

    // Paper Equation (5): ties deliberately select psi_REF.
    const bool select_reference =
        reference_fit.inlier_count >= variance_fit.inlier_count;
    const auto &selected = select_reference ? reference_fit : variance_fit;
    const Point2d center_map = base_to_map(selected.center, ego_cg_pose_in_map,
                                           config_.ego_rear_to_cg_x_m);

    VehicleDetection2d detection;
    detection.cluster_label = cluster.label;
    detection.measurement_time_offset_s = cluster.mean_relative_time_s;
    detection.pose_in_base =
        Pose2d{selected.center.x, selected.center.y, selected.yaw};
    detection.pose_in_map =
        Pose2d{center_map.x, center_map.y,
               wrap_angle(ego_cg_pose_in_map.yaw + selected.yaw)};
    detection.soft_boundary_center_in_base = selected.soft_boundary_center;
    detection.heading_source =
        select_reference ? HeadingSource::kReference : HeadingSource::kVariance;
    detection.point_count = cluster.points.size();
    detection.reference_inliers = reference_fit.inlier_count;
    detection.variance_inliers = variance_fit.inlier_count;
    detection.variance_score = variance_heading.score;
    detection.observed_length_m = observed.length;
    detection.observed_width_m = observed.width;
    detection.map_support_distance_m = map_distance;
    detection.track_lateral_m = track.signed_lateral_m;
    detection.track_half_width_m = track.half_width_m;
    result.detections.push_back(std::move(detection));
    if (select_reference) {
      ++result.stats.reference_selected;
    } else {
      ++result.stats.variance_selected;
    }
  }
  return result;
}

std::size_t VehiclePoseEstimator::finalize_retained_detections(
    std::vector<VehicleDetection2d> &detections,
    const Pose2d &ego_cg_pose_in_map) const {
  if (!std::isfinite(ego_cg_pose_in_map.x) ||
      !std::isfinite(ego_cg_pose_in_map.y) ||
      !std::isfinite(ego_cg_pose_in_map.yaw)) {
    throw std::invalid_argument("ego pose must be finite");
  }

  std::size_t bias_corrections_applied = 0U;
  for (auto &detection : detections) {
    detection.strong_variance_bias_bypassed = false;
  }
  if (!config_.soft_boundary_center_enabled) {
    return bias_corrections_applied;
  }
  for (auto &detection : detections) {
    Point2d center = detection.soft_boundary_center_in_base;
    if (!finite(center)) {
      throw std::invalid_argument(
          "soft boundary center must be finite before finalization");
    }
    const double range_m = std::hypot(center.x, center.y);
    const std::size_t variance_advantage =
        detection.variance_inliers > detection.reference_inliers
            ? detection.variance_inliers - detection.reference_inliers
            : 0U;
    const double variance_advantage_ratio =
        detection.point_count == 0U
            ? 0.0
            : static_cast<double>(variance_advantage) /
                  static_cast<double>(detection.point_count);
    const bool bypass_frozen_bias =
        config_.strong_variance_bias_bypass_enabled &&
        detection.heading_source == HeadingSource::kVariance &&
        detection.point_count >=
            config_.strong_variance_bias_bypass_minimum_point_count &&
        variance_advantage_ratio >=
            config_.strong_variance_bias_bypass_minimum_gap_ratio &&
        detection.observed_length_m >=
            config_.strong_variance_bias_bypass_minimum_observed_length_m &&
        detection.observed_width_m >=
            config_.strong_variance_bias_bypass_minimum_observed_width_m;
    if (config_.offline_reference_bias_correction_enabled &&
        range_m > kEpsilon && !bypass_frozen_bias) {
      const double fitted_range_m =
          std::clamp(range_m, config_.center_bias_min_range_m,
                     config_.center_bias_max_range_m);
      double correction_gain = 1.0;
      if (range_m < config_.center_bias_min_range_m) {
        const double normalized =
            range_m / config_.center_bias_min_range_m;
        correction_gain =
            normalized * normalized * (3.0 - 2.0 * normalized);
      }
      const double radial_bias_m =
          correction_gain *
          (config_.radial_bias_intercept_m +
           config_.radial_bias_slope * fitted_range_m);
      const double tangential_bias_m =
          correction_gain *
          (config_.tangential_bias_intercept_m +
           config_.tangential_bias_slope * fitted_range_m);
      const double radial_x = center.x / range_m;
      const double radial_y = center.y / range_m;
      const double tangential_x = -radial_y;
      const double tangential_y = radial_x;
      center.x -=
          radial_bias_m * radial_x + tangential_bias_m * tangential_x;
      center.y -=
          radial_bias_m * radial_y + tangential_bias_m * tangential_y;
      ++bias_corrections_applied;
    } else if (config_.offline_reference_bias_correction_enabled &&
               range_m > kEpsilon && bypass_frozen_bias) {
      detection.strong_variance_bias_bypassed = true;
    }

    const Point2d center_map =
        base_to_map(center, ego_cg_pose_in_map, config_.ego_rear_to_cg_x_m);
    detection.pose_in_base.x = center.x;
    detection.pose_in_base.y = center.y;
    detection.pose_in_map.x = center_map.x;
    detection.pose_in_map.y = center_map.y;
  }
  return bias_corrections_applied;
}

} // namespace lidar_detection
