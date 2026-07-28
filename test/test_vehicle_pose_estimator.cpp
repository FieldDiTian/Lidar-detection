#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "lidar_detection/vehicle_pose_estimator.hpp"

namespace lidar_detection {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTestEpsilon = 1.0e-12;

double squared_distance(const Point2d &first, const Point2d &second) {
  const double dx = first.x - second.x;
  const double dy = first.y - second.y;
  return dx * dx + dy * dy;
}

bool reference_point_on_segment(const Point2d &point, const Point2d &first,
                                const Point2d &second) {
  const double dx = second.x - first.x;
  const double dy = second.y - first.y;
  const double length_squared = dx * dx + dy * dy;
  if (length_squared <= kTestEpsilon) {
    return squared_distance(point, first) <= kTestEpsilon;
  }
  const double cross_value =
      (point.x - first.x) * dy - (point.y - first.y) * dx;
  if (cross_value * cross_value > kTestEpsilon * length_squared) {
    return false;
  }
  const double projection = (point.x - first.x) * dx +
                            (point.y - first.y) * dy;
  return projection >= -kTestEpsilon &&
         projection <= length_squared + kTestEpsilon;
}

bool reference_point_in_polygon(const Point2d &point,
                                const std::vector<Point2d> &polygon) {
  bool inside = false;
  for (std::size_t current = 0U, previous = polygon.size() - 1U;
       current < polygon.size(); previous = current++) {
    const auto &first = polygon[previous];
    const auto &second = polygon[current];
    if (reference_point_on_segment(point, first, second)) {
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

TrackProjection reference_projection(const std::vector<Point2d> &left,
                                     const std::vector<Point2d> &right,
                                     const Point2d &point, double margin_m,
                                     bool closed) {
  std::vector<Point2d> centerline(left.size());
  std::vector<double> half_width(left.size());
  for (std::size_t index = 0U; index < left.size(); ++index) {
    centerline[index] =
        Point2d{0.5 * (left[index].x + right[index].x),
                0.5 * (left[index].y + right[index].y)};
    half_width[index] =
        0.5 * std::sqrt(squared_distance(left[index], right[index]));
  }

  std::size_t nearest = 0U;
  double nearest_fraction = 0.0;
  Point2d nearest_point = centerline.front();
  double nearest_squared = std::numeric_limits<double>::infinity();
  const std::size_t segment_count =
      closed ? centerline.size() : centerline.size() - 1U;
  for (std::size_t index = 0U; index < segment_count; ++index) {
    const std::size_t next = (index + 1U) % centerline.size();
    const double segment_x = centerline[next].x - centerline[index].x;
    const double segment_y = centerline[next].y - centerline[index].y;
    const double segment_squared =
        segment_x * segment_x + segment_y * segment_y;
    if (segment_squared <= kTestEpsilon) {
      continue;
    }
    const double fraction =
        std::clamp(((point.x - centerline[index].x) * segment_x +
                    (point.y - centerline[index].y) * segment_y) /
                       segment_squared,
                   0.0, 1.0);
    const Point2d projected{centerline[index].x + fraction * segment_x,
                            centerline[index].y + fraction * segment_y};
    const double distance_squared = squared_distance(point, projected);
    if (distance_squared < nearest_squared) {
      nearest = index;
      nearest_fraction = fraction;
      nearest_point = projected;
      nearest_squared = distance_squared;
    }
  }

  const std::size_t next = (nearest + 1U) % centerline.size();
  const double tangent_yaw =
      std::atan2(centerline[next].y - centerline[nearest].y,
                 centerline[next].x - centerline[nearest].x);
  const double interpolated_half_width =
      half_width[nearest] +
      nearest_fraction * (half_width[next] - half_width[nearest]);
  const double cosine = std::cos(tangent_yaw);
  const double sine = std::sin(tangent_yaw);
  const double dx = point.x - nearest_point.x;
  const double dy = point.y - nearest_point.y;
  const double signed_lateral = -sine * dx + cosine * dy;
  const bool inside_surface =
      closed
          ? reference_point_in_polygon(point, left) !=
                reference_point_in_polygon(point, right)
          : std::abs(signed_lateral) <= interpolated_half_width;

  TrackProjection projection;
  projection.valid = true;
  projection.index = nearest;
  projection.center = nearest_point;
  projection.tangent_yaw = tangent_yaw;
  projection.half_width_m = interpolated_half_width;
  projection.signed_lateral_m = signed_lateral;
  projection.center_distance_m = std::sqrt(nearest_squared);
  projection.inside =
      inside_surface ||
      (margin_m > 0.0 &&
       std::abs(signed_lateral) <= interpolated_half_width + margin_m);
  return projection;
}

Point2d rotate_and_translate(double x, double y, double yaw, double tx,
                             double ty) {
  return Point2d{tx + std::cos(yaw) * x - std::sin(yaw) * y,
                 ty + std::sin(yaw) * x + std::cos(yaw) * y};
}

std::vector<Point2d> rectangle_perimeter(double length, double width,
                                         double yaw, double tx, double ty) {
  std::vector<Point2d> points;
  for (int index = 0; index <= 20; ++index) {
    const double fraction = static_cast<double>(index) / 20.0;
    const double x = -0.5 * length + fraction * length;
    points.push_back(rotate_and_translate(x, -0.5 * width, yaw, tx, ty));
    points.push_back(rotate_and_translate(x, 0.5 * width, yaw, tx, ty));
  }
  for (int index = 1; index < 20; ++index) {
    const double fraction = static_cast<double>(index) / 20.0;
    const double y = -0.5 * width + fraction * width;
    points.push_back(rotate_and_translate(-0.5 * length, y, yaw, tx, ty));
    points.push_back(rotate_and_translate(0.5 * length, y, yaw, tx, ty));
  }
  return points;
}

std::vector<Point2d> visible_corner(double length, double width,
                                    int longitudinal_sign, int lateral_sign,
                                    double yaw, double tx, double ty) {
  const double corner_u = 0.5 * length * static_cast<double>(longitudinal_sign);
  const double corner_v = 0.5 * width * static_cast<double>(lateral_sign);
  std::vector<Point2d> points;
  for (int index = 0; index <= 40; ++index) {
    const double fraction = static_cast<double>(index) / 40.0;
    const double u = corner_u + fraction * (-corner_u - corner_u);
    points.push_back(rotate_and_translate(u, corner_v, yaw, tx, ty));
  }
  for (int index = 1; index <= 24; ++index) {
    const double fraction = static_cast<double>(index) / 24.0;
    const double v = corner_v + fraction * (-corner_v - corner_v);
    points.push_back(rotate_and_translate(corner_u, v, yaw, tx, ty));
  }
  return points;
}

TrackSurfaceModel straight_track() {
  TrackSurfaceModel track;
  track.set_boundaries({Point2d{0.0, 4.0}, Point2d{10.0, 4.0},
                        Point2d{20.0, 4.0}, Point2d{30.0, 4.0}},
                       {Point2d{0.0, -4.0}, Point2d{10.0, -4.0},
                        Point2d{20.0, -4.0}, Point2d{30.0, -4.0}});
  return track;
}

TEST(TrackSurfaceModel, ProjectsToDirectedCenterlineAndAppliesWidth) {
  const auto track = straight_track();
  ASSERT_TRUE(track.ready());
  EXPECT_FALSE(track.closed());
  EXPECT_EQ(track.size(), 4U);

  const auto inside = track.project(Point2d{11.0, 3.5}, 0.0);
  ASSERT_TRUE(inside.valid);
  EXPECT_TRUE(inside.inside);
  EXPECT_NEAR(inside.tangent_yaw, 0.0, 1.0e-12);
  EXPECT_NEAR(inside.half_width_m, 4.0, 1.0e-12);
  EXPECT_NEAR(inside.signed_lateral_m, 3.5, 1.0e-12);

  const auto outside = track.project(Point2d{11.0, 4.6}, 0.5);
  ASSERT_TRUE(outside.valid);
  EXPECT_FALSE(outside.inside);
}

TEST(TrackSurfaceModel, UsesContinuousProjectionAndClosedSurfacePolygons) {
  TrackSurfaceModel track;
  track.set_boundaries({Point2d{-10.0, -10.0}, Point2d{10.0, -10.0},
                        Point2d{10.0, 10.0}, Point2d{-10.0, 10.0}},
                       {Point2d{-4.0, -4.0}, Point2d{4.0, -4.0},
                        Point2d{4.0, 4.0}, Point2d{-4.0, 4.0}});
  ASSERT_TRUE(track.closed());

  const auto on_surface = track.project(Point2d{7.0, -8.0}, 0.0);
  ASSERT_TRUE(on_surface.valid);
  EXPECT_TRUE(on_surface.inside);
  EXPECT_NEAR(on_surface.center.x, 7.0, 1.0e-12);
  EXPECT_NEAR(on_surface.center.y, -7.0, 1.0e-12);
  EXPECT_NEAR(on_surface.center_distance_m, 1.0, 1.0e-12);

  EXPECT_FALSE(track.project(Point2d{0.0, 0.0}, 0.0).inside);
  EXPECT_FALSE(track.project(Point2d{12.0, 0.0}, 0.0).inside);
}

TEST(TrackSurfaceModel, ReversingBothBoundariesPreservesSurfaceAndFlipsYaw) {
  const auto forward = straight_track();
  TrackSurfaceModel reverse;
  reverse.set_boundaries({Point2d{30.0, 4.0}, Point2d{20.0, 4.0},
                          Point2d{10.0, 4.0}, Point2d{0.0, 4.0}},
                         {Point2d{30.0, -4.0}, Point2d{20.0, -4.0},
                          Point2d{10.0, -4.0}, Point2d{0.0, -4.0}});
  const auto forward_projection = forward.project(Point2d{11.0, 3.5}, 0.0);
  const auto reverse_projection = reverse.project(Point2d{11.0, 3.5}, 0.0);
  ASSERT_TRUE(forward_projection.valid);
  ASSERT_TRUE(reverse_projection.valid);
  EXPECT_EQ(forward_projection.inside, reverse_projection.inside);
  EXPECT_NEAR(std::abs(wrap_angle(reverse_projection.tangent_yaw -
                                  forward_projection.tangent_yaw)),
              kPi, 1.0e-12);
}

TEST(TrackSurfaceModel, SpatialIndexMatchesExhaustiveClosedTrackGeometry) {
  constexpr std::size_t sample_count = 720U;
  std::vector<Point2d> left;
  std::vector<Point2d> right;
  left.reserve(sample_count);
  right.reserve(sample_count);
  for (std::size_t index = 0U; index < sample_count; ++index) {
    const double angle =
        2.0 * kPi * static_cast<double>(index) /
        static_cast<double>(sample_count);
    // A non-circular width and centerline exercise projection, interpolated
    // half width, ray crossing, and segment-index tie behavior.
    const double center_radius = 45.0 + 3.0 * std::sin(3.0 * angle);
    const double half_width = 5.0 + 0.5 * std::cos(5.0 * angle);
    left.push_back(Point2d{(center_radius + half_width) * std::cos(angle),
                           (center_radius + half_width) * std::sin(angle)});
    right.push_back(Point2d{(center_radius - half_width) * std::cos(angle),
                            (center_radius - half_width) * std::sin(angle)});
  }

  TrackSurfaceModel indexed;
  indexed.set_boundaries(left, right);
  ASSERT_TRUE(indexed.ready());
  ASSERT_TRUE(indexed.closed());

  for (std::size_t angle_index = 0U; angle_index < 181U; ++angle_index) {
    const double angle =
        2.0 * kPi * static_cast<double>(angle_index) / 181.0;
    for (const double radius : {0.0, 20.0, 38.0, 40.0, 44.0, 49.0,
                                52.0, 70.0}) {
      const Point2d query{radius * std::cos(angle),
                          radius * std::sin(angle)};
      const auto expected =
          reference_projection(left, right, query, 0.25, true);
      const auto actual = indexed.project(query, 0.25);
      ASSERT_TRUE(actual.valid);
      EXPECT_EQ(actual.index, expected.index);
      EXPECT_NEAR(actual.center.x, expected.center.x, 1.0e-10);
      EXPECT_NEAR(actual.center.y, expected.center.y, 1.0e-10);
      EXPECT_NEAR(actual.tangent_yaw, expected.tangent_yaw, 1.0e-12);
      EXPECT_NEAR(actual.half_width_m, expected.half_width_m, 1.0e-12);
      EXPECT_NEAR(actual.signed_lateral_m, expected.signed_lateral_m,
                  1.0e-10);
      EXPECT_NEAR(actual.center_distance_m, expected.center_distance_m,
                  1.0e-10);
      EXPECT_EQ(actual.inside, expected.inside);
    }
  }
}

TEST(TrackSurfaceModel, SpatialIndexPreservesBoundaryPredicates) {
  const std::vector<Point2d> outer{
      Point2d{-10.0, -10.0}, Point2d{10.0, -10.0},
      Point2d{10.0, 10.0}, Point2d{-10.0, 10.0}};
  const std::vector<Point2d> inner{
      Point2d{-4.0, -4.0}, Point2d{4.0, -4.0},
      Point2d{4.0, 4.0}, Point2d{-4.0, 4.0}};
  TrackSurfaceModel indexed;
  indexed.set_boundaries(outer, inner);
  ASSERT_TRUE(indexed.closed());

  const std::vector<Point2d> queries{
      Point2d{-10.0, -10.0}, Point2d{0.0, -10.0},
      Point2d{0.0, -10.0 - 1.0e-7},
      Point2d{0.0, -10.0 + 1.0e-7}, Point2d{0.0, -4.0},
      Point2d{0.0, -4.0 - 1.0e-7},
      Point2d{0.0, -4.0 + 1.0e-7}, Point2d{4.0, 4.0}};
  for (const auto &query : queries) {
    const auto expected =
        reference_projection(outer, inner, query, 0.0, true);
    const auto actual = indexed.project(query, 0.0);
    ASSERT_TRUE(actual.valid);
    EXPECT_EQ(actual.index, expected.index);
    EXPECT_NEAR(actual.center.x, expected.center.x, 1.0e-12);
    EXPECT_NEAR(actual.center.y, expected.center.y, 1.0e-12);
    EXPECT_NEAR(actual.signed_lateral_m, expected.signed_lateral_m,
                1.0e-12);
    EXPECT_EQ(actual.inside, expected.inside);
  }
}

TEST(TrackSurfaceModel, SpatialIndexMatchesExhaustiveOpenTrack) {
  const std::vector<Point2d> left{
      Point2d{0.0, 5.0}, Point2d{8.0, 5.5}, Point2d{17.0, 8.0},
      Point2d{27.0, 7.0}, Point2d{36.0, 4.0}};
  const std::vector<Point2d> right{
      Point2d{0.0, -5.0}, Point2d{8.0, -4.5}, Point2d{17.0, -2.0},
      Point2d{27.0, -3.0}, Point2d{36.0, -6.0}};
  TrackSurfaceModel indexed;
  indexed.set_boundaries(left, right);
  ASSERT_FALSE(indexed.closed());

  for (int x_index = -5; x_index <= 40; ++x_index) {
    for (int y_index = -12; y_index <= 14; ++y_index) {
      const Point2d query{static_cast<double>(x_index),
                          static_cast<double>(y_index)};
      const auto expected =
          reference_projection(left, right, query, 0.4, false);
      const auto actual = indexed.project(query, 0.4);
      ASSERT_TRUE(actual.valid);
      EXPECT_EQ(actual.index, expected.index);
      EXPECT_NEAR(actual.center.x, expected.center.x, 1.0e-12);
      EXPECT_NEAR(actual.center.y, expected.center.y, 1.0e-12);
      EXPECT_NEAR(actual.tangent_yaw, expected.tangent_yaw, 1.0e-12);
      EXPECT_NEAR(actual.half_width_m, expected.half_width_m, 1.0e-12);
      EXPECT_NEAR(actual.signed_lateral_m, expected.signed_lateral_m,
                  1.0e-12);
      EXPECT_EQ(actual.inside, expected.inside);
    }
  }
}

TEST(TrackSurfaceModel, DuplicateClosingEndpointMatchesExhaustiveGeometry) {
  const std::vector<Point2d> outer{
      Point2d{-10.0, -10.0}, Point2d{10.0, -10.0},
      Point2d{10.0, 10.0}, Point2d{-10.0, 10.0},
      Point2d{-10.0, -10.0}};
  const std::vector<Point2d> inner{
      Point2d{-4.0, -4.0}, Point2d{4.0, -4.0},
      Point2d{4.0, 4.0}, Point2d{-4.0, 4.0},
      Point2d{-4.0, -4.0}};
  TrackSurfaceModel indexed;
  indexed.set_boundaries(outer, inner);
  ASSERT_TRUE(indexed.closed());

  for (const Point2d query :
       {Point2d{-10.0, -10.0}, Point2d{-9.0, -8.0},
        Point2d{0.0, 0.0}, Point2d{12.0, 3.0}}) {
    const auto expected =
        reference_projection(outer, inner, query, 0.0, true);
    const auto actual = indexed.project(query, 0.0);
    ASSERT_TRUE(actual.valid);
    EXPECT_EQ(actual.index, expected.index);
    EXPECT_NEAR(actual.center.x, expected.center.x, 1.0e-12);
    EXPECT_NEAR(actual.center.y, expected.center.y, 1.0e-12);
    EXPECT_EQ(actual.inside, expected.inside);
  }
}

TEST(MinimumBoundingRectangle, RecoversRotatedPlanarRectangle) {
  const double expected_yaw = 0.37;
  const auto points = rectangle_perimeter(4.8, 2.0, expected_yaw, 7.0, -3.0);
  const auto box = minimum_bounding_rectangle(points);
  ASSERT_TRUE(box.valid);
  EXPECT_NEAR(box.center.x, 7.0, 1.0e-9);
  EXPECT_NEAR(box.center.y, -3.0, 1.0e-9);
  EXPECT_NEAR(box.length, 4.8, 1.0e-9);
  EXPECT_NEAR(box.width, 2.0, 1.0e-9);
  EXPECT_NEAR(axial_angle_distance(box.yaw, expected_yaw), 0.0, 1.0e-9);
}

TEST(VarianceHeading, RecoversAnLShapeWithoutPcaOrPclObb) {
  constexpr double expected_yaw = 28.0 * kPi / 180.0;
  std::vector<Point2d> points;
  for (int index = 0; index <= 60; ++index) {
    const double fraction = static_cast<double>(index) / 60.0;
    points.push_back(rotate_and_translate(-2.4 + 4.8 * fraction, -1.0,
                                          expected_yaw, 12.0, -5.0));
  }
  for (int index = 1; index <= 30; ++index) {
    const double fraction = static_cast<double>(index) / 30.0;
    points.push_back(rotate_and_translate(-2.4, -1.0 + 2.0 * fraction,
                                          expected_yaw, 12.0, -5.0));
  }

  const auto fit = variance_minimizing_heading(points, 1.0 * kPi / 180.0);
  ASSERT_TRUE(fit.valid);
  EXPECT_LT(std::min(axial_angle_distance(fit.yaw, expected_yaw),
                     axial_angle_distance(fit.yaw + 0.5 * kPi, expected_yaw)),
            1.1 * kPi / 180.0);
}

TEST(VarianceHeading, AcceptsMathematicallyValidThreePointLShape) {
  constexpr double expected_yaw = 17.0 * kPi / 180.0;
  const std::vector<Point2d> points{
      rotate_and_translate(-2.0, -0.8, expected_yaw, 8.0, -3.0),
      rotate_and_translate(2.0, -0.8, expected_yaw, 8.0, -3.0),
      rotate_and_translate(-2.0, 0.8, expected_yaw, 8.0, -3.0)};

  const auto fit =
      variance_minimizing_heading(points, 1.0 * kPi / 180.0);
  ASSERT_TRUE(fit.valid);
  EXPECT_TRUE(std::isfinite(fit.yaw));
  EXPECT_TRUE(std::isfinite(fit.score));
}

TEST(FixedRectangle, ImposesKnownDimensionsAndPlacesVisibleCorner) {
  constexpr double yaw = -0.42;
  std::vector<Point2d> visible_l;
  for (int index = 0; index <= 50; ++index) {
    const double fraction = static_cast<double>(index) / 50.0;
    visible_l.push_back(
        rotate_and_translate(-2.4 + 4.8 * fraction, -1.0, yaw, 8.0, 4.0));
  }
  for (int index = 1; index <= 20; ++index) {
    const double fraction = static_cast<double>(index) / 20.0;
    visible_l.push_back(
        rotate_and_translate(-2.4, -1.0 + 2.0 * fraction, yaw, 8.0, 4.0));
  }

  const auto fit = place_fixed_rectangle(visible_l, yaw, 4.8, 2.0, 1.0e-6);
  ASSERT_TRUE(fit.valid);
  EXPECT_EQ(fit.inlier_count, visible_l.size());
  EXPECT_NEAR(fit.center.x, 8.0, 1.0e-8);
  EXPECT_NEAR(fit.center.y, 4.0, 1.0e-8);
  EXPECT_NEAR(fit.length, 4.8, 1.0e-12);
  EXPECT_NEAR(fit.width, 2.0, 1.0e-12);
}

TEST(FixedRectangle, AllVisibleCornersAreUniqueAndRigidTransformEquivariant) {
  constexpr double length = 4.8;
  constexpr double width = 2.0;
  constexpr double yaw = 0.61;
  constexpr double center_x = -13.0;
  constexpr double center_y = 7.5;
  for (const int longitudinal_sign : {-1, 1}) {
    for (const int lateral_sign : {-1, 1}) {
      const auto points = visible_corner(length, width, longitudinal_sign,
                                         lateral_sign, yaw, center_x, center_y);
      const auto fit = place_fixed_rectangle(points, yaw, length, width, 0.0);
      ASSERT_TRUE(fit.valid);
      EXPECT_EQ(fit.inlier_count, points.size());
      EXPECT_NEAR(fit.center.x, center_x, 1.0e-9);
      EXPECT_NEAR(fit.center.y, center_y, 1.0e-9);
      EXPECT_NEAR(axial_angle_distance(fit.yaw, yaw), 0.0, 1.0e-12);
    }
  }
}

TEST(VehiclePoseEstimator, UsesDisclosedXyLongestDimensionAndTrackFilters) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.track_margin_m = 0.1;
  config.ego_rear_to_cg_x_m = 1.0;

  VehiclePoseEstimator estimator(
      config, &track,
      [](double map_x, double map_y) { return std::hypot(map_x, map_y); });

  ClusterObservation vehicle;
  vehicle.label = 7;
  const auto planar = rectangle_perimeter(4.0, 1.8, 0.0, 11.0, 0.0);
  for (std::size_t index = 0U; index < planar.size(); ++index) {
    // Deliberately enormous height span: the paper estimator is planar and
    // must not silently add a 3D height-classification gate.
    const double z = index == 0U ? -100.0 : (index == 1U ? 100.0 : 0.5);
    vehicle.points.push_back(Point3d{planar[index].x, planar[index].y, z});
  }

  ClusterObservation too_long;
  too_long.label = 8;
  for (const auto &point : rectangle_perimeter(5.2, 1.0, 0.0, 11.0, 0.0)) {
    too_long.points.push_back(Point3d{point.x, point.y, 0.0});
  }

  ClusterObservation outside_track;
  outside_track.label = 9;
  for (const auto &point : rectangle_perimeter(4.0, 1.8, 0.0, 11.0, 8.0)) {
    outside_track.points.push_back(Point3d{point.x, point.y, 0.0});
  }

  // EGO map->cg x=1 and rear->cg x=1 makes base and map coordinates equal.
  const auto result = estimator.estimate({vehicle, too_long, outside_track},
                                         Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(result.detections.size(), 1U);
  EXPECT_EQ(result.detections.front().cluster_label, 7);
  EXPECT_EQ(result.stats.rejected_size, 1U);
  EXPECT_EQ(result.stats.rejected_track, 1U);
  EXPECT_EQ(result.stats.reference_selected, 1U);
  EXPECT_EQ(result.stats.variance_selected, 0U);
}

TEST(VehiclePoseEstimator, ReportsDegenerateXyRectangleAsPoseFitRejection) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;

  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });
  ClusterObservation collinear;
  collinear.label = 12;
  collinear.points = {
      Point3d{10.0, 0.0, 0.0},
      Point3d{11.0, 0.0, 0.5},
      Point3d{12.0, 0.0, 1.0},
  };

  const auto result =
      estimator.estimate({collinear}, Pose2d{1.0, 0.0, 0.0});
  EXPECT_TRUE(result.detections.empty());
  EXPECT_EQ(result.stats.rejected_pose_fit, 1U);
  EXPECT_EQ(result.stats.rejected_size, 0U);
}

TEST(VehiclePoseEstimator, EquationFiveSelectsReferenceOnInlierTie) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;

  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });
  ClusterObservation cluster;
  cluster.label = 3;
  for (const auto &point : rectangle_perimeter(4.0, 1.8, 0.0, 11.0, 0.0)) {
    cluster.points.push_back(Point3d{point.x, point.y, 0.0});
  }
  const auto result = estimator.estimate({cluster}, Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(result.detections.size(), 1U);
  EXPECT_EQ(result.detections.front().heading_source,
            HeadingSource::kReference);
  EXPECT_EQ(result.detections.front().reference_inliers,
            result.detections.front().variance_inliers);
}

TEST(VehiclePoseEstimator, EquationFiveSelectsVarianceWhenItHasMoreInliers) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 5.0;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;
  config.fixed_rectangle_inlier_margin_m = 0.0;

  ClusterObservation cluster;
  cluster.label = 11;
  constexpr double yaw = 28.0 * kPi / 180.0;
  for (int index = 0; index <= 60; ++index) {
    const double fraction = static_cast<double>(index) / 60.0;
    const auto point =
        rotate_and_translate(-2.4 + 4.8 * fraction, -1.0, yaw, 11.0, 0.0);
    cluster.points.push_back(Point3d{point.x, point.y, 0.5});
  }
  for (int index = 1; index <= 30; ++index) {
    const double fraction = static_cast<double>(index) / 30.0;
    const auto point =
        rotate_and_translate(-2.4, -1.0 + 2.0 * fraction, yaw, 11.0, 0.0);
    cluster.points.push_back(Point3d{point.x, point.y, 0.5});
  }

  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });
  const auto result = estimator.estimate({cluster}, Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(result.detections.size(), 1U);
  EXPECT_EQ(result.detections.front().heading_source, HeadingSource::kVariance);
  EXPECT_LT(axial_angle_distance(result.detections.front().pose_in_base.yaw,
                                 yaw),
            1.1 * kPi / 180.0);
  EXPECT_GT(result.detections.front().variance_inliers,
            result.detections.front().reference_inliers);
}

TEST(VehiclePoseEstimator, ReversingTrackFlipsDirectedReferenceDetection) {
  auto forward_track = straight_track();
  TrackSurfaceModel reverse_track;
  reverse_track.set_boundaries(
      {Point2d{30.0, 4.0}, Point2d{20.0, 4.0}, Point2d{10.0, 4.0},
       Point2d{0.0, 4.0}},
      {Point2d{30.0, -4.0}, Point2d{20.0, -4.0}, Point2d{10.0, -4.0},
       Point2d{0.0, -4.0}});
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;

  ClusterObservation cluster;
  cluster.label = 13;
  for (const auto &point : rectangle_perimeter(4.0, 1.8, 0.0, 11.0, 0.0)) {
    cluster.points.push_back(Point3d{point.x, point.y, 0.5});
  }
  VehiclePoseEstimator forward(config, &forward_track,
                               [](double, double) { return 0.0; });
  VehiclePoseEstimator reverse(config, &reverse_track,
                               [](double, double) { return 0.0; });
  const auto forward_result =
      forward.estimate({cluster}, Pose2d{1.0, 0.0, 0.0});
  const auto reverse_result =
      reverse.estimate({cluster}, Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(forward_result.detections.size(), 1U);
  ASSERT_EQ(reverse_result.detections.size(), 1U);
  EXPECT_EQ(forward_result.detections.front().heading_source,
            HeadingSource::kReference);
  EXPECT_EQ(reverse_result.detections.front().heading_source,
            HeadingSource::kReference);
  EXPECT_NEAR(std::abs(wrap_angle(
                  reverse_result.detections.front().pose_in_base.yaw -
                  forward_result.detections.front().pose_in_base.yaw)),
              kPi, 1.0e-12);
}

TEST(VehiclePoseEstimator, DoesNotInventATenPointVehicleGate) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;
  EXPECT_DOUBLE_EQ(config.track_margin_m, 0.0);

  ClusterObservation sparse_l_shape;
  sparse_l_shape.label = 12;
  for (const double x : {9.0, 10.0, 11.0, 12.0, 13.0}) {
    sparse_l_shape.points.push_back(Point3d{x, -0.9, 0.5});
  }
  for (const double y : {-0.45, 0.0, 0.45, 0.9}) {
    sparse_l_shape.points.push_back(Point3d{9.0, y, 0.5});
  }
  ASSERT_EQ(sparse_l_shape.points.size(), 9U);

  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });
  const auto result =
      estimator.estimate({sparse_l_shape}, Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(result.detections.size(), 1U);
  EXPECT_EQ(result.detections.front().cluster_label, 12);
  EXPECT_EQ(result.stats.rejected_too_few_points, 0U);
}

} // namespace
} // namespace lidar_detection
