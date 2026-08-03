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
  const double projection = (point.x - first.x) * dx + (point.y - first.y) * dy;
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
    centerline[index] = Point2d{0.5 * (left[index].x + right[index].x),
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
      closed ? reference_point_in_polygon(point, left) !=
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

VehicleDetection2d detection(std::int32_t label, double x, double y, double yaw,
                             std::size_t point_count,
                             std::size_t reference_inliers,
                             std::size_t variance_inliers,
                             double variance_score) {
  VehicleDetection2d output;
  output.cluster_label = label;
  output.pose_in_base = Pose2d{x, y, yaw};
  output.pose_in_map = output.pose_in_base;
  output.point_count = point_count;
  output.reference_inliers = reference_inliers;
  output.variance_inliers = variance_inliers;
  output.variance_score = variance_score;
  return output;
}

TrackSurfaceModel straight_track() {
  TrackSurfaceModel track;
  track.set_boundaries({Point2d{0.0, 4.0}, Point2d{10.0, 4.0},
                        Point2d{20.0, 4.0}, Point2d{30.0, 4.0}},
                       {Point2d{0.0, -4.0}, Point2d{10.0, -4.0},
                        Point2d{20.0, -4.0}, Point2d{30.0, -4.0}});
  return track;
}

TrackSurfaceModel broad_operating_range_track() {
  TrackSurfaceModel track;
  track.set_boundaries(
      {Point2d{-150.0, 150.0}, Point2d{-50.0, 150.0},
       Point2d{50.0, 150.0}, Point2d{150.0, 150.0}},
      {Point2d{-150.0, -150.0}, Point2d{-50.0, -150.0},
       Point2d{50.0, -150.0}, Point2d{150.0, -150.0}});
  return track;
}

ClusterObservation rectangular_cluster(std::int32_t label, double center_x,
                                       double center_y) {
  ClusterObservation cluster;
  cluster.label = label;
  for (const auto &point :
       rectangle_perimeter(4.0, 1.8, 0.0, center_x, center_y)) {
    cluster.points.push_back(Point3d{point.x, point.y, 0.5});
  }
  return cluster;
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
    const double angle = 2.0 * kPi * static_cast<double>(index) /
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
    const double angle = 2.0 * kPi * static_cast<double>(angle_index) / 181.0;
    for (const double radius :
         {0.0, 20.0, 38.0, 40.0, 44.0, 49.0, 52.0, 70.0}) {
      const Point2d query{radius * std::cos(angle), radius * std::sin(angle)};
      const auto expected =
          reference_projection(left, right, query, 0.25, true);
      const auto actual = indexed.project(query, 0.25);
      ASSERT_TRUE(actual.valid);
      EXPECT_EQ(actual.index, expected.index);
      EXPECT_NEAR(actual.center.x, expected.center.x, 1.0e-10);
      EXPECT_NEAR(actual.center.y, expected.center.y, 1.0e-10);
      EXPECT_NEAR(actual.tangent_yaw, expected.tangent_yaw, 1.0e-12);
      EXPECT_NEAR(actual.half_width_m, expected.half_width_m, 1.0e-12);
      EXPECT_NEAR(actual.signed_lateral_m, expected.signed_lateral_m, 1.0e-10);
      EXPECT_NEAR(actual.center_distance_m, expected.center_distance_m,
                  1.0e-10);
      EXPECT_EQ(actual.inside, expected.inside);
    }
  }
}

TEST(TrackSurfaceModel, SpatialIndexPreservesBoundaryPredicates) {
  const std::vector<Point2d> outer{Point2d{-10.0, -10.0}, Point2d{10.0, -10.0},
                                   Point2d{10.0, 10.0}, Point2d{-10.0, 10.0}};
  const std::vector<Point2d> inner{Point2d{-4.0, -4.0}, Point2d{4.0, -4.0},
                                   Point2d{4.0, 4.0}, Point2d{-4.0, 4.0}};
  TrackSurfaceModel indexed;
  indexed.set_boundaries(outer, inner);
  ASSERT_TRUE(indexed.closed());

  const std::vector<Point2d> queries{
      Point2d{-10.0, -10.0},        Point2d{0.0, -10.0},
      Point2d{0.0, -10.0 - 1.0e-7}, Point2d{0.0, -10.0 + 1.0e-7},
      Point2d{0.0, -4.0},           Point2d{0.0, -4.0 - 1.0e-7},
      Point2d{0.0, -4.0 + 1.0e-7},  Point2d{4.0, 4.0}};
  for (const auto &query : queries) {
    const auto expected = reference_projection(outer, inner, query, 0.0, true);
    const auto actual = indexed.project(query, 0.0);
    ASSERT_TRUE(actual.valid);
    EXPECT_EQ(actual.index, expected.index);
    EXPECT_NEAR(actual.center.x, expected.center.x, 1.0e-12);
    EXPECT_NEAR(actual.center.y, expected.center.y, 1.0e-12);
    EXPECT_NEAR(actual.signed_lateral_m, expected.signed_lateral_m, 1.0e-12);
    EXPECT_EQ(actual.inside, expected.inside);
  }
}

TEST(TrackSurfaceModel, SpatialIndexMatchesExhaustiveOpenTrack) {
  const std::vector<Point2d> left{Point2d{0.0, 5.0}, Point2d{8.0, 5.5},
                                  Point2d{17.0, 8.0}, Point2d{27.0, 7.0},
                                  Point2d{36.0, 4.0}};
  const std::vector<Point2d> right{Point2d{0.0, -5.0}, Point2d{8.0, -4.5},
                                   Point2d{17.0, -2.0}, Point2d{27.0, -3.0},
                                   Point2d{36.0, -6.0}};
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
      EXPECT_NEAR(actual.signed_lateral_m, expected.signed_lateral_m, 1.0e-12);
      EXPECT_EQ(actual.inside, expected.inside);
    }
  }
}

TEST(TrackSurfaceModel, DuplicateClosingEndpointMatchesExhaustiveGeometry) {
  const std::vector<Point2d> outer{Point2d{-10.0, -10.0}, Point2d{10.0, -10.0},
                                   Point2d{10.0, 10.0}, Point2d{-10.0, 10.0},
                                   Point2d{-10.0, -10.0}};
  const std::vector<Point2d> inner{Point2d{-4.0, -4.0}, Point2d{4.0, -4.0},
                                   Point2d{4.0, 4.0}, Point2d{-4.0, 4.0},
                                   Point2d{-4.0, -4.0}};
  TrackSurfaceModel indexed;
  indexed.set_boundaries(outer, inner);
  ASSERT_TRUE(indexed.closed());

  for (const Point2d query : {Point2d{-10.0, -10.0}, Point2d{-9.0, -8.0},
                              Point2d{0.0, 0.0}, Point2d{12.0, 3.0}}) {
    const auto expected = reference_projection(outer, inner, query, 0.0, true);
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

  const auto fit = variance_minimizing_heading(points, 1.0 * kPi / 180.0);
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

TEST(FixedRectangle, SoftBoundaryCenterBlendsContinuousL2Evidence) {
  const std::vector<Point2d> points{
      Point2d{0.0, 0.0},
      Point2d{1.0, 0.0},
      Point2d{1.0, 1.0},
  };
  const auto fit = place_fixed_rectangle(points, 0.0, 4.0, 2.0, 0.0);
  ASSERT_TRUE(fit.valid);

  // The hard paper-aligned rule selects u=max and v=min for this sample.
  EXPECT_NEAR(fit.center.x, -1.0, 1.0e-12);
  EXPECT_NEAR(fit.center.y, 1.0, 1.0e-12);

  const double root_two = std::sqrt(2.0);
  const double expected_u = (2.0 - root_two) / (1.0 + root_two);
  const double expected_v = root_two / (1.0 + root_two);
  EXPECT_NEAR(fit.soft_boundary_center.x, expected_u, 1.0e-12);
  EXPECT_NEAR(fit.soft_boundary_center.y, expected_v, 1.0e-12);
}

TEST(RobustSizeGate, UsesLinearTwoAndNinetyEightPercentQuantiles) {
  const std::vector<Point2d> points{
      Point2d{0.0, 0.0}, Point2d{1.0, 0.0}, Point2d{2.0, 0.0},
      Point2d{3.0, 0.0}, Point2d{4.0, 0.0}, Point2d{10.0, 0.0},
  };
  // n=6: Q(.02)=0.1 and Q(.98)=9.4.
  EXPECT_NEAR(trimmed_longest_planar_span(points, 0.0, 0.02), 9.3,
              1.0e-12);
  EXPECT_THROW(trimmed_longest_planar_span(points, 0.0, 0.5),
               std::invalid_argument);
}

TEST(OrientedVehicleIou, CoversPlanarRotationTranslationAndAxialHeading) {
  constexpr double length = 4.0;
  constexpr double width = 2.0;
  const Pose2d reference{3.0, -2.0, 0.37};
  EXPECT_NEAR(oriented_vehicle_iou(reference, reference, length, width), 1.0,
              1.0e-12);
  EXPECT_NEAR(oriented_vehicle_iou(
                  reference,
                  Pose2d{reference.x, reference.y, reference.yaw + kPi}, length,
                  width),
              1.0, 1.0e-12);
  EXPECT_NEAR(
      oriented_vehicle_iou(Pose2d{}, Pose2d{2.0, 0.0, 0.0}, length, width),
      1.0 / 3.0, 1.0e-12);
  EXPECT_NEAR(oriented_vehicle_iou(Pose2d{}, Pose2d{0.0, 0.0, 0.5 * kPi},
                                   length, width),
              1.0 / 3.0, 1.0e-12);
  EXPECT_NEAR(
      oriented_vehicle_iou(Pose2d{}, Pose2d{4.0, 0.0, 0.0}, length, width), 0.0,
      1.0e-12);
  EXPECT_DOUBLE_EQ(
      oriented_vehicle_iou(Pose2d{}, Pose2d{20.0, 0.0, 0.0}, length, width),
      0.0);
}

TEST(OrientedVehicleIou, RejectsInvalidGeometry) {
  EXPECT_THROW(oriented_vehicle_iou(
                   Pose2d{},
                   Pose2d{0.0, 0.0, std::numeric_limits<double>::infinity()},
                   4.0, 2.0),
               std::invalid_argument);
  EXPECT_THROW(oriented_vehicle_iou(Pose2d{}, Pose2d{}, 0.0, 2.0),
               std::invalid_argument);
}

TEST(EgoFootprintFilter, RemovesOverlapKeepsTightRearAndPreservesOrder) {
  constexpr double length = 4.0;
  constexpr double width = 2.0;
  constexpr double threshold = 0.01;
  const Pose2d ego{10.0, 5.0, 0.4};
  const auto pose_at_longitudinal_offset = [&ego](double offset) {
    return Pose2d{ego.x + std::cos(ego.yaw) * offset,
                  ego.y + std::sin(ego.yaw) * offset, ego.yaw};
  };
  const auto tight_rear = pose_at_longitudinal_offset(-(length + 1.0e-3));
  const auto ego_overlap = pose_at_longitudinal_offset(0.1);
  const auto far_forward = pose_at_longitudinal_offset(2.0 * length);
  EXPECT_DOUBLE_EQ(oriented_vehicle_iou(tight_rear, ego, length, width), 0.0);

  std::vector<VehicleDetection2d> candidates{
      detection(30, tight_rear.x, tight_rear.y, tight_rear.yaw, 10U, 8U, 7U,
                -1.0),
      detection(10, ego_overlap.x, ego_overlap.y, ego_overlap.yaw, 10U, 8U, 7U,
                -1.0),
      detection(20, far_forward.x, far_forward.y, far_forward.yaw, 10U, 8U, 7U,
                -1.0),
  };

  std::size_t filtered = 99U;
  const auto retained = filter_ego_footprint_overlaps(
      candidates, ego, length, width, threshold, &filtered);
  ASSERT_EQ(retained.size(), 2U);
  EXPECT_EQ(retained[0].cluster_label, 30);
  EXPECT_EQ(retained[1].cluster_label, 20);
  EXPECT_EQ(filtered, 1U);
}

TEST(EgoFootprintFilter, UsesStrictGreaterThanThreshold) {
  constexpr double length = 4.0;
  constexpr double width = 2.0;
  const Pose2d ego{};
  const auto candidate = detection(7, 2.0, 0.0, 0.0, 10U, 8U, 7U, -1.0);
  const double overlap =
      oriented_vehicle_iou(candidate.pose_in_base, ego, length, width);
  ASSERT_GT(overlap, 0.0);

  std::size_t filtered = 99U;
  const auto equal_threshold = filter_ego_footprint_overlaps(
      {candidate}, ego, length, width, overlap, &filtered);
  ASSERT_EQ(equal_threshold.size(), 1U);
  EXPECT_EQ(equal_threshold.front().cluster_label, 7);
  EXPECT_EQ(filtered, 0U);

  const auto lower_threshold = filter_ego_footprint_overlaps(
      {candidate}, ego, length, width, std::nextafter(overlap, 0.0), &filtered);
  EXPECT_TRUE(lower_threshold.empty());
  EXPECT_EQ(filtered, 1U);
}

TEST(EgoFootprintFilter, RejectsInvalidContractInputs) {
  const auto candidate = detection(7, 1.0, 2.0, 0.3, 10U, 8U, 7U, -1.0);
  auto invalid_detection = candidate;
  invalid_detection.pose_in_base.y =
      std::numeric_limits<double>::quiet_NaN();

  EXPECT_THROW(filter_ego_footprint_overlaps(
                   {candidate},
                   Pose2d{0.0, 0.0,
                          std::numeric_limits<double>::infinity()},
                   4.0, 2.0, 0.01),
               std::invalid_argument);
  EXPECT_THROW(filter_ego_footprint_overlaps({invalid_detection}, Pose2d{},
                                             4.0, 2.0, 0.01),
               std::invalid_argument);
  EXPECT_THROW(filter_ego_footprint_overlaps({candidate}, Pose2d{}, 0.0, 2.0,
                                             0.01),
               std::invalid_argument);
  EXPECT_THROW(filter_ego_footprint_overlaps(
                   {candidate}, Pose2d{}, 4.0, 2.0,
                   std::numeric_limits<double>::quiet_NaN()),
               std::invalid_argument);
  EXPECT_THROW(filter_ego_footprint_overlaps({candidate}, Pose2d{}, 4.0, 2.0,
                                             -0.01),
               std::invalid_argument);
  EXPECT_THROW(filter_ego_footprint_overlaps({candidate}, Pose2d{}, 4.0, 2.0,
                                             1.0),
               std::invalid_argument);
}

TEST(DuplicateSuppression, SelectsStrongestEvidenceAndRestoresInputOrder) {
  const std::vector<VehicleDetection2d> candidates{
      detection(30, 0.0, 0.0, 0.0, 30U, 25U, 24U, -2.0),
      detection(10, 0.2, 0.0, 0.02, 50U, 40U, 38U, -1.0),
      detection(20, 12.0, 0.0, 0.0, 12U, 10U, 9U, -3.0),
  };
  std::size_t suppressed = 99U;
  const auto retained =
      suppress_duplicate_detections(candidates, 4.0, 2.0, 0.05, &suppressed);
  ASSERT_EQ(retained.size(), 2U);
  EXPECT_EQ(retained[0].cluster_label, 10);
  EXPECT_EQ(retained[1].cluster_label, 20);
  EXPECT_EQ(suppressed, 1U);
}

TEST(DuplicateSuppression, AppliesDeterministicGreedyChainRule) {
  // The strong middle box overlaps both neighbors, while the two neighbors
  // do not overlap each other. Greedy NMS must retain only the middle box.
  const std::vector<VehicleDetection2d> candidates{
      detection(1, -2.5, 0.0, 0.0, 20U, 20U, 20U, -1.0),
      detection(2, 0.0, 0.0, 0.0, 100U, 100U, 100U, -1.0),
      detection(3, 2.5, 0.0, 0.0, 20U, 20U, 20U, -1.0),
  };
  const auto retained =
      suppress_duplicate_detections(candidates, 4.0, 2.0, 0.10);
  ASSERT_EQ(retained.size(), 1U);
  EXPECT_EQ(retained.front().cluster_label, 2);
}

TEST(DuplicateSuppression, UsesPublishedEvidenceTieBreakHierarchy) {
  const std::vector<VehicleDetection2d> candidates{
      detection(40, 0.0, 0.0, 0.0, 50U, 30U, 20U, -3.0),
      detection(30, 0.0, 0.0, 0.0, 50U, 31U, 1U, -100.0),
      detection(20, 0.0, 0.0, 0.0, 50U, 31U, 2U, -100.0),
      detection(10, 0.0, 0.0, 0.0, 50U, 31U, 2U, -2.0),
  };
  const auto retained =
      suppress_duplicate_detections(candidates, 4.0, 2.0, 0.05);
  ASSERT_EQ(retained.size(), 1U);
  EXPECT_EQ(retained.front().cluster_label, 10);
}

TEST(DuplicateSuppression, RanksEquationFiveSelectedSupportBeforeRefSupport) {
  const std::vector<VehicleDetection2d> candidates{
      detection(1, 0.0, 0.0, 0.0, 50U, 10U, 10U, -1.0),
      detection(2, 0.0, 0.0, 0.0, 50U, 0U, 100U, -2.0),
  };
  const auto retained =
      suppress_duplicate_detections(candidates, 4.0, 2.0, 0.05);
  ASSERT_EQ(retained.size(), 1U);
  EXPECT_EQ(retained.front().cluster_label, 2);
}

TEST(DuplicateSuppression, RejectsInvalidThresholdAndPreservesSingleton) {
  const auto singleton = detection(7, 1.0, 2.0, 0.3, 10U, 8U, 7U, -1.0);
  std::size_t suppressed = 9U;
  const auto retained =
      suppress_duplicate_detections({singleton}, 4.0, 2.0, 0.05, &suppressed);
  ASSERT_EQ(retained.size(), 1U);
  EXPECT_EQ(retained.front().cluster_label, 7);
  EXPECT_EQ(suppressed, 0U);
  EXPECT_THROW(suppress_duplicate_detections({singleton}, 4.0, 2.0, 0.0),
               std::invalid_argument);
}

TEST(DuplicateSuppression, UsesInclusivePhysicalIntersectionBoundary) {
  constexpr double length = 4.0;
  constexpr double width = 2.0;
  constexpr double laguna_threshold = 0.10;
  const double center_offset =
      length * (1.0 - laguna_threshold) / (1.0 + laguna_threshold);
  const auto stronger = detection(1, 0.0, 0.0, 0.0, 100U, 100U, 100U, -1.0);
  const auto weaker =
      detection(2, center_offset, 0.0, 0.0, 10U, 10U, 10U, -2.0);
  const double overlap = oriented_vehicle_iou(
      stronger.pose_in_base, weaker.pose_in_base, length, width);
  ASSERT_NEAR(overlap, laguna_threshold, 1.0e-12);

  const auto inclusive =
      suppress_duplicate_detections({stronger, weaker}, length, width, overlap);
  ASSERT_EQ(inclusive.size(), 1U);
  EXPECT_EQ(inclusive.front().cluster_label, 1);

  const auto above = suppress_duplicate_detections(
      {stronger, weaker}, length, width,
      std::nextafter(overlap, std::numeric_limits<double>::infinity()));
  EXPECT_EQ(above.size(), 2U);
}

TEST(DuplicateSuppression, DoesNotCapNonIntersectingDetectionCount) {
  constexpr double length = 4.0;
  constexpr double width = 2.0;
  const std::vector<VehicleDetection2d> candidates{
      detection(1, 0.0, 0.0, 0.0, 40U, 40U, 40U, -1.0),
      detection(2, 4.1, 0.0, 0.0, 30U, 30U, 30U, -2.0),
      detection(3, 8.2, 0.0, 0.0, 20U, 20U, 20U, -3.0),
      detection(4, 12.3, 0.0, 0.0, 10U, 10U, 10U, -4.0),
  };

  const auto retained =
      suppress_duplicate_detections(candidates, length, width, 0.10);
  ASSERT_EQ(retained.size(), candidates.size());
  for (std::size_t index = 0U; index < candidates.size(); ++index) {
    EXPECT_EQ(retained[index].cluster_label, candidates[index].cluster_label);
  }
}

TEST(DuplicateSuppression, PreservesDistinctVehiclesWithPositiveClearance) {
  constexpr double length = 4.0;
  constexpr double width = 2.0;
  constexpr double threshold = 0.01;
  const auto ego_lane =
      detection(1, 0.0, 0.0, 0.0, 100U, 100U, 100U, -1.0);
  const auto close_follower =
      detection(2, 4.01, 0.0, 0.0, 90U, 90U, 90U, -2.0);
  const auto side_by_side =
      detection(3, 0.0, 2.01, 0.0, 80U, 80U, 80U, -3.0);

  EXPECT_DOUBLE_EQ(oriented_vehicle_iou(ego_lane.pose_in_base,
                                        close_follower.pose_in_base, length,
                                        width),
                   0.0);
  EXPECT_DOUBLE_EQ(oriented_vehicle_iou(ego_lane.pose_in_base,
                                        side_by_side.pose_in_base, length,
                                        width),
                   0.0);
  const auto retained = suppress_duplicate_detections(
      {ego_lane, close_follower, side_by_side}, length, width, threshold);
  EXPECT_EQ(retained.size(), 3U);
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
  vehicle.mean_relative_time_s = -0.024;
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
  EXPECT_DOUBLE_EQ(result.detections.front().measurement_time_offset_s,
                   -0.024);
  EXPECT_EQ(result.stats.rejected_size, 1U);
  EXPECT_EQ(result.stats.rejected_track, 1U);
  EXPECT_EQ(result.stats.reference_selected, 1U);
  EXPECT_EQ(result.stats.variance_selected, 0U);
}

TEST(VehiclePoseEstimator,
     OperatingRangeIsRadialSymmetricAndDoesNotCapTargets) {
  auto track = broad_operating_range_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.maximum_operating_range_m = 100.0;
  config.ego_rear_to_cg_x_m = 1.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  const std::vector<ClusterObservation> clusters{
      rectangular_cluster(1, 99.9, 0.0),
      rectangular_cluster(2, -99.9, 0.0),
      rectangular_cluster(3, 0.0, 99.9),
      rectangular_cluster(4, 0.0, -99.9),
      rectangular_cluster(5, 100.1, 0.0),
      rectangular_cluster(6, -100.1, 0.0),
      rectangular_cluster(7, 0.0, 100.1),
      rectangular_cluster(8, 0.0, -100.1),
  };

  // EGO map->cg x=1 and rear->cg x=1 makes base and map coordinates equal.
  const auto result = estimator.estimate(clusters, Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(result.detections.size(), 4U);
  for (std::size_t index = 0U; index < result.detections.size(); ++index) {
    EXPECT_EQ(result.detections[index].cluster_label,
              static_cast<std::int32_t>(index + 1U));
  }
  EXPECT_EQ(result.stats.rejected_operating_range, 4U);
  EXPECT_EQ(result.stats.rejected_track, 0U);
  EXPECT_EQ(result.stats.rejected_size, 0U);
}

TEST(VehiclePoseEstimator, OperatingRangeAndTrackGatesPrecedeMbrFit) {
  auto track = broad_operating_range_track();
  VehiclePoseEstimationConfig config;
  config.maximum_operating_range_m = 300.0;
  config.ego_rear_to_cg_x_m = 1.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  ClusterObservation beyond_range;
  beyond_range.label = 31;
  beyond_range.points = {Point3d{399.0, 0.0, 0.0},
                         Point3d{400.0, 0.0, 0.0},
                         Point3d{401.0, 0.0, 0.0}};
  ClusterObservation outside_track;
  outside_track.label = 32;
  outside_track.points = {Point3d{-1.0, 200.0, 0.0},
                          Point3d{0.0, 200.0, 0.0},
                          Point3d{1.0, 200.0, 0.0}};

  const auto result = estimator.estimate(
      {beyond_range, outside_track}, Pose2d{1.0, 0.0, 0.0});
  EXPECT_TRUE(result.detections.empty());
  EXPECT_EQ(result.stats.rejected_operating_range, 1U);
  EXPECT_EQ(result.stats.rejected_track, 1U);
  EXPECT_EQ(result.stats.rejected_pose_fit, 0U);
}

TEST(VehiclePoseEstimator, RejectsNonFiniteClusterMeasurementTime) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  ClusterObservation cluster;
  cluster.label = 23;
  cluster.mean_relative_time_s =
      std::numeric_limits<double>::quiet_NaN();
  for (const auto &point :
       rectangle_perimeter(4.0, 1.8, 0.0, 11.0, 0.0)) {
    cluster.points.push_back(Point3d{point.x, point.y, 0.0});
  }

  const auto result =
      estimator.estimate({cluster}, Pose2d{1.0, 0.0, 0.0});
  EXPECT_TRUE(result.detections.empty());
  EXPECT_EQ(result.stats.rejected_non_finite, 1U);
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

  const auto result = estimator.estimate({collinear}, Pose2d{1.0, 0.0, 0.0});
  EXPECT_TRUE(result.detections.empty());
  EXPECT_EQ(result.stats.rejected_pose_fit, 1U);
  EXPECT_EQ(result.stats.rejected_size, 0U);
}

TEST(VehiclePoseEstimator, RobustSizeGateTrimsSparseOutlierButKeepsHardCap) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.vehicle_length_m = 4.8;
  config.vehicle_width_m = 2.0;
  config.ego_rear_to_cg_x_m = 1.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  ClusterObservation sparse_outlier;
  sparse_outlier.label = 21;
  for (const auto &point : rectangle_perimeter(4.0, 1.8, 0.0, 11.0, 0.0)) {
    sparse_outlier.points.push_back(Point3d{point.x, point.y, 0.5});
  }
  // Extreme length is 5.1 m: above nominal but below the 1.10 hard cap.
  sparse_outlier.points.push_back(Point3d{14.1, 0.0, 0.5});

  ClusterObservation broad_object;
  broad_object.label = 22;
  for (const auto &point : rectangle_perimeter(5.2, 1.8, 0.0, 11.0, 0.0)) {
    broad_object.points.push_back(Point3d{point.x, point.y, 0.5});
  }

  const auto result = estimator.estimate(
      {sparse_outlier, broad_object}, Pose2d{1.0, 0.0, 0.0});
  ASSERT_EQ(result.detections.size(), 1U);
  EXPECT_EQ(result.detections.front().cluster_label, 21);
  EXPECT_EQ(result.stats.accepted_robust_size, 1U);
  EXPECT_EQ(result.stats.rejected_size, 1U);
  EXPECT_DOUBLE_EQ(result.detections.front().observed_length_m, 5.1);

  // Quantiles are a gate only.  Once admitted, the complete observation
  // remains the input to the paper-aligned REF/VAR fit and its operational
  // soft center; silently trimming here would change Equation (5)'s evidence.
  std::vector<Point2d> original_planar_points;
  original_planar_points.reserve(sparse_outlier.points.size());
  for (const auto &point : sparse_outlier.points) {
    original_planar_points.push_back(Point2d{point.x, point.y});
  }
  const auto original_point_fit = place_fixed_rectangle(
      original_planar_points, result.detections.front().pose_in_base.yaw,
      config.vehicle_length_m, config.vehicle_width_m,
      config.fixed_rectangle_inlier_margin_m);
  ASSERT_TRUE(original_point_fit.valid);
  EXPECT_EQ(result.detections.front().point_count, sparse_outlier.points.size());
  EXPECT_NEAR(result.detections.front().pose_in_base.x,
              original_point_fit.center.x, 1.0e-12);
  EXPECT_NEAR(result.detections.front().pose_in_base.y,
              original_point_fit.center.y, 1.0e-12);
  EXPECT_NEAR(result.detections.front().soft_boundary_center_in_base.x,
              original_point_fit.soft_boundary_center.x, 1.0e-12);
  EXPECT_NEAR(result.detections.front().soft_boundary_center_in_base.y,
              original_point_fit.soft_boundary_center.y, 1.0e-12);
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
  EXPECT_LT(
      axial_angle_distance(result.detections.front().pose_in_base.yaw, yaw),
      1.1 * kPi / 180.0);
  EXPECT_GT(result.detections.front().variance_inliers,
            result.detections.front().reference_inliers);
}

TEST(VehiclePoseEstimator, ReversingTrackFlipsDirectedReferenceDetection) {
  auto forward_track = straight_track();
  TrackSurfaceModel reverse_track;
  reverse_track.set_boundaries({Point2d{30.0, 4.0}, Point2d{20.0, 4.0},
                                Point2d{10.0, 4.0}, Point2d{0.0, 4.0}},
                               {Point2d{30.0, -4.0}, Point2d{20.0, -4.0},
                                Point2d{10.0, -4.0}, Point2d{0.0, -4.0}});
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
  EXPECT_NEAR(
      std::abs(wrap_angle(reverse_result.detections.front().pose_in_base.yaw -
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

TEST(VehiclePoseEstimator,
     FinalizesSoftCenterThenAppliesFrozenRadialTangentialBias) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.ego_rear_to_cg_x_m = 1.0;
  config.center_bias_min_range_m = 12.0;
  config.center_bias_max_range_m = 100.0;
  config.radial_bias_intercept_m = 2.0;
  config.radial_bias_slope = 0.0;
  config.tangential_bias_intercept_m = 1.0;
  config.tangential_bias_slope = 0.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  auto in_domain = detection(1, -50.0, -50.0, 0.3, 10U, 8U, 7U, -1.0);
  in_domain.pose_in_map = Pose2d{-50.0, -50.0, 1.2};
  in_domain.soft_boundary_center_in_base = Point2d{20.0, 0.0};
  auto below_domain = detection(2, -60.0, -60.0, -0.4, 9U, 7U, 6U, -2.0);
  below_domain.pose_in_map = Pose2d{-60.0, -60.0, -1.1};
  below_domain.soft_boundary_center_in_base = Point2d{3.0, 4.0};
  std::vector<VehicleDetection2d> retained{in_domain, below_domain};

  const auto corrected = estimator.finalize_retained_detections(
      retained, Pose2d{10.0, 5.0, 0.5 * kPi});
  ASSERT_EQ(corrected, 2U);
  EXPECT_NEAR(retained[0].pose_in_base.x, 18.0, 1.0e-12);
  EXPECT_NEAR(retained[0].pose_in_base.y, -1.0, 1.0e-12);
  EXPECT_NEAR(retained[0].pose_in_map.x, 11.0, 1.0e-12);
  EXPECT_NEAR(retained[0].pose_in_map.y, 22.0, 1.0e-12);
  EXPECT_DOUBLE_EQ(retained[0].pose_in_base.yaw, 0.3);
  EXPECT_DOUBLE_EQ(retained[0].pose_in_map.yaw, 1.2);

  // Below the fitted domain, smoothstep gain prevents a hard position jump.
  const double normalized = 5.0 / 12.0;
  const double gain =
      normalized * normalized * (3.0 - 2.0 * normalized);
  const double expected_x = 3.0 - 0.4 * gain;
  const double expected_y = 4.0 - 2.2 * gain;
  EXPECT_NEAR(retained[1].pose_in_base.x, expected_x, 1.0e-12);
  EXPECT_NEAR(retained[1].pose_in_base.y, expected_y, 1.0e-12);
  EXPECT_NEAR(retained[1].pose_in_map.x, 10.0 - expected_y, 1.0e-12);
  EXPECT_NEAR(retained[1].pose_in_map.y, 4.0 + expected_x, 1.0e-12);
}

TEST(VehiclePoseEstimator,
     StrongVarianceVehicleScaleFitBypassesOnlyFrozenBias) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.ego_rear_to_cg_x_m = 1.0;
  config.center_bias_min_range_m = 12.0;
  config.center_bias_max_range_m = 100.0;
  config.radial_bias_intercept_m = 2.0;
  config.radial_bias_slope = 0.0;
  config.tangential_bias_intercept_m = 1.0;
  config.tangential_bias_slope = 0.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  auto candidate = detection(1, -50.0, -50.0, 0.3, 100U, 80U, 85U, -1.0);
  candidate.heading_source = HeadingSource::kVariance;
  candidate.observed_length_m = 2.0;
  candidate.observed_width_m = 1.0;
  candidate.soft_boundary_center_in_base = Point2d{20.0, 0.0};
  std::vector<VehicleDetection2d> retained{candidate};

  EXPECT_EQ(
      estimator.finalize_retained_detections(retained, Pose2d{10.0, 5.0, 0.0}),
      0U);
  EXPECT_TRUE(retained.front().strong_variance_bias_bypassed);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_base.x, 20.0);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_base.y, 0.0);
  // The base-frame origin is the rear axle: x=20 m is 19 m ahead of the
  // ego CG, whose map x is 10 m.
  EXPECT_DOUBLE_EQ(retained.front().pose_in_map.x, 29.0);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_map.y, 5.0);
}

TEST(VehiclePoseEstimator,
     StrongVarianceBiasGuardRejectsWeakSparseAndReferenceFits) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.radial_bias_intercept_m = 2.0;
  config.radial_bias_slope = 0.0;
  config.tangential_bias_intercept_m = 0.0;
  config.tangential_bias_slope = 0.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  const auto make_candidate =
      [](HeadingSource source, std::size_t points,
         std::size_t reference_inliers, std::size_t variance_inliers,
         double observed_length, double observed_width) {
        auto candidate = detection(1, 0.0, 0.0, 0.0, points, reference_inliers,
                                   variance_inliers, -1.0);
        candidate.heading_source = source;
        candidate.observed_length_m = observed_length;
        candidate.observed_width_m = observed_width;
        candidate.soft_boundary_center_in_base = Point2d{20.0, 0.0};
        return candidate;
      };

  std::vector<VehicleDetection2d> retained{
      make_candidate(HeadingSource::kReference, 100U, 80U, 90U, 3.0, 1.5),
      make_candidate(HeadingSource::kVariance, 99U, 79U, 89U, 3.0, 1.5),
      make_candidate(HeadingSource::kVariance, 100U, 80U, 84U, 3.0, 1.5),
      make_candidate(HeadingSource::kVariance, 100U, 80U, 90U, 1.9, 1.5),
      make_candidate(HeadingSource::kVariance, 100U, 80U, 90U, 3.0, 0.9)};

  EXPECT_EQ(estimator.finalize_retained_detections(retained, Pose2d{}), 5U);
  for (const auto &candidate : retained) {
    EXPECT_FALSE(candidate.strong_variance_bias_bypassed);
    EXPECT_DOUBLE_EQ(candidate.pose_in_base.x, 18.0);
    EXPECT_DOUBLE_EQ(candidate.pose_in_base.y, 0.0);
  }
}

TEST(VehiclePoseEstimator, StrongVarianceBiasBypassCanBeDisabled) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.strong_variance_bias_bypass_enabled = false;
  config.radial_bias_intercept_m = 2.0;
  config.radial_bias_slope = 0.0;
  config.tangential_bias_intercept_m = 0.0;
  config.tangential_bias_slope = 0.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  auto candidate = detection(1, 0.0, 0.0, 0.0, 100U, 80U, 90U, -1.0);
  candidate.heading_source = HeadingSource::kVariance;
  candidate.observed_length_m = 3.0;
  candidate.observed_width_m = 1.5;
  candidate.soft_boundary_center_in_base = Point2d{20.0, 0.0};
  std::vector<VehicleDetection2d> retained{candidate};

  EXPECT_EQ(estimator.finalize_retained_detections(retained, Pose2d{}), 1U);
  EXPECT_FALSE(retained.front().strong_variance_bias_bypassed);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_base.x, 18.0);
}

TEST(VehiclePoseEstimator, DisabledFrozenBiasNeedsNoBypass) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.offline_reference_bias_correction_enabled = false;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });

  auto candidate = detection(1, 0.0, 0.0, 0.0, 100U, 80U, 90U, -1.0);
  candidate.heading_source = HeadingSource::kVariance;
  candidate.observed_length_m = 3.0;
  candidate.observed_width_m = 1.5;
  candidate.soft_boundary_center_in_base = Point2d{20.0, 0.0};
  std::vector<VehicleDetection2d> retained{candidate};

  EXPECT_EQ(estimator.finalize_retained_detections(retained, Pose2d{}), 0U);
  EXPECT_FALSE(retained.front().strong_variance_bias_bypassed);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_base.x, 20.0);
}

TEST(VehiclePoseEstimator, BiasCorrectionIsContinuousAcrossFitRangeBounds) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.ego_rear_to_cg_x_m = 1.0;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });
  constexpr double delta = 1.0e-7;
  std::vector<VehicleDetection2d> retained;
  for (const double range :
       {config.center_bias_min_range_m - delta,
        config.center_bias_min_range_m + delta,
        config.center_bias_max_range_m - delta,
        config.center_bias_max_range_m + delta}) {
    auto candidate =
        detection(1, 0.0, 0.0, 0.0, 10U, 8U, 7U, -1.0);
    candidate.soft_boundary_center_in_base = Point2d{range, 0.0};
    retained.push_back(candidate);
  }
  EXPECT_EQ(estimator.finalize_retained_detections(retained, Pose2d{}), 4U);
  EXPECT_LT(std::hypot(retained[0].pose_in_base.x -
                           retained[1].pose_in_base.x,
                       retained[0].pose_in_base.y -
                           retained[1].pose_in_base.y),
            4.0 * delta);
  EXPECT_LT(std::hypot(retained[2].pose_in_base.x -
                           retained[3].pose_in_base.x,
                       retained[2].pose_in_base.y -
                           retained[3].pose_in_base.y),
            4.0 * delta);
}

TEST(VehiclePoseEstimator, RejectsInvalidOfflineBiasDomain) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.center_bias_min_range_m = 100.0;
  config.center_bias_max_range_m = 12.0;
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track,
                           [](double, double) { return 0.0; }),
      std::invalid_argument);
}

TEST(VehiclePoseEstimator, RejectsInvalidMaximumOperatingRange) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.maximum_operating_range_m = 0.0;
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track, [](double, double) { return 0.0; }),
      std::invalid_argument);

  config = VehiclePoseEstimationConfig{};
  config.maximum_operating_range_m =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track, [](double, double) { return 0.0; }),
      std::invalid_argument);

  config = VehiclePoseEstimationConfig{};
  config.maximum_operating_range_m =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track, [](double, double) { return 0.0; }),
      std::invalid_argument);
}

TEST(VehiclePoseEstimator, RejectsInvalidStrongVarianceBiasGuardThresholds) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.strong_variance_bias_bypass_minimum_point_count = 0U;
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track, [](double, double) { return 0.0; }),
      std::invalid_argument);

  config = VehiclePoseEstimationConfig{};
  config.strong_variance_bias_bypass_minimum_gap_ratio = 1.01;
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track, [](double, double) { return 0.0; }),
      std::invalid_argument);

  config = VehiclePoseEstimationConfig{};
  config.strong_variance_bias_bypass_minimum_observed_width_m = 0.0;
  EXPECT_THROW(
      VehiclePoseEstimator(config, &track, [](double, double) { return 0.0; }),
      std::invalid_argument);
}

TEST(VehiclePoseEstimator, CanDisableOperationalSoftCenterForPaperAblation) {
  auto track = straight_track();
  VehiclePoseEstimationConfig config;
  config.soft_boundary_center_enabled = false;
  config.offline_reference_bias_correction_enabled = false;
  VehiclePoseEstimator estimator(config, &track,
                                 [](double, double) { return 0.0; });
  auto candidate = detection(1, 7.0, 8.0, 0.3, 10U, 8U, 7U, -1.0);
  candidate.pose_in_map = Pose2d{9.0, 10.0, 0.4};
  candidate.soft_boundary_center_in_base = Point2d{20.0, 30.0};
  candidate.strong_variance_bias_bypassed = true;
  std::vector<VehicleDetection2d> retained{candidate};
  EXPECT_EQ(estimator.finalize_retained_detections(retained, Pose2d{}), 0U);
  EXPECT_FALSE(retained.front().strong_variance_bias_bypassed);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_base.x, 7.0);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_base.y, 8.0);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_map.x, 9.0);
  EXPECT_DOUBLE_EQ(retained.front().pose_in_map.y, 10.0);
}

} // namespace
} // namespace lidar_detection
