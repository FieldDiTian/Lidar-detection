#include "lidar_detection/pose_interpolator.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace lidar_detection {

PoseInterpolationResult
interpolate_pose2d(const std::vector<TimedPose2d> &samples,
                   std::int64_t requested_stamp_ns,
                   double maximum_side_gap_s) {
  if (!std::isfinite(maximum_side_gap_s) || maximum_side_gap_s <= 0.0) {
    throw std::invalid_argument("maximum_side_gap_s must be finite and positive");
  }
  if (samples.empty()) {
    return {};
  }

  std::map<std::int64_t, Pose2d> ordered;
  for (const auto &sample : samples) {
    if (!std::isfinite(sample.pose.x) || !std::isfinite(sample.pose.y) ||
        !std::isfinite(sample.pose.yaw)) {
      PoseInterpolationResult result;
      result.failure = PoseInterpolationFailure::kNonFinite;
      return result;
    }
    ordered[sample.stamp_ns] = sample.pose;
  }
  const auto after = ordered.lower_bound(requested_stamp_ns);
  if (after != ordered.end() && after->first == requested_stamp_ns) {
    PoseInterpolationResult result;
    result.valid = true;
    result.pose = after->second;
    result.before_gap_s = 0.0;
    result.after_gap_s = 0.0;
    result.failure = PoseInterpolationFailure::kNone;
    return result;
  }
  if (after == ordered.begin() || after == ordered.end()) {
    PoseInterpolationResult result;
    result.failure = PoseInterpolationFailure::kUnbracketed;
    return result;
  }
  const auto before = std::prev(after);
  const auto bracket_ns = after->first - before->first;
  if (bracket_ns <= 0) {
    PoseInterpolationResult result;
    result.failure = PoseInterpolationFailure::kInvalidBracket;
    return result;
  }

  const double before_gap_s =
      static_cast<double>(requested_stamp_ns - before->first) / 1.0e9;
  const double after_gap_s =
      static_cast<double>(after->first - requested_stamp_ns) / 1.0e9;
  if (before_gap_s > maximum_side_gap_s ||
      after_gap_s > maximum_side_gap_s) {
    PoseInterpolationResult result;
    result.before_gap_s = before_gap_s;
    result.after_gap_s = after_gap_s;
    result.failure = PoseInterpolationFailure::kSideGap;
    return result;
  }

  const double fraction =
      static_cast<double>(requested_stamp_ns - before->first) /
      static_cast<double>(bracket_ns);
  const double yaw_delta = wrap_angle(after->second.yaw - before->second.yaw);
  PoseInterpolationResult result;
  result.valid = true;
  result.pose =
      Pose2d{before->second.x +
                 fraction * (after->second.x - before->second.x),
             before->second.y +
                 fraction * (after->second.y - before->second.y),
             wrap_angle(before->second.yaw + fraction * yaw_delta)};
  result.before_gap_s = before_gap_s;
  result.after_gap_s = after_gap_s;
  result.failure = PoseInterpolationFailure::kNone;
  return result;
}

} // namespace lidar_detection
