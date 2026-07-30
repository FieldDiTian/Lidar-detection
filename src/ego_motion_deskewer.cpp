#include "lidar_detection/ego_motion_deskewer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lidar_detection {
namespace {

constexpr double kNanosecondsPerSecond = 1.0e9;
constexpr long double kNanosecondsPerSecondLongDouble = 1.0e9L;
constexpr long double kInt64MinimumLongDouble = -9223372036854775808.0L;
constexpr long double kInt64MaximumExclusiveLongDouble =
    9223372036854775808.0L;
constexpr double kQuaternionNormMinimum = 1.0e-12;
constexpr double kRigidTolerance = 1.0e-9;

bool finite_vector(const Eigen::Vector3d &value) {
  return value.array().isFinite().all();
}

bool valid_rigid_transform(const Eigen::Isometry3d &transform) {
  if (!transform.matrix().array().isFinite().all()) {
    return false;
  }
  const Eigen::Matrix3d rotation = transform.linear();
  return (rotation.transpose() * rotation - Eigen::Matrix3d::Identity())
                 .cwiseAbs()
                 .maxCoeff() <= kRigidTolerance &&
         std::abs(rotation.determinant() - 1.0) <= kRigidTolerance;
}

bool normalized_pose(const Pose3d &input, Pose3d &output) {
  if (!finite_vector(input.translation) ||
      !input.orientation.coeffs().array().isFinite().all()) {
    return false;
  }
  const double norm = input.orientation.norm();
  if (!std::isfinite(norm) || norm <= kQuaternionNormMinimum) {
    return false;
  }
  output.translation = input.translation;
  output.orientation = input.orientation.normalized();
  return true;
}

bool rounded_int64(long double value, std::int64_t &output) {
  if (!std::isfinite(value)) {
    return false;
  }
  const long double rounded = std::round(value);
  // The half-open limits are exact even on platforms where converting
  // INT64_MAX to floating point rounds it up to 2^63. Never call llround
  // before proving that the rounded value is representable.
  if (rounded < kInt64MinimumLongDouble ||
      rounded >= kInt64MaximumExclusiveLongDouble) {
    return false;
  }
  output = static_cast<std::int64_t>(rounded);
  return true;
}

bool positive_duration_nanoseconds(double duration_s, std::int64_t &output) {
  return std::isfinite(duration_s) && duration_s > 0.0 &&
         rounded_int64(static_cast<long double>(duration_s) *
                           kNanosecondsPerSecondLongDouble,
                       output) &&
         output > 0;
}

bool capture_stamp(std::int64_t header_stamp_ns, double relative_time_s,
                   std::int64_t &output) {
  if (header_stamp_ns < 0 || !std::isfinite(relative_time_s)) {
    return false;
  }
  std::int64_t relative_ns_rounded = 0;
  if (!rounded_int64(static_cast<long double>(relative_time_s) *
                         kNanosecondsPerSecondLongDouble,
                     relative_ns_rounded)) {
    return false;
  }
  if ((relative_ns_rounded > 0 &&
       header_stamp_ns >
           std::numeric_limits<std::int64_t>::max() -
               relative_ns_rounded) ||
      (relative_ns_rounded < 0 &&
       header_stamp_ns <
           std::numeric_limits<std::int64_t>::min() -
               relative_ns_rounded)) {
    return false;
  }
  output = header_stamp_ns + relative_ns_rounded;
  return true;
}

struct InterpolationResult {
  bool valid{false};
  EgoMotionDeskewFailure failure{EgoMotionDeskewFailure::kNoPoseSamples};
  Pose3d pose;
  double before_gap_s{std::numeric_limits<double>::infinity()};
  double after_gap_s{std::numeric_limits<double>::infinity()};
};

struct CompactRigidTransform {
  std::array<double, 12U> values{};

  explicit CompactRigidTransform(const Eigen::Isometry3d &transform) {
    const auto &rotation = transform.linear();
    const auto &translation = transform.translation();
    values = {rotation(0, 0), rotation(0, 1), rotation(0, 2),
              translation.x(), rotation(1, 0), rotation(1, 1),
              rotation(1, 2), translation.y(), rotation(2, 0),
              rotation(2, 1), rotation(2, 2), translation.z()};
  }

  void apply(PointXYZIR &point) const noexcept {
    const double x = point.x;
    const double y = point.y;
    const double z = point.z;
    point.x = values[0U] * x + values[1U] * y + values[2U] * z + values[3U];
    point.y = values[4U] * x + values[5U] * y + values[6U] * z + values[7U];
    point.z =
        values[8U] * x + values[9U] * y + values[10U] * z + values[11U];
  }
};

using OrderedPoses = std::map<std::int64_t, Pose3d>;

InterpolationResult interpolate(const OrderedPoses &poses,
                                std::int64_t requested_stamp_ns,
                                std::int64_t maximum_side_gap_ns) {
  if (poses.empty()) {
    return {};
  }

  const auto after = poses.lower_bound(requested_stamp_ns);
  if (after != poses.end() && after->first == requested_stamp_ns) {
    InterpolationResult result;
    result.valid = true;
    result.failure = EgoMotionDeskewFailure::kNone;
    result.pose = after->second;
    result.before_gap_s = 0.0;
    result.after_gap_s = 0.0;
    return result;
  }
  if (after == poses.begin() || after == poses.end()) {
    InterpolationResult result;
    result.failure = EgoMotionDeskewFailure::kUnbracketedPose;
    return result;
  }

  const auto before = std::prev(after);
  const auto bracket_ns = after->first - before->first;
  if (bracket_ns <= 0) {
    InterpolationResult result;
    result.failure = EgoMotionDeskewFailure::kUnbracketedPose;
    return result;
  }

  const auto before_gap_ns = requested_stamp_ns - before->first;
  const auto after_gap_ns = after->first - requested_stamp_ns;
  const double before_gap_s = static_cast<double>(before_gap_ns) / 1.0e9;
  const double after_gap_s = static_cast<double>(after_gap_ns) / 1.0e9;
  if (before_gap_ns > maximum_side_gap_ns ||
      after_gap_ns > maximum_side_gap_ns) {
    InterpolationResult result;
    result.failure = EgoMotionDeskewFailure::kPoseSideGap;
    result.before_gap_s = before_gap_s;
    result.after_gap_s = after_gap_s;
    return result;
  }

  const double fraction =
      static_cast<double>(requested_stamp_ns - before->first) /
      static_cast<double>(bracket_ns);
  InterpolationResult result;
  result.valid = true;
  result.failure = EgoMotionDeskewFailure::kNone;
  result.pose.translation =
      before->second.translation +
      fraction * (after->second.translation - before->second.translation);
  result.pose.orientation =
      before->second.orientation.slerp(fraction, after->second.orientation)
          .normalized();
  result.before_gap_s = before_gap_s;
  result.after_gap_s = after_gap_s;
  return result;
}

Eigen::Isometry3d to_isometry(const Pose3d &pose) {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = pose.orientation.toRotationMatrix();
  transform.translation() = pose.translation;
  return transform;
}

EgoMotionDeskewResult
failure_result(EgoMotionDeskewFailure failure,
               const EgoMotionDeskewResult &partial) {
  EgoMotionDeskewResult result = partial;
  result.valid = false;
  result.failure = failure;
  result.deskewed_points = 0U;
  return result;
}

} // namespace

EgoMotionDeskewer::EgoMotionDeskewer(EgoMotionDeskewConfig config)
    : config_(std::move(config)) {
  if (!positive_duration_nanoseconds(config_.maximum_pose_side_gap_s,
                                     maximum_pose_side_gap_ns_)) {
    throw std::invalid_argument(
        "maximum_pose_side_gap_s must be a finite, positive int64-ns "
        "duration");
  }
  if (!positive_duration_nanoseconds(config_.maximum_capture_span_s,
                                     maximum_capture_span_ns_)) {
    throw std::invalid_argument(
        "maximum_capture_span_s must be a finite, positive int64-ns "
        "duration");
  }
  if (!positive_duration_nanoseconds(config_.bucket_width_s,
                                     bucket_width_ns_)) {
    throw std::invalid_argument(
        "bucket_width_s must be a finite, positive int64-ns duration");
  }
  if (!valid_rigid_transform(config_.transform_base_cg)) {
    throw std::invalid_argument("transform_base_cg must be a finite rigid pose");
  }
}

EgoMotionDeskewResult EgoMotionDeskewer::deskew(
    const std::vector<DeskewSensorCloud> &sensors,
    const std::vector<TimedPose3d> &map_to_cg_samples) const {
  EgoMotionDeskewResult result;
  if (sensors.empty()) {
    return result;
  }

  bool saw_point = false;
  bool saw_capture_bound = false;
  std::vector<std::vector<std::int64_t>> capture_stamps_by_sensor;
  capture_stamps_by_sensor.reserve(sensors.size());
  for (const auto &sensor : sensors) {
    if (sensor.points == nullptr) {
      return failure_result(EgoMotionDeskewFailure::kNullPointCloud, result);
    }
    if (!valid_rigid_transform(sensor.transform_base_sensor)) {
      return failure_result(EgoMotionDeskewFailure::kInvalidTransform, result);
    }
    const bool has_minimum_emitted_ray_time =
        sensor.minimum_emitted_ray_relative_time_s.has_value();
    const bool has_maximum_emitted_ray_time =
        sensor.maximum_emitted_ray_relative_time_s.has_value();
    if (has_minimum_emitted_ray_time != has_maximum_emitted_ray_time) {
      return failure_result(EgoMotionDeskewFailure::kInvalidRelativeTime,
                            result);
    }
    std::optional<std::int64_t> sensor_minimum_capture_stamp_ns;
    std::optional<std::int64_t> sensor_maximum_capture_stamp_ns;
    if (has_minimum_emitted_ray_time) {
      const double minimum_relative_time_s =
          *sensor.minimum_emitted_ray_relative_time_s;
      const double maximum_relative_time_s =
          *sensor.maximum_emitted_ray_relative_time_s;
      if (!std::isfinite(minimum_relative_time_s) ||
          !std::isfinite(maximum_relative_time_s) ||
          minimum_relative_time_s > maximum_relative_time_s) {
        return failure_result(EgoMotionDeskewFailure::kInvalidRelativeTime,
                              result);
      }
      std::int64_t minimum_stamp_ns = 0;
      std::int64_t maximum_stamp_ns = 0;
      if (!capture_stamp(sensor.header_stamp_ns, minimum_relative_time_s,
                         minimum_stamp_ns) ||
          !capture_stamp(sensor.header_stamp_ns, maximum_relative_time_s,
                         maximum_stamp_ns)) {
        return failure_result(EgoMotionDeskewFailure::kTimestampOverflow,
                              result);
      }
      sensor_minimum_capture_stamp_ns = minimum_stamp_ns;
      sensor_maximum_capture_stamp_ns = maximum_stamp_ns;
      if (!saw_capture_bound) {
        result.minimum_capture_stamp_ns = minimum_stamp_ns;
        result.maximum_capture_stamp_ns = maximum_stamp_ns;
        saw_capture_bound = true;
      } else {
        result.minimum_capture_stamp_ns =
            std::min(result.minimum_capture_stamp_ns, minimum_stamp_ns);
        result.maximum_capture_stamp_ns =
            std::max(result.maximum_capture_stamp_ns, maximum_stamp_ns);
      }
    }
    std::vector<std::int64_t> capture_stamps;
    capture_stamps.reserve(sensor.points->size());
    for (const auto &point : *sensor.points) {
      ++result.input_points;
      if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
          !std::isfinite(point.z)) {
        return failure_result(EgoMotionDeskewFailure::kInvalidPoint, result);
      }
      if (!std::isfinite(point.relative_time_s)) {
        return failure_result(EgoMotionDeskewFailure::kInvalidRelativeTime,
                              result);
      }
      std::int64_t stamp_ns = 0;
      if (!capture_stamp(sensor.header_stamp_ns, point.relative_time_s,
                         stamp_ns)) {
        return failure_result(EgoMotionDeskewFailure::kTimestampOverflow,
                              result);
      }
      if (sensor_minimum_capture_stamp_ns.has_value() &&
          (stamp_ns < *sensor_minimum_capture_stamp_ns ||
           stamp_ns > *sensor_maximum_capture_stamp_ns)) {
        return failure_result(EgoMotionDeskewFailure::kInvalidRelativeTime,
                              result);
      }
      capture_stamps.push_back(stamp_ns);
      saw_point = true;
      if (!saw_capture_bound) {
        result.minimum_capture_stamp_ns = stamp_ns;
        result.maximum_capture_stamp_ns = stamp_ns;
        saw_capture_bound = true;
      } else {
        result.minimum_capture_stamp_ns =
            std::min(result.minimum_capture_stamp_ns, stamp_ns);
        result.maximum_capture_stamp_ns =
            std::max(result.maximum_capture_stamp_ns, stamp_ns);
      }
    }
    capture_stamps_by_sensor.push_back(std::move(capture_stamps));
  }
  if (!saw_capture_bound ||
      result.maximum_capture_stamp_ns < result.minimum_capture_stamp_ns) {
    return failure_result(EgoMotionDeskewFailure::kNoPoints, result);
  }
  // Unsigned subtraction yields the exact distance over the full int64 domain
  // without ever evaluating an overflowing signed max-min expression.
  const std::uint64_t capture_span_ns =
      static_cast<std::uint64_t>(result.maximum_capture_stamp_ns) -
      static_cast<std::uint64_t>(result.minimum_capture_stamp_ns);
  if (capture_span_ns >
      static_cast<std::uint64_t>(maximum_capture_span_ns_)) {
    return failure_result(EgoMotionDeskewFailure::kInvalidRelativeTime, result);
  }
  result.capture_span_ns = capture_span_ns;
  switch (config_.reference_time) {
  case EgoMotionDeskewReferenceTime::kScanMidpoint:
    result.reference_stamp_ns =
        result.minimum_capture_stamp_ns +
        static_cast<std::int64_t>(capture_span_ns / 2U);
    break;
  case EgoMotionDeskewReferenceTime::kScanEnd:
    result.reference_stamp_ns = result.maximum_capture_stamp_ns;
    break;
  }
  result.capture_interval_valid = true;
  if (!saw_point) {
    // The physical scan interval remains meaningful even when every emitted
    // ray is a no-return. Preserve it for the dropped empty cloud's header.
    return failure_result(EgoMotionDeskewFailure::kNoPoints, result);
  }

  if (map_to_cg_samples.empty()) {
    return failure_result(EgoMotionDeskewFailure::kNoPoseSamples, result);
  }
  OrderedPoses ordered_poses;
  for (const auto &sample : map_to_cg_samples) {
    Pose3d pose;
    if (sample.stamp_ns < 0 || !normalized_pose(sample.pose, pose)) {
      return failure_result(EgoMotionDeskewFailure::kInvalidPose, result);
    }
    // Deliberately matches the existing planar interpolator: the final sample
    // at a duplicate timestamp wins.
    ordered_poses[sample.stamp_ns] = std::move(pose);
  }

  const auto reference =
      interpolate(ordered_poses, result.reference_stamp_ns,
                  maximum_pose_side_gap_ns_);
  if (!reference.valid) {
    result.maximum_before_gap_s = reference.before_gap_s;
    result.maximum_after_gap_s = reference.after_gap_s;
    return failure_result(reference.failure, result);
  }
  result.maximum_before_gap_s = reference.before_gap_s;
  result.maximum_after_gap_s = reference.after_gap_s;

  const Eigen::Isometry3d transform_cg_base =
      config_.transform_base_cg.inverse();
  const Eigen::Isometry3d transform_map_base_reference =
      to_isometry(reference.pose) * transform_cg_base;
  const Eigen::Isometry3d transform_reference_map =
      transform_map_base_reference.inverse();

  const auto relative_bucket_index =
      [this, &result](std::int64_t capture_stamp_ns) {
        const auto delta = capture_stamp_ns - result.reference_stamp_ns;
        const bool negative = delta < 0;
        const auto magnitude = negative ? -delta : delta;
        auto bucket = magnitude / bucket_width_ns_;
        const auto remainder = magnitude % bucket_width_ns_;
        const auto rounding_threshold =
            bucket_width_ns_ / 2 + bucket_width_ns_ % 2;
        if (remainder >= rounding_threshold) {
          ++bucket;
        }
        return negative ? -bucket : bucket;
      };
  std::int64_t minimum_bucket =
      relative_bucket_index(result.minimum_capture_stamp_ns);
  std::int64_t maximum_bucket =
      relative_bucket_index(result.maximum_capture_stamp_ns);
  if (minimum_bucket > maximum_bucket) {
    std::swap(minimum_bucket, maximum_bucket);
  }
  const auto bucket_span =
      static_cast<long double>(maximum_bucket) -
      static_cast<long double>(minimum_bucket) + 1.0L;
  if (bucket_span <= 0.0L ||
      bucket_span >
          static_cast<long double>(std::numeric_limits<std::size_t>::max())) {
    return failure_result(EgoMotionDeskewFailure::kTimestampOverflow, result);
  }
  result.bucket_count = static_cast<std::size_t>(bucket_span);
  if (result.bucket_count >
      static_cast<std::size_t>(std::numeric_limits<std::uint16_t>::max())) {
    // Reject before reserving or materializing an attacker-sized bucket
    // vector. Per-point bucket offsets use this same fixed-width bound.
    return failure_result(EgoMotionDeskewFailure::kTimestampOverflow, result);
  }

  const auto bucket_stamp =
      [this, &result](std::int64_t bucket) {
        const long double requested =
            static_cast<long double>(result.reference_stamp_ns) +
            static_cast<long double>(bucket) *
                static_cast<long double>(bucket_width_ns_);
        if (requested <=
            static_cast<long double>(result.minimum_capture_stamp_ns)) {
          return result.minimum_capture_stamp_ns;
        }
        if (requested >=
            static_cast<long double>(result.maximum_capture_stamp_ns)) {
          return result.maximum_capture_stamp_ns;
        }
        // The open interval is strictly inside int64 by construction.
        return static_cast<std::int64_t>(std::round(requested));
      };

  std::vector<Eigen::Isometry3d> motion_by_bucket;
  motion_by_bucket.reserve(result.bucket_count);
  for (std::int64_t bucket = minimum_bucket; bucket <= maximum_bucket;
       ++bucket) {
    const auto center_stamp_ns = bucket_stamp(bucket);
    const auto capture =
        interpolate(ordered_poses, center_stamp_ns,
                    maximum_pose_side_gap_ns_);
    result.maximum_before_gap_s =
        std::max(result.maximum_before_gap_s, capture.before_gap_s);
    result.maximum_after_gap_s =
        std::max(result.maximum_after_gap_s, capture.after_gap_s);
    if (!capture.valid) {
      return failure_result(capture.failure, result);
    }
    const Eigen::Isometry3d transform_map_base_capture =
        to_isometry(capture.pose) * transform_cg_base;
    motion_by_bucket.push_back(transform_reference_map *
                               transform_map_base_capture);
  }

  // Complete the transactional validation before writing any point. Luminar
  // relative times are monotonic within each decoded sensor cloud (validated
  // above), so each route can walk the ordered pose map once. This preserves
  // per-point no-extrapolation/side-gap semantics without O(P log P) sorting.
  std::vector<std::vector<std::uint16_t>> bucket_offsets_by_sensor;
  bucket_offsets_by_sensor.reserve(sensors.size());
  for (std::size_t sensor_index = 0U; sensor_index < sensors.size();
       ++sensor_index) {
    const auto &capture_stamps = capture_stamps_by_sensor[sensor_index];
    std::vector<std::uint16_t> bucket_offsets;
    bucket_offsets.reserve(capture_stamps.size());
    auto after = ordered_poses.begin();
    std::int64_t previous_capture_stamp_ns = 0;
    bool saw_sensor_point = false;
    for (const auto capture_stamp_ns : capture_stamps) {
      if (saw_sensor_point &&
          capture_stamp_ns < previous_capture_stamp_ns) {
        while (after != ordered_poses.begin()) {
          const auto candidate = std::prev(after);
          if (candidate->first < capture_stamp_ns) {
            break;
          }
          after = candidate;
        }
      }
      previous_capture_stamp_ns = capture_stamp_ns;
      saw_sensor_point = true;
      while (after != ordered_poses.end() &&
             after->first < capture_stamp_ns) {
        ++after;
      }
      if (after == ordered_poses.end()) {
        return failure_result(EgoMotionDeskewFailure::kUnbracketedPose,
                              result);
      }
      if (after->first != capture_stamp_ns) {
        if (after == ordered_poses.begin()) {
          return failure_result(EgoMotionDeskewFailure::kUnbracketedPose,
                                result);
        }
        const auto before = std::prev(after);
        const auto before_gap_ns = capture_stamp_ns - before->first;
        const auto after_gap_ns = after->first - capture_stamp_ns;
        result.maximum_before_gap_s =
            std::max(result.maximum_before_gap_s,
                     static_cast<double>(before_gap_ns) / 1.0e9);
        result.maximum_after_gap_s =
            std::max(result.maximum_after_gap_s,
                     static_cast<double>(after_gap_ns) / 1.0e9);
        const auto gap_ns = after->first - before->first;
        result.maximum_odometry_sample_gap_s =
            std::max(result.maximum_odometry_sample_gap_s,
                     static_cast<double>(gap_ns) / 1.0e9);
        if (before_gap_ns > maximum_pose_side_gap_ns_ ||
            after_gap_ns > maximum_pose_side_gap_ns_) {
          return failure_result(EgoMotionDeskewFailure::kPoseSideGap, result);
        }
      }
      const auto bucket = relative_bucket_index(capture_stamp_ns);
      const auto bounded_bucket =
          std::max(minimum_bucket, std::min(maximum_bucket, bucket));
      bucket_offsets.push_back(
          static_cast<std::uint16_t>(bounded_bucket - minimum_bucket));
      const auto center_stamp_ns = bucket_stamp(bounded_bucket);
      result.maximum_time_quantization_error_s =
          std::max(result.maximum_time_quantization_error_s,
                   std::abs(static_cast<double>(center_stamp_ns -
                                                capture_stamp_ns)) /
                       1.0e9);
    }
    bucket_offsets_by_sensor.push_back(std::move(bucket_offsets));
  }
  if (result.maximum_time_quantization_error_s >
      0.5 * config_.bucket_width_s + 1.0e-9) {
    return failure_result(EgoMotionDeskewFailure::kTimestampOverflow, result);
  }

  std::vector<std::vector<CompactRigidTransform>> transforms_by_sensor;
  transforms_by_sensor.reserve(sensors.size());
  for (const auto &sensor : sensors) {
    std::vector<CompactRigidTransform> transforms;
    transforms.reserve(motion_by_bucket.size());
    for (const auto &motion : motion_by_bucket) {
      transforms.emplace_back(motion * sensor.transform_base_sensor);
    }
    transforms_by_sensor.push_back(std::move(transforms));
  }

  for (std::size_t sensor_index = 0U; sensor_index < sensors.size();
       ++sensor_index) {
    auto &sensor = sensors[sensor_index];
    std::size_t point_index = 0U;
    for (auto &point : *sensor.points) {
      const auto capture_stamp_ns =
          capture_stamps_by_sensor[sensor_index][point_index];
      const auto bucket_offset =
          bucket_offsets_by_sensor[sensor_index][point_index++];
      transforms_by_sensor[sensor_index][bucket_offset].apply(point);
      // Keep the absolute capture instant invariant while changing the header
      // to the common reference timestamp. Reconstruct from the already
      // validated integer capture stamp instead of adding floating-point
      // offsets; scan-end mode therefore cannot invent a future point time.
      point.relative_time_s =
          static_cast<double>(capture_stamp_ns -
                              result.reference_stamp_ns) /
          kNanosecondsPerSecond;
    }
  }

  result.valid = true;
  result.failure = EgoMotionDeskewFailure::kNone;
  result.deskewed_points = result.input_points;
  return result;
}

const char *
ego_motion_deskew_failure_name(EgoMotionDeskewFailure failure) noexcept {
  switch (failure) {
  case EgoMotionDeskewFailure::kNone:
    return "none";
  case EgoMotionDeskewFailure::kNoSensorClouds:
    return "no_sensor_clouds";
  case EgoMotionDeskewFailure::kNullPointCloud:
    return "null_point_cloud";
  case EgoMotionDeskewFailure::kNoPoints:
    return "no_points";
  case EgoMotionDeskewFailure::kInvalidPoint:
    return "invalid_point";
  case EgoMotionDeskewFailure::kInvalidRelativeTime:
    return "invalid_relative_time";
  case EgoMotionDeskewFailure::kTimestampOverflow:
    return "timestamp_overflow";
  case EgoMotionDeskewFailure::kInvalidTransform:
    return "invalid_transform";
  case EgoMotionDeskewFailure::kNoPoseSamples:
    return "no_pose_samples";
  case EgoMotionDeskewFailure::kInvalidPose:
    return "invalid_pose";
  case EgoMotionDeskewFailure::kUnbracketedPose:
    return "unbracketed_pose";
  case EgoMotionDeskewFailure::kPoseSideGap:
    return "pose_side_gap";
  }
  return "unknown";
}

} // namespace lidar_detection
