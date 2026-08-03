#include "lidar_detection/cvtr_tracker.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace lidar_detection {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMeasurementTimeToleranceS = 1.0e-9;
constexpr std::int64_t kMeasurementTimeToleranceNs = 1;
constexpr long double kNanosecondsPerSecond = 1.0e9L;

std::int64_t seconds_to_nanoseconds(double seconds, const char *name) {
  if (!std::isfinite(seconds)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
  const long double nanoseconds =
      static_cast<long double>(seconds) * kNanosecondsPerSecond;
  if (nanoseconds <
          static_cast<long double>(std::numeric_limits<std::int64_t>::min()) ||
      nanoseconds >
          static_cast<long double>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument(std::string(name) +
                                " is outside int64 nanosecond range");
  }
  return static_cast<std::int64_t>(std::llround(nanoseconds));
}

std::int64_t elapsed_nanoseconds(std::int64_t earlier_ns,
                                 std::int64_t later_ns,
                                 const char *name) {
  if (later_ns < earlier_ns) {
    throw std::invalid_argument(std::string(name) + " moved backward");
  }
  if (earlier_ns < 0 &&
      later_ns > std::numeric_limits<std::int64_t>::max() + earlier_ns) {
    throw std::invalid_argument(std::string(name) +
                                " interval exceeds int64 nanoseconds");
  }
  return later_ns - earlier_ns;
}

double seconds_from_nanoseconds(std::int64_t nanoseconds) {
  return static_cast<double>(nanoseconds) /
         static_cast<double>(kNanosecondsPerSecond);
}

bool finite_positive(double value) {
  return std::isfinite(value) && value > 0.0;
}

double median(std::vector<double> values) {
  if (values.empty()) {
    throw std::invalid_argument("median requires at least one value");
  }
  std::sort(values.begin(), values.end());
  const std::size_t midpoint = values.size() / 2U;
  if ((values.size() % 2U) != 0U) {
    return values[midpoint];
  }
  return 0.5 * (values[midpoint - 1U] + values[midpoint]);
}

}  // namespace

CvtrTracker::CvtrTracker(CvtrTrackerConfig config)
    : config_(std::move(config)) {
  validate_config();
  for (Eigen::Index index = 0; index < process_noise_.rows(); ++index) {
    process_noise_(index, index) =
        config_.process_noise_diagonal[static_cast<std::size_t>(index)];
  }
  for (Eigen::Index index = 0; index < measurement_noise_.rows(); ++index) {
    measurement_noise_(index, index) =
        config_.measurement_noise_diagonal[static_cast<std::size_t>(index)];
  }
}

double CvtrTracker::wrap_angle(double angle) {
  if (!std::isfinite(angle)) {
    throw std::invalid_argument("angle must be finite");
  }
  double wrapped = std::remainder(angle, 2.0 * kPi);
  if (wrapped <= -kPi) {
    wrapped += 2.0 * kPi;
  }
  if (wrapped > kPi) {
    wrapped -= 2.0 * kPi;
  }
  return wrapped;
}

std::size_t CvtrTracker::hit_count(const Track &track) {
  return static_cast<std::size_t>(
      std::count(track.association_history.begin(),
                 track.association_history.end(), true));
}

void CvtrTracker::validate_config() const {
  for (const double value : config_.process_noise_diagonal) {
    if (!finite_positive(value)) {
      throw std::invalid_argument(
          "process-noise diagonal entries must be finite and positive");
    }
  }
  for (const double value : config_.measurement_noise_diagonal) {
    if (!finite_positive(value)) {
      throw std::invalid_argument(
          "measurement-noise diagonal entries must be finite and positive");
    }
  }
  if (config_.point_count_reference_count == 0U) {
    throw std::invalid_argument(
        "point-count measurement-noise reference count must be non-zero");
  }
  if (!finite_positive(config_.point_count_minimum_noise_scale) ||
      !finite_positive(config_.point_count_maximum_noise_scale) ||
      config_.point_count_minimum_noise_scale >
          config_.point_count_maximum_noise_scale) {
    throw std::invalid_argument(
        "point-count measurement-noise scales must be finite, positive, and "
        "ordered");
  }
  for (const double value : config_.initial_covariance_diagonal) {
    if (!finite_positive(value)) {
      throw std::invalid_argument(
          "initial-covariance diagonal entries must be finite and positive");
    }
  }
  if (!finite_positive(config_.mahalanobis_gate_squared)) {
    throw std::invalid_argument(
        "Mahalanobis squared gate must be finite and positive");
  }
  if (!std::isfinite(
          config_.association_covariance_log_determinant_weight) ||
      config_.association_covariance_log_determinant_weight < 0.0 ||
      !std::isfinite(config_.association_miss_cost_per_iteration) ||
      config_.association_miss_cost_per_iteration < 0.0) {
    throw std::invalid_argument(
        "association likelihood weights must be finite and nonnegative");
  }
  if (config_.management_window == 0U ||
      config_.confirmation_hits == 0U ||
      config_.elimination_hits == 0U) {
    throw std::invalid_argument(
        "M/N management counts must all be non-zero");
  }
  if (config_.confirmation_hits > config_.management_window ||
      config_.elimination_hits > config_.management_window) {
    throw std::invalid_argument(
        "M/N thresholds must not exceed the management window");
  }
  if (config_.elimination_hits >= config_.confirmation_hits) {
    throw std::invalid_argument(
        "elimination hits must be lower than confirmation hits");
  }
  if (config_.canonical_reportability_history_frames == 0U ||
      config_
              .canonical_reportability_motion_minimum_point_count ==
          0U ||
      config_
              .canonical_reportability_motion_minimum_samples < 5U ||
      config_
              .canonical_reportability_motion_minimum_samples >
          config_
              .canonical_reportability_history_frames ||
      !finite_positive(
          config_
              .canonical_reportability_motion_minimum_span_s) ||
      !finite_positive(
          config_.canonical_reportability_motion_maximum_sample_gap_s) ||
      config_.canonical_reportability_motion_maximum_sample_gap_s >
          config_.canonical_reportability_motion_minimum_span_s ||
      !finite_positive(
          config_.canonical_reportability_motion_minimum_speed_mps) ||
      !finite_positive(
          config_.canonical_reportability_motion_maximum_model_residual_m) ||
      config_.canonical_reportability_motion_required_consecutive_fits == 0U ||
      (config_.canonical_reportability_enabled &&
       config_.canonical_reportability_maximum_coasting_misses >
           config_.management_window) ||
      (config_.canonical_reportability_enabled &&
       config_.canonical_reportability_mature_coasting_enabled &&
       (config_.canonical_reportability_mature_minimum_total_hits == 0U ||
        config_
                .canonical_reportability_mature_maximum_coasting_misses >
            config_.management_window ||
        config_
                .canonical_reportability_mature_maximum_coasting_misses <
            config_.canonical_reportability_maximum_coasting_misses)) ||
      config_.canonical_reportability_strong_geometry_required_hits == 0U ||
      config_.canonical_reportability_strong_geometry_required_hits >
          config_.canonical_reportability_history_frames ||
      config_.canonical_reportability_strong_geometry_minimum_point_count ==
          0U ||
      !finite_positive(
          config_
              .canonical_reportability_strong_geometry_minimum_observed_area_m2) ||
      !finite_positive(
          config_
              .canonical_reportability_strong_geometry_minimum_observed_span_m) ||
      !finite_positive(
          config_.canonical_conflict_maximum_center_distance_m) ||
      !finite_positive(
          config_.canonical_conflict_maximum_lateral_separation_m) ||
      !finite_positive(config_.canonical_conflict_minimum_speed_mps) ||
      !finite_positive(
          config_.canonical_conflict_maximum_speed_difference_mps) ||
      !finite_positive(
          config_.canonical_conflict_maximum_course_difference_rad) ||
      config_.canonical_conflict_minimum_age_difference_iterations == 0U) {
    throw std::invalid_argument(
        "canonical reportability and physical-conflict thresholds must be "
        "finite, positive, and ordered");
  }
  if (!std::isfinite(config_.initial_speed_mps) ||
      config_.initial_speed_mps < 0.0 ||
      !std::isfinite(config_.initial_course_rad) ||
      !std::isfinite(config_.initial_yaw_rate_radps)) {
    throw std::invalid_argument(
        "initial CVTR state must be finite and speed non-negative");
  }
  if (!finite_positive(config_.turn_rate_epsilon_radps)) {
    throw std::invalid_argument(
        "turn-rate epsilon must be finite and positive");
  }
  if (!finite_positive(config_.process_noise_reference_period_s)) {
    throw std::invalid_argument(
        "process-noise reference period must be finite and positive");
  }
  if (config_.bootstrap_minimum_samples < 5U) {
    throw std::invalid_argument(
        "robust bootstrap requires at least five samples");
  }
  if (config_.bootstrap_maximum_samples <
      config_.bootstrap_minimum_samples) {
    throw std::invalid_argument(
        "bootstrap maximum samples must not be below the minimum");
  }
  if (!finite_positive(config_.bootstrap_minimum_span_s) ||
      !finite_positive(config_.bootstrap_maximum_sample_age_s) ||
      config_.bootstrap_maximum_sample_age_s <
          config_.bootstrap_minimum_span_s) {
    throw std::invalid_argument(
        "bootstrap sample age must cover the positive minimum span");
  }
  if (!finite_positive(config_.bootstrap_maximum_sample_gap_s) ||
      config_.bootstrap_maximum_sample_gap_s >
          config_.bootstrap_maximum_sample_age_s) {
    throw std::invalid_argument(
        "bootstrap sample gap must be positive and no greater than age");
  }
  if (!finite_positive(config_.bootstrap_minimum_dt_s) ||
      config_.bootstrap_minimum_dt_s >
          config_.bootstrap_maximum_sample_gap_s ||
      !std::isfinite(config_.bootstrap_maximum_model_residual_m) ||
      config_.bootstrap_maximum_model_residual_m < 0.0 ||
      !finite_positive(config_.bootstrap_maximum_speed_mps)) {
    throw std::invalid_argument(
        "bootstrap time, residual, and speed parameters are invalid");
  }
  if (config_.provisional_association_minimum_samples < 3U ||
      config_.provisional_association_minimum_samples >=
          config_.bootstrap_minimum_samples ||
      !finite_positive(config_.provisional_association_minimum_span_s) ||
      config_.provisional_association_minimum_span_s >
          config_.bootstrap_maximum_sample_age_s ||
      !finite_positive(
          config_.provisional_association_maximum_sample_gap_s) ||
      config_.provisional_association_maximum_sample_gap_s >
          config_.bootstrap_maximum_sample_gap_s ||
      !finite_positive(config_.provisional_association_minimum_speed_mps) ||
      config_.provisional_association_minimum_speed_mps >
          config_.bootstrap_maximum_speed_mps ||
      !finite_positive(
          config_.provisional_association_maximum_model_residual_m) ||
      (config_.provisional_association_enabled &&
       config_.bootstrap_maximum_model_residual_m > 0.0 &&
       config_.provisional_association_maximum_model_residual_m >
           config_.bootstrap_maximum_model_residual_m) ||
      config_.provisional_association_required_consecutive_fits == 0U ||
      config_
              .provisional_association_strong_geometry_minimum_point_count ==
          0U ||
      !finite_positive(
          config_
              .provisional_association_strong_geometry_minimum_observed_area_m2) ||
      !finite_positive(
          config_
              .provisional_association_strong_geometry_minimum_observed_span_m)) {
    throw std::invalid_argument(
        "provisional-association sample, time, residual, speed, fit, and "
        "geometry thresholds must be finite, positive, and remain below the "
        "formal bootstrap bounds");
  }
}

void CvtrTracker::validate_measurement(
    const CvtrMeasurement &measurement) const {
  if (!std::isfinite(measurement.x) ||
      !std::isfinite(measurement.y) ||
      !std::isfinite(measurement.observed_length_m) ||
      !std::isfinite(measurement.observed_width_m) ||
      measurement.observed_length_m < 0.0 ||
      measurement.observed_width_m < 0.0 ||
      !std::isfinite(measurement.time_offset_s)) {
    throw std::invalid_argument(
        "CVTR position, observed extent, and time-offset measurement must "
        "be finite with nonnegative extent");
  }
}

void CvtrTracker::predict_track(Track &track,
                                std::int64_t stamp_ns) const {
  const auto dt_ns =
      elapsed_nanoseconds(track.stamp_ns, stamp_ns,
                          "CVTR prediction time");
  if (dt_ns == 0) {
    return;
  }
  const double dt = seconds_from_nanoseconds(dt_ns);

  const double x = track.state(0);
  const double y = track.state(1);
  const double speed = track.state(2);
  const double course = track.state(3);
  const double yaw_rate = track.state(4);
  const double sine = std::sin(course);
  const double cosine = std::cos(course);

  State predicted = track.state;
  Covariance jacobian = Covariance::Identity();

  if (std::abs(yaw_rate) > config_.turn_rate_epsilon_radps) {
    const double next_course = course + yaw_rate * dt;
    const double next_sine = std::sin(next_course);
    const double next_cosine = std::cos(next_course);
    const double sine_delta = next_sine - sine;
    const double negative_cosine_delta = -next_cosine + cosine;
    const double inverse_rate = 1.0 / yaw_rate;
    const double inverse_rate_squared = inverse_rate * inverse_rate;

    predicted(0) = x + speed * inverse_rate * sine_delta;
    predicted(1) =
        y + speed * inverse_rate * negative_cosine_delta;
    predicted(3) = wrap_angle(next_course);

    jacobian(0, 2) = inverse_rate * sine_delta;
    jacobian(0, 3) =
        speed * inverse_rate * (next_cosine - cosine);
    jacobian(0, 4) =
        speed *
        (yaw_rate * dt * next_cosine - sine_delta) *
        inverse_rate_squared;
    jacobian(1, 2) =
        inverse_rate * negative_cosine_delta;
    jacobian(1, 3) =
        speed * inverse_rate * (next_sine - sine);
    jacobian(1, 4) =
        speed *
        (yaw_rate * dt * next_sine - negative_cosine_delta) *
        inverse_rate_squared;
    jacobian(3, 4) = dt;
  } else {
    predicted(0) = x + speed * cosine * dt;
    predicted(1) = y + speed * sine * dt;
    predicted(3) = wrap_angle(course + yaw_rate * dt);

    jacobian(0, 2) = cosine * dt;
    jacobian(0, 3) = -speed * sine * dt;
    jacobian(0, 4) = -0.5 * speed * sine * dt * dt;
    jacobian(1, 2) = sine * dt;
    jacobian(1, 3) = speed * cosine * dt;
    jacobian(1, 4) = 0.5 * speed * cosine * dt * dt;
    jacobian(3, 4) = dt;
  }

  track.state = predicted;
  // Table I publishes Qdiag at the 20 Hz evaluation setting but no
  // variable-dt rule. The disclosed project choice preserves its 50 ms
  // value and scales the covariance increment linearly with elapsed time.
  const double process_scale =
      dt / config_.process_noise_reference_period_s;
  track.covariance =
      jacobian * track.covariance * jacobian.transpose() +
      process_scale * process_noise_;
  track.stamp_ns = stamp_ns;
  canonicalize_speed(track);
  symmetrize_and_validate(track);
}

CvtrTracker::AssociationMetrics CvtrTracker::association_metrics(
    const Track &track, const CvtrMeasurement &measurement) const {
  MeasurementVector innovation;
  innovation << measurement.x - track.state(0),
      measurement.y - track.state(1);
  MeasurementCovariance covariance =
      track.covariance.template topLeftCorner<2, 2>() +
      measurement_noise_;
  Eigen::LDLT<MeasurementCovariance> decomposition(covariance);
  if (decomposition.info() != Eigen::Success ||
      !decomposition.isPositive()) {
    throw std::runtime_error(
        "EKF innovation covariance is not positive definite");
  }
  const MeasurementVector weighted = decomposition.solve(innovation);
  if (decomposition.info() != Eigen::Success ||
      !weighted.allFinite()) {
    throw std::runtime_error("failed to solve EKF innovation covariance");
  }
  const double distance = innovation.dot(weighted);
  if (!std::isfinite(distance) || distance < -1.0e-9) {
    throw std::runtime_error("invalid Mahalanobis innovation distance");
  }
  const auto diagonal = decomposition.vectorD();
  if (!diagonal.allFinite() || (diagonal.array() <= 0.0).any()) {
    throw std::runtime_error(
        "EKF innovation covariance has an invalid determinant");
  }
  const double innovation_log_determinant =
      diagonal.array().log().sum();
  const double measurement_log_determinant =
      std::log(config_.measurement_noise_diagonal[0U]) +
      std::log(config_.measurement_noise_diagonal[1U]);
  const double raw_log_determinant_ratio =
      innovation_log_determinant - measurement_log_determinant;
  if (!std::isfinite(raw_log_determinant_ratio) ||
      raw_log_determinant_ratio < -1.0e-9) {
    throw std::runtime_error(
        "invalid innovation covariance log-determinant ratio");
  }
  return AssociationMetrics{
      std::max(0.0, distance),
      std::max(0.0, raw_log_determinant_ratio)};
}

double CvtrTracker::normalized_association_cost(
    const Track &track, const AssociationMetrics &metrics) const {
  double cost = metrics.squared_mahalanobis_distance /
                config_.mahalanobis_gate_squared;
  if (config_.gaussian_likelihood_association_cost_enabled) {
    cost +=
        config_.association_covariance_log_determinant_weight *
        metrics.covariance_log_determinant_ratio /
        config_.mahalanobis_gate_squared;
    cost += config_.association_miss_cost_per_iteration *
            static_cast<double>(track.consecutive_misses);
  }
  if (!std::isfinite(cost) || cost < 0.0) {
    throw std::runtime_error("invalid normalized association cost");
  }
  return cost;
}

double CvtrTracker::measurement_update_noise_scale(
    const CvtrMeasurement &measurement) const {
  if (!config_.point_count_measurement_noise_enabled) {
    return 1.0;
  }
  // A zero count cannot be emitted by a real Stage B cluster, but treating it
  // as the limiting low-support case keeps this metadata from becoming an
  // implicit minimum-point classifier or association gate.
  const double unbounded_scale =
      measurement.point_count == 0U
          ? std::numeric_limits<double>::infinity()
          : static_cast<double>(config_.point_count_reference_count) /
                static_cast<double>(measurement.point_count);
  return std::clamp(unbounded_scale,
                    config_.point_count_minimum_noise_scale,
                    config_.point_count_maximum_noise_scale);
}

bool CvtrTracker::is_strong_geometry_support(
    const CvtrMeasurement &measurement) const {
  if (static_cast<std::size_t>(measurement.point_count) <
      config_
          .canonical_reportability_strong_geometry_minimum_point_count) {
    return false;
  }
  const double observed_area_m2 =
      measurement.observed_length_m * measurement.observed_width_m;
  const double observed_span_m =
      std::max(measurement.observed_length_m, measurement.observed_width_m);
  return std::isfinite(observed_area_m2) &&
         observed_area_m2 >=
         config_
             .canonical_reportability_strong_geometry_minimum_observed_area_m2 &&
         observed_span_m >=
             config_
                 .canonical_reportability_strong_geometry_minimum_observed_span_m;
}

bool CvtrTracker::is_provisional_strong_geometry_support(
    const CvtrMeasurement &measurement) const {
  if (static_cast<std::size_t>(measurement.point_count) <
      config_
          .provisional_association_strong_geometry_minimum_point_count) {
    return false;
  }
  const double observed_area_m2 =
      measurement.observed_length_m * measurement.observed_width_m;
  const double observed_span_m =
      std::max(measurement.observed_length_m, measurement.observed_width_m);
  return std::isfinite(observed_area_m2) &&
         observed_area_m2 >=
             config_
                 .provisional_association_strong_geometry_minimum_observed_area_m2 &&
         observed_span_m >=
             config_
                 .provisional_association_strong_geometry_minimum_observed_span_m;
}

std::optional<double>
CvtrTracker::reportability_motion_fit_speed(const Track &track) const {
  std::vector<const Track::ReportabilityObservation *> samples;
  samples.reserve(track.reportability_history.size());
  for (const auto &observation : track.reportability_history) {
    if (observation.associated && observation.motion_support) {
      samples.push_back(&observation);
    }
  }
  if (samples.size() < config_.canonical_reportability_motion_minimum_samples) {
    return std::nullopt;
  }

  const double span_s = seconds_from_nanoseconds(
      elapsed_nanoseconds(samples.front()->stamp_ns, samples.back()->stamp_ns,
                          "canonical reportability motion span"));
  if (span_s < config_.canonical_reportability_motion_minimum_span_s) {
    return std::nullopt;
  }
  for (std::size_t index = 1U; index < samples.size(); ++index) {
    const double gap_s = seconds_from_nanoseconds(elapsed_nanoseconds(
        samples[index - 1U]->stamp_ns, samples[index]->stamp_ns,
        "canonical reportability motion gap"));
    if (gap_s > config_.canonical_reportability_motion_maximum_sample_gap_s) {
      return std::nullopt;
    }
  }

  std::vector<double> x_slopes;
  std::vector<double> y_slopes;
  const std::size_t pair_count = samples.size() * (samples.size() - 1U) / 2U;
  x_slopes.reserve(pair_count);
  y_slopes.reserve(pair_count);
  for (std::size_t first = 0U; first < samples.size(); ++first) {
    for (std::size_t second = first + 1U; second < samples.size(); ++second) {
      const double dt_s = seconds_from_nanoseconds(elapsed_nanoseconds(
          samples[first]->stamp_ns, samples[second]->stamp_ns,
          "canonical reportability motion pair"));
      if (dt_s < config_.bootstrap_minimum_dt_s) {
        continue;
      }
      x_slopes.push_back((samples[second]->x - samples[first]->x) / dt_s);
      y_slopes.push_back((samples[second]->y - samples[first]->y) / dt_s);
    }
  }
  if (x_slopes.empty()) {
    return std::nullopt;
  }

  const double velocity_x = median(std::move(x_slopes));
  const double velocity_y = median(std::move(y_slopes));
  const auto reference_stamp_ns = samples.back()->stamp_ns;
  std::vector<double> x_intercepts;
  std::vector<double> y_intercepts;
  x_intercepts.reserve(samples.size());
  y_intercepts.reserve(samples.size());
  for (const auto *sample : samples) {
    const double relative_time_s = -seconds_from_nanoseconds(
        elapsed_nanoseconds(sample->stamp_ns, reference_stamp_ns,
                            "canonical reportability motion reference"));
    x_intercepts.push_back(sample->x - velocity_x * relative_time_s);
    y_intercepts.push_back(sample->y - velocity_y * relative_time_s);
  }
  const double reference_x = median(std::move(x_intercepts));
  const double reference_y = median(std::move(y_intercepts));
  for (const auto *sample : samples) {
    const double relative_time_s = -seconds_from_nanoseconds(
        elapsed_nanoseconds(sample->stamp_ns, reference_stamp_ns,
                            "canonical reportability motion residual"));
    const double residual_x =
        sample->x - (reference_x + velocity_x * relative_time_s);
    const double residual_y =
        sample->y - (reference_y + velocity_y * relative_time_s);
    if (std::hypot(residual_x, residual_y) >
        config_.canonical_reportability_motion_maximum_model_residual_m) {
      return std::nullopt;
    }
  }

  const double speed_mps = std::hypot(velocity_x, velocity_y);
  if (!std::isfinite(speed_mps) ||
      speed_mps < config_.canonical_reportability_motion_minimum_speed_mps ||
      speed_mps > config_.bootstrap_maximum_speed_mps) {
    return std::nullopt;
  }
  return speed_mps;
}

void CvtrTracker::update_reportability(
    Track &track, std::int64_t observation_stamp_ns,
    const CvtrMeasurement *measurement) const {
  if (!config_.canonical_reportability_enabled) {
    track.reportable = true;
    return;
  }

  Track::ReportabilityObservation observation;
  observation.stamp_ns = observation_stamp_ns;
  if (measurement != nullptr) {
    observation.x = measurement->x;
    observation.y = measurement->y;
    observation.associated = true;
    observation.motion_support =
        static_cast<std::size_t>(measurement->point_count) >=
        config_.canonical_reportability_motion_minimum_point_count;
    observation.strong_geometry_support =
        is_strong_geometry_support(*measurement);
  }
  track.reportability_history.push_back(observation);
  while (track.reportability_history.size() >
         config_.canonical_reportability_history_frames) {
    track.reportability_history.pop_front();
  }
  track.reportability_quality_hits = static_cast<std::size_t>(std::count_if(
      track.reportability_history.begin(), track.reportability_history.end(),
      [](const Track::ReportabilityObservation &item) {
        return item.strong_geometry_support;
      }));

  if (measurement == nullptr || !observation.motion_support) {
    track.reportability_motion_consecutive_fits = 0U;
    track.reportability_motion_speed_mps = 0.0;
    return;
  }

  const auto motion_speed = reportability_motion_fit_speed(track);
  if (motion_speed.has_value()) {
    track.reportability_motion_speed_mps = *motion_speed;
    if (track.reportability_motion_consecutive_fits <
        config_.canonical_reportability_motion_required_consecutive_fits) {
      ++track.reportability_motion_consecutive_fits;
    }
  } else {
    track.reportability_motion_consecutive_fits = 0U;
    track.reportability_motion_speed_mps = 0.0;
  }
  if ((config_.canonical_reportability_strong_geometry_enabled &&
       track.reportability_quality_hits >=
           config_.canonical_reportability_strong_geometry_required_hits) ||
      track.reportability_motion_consecutive_fits >=
          config_.canonical_reportability_motion_required_consecutive_fits) {
    track.reportable = true;
  }
}

void CvtrTracker::update_provisional_association_motion(
    Track &track) const {
  auto invalidate = [&track]() {
    track.provisional_association_motion =
        Track::ProvisionalAssociationMotion{};
  };
  if (!config_.provisional_association_enabled ||
      track.kinematics_initialized ||
      track.lifecycle != TrackLifecycle::kTentative) {
    invalidate();
    return;
  }

  // Only the latest uninterrupted suffix of vehicle-scale observations is
  // eligible. A weak fragment therefore cannot borrow old strong geometry to
  // produce a provisional velocity.
  const auto &history = track.initialization_samples;
  auto first = history.end();
  while (first != history.begin()) {
    const auto previous = std::prev(first);
    if (!previous->strong_geometry_support) {
      break;
    }
    first = previous;
  }
  const auto sample_count =
      static_cast<std::size_t>(std::distance(first, history.end()));
  if (sample_count < config_.provisional_association_minimum_samples) {
    invalidate();
    return;
  }

  const auto &front = *first;
  const auto &back = history.back();
  const double span_s = seconds_from_nanoseconds(elapsed_nanoseconds(
      front.stamp_ns, back.stamp_ns,
      "provisional association sample span"));
  if (span_s < config_.provisional_association_minimum_span_s) {
    invalidate();
    return;
  }
  for (auto current = std::next(first); current != history.end(); ++current) {
    const auto previous = std::prev(current);
    const double gap_s = seconds_from_nanoseconds(elapsed_nanoseconds(
        previous->stamp_ns, current->stamp_ns,
        "provisional association sample gap"));
    if (gap_s > config_.provisional_association_maximum_sample_gap_s) {
      invalidate();
      return;
    }
  }

  std::vector<double> x_slopes;
  std::vector<double> y_slopes;
  const std::size_t pair_count = sample_count * (sample_count - 1U) / 2U;
  x_slopes.reserve(pair_count);
  y_slopes.reserve(pair_count);
  for (auto left = first; left != history.end(); ++left) {
    for (auto right = std::next(left); right != history.end(); ++right) {
      const double dt_s = seconds_from_nanoseconds(elapsed_nanoseconds(
          left->stamp_ns, right->stamp_ns,
          "provisional association pair time"));
      if (dt_s < config_.bootstrap_minimum_dt_s) {
        continue;
      }
      x_slopes.push_back((right->x - left->x) / dt_s);
      y_slopes.push_back((right->y - left->y) / dt_s);
    }
  }
  if (x_slopes.empty()) {
    invalidate();
    return;
  }

  const double velocity_x = median(std::move(x_slopes));
  const double velocity_y = median(std::move(y_slopes));
  const auto reference_stamp_ns = back.stamp_ns;
  std::vector<double> x_intercepts;
  std::vector<double> y_intercepts;
  x_intercepts.reserve(sample_count);
  y_intercepts.reserve(sample_count);
  for (auto sample = first; sample != history.end(); ++sample) {
    const double relative_time_s = -seconds_from_nanoseconds(
        elapsed_nanoseconds(sample->stamp_ns, reference_stamp_ns,
                            "provisional association reference time"));
    x_intercepts.push_back(sample->x - velocity_x * relative_time_s);
    y_intercepts.push_back(sample->y - velocity_y * relative_time_s);
  }
  const double reference_x = median(std::move(x_intercepts));
  const double reference_y = median(std::move(y_intercepts));

  for (auto sample = first; sample != history.end(); ++sample) {
    const double relative_time_s = -seconds_from_nanoseconds(
        elapsed_nanoseconds(sample->stamp_ns, reference_stamp_ns,
                            "provisional association residual time"));
    const double residual_x =
        sample->x - (reference_x + velocity_x * relative_time_s);
    const double residual_y =
        sample->y - (reference_y + velocity_y * relative_time_s);
    if (std::hypot(residual_x, residual_y) >
        config_.provisional_association_maximum_model_residual_m) {
      invalidate();
      return;
    }
    const double residual_nis =
        residual_x * residual_x /
            config_.measurement_noise_diagonal[0U] +
        residual_y * residual_y /
            config_.measurement_noise_diagonal[1U];
    if (!std::isfinite(residual_nis) ||
        residual_nis > config_.mahalanobis_gate_squared) {
      invalidate();
      return;
    }
  }

  const double speed_mps = std::hypot(velocity_x, velocity_y);
  if (!std::isfinite(speed_mps) ||
      speed_mps < config_.provisional_association_minimum_speed_mps ||
      speed_mps > config_.bootstrap_maximum_speed_mps) {
    invalidate();
    return;
  }

  const bool distinct_fit =
      reference_stamp_ns !=
      track.provisional_association_motion.reference_stamp_ns;
  const std::size_t previous_valid_fits =
      track.provisional_association_motion.consecutive_valid_fits;
  const std::size_t consecutive_valid_fits =
      distinct_fit && previous_valid_fits <
              config_.provisional_association_required_consecutive_fits
          ? previous_valid_fits + 1U
          : previous_valid_fits;
  track.provisional_association_motion =
      Track::ProvisionalAssociationMotion{
          consecutive_valid_fits >=
              config_.provisional_association_required_consecutive_fits,
          reference_stamp_ns,
          reference_x,
          reference_y,
          velocity_x,
          velocity_y,
          consecutive_valid_fits};
}

bool CvtrTracker::apply_provisional_association_prediction(
    const Track &source, const CvtrMeasurement &measurement,
    std::int64_t stamp_ns, Track &predicted) const {
  const auto &motion = source.provisional_association_motion;
  if (!config_.provisional_association_enabled ||
      source.kinematics_initialized ||
      source.lifecycle != TrackLifecycle::kTentative || !motion.valid ||
      !is_provisional_strong_geometry_support(measurement) ||
      stamp_ns < motion.reference_stamp_ns) {
    return false;
  }
  const double age_s = seconds_from_nanoseconds(elapsed_nanoseconds(
      motion.reference_stamp_ns, stamp_ns,
      "provisional association prediction age"));
  if (age_s > config_.provisional_association_maximum_sample_gap_s) {
    return false;
  }
  const double x = motion.reference_x + motion.velocity_x * age_s;
  const double y = motion.reference_y + motion.velocity_y * age_s;
  if (!std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }
  // The history residual cap must also bound the next measurement admitted by
  // this rescue path.  The fixed paper R=[5,5] and a tentative track's broad
  // covariance can otherwise make a several-metre splash Mahalanobis-feasible
  // even though it is inconsistent with the provisional constant-velocity
  // model.  Keep the configured boundary inclusive.
  if (std::hypot(measurement.x - x, measurement.y - y) >
      config_.provisional_association_maximum_model_residual_m) {
    return false;
  }
  // Keep the normally predicted covariance unchanged. The provisional path
  // may lower d2 by moving the scoring mean, but it never shrinks covariance
  // or injects a fitted covariance into the official filter.
  predicted.state(0) = x;
  predicted.state(1) = y;
  return true;
}

void CvtrTracker::update_track(Track &track,
                               const CvtrMeasurement &measurement,
                               double squared_innovation,
                               bool provisional_association_used) const {
  if (!track.kinematics_initialized) {
    auto &samples = track.initialization_samples;
    if (!samples.empty()) {
      const double sample_gap = seconds_from_nanoseconds(
          elapsed_nanoseconds(samples.back().stamp_ns, track.stamp_ns,
                              "CVTR bootstrap sample time"));
      if (sample_gap > config_.bootstrap_maximum_sample_gap_s) {
        samples.clear();
        track.provisional_association_motion =
            Track::ProvisionalAssociationMotion{};
      }
    }

    const Track::InitializationSample sample{
        track.stamp_ns, measurement.x, measurement.y,
        is_provisional_strong_geometry_support(measurement)};
    if (!samples.empty() &&
        sample.stamp_ns == samples.back().stamp_ns) {
      samples.back() = sample;
    } else {
      samples.push_back(sample);
    }
    while (!samples.empty() &&
           seconds_from_nanoseconds(elapsed_nanoseconds(
               samples.front().stamp_ns, sample.stamp_ns,
               "CVTR bootstrap sample age")) >
               config_.bootstrap_maximum_sample_age_s) {
      samples.pop_front();
    }
    while (samples.size() > config_.bootstrap_maximum_samples) {
      samples.pop_front();
    }

    if (try_initialize_kinematics(track)) {
      track.provisional_association_motion =
          Track::ProvisionalAssociationMotion{};
      track.source_index = measurement.source_index;
      track.innovation_squared = squared_innovation;
      return;
    }
    if (provisional_association_used) {
      // A rescued edge may contribute to the formal five-sample bootstrap,
      // but it cannot recursively arm another provisional rescue. The next
      // association must be feasible under the official CVTR mean before a
      // new provisional fit can become active.
      track.provisional_association_motion =
          Track::ProvisionalAssociationMotion{};
    } else {
      update_provisional_association_motion(track);
    }
  }

  Eigen::Matrix<double, 2, 5> observation =
      Eigen::Matrix<double, 2, 5>::Zero();
  observation(0, 0) = 1.0;
  observation(1, 1) = 1.0;

  MeasurementVector measured;
  measured << measurement.x, measurement.y;
  const MeasurementVector innovation = measured - observation * track.state;
  const MeasurementCovariance update_measurement_noise =
      measurement_update_noise_scale(measurement) * measurement_noise_;
  const MeasurementCovariance innovation_covariance =
      observation * track.covariance * observation.transpose() +
      update_measurement_noise;
  Eigen::LDLT<MeasurementCovariance> decomposition(
      innovation_covariance);
  if (decomposition.info() != Eigen::Success ||
      !decomposition.isPositive()) {
    throw std::runtime_error(
        "EKF update covariance is not positive definite");
  }
  const Eigen::Matrix<double, 5, 2> gain =
      decomposition.solve(observation * track.covariance).transpose();
  if (decomposition.info() != Eigen::Success || !gain.allFinite()) {
    throw std::runtime_error("failed to compute EKF gain");
  }

  track.state += gain * innovation;
  track.state(3) = wrap_angle(track.state(3));
  const Covariance identity = Covariance::Identity();
  const Covariance residual = identity - gain * observation;
  // Joseph form keeps the covariance symmetric positive semidefinite under
  // finite-precision updates.
  track.covariance =
      residual * track.covariance * residual.transpose() +
      gain * update_measurement_noise * gain.transpose();
  track.source_index = measurement.source_index;
  track.innovation_squared = squared_innovation;
  canonicalize_speed(track);
  symmetrize_and_validate(track);
}

bool CvtrTracker::try_initialize_kinematics(Track &track) const {
  const auto &samples = track.initialization_samples;
  if (samples.size() < config_.bootstrap_minimum_samples) {
    return false;
  }
  const double span_s = seconds_from_nanoseconds(elapsed_nanoseconds(
      samples.front().stamp_ns, samples.back().stamp_ns,
      "CVTR bootstrap sample span"));
  if (span_s < config_.bootstrap_minimum_span_s) {
    return false;
  }

  std::vector<double> x_slopes;
  std::vector<double> y_slopes;
  const std::size_t pair_count =
      samples.size() * (samples.size() - 1U) / 2U;
  x_slopes.reserve(pair_count);
  y_slopes.reserve(pair_count);
  for (std::size_t first = 0U; first < samples.size(); ++first) {
    for (std::size_t second = first + 1U; second < samples.size();
         ++second) {
      const double dt = seconds_from_nanoseconds(elapsed_nanoseconds(
          samples[first].stamp_ns, samples[second].stamp_ns,
          "CVTR bootstrap pair time"));
      if (dt < config_.bootstrap_minimum_dt_s) {
        continue;
      }
      x_slopes.push_back(
          (samples[second].x - samples[first].x) / dt);
      y_slopes.push_back(
          (samples[second].y - samples[first].y) / dt);
    }
  }
  if (x_slopes.empty()) {
    return false;
  }

  const double velocity_x = median(std::move(x_slopes));
  const double velocity_y = median(std::move(y_slopes));
  const std::int64_t reference_stamp_ns = samples.back().stamp_ns;
  std::vector<double> x_intercepts;
  std::vector<double> y_intercepts;
  x_intercepts.reserve(samples.size());
  y_intercepts.reserve(samples.size());
  for (const auto &sample : samples) {
    const double relative_time = -seconds_from_nanoseconds(
        elapsed_nanoseconds(sample.stamp_ns, reference_stamp_ns,
                            "CVTR bootstrap reference time"));
    x_intercepts.push_back(sample.x - velocity_x * relative_time);
    y_intercepts.push_back(sample.y - velocity_y * relative_time);
  }
  const double reference_x = median(std::move(x_intercepts));
  const double reference_y = median(std::move(y_intercepts));

  // The paper's position measurement covariance is R=diag(5,5). Apply the
  // same disclosed chi-square gate used for online association to every
  // initialization residual. A contaminated recent window is allowed to age
  // out; it is never converted into a hard velocity.
  for (const auto &sample : samples) {
    const double relative_time = -seconds_from_nanoseconds(
        elapsed_nanoseconds(sample.stamp_ns, reference_stamp_ns,
                            "CVTR bootstrap residual time"));
    const double residual_x =
        sample.x - (reference_x + velocity_x * relative_time);
    const double residual_y =
        sample.y - (reference_y + velocity_y * relative_time);
    if (config_.bootstrap_maximum_model_residual_m > 0.0 &&
        std::hypot(residual_x, residual_y) >
            config_.bootstrap_maximum_model_residual_m) {
      return false;
    }
    const double residual_nis =
        residual_x * residual_x /
            config_.measurement_noise_diagonal[0U] +
        residual_y * residual_y /
            config_.measurement_noise_diagonal[1U];
    if (!std::isfinite(residual_nis) ||
        residual_nis > config_.mahalanobis_gate_squared) {
      return false;
    }
  }

  const double speed_mps = std::hypot(velocity_x, velocity_y);
  if (!std::isfinite(speed_mps) ||
      speed_mps > config_.bootstrap_maximum_speed_mps) {
    return false;
  }
  const double course_rad =
      speed_mps > std::numeric_limits<double>::epsilon()
          ? std::atan2(velocity_y, velocity_x)
          : wrap_angle(config_.initial_course_rad);

  track.state << reference_x, reference_y, speed_mps, course_rad,
      config_.initial_yaw_rate_radps;
  track.covariance.setZero();
  for (Eigen::Index index = 0; index < track.covariance.rows();
       ++index) {
    track.covariance(index, index) =
        config_.initial_covariance_diagonal[
            static_cast<std::size_t>(index)];
  }
  track.kinematics_initialized = true;
  track.initialization_samples.clear();
  canonicalize_speed(track);
  symmetrize_and_validate(track);
  return true;
}

void CvtrTracker::canonicalize_speed(Track &track) const {
  if (track.state(2) >= 0.0) {
    return;
  }
  track.state(2) = -track.state(2);
  track.state(3) = wrap_angle(track.state(3) + kPi);
  Covariance transform = Covariance::Identity();
  transform(2, 2) = -1.0;
  track.covariance =
      transform * track.covariance * transform.transpose();
}

void CvtrTracker::symmetrize_and_validate(Track &track) const {
  track.covariance =
      0.5 * (track.covariance + track.covariance.transpose());
  if (!track.state.allFinite() || !track.covariance.allFinite()) {
    throw std::runtime_error("CVTR state or covariance became non-finite");
  }
  const auto diagonal = track.covariance.diagonal();
  if ((diagonal.array() < -1.0e-9).any()) {
    throw std::runtime_error("CVTR covariance has a negative diagonal");
  }
}

CvtrTracker::Track CvtrTracker::make_track(
    std::int64_t stamp_ns, const CvtrMeasurement &measurement) {
  Track track;
  // Fail before mutation so an exhausted tracker can never wrap and later
  // publish the reserved identifier zero.
  if (next_track_id_ == 0U ||
      next_track_id_ == std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("CVTR track identifier overflow");
  }
  track.id = next_track_id_;
  ++next_track_id_;
  track.stamp_ns = stamp_ns;
  track.state << measurement.x, measurement.y,
      config_.initial_speed_mps, wrap_angle(config_.initial_course_rad),
      config_.initial_yaw_rate_radps;
  track.covariance.setZero();
  for (Eigen::Index index = 0; index < track.covariance.rows(); ++index) {
    track.covariance(index, index) =
        config_.initial_covariance_diagonal[
            static_cast<std::size_t>(index)];
  }
  track.association_history.push_back(true);
  track.initialization_samples.push_back(
      Track::InitializationSample{
          stamp_ns, measurement.x, measurement.y,
          is_provisional_strong_geometry_support(measurement)});
  track.age_iterations = 1U;
  track.total_hits = 1U;
  track.associated_this_iteration = true;
  track.source_index = measurement.source_index;
  track.reportable = !config_.canonical_reportability_enabled;
  update_reportability(track, stamp_ns, &measurement);
  symmetrize_and_validate(track);
  return track;
}

std::vector<std::size_t> CvtrTracker::minimum_cost_assignment(
    const std::vector<std::vector<double>> &costs) {
  const std::size_t size = costs.size();
  if (size == 0U) {
    return {};
  }
  for (const auto &row : costs) {
    if (row.size() != size) {
      throw std::invalid_argument(
          "Munkres cost matrix must be square");
    }
    for (const double cost : row) {
      if (!std::isfinite(cost)) {
        throw std::invalid_argument(
            "Munkres cost matrix must be finite");
      }
    }
  }

  // O(n^3) primal-dual Hungarian/Munkres assignment. The returned vector is
  // indexed by row and contains the assigned column.
  std::vector<double> row_potential(size + 1U, 0.0);
  std::vector<double> column_potential(size + 1U, 0.0);
  std::vector<std::size_t> matched_row(size + 1U, 0U);
  std::vector<std::size_t> predecessor(size + 1U, 0U);

  for (std::size_t row = 1U; row <= size; ++row) {
    matched_row[0U] = row;
    std::size_t column = 0U;
    std::vector<double> minimum(size + 1U,
                                std::numeric_limits<double>::infinity());
    std::vector<bool> used(size + 1U, false);
    do {
      used[column] = true;
      const std::size_t active_row = matched_row[column];
      double delta = std::numeric_limits<double>::infinity();
      std::size_t next_column = 0U;
      for (std::size_t candidate = 1U; candidate <= size; ++candidate) {
        if (used[candidate]) {
          continue;
        }
        const double reduced =
            costs[active_row - 1U][candidate - 1U] -
            row_potential[active_row] -
            column_potential[candidate];
        if (reduced < minimum[candidate]) {
          minimum[candidate] = reduced;
          predecessor[candidate] = column;
        }
        if (minimum[candidate] < delta) {
          delta = minimum[candidate];
          next_column = candidate;
        }
      }
      if (!std::isfinite(delta) || next_column == 0U) {
        throw std::runtime_error("Munkres assignment has no finite augment");
      }
      for (std::size_t candidate = 0U; candidate <= size; ++candidate) {
        if (used[candidate]) {
          row_potential[matched_row[candidate]] += delta;
          column_potential[candidate] -= delta;
        } else {
          minimum[candidate] -= delta;
        }
      }
      column = next_column;
    } while (matched_row[column] != 0U);

    do {
      const std::size_t previous = predecessor[column];
      matched_row[column] = matched_row[previous];
      column = previous;
    } while (column != 0U);
  }

  std::vector<std::size_t> assignment(size, size);
  for (std::size_t column = 1U; column <= size; ++column) {
    if (matched_row[column] != 0U) {
      assignment[matched_row[column] - 1U] = column - 1U;
    }
  }
  if (std::any_of(assignment.begin(), assignment.end(),
                  [size](std::size_t value) { return value >= size; })) {
    throw std::runtime_error("Munkres assignment is incomplete");
  }
  return assignment;
}

CvtrStepStats CvtrTracker::step(
    double stamp_s, const std::vector<CvtrMeasurement> &measurements) {
  return step_nanoseconds(
      seconds_to_nanoseconds(stamp_s, "CVTR step stamp"), measurements);
}

CvtrStepStats CvtrTracker::step_nanoseconds(
    std::int64_t stamp_ns,
    const std::vector<CvtrMeasurement> &measurements) {
  if (stamp_ns_.has_value() && stamp_ns < *stamp_ns_) {
    throw std::invalid_argument("CVTR measurement time moved backward");
  }
  std::vector<std::int64_t> measurement_stamps;
  measurement_stamps.reserve(measurements.size());
  for (const auto &measurement : measurements) {
    validate_measurement(measurement);
    if (measurement.time_offset_s > kMeasurementTimeToleranceS) {
      throw std::invalid_argument(
          "CVTR measurement time is later than its frame stamp");
    }
    std::int64_t offset_ns = seconds_to_nanoseconds(
        measurement.time_offset_s, "CVTR measurement time offset");
    if (offset_ns > kMeasurementTimeToleranceNs) {
      throw std::invalid_argument(
          "CVTR measurement time is later than its frame stamp");
    }
    // A positive offset no larger than the explicit one-nanosecond causal
    // boundary is a wire-quantization artifact. It is clamped before integer
    // addition, so INT64_MAX frame stamps remain well-defined.
    if (offset_ns > 0) {
      offset_ns = 0;
    }
    if (offset_ns < 0 &&
        stamp_ns <
            std::numeric_limits<std::int64_t>::min() - offset_ns) {
      throw std::invalid_argument(
          "CVTR measurement stamp is outside int64 nanosecond range");
    }
    std::int64_t measurement_stamp_ns = stamp_ns + offset_ns;
    if (stamp_ns_.has_value() &&
        measurement_stamp_ns < *stamp_ns_) {
      const auto causal_lag_ns = elapsed_nanoseconds(
          measurement_stamp_ns, *stamp_ns_,
          "CVTR measurement causality");
      if (causal_lag_ns > kMeasurementTimeToleranceNs) {
        throw std::invalid_argument(
            "CVTR measurement time predates tracker state");
      }
      measurement_stamp_ns = *stamp_ns_;
    }
    measurement_stamps.push_back(measurement_stamp_ns);
  }

  CvtrStepStats stats;
  stats.input_measurements = measurements.size();
  stats.tracks_before = tracks_.size();
  for (auto &track : tracks_) {
    track.associated_this_iteration = false;
    track.source_index = -1;
    track.innovation_squared = 0.0;
  }

  const std::size_t track_count = tracks_.size();
  const std::size_t measurement_count = measurements.size();
  const std::size_t matrix_size = track_count + measurement_count;
  std::vector<std::vector<double>> costs(
      matrix_size, std::vector<double>(matrix_size, 0.0));
  std::vector<std::vector<double>> innovations(
      track_count, std::vector<double>(measurement_count, 0.0));
  std::vector<std::vector<bool>> feasible(
      track_count, std::vector<bool>(measurement_count, false));
  std::vector<std::vector<bool>> provisional_edge(
      track_count, std::vector<bool>(measurement_count, false));
  // Normalize feasible and dummy costs by the configured gate.  This makes
  // the Hungarian sentinel independent of the public gate magnitude and
  // guarantees that an infeasible edge can never become cheaper than an
  // allowed unassignment.
  const double invalid_assignment_cost =
      2.0 * static_cast<double>(matrix_size) + 1.0;

  // Freeze the complete official feasibility graph before admitting any
  // provisional rescue. A provisional edge is allowed only when both its
  // track row and measurement column have no official feasible edge. This
  // prevents a provisional edge from stealing a valid measurement or
  // perturbing the official-feasible subgraph. Ties inside the isolated
  // provisional-only subgraph remain ordinary Munkres ties.
  std::vector<std::vector<AssociationMetrics>> official_metrics(
      track_count,
      std::vector<AssociationMetrics>(measurement_count));
  std::vector<bool> track_has_official_feasible(track_count, false);
  std::vector<bool> measurement_has_official_feasible(measurement_count,
                                                       false);
  for (std::size_t track_index = 0U; track_index < track_count;
       ++track_index) {
    const auto &source = tracks_[track_index];
    for (std::size_t measurement_index = 0U;
         measurement_index < measurement_count; ++measurement_index) {
      Track predicted;
      predicted.stamp_ns = source.stamp_ns;
      predicted.state = source.state;
      predicted.covariance = source.covariance;
      predict_track(predicted, measurement_stamps[measurement_index]);
      const auto metrics =
          association_metrics(predicted, measurements[measurement_index]);
      official_metrics[track_index][measurement_index] = metrics;
      innovations[track_index][measurement_index] =
          metrics.squared_mahalanobis_distance;
      if (metrics.squared_mahalanobis_distance <=
          config_.mahalanobis_gate_squared) {
        track_has_official_feasible[track_index] = true;
        measurement_has_official_feasible[measurement_index] = true;
      }
    }
  }

  for (std::size_t track_index = 0U; track_index < track_count;
       ++track_index) {
    bool provisional_track_used = false;
    const auto &source = tracks_[track_index];
    for (std::size_t measurement_index = 0U;
         measurement_index < measurement_count; ++measurement_index) {
      auto metrics = official_metrics[track_index][measurement_index];
      // A provisional mean is a whole-track fail-closed rescue path. If this
      // track has any official candidate, or this measurement is feasible for
      // any other track, no provisional edge may enter the same GNN matrix.
      if (!track_has_official_feasible[track_index] &&
          !measurement_has_official_feasible[measurement_index] &&
          metrics.squared_mahalanobis_distance >
              config_.mahalanobis_gate_squared) {
        Track predicted;
        predicted.stamp_ns = source.stamp_ns;
        predicted.state = source.state;
        predicted.covariance = source.covariance;
        predict_track(predicted, measurement_stamps[measurement_index]);
        Track provisional = predicted;
        if (apply_provisional_association_prediction(
                source, measurements[measurement_index],
                measurement_stamps[measurement_index], provisional)) {
          const auto provisional_metrics = association_metrics(
              provisional, measurements[measurement_index]);
          if (provisional_metrics.squared_mahalanobis_distance <
              metrics.squared_mahalanobis_distance) {
            metrics = provisional_metrics;
            provisional_edge[track_index][measurement_index] = true;
            provisional_track_used = true;
            ++stats.provisional_association_pairs;
          }
        }
      }
      const double distance = metrics.squared_mahalanobis_distance;
      if (distance <= config_.mahalanobis_gate_squared) {
        feasible[track_index][measurement_index] = true;
        const double cost = normalized_association_cost(
            source, metrics);
        costs[track_index][measurement_index] =
            std::min(cost, invalid_assignment_cost);
        if (cost >= 2.0) {
          ++stats.noncompetitive_association_pairs;
        }
        ++stats.feasible_association_pairs;
      } else {
        costs[track_index][measurement_index] =
            invalid_assignment_cost;
      }
    }
    if (provisional_track_used) {
      ++stats.provisional_association_tracks;
    }
    for (std::size_t dummy = measurement_count;
         dummy < matrix_size; ++dummy) {
      costs[track_index][dummy] = 1.0;
    }
  }
  for (std::size_t dummy = track_count; dummy < matrix_size; ++dummy) {
    for (std::size_t measurement_index = 0U;
         measurement_index < measurement_count; ++measurement_index) {
      costs[dummy][measurement_index] = 1.0;
    }
  }

  const auto assignment = minimum_cost_assignment(costs);
  std::vector<std::optional<std::size_t>> matched_measurements(
      track_count);
  std::vector<bool> measurement_used(measurement_count, false);
  for (std::size_t track_index = 0U; track_index < track_count;
       ++track_index) {
    if (assignment.empty()) {
      break;
    }
    const std::size_t measurement_index = assignment[track_index];
    if (measurement_index < measurement_count &&
        feasible[track_index][measurement_index]) {
      matched_measurements[track_index] = measurement_index;
      measurement_used[measurement_index] = true;
      if (provisional_edge[track_index][measurement_index]) {
        ++stats.provisional_associations;
      }
      ++stats.associations;
    }
  }

  for (std::size_t track_index = 0U; track_index < track_count;
       ++track_index) {
    auto &track = tracks_[track_index];
    const bool associated =
        matched_measurements[track_index].has_value();
    if (associated) {
      const std::size_t measurement_index =
          *matched_measurements[track_index];
      predict_track(track, measurement_stamps[measurement_index]);
      update_track(track, measurements[measurement_index],
                   innovations[track_index][measurement_index],
                   provisional_edge[track_index][measurement_index]);
      update_reportability(track, measurement_stamps[measurement_index],
                           &measurements[measurement_index]);
      predict_track(track, stamp_ns);
      ++track.total_hits;
      track.consecutive_misses = 0U;
    } else {
      predict_track(track, stamp_ns);
      track.provisional_association_motion =
          Track::ProvisionalAssociationMotion{};
      update_reportability(track, stamp_ns, nullptr);
      ++track.consecutive_misses;
    }
    ++track.age_iterations;
    track.associated_this_iteration = associated;
    track.association_history.push_back(associated);
    if (track.association_history.size() > config_.management_window) {
      track.association_history.pop_front();
    }
    if (track.kinematics_initialized &&
        hit_count(track) >= config_.confirmation_hits) {
      track.lifecycle = TrackLifecycle::kConfirmed;
    }
  }

  std::vector<Track> survivors;
  survivors.reserve(tracks_.size() + measurement_count);
  for (std::size_t track_index = 0U; track_index < track_count;
       ++track_index) {
    auto &track = tracks_[track_index];
    const bool dead =
        track.association_history.size() == config_.management_window &&
        hit_count(track) < config_.elimination_hits;
    if (dead) {
      stats.deleted_track_ids.push_back(track.id);
      if (matched_measurements[track_index].has_value()) {
        const std::size_t measurement_index =
            *matched_measurements[track_index];
        measurement_used[measurement_index] = false;
        stats.released_measurement_indices.push_back(measurement_index);
      }
    } else {
      survivors.push_back(std::move(track));
    }
  }
  tracks_ = std::move(survivors);
  stats.deleted_tracks = stats.deleted_track_ids.size();
  stats.released_associated_measurements =
      stats.released_measurement_indices.size();

  for (std::size_t measurement_index = 0U;
       measurement_index < measurement_count; ++measurement_index) {
    if (measurement_used[measurement_index]) {
      continue;
    }
    Track track =
        make_track(measurement_stamps[measurement_index],
                   measurements[measurement_index]);
    predict_track(track, stamp_ns);
    tracks_.push_back(std::move(track));
    stats.created_track_ids.push_back(tracks_.back().id);
  }
  stats.created_tracks = stats.created_track_ids.size();

  std::sort(tracks_.begin(), tracks_.end(),
            [](const Track &first, const Track &second) {
              return first.id < second.id;
            });
  for (const auto &track : tracks_) {
    if (track.lifecycle == TrackLifecycle::kConfirmed) {
      ++stats.confirmed_tracks;
    } else {
      ++stats.tentative_tracks;
    }
  }
  stamp_ns_ = stamp_ns;
  return stats;
}

CvtrTrackEstimate CvtrTracker::make_estimate(const Track &track) const {
  CvtrTrackEstimate estimate;
  estimate.id = track.id;
  estimate.lifecycle = track.lifecycle;
  estimate.stamp_ns = track.stamp_ns;
  estimate.stamp_s = seconds_from_nanoseconds(track.stamp_ns);
  estimate.x = track.state(0);
  estimate.y = track.state(1);
  estimate.speed_mps = track.state(2);
  estimate.course_rad = wrap_angle(track.state(3));
  estimate.yaw_rate_radps = track.state(4);
  for (Eigen::Index row = 0; row < track.covariance.rows(); ++row) {
    for (Eigen::Index column = 0; column < track.covariance.cols();
         ++column) {
      estimate.covariance[static_cast<std::size_t>(row * 5 + column)] =
          track.covariance(row, column);
    }
  }
  estimate.age_iterations = track.age_iterations;
  estimate.total_hits = track.total_hits;
  estimate.hits_in_window = hit_count(track);
  estimate.history_size = track.association_history.size();
  estimate.consecutive_misses = track.consecutive_misses;
  estimate.kinematics_initialized = track.kinematics_initialized;
  estimate.provisional_association_active =
      track.provisional_association_motion.valid;
  estimate.provisional_association_consecutive_fits =
      track.provisional_association_motion.consecutive_valid_fits;
  estimate.associated_this_iteration =
      track.associated_this_iteration;
  estimate.source_index = track.source_index;
  estimate.innovation_squared = track.innovation_squared;
  estimate.reportability_quality_hits =
      track.reportability_quality_hits;
  estimate.reportability_motion_consecutive_fits =
      track.reportability_motion_consecutive_fits;
  estimate.reportability_motion_speed_mps =
      track.reportability_motion_speed_mps;
  estimate.reportable = track.reportable;
  estimate.canonical_publication_eligible =
      canonical_publication_eligible(track);
  return estimate;
}

std::vector<CvtrTrackEstimate> CvtrTracker::suppress_canonical_conflicts(
    std::vector<CvtrTrackEstimate> candidates) const {
  if (!config_.canonical_conflict_suppression_enabled ||
      candidates.size() < 2U) {
    return candidates;
  }

  const auto preferred = [](const CvtrTrackEstimate &first,
                            const CvtrTrackEstimate &second) {
    if (first.associated_this_iteration !=
        second.associated_this_iteration) {
      return first.associated_this_iteration;
    }
    if (first.consecutive_misses != second.consecutive_misses) {
      return first.consecutive_misses < second.consecutive_misses;
    }
    if (first.total_hits != second.total_hits) {
      return first.total_hits > second.total_hits;
    }
    if (first.age_iterations != second.age_iterations) {
      return first.age_iterations > second.age_iterations;
    }
    return first.id < second.id;
  };
  std::stable_sort(candidates.begin(), candidates.end(), preferred);

  const auto conflicts = [this](const CvtrTrackEstimate &first,
                                const CvtrTrackEstimate &second) {
    const auto older_age =
        std::max(first.age_iterations, second.age_iterations);
    const auto younger_age =
        std::min(first.age_iterations, second.age_iterations);
    if (older_age - younger_age <
        config_.canonical_conflict_minimum_age_difference_iterations) {
      return false;
    }
    if (std::min(first.speed_mps, second.speed_mps) <
        config_.canonical_conflict_minimum_speed_mps) {
      return false;
    }
    if (std::abs(first.speed_mps - second.speed_mps) >
        config_.canonical_conflict_maximum_speed_difference_mps) {
      return false;
    }
    const double course_difference =
        std::abs(std::remainder(first.course_rad - second.course_rad,
                                2.0 * kPi));
    if (course_difference >
        config_.canonical_conflict_maximum_course_difference_rad) {
      return false;
    }
    const double delta_x = first.x - second.x;
    const double delta_y = first.y - second.y;
    if (std::hypot(delta_x, delta_y) >
        config_.canonical_conflict_maximum_center_distance_m) {
      return false;
    }
    const double mean_course = std::atan2(
        std::sin(first.course_rad) + std::sin(second.course_rad),
        std::cos(first.course_rad) + std::cos(second.course_rad));
    const double lateral_separation =
        std::abs(-std::sin(mean_course) * delta_x +
                 std::cos(mean_course) * delta_y);
    return lateral_separation <=
           config_.canonical_conflict_maximum_lateral_separation_m;
  };

  std::vector<CvtrTrackEstimate> retained;
  retained.reserve(candidates.size());
  for (const auto &candidate : candidates) {
    const bool conflicts_with_retained =
        std::any_of(retained.begin(), retained.end(),
                    [&candidate, &conflicts](const auto &existing) {
                      return conflicts(candidate, existing);
                    });
    if (!conflicts_with_retained) {
      retained.push_back(candidate);
    }
  }
  std::sort(retained.begin(), retained.end(),
            [](const CvtrTrackEstimate &first,
               const CvtrTrackEstimate &second) {
              return first.id < second.id;
            });
  return retained;
}

std::size_t
CvtrTracker::canonical_coasting_limit(const Track &track) const {
  if (config_.canonical_reportability_mature_coasting_enabled &&
      track.total_hits >=
          config_.canonical_reportability_mature_minimum_total_hits) {
    return config_
        .canonical_reportability_mature_maximum_coasting_misses;
  }
  return config_.canonical_reportability_maximum_coasting_misses;
}

bool CvtrTracker::canonical_publication_eligible(const Track &track) const {
  return !config_.canonical_reportability_enabled ||
         (track.reportable &&
          track.consecutive_misses <= canonical_coasting_limit(track));
}

std::vector<CvtrTrackEstimate> CvtrTracker::estimates(
    bool confirmed_only) const {
  std::vector<CvtrTrackEstimate> output;
  output.reserve(tracks_.size());
  for (const auto &track : tracks_) {
    const bool canonical_filtered =
        !canonical_publication_eligible(track);
    if (confirmed_only &&
        (track.lifecycle != TrackLifecycle::kConfirmed ||
         canonical_filtered)) {
      continue;
    }
    output.push_back(make_estimate(track));
  }
  return confirmed_only ? suppress_canonical_conflicts(std::move(output))
                        : output;
}

std::vector<CvtrTrackEstimate> CvtrTracker::predicted_estimates(
    double stamp_s, bool confirmed_only) const {
  return predicted_estimates_nanoseconds(
      seconds_to_nanoseconds(stamp_s, "publication stamp"),
      confirmed_only);
}

std::vector<CvtrTrackEstimate>
CvtrTracker::predicted_estimates_nanoseconds(
    std::int64_t stamp_ns, bool confirmed_only) const {
  if (stamp_ns_.has_value() && stamp_ns < *stamp_ns_) {
    throw std::invalid_argument("CVTR publication time moved backward");
  }
  std::vector<CvtrTrackEstimate> output;
  output.reserve(tracks_.size());
  for (const auto &source : tracks_) {
    const bool canonical_filtered =
        !canonical_publication_eligible(source);
    if (confirmed_only &&
        (source.lifecycle != TrackLifecycle::kConfirmed ||
         canonical_filtered)) {
      continue;
    }
    Track predicted = source;
    predict_track(predicted, stamp_ns);
    output.push_back(make_estimate(predicted));
  }
  return confirmed_only ? suppress_canonical_conflicts(std::move(output))
                        : output;
}

void CvtrTracker::reset() {
  tracks_.clear();
  next_track_id_ = 1U;
  stamp_ns_.reset();
}

}  // namespace lidar_detection
