#pragma once

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace lidar_detection {

enum class TrackLifecycle : std::uint32_t {
  kTentative = 0U,
  kConfirmed = 1U,
};

struct CvtrMeasurement {
  double x{0.0};
  double y{0.0};
  std::int32_t source_index{-1};
  // Stage B cluster support metadata. Point count may scale the covariance of
  // an already-associated update, and point count plus observed extent may
  // contribute to the optional canonical-output reportability latch. When
  // provisional association is explicitly enabled, its separately configured
  // strong-geometry gate also uses these fields to admit a rescue edge. They
  // never directly set CVTR state, lifecycle, target count, or deletion.
  std::uint32_t point_count{0U};
  double observed_length_m{0.0};
  double observed_width_m{0.0};
  // Acquisition time relative to the step frame stamp. The tracker accepts
  // only causal measurements at or before the frame stamp and always returns
  // tracks predicted forward to that common frame stamp. Zero preserves the
  // original frame-synchronous behavior. Upstream code must clamp and
  // diagnose raw future offsets; the tracker itself rejects them fail-closed
  // apart from the explicit one-nanosecond causal boundary.
  double time_offset_s{0.0};
};

struct CvtrTrackerConfig {
  // Paper Table I, in state order [x, y, v, course, yaw_rate].
  std::array<double, 5U> process_noise_diagonal{
      0.005, 0.005, 0.5, 0.005, 0.0005};
  // Table I was evaluated at 20 Hz. The paper does not state how Q varies
  // with a variable EKF step, so this implementation explicitly treats the
  // published diagonal as the 50 ms reference increment and scales by dt.
  double process_noise_reference_period_s{0.05};
  // Paper Table I, in measurement order [x, y].
  std::array<double, 2U> measurement_noise_diagonal{5.0, 5.0};
  // Project extension: adapt only the covariance of an assigned Kalman
  // measurement update by
  // clamp(reference_count / point_count, minimum_scale, maximum_scale).
  // Association, Mahalanobis gating, and bootstrap residual checks continue
  // to use the unscaled paper Table I R above.
  bool point_count_measurement_noise_enabled{true};
  std::size_t point_count_reference_count{20U};
  double point_count_minimum_noise_scale{0.2};
  double point_count_maximum_noise_scale{4.0};

  // The paper specifies a Mahalanobis gate but does not publish its value.
  // 9.21034 is the conservative library default: chi-square(2), 99 percent.
  // The Laguna runtime config explicitly overrides it with its validated gate.
  double mahalanobis_gate_squared{9.210340371976184};

  // Optional project extension for GNN assignment. The paper gates and ranks
  // with squared Mahalanobis distance. With this extension enabled, the
  // Munkres pair cost additionally contains the Gaussian innovation
  // covariance log-determinant and a bounded-in-time miss prior:
  //
  //   d2 / gate + w_logdet * log(det(S) / det(R)) / gate
  //             + miss_cost * consecutive_misses
  //
  // Leaving both a track and a measurement unassigned costs 2.0. Therefore a
  // diffuse stale track can lose to an explicit unassignment plus a new
  // birth, instead of becoming artificially attractive merely because its
  // covariance has grown. The Mahalanobis gate remains mandatory.
  bool gaussian_likelihood_association_cost_enabled{false};
  double association_covariance_log_determinant_weight{1.0};
  double association_miss_cost_per_iteration{0.05};

  // Paper Table I M/N management parameters.
  std::size_t management_window{20U};
  std::size_t confirmation_hits{6U};
  std::size_t elimination_hits{5U};

  // Optional project extension for canonical publication only. Internal
  // association, EKF, paper M/N confirmation, and deletion remain unchanged.
  // A confirmed track becomes reportable through either:
  //
  //  * a robust, contiguous constant-velocity fit to recent map-frame x/y
  //    measurements; or
  //  * repeated vehicle-scale observed geometry in the same rolling frame
  //    window, which preserves stopped/slow obstacle recall.
  //
  // The strong-geometry path can be disabled for motion-only deployments.
  // The motion path deliberately uses map-frame absolute motion, not
  // ego-relative speed. Pair spacing and the physical maximum speed reuse the
  // explicitly configured bootstrap_minimum_dt_s and
  // bootstrap_maximum_speed_mps bounds. Once either path succeeds,
  // reportability remains latched for the track lifetime. There is no
  // track-count cap and no body-heading, course, class, transponder, or truth
  // input. Canonical publication may be bounded to a smaller number of
  // consecutive misses than the internal paper M/N lifecycle; this hides a
  // stale extrapolated box without deleting the track or changing its ID.
  bool canonical_reportability_enabled{false};
  std::size_t canonical_reportability_history_frames{12U};
  std::size_t canonical_reportability_motion_minimum_point_count{3U};
  std::size_t canonical_reportability_motion_minimum_samples{8U};
  double canonical_reportability_motion_minimum_span_s{0.5};
  double canonical_reportability_motion_maximum_sample_gap_s{0.2};
  double canonical_reportability_motion_minimum_speed_mps{2.0};
  double canonical_reportability_motion_maximum_model_residual_m{1.25};
  std::size_t canonical_reportability_motion_required_consecutive_fits{2U};
  bool canonical_reportability_strong_geometry_enabled{true};
  std::size_t canonical_reportability_strong_geometry_required_hits{8U};
  std::size_t canonical_reportability_strong_geometry_minimum_point_count{20U};
  double canonical_reportability_strong_geometry_minimum_observed_area_m2{1.5};
  double canonical_reportability_strong_geometry_minimum_observed_span_m{2.0};
  // Weak newly-admitted tracks receive the base coast budget. A track with
  // enough accumulated associated evidence may receive a larger bounded
  // budget. This changes canonical publication only; association, EKF state,
  // paper M/N lifecycle, and identifiers remain untouched.
  std::size_t canonical_reportability_maximum_coasting_misses{20U};
  bool canonical_reportability_mature_coasting_enabled{false};
  std::size_t canonical_reportability_mature_minimum_total_hits{20U};
  std::size_t canonical_reportability_mature_maximum_coasting_misses{20U};

  // Canonical-output-only physical conflict suppression. It never deletes an
  // internal track or limits the number of spatially distinct tracks. Two
  // confirmed/reportable tracks conflict only when their centers and speeds
  // are nearly identical and their ages differ enough to identify an old
  // coasting hypothesis plus a later rebirth. Co-born nearby tracks are
  // deliberately retained.
  bool canonical_conflict_suppression_enabled{false};
  double canonical_conflict_maximum_center_distance_m{2.25};
  double canonical_conflict_maximum_lateral_separation_m{1.8};
  double canonical_conflict_minimum_speed_mps{2.0};
  double canonical_conflict_maximum_speed_difference_mps{3.0};
  double canonical_conflict_maximum_course_difference_rad{
      0.2617993877991494};
  std::size_t canonical_conflict_minimum_age_difference_iterations{5U};

  // The paper does not publish its initialization covariance. These values
  // are therefore explicit Laguna project parameters, not paper constants.
  std::array<double, 5U> initial_covariance_diagonal{
      5.0, 5.0, 100.0, 9.869604401089358, 1.0};
  double initial_speed_mps{0.0};
  double initial_course_rad{0.0};
  double initial_yaw_rate_radps{0.0};
  double turn_rate_epsilon_radps{1.0e-4};

  // The paper omits track initialization. Course and speed are bootstrapped
  // from a recent, contiguous set of x/y measurements rather than injecting
  // the Stage B body heading. The minimum of five observations prevents one
  // short sample interval from creating an unsafe velocity.
  std::size_t bootstrap_minimum_samples{5U};
  std::size_t bootstrap_maximum_samples{64U};
  double bootstrap_minimum_span_s{0.30};
  double bootstrap_maximum_sample_age_s{0.50};
  double bootstrap_maximum_sample_gap_s{0.20};
  // Pairwise time separations below this value are ignored by Theil-Sen.
  double bootstrap_minimum_dt_s{1.0e-3};
  // Optional project extension: require every recent initialization sample to
  // lie within this Euclidean distance of the robust constant-velocity fit.
  // Zero disables this extra check and leaves the paper-R NIS gate as the only
  // residual test.
  double bootstrap_maximum_model_residual_m{0.0};
  // Paper Section IV describes the AV-21 maximum speed as 310 km/h. This
  // truth-independent physical envelope is only a sanity cap on initialization.
  double bootstrap_maximum_speed_mps{86.11111111111111};

  // Laguna-only association aid for an uninitialized tentative track. A
  // short, strong-geometry position history may estimate Cartesian motion
  // before the formal five-sample bootstrap is ready. The estimate changes
  // only the position used to score the next association edge. Its fitted
  // velocity and provisional mean are never copied into or serialized as the
  // official CVTR state. A selected rescue measurement still follows the
  // ordinary EKF update, formal bootstrap, and paper M/N lifecycle.
  // Defaults keep the extension disabled for library users; Laguna enables
  // it explicitly after dataset-level validation.
  bool provisional_association_enabled{false};
  std::size_t provisional_association_minimum_samples{3U};
  double provisional_association_minimum_span_s{0.20};
  double provisional_association_maximum_sample_gap_s{0.20};
  double provisional_association_minimum_speed_mps{2.0};
  double provisional_association_maximum_model_residual_m{2.0};
  std::size_t provisional_association_required_consecutive_fits{2U};
  // Kept separate from canonical reportability so disabling or tuning output
  // filtering cannot silently alter the association graph.
  std::size_t
      provisional_association_strong_geometry_minimum_point_count{20U};
  double
      provisional_association_strong_geometry_minimum_observed_area_m2{1.5};
  double
      provisional_association_strong_geometry_minimum_observed_span_m{2.0};
};

struct CvtrTrackEstimate {
  std::uint32_t id{0U};
  TrackLifecycle lifecycle{TrackLifecycle::kTentative};
  std::int64_t stamp_ns{0};
  // Compatibility/display view of stamp_ns. Filter time arithmetic never uses
  // epoch-scale floating-point seconds.
  double stamp_s{0.0};
  double x{0.0};
  double y{0.0};
  double speed_mps{0.0};
  double course_rad{0.0};
  double yaw_rate_radps{0.0};
  std::array<double, 25U> covariance{};
  std::size_t age_iterations{0U};
  std::size_t total_hits{0U};
  std::size_t hits_in_window{0U};
  std::size_t history_size{0U};
  std::size_t consecutive_misses{0U};
  bool kinematics_initialized{false};
  // C++ debug view only. The ROS PointCloud2 track schema intentionally does
  // not publish provisional association state or velocity.
  bool provisional_association_active{false};
  std::size_t provisional_association_consecutive_fits{0U};
  bool associated_this_iteration{false};
  std::int32_t source_index{-1};
  // Squared innovation against the official CVTR prediction. For an ordinary
  // association this is the metric used by the gate. If an isolated
  // provisional rescue is selected, this deliberately remains the
  // pre-rescue official value (and may exceed the gate); the provisional
  // scoring metric is not serialized as an official track innovation.
  double innovation_squared{0.0};
  // Number of strong-geometry hits remaining in the rolling reportability
  // frame window. Retained under the historical field name for debug-wire
  // compatibility; it is no longer a lifetime accumulator.
  std::size_t reportability_quality_hits{0U};
  std::size_t reportability_motion_consecutive_fits{0U};
  double reportability_motion_speed_mps{0.0};
  bool reportable{true};
  // C++ diagnostics view of the complete canonical admission/coasting gate
  // before spatial conflict suppression. This is intentionally not added to
  // the ROS PointCloud2 schema, so all_tracks wire compatibility is preserved.
  bool canonical_publication_eligible{true};
};

struct CvtrStepStats {
  std::size_t input_measurements{0U};
  std::size_t tracks_before{0U};
  std::size_t feasible_association_pairs{0U};
  // Mahalanobis-feasible pairs whose likelihood-aware pair cost is no better
  // than explicit track-unassignment plus measurement-birth.
  std::size_t noncompetitive_association_pairs{0U};
  // Number of distinct tentative tracks and candidate edges whose originally
  // infeasible official score was improved by the isolated provisional
  // position, plus the subset selected by GNN. These are diagnostics only;
  // provisional velocity is never exposed in track output.
  std::size_t provisional_association_tracks{0U};
  std::size_t provisional_association_pairs{0U};
  std::size_t provisional_associations{0U};
  std::size_t associations{0U};
  // An associated measurement is released when the track that consumed it
  // fails the M/N elimination rule in the same iteration. The normal birth
  // loop then creates a fresh tentative track from that measurement.
  std::size_t released_associated_measurements{0U};
  std::vector<std::size_t> released_measurement_indices;
  std::size_t created_tracks{0U};
  std::size_t deleted_tracks{0U};
  std::size_t tentative_tracks{0U};
  std::size_t confirmed_tracks{0U};
  std::vector<std::uint32_t> created_track_ids;
  std::vector<std::uint32_t> deleted_track_ids;
};

class CvtrTracker {
 public:
  explicit CvtrTracker(CvtrTrackerConfig config = {});

  // Compatibility wrapper. Runtime ROS callers must prefer step_nanoseconds()
  // so the original header stamp enters the filter without epoch-scale
  // floating-point precision loss.
  CvtrStepStats step(double stamp_s,
                     const std::vector<CvtrMeasurement> &measurements);
  CvtrStepStats
  step_nanoseconds(std::int64_t stamp_ns,
                   const std::vector<CvtrMeasurement> &measurements);

  // confirmed_only is the canonical publication view: confirmed tracks must
  // also have satisfied the optional reportability latch. false always
  // exposes every internal track for all_tracks/debug diagnostics.
  [[nodiscard]] std::vector<CvtrTrackEstimate>
  estimates(bool confirmed_only = false) const;

  // Predict copies to a publication time without changing association
  // history, reportability state, or the measurement-time filter state.
  // confirmed_only follows the same canonical reportability contract as
  // estimates().
  [[nodiscard]] std::vector<CvtrTrackEstimate> predicted_estimates(
      double stamp_s, bool confirmed_only = false) const;
  [[nodiscard]] std::vector<CvtrTrackEstimate>
  predicted_estimates_nanoseconds(std::int64_t stamp_ns,
                                  bool confirmed_only = false) const;

  void reset();

  [[nodiscard]] const CvtrTrackerConfig &config() const noexcept {
    return config_;
  }
  [[nodiscard]] std::size_t track_count() const noexcept {
    return tracks_.size();
  }
  [[nodiscard]] std::optional<double> stamp_s() const noexcept {
    if (!stamp_ns_.has_value()) {
      return std::nullopt;
    }
    return static_cast<double>(*stamp_ns_) / 1.0e9;
  }
  [[nodiscard]] std::optional<std::int64_t>
  stamp_nanoseconds() const noexcept {
    return stamp_ns_;
  }

 private:
  using State = Eigen::Matrix<double, 5, 1>;
  using Covariance = Eigen::Matrix<double, 5, 5>;
  using MeasurementVector = Eigen::Matrix<double, 2, 1>;
  using MeasurementCovariance = Eigen::Matrix<double, 2, 2>;

  struct AssociationMetrics {
    double squared_mahalanobis_distance{0.0};
    double covariance_log_determinant_ratio{0.0};
  };

  struct Track {
    struct InitializationSample {
      std::int64_t stamp_ns{0};
      double x{0.0};
      double y{0.0};
      bool strong_geometry_support{false};
    };

    struct ProvisionalAssociationMotion {
      bool valid{false};
      std::int64_t reference_stamp_ns{0};
      double reference_x{0.0};
      double reference_y{0.0};
      double velocity_x{0.0};
      double velocity_y{0.0};
      std::size_t consecutive_valid_fits{0U};
    };

    struct ReportabilityObservation {
      std::int64_t stamp_ns{0};
      double x{0.0};
      double y{0.0};
      bool associated{false};
      bool motion_support{false};
      bool strong_geometry_support{false};
    };

    std::uint32_t id{0U};
    TrackLifecycle lifecycle{TrackLifecycle::kTentative};
    std::int64_t stamp_ns{0};
    State state{State::Zero()};
    Covariance covariance{Covariance::Identity()};
    std::deque<bool> association_history;
    std::size_t age_iterations{0U};
    std::size_t total_hits{0U};
    std::size_t consecutive_misses{0U};
    bool kinematics_initialized{false};
    std::deque<InitializationSample> initialization_samples;
    ProvisionalAssociationMotion provisional_association_motion;
    bool associated_this_iteration{false};
    std::int32_t source_index{-1};
    double innovation_squared{0.0};
    std::deque<ReportabilityObservation> reportability_history;
    std::size_t reportability_quality_hits{0U};
    std::size_t reportability_motion_consecutive_fits{0U};
    double reportability_motion_speed_mps{0.0};
    bool reportable{true};
  };

  static double wrap_angle(double angle);
  static std::size_t hit_count(const Track &track);
  static std::vector<std::size_t> minimum_cost_assignment(
      const std::vector<std::vector<double>> &costs);

  void validate_config() const;
  void validate_measurement(const CvtrMeasurement &measurement) const;
  void predict_track(Track &track, std::int64_t stamp_ns) const;
  [[nodiscard]] AssociationMetrics
  association_metrics(const Track &track,
                      const CvtrMeasurement &measurement) const;
  [[nodiscard]] double
  normalized_association_cost(const Track &track,
                              const AssociationMetrics &metrics) const;
  [[nodiscard]] double measurement_update_noise_scale(
      const CvtrMeasurement &measurement) const;
  [[nodiscard]] bool
  is_strong_geometry_support(const CvtrMeasurement &measurement) const;
  [[nodiscard]] bool is_provisional_strong_geometry_support(
      const CvtrMeasurement &measurement) const;
  [[nodiscard]] std::optional<double>
  reportability_motion_fit_speed(const Track &track) const;
  void update_reportability(Track &track, std::int64_t observation_stamp_ns,
                            const CvtrMeasurement *measurement) const;
  [[nodiscard]] std::size_t
  canonical_coasting_limit(const Track &track) const;
  [[nodiscard]] bool
  canonical_publication_eligible(const Track &track) const;
  void update_track(Track &track, const CvtrMeasurement &measurement,
                    double innovation_squared,
                    bool provisional_association_used) const;
  void update_provisional_association_motion(Track &track) const;
  [[nodiscard]] bool apply_provisional_association_prediction(
      const Track &source, const CvtrMeasurement &measurement,
      std::int64_t stamp_ns, Track &predicted) const;
  bool try_initialize_kinematics(Track &track) const;
  void canonicalize_speed(Track &track) const;
  void symmetrize_and_validate(Track &track) const;
  Track make_track(std::int64_t stamp_ns,
                   const CvtrMeasurement &measurement);
  CvtrTrackEstimate make_estimate(const Track &track) const;
  [[nodiscard]] std::vector<CvtrTrackEstimate>
  suppress_canonical_conflicts(
      std::vector<CvtrTrackEstimate> candidates) const;

  CvtrTrackerConfig config_;
  Covariance process_noise_{Covariance::Zero()};
  MeasurementCovariance measurement_noise_{
      MeasurementCovariance::Zero()};
  std::vector<Track> tracks_;
  std::uint32_t next_track_id_{1U};
  std::optional<std::int64_t> stamp_ns_;
};

}  // namespace lidar_detection
