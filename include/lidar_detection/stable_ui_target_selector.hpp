#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "lidar_detection/cvtr_tracker.hpp"

namespace lidar_detection {

struct StableUiTargetSelectorConfig {
  std::size_t maximum_tracks{2U};
  double hold_s{0.30};
  std::size_t minimum_incumbent_frames{5U};
  std::size_t challenger_confirmation_frames{2U};
  double challenger_score_margin{0.30};
  std::size_t maximum_consecutive_misses{2U};
};

struct StableUiTargetDetectionMetadata {
  std::int32_t source_index{-1};
  double relative_x_m{0.0};
  double relative_y_m{0.0};
  double body_yaw_in_map_rad{0.0};
  double length_m{0.0};
  double width_m{0.0};
};

struct StableUiTargetBodyGeometry {
  double yaw_in_map_rad{0.0};
  double length_m{0.0};
  double width_m{0.0};
};

struct StableUiSelectedTrack {
  std::size_t slot{0U};
  CvtrTrackEstimate estimate;
  StableUiTargetBodyGeometry body;
  bool fresh{false};
  double score{0.0};
};

struct StableUiTargetSelection {
  std::vector<StableUiSelectedTrack> tracks;
  std::size_t reserved_slots{0U};
  std::size_t replacements{0U};
};

/// Truth-free quality score used only for UI slot admission/replacement.
double stable_ui_target_score(
    const CvtrTrackEstimate &track,
    const StableUiTargetDetectionMetadata *current_detection = nullptr);

/// UI-only stable selection over immutable CVTR estimates and current Stage B
/// display metadata. New slots admit only confirmed tracks associated in the
/// current measurement frame. A selected confirmed track may coast in its
/// slot for `hold_s`, but coasting never advances the slot's last-seen sensor
/// timestamp or cached body geometry.
class StableUiTargetSelector {
public:
  explicit StableUiTargetSelector(StableUiTargetSelectorConfig config = {});

  [[nodiscard]] StableUiTargetSelection
  select(std::uint32_t epoch, double sensor_stamp_s,
         const std::vector<CvtrTrackEstimate> &tracks,
         const std::vector<StableUiTargetDetectionMetadata> &detections);

  void reset() noexcept;

  [[nodiscard]] const StableUiTargetSelectorConfig &config() const noexcept;
  [[nodiscard]] std::size_t reserved_slot_count() const noexcept;

private:
  struct Slot {
    std::uint32_t epoch{0U};
    std::uint32_t track_id{0U};
    double last_seen_sensor_stamp_s{0.0};
    std::size_t incumbent_frames{0U};
    StableUiTargetBodyGeometry body;
  };

  struct Challenger {
    std::size_t slot{0U};
    std::uint32_t incumbent_track_id{0U};
    std::uint32_t challenger_track_id{0U};
    std::size_t consecutive_frames{0U};
  };

  StableUiTargetSelectorConfig config_;
  std::vector<std::optional<Slot>> slots_;
  std::optional<std::uint32_t> epoch_;
  std::optional<double> last_update_sensor_stamp_s_;
  std::optional<Challenger> challenger_;
};

} // namespace lidar_detection
