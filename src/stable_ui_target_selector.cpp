#include "lidar_detection/stable_ui_target_selector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lidar_detection {
namespace {

double position_covariance_trace(const CvtrTrackEstimate &track) {
  return track.covariance[0U] + track.covariance[6U];
}

void validate_track(const CvtrTrackEstimate &track) {
  const std::array<double, 6U> state{
      track.stamp_s,       track.x,          track.y,
      track.speed_mps,     track.course_rad, track.yaw_rate_radps,
  };
  if (!std::all_of(state.begin(), state.end(),
                   [](double value) { return std::isfinite(value); }) ||
      !std::all_of(track.covariance.begin(), track.covariance.end(),
                   [](double value) { return std::isfinite(value); }) ||
      position_covariance_trace(track) < 0.0) {
    throw std::invalid_argument(
        "stable UI target selection requires finite CVTR estimates with "
        "nonnegative position covariance");
  }
}

void validate_detection(const StableUiTargetDetectionMetadata &detection) {
  const std::array<double, 5U> geometry{
      detection.relative_x_m, detection.relative_y_m,
      detection.body_yaw_in_map_rad, detection.length_m, detection.width_m,
  };
  if (detection.source_index < 0 ||
      !std::all_of(geometry.begin(), geometry.end(),
                   [](double value) { return std::isfinite(value); }) ||
      detection.length_m <= 0.0 || detection.width_m <= 0.0) {
    throw std::invalid_argument(
        "stable UI target selection requires finite positive Stage B "
        "detection geometry and a nonnegative source index");
  }
}

StableUiTargetBodyGeometry
body_geometry(const StableUiTargetDetectionMetadata &detection) {
  return StableUiTargetBodyGeometry{
      detection.body_yaw_in_map_rad, detection.length_m, detection.width_m};
}

} // namespace

double stable_ui_target_score(
    const CvtrTrackEstimate &track,
    const StableUiTargetDetectionMetadata *current_detection) {
  validate_track(track);
  if (current_detection != nullptr) {
    validate_detection(*current_detection);
  }
  const double association_score =
      track.associated_this_iteration ? 2.0 : 0.0;
  const double hit_ratio =
      track.history_size == 0U
          ? 0.0
          : static_cast<double>(track.hits_in_window) /
                static_cast<double>(track.history_size);
  const double lifetime_hit_ratio =
      track.age_iterations == 0U
          ? 0.0
          : static_cast<double>(track.total_hits) /
                static_cast<double>(track.age_iterations);
  const double maturity =
      std::min(static_cast<double>(track.total_hits) / 20.0, 1.0);
  const double misses = static_cast<double>(
      std::min<std::size_t>(track.consecutive_misses, 5U));
  const double covariance_penalty =
      0.25 * std::log1p(position_covariance_trace(track) / 5.0);

  double score = association_score + 1.5 * hit_ratio +
                 lifetime_hit_ratio + 0.75 * maturity - 0.15 * misses -
                 covariance_penalty;
  if (current_detection != nullptr) {
    const double range_m =
        std::hypot(current_detection->relative_x_m,
                   current_detection->relative_y_m);
    if (range_m < 8.0 && std::abs(current_detection->relative_x_m) < 3.0) {
      score -= 1.5;
    }
    if (range_m > 100.0) {
      score -= 1.0;
    }
  }
  return score;
}

StableUiTargetSelector::StableUiTargetSelector(
    StableUiTargetSelectorConfig config)
    : config_(std::move(config)), slots_(config_.maximum_tracks) {
  if (config_.maximum_tracks == 0U || config_.maximum_tracks > 2U ||
      !std::isfinite(config_.hold_s) || config_.hold_s < 0.0 ||
      config_.minimum_incumbent_frames == 0U ||
      config_.challenger_confirmation_frames == 0U ||
      !std::isfinite(config_.challenger_score_margin) ||
      config_.challenger_score_margin < 0.0) {
    throw std::invalid_argument(
        "stable UI target selection requires maximum_tracks in [1,2], "
        "positive frame counts, and finite nonnegative hold/margin values");
  }
}

StableUiTargetSelection StableUiTargetSelector::select(
    std::uint32_t epoch, double sensor_stamp_s,
    const std::vector<CvtrTrackEstimate> &tracks,
    const std::vector<StableUiTargetDetectionMetadata> &detections) {
  if (!std::isfinite(sensor_stamp_s)) {
    throw std::invalid_argument(
        "stable UI target selection requires a finite sensor timestamp");
  }
  std::unordered_set<std::uint32_t> track_ids;
  track_ids.reserve(tracks.size());
  for (const auto &track : tracks) {
    validate_track(track);
    if (!track_ids.insert(track.id).second) {
      throw std::invalid_argument(
          "stable UI target selection requires unique track IDs");
    }
  }
  std::unordered_map<std::int32_t, const StableUiTargetDetectionMetadata *>
      detections_by_source;
  detections_by_source.reserve(detections.size());
  for (const auto &detection : detections) {
    validate_detection(detection);
    if (!detections_by_source.emplace(detection.source_index, &detection)
             .second) {
      throw std::invalid_argument(
          "stable UI target selection requires unique detection source "
          "indices");
    }
  }
  if (epoch_.has_value() && *epoch_ == epoch &&
      last_update_sensor_stamp_s_.has_value() &&
      sensor_stamp_s < *last_update_sensor_stamp_s_) {
    throw std::invalid_argument(
        "stable UI target selection sensor time moved backward");
  }

  if (!epoch_.has_value() || *epoch_ != epoch) {
    for (auto &slot : slots_) {
      slot.reset();
    }
    epoch_ = epoch;
    last_update_sensor_stamp_s_.reset();
    challenger_.reset();
  }
  last_update_sensor_stamp_s_ = sensor_stamp_s;

  const auto current_detection =
      [&detections_by_source](
          const CvtrTrackEstimate &track)
      -> const StableUiTargetDetectionMetadata * {
    if (!track.associated_this_iteration || track.source_index < 0) {
      return nullptr;
    }
    const auto detection = detections_by_source.find(track.source_index);
    return detection == detections_by_source.end() ? nullptr
                                                    : detection->second;
  };

  StableUiTargetSelection selection;
  std::vector<bool> selected_track(tracks.size(), false);
  for (std::size_t slot_index = 0U; slot_index < slots_.size();
       ++slot_index) {
    auto &slot = slots_[slot_index];
    if (!slot.has_value()) {
      continue;
    }
    if (slot->epoch != epoch) {
      slot.reset();
      continue;
    }
    const auto track_iterator =
        std::find_if(tracks.begin(), tracks.end(), [&slot](const auto &track) {
          return track.id == slot->track_id &&
                 track.lifecycle == TrackLifecycle::kConfirmed;
        });
    if (track_iterator == tracks.end()) {
      slot.reset();
      continue;
    }
    const double missed_duration_s =
        sensor_stamp_s - slot->last_seen_sensor_stamp_s;
    if (track_iterator->consecutive_misses >
            config_.maximum_consecutive_misses ||
        missed_duration_s > config_.hold_s) {
      slot.reset();
      continue;
    }

    const auto *detection = current_detection(*track_iterator);
    const bool fresh = detection != nullptr;
    if (fresh) {
      slot->last_seen_sensor_stamp_s = sensor_stamp_s;
      slot->body = body_geometry(*detection);
    }
    ++slot->incumbent_frames;
    const auto track_index =
        static_cast<std::size_t>(track_iterator - tracks.begin());
    selected_track[track_index] = true;
    selection.tracks.push_back(StableUiSelectedTrack{
        slot_index, *track_iterator, slot->body, fresh,
        stable_ui_target_score(*track_iterator, detection)});
  }

  struct Candidate {
    std::size_t track_index{0U};
    const StableUiTargetDetectionMetadata *detection{nullptr};
    double score{0.0};
  };
  std::vector<Candidate> new_candidates;
  new_candidates.reserve(tracks.size());
  for (std::size_t track_index = 0U; track_index < tracks.size();
       ++track_index) {
    const auto &track = tracks[track_index];
    const auto *detection = current_detection(track);
    if (track.lifecycle != TrackLifecycle::kConfirmed ||
        !track.associated_this_iteration || detection == nullptr ||
        selected_track[track_index]) {
      continue;
    }
    const bool already_reserved =
        std::any_of(slots_.begin(), slots_.end(),
                    [&track](const std::optional<Slot> &slot) {
                      return slot.has_value() &&
                             slot->track_id == track.id;
                    });
    if (!already_reserved) {
      new_candidates.push_back(Candidate{
          track_index, detection, stable_ui_target_score(track, detection)});
    }
  }
  const auto better_candidate = [&tracks](const Candidate &first,
                                           const Candidate &second) {
    if (first.score != second.score) {
      return first.score > second.score;
    }
    return tracks[first.track_index].id < tracks[second.track_index].id;
  };
  std::sort(new_candidates.begin(), new_candidates.end(), better_candidate);

  auto candidate = new_candidates.begin();
  for (std::size_t slot_index = 0U;
       slot_index < slots_.size() && candidate != new_candidates.end();
       ++slot_index) {
    auto &slot = slots_[slot_index];
    if (slot.has_value()) {
      continue;
    }
    const auto &track = tracks[candidate->track_index];
    slot = Slot{epoch, track.id, sensor_stamp_s, 1U,
                body_geometry(*candidate->detection)};
    selection.tracks.push_back(
        StableUiSelectedTrack{slot_index, track, slot->body, true,
                              candidate->score});
    selected_track[candidate->track_index] = true;
    ++candidate;
  }

  std::vector<Candidate> challengers;
  for (; candidate != new_candidates.end(); ++candidate) {
    challengers.push_back(*candidate);
  }
  std::optional<std::size_t> weakest_selection_index;
  for (std::size_t index = 0U; index < selection.tracks.size(); ++index) {
    const auto slot_index = selection.tracks[index].slot;
    if (!slots_[slot_index].has_value() ||
        slots_[slot_index]->incumbent_frames <
            config_.minimum_incumbent_frames) {
      continue;
    }
    if (!weakest_selection_index.has_value() ||
        selection.tracks[index].score <
            selection.tracks[*weakest_selection_index].score ||
        (selection.tracks[index].score ==
             selection.tracks[*weakest_selection_index].score &&
         selection.tracks[index].estimate.id >
             selection.tracks[*weakest_selection_index].estimate.id)) {
      weakest_selection_index = index;
    }
  }

  if (!challengers.empty() && weakest_selection_index.has_value()) {
    std::sort(challengers.begin(), challengers.end(), better_candidate);
    const auto &best_challenger = challengers.front();
    const auto &challenger_track = tracks[best_challenger.track_index];
    const auto &weakest = selection.tracks[*weakest_selection_index];
    if (best_challenger.score >
        weakest.score + config_.challenger_score_margin) {
      const bool same_challenge =
          challenger_.has_value() &&
          challenger_->slot == weakest.slot &&
          challenger_->incumbent_track_id == weakest.estimate.id &&
          challenger_->challenger_track_id == challenger_track.id;
      challenger_ =
          Challenger{weakest.slot, weakest.estimate.id, challenger_track.id,
                     same_challenge
                         ? challenger_->consecutive_frames + 1U
                         : 1U};
      if (challenger_->consecutive_frames >=
          config_.challenger_confirmation_frames) {
        auto &slot = slots_[weakest.slot];
        slot = Slot{epoch, challenger_track.id, sensor_stamp_s, 1U,
                    body_geometry(*best_challenger.detection)};
        selection.tracks[*weakest_selection_index] =
            StableUiSelectedTrack{weakest.slot, challenger_track, slot->body,
                                  true, best_challenger.score};
        ++selection.replacements;
        challenger_.reset();
      }
    } else {
      challenger_.reset();
    }
  } else {
    challenger_.reset();
  }

  std::sort(selection.tracks.begin(), selection.tracks.end(),
            [](const StableUiSelectedTrack &first,
               const StableUiSelectedTrack &second) {
              return first.slot < second.slot;
            });
  selection.reserved_slots = reserved_slot_count();
  return selection;
}

void StableUiTargetSelector::reset() noexcept {
  for (auto &slot : slots_) {
    slot.reset();
  }
  epoch_.reset();
  last_update_sensor_stamp_s_.reset();
  challenger_.reset();
}

const StableUiTargetSelectorConfig &
StableUiTargetSelector::config() const noexcept {
  return config_;
}

std::size_t StableUiTargetSelector::reserved_slot_count() const noexcept {
  return static_cast<std::size_t>(
      std::count_if(slots_.begin(), slots_.end(),
                    [](const std::optional<Slot> &slot) {
                      return slot.has_value();
                    }));
}

} // namespace lidar_detection
