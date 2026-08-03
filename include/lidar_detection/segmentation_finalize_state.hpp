#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace lidar_detection {

/// Stable, poll-safe state returned by the Stage A replay-window finalizer.
///
/// Every counter changes only when an input callback, worker transition, or
/// non-empty EOF flush changes pipeline state.  Poll request counts, steady
/// timestamps, and continuously increasing quiet ages are deliberately absent
/// so two unchanged Trigger responses have byte-identical JSON.
struct SegmentationFinalizeState {
  static constexpr std::uint64_t kSchemaVersion = 1U;
  static constexpr std::uint64_t kQuietRequiredMs = 1000U;

  bool quiet{false};
  bool closed{false};
  std::uint64_t receive_callbacks_active{0U};
  std::uint64_t receive_callbacks_started{0U};
  std::uint64_t receive_callbacks_completed{0U};
  std::array<std::uint64_t, 3U> received{};
  std::array<std::uint64_t, 3U> sync_skew_drops{};
  std::array<std::uint64_t, 3U> sync_queue_overflow_drops{};
  std::array<std::uint64_t, 3U> frame_mismatches{};
  std::array<std::uint64_t, 3U> sync_queue_depths{};
  std::array<std::uint64_t, 3U> eof_flushed_unmatched{};
  std::uint64_t eof_flush_events{0U};
  std::uint64_t synchronized_sets{0U};
  std::uint64_t processed_sets{0U};
  std::uint64_t published_output_sets{0U};
  std::uint64_t processing_errors{0U};
  std::uint64_t processing_queue_drops{0U};
  std::uint64_t processing_queue_depth{0U};
  std::uint64_t processing_active_sets{0U};
  std::uint64_t motion_compensation_dropped_sets{0U};
  std::uint64_t odometry_wait_timeouts{0U};
  std::optional<std::int64_t> last_output_header_stamp_ns;
};

namespace detail {

inline void append_sensor_counts(std::string &json, const char *key,
                                 const std::array<std::uint64_t, 3U> &values) {
  json += "\"";
  json += key;
  json += "\":{\"front\":" + std::to_string(values[0U]);
  json += ",\"left\":" + std::to_string(values[1U]);
  json += ",\"right\":" + std::to_string(values[2U]) + "}";
}

inline const char *json_bool(bool value) noexcept {
  return value ? "true" : "false";
}

} // namespace detail

/// Serialize in a fixed key order with no volatile poll-derived fields.
inline std::string
segmentation_finalize_state_json(const SegmentationFinalizeState &state) {
  std::string json;
  json.reserve(1024U);
  json += "{\"schema_version\":" +
          std::to_string(SegmentationFinalizeState::kSchemaVersion);
  json +=
      ",\"service\":\"/laguna_segmentation/finalize_replay_window\"";
  json += ",\"quiet\":";
  json += detail::json_bool(state.quiet);
  json += ",\"quiet_required_ms\":" +
          std::to_string(SegmentationFinalizeState::kQuietRequiredMs);
  json += ",\"closed\":";
  json += detail::json_bool(state.closed);
  json += ",\"receive_callbacks\":{\"active\":" +
          std::to_string(state.receive_callbacks_active);
  json += ",\"started\":" +
          std::to_string(state.receive_callbacks_started);
  json += ",\"completed\":" +
          std::to_string(state.receive_callbacks_completed) + "},";
  detail::append_sensor_counts(json, "received", state.received);
  json += ",";
  detail::append_sensor_counts(json, "sync_skew_drops",
                               state.sync_skew_drops);
  json += ",";
  detail::append_sensor_counts(json, "sync_queue_overflow_drops",
                               state.sync_queue_overflow_drops);
  json += ",";
  detail::append_sensor_counts(json, "frame_mismatches",
                               state.frame_mismatches);
  json += ",";
  detail::append_sensor_counts(json, "sync_queue_depths",
                               state.sync_queue_depths);
  json += ",\"eof_flush\":{\"events\":" +
          std::to_string(state.eof_flush_events) + ",";
  detail::append_sensor_counts(json, "flushed_unmatched",
                               state.eof_flushed_unmatched);
  json += "}";
  json += ",\"synchronized_sets\":" +
          std::to_string(state.synchronized_sets);
  json += ",\"processed_sets\":" + std::to_string(state.processed_sets);
  json += ",\"published_output_sets\":" +
          std::to_string(state.published_output_sets);
  json += ",\"processing_errors\":" +
          std::to_string(state.processing_errors);
  json += ",\"processing_queue\":{\"depth\":" +
          std::to_string(state.processing_queue_depth);
  json += ",\"active_sets\":" +
          std::to_string(state.processing_active_sets);
  json += ",\"drops\":" +
          std::to_string(state.processing_queue_drops) + "}";
  json += ",\"motion_compensation_dropped_sets\":" +
          std::to_string(state.motion_compensation_dropped_sets);
  json += ",\"odometry_wait_timeouts\":" +
          std::to_string(state.odometry_wait_timeouts);
  json += ",\"last_output_header_stamp_ns\":";
  json += state.last_output_header_stamp_ns.has_value()
              ? std::to_string(*state.last_output_header_stamp_ns)
              : "null";
  json += "}";
  return json;
}

} // namespace lidar_detection
