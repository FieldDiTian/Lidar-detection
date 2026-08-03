#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace lidar_detection {

/// Stable state returned by the explicit Stage B replay-window finalizer.
/// A successfully closed state is cached until fresh replay input arrives, so
/// repeated Trigger calls cannot process or publish a cloud twice.
struct VehicleDetectionFinalizeState {
  static constexpr std::uint64_t kSchemaVersion = 1U;
  static constexpr std::uint64_t kQuietRequiredMs = 1000U;

  bool success{false};
  bool quiet{false};
  bool closed{false};
  std::size_t pending_before{0U};
  std::size_t pending_after{0U};
  std::size_t forced_without_pose{0U};
  std::uint64_t input_clouds{0U};
  std::uint64_t processed_frames{0U};
  std::uint64_t no_pose_frames{0U};
  std::uint64_t output_frames{0U};
};

inline const char *vehicle_detection_json_bool(bool value) noexcept {
  return value ? "true" : "false";
}

inline std::string vehicle_detection_finalize_state_json(
    const VehicleDetectionFinalizeState &state) {
  std::string json;
  json.reserve(512U);
  json += "{\"schema_version\":" +
          std::to_string(VehicleDetectionFinalizeState::kSchemaVersion);
  json += ",\"service\":\"/laguna_vehicle_detection/finalize_replay_window\"";
  json += ",\"success\":";
  json += vehicle_detection_json_bool(state.success);
  json += ",\"quiet\":";
  json += vehicle_detection_json_bool(state.quiet);
  json += ",\"quiet_required_ms\":" +
          std::to_string(VehicleDetectionFinalizeState::kQuietRequiredMs);
  json += ",\"closed\":";
  json += vehicle_detection_json_bool(state.closed);
  json += ",\"pending_before\":" + std::to_string(state.pending_before);
  json += ",\"pending_after\":" + std::to_string(state.pending_after);
  json +=
      ",\"forced_without_pose\":" + std::to_string(state.forced_without_pose);
  json += ",\"input_clouds\":" + std::to_string(state.input_clouds);
  json += ",\"processed_frames\":" + std::to_string(state.processed_frames);
  json += ",\"no_pose_frames\":" + std::to_string(state.no_pose_frames);
  json += ",\"output_frames\":" + std::to_string(state.output_frames);
  json += "}";
  return json;
}

} // namespace lidar_detection
