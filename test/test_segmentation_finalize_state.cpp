#include <array>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include "lidar_detection/segmentation_finalize_state.hpp"

namespace lidar_detection {
namespace {

TEST(SegmentationFinalizeStateTest, JsonSchemaIsExactAndPollStable) {
  SegmentationFinalizeState state;
  state.quiet = true;
  state.closed = true;
  state.receive_callbacks_active = 0U;
  state.receive_callbacks_started = 9U;
  state.receive_callbacks_completed = 9U;
  state.received = {3U, 3U, 3U};
  state.sync_skew_drops = {1U, 0U, 2U};
  state.sync_queue_overflow_drops = {0U, 4U, 0U};
  state.frame_mismatches = {0U, 0U, 1U};
  state.sync_queue_depths = {0U, 0U, 0U};
  state.eof_flushed_unmatched = {1U, 0U, 2U};
  state.eof_flush_events = 1U;
  state.synchronized_sets = 2U;
  state.processed_sets = 2U;
  state.published_output_sets = 2U;
  state.processing_errors = 0U;
  state.processing_queue_drops = 0U;
  state.processing_queue_depth = 0U;
  state.processing_active_sets = 0U;
  state.motion_compensation_dropped_sets = 1U;
  state.odometry_wait_timeouts = 1U;
  state.last_output_header_stamp_ns = 123456789LL;

  const std::string expected =
      "{\"schema_version\":1,\"service\":\"/laguna_segmentation/"
      "finalize_replay_window\",\"quiet\":true,\"quiet_required_ms\":1000,"
      "\"closed\":true,\"receive_callbacks\":{\"active\":0,\"started\":9,"
      "\"completed\":9},\"received\":{\"front\":3,\"left\":3,\"right\":3},"
      "\"sync_skew_drops\":{\"front\":1,\"left\":0,\"right\":2},"
      "\"sync_queue_overflow_drops\":{\"front\":0,\"left\":4,\"right\":0},"
      "\"frame_mismatches\":{\"front\":0,\"left\":0,\"right\":1},"
      "\"sync_queue_depths\":{\"front\":0,\"left\":0,\"right\":0},"
      "\"eof_flush\":{\"events\":1,\"flushed_unmatched\":{\"front\":1,"
      "\"left\":0,\"right\":2}},\"synchronized_sets\":2,\"processed_sets\":2,"
      "\"published_output_sets\":2,\"processing_errors\":0,"
      "\"processing_queue\":{\"depth\":0,"
      "\"active_sets\":0,\"drops\":0},\"motion_compensation_dropped_sets\":1,"
      "\"odometry_wait_timeouts\":1,\"last_output_header_stamp_ns\":"
      "123456789}";

  EXPECT_EQ(segmentation_finalize_state_json(state), expected);
  EXPECT_EQ(segmentation_finalize_state_json(state),
            segmentation_finalize_state_json(state));
}

TEST(SegmentationFinalizeStateTest, MissingOutputStampIsStableJsonNull) {
  const SegmentationFinalizeState state;
  const auto first = segmentation_finalize_state_json(state);
  const auto second = segmentation_finalize_state_json(state);

  EXPECT_EQ(first, second);
  EXPECT_NE(first.find("\"last_output_header_stamp_ns\":null"),
            std::string::npos);
  EXPECT_EQ(first.find("request"), std::string::npos);
  EXPECT_EQ(first.find("quiet_age"), std::string::npos);
  EXPECT_EQ(first.find("steady"), std::string::npos);
}

} // namespace
} // namespace lidar_detection
