#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace lidar_detection {

enum class PredictionHorizonAction {
  kClockBeforeMeasurement,
  kPredict,
  kPublishExpirationClear,
  kSkipExpired,
};

struct PredictionHorizonDecision {
  PredictionHorizonAction action{PredictionHorizonAction::kPredict};
  std::int64_t publication_stamp_ns{0};
};

// Controls the asynchronous publication horizon without touching the EKF.
// One empty output is requested when a measurement epoch first expires; later
// timer ticks remain silent until a newer measurement arrives.
class PredictionHorizonGuard {
public:
  explicit PredictionHorizonGuard(std::int64_t maximum_extrapolation_ns)
      : maximum_extrapolation_ns_(maximum_extrapolation_ns) {
    if (maximum_extrapolation_ns_ <= 0) {
      throw std::invalid_argument(
          "prediction horizon must be positive nanoseconds");
    }
  }

  [[nodiscard]] PredictionHorizonDecision
  decide(std::int64_t now_ns, std::int64_t measurement_stamp_ns) {
    if (now_ns < measurement_stamp_ns) {
      return {PredictionHorizonAction::kClockBeforeMeasurement, now_ns};
    }
    const auto maximum_prediction_ns =
        measurement_stamp_ns >
                std::numeric_limits<std::int64_t>::max() -
                    maximum_extrapolation_ns_
            ? std::numeric_limits<std::int64_t>::max()
            : measurement_stamp_ns + maximum_extrapolation_ns_;
    if (now_ns <= maximum_prediction_ns) {
      expired_measurement_stamp_ns_.reset();
      return {PredictionHorizonAction::kPredict, now_ns};
    }
    if (!expired_measurement_stamp_ns_.has_value() ||
        *expired_measurement_stamp_ns_ != measurement_stamp_ns) {
      expired_measurement_stamp_ns_ = measurement_stamp_ns;
      return {PredictionHorizonAction::kPublishExpirationClear, now_ns};
    }
    return {PredictionHorizonAction::kSkipExpired, now_ns};
  }

  void reset() noexcept { expired_measurement_stamp_ns_.reset(); }

private:
  std::int64_t maximum_extrapolation_ns_;
  std::optional<std::int64_t> expired_measurement_stamp_ns_;
};

} // namespace lidar_detection
