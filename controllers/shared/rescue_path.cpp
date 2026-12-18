/**
 * rescue_path.cpp
 * What:  The way out after the snap: a smooth pull of the shoulder, as in the report.
 * Core:  RescuePath::at
 * Shell: none
 */
#include "controllers/shared/rescue_path.hpp"

#include <algorithm>
#include <cmath>

namespace elbow {

namespace {
constexpr double kHalfTurnDeg = 180.0;
}

RescuePath::RescuePath(const Params& params)
    : target_shoulder_(params.number("tunable.rescue_path.target_shoulder_deg") * M_PI /
                       kHalfTurnDeg),
      pull_speed_(params.number("tunable.rescue_path.pull_speed_rad_s")),
      calm_after_(params.number("tunable.rescue_path.calm_after_s")),
      calm_ramp_(params.number("tunable.rescue_path.calm_ramp_s")) {}

void RescuePath::start(const ArmState& state) {
    start_q_ = state.q.head<2>();
    start_speed_ = state.dq(kShoulder);
}

RescueTarget RescuePath::at(double elapsed) const {
    // critically damped pull: gap(t) = (c1 + c2 t) e^(-w t), the report's curve plus start speed
    const double w = pull_speed_;
    const double c1 = start_q_(kShoulder) - target_shoulder_;
    const double c2 = start_speed_ + w * c1;
    const double fade = std::exp(-w * elapsed);
    const double line = c1 + c2 * elapsed;

    RescueTarget out;
    out.q << start_q_(kBase), target_shoulder_ + line * fade;
    out.dq << 0.0, (c2 - w * line) * fade;
    out.ddq << 0.0, (w * w * line - 2.0 * w * c2) * fade;
    out.calm = std::clamp((elapsed - calm_after_) / calm_ramp_, 0.0, 1.0);
    return out;
}

}  // namespace elbow
