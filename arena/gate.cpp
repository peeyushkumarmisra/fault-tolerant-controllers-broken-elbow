/**
 * gate.cpp
 * What:  The gate between controller and motors.
 * Core:  apply_gate, report_push
 * Shell: none
 */
#include "arena/gate.hpp"

#include <cmath>
#include <stdexcept>

namespace elbow {

Vec4 apply_gate(const Vec4& asked, double limit, bool elbow_failed) {
    // CONTRACT
    if (!asked.allFinite()) {
        throw std::invalid_argument("the gate got a torque that is not a number");
    }
    Vec4 given = asked.cwiseMax(-limit).cwiseMin(limit);
    if (elbow_failed) {
        given.tail<2>().setZero();
    }
    return given;
}

Push::Push(const Params& params)
    : slow_size(params.list("fixed.scenarios.slow_push_nm", 2)),
      slow_speed(params.list("fixed.scenarios.slow_push_rad_s", 2)),
      fast_size(params.number("fixed.scenarios.fast_push_nm")),
      fast_speed(2.0 * M_PI * params.number("fixed.scenarios.fast_push_hz")) {}

Vec4 report_push(const Push& push, double time) {
    const double shake = push.fast_size * std::sin(push.fast_speed * time);
    Vec4 out = Vec4::Zero();
    out(kShoulder) = push.slow_size(0) * std::sin(push.slow_speed(0) * time) + shake;
    out(kElbowPitch) = push.slow_size(1) * std::cos(push.slow_speed(1) * time) + shake;
    return out;
}

}  // namespace elbow
