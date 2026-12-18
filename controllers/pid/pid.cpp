/**
 * pid.cpp
 * What:  One PID per joint. It knows nothing about the arm, so it is the baseline.
 * Core:  Pid::reach, Pid::rescue
 * Shell: none
 */
#include "controllers/pid/pid.hpp"

#include <utility>

namespace elbow {

Pid::Pid(std::shared_ptr<const ArmModel> model, const Params& params)
    : model_(std::move(model)),
      kp_(params.list("tunable.pid.kp", 4)),
      ki_(params.list("tunable.pid.ki", 4)),
      kd_(params.list("tunable.pid.kd", 4)),
      rescue_kp_(params.list("tunable.pid.rescue_kp", 2)),
      rescue_ki_(params.list("tunable.pid.rescue_ki", 2)),
      rescue_kd_(params.list("tunable.pid.rescue_kd", 2)),
      limit_(params.number("tunable.pid.integral_limit_nm")),
      rescue_calm_(params.number("tunable.pid.rescue_calm")) {}

Vec4 Pid::reach(const ArmState& state, const Target& target, double dt) {
    const Vec4 error = angle_error(target.q, state.q);
    built_up_ = (built_up_ + ki_.cwiseProduct(error) * dt).cwiseMax(-limit_).cwiseMin(limit_);
    // the shoulder starts the rescue with the push that already carries the arm's weight
    rescue_built_up_ = built_up_.head<2>();
    return kp_.cwiseProduct(error) + built_up_ + kd_.cwiseProduct(target.dq - state.dq);
}

Vec2 Pid::rescue(const ArmState& state, const RescueTarget& target, double dt) {
    const Vec2 error = angle_error(target.q, state.q.head<2>());
    rescue_built_up_ =
        (rescue_built_up_ + rescue_ki_.cwiseProduct(error) * dt).cwiseMax(-limit_).cwiseMin(limit_);
    const Vec2 speed_error = target.dq - state.dq.head<2>();
    // no model here: the shoulder simply leans the way the dead link swings
    const Vec2 lean(state.dq(kElbowSide), state.dq(kElbowPitch));
    return rescue_kp_.cwiseProduct(error) + rescue_built_up_ +
           rescue_kd_.cwiseProduct(speed_error) + target.calm * rescue_calm_ * lean;
}

}  // namespace elbow
