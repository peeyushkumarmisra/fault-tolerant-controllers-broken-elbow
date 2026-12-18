/**
 * computed_torque.cpp
 * What:  Computed torque: cancels the arm's own forces, then steers like a spring and brake.
 * Core:  ComputedTorque::reach, ComputedTorque::rescue
 * Shell: none
 */
#include "controllers/computed_torque/computed_torque.hpp"

#include <utility>

namespace elbow {

ComputedTorque::ComputedTorque(std::shared_ptr<const ArmModel> model, const Params& params)
    : model_(std::move(model)),
      kp_(params.list("tunable.computed_torque.kp", 4)),
      kd_(params.list("tunable.computed_torque.kd", 4)),
      rescue_kp_(params.list("tunable.computed_torque.rescue_kp", 2)),
      rescue_kd_(params.list("tunable.computed_torque.rescue_kd", 2)),
      rescue_calm_(params.number("tunable.computed_torque.rescue_calm")) {}

Vec4 ComputedTorque::reach(const ArmState& state, const Target& target, double /*dt*/) {
    const Vec4 accel = target.ddq + kp_.cwiseProduct(angle_error(target.q, state.q)) +
                       kd_.cwiseProduct(target.dq - state.dq);
    return model_->inertia(state.q) * accel + model_->bias(state.q, state.dq);
}

Vec2 ComputedTorque::rescue(const ArmState& state, const RescueTarget& target, double /*dt*/) {
    const Mat4 inertia = model_->inertia(state.q);
    const Vec2 accel = target.ddq +
                       rescue_kp_.cwiseProduct(angle_error(target.q, state.q.head<2>())) +
                       rescue_kd_.cwiseProduct(target.dq - state.dq.head<2>()) +
                       target.calm * rescue_calm_ * calming_push(inertia, state.dq.tail<2>());
    return loose_elbow_torque(inertia, model_->bias(state.q, state.dq), accel);
}

}  // namespace elbow
