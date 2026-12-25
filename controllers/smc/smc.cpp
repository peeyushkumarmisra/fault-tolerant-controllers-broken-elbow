/**
 * smc.cpp
 * What:  Sliding mode control, the report's controller, now with four joints.
 * Core:  Smc::reach, Smc::rescue
 * Shell: none
 */
#include "controllers/smc/smc.hpp"

#include <utility>

namespace elbow {

Smc::Smc(std::shared_ptr<const ArmModel> model, const Params& params)
    : model_(std::move(model)),
      slope_(params.list("tunable.smc.surface_slope", 4)),
      switch_(params.list("tunable.smc.switch_gain", 4)),
      boundary_(params.number("tunable.smc.boundary")),
      rescue_slope_(params.list("tunable.smc.rescue_surface_slope", 2)),
      rescue_switch_(params.list("tunable.smc.rescue_switch_gain", 2)),
      rescue_boundary_(params.number("tunable.smc.rescue_boundary")),
      rescue_calm_(params.number("tunable.smc.rescue_calm")),
      whip_(*model_, params),
      pull_(params, "tunable.smc.pull"),
      settle_(params, "tunable.smc.settle") {}

Vec4 Smc::reach(const ArmState& state, const Target& target, double /*dt*/) {
    const Vec4 error = angle_error(target.q, state.q);
    const Vec4 speed_error = target.dq - state.dq;
    // sliding surface: on it, errors fade by themselves
    const Vec4 surface = speed_error + slope_.cwiseProduct(error);
    const Vec4 smooth_sign = (surface / boundary_).array().tanh();
    const Vec4 accel =
        target.ddq + slope_.cwiseProduct(speed_error) + switch_.cwiseProduct(smooth_sign);
    return model_->inertia(state.q) * accel + model_->bias(state.q, state.dq);
}

RescueTarget Smc::way_out(const ArmState& state, double elapsed) {
    if (elapsed <= 0.0) {
        whip_.plan(state);
        base_ = state.q(kBase);
        pulling_ = false;
    }
    if (elapsed < whip_.length()) {
        const Whip::Moment now = whip_.at(elapsed);
        RescueTarget out;
        out.q << base_, now.angle;
        out.dq << 0.0, now.speed;
        out.ddq << 0.0, now.accel;
        return out;
    }
    // no whip fits: pull smoothly. After a whip: settle
    RescuePath& path = whip_.length() > 0.0 ? settle_ : pull_;
    if (!pulling_) {
        pulling_ = true;
        pull_start_ = elapsed;
        path.start(state);
    }
    return path.at(elapsed - pull_start_);
}

Vec2 Smc::rescue(const ArmState& state, const RescueTarget& /*target*/, double dt) {
    const RescueTarget target = way_out(state, since_snap_);
    since_snap_ += dt;
    const Mat4 inertia = model_->inertia(state.q);
    const Vec2 error = angle_error(target.q, state.q.head<2>());
    const Vec2 speed_error = target.dq - state.dq.head<2>();
    // the report's trick: the dead link's speed goes into the surface, so the shoulder calms it
    const Vec2 surface = speed_error + rescue_slope_.cwiseProduct(error) +
                         target.calm * rescue_calm_ * calming_push(inertia, state.dq.tail<2>());
    const Vec2 smooth_sign = (surface / rescue_boundary_).array().tanh();
    const Vec2 accel = target.ddq + rescue_slope_.cwiseProduct(speed_error) +
                       rescue_switch_.cwiseProduct(smooth_sign);
    return loose_elbow_torque(inertia, model_->bias(state.q, state.dq), accel);
}

}  // namespace elbow
