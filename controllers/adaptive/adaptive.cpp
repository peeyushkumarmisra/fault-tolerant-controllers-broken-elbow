/**
 * adaptive.cpp
 * What:  Adaptive control: learns extra weight at the elbow and the hand while it runs.
 * Core:  Adaptive::reach, Adaptive::rescue
 * Shell: none
 */
#include "controllers/adaptive/adaptive.hpp"

#include <utility>

namespace elbow {

namespace {

// torque that 1 kg at this point causes, for a wanted joint acceleration
Vec4 torque_per_kg(const Point& point, const Vec4& accel, double gravity) {
    const Vec3 felt = point.jacobian * accel + point.drift + Vec3(0.0, 0.0, gravity);
    return point.jacobian.transpose() * felt;
}

}  // namespace

Adaptive::Adaptive(std::shared_ptr<const ArmModel> model, const Params& params)
    : model_(std::move(model)),
      slope_(params.list("tunable.adaptive.surface_slope", 4)),
      speed_gain_(params.list("tunable.adaptive.speed_gain", 4)),
      rescue_slope_(params.list("tunable.adaptive.rescue_surface_slope", 2)),
      rescue_speed_gain_(params.list("tunable.adaptive.rescue_speed_gain", 2)),
      learning_rate_(params.number("tunable.adaptive.learning_rate")),
      mass_min_(params.number("tunable.adaptive.learned_mass_min_kg")),
      mass_max_(params.number("tunable.adaptive.learned_mass_max_kg")),
      rescue_calm_(params.number("tunable.adaptive.rescue_calm")),
      gravity_(params.number("fixed.arm.gravity_m_s2")) {}

void Adaptive::learn(const Vec2& signal, double dt) {
    learned_ = (learned_ + learning_rate_ * signal * dt).cwiseMax(mass_min_).cwiseMin(mass_max_);
}

Vec4 Adaptive::reach(const ArmState& state, const Target& target, double dt) {
    const Vec4 wanted_speed = target.dq + slope_.cwiseProduct(angle_error(target.q, state.q));
    const Vec4 wanted_accel = target.ddq + slope_.cwiseProduct(target.dq - state.dq);
    const Vec4 surface = wanted_speed - state.dq;

    Lesson lesson;
    lesson.col(0) = torque_per_kg(model_->elbow(state.q, state.dq), wanted_accel, gravity_);
    lesson.col(1) = torque_per_kg(model_->hand(state.q, state.dq), wanted_accel, gravity_);
    learn(lesson.transpose() * surface, dt);

    const Vec4 weight = model_->bias(state.q, Vec4::Zero());
    return model_->inertia(state.q) * wanted_accel +
           model_->coriolis(state.q, state.dq) * wanted_speed + weight + lesson * learned_ +
           speed_gain_.cwiseProduct(surface);
}

Vec2 Adaptive::rescue(const ArmState& state, const RescueTarget& target, double dt) {
    const Point elbow = model_->elbow(state.q, state.dq);
    const Point hand = model_->hand(state.q, state.dq);
    // the arm's equations, corrected by the weight it has learned so far
    const Mat4 inertia = model_->inertia(state.q) +
                         learned_(0) * elbow.jacobian.transpose() * elbow.jacobian +
                         learned_(1) * hand.jacobian.transpose() * hand.jacobian;
    const Vec4 bias = model_->bias(state.q, state.dq) +
                      learned_(0) * torque_per_kg(elbow, Vec4::Zero(), gravity_) +
                      learned_(1) * torque_per_kg(hand, Vec4::Zero(), gravity_);

    const Vec2 speed_error = target.dq - state.dq.head<2>();
    const Vec2 surface =
        speed_error + rescue_slope_.cwiseProduct(angle_error(target.q, state.q.head<2>()));
    const Vec2 accel = target.ddq + rescue_slope_.cwiseProduct(speed_error) +
                       target.calm * rescue_calm_ * calming_push(inertia, state.dq.tail<2>());

    // it keeps learning, but only from the two joints it still controls
    Vec4 planned = Vec4::Zero();
    planned.head<2>() = accel;
    Lesson lesson;
    lesson.col(0) = torque_per_kg(elbow, planned, gravity_);
    lesson.col(1) = torque_per_kg(hand, planned, gravity_);
    learn(lesson.topRows<2>().transpose() * surface, dt);

    return loose_elbow_torque(inertia, bias, accel) + rescue_speed_gain_.cwiseProduct(surface);
}

}  // namespace elbow
