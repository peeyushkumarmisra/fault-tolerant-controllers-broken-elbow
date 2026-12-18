/**
 * nn_smc.cpp
 * What:  SMC plus a small network that learns online what the equations miss.
 * Core:  NnSmc::reach, NnSmc::rescue
 * Shell: none
 */
#include "controllers/nn_smc/nn_smc.hpp"

#include <random>
#include <utility>

namespace elbow {

namespace {
constexpr int kInputs = 8;
}

NnSmc::NnSmc(std::shared_ptr<const ArmModel> model, const Params& params)
    : model_(std::move(model)),
      slope_(params.list("tunable.nn_smc.surface_slope", 4)),
      switch_(params.list("tunable.nn_smc.switch_gain", 4)),
      boundary_(params.number("tunable.nn_smc.boundary")),
      rescue_slope_(params.list("tunable.nn_smc.rescue_surface_slope", 2)),
      rescue_switch_(params.list("tunable.nn_smc.rescue_switch_gain", 2)),
      rescue_boundary_(params.number("tunable.nn_smc.rescue_boundary")),
      rescue_calm_(params.number("tunable.nn_smc.rescue_calm")),
      learning_rate_(params.number("tunable.nn_smc.learning_rate")),
      forget_rate_(params.number("tunable.nn_smc.forget_rate")) {
    const int neurons = static_cast<int>(params.number("tunable.nn_smc.neurons"));
    // the same seed gives the same wiring, so every run can be repeated
    std::mt19937 random(static_cast<unsigned>(params.number("fixed.seeds.nn_smc")));
    std::normal_distribution<double> bell(0.0, 1.0);
    senses_ = Eigen::MatrixXd::NullaryExpr(neurons, kInputs, [&] { return bell(random); });
    offsets_ = Eigen::VectorXd::NullaryExpr(neurons, [&] { return bell(random); });
    lessons_ = Eigen::MatrixXd::Zero(neurons, 4);
}

Eigen::VectorXd NnSmc::feel(const ArmState& state) const {
    Eigen::Matrix<double, kInputs, 1> input;
    input << state.q, state.dq;
    return (senses_ * input + offsets_).array().tanh();
}

Vec4 NnSmc::network_torque(const ArmState& state) const {
    return lessons_.transpose() * feel(state);
}

Vec4 NnSmc::reach(const ArmState& state, const Target& target, double dt) {
    const Vec4 speed_error = target.dq - state.dq;
    const Vec4 surface = speed_error + slope_.cwiseProduct(angle_error(target.q, state.q));
    const Eigen::VectorXd feeling = feel(state);
    const Vec4 learned = lessons_.transpose() * feeling;
    // learn from what is left over, and slowly forget, so the lessons can't run away
    lessons_ += dt * (learning_rate_ * feeling * surface.transpose() - forget_rate_ * lessons_);

    const Vec4 smooth_sign = (surface / boundary_).array().tanh();
    const Vec4 accel =
        target.ddq + slope_.cwiseProduct(speed_error) + switch_.cwiseProduct(smooth_sign);
    return model_->inertia(state.q) * accel + model_->bias(state.q, state.dq) + learned;
}

Vec2 NnSmc::rescue(const ArmState& state, const RescueTarget& target, double dt) {
    const Mat4 inertia = model_->inertia(state.q);
    const Vec2 speed_error = target.dq - state.dq.head<2>();
    const Vec2 surface = speed_error +
                         rescue_slope_.cwiseProduct(angle_error(target.q, state.q.head<2>())) +
                         target.calm * rescue_calm_ * calming_push(inertia, state.dq.tail<2>());
    const Eigen::VectorXd feeling = feel(state);
    const Vec2 learned = lessons_.leftCols<2>().transpose() * feeling;
    lessons_.leftCols<2>() += dt * (learning_rate_ * feeling * surface.transpose() -
                                    forget_rate_ * lessons_.leftCols<2>());

    const Vec2 smooth_sign = (surface / rescue_boundary_).array().tanh();
    const Vec2 accel = target.ddq + rescue_slope_.cwiseProduct(speed_error) +
                       rescue_switch_.cwiseProduct(smooth_sign);
    return loose_elbow_torque(inertia, model_->bias(state.q, state.dq), accel) + learned;
}

}  // namespace elbow
