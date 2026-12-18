/**
 * controller.cpp
 * What:  Picks a controller by name, and switches from figure 8 to rescue at the snap.
 * Core:  make_controller, Pilot::command
 * Shell: none
 */
#include "controllers/shared/controller.hpp"

#include <stdexcept>
#include <utility>

#include "controllers/adaptive/adaptive.hpp"
#include "controllers/backstepping/backstepping.hpp"
#include "controllers/computed_torque/computed_torque.hpp"
#include "controllers/h_infinity/h_infinity.hpp"
#include "controllers/lqr/lqr.hpp"
#include "controllers/nn_smc/nn_smc.hpp"
#include "controllers/pid/pid.hpp"
#include "controllers/smc/smc.hpp"

namespace elbow {

std::unique_ptr<Controller> make_controller(const std::string& name,
                                            std::shared_ptr<const ArmModel> model,
                                            const Params& params) {
    if (name == "smc") return std::make_unique<Smc>(std::move(model), params);
    if (name == "pid") return std::make_unique<Pid>(std::move(model), params);
    if (name == "lqr") return std::make_unique<Lqr>(std::move(model), params);
    if (name == "h_infinity") return std::make_unique<HInfinity>(std::move(model), params);
    if (name == "computed_torque")
        return std::make_unique<ComputedTorque>(std::move(model), params);
    if (name == "adaptive") return std::make_unique<Adaptive>(std::move(model), params);
    if (name == "backstepping") return std::make_unique<Backstepping>(std::move(model), params);
    if (name == "nn_smc") return std::make_unique<NnSmc>(std::move(model), params);
    throw std::invalid_argument("no C++ controller is called '" + name + "'");
}

Pilot::Pilot(std::unique_ptr<Controller> controller, RescuePath path)
    : controller_(std::move(controller)), path_(std::move(path)) {
    // CONTRACT
    if (!controller_) {
        throw std::invalid_argument("the pilot needs a controller");
    }
}

Vec4 Pilot::command(const ArmState& state, const Target& target, bool elbow_failed, double dt) {
    Vec4 torque = Vec4::Zero();
    if (!elbow_failed) {
        torque = controller_->reach(state, target, dt);
    } else {
        if (!rescuing_) {
            rescuing_ = true;
            since_snap_ = 0.0;
            path_.start(state);
        }
        torque.head<2>() = controller_->rescue(state, path_.at(since_snap_), dt);
        since_snap_ += dt;
    }
    // NEGATIVE SPACE
    if (!torque.allFinite()) {
        throw std::runtime_error("the controller asked for a torque that is not a number");
    }
    return torque;
}

}  // namespace elbow
