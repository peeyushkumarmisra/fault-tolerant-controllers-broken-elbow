/**
 * nn_smc.hpp
 * What:  SMC plus a small network that learns online what the equations miss.
 * Core:  NnSmc::reach, NnSmc::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"

namespace elbow {

class NnSmc : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.nn_smc in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    NnSmc(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

    /**
     * Purpose:    The network's share of the torque, for the logs and the tests.
     * Input:      state, rad and rad/s.
     * Output:     (4,) N m.
     * Complexity: O(neurons).
     * Hazards:    Zero until it has learned something.
     */
    Vec4 network_torque(const ArmState& state) const;

  private:
    std::shared_ptr<const ArmModel> model_;
    Eigen::VectorXd feel(const ArmState& state) const;

    Vec4 slope_, switch_;                // 1/s, rad/s^2
    double boundary_;                    // rad/s
    Vec2 rescue_slope_, rescue_switch_;  // 1/s, rad/s^2
    double rescue_boundary_, rescue_calm_;
    double learning_rate_, forget_rate_;
    Eigen::MatrixXd senses_;   // (neurons, 8), fixed random wiring
    Eigen::VectorXd offsets_;  // (neurons,)
    Eigen::MatrixXd lessons_;  // (neurons, 4), what it learns, N m
};

}  // namespace elbow
