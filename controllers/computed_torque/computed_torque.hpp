/**
 * computed_torque.hpp
 * What:  Computed torque: cancels the arm's own forces, then steers like a spring and brake.
 * Core:  ComputedTorque::reach, ComputedTorque::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"

namespace elbow {

class ComputedTorque : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.computed_torque in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    ComputedTorque(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    std::shared_ptr<const ArmModel> model_;
    Vec4 kp_, kd_;                // 1/s^2, 1/s
    Vec2 rescue_kp_, rescue_kd_;  // 1/s^2, 1/s
    double rescue_calm_;          // 1/s
};

}  // namespace elbow
