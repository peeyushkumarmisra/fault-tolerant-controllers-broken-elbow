/**
 * smc.hpp
 * What:  Sliding mode control, the report's controller, now with four joints.
 * Core:  Smc::reach, Smc::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"

namespace elbow {

class Smc : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.smc in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    Smc(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    std::shared_ptr<const ArmModel> model_;
    Vec4 slope_, switch_;                // 1/s, rad/s^2
    double boundary_;                    // rad/s
    Vec2 rescue_slope_, rescue_switch_;  // 1/s, rad/s^2
    double rescue_boundary_, rescue_calm_;
};

}  // namespace elbow
