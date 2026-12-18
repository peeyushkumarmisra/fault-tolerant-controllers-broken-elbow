/**
 * backstepping.hpp
 * What:  Backstepping: angle error picks a speed, speed error picks a torque.
 * Core:  Backstepping::reach, Backstepping::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"

namespace elbow {

class Backstepping : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.backstepping in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    Backstepping(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    std::shared_ptr<const ArmModel> model_;
    Vec4 angle_gain_, speed_gain_;                // 1/s, N m s/rad
    Vec2 rescue_angle_gain_, rescue_speed_gain_;  // same units
    double rescue_calm_;                          // 1/s
};

}  // namespace elbow
