/**
 * pid.hpp
 * What:  One PID per joint. It knows nothing about the arm, so it is the baseline.
 * Core:  Pid::reach, Pid::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"

namespace elbow {

class Pid : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.pid in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    Pid(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    std::shared_ptr<const ArmModel> model_;
    Vec4 kp_, ki_, kd_;                       // N m/rad, N m/(rad s), N m s/rad
    Vec2 rescue_kp_, rescue_ki_, rescue_kd_;  // same units
    double limit_, rescue_calm_;              // N m, N m s/rad
    Vec4 built_up_ = Vec4::Zero();            // N m, reach
    Vec2 rescue_built_up_ = Vec2::Zero();     // N m, rescue
};

}  // namespace elbow
