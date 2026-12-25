/**
 * smc.hpp
 * What:  Sliding mode control, the report's controller, now with four joints.
 * Core:  Smc::reach, Smc::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"
#include "controllers/smc/whip.hpp"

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

    // what they do, their units and their hazards: see Controller. The first rescue call plans
    // the whip, so it takes 15 to 30 ms. SMC finds its own way out and ignores target
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    /** Purpose: the whip, then the pull. Input: elapsed, s since the snap. Output: where to be.
        O(1), but plans at the snap. Hazards: elapsed must not go back within one rescue. */
    RescueTarget way_out(const ArmState& state, double elapsed);

    std::shared_ptr<const ArmModel> model_;
    Vec4 slope_, switch_;                // 1/s, rad/s^2
    double boundary_;                    // rad/s
    Vec2 rescue_slope_, rescue_switch_;  // 1/s, rad/s^2
    double rescue_boundary_, rescue_calm_;
    Whip whip_;
    RescuePath pull_, settle_;
    double since_snap_ = 0.0, pull_start_ = 0.0;  // s
    double base_ = 0.0;                           // rad, at the snap
    bool pulling_ = false;
};

}  // namespace elbow
