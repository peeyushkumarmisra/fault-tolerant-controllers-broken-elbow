/**
 * lqr.hpp
 * What:  LQR: the best straight-line feedback around one pose, for the costs in params.yaml.
 * Core:  Lqr::reach, Lqr::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/lqr/planned_pull.hpp"
#include "controllers/shared/controller.hpp"

namespace elbow {

class Lqr : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.lqr in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    Lqr(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller. The first rescue call plans
    // the pull, so it takes a few control steps. LQR finds its own way out and ignores target
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    /** Purpose: the pull after a plan, or without one. Input: elapsed, s since the snap.
        Output: N m. O(1). Hazards: elapsed must not go back within one rescue. */
    Vec2 swing_up(const ArmState& state, double elapsed);

    std::shared_ptr<const ArmModel> model_;
    Vec4 hold_;                         // N m, carries the weight at the pose
    Eigen::Matrix<double, 4, 8> gain_;  // feedback on (angles, speeds)
    Vec4 rescue_pose_;                  // rad, shoulder up and dead link hanging
    Vec2 rescue_hold_;                  // N m
    Eigen::Matrix<double, 2, 8> rescue_gain_;
    PlannedPull pull_;
    RescuePath spare_, settle_;                    // without a plan; after the plan
    double since_snap_ = 0.0, swing_start_ = 0.0;  // s
    double base_ = 0.0;                            // rad, at the snap
    bool swinging_ = false;
};

}  // namespace elbow
