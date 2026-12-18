/**
 * lqr.hpp
 * What:  LQR: the best straight-line feedback around one pose, for the costs in params.yaml.
 * Core:  Lqr::reach, Lqr::rescue
 * Shell: none
 */
#pragma once

#include <memory>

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

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

  private:
    std::shared_ptr<const ArmModel> model_;
    Vec4 hold_;                         // N m, carries the weight at the pose
    Eigen::Matrix<double, 4, 8> gain_;  // feedback on (angles, speeds)
    Vec4 rescue_pose_;                  // rad, shoulder up and dead link hanging
    Vec2 rescue_hold_;                  // N m
    Eigen::Matrix<double, 2, 8> rescue_gain_;
};

}  // namespace elbow
