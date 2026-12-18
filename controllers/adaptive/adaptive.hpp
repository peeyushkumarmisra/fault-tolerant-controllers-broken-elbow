/**
 * adaptive.hpp
 * What:  Adaptive control: learns extra weight at the elbow and the hand while it runs.
 * Core:  Adaptive::reach, Adaptive::rescue
 * Shell: none
 */
#pragma once

#include <memory>

#include "controllers/shared/controller.hpp"

namespace elbow {

class Adaptive : public Controller {
  public:
    /**
     * Purpose:    Reads this controller's gains from tunable.adaptive in params.yaml.
     * Input:      model, the arm's equations. params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a gain is missing.
     */
    Adaptive(std::shared_ptr<const ArmModel> model, const Params& params);

    // what they do, their units and their hazards: see Controller
    Vec4 reach(const ArmState& state, const Target& target, double dt) override;
    Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) override;

    /**
     * Purpose:    Shows what it has learned, for the logs and the tests.
     * Input:      None.
     * Output:     (2,) kg of extra weight at the elbow and at the hand.
     * Complexity: O(1).
     * Hazards:    Only right if the arm moves enough to feel the weight.
     */
    Vec2 learned_mass() const { return learned_; }

  private:
    std::shared_ptr<const ArmModel> model_;
    using Lesson = Eigen::Matrix<double, 4, 2>;  // torque caused by 1 kg at elbow and hand

    void learn(const Vec2& signal, double dt);

    Vec4 slope_, speed_gain_;                // 1/s, N m s/rad
    Vec2 rescue_slope_, rescue_speed_gain_;  // same units
    double learning_rate_, mass_min_, mass_max_, rescue_calm_, gravity_;
    Vec2 learned_ = Vec2::Zero();  // kg, elbow and hand
};

}  // namespace elbow
