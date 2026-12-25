/**
 * whip.hpp
 * What:  Plans SMC's pull at the moment of the snap. It tries many shoulder torques on a flat
 *        two-link arm and keeps the one whose hand stays closest to link 2's old line.
 * Core:  FlatArm, Whip::plan
 * Shell: none
 */
#pragma once

#include <vector>

#include "controllers/shared/arm_model.hpp"
#include "controllers/shared/params.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

/** Shoulder and dead elbow only: the base holds still and link 2 has no sideways swing. */
struct FlatArm {
    /** Angles rad and speeds rad/s of the shoulder and the elbow. */
    struct State {
        double shoulder, elbow, shoulder_speed, elbow_speed;
    };

    /**
     * Purpose:    Reads the flat arm's few constants off the full model, so there is one arm.
     * Input:      model, the full arm. link1_length and link2_length in m.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    Exact only while the base and the sideways elbow joint stand still.
     */
    FlatArm(const ArmModel& model, double link1_length, double link2_length);

    /**
     * Purpose:    One small step under a shoulder torque, hundreds of times faster than Pinocchio.
     * Input:      now, changed in place. torque N m. dt s.
     * Output:     Shoulder acceleration, rad/s^2.
     * Complexity: O(1).
     * Hazards:    Steps longer than a few milliseconds lose accuracy.
     */
    double step(State& now, double torque, double dt) const;

    /** Purpose: the hand, from the shoulder. Output: (2,) m, out and up. O(1). Hazards: none. */
    Vec2 hand(const State& now) const;

    double link1, link2;                     // m
    double shoulder_inertia, elbow_inertia;  // kg m^2, shoulder's without the coupling
    double coupling;                         // kg m^2
    Vec2 shoulder_weight, elbow_weight;      // N m, at cos and sin of the link's angle
};

class Whip {
  public:
    /** Where the shoulder should be at one moment of the whip: rad, rad/s, rad/s^2. */
    struct Moment {
        double angle, speed, accel;
    };

    /**
     * Purpose:    Reads the search settings from tunable.smc.whip in params.yaml.
     * Input:      model, params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a setting is missing.
     */
    Whip(const ArmModel& model, const Params& params);

    /**
     * Purpose:    Finds the shoulder motion that pulls the hand back along link 2's old line.
     * Input:      state at the snap, rad and rad/s.
     * Output:     True if the hand gets back by the full length of link 2 in the time allowed.
     *             If not, the plan is empty and the caller needs another way out.
     * Complexity: O(rounds x tries x steps); about 15 to 30 ms.
     * Hazards:    Slower than one control step, so a real-time loop misses some steps, once.
     *             Random tries, but from a fixed seed: the same snap gives the same plan.
     */
    bool plan(const ArmState& state);

    /** Purpose: length of the plan. Output: s, 0 if there is none. O(1). Hazards: none. */
    double length() const { return step_ * static_cast<double>(moments_.size()); }

    /** Purpose: the plan's own guess of the worst stray. Output: m. O(1). Hazards: no plan, 0. */
    double stray() const { return stray_; }

    /**
     * Purpose:    The planned shoulder motion, some time after the snap.
     * Input:      elapsed, s since the snap, from 0 up to length().
     * Output:     Moment.
     * Complexity: O(1).
     * Hazards:    std::logic_error if there is no plan.
     */
    Moment at(double elapsed) const;

  private:
    /** How one try went. */
    struct Try {
        double cost;    // m, the worst stray plus penalties
        bool finished;  // the hand slid back the full length of link 2
    };

    double torque_at(const Eigen::VectorXd& knots, double elapsed) const;
    Try fly(FlatArm::State now, const Eigen::VectorXd& knots, std::vector<Moment>* moments) const;

    FlatArm arm_;
    double limit_;    // N m
    double highest_;  // rad
    int knots_, rounds_, tries_, kept_;
    double knot_gap_, step_;             // s
    double first_spread_, last_spread_;  // N m
    double unfinished_cost_, too_high_cost_;
    std::vector<Moment> moments_;
    double stray_ = 0.0;  // m
};

}  // namespace elbow
