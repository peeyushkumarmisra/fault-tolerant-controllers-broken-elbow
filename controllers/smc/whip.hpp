/**
 * whip.hpp
 * What:  Plans SMC's pull at the moment of the snap. It tries many shoulder torques on a flat
 *        two-link arm and keeps the one whose hand stays closest to link 2's old line.
 * Core:  Whip::plan
 * Shell: none
 */
#pragma once

#include <vector>

#include "controllers/shared/flat_arm.hpp"
#include "controllers/shared/params.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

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
