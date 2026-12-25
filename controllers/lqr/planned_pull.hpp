/**
 * planned_pull.hpp
 * What:  LQR's own way out. At the snap it repeats LQR along the motion (iterative LQR): straighten
 *        the arm's equations around the last motion, solve LQR for a better one, fly it on a flat
 *        two-link arm, and again. A last LQR pass gives the gains that hold the arm on the plan.
 * Core:  PlannedPull::plan
 * Shell: none
 */
#pragma once

#include <string>
#include <vector>

#include "controllers/shared/flat_arm.hpp"
#include "controllers/shared/params.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

class PlannedPull {
  public:
    /** One moment of the plan. States are (shoulder, elbow) angles rad, then speeds rad/s. */
    struct Moment {
        Vec4 state = Vec4::Zero();
        double torque = 0.0;       // N m, shoulder
        Vec4 gain = Vec4::Zero();  // N m per rad and per rad/s, on state errors
    };

    /**
     * Purpose:    Reads the planner's settings from tunable.lqr.pull in params.yaml.
     * Input:      model, params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a setting is missing.
     */
    PlannedPull(const ArmModel& model, const Params& params);

    /**
     * Purpose:    Finds the shoulder motion that pulls the hand back along link 2's old line.
     * Input:      state at the snap, rad and rad/s.
     * Output:     True if the hand gets back by the full length of link 2.
     *             If not, the plan is empty and the caller needs another way out.
     * Complexity: O(guesses x powers x repeats x steps).
     * Hazards:    Slower than one control step, so a real-time loop misses some steps, once.
     */
    bool plan(const ArmState& state);

    /** Purpose: length of the plan. Output: s, 0 if there is none. O(1). Hazards: none. */
    double length() const { return step_ * static_cast<double>(moments_.size()); }

    /** Purpose: the plan's own guess of the worst stray. Output: m. O(1). Hazards: no plan, 0. */
    double stray() const { return stray_; }

    /**
     * Purpose:    The plan, some time after the snap.
     * Input:      elapsed, s since the snap, from 0 up to length().
     * Output:     Moment.
     * Complexity: O(1).
     * Hazards:    std::logic_error if there is no plan.
     */
    Moment at(double elapsed) const;

  private:
    // the time step is a fifth state, so LQR also chooses how long the pull takes
    using Vec5 = Eigen::Matrix<double, 5, 1>;
    using Row5 = Eigen::Matrix<double, 1, 5>;
    using Mat5 = Eigen::Matrix<double, 5, 5>;

    /** A first motion to improve. */
    struct Guess {
        double length;            // s
        Eigen::VectorXd torques;  // shares of the limit, evenly spread, straight lines between
        Eigen::VectorXd powers;   // one round of LQR each, see Aim
        int steps;                // time steps in the plan
        int repeats;              // most LQR passes per round
        double stray;             // m, about what it will reach
        double end_cost, torque_cost;
    };
    /** What counts while LQR repeats: high powers make it care about the worst moment only. */
    struct Aim {
        double power;
        double stray;  // m, strays below this hardly count
        double end_cost, torque_cost;
        int repeats;
    };
    /** One flight on the flat arm: states has one more entry than torques. */
    struct Flight {
        std::vector<Vec5> states;
        std::vector<double> torques;
        double cost = 0.0;
    };
    /** One step of the motion as a straight line: next = a now + b torque. */
    struct Line {
        Mat5 a;
        Vec5 b;
    };
    /** Where the hand is against link 2's old line, and how the arm's motion moves it. */
    struct Offset {
        double away, slid;  // m, across the line and back along it
        Vec5 away_slope, slid_slope;
    };

    Vec5 step(const Vec5& now, double torque) const;
    Line straighten(const Vec5& now, double torque) const;
    Offset offset(const Vec5& now) const;
    double worst_away(const Flight& flight) const;
    double cost(const Flight& flight, const Aim& aim) const;
    Flight first_flight(const Vec4& start, const Guess& guess) const;
    void improve(Flight& flight, const Aim& aim) const;
    void follow(const Flight& flight);

    FlatArm arm_;
    double limit_;  // N m
    double dip_;    // rad, how far the shoulder may go below the snap
    double dip_cost_;
    double highest_;  // rad, shoulder
    std::vector<Guess> guesses_;
    double overshoot_;
    double away_gain_cost_, slid_gain_cost_, speed_gain_cost_, torque_gain_cost_;

    Vec2 old_hand_ = Vec2::Zero(), along_ = Vec2::Zero();  // m; unit vector back along link 2
    double lowest_ = 0.0;  // rad, shoulder; costs extra below it, and twice the dip is refused
    std::vector<Moment> moments_;
    double step_ = 0.0;   // s
    double stray_ = 0.0;  // m
};

}  // namespace elbow
