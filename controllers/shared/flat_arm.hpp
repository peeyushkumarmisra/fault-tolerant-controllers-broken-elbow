/**
 * flat_arm.hpp
 * What:  The arm with the base still and a dead elbow, reduced to a flat two-link arm. Planners
 *        use it, because it is hundreds of times faster than the full model.
 * Core:  every function
 * Shell: none
 */
#pragma once

#include "controllers/shared/arm_model.hpp"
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

    /** Purpose: speeding up under a shoulder torque, N m. Output: (2,) rad/s^2, shoulder and
        elbow. O(1). Hazards: none. */
    Vec2 accelerate(const State& now, double torque) const;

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

}  // namespace elbow
