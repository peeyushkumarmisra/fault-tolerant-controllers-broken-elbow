/**
 * gate.hpp
 * What:  The gate between controller and motors. The same rules for everyone, so nobody cheats.
 * Core:  apply_gate, report_push
 * Shell: none
 */
#pragma once

#include "controllers/shared/params.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

/**
 * Purpose:    Limits every motor, and switches both elbow motors off once the elbow is dead.
 * Input:      asked (4,) N m, from the controller. limit N m. elbow_failed.
 * Output:     (4,) N m that the motors really give.
 * Complexity: O(1).
 * Hazards:    std::invalid_argument if asked is NaN: a bad torque must never reach the arm.
 */
Vec4 apply_gate(const Vec4& asked, double limit, bool elbow_failed);

/** The report's outside pushes: a slow wave on two joints plus a fast shake. */
struct Push {
    Vec2 slow_size;     // N m, shoulder and elbow
    Vec2 slow_speed;    // rad/s
    double fast_size;   // N m
    double fast_speed;  // rad/s

    /**
     * Purpose:    Reads the pushes from params.yaml.
     * Input:      params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a number is missing.
     */
    explicit Push(const Params& params);
};

/**
 * Purpose:    Outside push at one moment, for the "disturbed" scenario.
 * Input:      push, its sizes and speeds. time s.
 * Output:     (4,) N m, on the shoulder and elbow_pitch only, as in the report.
 * Complexity: O(1).
 * Hazards:    The fast shake needs a step well under its period, or it looks slow.
 */
Vec4 report_push(const Push& push, double time);

}  // namespace elbow
