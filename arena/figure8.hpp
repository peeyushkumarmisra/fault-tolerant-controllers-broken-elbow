/**
 * figure8.hpp
 * What:  The job every arm does: reach to the edge of the shared middle, then draw upright 8s.
 * Core:  Figure8::at, Figure8::pose, Figure8::snap_time, solve_elbow_up
 * Shell: none
 */
#pragma once

#include <string>

#include "controllers/shared/params.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

/**
 * Purpose:    Joint angles that put the hand at a point, elbow up, moving in one flat plane.
 * Input:      forward, up, m from the shoulder. link1, link2, m.
 * Output:     (shoulder, elbow_pitch) rad.
 * Complexity: O(1).
 * Hazards:    std::domain_error if the point is out of reach.
 */
Vec2 solve_elbow_up(double forward, double up, double link1, double link2);

class Figure8 {
  public:
    /**
     * Purpose:    Reads the size and speed of the 8.
     * Input:      params.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::domain_error if the 8 does not fit the arm's reach.
     */
    explicit Figure8(const Params& params);

    /**
     * Purpose:    Where every joint should be at a given time.
     * Input:      time, s since the start.
     * Output:     Target, rad, rad/s, rad/s^2. Base and elbow_side stay at 0.
     * Complexity: O(1).
     * Hazards:    The 8 stands upright because all motion stays in the arm's own plane.
     */
    Target at(double time) const;

    /**
     * Purpose:    The resting pose at one spot of the 8, e.g. for the LQR working point.
     * Input:      turn, share of a loop: 0 edge, 0.25 crossing, 0.5 centre.
     * Output:     (4,) rad.
     * Complexity: O(1).
     * Hazards:    None.
     */
    Vec4 pose(double turn) const;

    /**
     * Purpose:    When the elbow dies. Every controller gets the same moment.
     * Input:      spot: "edge", "crossing" or "centre".
     * Output:     s since the start.
     * Complexity: O(1).
     * Hazards:    std::invalid_argument for any other word.
     */
    double snap_time(const std::string& spot) const;

  private:
    Target draw(double turn, double turn_speed, double turn_accel) const;

    double link1_, link2_;           // m
    double centre_, half_length_;    // m, along the floor
    double height_, half_height_;    // m, upwards
    double loop_speed_;              // rad/s
    double reach_time_, ramp_time_;  // s
    Vec2 folded_, edge_;             // rad, shoulder and elbow_pitch
    double loops_, edge_turn_, crossing_turn_, centre_turn_;
};

}  // namespace elbow
