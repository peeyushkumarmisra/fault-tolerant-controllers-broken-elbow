/**
 * rescue_path.hpp
 * What:  The way out after the snap: a smooth pull of the shoulder, as in the report.
 *        Raising the shoulder slides the dead link back along its own line, the only space we
 *        know is empty, because the link itself was just there.
 * Core:  RescuePath::at
 * Shell: none
 */
#pragma once

#include <string>

#include "controllers/shared/params.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

class RescuePath {
  public:
    /**
     * Purpose:    Reads the shape of the pull from params.yaml.
     * Input:      params. place, where its four numbers are; a controller can have its own.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::out_of_range if a number is missing.
     */
    explicit RescuePath(const Params& params, const std::string& place = "tunable.rescue_path");

    /**
     * Purpose:    Fixes the start of the pull at the moment of the snap.
     * Input:      state at the snap, rad and rad/s.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    Call it once per snap. The base is told to stay where it is.
     */
    void start(const ArmState& state);

    /**
     * Purpose:    Where base and shoulder should be, some time after the snap.
     * Input:      elapsed, s since the snap.
     * Output:     RescueTarget. It starts at the real angle and speed, so there is no jump.
     * Complexity: O(1).
     * Hazards:    Meaningless before start().
     */
    RescueTarget at(double elapsed) const;

    /** Purpose: where the shoulder ends up. Output: rad. Complexity: O(1). Hazards: none. */
    double target_shoulder() const { return target_shoulder_; }

  private:
    double target_shoulder_;  // rad
    double pull_speed_;       // rad/s
    double calm_after_;       // s
    double calm_ramp_;        // s
    Vec2 start_q_ = Vec2::Zero();
    double start_speed_ = 0.0;  // rad/s, shoulder
};

}  // namespace elbow
