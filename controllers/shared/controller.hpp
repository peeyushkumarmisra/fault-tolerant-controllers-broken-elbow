/**
 * controller.hpp
 * What:  The common shape of every C++ controller: what goes in, what comes out.
 * Core:  angle_error, make_controller, Pilot::command
 * Shell: none
 */
#pragma once

#include <Eigen/Dense>
#include <memory>
#include <string>

#include "controllers/shared/arm_model.hpp"
#include "controllers/shared/params.hpp"
#include "controllers/shared/rescue_path.hpp"
#include "controllers/shared/types.hpp"

namespace elbow {

/** One controller. Each of the eight C++ folders has one class that fills this in. */
class Controller {
  public:
    virtual ~Controller() = default;

    /**
     * Purpose:    Torque while everything works: follow the figure 8 with all four joints.
     * Input:      state, measured angles rad and speeds rad/s. target, where to be.
     *             dt, seconds since the last call.
     * Output:     Torque for all four joints, N m, before the gate limits it.
     * Complexity: O(1) time and memory.
     * Hazards:    Controllers with memory (PID, adaptive, network) must be called once per step.
     */
    virtual Vec4 reach(const ArmState& state, const Target& target, double dt) = 0;

    /**
     * Purpose:    Torque after the snap: save the dead link with the base and shoulder only.
     * Input:      state as above. target, the way out. dt, seconds since the last call.
     * Output:     Torque for base and shoulder, N m, before the gate limits it.
     * Complexity: O(1) time and memory.
     * Hazards:    Never returns elbow torque: those motors are dead.
     */
    virtual Vec2 rescue(const ArmState& state, const RescueTarget& target, double dt) = 0;
};

/**
 * Purpose:    Builds the controller that the user picked by name.
 * Input:      name such as "lqr". model and params, shared by all controllers.
 * Output:     The ready controller.
 * Complexity: O(1); LQR and H-infinity solve their equations here, once.
 * Hazards:    std::invalid_argument for an unknown name.
 */
std::unique_ptr<Controller> make_controller(const std::string& name,
                                            std::shared_ptr<const ArmModel> model,
                                            const Params& params);

/** Flies one controller: figure 8 first, then switches to the rescue when the elbow dies. */
class Pilot {
  public:
    /**
     * Purpose:    Joins a controller with the rescue path it needs after the snap.
     * Input:      controller, taken over by the pilot. path, the way out.
     * Output:     None.
     * Complexity: O(1).
     * Hazards:    std::invalid_argument if controller is empty.
     */
    Pilot(std::unique_ptr<Controller> controller, RescuePath path);

    /**
     * Purpose:    The one call that the ROS node and the quick simulator both make.
     * Input:      state, target. elbow_failed, true from the snap onwards. dt in seconds.
     * Output:     Torque for all four joints, N m. Elbow torques are 0 after the snap.
     * Complexity: O(1).
     * Hazards:    std::runtime_error if the controller returns NaN.
     */
    Vec4 command(const ArmState& state, const Target& target, bool elbow_failed, double dt);

  private:
    std::unique_ptr<Controller> controller_;
    RescuePath path_;
    bool rescuing_ = false;
    double since_snap_ = 0.0;
};

}  // namespace elbow
