/**
 * test_arm.hpp
 * What:  Helpers that every C++ test uses: the arm, the numbers, and a tiny simulator.
 * Core:  fly
 * Shell: test_params, test_params_with, test_arm (they read files)
 */
#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>

#include "arena/figure8.hpp"
#include "arena/gate.hpp"
#include "controllers/shared/controller.hpp"

namespace elbow {

inline std::string read_text(const std::string& path) {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

inline Params test_params() { return Params(PARAMS_FILE); }

/** The same numbers with one piece of text swapped, e.g. a gamma that is far too small. */
inline Params test_params_with(const std::string& old_text, const std::string& new_text) {
    std::string text = read_text(PARAMS_FILE);
    const auto found = text.find(old_text);
    if (found == std::string::npos) {
        throw std::invalid_argument("params.yaml does not contain: " + old_text);
    }
    text.replace(found, old_text.size(), new_text);
    const auto path = std::filesystem::path(testing::TempDir()) / "changed_params.yaml";
    std::ofstream(path) << text;
    return Params(path.string());
}

inline std::shared_ptr<const ArmModel> test_arm(const std::string& urdf_path = ARM_URDF) {
    return std::make_shared<const ArmModel>(read_text(urdf_path),
                                            test_params().number("fixed.arm.gravity_m_s2"));
}

/** What one test flight looked like. */
struct Flight {
    ArmState end;
    double worst_error = 0.0;  // rad, biggest joint error in the second half
    double usual_error = 0.0;  // rad, root mean square over the second half
    bool finished = false;     // false if the arm ran away
};

/**
 * Purpose:    Flies the figure 8 without Gazebo: controller, gate, arm, one step at a time.
 * Input:      controller. arm, the real one, which may be heavier than the controller thinks.
 *             seconds to fly.
 * Output:     Flight.
 * Complexity: O(seconds x rate).
 * Hazards:    No time delay, so it is kinder than Gazebo.
 */
inline Flight fly(Controller& controller, const ArmModel& arm, double seconds) {
    const Params params = test_params();
    const Figure8 figure8(params);
    const double limit = params.number("fixed.arm.max_torque_nm");
    const double dt = 1.0 / params.number("fixed.control.rate_hz");
    constexpr double kRunaway = 50.0;  // rad/s

    Flight out;
    out.end.q = figure8.at(0.0).q;
    double squares = 0.0;
    int count = 0;
    for (double time = 0.0; time < seconds; time += dt) {
        const Target target = figure8.at(time);
        const Vec4 torque = apply_gate(controller.reach(out.end, target, dt), limit, false);
        out.end.dq += dt * arm.accelerate(out.end.q, out.end.dq, torque);
        out.end.q += dt * out.end.dq;
        if (out.end.dq.cwiseAbs().maxCoeff() > kRunaway) {
            return out;
        }
        if (time > seconds / 2.0) {
            const Vec4 error = angle_error(target.q, out.end.q);
            out.worst_error = std::max(out.worst_error, error.cwiseAbs().maxCoeff());
            squares += error.squaredNorm();
            ++count;
        }
    }
    out.usual_error = std::sqrt(squares / std::max(count, 1));
    out.finished = true;
    return out;
}

/** A moment in the middle of the 8, with the arm a little off target. */
struct Moment {
    ArmState state;
    Target target;
};

inline Moment off_target_moment() {
    Moment out;
    out.target = Figure8(test_params()).at(6.0);
    out.state.q = out.target.q + Vec4(0.05, -0.04, 0.03, -0.02);
    out.state.dq = out.target.dq + Vec4(0.1, 0.1, -0.1, 0.1);
    return out;
}

/** Checks that every controller must pass: it pushes the right way and survives the 8. */
inline void expect_sane(const std::string& name) {
    const auto arm = test_arm();
    const Params params = test_params();
    const auto controller = make_controller(name, arm, params);
    const Flight flight = fly(*controller, *arm, 12.0);
    EXPECT_TRUE(flight.finished) << name << " ran away with the starting gains";

    // after the snap, the elbow motors must get nothing at all
    Pilot pilot(make_controller(name, arm, params), RescuePath(params));
    const Moment moment = off_target_moment();
    const Vec4 torque = pilot.command(moment.state, moment.target, true, 0.001);
    EXPECT_TRUE(torque.allFinite());
    EXPECT_EQ(torque(kElbowPitch), 0.0);
    EXPECT_EQ(torque(kElbowSide), 0.0);
}

}  // namespace elbow
