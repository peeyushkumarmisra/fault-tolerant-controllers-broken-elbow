/**
 * test_pid.cpp
 * What:  Checks the PID controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/pid/pid.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

TEST(Pid, PassesTheBasicChecks) { expect_sane("pid"); }

// it has no model, so on target with no history it asks for nothing
TEST(Pid, OnTargetItAsksForNothing) {
    Pid pid(test_arm(), test_params());
    const Target target = Figure8(test_params()).at(6.0);
    EXPECT_LT(pid.reach({target.q, target.dq}, target, 0.001).norm(), 1e-12);
}

// a stuck arm must not build up push for ever
TEST(Pid, BuiltUpPushHasALimit) {
    Pid pid(test_arm(), test_params());
    Target target;
    target.q.setConstant(1.0);
    const ArmState stuck;
    Vec4 torque = Vec4::Zero();
    for (int i = 0; i < 20000; ++i) {
        torque = pid.reach(stuck, target, 0.001);
    }
    const Vec4 without_build_up = test_params().list("tunable.pid.kp", 4);
    EXPECT_LE((torque - without_build_up).cwiseAbs().maxCoeff(), 40.0 + 1e-9);
}

}  // namespace elbow
