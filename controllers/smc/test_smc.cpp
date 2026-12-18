/**
 * test_smc.cpp
 * What:  Checks the sliding mode controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/shared/test_arm.hpp"
#include "controllers/smc/smc.hpp"

namespace elbow {

TEST(Smc, PassesTheBasicChecks) { expect_sane("smc"); }

// exactly on target, only the arm's own forces are left to cancel
TEST(Smc, OnTargetItOnlyCarriesTheArm) {
    const auto arm = test_arm();
    Smc smc(arm, test_params());
    const Target target = Figure8(test_params()).at(6.0);
    const ArmState state{target.q, target.dq};
    const Vec4 needed = arm->inertia(state.q) * target.ddq + arm->bias(state.q, state.dq);
    EXPECT_LT((smc.reach(state, target, 0.001) - needed).norm(), 1e-9);
}

// the switching part must stay bounded, however big the error is
TEST(Smc, SwitchingStaysBounded) {
    const auto arm = test_arm();
    Smc smc(arm, test_params());
    Target target = Figure8(test_params()).at(6.0);
    const ArmState state{target.q, target.dq};
    target.ddq.setZero();
    target.q += Vec4::Constant(1.0);
    const Vec4 accel = arm->accelerate(state.q, state.dq, smc.reach(state, target, 0.001));
    EXPECT_LE(accel.cwiseAbs().maxCoeff(), 15.0 + 1e-6);
}

// the report's own formula, in the flat plane
TEST(Smc, MatchesTheReportsFormula) {
    const auto arm = test_arm();
    Smc smc(arm, test_params());
    const Moment now = off_target_moment();
    const Vec4 error = now.target.q - now.state.q;
    const Vec4 speed = now.target.dq - now.state.dq;
    const Vec4 surface = speed + 15.0 * error;
    const Vec4 sign = (surface / 0.05).array().tanh();
    const Vec4 want = arm->inertia(now.state.q) * (now.target.ddq + 15.0 * speed + 15.0 * sign) +
                      arm->bias(now.state.q, now.state.dq);
    EXPECT_LT((smc.reach(now.state, now.target, 0.001) - want).norm(), 1e-9);
}

}  // namespace elbow
