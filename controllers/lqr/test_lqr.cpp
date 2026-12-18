/**
 * test_lqr.cpp
 * What:  Checks the LQR controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/lqr/lqr.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

TEST(Lqr, PassesTheBasicChecks) { expect_sane("lqr"); }

// let go a little off the working pose, the arm must come back and stay
TEST(Lqr, ComesBackToItsPose) {
    const auto arm = test_arm();
    Lqr lqr(arm, test_params());
    Target target;
    target.q = Figure8(test_params()).pose(0.25);
    ArmState state;
    state.q = target.q + Vec4(0.05, 0.05, -0.05, 0.05);
    for (int i = 0; i < 4000; ++i) {
        state.dq += 0.001 * arm->accelerate(state.q, state.dq, lqr.reach(state, target, 0.001));
        state.q += 0.001 * state.dq;
    }
    EXPECT_LT((state.q - target.q).norm(), 1e-3);
}

// feedback must be a straight line: twice the error, twice the correction
TEST(Lqr, IsAStraightLine) {
    Lqr lqr(test_arm(), test_params());
    Target target;
    target.q = Figure8(test_params()).pose(0.25);
    const ArmState at_pose{target.q, Vec4::Zero()};
    const Vec4 nudge(0.01, 0.02, -0.01, 0.01);
    const Vec4 hold = lqr.reach(at_pose, target, 0.001);
    const Vec4 one = lqr.reach({target.q + nudge, Vec4::Zero()}, target, 0.001) - hold;
    const Vec4 two = lqr.reach({target.q + 2.0 * nudge, Vec4::Zero()}, target, 0.001) - hold;
    EXPECT_LT((two - 2.0 * one).norm(), 1e-9);
}

}  // namespace elbow
