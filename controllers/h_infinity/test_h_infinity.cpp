/**
 * test_h_infinity.cpp
 * What:  Checks the H-infinity controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/h_infinity/h_infinity.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

TEST(HInfinity, PassesTheBasicChecks) { expect_sane("h_infinity"); }

// asking for the impossible must fail loudly, not return a bad controller
TEST(HInfinity, TooSmallGammaThrows) {
    const Params greedy = test_params_with("        gamma: 5.0 ", "        gamma: 0.01 ");
    EXPECT_THROW(HInfinity(test_arm(), greedy), std::runtime_error);
}

// with the same costs, planning for pushes must make it stiffer than LQR. With a huge gamma it
// plans for no pushes at all, and that is LQR
TEST(HInfinity, IsStifferThanLqr) {
    const Params params = test_params();
    HInfinity lqr(test_arm(), test_params_with("        gamma: 5.0 ", "        gamma: 1.0e6 "));
    HInfinity robust(test_arm(), params);
    Target target;
    target.q = Figure8(params).pose(0.25);
    const ArmState at_pose{target.q, Vec4::Zero()};
    const ArmState pushed{target.q + Vec4(0.0, 0.02, 0.0, 0.0), Vec4::Zero()};
    const double soft =
        (lqr.reach(pushed, target, 0.001) - lqr.reach(at_pose, target, 0.001)).norm();
    const double stiff =
        (robust.reach(pushed, target, 0.001) - robust.reach(at_pose, target, 0.001)).norm();
    EXPECT_GT(stiff, soft);
}

}  // namespace elbow
