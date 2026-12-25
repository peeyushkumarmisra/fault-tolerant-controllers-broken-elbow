/**
 * test_smc.cpp
 * What:  Checks the sliding mode controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/shared/test_arm.hpp"
#include "controllers/smc/smc.hpp"
#include "controllers/smc/whip.hpp"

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

namespace {
/** Where the arm is when the elbow dies, if it follows the 8 exactly. */
ArmState at_snap(const std::string& spot) {
    const Figure8 figure8(test_params());
    const Target target = figure8.at(figure8.snap_time(spot));
    return {target.q, target.dq};
}
}  // namespace

// the fast flat arm must move exactly like the full one, or the plan is worthless
TEST(Whip, FlatArmMatchesTheFullArm) {
    const auto arm = test_arm();
    const FlatArm flat(*arm, 1.0, 0.8);
    const Vec4 q(0.0, 0.7, -1.3, 0.0), dq(0.0, 1.5, -2.0, 0.0);
    FlatArm::State now{q(kShoulder), q(kElbowPitch), dq(kShoulder), dq(kElbowPitch)};
    constexpr double kStep = 0.001;
    // the base motor holds the base still, so its torque is whatever that takes
    const Vec4 bias = arm->bias(q, dq);
    const Eigen::Matrix3d inertia = arm->inertia(q).bottomRightCorner<3, 3>();
    const Vec3 want = inertia.llt().solve(Vec3(50.0, 0.0, 0.0) - bias.tail<3>());
    EXPECT_NEAR(flat.step(now, 50.0, kStep), want(0), 1e-9);
    EXPECT_NEAR(now.elbow_speed, dq(kElbowPitch) + kStep * want(1), 1e-9);
}

// at the crossing and the centre a whip brings link 2 back; the numbers are its planned strays
TEST(Whip, PullsLinkTwoBackAlongItsLine) {
    const auto arm = test_arm();
    Whip whip(*arm, test_params());
    ASSERT_TRUE(whip.plan(at_snap("crossing")));
    EXPECT_LT(whip.stray(), 0.38);
    ASSERT_TRUE(whip.plan(at_snap("centre")));
    EXPECT_LT(whip.stray(), 0.04);
    EXPECT_LT(whip.length(), 1.0);
}

// the same snap must give the same plan, or no score can be repeated
TEST(Whip, SamePlanEveryTime) {
    const auto arm = test_arm();
    Whip first(*arm, test_params()), second(*arm, test_params());
    ASSERT_TRUE(first.plan(at_snap("centre")) && second.plan(at_snap("centre")));
    EXPECT_EQ(first.stray(), second.stray());
}

// at the edge no whip is quick enough, so SMC must fall back on the smooth pull
TEST(Whip, NoPlanWhereNoWhipFits) {
    const auto arm = test_arm();
    Whip whip(*arm, test_params());
    EXPECT_FALSE(whip.plan(at_snap("edge")));
    EXPECT_EQ(whip.length(), 0.0);
    EXPECT_THROW(whip.at(0.0), std::logic_error);
}

}  // namespace elbow
