/**
 * test_lqr.cpp
 * What:  Checks the LQR controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/lqr/lqr.hpp"
#include "controllers/lqr/planned_pull.hpp"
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

namespace {
/** Where the arm is when the elbow dies, if it follows the 8 exactly. */
ArmState at_snap(const std::string& spot) {
    const Figure8 figure8(test_params());
    const Target target = figure8.at(figure8.snap_time(spot));
    return {target.q, target.dq};
}
}  // namespace

// one planner for all three snap points; the numbers are its planned strays, a little loosened
TEST(PlannedPull, BringsLinkTwoBackFromEverySnap) {
    const auto arm = test_arm();
    PlannedPull pull(*arm, test_params());
    ASSERT_TRUE(pull.plan(at_snap("edge")));
    EXPECT_LT(pull.stray(), 0.93);
    ASSERT_TRUE(pull.plan(at_snap("crossing")));
    EXPECT_LT(pull.stray(), 0.39);
    ASSERT_TRUE(pull.plan(at_snap("centre")));
    EXPECT_LT(pull.stray(), 0.04);
    EXPECT_LT(pull.length(), 1.0);
}

// the next arm is just below, so a plan may never swing the arm down first
TEST(PlannedPull, NeverDipsAndKeepsTheTorqueLimit) {
    const auto arm = test_arm();
    const Params params = test_params();
    const double dip = 2.0 * params.number("tunable.lqr.pull.dip_rad");
    const double limit = params.number("fixed.arm.max_torque_nm");
    PlannedPull pull(*arm, params);
    for (const std::string spot : {"edge", "crossing", "centre"}) {
        const ArmState snap = at_snap(spot);
        ASSERT_TRUE(pull.plan(snap)) << spot;
        for (double time = 0.0; time < pull.length(); time += 0.001) {
            const PlannedPull::Moment now = pull.at(time);
            EXPECT_GT(now.state(0), snap.q(kShoulder) - dip - 1e-9) << spot;
            EXPECT_LE(std::abs(now.torque), limit) << spot;
        }
    }
}

// without a plan the caller must notice, and LQR must still move the arm out
TEST(PlannedPull, NoPlanIsNotUsable) {
    const auto arm = test_arm();
    PlannedPull pull(*arm, test_params());
    EXPECT_EQ(pull.length(), 0.0);
    EXPECT_THROW(pull.at(0.0), std::logic_error);
    // with the shoulder's limit below every pose, no plan is allowed
    const Params blocked = test_params_with("shoulder_max_rad: 3.1416", "shoulder_max_rad: 0.1");
    PlannedPull no_room(*arm, blocked);
    EXPECT_FALSE(no_room.plan(at_snap("centre")));
    Lqr lqr(arm, blocked);
    const Vec2 torque = lqr.rescue(at_snap("centre"), RescueTarget(), 0.001);
    EXPECT_TRUE(torque.allFinite());
    EXPECT_GT(torque.norm(), 0.0);
}

// the gains must pull a pushed arm back towards the plan
TEST(PlannedPull, GainsHoldTheArmOnThePlan) {
    const auto arm = test_arm();
    const FlatArm flat(*arm, 1.0, 0.8);
    PlannedPull pull(*arm, test_params());
    const ArmState snap = at_snap("centre");
    ASSERT_TRUE(pull.plan(snap));
    const auto miss = [&](bool use_gains) {
        constexpr double kStep = 0.001;
        FlatArm::State now{snap.q(kShoulder) + 0.02, snap.q(kElbowPitch), snap.dq(kShoulder),
                           snap.dq(kElbowPitch)};
        for (double time = 0.0; time < pull.length(); time += kStep) {
            const PlannedPull::Moment plan = pull.at(time);
            const Vec4 state(now.shoulder, now.elbow, now.shoulder_speed, now.elbow_speed);
            const double back = use_gains ? plan.gain.dot(plan.state - state) : 0.0;
            flat.step(now, plan.torque + back, kStep);
        }
        const Vec4 end = pull.at(pull.length()).state;
        return (flat.hand(now) - flat.hand({end(0), end(1), 0.0, 0.0})).norm();
    };
    EXPECT_LT(miss(true), miss(false));
}

}  // namespace elbow
