/**
 * test_shared.cpp
 * What:  Checks the shared code: numbers file, arm equations, Riccati solver, rescue path.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/shared/riccati.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

// a missing number must stop the program, never become a silent default
TEST(Params, MissingNameThrows) {
    EXPECT_THROW(test_params().number("tunable.smc.no_such_gain"), std::out_of_range);
    EXPECT_THROW(test_params().list("tunable.smc.surface_slope", 3), std::length_error);
}

// accelerate() must undo M a + h
TEST(ArmModel, EquationsAgree) {
    const auto arm = test_arm();
    const Moment now = off_target_moment();
    const Vec4 accel(0.4, -0.3, 0.2, 0.1);
    const Vec4 torque = arm->inertia(now.state.q) * accel + arm->bias(now.state.q, now.state.dq);
    const Vec4 back = arm->accelerate(now.state.q, now.state.dq, torque);
    EXPECT_LT((back - accel).norm(), 1e-9);
}

// C(q, dq) dq plus weight must equal the bias
TEST(ArmModel, CoriolisMatchesBias) {
    const auto arm = test_arm();
    const Moment now = off_target_moment();
    const Vec4 split = arm->coriolis(now.state.q, now.state.dq) * now.state.dq +
                       arm->bias(now.state.q, Vec4::Zero());
    EXPECT_LT((split - arm->bias(now.state.q, now.state.dq)).norm(), 1e-9);
}

// the straight-line model must predict a small push correctly
TEST(ArmModel, LinearModelMatchesNearby) {
    const auto arm = test_arm();
    const Vec4 pose = Figure8(test_params()).pose(0.25);
    const LinearArm line = arm->linearise(pose, 0.0);
    const Vec4 nudge(1e-5, -1e-5, 1e-5, 1e-5);
    const Vec4 hold = arm->bias(pose, Vec4::Zero());
    const Vec4 real = arm->accelerate(pose + nudge, Vec4::Zero(), hold);
    const Vec4 predicted = line.a.bottomLeftCorner<4, 4>() * nudge;
    EXPECT_LT((real - predicted).norm(), 1e-8);
}

// base and shoulder must speed up as asked, even though the dead link pulls on them
TEST(LooseElbow, GivesTheWantedAcceleration) {
    const auto arm = test_arm();
    const Moment now = off_target_moment();
    const Vec2 wanted(0.5, 1.5);
    Vec4 torque = Vec4::Zero();
    torque.head<2>() =
        loose_elbow_torque(arm->inertia(now.state.q), arm->bias(now.state.q, now.state.dq), wanted);
    const Vec4 got = arm->accelerate(now.state.q, now.state.dq, torque);
    EXPECT_LT((got.head<2>() - wanted).norm(), 1e-9);
}

// the calming push must always slow the dead link, in any pose
TEST(LooseElbow, CalmingPushTakesSwingAway) {
    const auto arm = test_arm();
    const Vec2 swing(0.7, -0.4);
    for (double shoulder = 0.0; shoulder < 2.0; shoulder += 0.2) {
        const Mat4 inertia = arm->inertia(Vec4(0.1, shoulder, -1.8, 0.2));
        const Vec2 push = calming_push(inertia, swing);
        const Mat2 loose = inertia.bottomRightCorner<2, 2>();
        const Vec2 effect = -loose.inverse() * inertia.bottomLeftCorner<2, 2>() * push;
        EXPECT_LE(swing.dot(effect), 0.0);
    }
}

// known answer: a = 0, s = 1, q = 1 gives p = 1
TEST(Riccati, KnownAnswer) {
    const Eigen::MatrixXd one = Eigen::MatrixXd::Identity(1, 1);
    EXPECT_NEAR(solve_riccati(0.0 * one, one, one)(0, 0), 1.0, 1e-9);
    EXPECT_THROW(solve_riccati(0.0 * one, -one, one), std::runtime_error);
}

// no jump at the snap, and the shoulder ends where params.yaml says
TEST(RescuePath, StartsWhereTheArmIs) {
    RescuePath path(test_params());
    const Moment now = off_target_moment();
    path.start(now.state);
    EXPECT_NEAR(path.at(0.0).q(kShoulder), now.state.q(kShoulder), 1e-12);
    EXPECT_NEAR(path.at(0.0).dq(kShoulder), now.state.dq(kShoulder), 1e-12);
    EXPECT_EQ(path.at(0.0).calm, 0.0);
    EXPECT_NEAR(path.at(30.0).q(kShoulder), path.target_shoulder(), 1e-9);
    EXPECT_EQ(path.at(30.0).calm, 1.0);
}

TEST(MakeController, UnknownNameThrows) {
    EXPECT_THROW(make_controller("magic", test_arm(), test_params()), std::invalid_argument);
}

}  // namespace elbow
