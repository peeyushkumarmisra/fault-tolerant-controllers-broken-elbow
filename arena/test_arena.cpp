/**
 * test_arena.cpp
 * What:  Checks the figure 8, the snap moments, the gate and the report's pushes.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/shared/test_arm.hpp"

namespace elbow {

namespace {
// where the hand is when all motion stays in the arm's own plane, m from the shoulder
Vec2 flat_hand(const Vec4& q) {
    const double tip = q(kShoulder) + q(kElbowPitch);
    return {std::cos(q(kShoulder)) + 0.8 * std::cos(tip),
            std::sin(q(kShoulder)) + 0.8 * std::sin(tip)};
}
}  // namespace

// edge, crossing and centre must sit where the roadmap says
TEST(Figure8, SnapSpotsAreInTheRightPlace) {
    const Figure8 figure8(test_params());
    EXPECT_LT((flat_hand(figure8.at(figure8.snap_time("edge")).q) - Vec2(1.0, 0.1)).norm(), 1e-9);
    EXPECT_LT((flat_hand(figure8.at(figure8.snap_time("crossing")).q) - Vec2(1.3, 0.1)).norm(),
              1e-9);
    EXPECT_LT((flat_hand(figure8.at(figure8.snap_time("centre")).q) - Vec2(1.6, 0.1)).norm(), 1e-9);
    EXPECT_THROW(figure8.snap_time("somewhere"), std::invalid_argument);
}

// speeds and accelerations must be the slopes of the angles, with no jumps
TEST(Figure8, SpeedsMatchTheAngles) {
    const Figure8 figure8(test_params());
    const double h = 1e-5;
    for (double time = 0.05; time < 9.0; time += 0.111) {
        const Target before = figure8.at(time - h);
        const Target now = figure8.at(time);
        const Target after = figure8.at(time + h);
        EXPECT_LT(((after.q - before.q) / (2 * h) - now.dq).norm(), 1e-5) << time;
        EXPECT_LT(((after.dq - before.dq) / (2 * h) - now.ddq).norm(), 1e-4) << time;
    }
}

// base and sideways elbow stay still, so the 8 stands upright
TEST(Figure8, StaysInOnePlane) {
    const Target now = Figure8(test_params()).at(7.7);
    EXPECT_EQ(now.q(kBase), 0.0);
    EXPECT_EQ(now.q(kElbowSide), 0.0);
}

TEST(Gate, LimitsEveryMotorAndKillsTheElbow) {
    const Vec4 asked(80.0, -80.0, 30.0, -30.0);
    EXPECT_EQ(apply_gate(asked, 50.0, false), Vec4(50.0, -50.0, 30.0, -30.0));
    EXPECT_EQ(apply_gate(asked, 50.0, true), Vec4(50.0, -50.0, 0.0, 0.0));
}

TEST(Gate, RefusesNotANumber) {
    EXPECT_THROW(apply_gate(Vec4(std::nan(""), 0.0, 0.0, 0.0), 50.0, false), std::invalid_argument);
}

// at t = 0 the report's push is 0 on the shoulder and 1 N m on the elbow
TEST(Push, MatchesTheReport) {
    const Vec4 push = report_push(Push(test_params()), 0.0);
    EXPECT_EQ(push, Vec4(0.0, 0.0, 1.0, 0.0));
}

}  // namespace elbow
