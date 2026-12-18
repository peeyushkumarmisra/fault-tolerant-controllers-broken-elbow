/**
 * test_backstepping.cpp
 * What:  Checks the backstepping controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/backstepping/backstepping.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

TEST(Backstepping, PassesTheBasicChecks) { expect_sane("backstepping"); }

// its proof says this "energy" of the errors may only go down; check it on the real equations
TEST(Backstepping, ErrorEnergyGoesDown) {
    const auto arm = test_arm();
    const Params params = test_params();
    Backstepping controller(arm, params);
    const Vec4 gain = params.list("tunable.backstepping.angle_gain", 4);
    const auto energy = [&](const ArmState& state, const Target& target) {
        const Vec4 error = angle_error(target.q, state.q);
        const Vec4 gap = target.dq + gain.cwiseProduct(error) - state.dq;
        return 0.5 * error.squaredNorm() + 0.5 * gap.dot(arm->inertia(state.q) * gap);
    };
    const Figure8 figure8(params);
    ArmState state = off_target_moment().state;
    double time = 6.0;
    double last = energy(state, figure8.at(time));
    for (int i = 0; i < 200; ++i) {
        const Vec4 torque = controller.reach(state, figure8.at(time), 0.001);
        const Vec4 accel = arm->accelerate(state.q, state.dq, torque);
        state.q += 0.001 * state.dq;
        state.dq += 0.001 * accel;
        time += 0.001;
        const double now = energy(state, figure8.at(time));
        EXPECT_LE(now, last + 1e-4) << "step " << i;
        last = now;
    }
}

}  // namespace elbow
