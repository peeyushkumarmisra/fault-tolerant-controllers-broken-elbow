/**
 * test_computed_torque.cpp
 * What:  Checks the computed torque controller.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/computed_torque/computed_torque.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

TEST(ComputedTorque, PassesTheBasicChecks) { expect_sane("computed_torque"); }

// with a perfect model, the error must behave exactly like a spring and a brake
TEST(ComputedTorque, ErrorActsLikeASpring) {
    const auto arm = test_arm();
    const Params params = test_params();
    ComputedTorque controller(arm, params);
    const Moment now = off_target_moment();
    const Vec4 accel =
        arm->accelerate(now.state.q, now.state.dq, controller.reach(now.state, now.target, 0.001));
    const Vec4 kp = params.list("tunable.computed_torque.kp", 4);
    const Vec4 kd = params.list("tunable.computed_torque.kd", 4);
    const Vec4 want = now.target.ddq + kp.cwiseProduct(now.target.q - now.state.q) +
                      kd.cwiseProduct(now.target.dq - now.state.dq);
    EXPECT_LT((accel - want).norm(), 1e-9);
}

}  // namespace elbow
