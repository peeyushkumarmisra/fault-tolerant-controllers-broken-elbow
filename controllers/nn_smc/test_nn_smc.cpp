/**
 * test_nn_smc.cpp
 * What:  Checks the neural network SMC.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/nn_smc/nn_smc.hpp"
#include "controllers/shared/test_arm.hpp"
#include "controllers/smc/smc.hpp"

namespace elbow {

TEST(NnSmc, PassesTheBasicChecks) { expect_sane("nn_smc"); }

TEST(NnSmc, NetworkStartsEmpty) {
    const NnSmc controller(test_arm(), test_params());
    EXPECT_EQ(controller.network_torque(off_target_moment().state), Vec4::Zero());
}

// the same seed must give the same run, or results can't be repeated
TEST(NnSmc, SameSeedSameRun) {
    NnSmc first(test_arm(), test_params());
    NnSmc second(test_arm(), test_params());
    const auto heavy = test_arm(HEAVY_URDF);
    EXPECT_EQ(fly(first, *heavy, 5.0).end.q, fly(second, *heavy, 5.0).end.q);
}

// with hidden weight, the network must take over part of the work and help the tracking
TEST(NnSmc, LearningHelpsWithHiddenWeight) {
    const auto heavy = test_arm(HEAVY_URDF);
    NnSmc learning(test_arm(), test_params());
    NnSmc frozen(test_arm(), test_params_with("learning_rate: 20.0 ", "learning_rate: 0.0 "));
    const Flight with = fly(learning, *heavy, 16.0);
    const Flight without = fly(frozen, *heavy, 16.0);
    EXPECT_GT(learning.network_torque(with.end).norm(), 0.5);
    EXPECT_LT(with.usual_error, without.usual_error);
}

}  // namespace elbow
