/**
 * test_adaptive.cpp
 * What:  Checks the adaptive controller, above all that it really learns.
 * Core:  none
 * Shell: the tests
 */
#include "controllers/adaptive/adaptive.hpp"
#include "controllers/shared/test_arm.hpp"

namespace elbow {

TEST(Adaptive, PassesTheBasicChecks) { expect_sane("adaptive"); }

TEST(Adaptive, KnowsNothingAtTheStart) {
    EXPECT_EQ(Adaptive(test_arm(), test_params()).learned_mass(), Vec2::Zero());
}

// give it an arm with hidden weight at the hand: it must notice extra weight there
TEST(Adaptive, NoticesTheHiddenWeight) {
    const double hidden = test_params().number("fixed.scenarios.heavy_load_kg");
    Adaptive adaptive(test_arm(), test_params());
    const Flight flight = fly(adaptive, *test_arm(HEAVY_URDF), 20.0);
    EXPECT_TRUE(flight.finished);
    EXPECT_GT(adaptive.learned_mass()(1), hidden / 2.0);
    EXPECT_LT(adaptive.learned_mass()(1), hidden * 1.5);
}

// on a normal arm there is nothing to learn
TEST(Adaptive, LearnsNothingWhenNothingIsHidden) {
    Adaptive adaptive(test_arm(), test_params());
    fly(adaptive, *test_arm(), 12.0);
    EXPECT_LT(adaptive.learned_mass().norm(), 0.05);
}

}  // namespace elbow
