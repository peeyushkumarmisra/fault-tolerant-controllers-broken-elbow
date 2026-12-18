/**
 * types.hpp
 * What:  Small shared types, so a joint index or a target can never be mixed up.
 * Core:  angle_error
 * Shell: none
 */
#pragma once

#include <Eigen/Dense>
#include <cmath>

namespace elbow {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec4 = Eigen::Vector4d;
using Mat2 = Eigen::Matrix2d;
using Mat4 = Eigen::Matrix4d;

// TYPED
enum Joint : int { kBase = 0, kShoulder = 1, kElbowPitch = 2, kElbowSide = 3 };

/** Measured angles (rad) and speeds (rad/s). */
struct ArmState {
    Vec4 q = Vec4::Zero();
    Vec4 dq = Vec4::Zero();
};

/** Where all four joints should be: angle, speed, acceleration. */
struct Target {
    Vec4 q = Vec4::Zero();
    Vec4 dq = Vec4::Zero();
    Vec4 ddq = Vec4::Zero();
};

/** Where the base and shoulder should be during the rescue. */
struct RescueTarget {
    Vec2 q = Vec2::Zero();
    Vec2 dq = Vec2::Zero();
    Vec2 ddq = Vec2::Zero();
    double calm = 0.0;  // 0 = only pull out, 1 = also calm the dead link
};

/**
 * Purpose:    Angle error that never takes the long way round.
 * Input:      wanted, actual, any size, rad.
 * Output:     wanted - actual, each wrapped to [-pi, pi].
 * Complexity: O(n) time and memory.
 * Hazards:    Exactly half a turn can come back as plus or minus pi.
 */
template <typename Wanted, typename Actual>
auto angle_error(const Eigen::MatrixBase<Wanted>& wanted, const Eigen::MatrixBase<Actual>& actual) {
    return (wanted - actual)
        .unaryExpr([](double gap) { return std::remainder(gap, 2.0 * M_PI); })
        .eval();
}

}  // namespace elbow
