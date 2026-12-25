/**
 * flat_arm.cpp
 * What:  The arm with the base still and a dead elbow, reduced to a flat two-link arm. Planners
 *        use it, because it is hundreds of times faster than the full model.
 * Core:  every function
 * Shell: none
 */
#include "controllers/shared/flat_arm.hpp"

#include <cmath>

namespace elbow {

FlatArm::FlatArm(const ArmModel& model, double link1_length, double link2_length)
    : link1(link1_length), link2(link2_length) {
    const auto pose = [](double shoulder, double elbow) { return Vec4(0.0, shoulder, elbow, 0.0); };
    const Mat4 straight = model.inertia(pose(0.0, 0.0));
    const Mat4 bent = model.inertia(pose(0.0, M_PI_2));
    // bent at a right angle, the links don't couple; straight, they couple fully
    elbow_inertia = straight(kElbowPitch, kElbowPitch);
    coupling = straight(kShoulder, kElbowPitch) - elbow_inertia;
    shoulder_inertia = bent(kShoulder, kShoulder);
    const Vec4 flat = model.bias(pose(0.0, 0.0), Vec4::Zero());
    const Vec4 upright = model.bias(pose(M_PI_2, 0.0), Vec4::Zero());
    elbow_weight << flat(kElbowPitch), upright(kElbowPitch);
    shoulder_weight = Vec2(flat(kShoulder), upright(kShoulder)) - elbow_weight;
}

Vec2 FlatArm::accelerate(const State& now, double torque) const {
    const double coupled = coupling * std::cos(now.elbow);
    const double swing = coupling * std::sin(now.elbow);
    const double link2_angle = now.shoulder + now.elbow;
    const double a = shoulder_inertia + 2.0 * coupled, b = elbow_inertia + coupled;
    const double elbow_load = elbow_weight.dot(Vec2(std::cos(link2_angle), std::sin(link2_angle)));
    const double shoulder_load =
        elbow_load + shoulder_weight.dot(Vec2(std::cos(now.shoulder), std::sin(now.shoulder)));
    const double push = torque - shoulder_load +
                        swing * now.elbow_speed * (2.0 * now.shoulder_speed + now.elbow_speed);
    const double pull = -elbow_load - swing * now.shoulder_speed * now.shoulder_speed;
    const double scale = a * elbow_inertia - b * b;
    return Vec2(elbow_inertia * push - b * pull, a * pull - b * push) / scale;
}

double FlatArm::step(State& now, double torque, double dt) const {
    const Vec2 accel = accelerate(now, torque);
    now.shoulder_speed += dt * accel(0);
    now.elbow_speed += dt * accel(1);
    now.shoulder += dt * now.shoulder_speed;
    now.elbow += dt * now.elbow_speed;
    return accel(0);
}

Vec2 FlatArm::hand(const State& now) const {
    const double link2_angle = now.shoulder + now.elbow;
    return link1 * Vec2(std::cos(now.shoulder), std::sin(now.shoulder)) +
           link2 * Vec2(std::cos(link2_angle), std::sin(link2_angle));
}

}  // namespace elbow
