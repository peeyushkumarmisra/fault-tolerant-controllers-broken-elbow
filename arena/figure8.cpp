/**
 * figure8.cpp
 * What:  The job every arm does: reach to the edge of the shared middle, then draw upright 8s.
 * Core:  everything
 * Shell: none
 */
#include "arena/figure8.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace elbow {

namespace {

constexpr double kTurn = 2.0 * M_PI;
constexpr double kDegree = M_PI / 180.0;

// smooth 0 to 1 with no jerk at either end: value, speed, acceleration
Vec3 smooth_step(double share) {
    const double s = std::clamp(share, 0.0, 1.0);
    return {s * s * s * (10.0 - 15.0 * s + 6.0 * s * s), 30.0 * s * s * (1.0 - s) * (1.0 - s),
            60.0 * s * (1.0 - 3.0 * s + 2.0 * s * s)};
}

Target flat(const Vec2& q, const Vec2& dq, const Vec2& ddq) {
    Target out;
    out.q.segment<2>(kShoulder) = q;
    out.dq.segment<2>(kShoulder) = dq;
    out.ddq.segment<2>(kShoulder) = ddq;
    return out;
}

}  // namespace

Vec2 solve_elbow_up(double forward, double up, double link1, double link2) {
    const double reach2 = forward * forward + up * up;
    const double bend = (reach2 - link1 * link1 - link2 * link2) / (2.0 * link1 * link2);
    // CONTRACT
    if (std::abs(bend) > 1.0) {
        throw std::domain_error("the hand can't reach that point");
    }
    const double elbow = -std::acos(bend);
    const double shoulder = std::atan2(up, forward) -
                            std::atan2(link2 * std::sin(elbow), link1 + link2 * std::cos(elbow));
    return {shoulder, elbow};
}

Figure8::Figure8(const Params& params)
    : link1_(params.number("fixed.arm.link1_length_m")),
      link2_(params.number("fixed.arm.link2_length_m")),
      centre_(params.number("fixed.layout.middle_to_block_m") -
              params.number("fixed.layout.middle_radius_m") / 2.0),
      half_length_(params.number("fixed.layout.middle_radius_m") / 2.0),
      height_(params.number("fixed.figure8.centre_height_m")),
      half_height_(params.number("fixed.figure8.half_height_m")),
      loop_speed_(kTurn / params.number("fixed.figure8.loop_s")),
      reach_time_(params.number("fixed.figure8.reach_s")),
      ramp_time_(params.number("fixed.figure8.ramp_s")),
      folded_(params.number("fixed.figure8.folded_shoulder_deg") * kDegree,
              params.number("fixed.figure8.folded_elbow_deg") * kDegree),
      edge_(solve_elbow_up(centre_ - half_length_, height_, link1_, link2_)),
      loops_(params.number("fixed.snap.loops_before")),
      edge_turn_(params.number("fixed.snap.edge_turn")),
      crossing_turn_(params.number("fixed.snap.crossing_turn")),
      centre_turn_(params.number("fixed.snap.centre_turn")) {}

Target Figure8::at(double time) const {
    if (time < reach_time_) {
        const Vec3 step = smooth_step(time / reach_time_);
        const Vec2 way = edge_ - folded_;
        return flat(folded_ + way * step(0), way * step(1) / reach_time_,
                    way * step(2) / (reach_time_ * reach_time_));
    }
    const double since = time - reach_time_;
    const double r = ramp_time_;
    if (since < r) {
        const double s = since / r;
        return draw(loop_speed_ * r * (s * s * s - s * s * s * s / 2.0),
                    loop_speed_ * (3.0 * s * s - 2.0 * s * s * s),
                    loop_speed_ * 6.0 * (s - s * s) / r);
    }
    return draw(loop_speed_ * (since - r / 2.0), loop_speed_, 0.0);
}

Target Figure8::draw(double turn, double turn_speed, double turn_accel) const {
    const double forward = centre_ - half_length_ * std::cos(turn);
    const double up = height_ + half_height_ * std::sin(2.0 * turn);
    const Vec2 slope(half_length_ * std::sin(turn), 2.0 * half_height_ * std::cos(2.0 * turn));
    const Vec2 bend(half_length_ * std::cos(turn), -4.0 * half_height_ * std::sin(2.0 * turn));
    const Vec2 speed = slope * turn_speed;
    const Vec2 accel = bend * turn_speed * turn_speed + slope * turn_accel;

    const Vec2 q = solve_elbow_up(forward, up, link1_, link2_);
    const double tip = q(0) + q(1);
    Mat2 jacobian;
    jacobian << -up, -link2_ * std::sin(tip), forward, link2_ * std::cos(tip);
    const Mat2 inverse = jacobian.inverse();
    const Vec2 dq = inverse * speed;
    const double tip_speed = dq.sum();
    Mat2 change;
    change << -speed(1), -link2_ * std::cos(tip) * tip_speed, speed(0),
        -link2_ * std::sin(tip) * tip_speed;
    return flat(q, dq, inverse * (accel - change * dq));
}

Vec4 Figure8::pose(double turn) const { return draw(turn * kTurn, 0.0, 0.0).q; }

double Figure8::snap_time(const std::string& spot) const {
    double turn = 0.0;
    if (spot == "edge") {
        turn = edge_turn_;
    } else if (spot == "crossing") {
        turn = crossing_turn_;
    } else if (spot == "centre") {
        turn = centre_turn_;
    } else {
        throw std::invalid_argument("snap must be edge, crossing or centre");
    }
    return reach_time_ + ramp_time_ / 2.0 + (loops_ + turn) * kTurn / loop_speed_;
}

}  // namespace elbow
