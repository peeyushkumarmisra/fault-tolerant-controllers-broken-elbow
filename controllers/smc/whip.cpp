/**
 * whip.cpp
 * What:  Plans SMC's pull at the moment of the snap.
 * Core:  FlatArm, Whip::plan
 * Shell: none
 */
#include "controllers/smc/whip.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>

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

double FlatArm::step(State& now, double torque, double dt) const {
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
    const double accel = (elbow_inertia * push - b * pull) / scale;
    now.shoulder_speed += dt * accel;
    now.elbow_speed += dt * (a * pull - b * push) / scale;
    now.shoulder += dt * now.shoulder_speed;
    now.elbow += dt * now.elbow_speed;
    return accel;
}

Vec2 FlatArm::hand(const State& now) const {
    const double link2_angle = now.shoulder + now.elbow;
    return link1 * Vec2(std::cos(now.shoulder), std::sin(now.shoulder)) +
           link2 * Vec2(std::cos(link2_angle), std::sin(link2_angle));
}

Whip::Whip(const ArmModel& model, const Params& params)
    : arm_(model, params.number("fixed.arm.link1_length_m"),
           params.number("fixed.arm.link2_length_m")),
      limit_(params.number("fixed.arm.max_torque_nm")),
      highest_(params.number("fixed.arm.shoulder_max_rad") -
               params.number("tunable.smc.whip.room_rad")),
      knots_(static_cast<int>(params.number("tunable.smc.whip.knots"))),
      rounds_(static_cast<int>(params.number("tunable.smc.whip.rounds"))),
      tries_(static_cast<int>(params.number("tunable.smc.whip.tries"))),
      kept_(static_cast<int>(params.number("tunable.smc.whip.kept"))),
      knot_gap_(params.number("tunable.smc.whip.knot_gap_s")),
      step_(params.number("tunable.smc.whip.step_s")),
      first_spread_(params.number("tunable.smc.whip.first_spread") * limit_),
      last_spread_(params.number("tunable.smc.whip.last_spread") * limit_),
      unfinished_cost_(params.number("tunable.smc.whip.unfinished_cost")),
      too_high_cost_(params.number("tunable.smc.whip.too_high_cost")) {
    // CONTRACT
    if (knots_ < 2 || rounds_ < 1 || kept_ < 1 || tries_ < kept_ || step_ <= 0.0) {
        throw std::invalid_argument("tunable.smc.whip has a setting that is too small");
    }
}

double Whip::torque_at(const Eigen::VectorXd& knots, double elapsed) const {
    const double place = std::min(elapsed / knot_gap_, knots_ - 1.0);
    const int before = std::min(static_cast<int>(place), knots_ - 2);
    return knots(before) + (place - before) * (knots(before + 1) - knots(before));
}

Whip::Try Whip::fly(FlatArm::State now, const Eigen::VectorXd& knots,
                    std::vector<Moment>* moments) const {
    const Vec2 old_hand = arm_.hand(now);
    const double link2_angle = now.shoulder + now.elbow;
    const Vec2 along = -Vec2(std::cos(link2_angle), std::sin(link2_angle));
    double stray = 0.0, slid = 0.0, too_high = 0.0;
    const int steps = static_cast<int>(std::lround((knots_ - 1) * knot_gap_ / step_));
    for (int i = 0; i < steps && slid < arm_.link2; ++i) {
        const double angle = now.shoulder, speed = now.shoulder_speed;
        const double accel = arm_.step(now, torque_at(knots, i * step_), step_);
        if (moments) {
            moments->push_back({angle, speed, accel});
        }
        const Vec2 away = arm_.hand(now) - old_hand;
        slid = away.dot(along);
        stray = std::max(stray, (away - std::max(slid, 0.0) * along).norm());
        too_high = std::max(too_high, now.shoulder - highest_);
    }
    const double left = std::max(arm_.link2 - slid, 0.0);
    return {stray + unfinished_cost_ * left + too_high_cost_ * too_high, left <= 0.0};
}

bool Whip::plan(const ArmState& state) {
    const FlatArm::State start{state.q(kShoulder), state.q(kElbowPitch), state.dq(kShoulder),
                               state.dq(kElbowPitch)};
    std::mt19937 random;
    std::normal_distribution<double> bell;
    // cross-entropy search: try torques around the average, then average the best ones
    Eigen::VectorXd middle = Eigen::VectorXd::Constant(knots_, limit_ / 2.0);
    Eigen::VectorXd spread = Eigen::VectorXd::Constant(knots_, first_spread_);
    Eigen::VectorXd best = middle;
    double best_cost = fly(start, best, nullptr).cost;
    std::vector<std::pair<double, Eigen::VectorXd>> tries(tries_);
    for (int round = 0; round < rounds_; ++round) {
        for (auto& [cost, knots] : tries) {
            knots = middle + spread.cwiseProduct(Eigen::VectorXd::NullaryExpr(
                                 knots_, [&] { return bell(random); }));
            knots = knots.cwiseMax(-limit_).cwiseMin(limit_);
            cost = fly(start, knots, nullptr).cost;
        }
        std::partial_sort(tries.begin(), tries.begin() + kept_, tries.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        if (tries.front().first < best_cost) {
            std::tie(best_cost, best) = tries.front();
        }
        middle.setZero();
        for (int i = 0; i < kept_; ++i) middle += tries[i].second / kept_;
        spread.setZero();
        for (int i = 0; i < kept_; ++i) spread += (tries[i].second - middle).cwiseAbs2() / kept_;
        spread = spread.cwiseSqrt().cwiseMax(last_spread_);
    }
    moments_.clear();
    const Try chosen = fly(start, best, &moments_);
    stray_ = chosen.finished ? chosen.cost : 0.0;
    if (!chosen.finished) {
        moments_.clear();
    }
    return !moments_.empty();
}

Whip::Moment Whip::at(double elapsed) const {
    // CONTRACT
    if (moments_.empty()) {
        throw std::logic_error("there is no whip planned");
    }
    const double place = std::clamp(elapsed / step_, 0.0, moments_.size() - 1.0);
    const auto before = static_cast<std::size_t>(place);
    const auto after = std::min(before + 1, moments_.size() - 1);
    const double share = place - before;
    const Moment &a = moments_[before], &b = moments_[after];
    // the torque is held for a whole step, so the acceleration is too
    return {a.angle + share * (b.angle - a.angle), a.speed + share * (b.speed - a.speed), a.accel};
}

}  // namespace elbow
