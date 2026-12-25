/**
 * planned_pull.cpp
 * What:  LQR's own way out: LQR repeated along the motion, planned at the moment of the snap.
 * Core:  PlannedPull::plan
 * Shell: none
 */
#include "controllers/lqr/planned_pull.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace elbow {

namespace {
constexpr int kKnots = 8;     // torques per first guess
constexpr int kPowers = 4;    // rounds per guess
constexpr int kStepTime = 4;  // the time step's place in the state
constexpr double kNudge = 1e-6;
}  // namespace

PlannedPull::PlannedPull(const ArmModel& model, const Params& params)
    : arm_(model, params.number("fixed.arm.link1_length_m"),
           params.number("fixed.arm.link2_length_m")),
      limit_(params.number("fixed.arm.max_torque_nm")),
      dip_(params.number("tunable.lqr.pull.dip_rad")),
      dip_cost_(params.number("tunable.lqr.pull.dip_cost")),
      highest_(params.number("fixed.arm.shoulder_max_rad")),
      overshoot_(params.number("tunable.lqr.pull.overshoot_m")),
      away_gain_cost_(params.number("tunable.lqr.pull.follow_away_cost")),
      slid_gain_cost_(params.number("tunable.lqr.pull.follow_slid_cost")),
      speed_gain_cost_(params.number("tunable.lqr.pull.follow_speed_cost")),
      torque_gain_cost_(params.number("tunable.lqr.pull.follow_torque_cost")) {
    for (const std::string name : {"gentle", "full", "long"}) {
        const std::string place = "tunable.lqr.pull." + name;
        guesses_.push_back(
            {params.number(place + ".length_s"), params.list(place + ".torques", kKnots),
             params.list(place + ".powers", kPowers),
             static_cast<int>(params.number(place + ".steps")),
             static_cast<int>(params.number(place + ".repeats")), params.number(place + ".stray_m"),
             params.number(place + ".end_cost"), params.number(place + ".torque_cost")});
        // CONTRACT
        const Guess& guess = guesses_.back();
        if (guess.length <= 0.0 || guess.stray <= 0.0 || guess.repeats < 1 ||
            guess.steps < kKnots || guess.powers.minCoeff() < 2.0) {
            throw std::invalid_argument(place + " has a setting that is too small");
        }
    }
}

PlannedPull::Vec5 PlannedPull::step(const Vec5& now, double torque) const {
    // midpoint rule: the steps are long, so the speeds halfway count
    const double dt = now(kStepTime);
    const Vec2 first = arm_.accelerate({now(0), now(1), now(2), now(3)}, torque);
    const Vec2 speed = now.segment<2>(2) + dt / 2.0 * first;
    const Vec2 accel = arm_.accelerate(
        {now(0) + dt / 2.0 * now(2), now(1) + dt / 2.0 * now(3), speed(0), speed(1)}, torque);
    Vec5 next = now;
    next.head<2>() += dt * speed;
    next.segment<2>(2) += dt * accel;
    return next;
}

PlannedPull::Line PlannedPull::straighten(const Vec5& now, double torque) const {
    const Vec5 here = step(now, torque);
    Line out;
    for (int i = 0; i < now.size(); ++i) {
        out.a.col(i) = (step(now + kNudge * Vec5::Unit(i), torque) - here) / kNudge;
    }
    out.b = (step(now, torque + kNudge * limit_) - here) / (kNudge * limit_);
    return out;
}

PlannedPull::Offset PlannedPull::offset(const Vec5& now) const {
    const double link2_angle = now(0) + now(1);
    const Vec2 gap = arm_.hand({now(0), now(1), 0.0, 0.0}) - old_hand_;
    const Vec2 across(-along_.y(), along_.x());
    const Vec2 by_elbow = arm_.link2 * Vec2(-std::sin(link2_angle), std::cos(link2_angle));
    const Vec2 by_shoulder = by_elbow + arm_.link1 * Vec2(-std::sin(now(0)), std::cos(now(0)));
    Offset out{gap.dot(across), gap.dot(along_), Vec5::Zero(), Vec5::Zero()};
    out.away_slope.head<2>() << by_shoulder.dot(across), by_elbow.dot(across);
    out.slid_slope.head<2>() << by_shoulder.dot(along_), by_elbow.dot(along_);
    // the line starts at the old hand, so pushing past it is straying too
    if (out.slid < 0.0) {
        const double away = std::hypot(out.away, out.slid);
        out.away_slope = (out.away * out.away_slope + out.slid * out.slid_slope) / away;
        out.away = away;
    }
    return out;
}

double PlannedPull::worst_away(const Flight& flight) const {
    double worst = 0.0;
    for (const Vec5& state : flight.states) {
        worst = std::max(worst, std::abs(offset(state).away));
    }
    return worst;
}

double PlannedPull::cost(const Flight& flight, const Aim& aim) const {
    double sum = 0.0;
    for (std::size_t i = 0; i < flight.torques.size(); ++i) {
        const double share = flight.torques[i] / limit_;
        const double dip = std::max(lowest_ - flight.states[i + 1](0), 0.0);
        sum += std::pow(std::abs(offset(flight.states[i + 1]).away) / aim.stray, aim.power) +
               aim.torque_cost * share * share + dip_cost_ * dip * dip;
    }
    const double left = arm_.link2 + overshoot_ - offset(flight.states.back()).slid;
    return sum / static_cast<double>(flight.torques.size()) + aim.end_cost * left * left;
}

PlannedPull::Flight PlannedPull::first_flight(const Vec4& start, const Guess& guess) const {
    Flight out;
    Vec5 now;
    now << start, guess.length / guess.steps;
    out.states.push_back(now);
    for (int i = 0; i < guess.steps; ++i) {
        const double place = static_cast<double>(i) / (guess.steps - 1) * (kKnots - 1);
        const int before = std::min(static_cast<int>(place), kKnots - 2);
        const double share = guess.torques(before) +
                             (place - before) * (guess.torques(before + 1) - guess.torques(before));
        out.torques.push_back(std::clamp(share, -1.0, 1.0) * limit_);
        out.states.push_back(step(out.states.back(), out.torques.back()));
    }
    return out;
}

void PlannedPull::improve(Flight& flight, const Aim& aim) const {
    constexpr double kLongestChange = 0.1;  // of the time step, per repeat
    constexpr double kFirstCaution = 1e-3, kLess = 0.2, kMore = 10.0;
    constexpr int kTries = 7;
    constexpr double kShorter = 0.4, kGoodEnough = 1e-3;
    const std::size_t steps = flight.torques.size();
    const double each = 1.0 / static_cast<double>(steps);
    std::vector<double> change(steps);
    std::vector<Row5> gains(steps);
    std::vector<Line> lines(steps);
    Flight next = flight;
    flight.cost = cost(flight, aim);
    double caution = 0.0;
    bool moved = true;
    for (int repeat = 0; repeat < aim.repeats; ++repeat) {
        if (moved) {
            for (std::size_t i = 0; i < steps; ++i) {
                lines[i] = straighten(flight.states[i], flight.torques[i]);
            }
        }
        // LQR backwards: slope and curve of the cost still to come
        const Offset end = offset(flight.states[steps]);
        const double left = arm_.link2 + overshoot_ - end.slid;
        Vec5 slope = -2.0 * aim.end_cost * left * end.slid_slope;
        Mat5 curve = 2.0 * aim.end_cost * end.slid_slope * end.slid_slope.transpose();
        for (std::size_t i = steps; i-- > 0;) {
            const Offset at = offset(flight.states[i + 1]);
            const double share = std::abs(at.away) / aim.stray;
            const double pull = each * aim.power * std::pow(share, aim.power - 1.0) / aim.stray;
            const double bend = each * aim.power * (aim.power - 1.0) *
                                std::pow(share, aim.power - 2.0) / (aim.stray * aim.stray);
            slope += std::copysign(pull, at.away) * at.away_slope;
            curve += bend * at.away_slope * at.away_slope.transpose();
            const double dip = lowest_ - flight.states[i + 1](0);
            if (dip > 0.0) {
                slope(0) -= 2.0 * each * dip_cost_ * dip;
                curve(0, 0) += 2.0 * each * dip_cost_;
            }

            const Line& line = lines[i];
            const double torque = flight.torques[i];
            const double effort = 2.0 * each * aim.torque_cost / (limit_ * limit_);
            const Row5 cross = line.b.transpose() * curve * line.a;
            const double push = effort * torque + line.b.dot(slope);
            const double stiff = (effort + line.b.dot(curve * line.b)) * (1.0 + caution);
            const double wanted = -push / stiff;
            change[i] = std::clamp(wanted, -limit_ - torque, limit_ - torque);
            // a motor at its limit can't react
            gains[i] = -cross / stiff;
            if (change[i] != wanted) gains[i].setZero();
            slope =
                (line.a.transpose() * slope + gains[i].transpose() * (stiff * change[i] + push) +
                 cross.transpose() * change[i])
                    .eval();
            curve = (line.a.transpose() * curve * line.a + stiff * gains[i].transpose() * gains[i] +
                     gains[i].transpose() * cross + cross.transpose() * gains[i])
                        .eval();
        }
        const double step_time = flight.states[0](kStepTime);
        const double longer =
            std::clamp(-slope(kStepTime) / (std::abs(curve(kStepTime, kStepTime)) * (1 + caution) +
                                            std::numeric_limits<double>::min()),
                       -kLongestChange * step_time, kLongestChange * step_time);
        // forwards: fly the better motion, with smaller changes if it turns out worse
        moved = false;
        double size = 1.0;
        for (int i = 0; i < kTries && !moved; ++i, size *= kShorter) {
            next.states[0](kStepTime) = step_time + size * longer;
            for (std::size_t j = 0; j < steps; ++j) {
                next.torques[j] = std::clamp(flight.torques[j] + size * change[j] +
                                                 gains[j].dot(next.states[j] - flight.states[j]),
                                             -limit_, limit_);
                next.states[j + 1] = step(next.states[j], next.torques[j]);
            }
            next.cost = cost(next, aim);
            moved = next.cost < flight.cost;
        }
        if (moved) {
            const bool done = flight.cost - next.cost < kGoodEnough * flight.cost;
            std::swap(flight, next);
            if (done) return;
            caution = caution > kNudge ? caution * kLess : 0.0;
        } else {
            caution = std::max(caution * kMore, kFirstCaution);
        }
    }
}

bool PlannedPull::plan(const ArmState& state) {
    const Vec4 start(state.q(kShoulder), state.q(kElbowPitch), state.dq(kShoulder),
                     state.dq(kElbowPitch));
    old_hand_ = arm_.hand({start(0), start(1), start(2), start(3)});
    along_ = -Vec2(std::cos(start(0) + start(1)), std::sin(start(0) + start(1)));
    lowest_ = start(0) - dip_;
    moments_.clear();
    stray_ = std::numeric_limits<double>::infinity();
    Flight best;
    const auto keep_if_best = [&](const Flight& flight) {
        const double stray = worst_away(flight);
        const bool back = offset(flight.states.back()).slid >= arm_.link2;
        const bool inside = std::all_of(
            flight.states.begin(), flight.states.end(),
            [&](const Vec5& now) { return now(0) > lowest_ - dip_ && now(0) < highest_; });
        if (back && inside && stray < stray_) {
            stray_ = stray;
            best = flight;
        }
        return std::max(stray, kNudge);
    };
    for (const Guess& guess : guesses_) {
        Flight flight = first_flight(start, guess);
        keep_if_best(flight);
        Aim aim{0.0, guess.stray, guess.end_cost, guess.torque_cost, guess.repeats};
        for (const double power : guess.powers) {
            aim.power = power;
            improve(flight, aim);
            aim.stray = keep_if_best(flight);
        }
    }
    if (best.torques.empty()) {
        stray_ = 0.0;
        return false;
    }
    follow(best);
    return true;
}

void PlannedPull::follow(const Flight& flight) {
    step_ = flight.states[0](kStepTime);
    const auto value = [this](const Vec5& now) {
        const Offset at = offset(now);
        const Vec4 away = at.away_slope.head<4>(), slid = at.slid_slope.head<4>();
        const Vec4 speeds(0.0, 0.0, speed_gain_cost_, speed_gain_cost_);
        return Mat4(away_gain_cost_ * away * away.transpose() +
                    slid_gain_cost_ * slid * slid.transpose() + Mat4(speeds.asDiagonal()));
    };
    Mat4 curve = step_ * value(flight.states.back());
    moments_.resize(flight.torques.size());
    for (std::size_t i = moments_.size(); i-- > 0;) {
        const Line line = straighten(flight.states[i], flight.torques[i]);
        const Mat4 a = line.a.topLeftCorner<4, 4>();
        const Vec4 b = line.b.head<4>();
        const double stiff = step_ * torque_gain_cost_ + b.dot(curve * b);
        const Vec4 cross = a.transpose() * curve * b;
        moments_[i] = {flight.states[i].head<4>(), flight.torques[i], cross / stiff};
        curve = (step_ * value(flight.states[i]) + a.transpose() * curve * a -
                 cross * cross.transpose() / stiff)
                    .eval();
    }
}

PlannedPull::Moment PlannedPull::at(double elapsed) const {
    // CONTRACT
    if (moments_.empty()) {
        throw std::logic_error("there is no pull planned");
    }
    const double place = std::clamp(elapsed / step_, 0.0, moments_.size() - 1.0);
    const auto before = static_cast<std::size_t>(place);
    const auto after = std::min(before + 1, moments_.size() - 1);
    const Moment &a = moments_[before], &b = moments_[after];
    // the torque is held for a whole step
    return {a.state + (place - before) * (b.state - a.state), a.torque, a.gain};
}

}  // namespace elbow
