/**
 * joint_reader.hpp
 * What:  Puts the joints of a ROS message into our own order.
 * Core:  read_joints
 * Shell: none
 */
#pragma once

#include <algorithm>
#include <array>
#include <sensor_msgs/msg/joint_state.hpp>
#include <stdexcept>
#include <string>

#include "controllers/shared/types.hpp"

namespace elbow {

constexpr std::size_t kJointCount = 4;

/**
 * Purpose:    Angles and speeds in the order base, shoulder, elbow_pitch, elbow_side.
 * Input:      message from /joint_states, in any order.
 * Output:     ArmState, rad and rad/s.
 * Complexity: O(joints).
 * Hazards:    std::invalid_argument if one of our joints is missing.
 */
inline ArmState read_joints(const sensor_msgs::msg::JointState& message) {
    static const std::array<std::string, kJointCount> names = {"base", "shoulder", "elbow_pitch",
                                                               "elbow_side"};
    ArmState out;
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const auto found = std::find(message.name.begin(), message.name.end(), names[i]);
        // CONTRACT
        if (found == message.name.end()) {
            throw std::invalid_argument("/joint_states has no joint called " + names[i]);
        }
        const auto at = static_cast<std::size_t>(found - message.name.begin());
        out.q(static_cast<Eigen::Index>(i)) = message.position.at(at);
        out.dq(static_cast<Eigen::Index>(i)) = message.velocity.at(at);
    }
    return out;
}

}  // namespace elbow
