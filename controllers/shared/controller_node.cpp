/**
 * controller_node.cpp
 * What:  Runs any of the eight C++ controllers in ROS 2. Joints and target in, torque out.
 * Core:  none; the maths lives in the controller folders
 * Shell: ControllerNode, main
 */
#include <chrono>
#include <memory>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <string>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "controllers/shared/controller.hpp"
#include "controllers/shared/joint_reader.hpp"

namespace elbow {

class ControllerNode : public rclcpp::Node {
  public:
    /**
     * Purpose:    Builds the chosen controller and connects its topics.
     * Input:      ROS parameters: controller, params_file, robot_description (the normal arm).
     * Output:     None.
     * Complexity: O(file size).
     * Hazards:    Throws if the controller does not exist.
     */
    ControllerNode() : Node("controller") {
        const Params params(declare_parameter<std::string>("params_file", ""));
        const auto model = std::make_shared<const ArmModel>(
            declare_parameter<std::string>("robot_description", ""),
            params.number("fixed.arm.gravity_m_s2"));
        pilot_.emplace(
            make_controller(declare_parameter<std::string>("controller", ""), model, params),
            RescuePath(params));
        step_ = 1.0 / params.number("fixed.control.rate_hz");

        const rclcpp::QoS newest(rclcpp::KeepLast(1));
        torque_out_ = create_publisher<std_msgs::msg::Float64MultiArray>("/arm/torque_cmd", newest);
        compute_out_ = create_publisher<std_msgs::msg::Float64>("/arm/compute_us", newest);
        joints_in_ = create_subscription<sensor_msgs::msg::JointState>(
            "/joint_states", newest,
            [this](const sensor_msgs::msg::JointState& message) { state_ = read_joints(message); });
        failed_in_ = create_subscription<std_msgs::msg::Bool>(
            "/arm/elbow_failed", newest,
            [this](const std_msgs::msg::Bool& message) { failed_ = message.data; });
        target_in_ = create_subscription<trajectory_msgs::msg::JointTrajectoryPoint>(
            "/arm/reference", newest,
            [this](const trajectory_msgs::msg::JointTrajectoryPoint& message) { act(message); });
    }

  private:
    // the referee sends one target per step, so one target means one torque
    void act(const trajectory_msgs::msg::JointTrajectoryPoint& message) {
        if (!state_) {
            return;
        }
        Target target;
        target.q = Eigen::Map<const Vec4>(message.positions.data());
        target.dq = Eigen::Map<const Vec4>(message.velocities.data());
        target.ddq = Eigen::Map<const Vec4>(message.accelerations.data());

        const double time = rclcpp::Duration(message.time_from_start).seconds();
        // a missed message means a longer step; before the run starts, time stands still
        const double dt = time > last_ ? time - last_ : step_;
        last_ = time;

        const auto start = std::chrono::steady_clock::now();
        const Vec4 torque = pilot_->command(*state_, target, failed_, dt);
        const std::chrono::duration<double, std::micro> spent =
            std::chrono::steady_clock::now() - start;

        std_msgs::msg::Float64MultiArray out;
        out.data.assign(torque.begin(), torque.end());
        torque_out_->publish(out);
        std_msgs::msg::Float64 time_out;
        time_out.data = spent.count();
        compute_out_->publish(time_out);
    }

    std::optional<Pilot> pilot_;
    std::optional<ArmState> state_;
    bool failed_ = false;
    double step_ = 0.0;
    double last_ = 0.0;

    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr torque_out_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr compute_out_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_in_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr failed_in_;
    rclcpp::Subscription<trajectory_msgs::msg::JointTrajectoryPoint>::SharedPtr target_in_;
};

}  // namespace elbow

/**
 * Purpose:    Starts one C++ controller.
 * Input:      argc, argv from ROS 2.
 * Output:     0 at the end.
 * Complexity: O(run time).
 * Hazards:    None.
 */
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<elbow::ControllerNode>());
    rclcpp::shutdown();
    return 0;
}
