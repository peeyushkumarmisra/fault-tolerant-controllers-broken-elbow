/**
 * referee_node.cpp
 * What:  The referee in Gazebo. It tells the arm what to draw, kills the elbow on time, passes
 *        every torque through the gate, and writes the log.
 * Core:  none; the rules live in figure8, gate and run_log
 * Shell: RefereeNode, main
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <string>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "arena/figure8.hpp"
#include "arena/gate.hpp"
#include "arena/run_log.hpp"
#include "controllers/shared/arm_model.hpp"
#include "controllers/shared/joint_reader.hpp"

namespace elbow {

class RefereeNode : public rclcpp::Node {
  public:
    /**
     * Purpose:    Reads the scenario and connects all topics.
     * Input:      ROS parameters: params_file, robot_description, results, controller,
     *             scenario, snap.
     * Output:     None.
     * Complexity: O(file size).
     * Hazards:    Throws if a parameter is missing or the snap does not exist.
     */
    RefereeNode()
        : Node("referee"),
          params_(declare_parameter<std::string>("params_file", "")),
          arm_(declare_parameter<std::string>("robot_description", ""),
               params_.number("fixed.arm.gravity_m_s2")),
          figure8_(params_),
          push_(params_),
          results_(declare_parameter<std::string>("results", "results")),
          limit_(params_.number("fixed.arm.max_torque_nm")),
          spring_(params_.number("fixed.control.hold_spring")),
          brake_(params_.number("fixed.control.hold_brake")),
          step_(1.0 / params_.number("fixed.control.rate_hz")),
          log_every_(static_cast<int>(params_.number("fixed.scoring.log_every_steps"))) {
        label_.controller = declare_parameter<std::string>("controller", "");
        label_.scenario = declare_parameter<std::string>("scenario", "");
        label_.snap = declare_parameter<std::string>("snap", "");
        pushed_ = label_.scenario == "disturbed";
        if (label_.scenario == "elbow_failure") {
            snap_time_ = figure8_.snap_time(label_.snap);
            end_time_ = snap_time_ + params_.number("fixed.scenarios.after_snap_s");
        } else {
            label_.snap.clear();
            end_time_ = params_.number("fixed.scenarios.healthy_run_s");
        }

        const rclcpp::QoS newest(rclcpp::KeepLast(1));
        target_out_ =
            create_publisher<trajectory_msgs::msg::JointTrajectoryPoint>("/arm/reference", newest);
        failed_out_ = create_publisher<std_msgs::msg::Bool>("/arm/elbow_failed", newest);
        given_out_ =
            create_publisher<std_msgs::msg::Float64MultiArray>("/arm/torque_applied", newest);
        motors_out_ =
            create_publisher<std_msgs::msg::Float64MultiArray>("/torque/commands", newest);
        asked_in_ = create_subscription<std_msgs::msg::Float64MultiArray>(
            "/arm/torque_cmd", newest,
            [this](const std_msgs::msg::Float64MultiArray& message) { take_asked(message); });
        compute_in_ = create_subscription<std_msgs::msg::Float64>(
            "/arm/compute_us", newest, [this](const std_msgs::msg::Float64& message) {
                compute_total_ += message.data;
                compute_worst_ = std::max(compute_worst_, message.data);
                ++compute_count_;
            });
        joints_in_ = create_subscription<sensor_msgs::msg::JointState>(
            "/joint_states", newest,
            [this](const sensor_msgs::msg::JointState& message) { on_joints(message); });
    }

  private:
    void take_asked(const std_msgs::msg::Float64MultiArray& message) {
        // CONTRACT
        if (message.data.size() != kJointCount) {
            throw std::invalid_argument("/arm/torque_cmd needs four numbers");
        }
        asked_ = Eigen::Map<const Vec4>(message.data.data());
        ready_ = true;
    }

    // one control step; Gazebo sends the joints once per physics step
    void on_joints(const sensor_msgs::msg::JointState& message) {
        const ArmState state = read_joints(message);
        const double stamp = rclcpp::Time(message.header.stamp).seconds();
        if (!ready_) {
            hold(state);
            start_ = stamp;
            last_ = stamp;
            return;
        }
        const double gap = stamp - last_;
        last_ = stamp;
        if (gap > kSlowSteps * step_ && !warned_) {
            warned_ = true;
            RCLCPP_WARN(get_logger(), "joint states are too slow: %.4f s apart", gap);
        }
        const double time = stamp - start_;
        const bool failed = time >= snap_time_;
        if (failed && !announced_) {
            announced_ = true;
            RCLCPP_INFO(get_logger(), "SNAP at %.3f s: both elbow motors are dead", time);
        }

        const Target target = figure8_.at(time);
        send_target(target, time, failed);
        const Vec4 given = apply_gate(asked_, limit_, failed);
        send(*motors_out_, pushed_ ? Vec4(given + report_push(push_, time)) : given);
        send(*given_out_, given);
        keep(state, target, given, time, failed);

        if (time > end_time_ || state.dq.cwiseAbs().maxCoeff() > kRunaway) {
            finish();
        }
    }

    // keeps the arm folded until the controller is awake
    void hold(const ArmState& state) {
        const Target folded = figure8_.at(0.0);
        const Vec4 accel = spring_ * angle_error(folded.q, state.q) - brake_ * state.dq;
        const Vec4 torque = arm_.inertia(state.q) * accel + arm_.bias(state.q, state.dq);
        send(*motors_out_, apply_gate(torque, limit_, false));
        send_target(folded, 0.0, false);
    }

    void send_target(const Target& target, double time, bool failed) {
        std_msgs::msg::Bool dead;
        dead.data = failed;
        failed_out_->publish(dead);

        trajectory_msgs::msg::JointTrajectoryPoint point;
        point.positions.assign(target.q.begin(), target.q.end());
        point.velocities.assign(target.dq.begin(), target.dq.end());
        point.accelerations.assign(target.ddq.begin(), target.ddq.end());
        point.time_from_start = rclcpp::Duration::from_seconds(time);
        target_out_->publish(point);
    }

    static void send(rclcpp::Publisher<std_msgs::msg::Float64MultiArray>& out, const Vec4& torque) {
        std_msgs::msg::Float64MultiArray message;
        message.data.assign(torque.begin(), torque.end());
        out.publish(message);
    }

    void keep(const ArmState& state, const Target& target, const Vec4& given, double time,
              bool failed) {
        if (steps_++ % log_every_ != 0) {
            return;
        }
        LogRow row{time, state, target.q, asked_, given, failed, 0.0, compute_worst_};
        row.compute_us = compute_total_ / std::max(compute_count_, 1);
        log_.add(row);
        compute_total_ = 0.0;
        compute_worst_ = 0.0;
        compute_count_ = 0;
    }

    void finish() {
        RCLCPP_INFO(get_logger(), "run saved in %s", log_.save(results_, label_).c_str());
        rclcpp::shutdown();
    }

    static constexpr double kRunaway = 100.0;  // rad/s
    static constexpr double kSlowSteps = 5.0;

    Params params_;
    ArmModel arm_;
    Figure8 figure8_;
    Push push_;
    RunLog log_;
    RunLabel label_;
    std::string results_;
    double limit_, spring_, brake_, step_;
    int log_every_;
    double snap_time_ = INFINITY;
    double end_time_ = 0.0;
    double start_ = 0.0;
    double last_ = 0.0;
    Vec4 asked_ = Vec4::Zero();
    bool ready_ = false;
    bool pushed_ = false;
    bool announced_ = false;
    bool warned_ = false;
    int steps_ = 0;
    int compute_count_ = 0;
    double compute_total_ = 0.0;
    double compute_worst_ = 0.0;

    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectoryPoint>::SharedPtr target_out_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr failed_out_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr given_out_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr motors_out_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr asked_in_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr compute_in_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_in_;
};

}  // namespace elbow

/**
 * Purpose:    Starts the referee.
 * Input:      argc, argv from ROS 2.
 * Output:     0 when the run is over.
 * Complexity: O(run time).
 * Hazards:    Ends the whole launch when it ends.
 */
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<elbow::RefereeNode>());
    rclcpp::shutdown();
    return 0;
}
