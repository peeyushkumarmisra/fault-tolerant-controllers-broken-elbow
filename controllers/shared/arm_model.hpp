/**
 * arm_model.hpp
 * What:  The arm's equations of motion, worked out by Pinocchio from the URDF.
 * Core:  every function; the same inputs always give the same outputs
 * Shell: none
 */
#pragma once

#include <Eigen/Dense>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <string>

#include "controllers/shared/types.hpp"

namespace elbow {

/** One point on the arm: where it is, and how joint motion moves it. */
struct Point {
    Vec3 position = Vec3::Zero();                                                // m
    Eigen::Matrix<double, 3, 4> jacobian = Eigen::Matrix<double, 3, 4>::Zero();  // m/rad
    Vec3 drift = Vec3::Zero();  // m/s^2, acceleration left when the joints don't accelerate
};

/** The arm as a straight-line model around one pose: dx = A x + B torque, x = (angles, speeds). */
struct LinearArm {
    Eigen::Matrix<double, 8, 8> a;
    Eigen::Matrix<double, 8, 4> b;
};

class ArmModel {
  public:
    /**
     * Purpose:    Loads the same arm that Gazebo shows.
     * Input:      urdf_xml, the URDF text. gravity in m/s^2, positive.
     * Output:     None.
     * Complexity: O(text length).
     * Hazards:    std::invalid_argument if the URDF does not have exactly our four joints.
     */
    ArmModel(const std::string& urdf_xml, double gravity);

    /**
     * Purpose:    How hard each joint is to speed up, M(q).
     * Input:      q (4,) rad.
     * Output:     (4, 4) kg m^2, symmetric.
     * Complexity: O(1).
     * Hazards:    Not safe to call from two threads at once (shared workspace).
     */
    Mat4 inertia(const Vec4& q) const;

    /**
     * Purpose:    Torque needed just to carry the weight and the swinging forces, h(q, dq).
     * Input:      q (4,) rad. dq (4,) rad/s.
     * Output:     (4,) N m.
     * Complexity: O(1).
     * Hazards:    As inertia.
     */
    Vec4 bias(const Vec4& q, const Vec4& dq) const;

    /**
     * Purpose:    Swinging forces as a matrix, C(q, dq), for adaptive and backstepping.
     * Input:      q (4,) rad. dq (4,) rad/s.
     * Output:     (4, 4) N m s.
     * Complexity: O(1).
     * Hazards:    As inertia.
     */
    Mat4 coriolis(const Vec4& q, const Vec4& dq) const;

    /**
     * Purpose:    What the arm does under a torque: the simulator's side of the equations.
     * Input:      q, dq as above. torque (4,) N m.
     * Output:     (4,) rad/s^2.
     * Complexity: O(1).
     * Hazards:    As inertia.
     */
    Vec4 accelerate(const Vec4& q, const Vec4& dq, const Vec4& torque) const;

    /**
     * Purpose:    The hand, and the elbow ball, for learning extra weight at either one.
     * Input:      q, dq as above.
     * Output:     Point with position, Jacobian and drift, in world directions.
     * Complexity: O(1).
     * Hazards:    As inertia.
     */
    Point hand(const Vec4& q, const Vec4& dq) const;
    Point elbow(const Vec4& q, const Vec4& dq) const;

    /**
     * Purpose:    Straight-line model around a resting pose, for LQR and H-infinity.
     * Input:      q (4,) rad. friction N m s, a little joint friction.
     * Output:     LinearArm, 8 states and 4 torques.
     * Complexity: O(1); 8 evaluations of the equations.
     * Hazards:    Only trustworthy close to q.
     */
    LinearArm linearise(const Vec4& q, double friction) const;

  private:
    Eigen::VectorXd to_pinocchio(const Vec4& q) const;
    Point point(const Vec4& q, const Vec4& dq, pinocchio::FrameIndex frame) const;

    pinocchio::Model model_;
    mutable pinocchio::Data data_;
    pinocchio::FrameIndex hand_;
    pinocchio::FrameIndex elbow_;
};

/**
 * Purpose:    Torque that gives base and shoulder a wanted acceleration while the elbow hangs
 *             loose. It counts in how the dead link pulls back.
 * Input:      inertia (4, 4), bias (4,), from the arm model. accel (2,) rad/s^2.
 * Output:     (2,) N m for base and shoulder.
 * Complexity: O(1).
 * Hazards:    Assumes both elbow torques are exactly 0.
 */
Vec2 loose_elbow_torque(const Mat4& inertia, const Vec4& bias, const Vec2& accel);

/**
 * Purpose:    Direction in which base and shoulder must speed up to brake the dead link.
 * Input:      inertia (4, 4). loose_speed (2,) rad/s, speeds of the two dead joints.
 * Output:     (2,) rad/s. Times a gain, it is an acceleration that always takes swing away.
 * Complexity: O(1).
 * Hazards:    Sideways it is weak when the elbow is straight above the base.
 */
Vec2 calming_push(const Mat4& inertia, const Vec2& loose_speed);

}  // namespace elbow
