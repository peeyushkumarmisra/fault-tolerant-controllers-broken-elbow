/**
 * arm_model.cpp
 * What:  The arm's equations of motion, worked out by Pinocchio from the URDF.
 * Core:  every function
 * Shell: none
 */
#include "controllers/shared/arm_model.hpp"

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <stdexcept>

namespace elbow {

namespace {

const char* const kJointNames[] = {"base", "shoulder", "elbow_pitch", "elbow_side"};
constexpr int kJoints = 4;

pinocchio::Model load(const std::string& urdf_xml) {
    pinocchio::Model model;
    pinocchio::urdf::buildModelFromXML(urdf_xml, model);
    // CONTRACT
    if (model.nv != kJoints) {
        throw std::invalid_argument("the arm needs exactly four moving joints");
    }
    for (int i = 0; i < kJoints; ++i) {
        if (model.names[i + 1] != kJointNames[i]) {
            throw std::invalid_argument("joint order must be base, shoulder, elbow_pitch, side");
        }
    }
    return model;
}

}  // namespace

ArmModel::ArmModel(const std::string& urdf_xml, double gravity)
    : model_(load(urdf_xml)),
      data_(model_),
      hand_(model_.getFrameId("hand")),
      elbow_(model_.getFrameId("elbow_ball")) {
    model_.gravity.linear(Vec3(0.0, 0.0, -gravity));
}

Eigen::VectorXd ArmModel::to_pinocchio(const Vec4& q) const {
    return pinocchio::integrate(model_, pinocchio::neutral(model_), q);
}

Mat4 ArmModel::inertia(const Vec4& q) const {
    pinocchio::crba(model_, data_, to_pinocchio(q));
    const Mat4 upper = data_.M.triangularView<Eigen::Upper>();
    return upper.selfadjointView<Eigen::Upper>();
}

Vec4 ArmModel::bias(const Vec4& q, const Vec4& dq) const {
    return pinocchio::nonLinearEffects(model_, data_, to_pinocchio(q), dq);
}

Mat4 ArmModel::coriolis(const Vec4& q, const Vec4& dq) const {
    return pinocchio::computeCoriolisMatrix(model_, data_, to_pinocchio(q), dq);
}

Vec4 ArmModel::accelerate(const Vec4& q, const Vec4& dq, const Vec4& torque) const {
    return pinocchio::aba(model_, data_, to_pinocchio(q), dq, torque);
}

Point ArmModel::point(const Vec4& q, const Vec4& dq, pinocchio::FrameIndex frame) const {
    const Eigen::VectorXd full_q = to_pinocchio(q);
    Eigen::Matrix<double, 6, kJoints> jacobian = Eigen::Matrix<double, 6, kJoints>::Zero();
    pinocchio::computeFrameJacobian(model_, data_, full_q, frame, pinocchio::LOCAL_WORLD_ALIGNED,
                                    jacobian);
    pinocchio::forwardKinematics(model_, data_, full_q, dq, Vec4::Zero().eval());
    pinocchio::updateFramePlacements(model_, data_);

    Point out;
    out.position = data_.oMf[frame].translation();
    out.jacobian = jacobian.topRows<3>();
    out.drift = pinocchio::getFrameClassicalAcceleration(model_, data_, frame,
                                                         pinocchio::LOCAL_WORLD_ALIGNED)
                    .linear();
    return out;
}

Point ArmModel::hand(const Vec4& q, const Vec4& dq) const { return point(q, dq, hand_); }

Point ArmModel::elbow(const Vec4& q, const Vec4& dq) const { return point(q, dq, elbow_); }

LinearArm ArmModel::linearise(const Vec4& q, double friction) const {
    const Mat4 inverse = inertia(q).inverse();
    Mat4 stiffness = Mat4::Zero();
    // exact slope of the weight torque, so no step size to pick
    Eigen::MatrixXd slope = Eigen::MatrixXd::Zero(kJoints, kJoints);
    pinocchio::computeGeneralizedGravityDerivatives(model_, data_, to_pinocchio(q), slope);
    stiffness = slope;

    LinearArm out;
    out.a.setZero();
    out.b.setZero();
    out.a.topRightCorner<kJoints, kJoints>().setIdentity();
    out.a.bottomLeftCorner<kJoints, kJoints>() = -inverse * stiffness;
    out.a.bottomRightCorner<kJoints, kJoints>() = -friction * inverse;
    out.b.bottomRows<kJoints>() = inverse;
    return out;
}

Vec2 loose_elbow_torque(const Mat4& inertia, const Vec4& bias, const Vec2& accel) {
    const Mat2 loose = inertia.bottomRightCorner<2, 2>();
    const Mat2 link = inertia.topRightCorner<2, 2>() * loose.inverse();
    const Mat2 felt = inertia.topLeftCorner<2, 2>() - link * inertia.bottomLeftCorner<2, 2>();
    return felt * accel + bias.head<2>() - link * bias.tail<2>();
}

Vec2 calming_push(const Mat4& inertia, const Vec2& loose_speed) {
    const Mat2 loose = inertia.bottomRightCorner<2, 2>();
    const Mat2 pull = loose.inverse() * inertia.bottomLeftCorner<2, 2>();
    return pull.transpose() * loose_speed;
}

}  // namespace elbow
