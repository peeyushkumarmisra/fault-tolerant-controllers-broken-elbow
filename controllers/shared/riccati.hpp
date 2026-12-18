/**
 * riccati.hpp
 * What:  Solves the Riccati equation, the shared maths behind LQR and H-infinity.
 * Core:  solve_riccati
 * Shell: none
 */
#pragma once

#include <Eigen/Dense>

namespace elbow {

/**
 * Purpose:    Finds P in  A'P + PA - P S P + Q = 0,  which gives the best feedback gains.
 * Input:      a (n, n) system. s (n, n) what the motors can do, minus what pushes can do.
 *             q (n, n) cost of errors.
 * Output:     (n, n) symmetric P that makes the arm stable.
 * Complexity: O(n^3) time, O(n^2) memory.
 * Hazards:    std::runtime_error if there is no stable solution, e.g. gamma is too small.
 */
Eigen::MatrixXd solve_riccati(const Eigen::MatrixXd& a, const Eigen::MatrixXd& s,
                              const Eigen::MatrixXd& q);

}  // namespace elbow
