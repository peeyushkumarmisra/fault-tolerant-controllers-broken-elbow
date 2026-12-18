/**
 * riccati.cpp
 * What:  Solves the Riccati equation, the shared maths behind LQR and H-infinity.
 * Core:  solve_riccati
 * Shell: none
 */
#include "controllers/shared/riccati.hpp"

#include <Eigen/Eigenvalues>
#include <stdexcept>

namespace elbow {

Eigen::MatrixXd solve_riccati(const Eigen::MatrixXd& a, const Eigen::MatrixXd& s,
                              const Eigen::MatrixXd& q) {
    const Eigen::Index n = a.rows();
    // CONTRACT
    if (a.cols() != n || s.rows() != n || s.cols() != n || q.rows() != n || q.cols() != n) {
        throw std::invalid_argument("solve_riccati needs square matrices of the same size");
    }
    Eigen::MatrixXd hamiltonian(2 * n, 2 * n);
    hamiltonian << a, -s, -q, -a.transpose();
    const Eigen::EigenSolver<Eigen::MatrixXd> eigen(hamiltonian);

    // the stable half of the solution space, stacked as [top; bottom]
    Eigen::MatrixXcd stable(2 * n, n);
    Eigen::Index found = 0;
    for (Eigen::Index i = 0; i < 2 * n; ++i) {
        if (eigen.eigenvalues()(i).real() < 0.0) {
            if (found < n) {
                stable.col(found) = eigen.eigenvectors().col(i);
            }
            ++found;
        }
    }
    if (found != n) {
        throw std::runtime_error("Riccati: no stable solution for these costs");
    }
    const Eigen::MatrixXcd top = stable.topRows(n);
    const Eigen::MatrixXd p = (stable.bottomRows(n) * top.inverse()).real();
    const Eigen::MatrixXd symmetric = (p + p.transpose()) / 2.0;
    // NEGATIVE SPACE
    if (!symmetric.allFinite()) {
        throw std::runtime_error("Riccati: the solution is not a number");
    }
    return symmetric;
}

}  // namespace elbow
