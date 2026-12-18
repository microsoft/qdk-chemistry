// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <tuple>
#include <vector>

namespace qdk::chemistry::utils {

/**
 * @brief Synthesize a dense real isometry with cosine-sine decompositions.
 *
 * The circuit acts on an input register with N = num_input_states basis
 * states and on 0, 1 or 2 ancillary qubits that start in |0>. Row q * N + b of
 * the isometry M is the basis state with the input register in |b>, and
 * column a is the output for the input |a>. With no ancillary qubit and a
 * square M, this synthesizes a general orthogonal matrix.
 *
 * Following Rupprecht and Wölk (arXiv:2605.28489), the circuit is B for no
 * ancillary qubit, B R_0 V for one, and B R_2 W_1 CNOT R_1 W_0 CNOT R_0 V for
 * two. V acts on the input register, each R_j rotates one ancillary qubit by
 * Ry with an angle chosen by the input state, W_0 and W_1 act on the input
 * register controlled by one ancillary qubit, and B is block diagonal over the
 * ancillary-qubit states. Each orthogonal factor is returned as Givens layers
 * D L[m-1] ... L[0]: entry (j, k) of its angle matrix is the angle with which
 * L[j] applies G = [[cos, -sin], [sin, cos]] to the pair (k, k + 1), zero if
 * idle, and D is the diagonal of its sign vector.
 *
 * @param isometry Matrix with N, 2N or 4N rows and between 1 and N orthonormal
 *   columns, realized as its polar factor.
 * @param num_input_states Number N >= 1 of basis states of the input register.
 * @param omit_right_factor Whether to leave V out, so that the circuit
 *   realizes M V^T.
 * @return Ry angles of R_0, R_1 and R_2 by row; Givens angles and signs of B,
 *   W_0, W_1 and V, padded to N, as present; and V.
 * @throws std::invalid_argument If the shape is unsupported or the matrix is
 *   not a finite isometry.
 */
std::tuple<Eigen::MatrixXd, std::vector<Eigen::MatrixXd>,
           std::vector<Eigen::VectorXd>, Eigen::MatrixXd>
dense_isometry_synthesis(const Eigen::MatrixXd& isometry,
                         Eigen::Index num_input_states,
                         bool omit_right_factor = false);

/**
 * @brief Decompose a sparse real isometry into P_r B P_c, where B is block
 * diagonal over the groups of columns that share a nonzero row.
 *
 * @param isometry Matrix with orthonormal columns and at least as many rows
 *   as columns. Duplicate entries are summed and each block is realized as
 *   its polar factor.
 * @return Target row held by each row of B, column of B holding each target
 *   column, and the Givens angles and signs of B as in
 *   dense_isometry_synthesis.
 * @throws std::invalid_argument If the matrix is empty, wider than tall, or
 *   not a finite isometry.
 */
std::tuple<std::vector<Eigen::Index>, std::vector<Eigen::Index>,
           Eigen::MatrixXd, Eigen::VectorXd>
block_sparse_isometry_synthesis(const Eigen::SparseMatrix<double>& isometry);

}  // namespace qdk::chemistry::utils
