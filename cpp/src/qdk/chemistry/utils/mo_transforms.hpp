// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <functional>
#include <span>
#include <vector>

namespace qdk::chemistry::utils {

using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// Chemist aaaa, aabb and bbbb two-body blocks (pq|rs), stored flat in C
/// order (index = ((p*norb + q)*norb + r)*norb + s), which may alias.
using TwoBodyBlocks =
    std::array<std::reference_wrapper<const Eigen::VectorXd>, 3>;

/// Adds the Coulomb and exchange contributions of per-spin 1-RDMs `density`
/// supported on `orbitals` to `base`:
/// F^s_pq = base^s_pq + sum_t sum_{ab} D^t_ab (pq|u_a u_b)^st
///                    - sum_{ab} D^s_ab (p u_a|u_b q)^ss.
/// `spin_free` input has identical integral spin blocks and equal alpha and
/// beta densities; only the alpha block is computed and copied to both returned
/// matrices.
std::array<Eigen::MatrixXd, 2> generalized_fock_matrices(
    std::array<Eigen::MatrixXd, 2> base, const TwoBodyBlocks& two_body,
    const std::vector<int>& orbitals,
    const std::array<Eigen::MatrixXd, 2>& density, int norb, bool spin_free);

struct SemicanonicalRotation {
  Eigen::MatrixXd matrix;
  std::vector<bool> block_rotated;

  bool rotated() const {
    return std::ranges::find(block_rotated, true) != block_rotated.end();
  }
};

/// Block-diagonal orthogonal rotation that diagonalizes each block of the
/// symmetric Fock matrix. Blocks contain spatial-orbital indices and must be
/// disjoint. Blocks whose off-diagonal elements do not exceed `tolerance` in
/// magnitude are left unchanged.
SemicanonicalRotation semicanonical_rotation(
    const Eigen::MatrixXd& fock, const std::vector<std::vector<int>>& blocks,
    double tolerance);

/// Applies each square matrix in `rotations` to the leading axis of a
/// row-major tensor of `size` elements, moving that axis to the end on each
/// pass: T'_{i_0...i_{k-1}} = sum U^(0)_{a_0 i_0} ... T_{a_0...a_{k-1}}.
/// `input` and `output` may alias.
void rotate_axes(const double* input, double* output, Eigen::Index size,
                 std::span<const Eigen::MatrixXd* const> rotations);

/// Transform h' = U^T h U for new orbitals C' = C U.
Eigen::MatrixXd rotate_one_body(const Eigen::MatrixXd& one_body,
                                const Eigen::MatrixXd& rotation);

/// Transform chemist integrals (pq|rs)' = U_ap U_bq V_cr V_ds (ab|cd), where
/// U = `first_pair` and V = `second_pair`; they differ for an aabb block when
/// alpha and beta orbitals differ.
Eigen::VectorXd rotate_two_body(const Eigen::VectorXd& two_body,
                                const Eigen::MatrixXd& first_pair,
                                const Eigen::MatrixXd& second_pair, int norb);

}  // namespace qdk::chemistry::utils
