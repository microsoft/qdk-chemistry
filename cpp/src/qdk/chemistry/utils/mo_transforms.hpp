// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <cstddef>
#include <qdk/chemistry/data/symmetry/symmetry_blocked_tensor.hpp>
#include <vector>

namespace qdk::chemistry::utils {

/// Builds the generalized MO Fock matrix from one-body integrals, chemist
/// two-body integrals (pq|rs), and a per-spin 1-RDM:
///   F^s_pq = h^s_pq + sum_{t,rs} D^t_rs (pq|rs)^st
///                   - sum_{rs}   D^s_rs (pr|sq)^ss.
/// Each returned spin block is symmetrized. Preserves restricted spin aliasing
/// when all three inputs are spin-restricted.
data::SymmetryBlockedTensor<2> generalized_fock_matrix(
    const data::SymmetryBlockedTensor<2>& one_body,
    const data::SymmetryBlockedTensor<4>& two_body,
    const data::SymmetryBlockedTensor<2>& one_rdm);

/// Builds the block-diagonal orthogonal matrix U that diagonalizes each
/// orbital block of a symmetric Fock matrix (for each spin sector). Blocks
/// contain disjoint orbital indices; blocks whose maximum off-diagonal
/// magnitude does not exceed `tolerance` are left as identity. Preserves
/// restricted spin aliasing when `fock` is spin-restricted.
data::SymmetryBlockedTensor<2> semicanonical_rotation(
    const data::SymmetryBlockedTensor<2>& fock,
    const std::vector<std::vector<std::size_t>>& blocks,
    double tolerance = 0.0);

/// Transforms a rank-2 spin-blocked MO tensor (one-body integrals, Fock
/// matrix, or 1-RDM) by a rank-2 spin-blocked transformation matrix U
/// (norb_old x norb_new): M'^s = U^s^T M^s U^s for each spin sector s.
/// Preserves restricted spin aliasing when both inputs are spin-restricted.
data::SymmetryBlockedTensor<2> transform_one_body(
    const data::SymmetryBlockedTensor<2>& one_body,
    const data::SymmetryBlockedTensor<2>& rotation);

/// Transforms a rank-4 spin-blocked MO tensor in chemist order (pq|rs) by a
/// rank-2 spin-blocked transformation matrix U (norb_old x norb_new):
///   (pq|rs)'^{st} = sum_{abcd} U^s_ap U^s_bq U^t_cr U^t_ds (ab|cd)^{st}.
/// Handles restricted (single-channel and two-channel) and unrestricted
/// (aaaa, aabb, bbbb) tensors. Preserves restricted spin aliasing when both
/// inputs are spin-restricted.
data::SymmetryBlockedTensor<4> transform_two_body(
    const data::SymmetryBlockedTensor<4>& two_body,
    const data::SymmetryBlockedTensor<2>& rotation);

}  // namespace qdk::chemistry::utils
