// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

// DSRG-MRPT2 downfolding kernel.
//
// Inputs: per-spin one-body blocks, chemist aaaa, aabb and bbbb two-body
// blocks (pq|rs) and reference RDMs in QDK's chemist convention, stored flat
// in C-order (index = ((p*norb + q)*norb + r)*norb + s). The output Operator
// is physicist.
//
// References:
//   Kutzelnigg & Mukherjee, J. Chem. Phys. 107, 432 (1997)    [generalized
//     normal ordering]
//   Evangelista, J. Chem. Phys. 141, 054109 (2014)            [DSRG flow
//     parameter s]
//   Li & Evangelista, J. Chem. Theory Comput. 11, 2097 (2015) [DSRG-MRPT2]
//   Li & Evangelista, J. Chem. Phys. 146, 124132 (2017);
//     Erratum 148, 079902 (2018)                              [second-order
//     DSRG effective Hamiltonian]
//   Li & Evangelista, J. Chem. Phys. 155, 114111 (2021)       [spin-free
//     M_S-averaged MR-DSRG]

#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <qdk/chemistry/data/symmetry/symmetry_blocked_tensor.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <utility>
#include <vector>

#include "../sequant_evaluation.hpp"

namespace qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail {

inline Eigen::Index n4(Eigen::Index n) {
  const auto u = static_cast<std::size_t>(n);
  return static_cast<Eigen::Index>(utils::tensor_size({u, u, u, u}));
}

/// Scalar, one- and two-body operator over the active spatial orbitals.
using Operator = sequant_evaluation::SpinBlockedOperator;

/// Extremes over the excitation channels whose coupling exceeds roundoff: the
/// smallest |gap| and the largest |amplitude|.
struct Diagnostics {
  double min_gap = std::numeric_limits<double>::infinity();
  double max_amplitude = 0;

  void merge(const Diagnostics& other);
};

struct DownfoldResult {
  Operator op;
  Diagnostics diagnostics;
};

/// Core, active and virtual window orbitals.
using Roles = std::array<std::vector<int>, 3>;

/// DSRG-PT2 operator over the active spatial orbitals `roles[1]`, in the order
/// of the reference densities. Without the active 1- and 2-RDMs `rdms` it is
/// the bare operator. `spin_free` input has identical integral spin blocks and
/// spin-symmetric reference densities.
DownfoldResult downfold(
    const data::SymmetryBlockedTensor<2>& one_body,
    const data::SymmetryBlockedTensor<4>& two_body, double core_energy,
    const std::optional<std::pair<data::SymmetryBlockedTensor<2>,
                                  data::SymmetryBlockedTensor<4>>>& rdms,
    const Roles& roles, double flow, bool spin_free);

}  // namespace qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail
