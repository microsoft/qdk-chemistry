// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <qdk/chemistry/data/symmetry/symmetry_blocked_tensor.hpp>

namespace qdk::chemistry::utils {

/// Antisymmetrized product of a spin-resolved 1-RDM with itself, the 2-RDM of
/// a single determinant, in QDK's chemist convention:
///   F^{ss}_{pqrs} = gamma^s_{pq} gamma^s_{rs} - gamma^s_{ps} gamma^s_{rq},
///   F^{ab}_{pqrs} = gamma^a_{pq} gamma^b_{rs}.
/// Preserves restricted spin aliasing.
data::SymmetryBlockedTensor<4> factorized_two_rdm(
    const data::SymmetryBlockedTensor<2>& one_rdm);

/// Computes the spin-resolved two-body density cumulant from active-space 1-
/// and 2-RDMs, lambda = Gamma - factorized_two_rdm(gamma). Preserves
/// restricted spin aliasing (aaaa aliases bbbb, aabb independent) when both
/// inputs are spin-symmetric.
data::SymmetryBlockedTensor<4> two_body_cumulant(
    const data::SymmetryBlockedTensor<2>& one_rdm,
    const data::SymmetryBlockedTensor<4>& two_rdm);

/// Averages a 1-RDM over spin rotations:
///   gamma_bar^a = gamma_bar^b = (gamma^a + gamma^b) / 2.
/// Accepts either a spin-resolved tensor (with alpha/beta spin blocks) or a
/// spin-traced tensor carrying trivial (spinless) symmetry. For an S^2
/// eigenstate this is the equal-weight average over its M_S multiplet. Returns
/// a spin-restricted tensor.
data::SymmetryBlockedTensor<2> spin_average_one_rdm(
    const data::SymmetryBlockedTensor<2>& one_rdm);

/// Averages a 2-RDM (in QDK's chemist convention) over spin rotations:
///   Gamma_tot_{pqrs} = Gamma^{aa}_{pqrs} + Gamma^{bb}_{pqrs}
///                    + Gamma^{ab}_{pqrs} + Gamma^{ab}_{rspq},
///   Gamma_bar^{aa}_{pqrs} = Gamma_bar^{bb}_{pqrs}
///                         = (Gamma_tot_{pqrs} - Gamma_tot_{psrq}) / 6,
///   Gamma_bar^{ab}_{pqrs} = (2 Gamma_tot_{pqrs} + Gamma_tot_{psrq}) / 6.
/// Accepts either a spin-resolved tensor (with aaaa, aabb, bbbb spin blocks)
/// or a spin-traced tensor carrying trivial (spinless) symmetry. For an S^2
/// eigenstate this is the equal-weight average over its M_S multiplet. Returns
/// a restricted two-channel tensor (aaaa aliases bbbb).
data::SymmetryBlockedTensor<4> spin_average_two_rdm(
    const data::SymmetryBlockedTensor<4>& two_rdm);

}  // namespace qdk::chemistry::utils
