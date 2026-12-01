// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

// Active-space RDMs and density cumulants of a CI reference state, for
// generalized normal ordering in multireference methods.
//
// Workflow: `remap_reference` validates a StateVectorContainer and rewrites
// its determinants onto a target orbital space without changing the state;
// `prepare_reference_rdms` builds its spin-resolved 1- and 2-RDMs, applies
// optional SU(2) multiplet averaging, and forms the two- and three-body
// cumulants.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace qdk::chemistry::data {
class StateVectorContainer;
}

namespace qdk::chemistry::algorithms::microsoft::reference_rdms {

/// Spin blocks of a rank-k active tensor. Block b holds the elements with b
/// beta creators and b beta annihilators, row-major over spatial orbitals with
/// creators first and alpha before beta indices on each side.
using SpinBlocks = std::vector<std::vector<double>>;

/// Active-space densities and cumulants used to normal order with respect to a
/// multireference CI state.
struct ReferenceRdms {
  SpinBlocks one, two;
  // Empty when they vanish: for a single determinant, except the two-body
  // cumulant of an open shell averaged over the spin multiplet. With
  // `spin_average`, only the blocks with beta <= rank / 2 are populated; the
  // remaining blocks follow by spin flip.
  SpinBlocks two_cumulant, three_cumulant;
};

/// Occupied orbitals of one spin as a multi-word bitmask (64 orbitals/word).
using SpinString = std::vector<std::uint64_t>;

/// Reference state validated and remapped onto a target space P.
struct MappedReference {
  std::size_t orbitals;
  // Doubly occupied orbitals of `active \ target`, in ascending order.
  std::vector<std::size_t> folded_core;
  // Nonzero determinants and signed CI coefficients over `target`.
  std::vector<std::pair<SpinString, SpinString>> determinants;
  std::vector<double> coefficients;
};

/// Validates a real, normalized determinant expansion over the orbitals
/// `active` and remaps it onto `target`, where orbitals of `embedded_core`
/// are doubly occupied and other orbitals outside `active` empty. Rejects any
/// orbital of `active \ target` that is not uniformly empty or doubly occupied
/// across the nonzero determinants.
MappedReference remap_reference(const data::StateVectorContainer& state,
                                const std::vector<std::size_t>& active,
                                const std::vector<std::size_t>& target,
                                const std::vector<std::size_t>& embedded_core);

/// Spin-resolved 1-RDM of a remapped reference over `target`.
SpinBlocks reference_one_rdm(const MappedReference& mapped);

/// Spin-resolved 1- and 2-RDMs and the two- and (when
/// `include_three_body_cumulant` is true) three-body cumulants of a remapped
/// reference. With `spin_average`, the RDMs are averaged over spin rotations
/// before the cumulants are formed (for an eigenstate of S^2 this is the
/// equal-weight average over its M_S components) and only cumulant blocks with
/// beta <= rank / 2 are built.
ReferenceRdms prepare_reference_rdms(const MappedReference& mapped,
                                     bool spin_average,
                                     bool include_three_body_cumulant = true);

/// Spin block of a creator-first element whose axes have `spins` (1 for
/// beta): its beta count, the element axis at each block axis and the sign of
/// that reordering. Empty if the element does not conserve spin.
struct SpinBlockOrder {
  std::size_t beta;
  std::vector<std::size_t> axes;
  double sign;
};
std::optional<SpinBlockOrder> spin_block_order(const std::vector<int>& spins);

}  // namespace qdk::chemistry::algorithms::microsoft::reference_rdms
