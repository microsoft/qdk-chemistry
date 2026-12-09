// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#pragma once

#include <Eigen/Core>
#include <SeQuant/core/expr_fwd.hpp>
#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qdk::chemistry::algorithms::microsoft::sequant_evaluation {

/// Spin orbitals of a single-determinant reference, by spin (0 = alpha).
struct SpinOrbitalSpace {
  std::array<std::vector<std::size_t>, 2> occupied, virtuals;
  /// Spin orbitals allowed on residual-operator indices, in output order.
  std::vector<std::size_t> target;
};

/// Element of leaf tensor `label` at the spin orbitals of its slots, bra first;
/// may be called concurrently.
using LeafElement = std::function<double(std::wstring_view label,
                                         std::span<const std::size_t> slots)>;

/// Coefficients over the n target spin orbitals: one_body[p * n + q] multiplies
/// {a+_p a_q} and two_body[((p * n + q) * n + r) * n + s] multiplies
/// {a+_p a+_q a_s a_r}, as accumulated (not antisymmetrized).
struct NormalOrderedOperator {
  double scalar = 0.0;
  std::vector<double> one_body, two_body;
};

/**
 * @brief Numerically evaluate a reference-normal-ordered operator expression.
 *
 * @param expression Spin-orbital sum of terms over the occupied (i), virtual
 *        (a) and general (p) spaces of sequant::mbpt::make_min_sr_spaces. Each
 *        term is a product of tensors and constants with at most one
 *        number-conserving normal operator of rank one or two, and each of its
 *        indices occurs once in each of two tensors, or once in a tensor and
 *        once in the operator.
 * @param space Reference occupations and target spin orbitals.
 * @param leaf Elements of the expression's tensors; exceptions it throws
 *        propagate.
 * @return The scalar, one-body and two-body coefficients over the target.
 * @throws std::invalid_argument If the expression has another form, a spin
 *         orbital appears more than once in the occupied and virtual lists, or
 *         a target spin orbital is repeated or not listed.
 */
NormalOrderedOperator evaluate(const sequant::ExprPtr& expression,
                               const SpinOrbitalSpace& space,
                               const LeafElement& leaf);

/// Orbital counts per spin (0 = alpha, 1 = beta), keyed by SeQuant index-space
/// base key (for example L"i", L"u", L"a", L"p").
using SpaceExtents = std::map<std::wstring, std::array<std::size_t, 2>>;

/// Spin- and space-resolved leaf tensor block requested by evaluation,
/// bra slots before ket slots.
struct LeafBlock {
  std::wstring label;
  std::vector<std::wstring> spaces;
  std::vector<int> spins;
  std::vector<std::size_t> extents;
};

/// Allocates contiguous row-major storage for `blocks[index]` and returns a
/// writable view of it.
using LeafAllocator = std::function<std::span<double>(std::size_t index)>;

/// Materializes every requested leaf block via `allocate(index)`.
using LeafBlockProvider = std::function<void(std::span<const LeafBlock> blocks,
                                             const LeafAllocator& allocate)>;

/// Spin-blocked normal-ordered operator over m spatial orbitals:
/// one_body[0..1] are alpha and beta matrices; two_body[0..2] are physicist
/// aaaa, aabb and bbbb blocks in C-order over (p, q, r, s), where aaaa and
/// bbbb are antisymmetrized and multiply {a+_p a+_q a_s a_r} / 4 and aabb
/// multiplies {a+_pa a+_qb a_sb a_ra} with weight 1. With `spin_free`,
/// one_body[1] equals one_body[0] and only two_body[1] is populated.
struct SpinBlockedOperator {
  double scalar = 0.0;
  std::array<Eigen::MatrixXd, 2> one_body;
  std::array<Eigen::VectorXd, 3> two_body;
};

/**
 * @brief Numerically evaluate a normal-ordered operator expression into
 *        spin-blocked spatial tensors over `target_space`.
 *
 * Uses the calling thread's default SeQuant context. Antisymmetric and
 * symmetric leaves are canonicalized by `(space, spin)` within bra and within
 * ket (and by spin flip when `spin_free`), so only canonical blocks are
 * requested from `provide_leaves`.
 *
 * @param expression Sum of terms over the spaces in `extents`, each a product
 *        of tensors and constants with at most one number-conserving normal
 *        operator of rank one or two whose indices belong to `target_space`.
 * @param extents Orbital counts per space and spin.
 * @param target_space Space key of residual operator indices (empty if
 *        scalar-only).
 * @param spin_free Whether alpha and beta spaces and leaf tensors are
 *        invariant under spin rotations, so that the skipped same-spin
 *        residual blocks follow from the alpha-beta block.
 * @param provide_leaves Callback populating every requested leaf block.
 * @return The scalar, one-body and two-body spin-blocked coefficients.
 * @throws std::invalid_argument If the expression, extents, or `spin_free`
 *         constraints are invalid.
 */
SpinBlockedOperator evaluate(const sequant::ExprPtr& expression,
                             const SpaceExtents& extents,
                             std::wstring_view target_space, bool spin_free,
                             const LeafBlockProvider& provide_leaves);

}  // namespace qdk::chemistry::algorithms::microsoft::sequant_evaluation
