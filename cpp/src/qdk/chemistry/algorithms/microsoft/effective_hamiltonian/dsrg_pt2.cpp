// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "dsrg_pt2.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <qdk/chemistry/data/hamiltonian_containers/canonical_four_center.hpp>
#include <qdk/chemistry/data/symmetry/spin_channel_indices.hpp>
#include <qdk/chemistry/data/wavefunction_containers/state_vector.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <qdk/chemistry/utils/mo_transforms.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "../../../data/two_body_symmetry.hpp"
#include "../reference_rdms.hpp"
#include "dsrg_pt2_kernel.hpp"

namespace qdk::chemistry::algorithms::microsoft {
namespace {
using dsrg_pt2::detail::Operator;
using utils::index4;
using utils::TwoBodyBlocks;
using namespace data;

std::vector<std::size_t> common_space(
    const std::shared_ptr<const SymmetryBlockedIndexSet>& indices,
    const std::string& name) {
  auto alpha = spin_channel_indices(indices, axes::alpha());
  if (alpha != spin_channel_indices(indices, axes::beta()))
    throw std::invalid_argument(
        "DSRG-PT2: " + name +
        " must select the same orbitals in both spin channels.");
  return alpha;
}

// Finite window integrals, read as stored. A restricted Hamiltonian shares
// one two-body block across all three spin slots.
std::pair<std::array<Eigen::MatrixXd, 2>, TwoBodyBlocks> window_integrals(
    const Hamiltonian& h) {
  const auto [ha, hb] = h.get_one_body_integrals();
  const auto [aa, ab, bb] = h.get_two_body_integrals();
  if (!ha.allFinite() || !hb.allFinite() || !std::isfinite(h.get_core_energy()))
    throw std::invalid_argument(
        "DSRG-PT2 requires finite integrals and core energy.");
  const std::array<const Eigen::VectorXd*, 3> blocks =
      h.is_restricted() ? std::array<const Eigen::VectorXd*, 3>{&aa, &aa, &aa}
                        : std::array<const Eigen::VectorXd*, 3>{&aa, &ab, &bb};
  for (int block = 0; block < (h.is_restricted() ? 1 : 3); ++block)
    data::detail::require_finite_two_body(
        blocks[block]->data(), static_cast<std::size_t>(blocks[block]->size()),
        "DSRG-PT2");
  return {
      {ha, hb},
      {std::cref(*blocks[0]), std::cref(*blocks[1]), std::cref(*blocks[2])}};
}

// Reference orbitals with active orbitals `p` and inactive `inactive_idx`.
std::shared_ptr<Orbitals> output_orbitals(
    const std::shared_ptr<Orbitals>& ref,
    const std::shared_ptr<const SymmetryBlockedIndexSet>& p,
    const std::vector<std::size_t>& inactive_idx) {
  std::unordered_map<SymmetryLabel, std::vector<std::uint32_t>> indices;
  for (const auto& [label, _] : p->extents())
    indices[label] = {inactive_idx.begin(), inactive_idx.end()};
  auto inactive = std::make_shared<const SymmetryBlockedIndexSet>(
      p->symmetries(), p->extents(), std::move(indices));
  if (dynamic_cast<const ModelOrbitals*>(ref.get()))
    return std::make_shared<ModelOrbitals>(p, inactive);
  std::optional<Eigen::MatrixXd> overlap;
  if (ref->has_overlap_matrix()) overlap = ref->get_overlap_matrix();
  return std::make_shared<Orbitals>(
      ref->coefficients(), ref->has_energies() ? ref->energies() : nullptr,
      overlap, ref->has_basis_set() ? ref->get_basis_set() : nullptr, p,
      inactive);
}

// A spin-free operator is emitted restricted, from the spin average of its
// one-body blocks and the fourfold Hermitian part of its alpha-beta block.
// An operator fixes only the exchange-antisymmetric part of a same-spin block;
// its symmetric part is taken from the window integrals `window` over the
// window orbitals `kept`, so that a bare operator returns them unchanged.
std::shared_ptr<Hamiltonian> emit(const Operator& op,
                                  const std::shared_ptr<Orbitals>& orbitals,
                                  bool spin_free, const TwoBodyBlocks& window,
                                  const std::vector<int>& kept, int norb) {
  if (!std::isfinite(op.scalar) || !op.one[0].allFinite() ||
      !op.one[1].allFinite() || !op.two[1].allFinite() ||
      (!spin_free && (!op.two[0].allFinite() || !op.two[2].allFinite())))
    throw std::overflow_error(
        "DSRG-PT2 produced a non-finite effective Hamiltonian.");
  const int m = static_cast<int>(op.one[0].rows());
  const Eigen::Index size = dsrg_pt2::detail::n4(m);
  const auto& ha = op.one[0];
  const auto& hb = op.one[1];
  const auto ab_p = [&](int p, int q, int r, int s) {
    return op.two[1][index4(p, q, r, s, m)];
  };
  Eigen::VectorXd ab(size);
  if (spin_free) {
#pragma omp parallel for schedule(static) if (size >= utils::min_parallel_work)
    for (int p = 0; p < m; ++p)
      for (int q = 0; q < m; ++q)
        for (int r = 0; r < m; ++r)
          for (int s = 0; s < m; ++s)
            ab[index4(p, r, q, s, m)] =
                0.25 * ((ab_p(p, q, r, s) + ab_p(q, p, s, r)) +
                        (ab_p(r, s, p, q) + ab_p(s, r, q, p)));
    const Eigen::MatrixXd h_sym =
        0.25 * ((ha + ha.transpose()) + (hb + hb.transpose()));
    return std::make_shared<Hamiltonian>(
        std::make_unique<CanonicalFourCenterHamiltonianContainer>(
            h_sym, std::move(ab), orbitals, op.scalar, Eigen::MatrixXd{}));
  }
  const auto aa_p = [&](int p, int q, int r, int s) {
    return op.two[0][index4(p, q, r, s, m)];
  };
  const auto bb_p = [&](int p, int q, int r, int s) {
    return op.two[2][index4(p, q, r, s, m)];
  };
  const auto symmetric = [&](int block, int p, int q, int r, int s) {
    const Eigen::VectorXd& g = window[block];
    const auto fourfold = [&](int a, int b, int c, int d) {
      return (g[index4(a, b, c, d, norb)] + g[index4(c, d, a, b, norb)]) +
             (g[index4(b, a, d, c, norb)] + g[index4(d, c, b, a, norb)]);
    };
    const int P = kept[p], Q = kept[q], R = kept[r], S = kept[s];
    return 0.125 * (fourfold(P, R, Q, S) + fourfold(P, S, Q, R));
  };
  Eigen::VectorXd aa(size), bb(size);
#pragma omp parallel for schedule(static) if (size >= utils::min_parallel_work)
  for (int p = 0; p < m; ++p)
    for (int q = 0; q < m; ++q)
      for (int r = 0; r < m; ++r)
        for (int s = 0; s < m; ++s) {
          const std::size_t idx = index4(p, r, q, s, m);
          aa[idx] = 0.125 * ((aa_p(p, q, r, s) + aa_p(q, p, s, r)) +
                             (aa_p(r, s, p, q) + aa_p(s, r, q, p))) +
                    symmetric(0, p, q, r, s);
          ab[idx] = 0.5 * (ab_p(p, q, r, s) + ab_p(r, s, p, q));
          bb[idx] = 0.125 * ((bb_p(p, q, r, s) + bb_p(q, p, s, r)) +
                             (bb_p(r, s, p, q) + bb_p(s, r, q, p))) +
                    symmetric(2, p, q, r, s);
        }
  return std::make_shared<Hamiltonian>(
      std::make_unique<CanonicalFourCenterHamiltonianContainer>(
          0.5 * (ha + ha.transpose()), 0.5 * (hb + hb.transpose()),
          std::move(aa), std::move(ab), std::move(bb), orbitals, op.scalar,
          Eigen::MatrixXd{}, Eigen::MatrixXd{}));
}

void validate_stored_one_rdm(const Wavefunction& reference,
                             const std::vector<std::size_t>& ref_active,
                             const std::vector<std::size_t>& kept,
                             const reference_rdms::MappedReference& mapped,
                             const reference_rdms::SpinBlocks& one_rdm,
                             bool spin_free) {
  const auto n_ref = static_cast<Eigen::Index>(ref_active.size());
  const auto m = static_cast<Eigen::Index>(kept.size());
  std::array<Eigen::MatrixXd, 2> expected{Eigen::MatrixXd::Zero(n_ref, n_ref),
                                          Eigen::MatrixXd::Zero(n_ref, n_ref)};
  std::vector<Eigen::Index> ref_rows, kept_rows;
  for (std::size_t r = 0; r < ref_active.size(); ++r) {
    const auto it = std::ranges::lower_bound(kept, ref_active[r]);
    if (it != kept.end() && *it == ref_active[r]) {
      ref_rows.push_back(static_cast<Eigen::Index>(r));
      kept_rows.push_back(static_cast<Eigen::Index>(it - kept.begin()));
    } else if (std::binary_search(mapped.folded_core.begin(),
                                  mapped.folded_core.end(), ref_active[r])) {
      expected[0](static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(r)) =
          1.0;
      expected[1](static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(r)) =
          1.0;
    }
  }
  for (int spin = 0; spin < 2; ++spin) {
    const Eigen::Map<const utils::RowMatrix> gamma(one_rdm[spin].data(), m, m);
    expected[spin](ref_rows, ref_rows) = gamma(kept_rows, kept_rows);
  }
  constexpr double rdm_tolerance = 1e-10;
  const auto check_matrix = [&](const auto& variant) -> const Eigen::MatrixXd& {
    const auto* rdm = std::get_if<Eigen::MatrixXd>(&variant);
    if (!rdm || rdm->rows() != n_ref || rdm->cols() != n_ref ||
        !rdm->allFinite())
      throw std::invalid_argument(
          "DSRG-PT2 requires a finite real active 1-RDM matching the "
          "reference determinants.");
    return *rdm;
  };
  const auto check_match = [&](const Eigen::MatrixXd& rdm,
                               const Eigen::MatrixXd& target) {
    if ((rdm - target).cwiseAbs().maxCoeff() > rdm_tolerance)
      throw std::invalid_argument(
          "DSRG-PT2: stored active 1-RDM does not match the reference "
          "determinants.");
  };
  check_match(check_matrix(reference.get_active_one_rdm_spin_traced()),
              expected[0] + expected[1]);
  if (!spin_free && reference.has_one_rdm_spin_dependent()) {
    const auto [rdm_a_var, rdm_b_var] =
        reference.get_active_one_rdm_spin_dependent();
    check_match(check_matrix(rdm_a_var), expected[0]);
    check_match(check_matrix(rdm_b_var), expected[1]);
  }
}
}  // namespace

std::shared_ptr<data::Hamiltonian> DsrgPT2Constructor::_run_impl(
    std::shared_ptr<data::Wavefunction> reference,
    std::shared_ptr<data::Hamiltonian> h,
    std::shared_ptr<const data::SymmetryBlockedIndexSet> p) const {
  QDK_LOG_TRACE_ENTERING();
  _validate_inputs(reference, h, p);
  if (!h->is_hermitian())
    throw std::invalid_argument("DSRG-PT2 requires a Hermitian Hamiltonian.");
  if (!reference->has_container_type<data::StateVectorContainer>())
    throw std::invalid_argument(
        "DSRG-PT2 requires a determinant-expansion reference.");
  const auto flow = _settings->get<double>("flow_parameter");
  if (!std::isfinite(flow) || flow < 0.0)
    throw std::invalid_argument(
        "DSRG-PT2: flow_parameter must be finite and nonnegative.");
  const auto ref = reference->get_orbitals(), wo = h->get_orbitals();
  const auto kept = common_space(p, "p_indices"),
             window =
                 common_space(wo->active_indices(), "the window active space"),
             ref_active = common_space(ref->active_indices(),
                                       "the reference active space"),
             ref_inactive = common_space(ref->inactive_indices(),
                                         "the reference inactive space");
  if (kept.empty())
    throw std::invalid_argument("DSRG-PT2 requires a non-empty P-space.");
  std::vector<std::size_t> outside;
  for (auto idx : ref_inactive)
    if (!std::binary_search(window.begin(), window.end(), idx))
      outside.push_back(idx);
  if (outside !=
      common_space(wo->inactive_indices(), "the window inactive space"))
    throw std::invalid_argument(
        "DSRG-PT2 window inactive orbitals must equal the reference core "
        "outside the window.");
  std::vector<std::size_t> embedded_core, kept_core, out_inactive;
  std::ranges::set_intersection(ref_inactive, kept,
                                std::back_inserter(embedded_core));
  const auto mapped = reference_rdms::remap_reference(
      reference->get_container<data::StateVectorContainer>(), ref_active, kept,
      embedded_core);
  std::ranges::set_difference(ref_inactive, kept,
                              std::back_inserter(kept_core));
  std::ranges::merge(kept_core, mapped.folded_core,
                     std::back_inserter(out_inactive));
  dsrg_pt2::detail::Roles roles;
  for (std::size_t i = 0; i < window.size(); ++i) {
    const auto holds = [&](const std::vector<std::size_t>& set) {
      return std::binary_search(set.begin(), set.end(), window[i]);
    };
    roles[holds(kept)           ? 1
          : holds(out_inactive) ? 0
                                : 2]
        .push_back(static_cast<int>(i));
  }
  const bool include_three_body_cumulant =
      _settings->get<bool>("include_three_body_cumulant");
  const auto [one_body, two_body] = window_integrals(*h);
  // Restricted input gives a spin-free operator: the bare operator for any
  // reference, its correction from densities averaged over spin rotations.
  const bool spin_free = h->is_restricted();
  std::optional<reference_rdms::ReferenceRdms> rdms;
  if (flow != 0 && !(roles[0].empty() && roles[2].empty()))
    rdms = reference_rdms::prepare_reference_rdms(mapped, spin_free,
                                                  include_three_body_cumulant);
  // Empty active spaces have no active 1-RDM to check; single-determinant
  // containers fall back to full-MO RDMs in that case.
  if (!ref_active.empty() && reference->has_one_rdm_spin_traced())
    validate_stored_one_rdm(
        *reference, ref_active, kept, mapped,
        rdms ? rdms->one : reference_rdms::reference_one_rdm(mapped),
        spin_free);
  const auto [op, diagnostics] =
      dsrg_pt2::detail::downfold(one_body, two_body, h->get_core_energy(),
                                 std::move(rdms), roles, flow, spin_free);
  QDK_LOGGER().info(
      "DSRG-PT2 downfold complete: flow_parameter={}, active={}, folded "
      "core={}, folded virtual={}, minimum gap={:.3g} Eh, maximum "
      "amplitude={:.3g}",
      flow, roles[1].size(), roles[0].size(), roles[2].size(),
      diagnostics.min_gap, diagnostics.max_amplitude);
  constexpr double intruder_warn_amplitude = 1.0;
  if (diagnostics.max_amplitude > intruder_warn_amplitude)
    QDK_LOGGER().warn(
        "DSRG-PT2: large amplitude {:.3g} (smallest gap {:.3g} Eh); consider "
        "a larger P or smaller flow_parameter.",
        diagnostics.max_amplitude, diagnostics.min_gap);
  return emit(op,
              kept == ref_active && out_inactive == ref_inactive
                  ? ref
                  : output_orbitals(ref, p, out_inactive),
              spin_free, two_body, roles[1], static_cast<int>(window.size()));
}
}  // namespace qdk::chemistry::algorithms::microsoft
