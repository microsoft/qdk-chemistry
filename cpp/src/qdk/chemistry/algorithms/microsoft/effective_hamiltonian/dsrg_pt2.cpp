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
#include <iterator>
#include <memory>
#include <optional>
#include <qdk/chemistry/data/basis_set.hpp>
#include <qdk/chemistry/data/hamiltonian_containers/canonical_four_center.hpp>
#include <qdk/chemistry/data/symmetry/spin_channel_indices.hpp>
#include <qdk/chemistry/utils/logger.hpp>
#include <qdk/chemistry/utils/rdm_utils.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "../../../data/two_body_symmetry.hpp"
#include "dsrg_pt2_kernel.hpp"

namespace qdk::chemistry::algorithms::microsoft {
namespace {
using dsrg_pt2::detail::Operator;
using utils::index4;
using namespace data;
using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr double rdm_tolerance = 1e-10;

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

struct WindowIntegrals {
  const SymmetryBlockedTensor<2>* one_body = nullptr;
  const SymmetryBlockedTensor<4>* borrowed_two_body = nullptr;
  std::optional<SymmetryBlockedTensor<4>> owned_two_body;

  const SymmetryBlockedTensor<4>& two_body() const {
    return owned_two_body ? *owned_two_body : *borrowed_two_body;
  }
};

// The window integrals, which must be finite.
WindowIntegrals window_integrals(const Hamiltonian& h) {
  const auto& one_body =
      h.get_container<HamiltonianContainer>().one_body_integrals();
  const auto a = axes::alpha(), b = axes::beta();
  const auto& ha = one_body.block({a, a});
  const auto& hb = one_body.block({b, b});
  if (!ha.allFinite() || !hb.allFinite() || !std::isfinite(h.get_core_energy()))
    throw std::invalid_argument(
        "DSRG-PT2 requires finite integrals and core energy.");

  WindowIntegrals result{&one_body, nullptr, std::nullopt};
  if (h.has_container_type<CanonicalFourCenterHamiltonianContainer>()) {
    result.borrowed_two_body =
        &h.get_container<CanonicalFourCenterHamiltonianContainer>()
             .two_body_integrals();
  } else {
    const auto [aa, ab, bb] = h.get_two_body_integrals();
    result.owned_two_body =
        h.is_restricted() ? make_spin_diagonal_rank4_sbt(aa)
                          : make_spin_diagonal_rank4_sbt(aa, ab, bb, false);
  }
  const auto& two_body = result.two_body();
  const std::array<const Eigen::VectorXd*, 3> blocks{
      &two_body.block({a, a, a, a}), &two_body.block({a, a, b, b}),
      &two_body.block({b, b, b, b})};
  for (int block = 0; block < (h.is_restricted() ? 1 : 3); ++block)
    data::detail::require_finite_two_body(
        blocks[block]->data(), static_cast<std::size_t>(blocks[block]->size()),
        "DSRG-PT2");
  return result;
}

/// The reference orbitals relabeled with `p_indices` as active and
/// `emit_inactive` as inactive orbitals.
std::shared_ptr<data::Orbitals> relabeled_orbitals(
    const data::Orbitals& ref_orbitals,
    const std::shared_ptr<const data::SymmetryBlockedIndexSet>& p_indices,
    const std::vector<std::size_t>& emit_inactive) {
  std::vector<std::uint32_t> inactive_indices;
  inactive_indices.reserve(emit_inactive.size());
  for (const std::size_t index : emit_inactive)
    inactive_indices.push_back(static_cast<std::uint32_t>(index));
  std::unordered_map<data::SymmetryLabel, std::vector<std::uint32_t>> inactive;
  for (const auto& label : p_indices->labels())
    inactive[label] = inactive_indices;
  const auto inactive_set =
      std::make_shared<const data::SymmetryBlockedIndexSet>(
          p_indices->symmetries(), p_indices->extents(), std::move(inactive));
  if (dynamic_cast<const data::ModelOrbitals*>(&ref_orbitals))
    return std::make_shared<data::ModelOrbitals>(p_indices, inactive_set);

  std::optional<Eigen::MatrixXd> overlap;
  if (ref_orbitals.has_overlap_matrix())
    overlap = ref_orbitals.get_overlap_matrix();
  std::shared_ptr<data::BasisSet> basis;
  if (ref_orbitals.has_basis_set()) basis = ref_orbitals.get_basis_set();
  return std::make_shared<data::Orbitals>(
      ref_orbitals.coefficients(),
      ref_orbitals.has_energies() ? ref_orbitals.energies() : nullptr, overlap,
      basis, p_indices, inactive_set);
}

// A spin-free operator is emitted restricted, from the spin average of its
// one-body blocks and the fourfold Hermitian part of its alpha-beta block.
// An operator fixes only the exchange-antisymmetric part of a same-spin block;
// its symmetric part is taken from the window integrals `window` over the
// window orbitals `kept`, so that a bare operator returns them unchanged.
std::shared_ptr<Hamiltonian> emit(const Operator& op,
                                  const std::shared_ptr<Orbitals>& orbitals,
                                  bool spin_free,
                                  const SymmetryBlockedTensor<4>& window,
                                  const std::vector<int>& kept, int norb) {
  if (!std::isfinite(op.scalar) || !op.one_body[0].allFinite() ||
      !op.one_body[1].allFinite() || !op.two_body[1].allFinite() ||
      (!spin_free &&
       (!op.two_body[0].allFinite() || !op.two_body[2].allFinite())))
    throw std::overflow_error(
        "DSRG-PT2 produced a non-finite effective Hamiltonian.");
  const int m = static_cast<int>(op.one_body[0].rows());
  const Eigen::Index size = dsrg_pt2::detail::n4(m);
  const auto& ha = op.one_body[0];
  const auto& hb = op.one_body[1];
  const auto ab_p = [&](int p, int q, int r, int s) {
    return op.two_body[1][index4(p, q, r, s, m)];
  };
  Eigen::VectorXd ab(size);
  if (spin_free) {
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
    return op.two_body[0][index4(p, q, r, s, m)];
  };
  const auto bb_p = [&](int p, int q, int r, int s) {
    return op.two_body[2][index4(p, q, r, s, m)];
  };
  const auto a = axes::alpha(), b = axes::beta();
  const std::array<const Eigen::VectorXd*, 2> same_spin_window{
      &window.block({a, a, a, a}), &window.block({b, b, b, b})};
  const auto symmetric = [&](int spin, int p, int q, int r, int s) {
    const Eigen::VectorXd& g = *same_spin_window[spin];
    const auto fourfold = [&](int a_idx, int b_idx, int c_idx, int d_idx) {
      return (g[index4(a_idx, b_idx, c_idx, d_idx, norb)] +
              g[index4(c_idx, d_idx, a_idx, b_idx, norb)]) +
             (g[index4(b_idx, a_idx, d_idx, c_idx, norb)] +
              g[index4(d_idx, c_idx, b_idx, a_idx, norb)]);
    };
    const int P = kept[p], Q = kept[q], R = kept[r], S = kept[s];
    return 0.125 * (fourfold(P, R, Q, S) + fourfold(P, S, Q, R));
  };
  Eigen::VectorXd aa(size), bb(size);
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
                    symmetric(1, p, q, r, s);
        }
  return std::make_shared<Hamiltonian>(
      std::make_unique<CanonicalFourCenterHamiltonianContainer>(
          0.5 * (ha + ha.transpose()), 0.5 * (hb + hb.transpose()),
          std::move(aa), std::move(ab), std::move(bb), orbitals, op.scalar,
          Eigen::MatrixXd{}, Eigen::MatrixXd{}));
}

void validate_one_rdm_block(const Eigen::MatrixXd& block, std::size_t n_ref) {
  const auto n = static_cast<Eigen::Index>(n_ref);
  if (block.rows() != n || block.cols() != n || !block.allFinite()) {
    throw std::invalid_argument(
        "DSRG-PT2 requires finite real active 1-RDMs matching the reference "
        "active space.");
  }
  if (n > 0 &&
      (block - block.transpose()).cwiseAbs().maxCoeff() > rdm_tolerance) {
    throw std::invalid_argument(
        "DSRG-PT2 requires symmetric real active 1-RDMs.");
  }
}

void validate_two_rdm_block(const Eigen::VectorXd& block, std::size_t n_ref) {
  const auto expected = static_cast<Eigen::Index>(
      utils::tensor_size({n_ref, n_ref, n_ref, n_ref}));
  if (block.size() != expected || !block.allFinite()) {
    throw std::invalid_argument(
        "DSRG-PT2 requires finite real active 2-RDMs matching the reference "
        "active space.");
  }
}

// A spin-traced active RDM block as a tensor of trivial symmetry.
template <std::size_t Rank, class Block>
SymmetryBlockedTensor<Rank> spin_traced_tensor(const Block& block,
                                               std::size_t n) {
  using Tensor = SymmetryBlockedTensor<Rank>;
  typename Tensor::SymmetriesArray symmetries;
  symmetries.fill(
      std::make_shared<const SymmetryProduct>(SymmetryProduct::trivial()));
  typename Tensor::ExtentsArray extents;
  extents.fill({{SymmetryLabel{}, n}});
  typename Tensor::Labels labels;
  labels.fill(SymmetryLabel{});
  return Tensor(symmetries, extents,
                {{labels, std::make_shared<const Block>(block)}});
}

// The reference's active 1-RDM per spin, or on restricted input without
// spin-dependent RDMs the spin average of its spin-traced 1-RDM.
SymmetryBlockedTensor<2> reference_one_rdm(const Wavefunction& reference,
                                           std::size_t n_ref, bool spin_free,
                                           bool spin_resolved) {
  if (spin_resolved) {
    const auto* one = std::get_if<SymmetryBlockedTensor<2, double>>(
        &reference.active_one_rdm());
    if (!one)
      throw std::invalid_argument(
          "DSRG-PT2 requires real-valued active 1- and 2-RDMs.");
    validate_one_rdm_block(one->block({axes::alpha(), axes::alpha()}), n_ref);
    validate_one_rdm_block(one->block({axes::beta(), axes::beta()}), n_ref);
    return *one;
  }
  if (!spin_free || !reference.has_one_rdm_spin_traced() ||
      !reference.has_two_rdm_spin_traced())
    throw std::invalid_argument(
        "DSRG-PT2 requires active 1- and 2-RDMs, spin-dependent for "
        "unrestricted input.");
  const auto* traced =
      std::get_if<Eigen::MatrixXd>(&reference.get_active_one_rdm_spin_traced());
  if (!traced)
    throw std::invalid_argument(
        "DSRG-PT2 requires real-valued active 1- and 2-RDMs.");
  validate_one_rdm_block(*traced, n_ref);
  return utils::spin_average_one_rdm(spin_traced_tensor<2>(*traced, n_ref));
}

// The reference's active 2-RDM, in the form of `reference_one_rdm`.
SymmetryBlockedTensor<4> reference_two_rdm(const Wavefunction& reference,
                                           std::size_t n_ref,
                                           bool spin_resolved) {
  const auto a = axes::alpha(), b = axes::beta();
  if (spin_resolved) {
    const auto* two = std::get_if<SymmetryBlockedTensor<4, double>>(
        &reference.active_two_rdm());
    if (!two)
      throw std::invalid_argument(
          "DSRG-PT2 requires real-valued active 1- and 2-RDMs.");
    validate_two_rdm_block(two->block({a, a, a, a}), n_ref);
    validate_two_rdm_block(two->block({a, a, b, b}), n_ref);
    validate_two_rdm_block(two->block({b, b, b, b}), n_ref);
    return *two;
  }
  const auto* traced =
      std::get_if<Eigen::VectorXd>(&reference.get_active_two_rdm_spin_traced());
  if (!traced)
    throw std::invalid_argument(
        "DSRG-PT2 requires real-valued active 1- and 2-RDMs.");
  validate_two_rdm_block(*traced, n_ref);
  return utils::spin_average_two_rdm(spin_traced_tensor<4>(*traced, n_ref));
}

// Classifies reference active orbitals outside `kept` using the active 1-RDM:
// doubly occupied orbitals are returned as folded core, empty orbitals are
// dropped as virtual, and correlated or singly occupied orbitals are rejected.
std::vector<std::size_t> classify_folded_core(
    const SymmetryBlockedTensor<2>& ref_one,
    const std::vector<std::size_t>& ref_active,
    const std::vector<std::size_t>& kept) {
  const auto a = axes::alpha(), b = axes::beta();
  const auto& ga = ref_one.block({a, a});
  const auto& gb = ref_one.block({b, b});
  const auto n = static_cast<Eigen::Index>(ref_active.size());
  std::vector<std::size_t> folded_core;
  for (std::size_t r = 0; r < ref_active.size(); ++r) {
    if (std::binary_search(kept.begin(), kept.end(), ref_active[r])) continue;
    const auto ri = static_cast<Eigen::Index>(r);
    double off_diag = 0.0;
    for (Eigen::Index c = 0; c < n; ++c) {
      if (c == ri) continue;
      off_diag = std::max(off_diag, std::abs(ga(ri, c)));
      off_diag = std::max(off_diag, std::abs(gb(ri, c)));
    }
    const double na = ga(ri, ri), nb = gb(ri, ri);
    const bool empty = off_diag <= rdm_tolerance &&
                       std::abs(na) <= rdm_tolerance &&
                       std::abs(nb) <= rdm_tolerance;
    const bool doubly_occupied = off_diag <= rdm_tolerance &&
                                 std::abs(na - 1.0) <= rdm_tolerance &&
                                 std::abs(nb - 1.0) <= rdm_tolerance;
    if (!empty && !doubly_occupied) {
      throw std::invalid_argument(
          "Reference orbital " + std::to_string(ref_active[r]) +
          " is correlated or singly occupied and cannot be folded.");
    }
    if (doubly_occupied) folded_core.push_back(ref_active[r]);
  }
  return folded_core;
}

// A reference whose 1-RDM is diagonal with occupations 0 or 1 in both spins is
// a single determinant, with the 2-RDM utils::factorized_two_rdm of its 1-RDM.
bool is_single_determinant(const SymmetryBlockedTensor<2>& one_rdm) {
  for (const auto& spin : {axes::alpha(), axes::beta()}) {
    const Eigen::MatrixXd& gamma = one_rdm.block({spin, spin});
    const Eigen::ArrayXd occupations = gamma.diagonal();
    if (!gamma.isDiagonal(0.0) ||
        !((occupations == 0.0) || (occupations == 1.0)).all())
      return false;
  }
  return true;
}

// Active 1- and 2-RDMs over `kept`: the reference RDMs on its orbitals in
// `kept`, with embedded core orbitals doubly occupied, then averaged over spin
// rotations on restricted input unless the reference RDMs were spin-traced and
// so already averaged. Without `ref_two` the reference is a single determinant.
std::pair<SymmetryBlockedTensor<2>, SymmetryBlockedTensor<4>> target_rdms(
    const std::optional<SymmetryBlockedTensor<2>>& ref_one,
    const std::optional<SymmetryBlockedTensor<4>>& ref_two,
    const std::vector<std::size_t>& ref_active,
    const std::vector<std::size_t>& kept,
    const std::vector<std::size_t>& embedded_core, bool spin_free,
    bool spin_resolved) {
  const auto a = axes::alpha(), b = axes::beta();
  const auto m = static_cast<Eigen::Index>(kept.size());
  std::vector<Eigen::Index> dst, src, core;
  for (Eigen::Index p = 0; p < m; ++p) {
    const auto it = std::ranges::lower_bound(ref_active, kept[p]);
    if (it != ref_active.end() && *it == kept[p]) {
      dst.push_back(p);
      src.push_back(it - ref_active.begin());
    } else if (std::binary_search(embedded_core.begin(), embedded_core.end(),
                                  kept[p])) {
      core.push_back(p);
    }
  }
  std::array<Eigen::MatrixXd, 2> gamma;
  for (const int spin : {0, 1}) {
    const auto label = spin == 0 ? a : b;
    gamma[spin] = Eigen::MatrixXd::Zero(m, m);
    if (ref_one)
      gamma[spin](dst, dst) = ref_one->block({label, label})(src, src);
    for (const auto p : core) gamma[spin](p, p) = 1.0;
  }
  const bool restricted = spin_free && !spin_resolved;
  const auto one = make_spin_diagonal_rank2_sbt(gamma[0], gamma[1], restricted);

  // Row p * n + q of the n^2 x n^2 view of a (pq|rs) tensor is the pair (pq).
  const auto pairs = [](const std::vector<Eigen::Index>& orbitals,
                        Eigen::Index n) {
    std::vector<Eigen::Index> rows;
    for (const auto p : orbitals)
      for (const auto q : orbitals) rows.push_back(p * n + q);
    return rows;
  };
  const auto n_ref = static_cast<Eigen::Index>(ref_active.size());
  const auto dst_pairs = pairs(dst, m), src_pairs = pairs(src, n_ref);
  const auto factorized = utils::factorized_two_rdm(one);
  const std::array<std::array<SymmetryLabel, 4>, 3> keys{
      {{a, a, a, a}, {a, a, b, b}, {b, b, b, b}}};
  std::array<Eigen::VectorXd, 3> two;
  for (std::size_t k = 0; k < keys.size(); ++k) {
    two[k] = factorized.block(keys[k]);
    if (ref_two)
      Eigen::Map<RowMatrix>(two[k].data(), m * m, m * m)(dst_pairs, dst_pairs) =
          Eigen::Map<const RowMatrix>(ref_two->block(keys[k]).data(),
                                      n_ref * n_ref,
                                      n_ref * n_ref)(src_pairs, src_pairs);
  }
  auto two_sbt =
      make_spin_diagonal_rank4_sbt(two[0], two[1], two[2], restricted);
  if (!spin_free || !spin_resolved) return {one, std::move(two_sbt)};
  return {utils::spin_average_one_rdm(one),
          utils::spin_average_two_rdm(two_sbt)};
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
  if (reference->get_type() != data::WavefunctionType::SelfDual)
    throw std::invalid_argument(
        "DSRG-PT2 requires a self-dual reference wavefunction.");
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

  // Restricted input gives a spin-free operator: the bare operator for any
  // reference, its correction from densities averaged over spin rotations.
  const bool spin_free = h->is_restricted();
  const bool spin_resolved = reference->has_one_rdm_spin_dependent() &&
                             reference->has_two_rdm_spin_dependent();
  std::optional<SymmetryBlockedTensor<2>> ref_one;
  std::vector<std::size_t> folded_core;
  if (!ref_active.empty()) {
    ref_one = reference_one_rdm(*reference, ref_active.size(), spin_free,
                                spin_resolved);
    folded_core = classify_folded_core(*ref_one, ref_active, kept);
  }

  std::vector<std::size_t> embedded_core, kept_core, out_inactive;
  std::ranges::set_intersection(ref_inactive, kept,
                                std::back_inserter(embedded_core));
  std::ranges::set_difference(ref_inactive, kept,
                              std::back_inserter(kept_core));
  std::ranges::merge(kept_core, folded_core, std::back_inserter(out_inactive));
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
  const auto integrals = window_integrals(*h);
  std::optional<std::pair<SymmetryBlockedTensor<2>, SymmetryBlockedTensor<4>>>
      rdms;
  if (flow != 0 && !(roles[0].empty() && roles[2].empty())) {
    std::optional<SymmetryBlockedTensor<4>> ref_two;
    if (ref_one && !is_single_determinant(*ref_one))
      ref_two = reference_two_rdm(*reference, ref_active.size(), spin_resolved);
    rdms = target_rdms(ref_one, ref_two, ref_active, kept, embedded_core,
                       spin_free, spin_resolved);
  }
  const auto [op, diagnostics] = dsrg_pt2::detail::downfold(
      *integrals.one_body, integrals.two_body(), h->get_core_energy(), rdms,
      roles, flow, spin_free);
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
                  : relabeled_orbitals(*ref, p, out_inactive),
              spin_free, integrals.two_body(), roles[1],
              static_cast<int>(window.size()));
}
}  // namespace qdk::chemistry::algorithms::microsoft
