// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "dsrg_pt2_kernel.hpp"

#include <qdk/chemistry/scf/util/blas_threads.h>

#include <Eigen/Dense>
#include <SeQuant/core/context.hpp>
#include <SeQuant/core/density.hpp>
#include <SeQuant/core/expr.hpp>
#include <SeQuant/core/op.hpp>
#include <SeQuant/core/wick.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <algorithm>
#include <blas.hh>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <qdk/chemistry/utils/mo_transforms.hpp>
#include <qdk/chemistry/utils/rdm_utils.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../sequant_evaluation.hpp"

namespace qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail {
namespace {
using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using TwoBodyViews = std::array<const Eigen::VectorXd*, 3>;

constexpr double roundoff = 1e-12;

TwoBodyViews two_body_views(const data::SymmetryBlockedTensor<4>& two_body) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  return {&two_body.block({a, a, a, a}), &two_body.block({a, a, b, b}),
          &two_body.block({b, b, b, b})};
}

// Applies each square matrix in `rotations`, an even number of them, to the
// leading axis of a row-major tensor of `size` elements, moving that axis to
// the end on each pass: T'_{i_0...i_{k-1}} = sum U^(0)_{a_0 i_0} ...
// T_{a_0...a_{k-1}}. `input` and `output` may alias.
void rotate_axes(const double* input, double* output, Eigen::Index size,
                 std::span<const Eigen::MatrixXd* const> rotations) {
  constexpr Eigen::Index panel = 1024;
  std::vector<double> scratch(static_cast<std::size_t>(size));
  const qdk::chemistry::scf::util::ScopedBlasThreads blas_thread_guard;
  for (std::size_t pass = 0; pass < rotations.size(); ++pass) {
    const double* in =
        pass == 0 ? input : (pass % 2 == 1 ? scratch.data() : output);
    double* out = pass % 2 == 0 ? scratch.data() : output;
    const Eigen::MatrixXd& rot = *rotations[pass];
    const Eigen::Index n = rot.rows(), cols = size / n;
    const Eigen::Index panels = (cols + panel - 1) / panel;
#pragma omp parallel for schedule(static)
    for (Eigen::Index index = 0; index < panels; ++index) {
      const Eigen::Index begin = index * panel;
      const Eigen::Index width = std::min(panel, cols - begin);
      blas::gemm(blas::Layout::ColMajor, blas::Op::Trans, blas::Op::Trans, n,
                 width, n, 1.0, rot.data(), n, in + begin, cols, 0.0,
                 out + begin * n, n);
    }
  }
}

// Chemist (pq|rs) with p, q of spin `left` and r, s of spin `right`.
double chemist(const TwoBodyViews& two_body, int left, int right, int p, int q,
               int r, int s, int norb) {
  if (left == right)
    return (*two_body[2 * left])(utils::index4(p, q, r, s, norb));
  return left == 0 ? (*two_body[1])(utils::index4(p, q, r, s, norb))
                   : (*two_body[1])(utils::index4(r, s, p, q, norb));
}

struct CouplingDiagnostics : Diagnostics {
  explicit CouplingDiagnostics(double floor) : floor(floor) {}

  void record(double gap, double coupling, double amplitude) {
    if (std::abs(coupling) <= floor) return;
    min_gap = std::min(min_gap, std::abs(gap));
    max_amplitude = std::max(max_amplitude, std::abs(amplitude));
  }

  // Couplings up to this magnitude are roundoff and not recorded.
  double floor;
};

// Window spin orbitals spin * norb + orbital of each spin and role.
std::array<Roles, 2> spin_orbitals(const Roles& roles, int norb) {
  std::array<Roles, 2> result;
  for (const int spin : {0, 1})
    for (std::size_t role = 0; role < roles.size(); ++role)
      for (const int orbital : roles[role])
        result[spin][role].push_back(orbital + spin * norb);
  return result;
}

// Core energy and active blocks of the operator in core normal order.
Operator bare_operator(const data::SymmetryBlockedTensor<2>& one_body_sbt,
                       const data::SymmetryBlockedTensor<2>& core_fock_sbt,
                       const TwoBodyViews& two_body, double core_energy,
                       const Roles& roles, bool spin_free) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const std::array<const Eigen::MatrixXd*, 2> one_body{
      &one_body_sbt.block({a, a}), &one_body_sbt.block({b, b})};
  const std::array<const Eigen::MatrixXd*, 2> core_fock{
      &core_fock_sbt.block({a, a}), &core_fock_sbt.block({b, b})};
  const int norb = static_cast<int>(one_body[0]->rows()),
            m = static_cast<int>(roles[1].size());
  const Eigen::Index m4 = n4(m);
  const auto& active = roles[1];
  Operator result{
      core_energy,
      {(*core_fock[0])(active, active), (*core_fock[1])(active, active)},
      {}};
  for (const int spin : {0, 1})
    for (const int core : roles[0])
      result.scalar +=
          ((*one_body[spin])(core, core) + (*core_fock[spin])(core, core)) / 2;
  result.two_body[1].resize(m4);
  if (!spin_free) {
    result.two_body[0].resize(m4);
    result.two_body[2].resize(m4);
  }
  for (int p = 0; p < m; ++p)
    for (int q = 0; q < m; ++q)
      for (int r = 0; r < m; ++r)
        for (int s = 0; s < m; ++s) {
          const int P = active[p], Q = active[q], R = active[r], S = active[s];
          const auto idx = utils::index4(p, q, r, s, m);
          result.two_body[1][idx] = chemist(two_body, 0, 1, P, R, Q, S, norb);
          if (!spin_free) {
            result.two_body[0][idx] =
                chemist(two_body, 0, 0, P, R, Q, S, norb) -
                chemist(two_body, 0, 0, P, S, Q, R, norb);
            result.two_body[2][idx] =
                chemist(two_body, 1, 1, P, R, Q, S, norb) -
                chemist(two_body, 1, 1, P, S, Q, R, norb);
          }
        }
  return result;
}

// Chemist integrals (ai|bj) over semicanonical particles a, b (active and
// virtual orbitals) and holes i, j (core and active orbitals), the only ones
// that excitation couplings read. When no Fock block was rotated, elements are
// read directly from the unrotated window integrals.
struct ExcitationIntegrals {
  std::optional<TwoBodyViews> raw;
  int norb = 0;
  // Position of each window orbital among the particles and the holes.
  std::vector<int> particle, hole;
  std::size_t particles = 0, holes = 0;
  // aa, ab and bb blocks with a, i of the first spin; spin-free input keeps
  // only the first.
  std::array<Eigen::VectorXd, 3> blocks;
  bool spin_free = false;

  double operator()(int left, int right, int a, int i, int b, int j) const {
    if (raw) return chemist(*raw, left, right, a, i, b, j, norb);
    if (left > right) return (*this)(right, left, b, j, a, i);
    const auto pair = [this](int particle_orbital, int hole_orbital) {
      return static_cast<std::size_t>(particle[particle_orbital]) * holes +
             hole[hole_orbital];
    };
    return blocks[spin_free ? 0 : left + right]
                 [pair(a, i) * particles * holes + pair(b, j)];
  }
};

std::pair<std::vector<int>, std::vector<int>> particle_hole_roles(
    const Roles& roles) {
  std::vector<int> particles(roles[1]), holes(roles[0]);
  particles.insert(particles.end(), roles[2].begin(), roles[2].end());
  holes.insert(holes.end(), roles[1].begin(), roles[1].end());
  return {std::move(particles), std::move(holes)};
}

// The semicanonical rotation keeps each role, so the excitation integrals
// follow from the same block of the window integrals.
ExcitationIntegrals excitation_integrals(
    const TwoBodyViews& two_body, const Roles& roles,
    const std::array<Eigen::MatrixXd, 2>& rotation, bool spin_free) {
  const int norb = static_cast<int>(rotation[0].rows());
  const auto [particles, holes] = particle_hole_roles(roles);
  ExcitationIntegrals result{std::nullopt,
                             norb,
                             std::vector<int>(norb, -1),
                             std::vector<int>(norb, -1),
                             particles.size(),
                             holes.size(),
                             {},
                             spin_free};
  for (std::size_t k = 0; k < particles.size(); ++k)
    result.particle[particles[k]] = static_cast<int>(k);
  for (std::size_t k = 0; k < holes.size(); ++k)
    result.hole[holes[k]] = static_cast<int>(k);
  const auto np = static_cast<Eigen::Index>(particles.size()),
             nh = static_cast<Eigen::Index>(holes.size()),
             size = np * nh * np * nh;
  const Eigen::Index pairs = static_cast<Eigen::Index>(norb) * norb;
  std::vector<Eigen::Index> particle_hole;
  for (const int a : particles)
    for (const int i : holes)
      particle_hole.push_back(static_cast<Eigen::Index>(a) * norb + i);
  for (int block = 0; block < (spin_free ? 1 : 3); ++block) {
    const int first = block == 2, second = block != 0;
    Eigen::VectorXd current(size);
    Eigen::Map<RowMatrix>(current.data(), np * nh, np * nh) =
        Eigen::Map<const RowMatrix>(two_body[block]->data(), pairs, pairs)(
            particle_hole, particle_hole);
    const std::array<Eigen::MatrixXd, 4> axis_rotation{
        rotation[first](particles, particles), rotation[first](holes, holes),
        rotation[second](particles, particles), rotation[second](holes, holes)};
    const std::array<const Eigen::MatrixXd*, 4> pointers{
        &axis_rotation[0], &axis_rotation[1], &axis_rotation[2],
        &axis_rotation[3]};
    result.blocks[block].resize(size);
    rotate_axes(current.data(), result.blocks[block].data(), size, pointers);
  }
  return result;
}

// Fock matrices, excitation integrals and active reference tensors in the
// orbitals that diagonalize the core, active and virtual blocks of the
// generalized Fock.
struct Semicanonical {
  std::array<Eigen::MatrixXd, 2> fock;
  ExcitationIntegrals integrals;
  std::array<Eigen::MatrixXd, 2> active_rotation, gamma;
  std::optional<data::SymmetryBlockedTensor<4>> lambda2;
  bool active_rotated = false;
};

Semicanonical semicanonicalize(
    const data::SymmetryBlockedTensor<2>& core_fock,
    const data::SymmetryBlockedTensor<4>& two_body,
    const TwoBodyViews& two_body_raw,
    const data::SymmetryBlockedTensor<2>& one_rdm,
    std::optional<data::SymmetryBlockedTensor<4>> two_cumulant,
    const Roles& roles, double flow, bool spin_free) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const int norb = static_cast<int>(core_fock.block({a, a}).rows());
  const std::array<Eigen::MatrixXd, 2> gamma{one_rdm.block({a, a}),
                                             one_rdm.block({b, b})};
  Eigen::MatrixXd active_density_a = Eigen::MatrixXd::Zero(norb, norb);
  active_density_a(roles[1], roles[1]) = gamma[0];
  Eigen::MatrixXd active_density_b;
  if (!spin_free) {
    active_density_b = Eigen::MatrixXd::Zero(norb, norb);
    active_density_b(roles[1], roles[1]) = gamma[1];
  }
  const auto active_density = data::make_spin_diagonal_rank2_sbt(
      active_density_a, spin_free ? active_density_a : active_density_b,
      spin_free);
  const auto fock_sbt =
      utils::generalized_fock_matrix(core_fock, two_body, active_density);

  std::vector<std::vector<std::size_t>> blocks;
  blocks.reserve(roles.size());
  for (const auto& role_indices : roles)
    blocks.emplace_back(role_indices.begin(), role_indices.end());
  // Leaving a block unrotated neglects its off-diagonal Fock elements e,
  // which shifts each coupled channel's contribution to H_eff by about
  // e * V^2 * max|dr/dD| <= 2s * e * V^2 for r(D) = (1 - exp(-2s*D^2))/D. A
  // Hartree-Fock reference on converged canonical orbitals leaves e near its
  // convergence threshold.
  const double semicanonical_tolerance = 1e-6 / std::max(1.0, 2.0 * flow);
  const auto rotation_sbt =
      utils::semicanonical_rotation(fock_sbt, blocks, semicanonical_tolerance);
  const std::array<Eigen::MatrixXd, 2> rotation{rotation_sbt.block({a, a}),
                                                rotation_sbt.block({b, b})};
  const bool rotated = !rotation[0].isIdentity(0.0) ||
                       (!spin_free && !rotation[1].isIdentity(0.0));

  Semicanonical result;
  for (const int spin : {0, 1})
    result.active_rotation[spin] = rotation[spin](roles[1], roles[1]);
  result.active_rotated =
      !result.active_rotation[0].isIdentity(0.0) ||
      (!spin_free && !result.active_rotation[1].isIdentity(0.0));

  if (rotated) {
    result.integrals =
        excitation_integrals(two_body_raw, roles, rotation, spin_free);
    const auto rotated_fock = utils::transform_one_body(fock_sbt, rotation_sbt);
    result.fock = {rotated_fock.block({a, a}), rotated_fock.block({b, b})};
  } else {
    result.fock = {fock_sbt.block({a, a}), fock_sbt.block({b, b})};
    result.integrals =
        ExcitationIntegrals{two_body_raw, norb, {}, {}, 0, 0, {}, spin_free};
  }
  result.gamma = gamma;
  result.lambda2 = std::move(two_cumulant);
  if (!result.active_rotated) return result;
  const auto active_rot_sbt = data::make_spin_diagonal_rank2_sbt(
      result.active_rotation[0], result.active_rotation[1], spin_free);
  const auto rotated_gamma = utils::transform_one_body(one_rdm, active_rot_sbt);
  result.gamma = {rotated_gamma.block({a, a}), rotated_gamma.block({b, b})};
  if (result.lambda2)
    result.lambda2 = utils::transform_two_body(*result.lambda2, active_rot_sbt);
  return result;
}

struct FlowFactors {
  double inverse, decay;
};
// (1 - exp(-s D^2)) / D and exp(-s D^2) for gap D and flow s.
FlowFactors flow_factors(double gap, double flow) {
  if (gap == 0) return {0, 1};
  // expm1 rather than 1-exp avoids cancellation for small s*gap^2.
  const double exponent = flow * gap * gap;
  return {-std::expm1(-exponent) / gap, std::exp(-exponent)};
}

struct Channels {
  const ExcitationIntegrals& integrals;
  Eigen::VectorXd energies;
  int norb;
  double flow;
};

// T1 and the de-excitation blocks of the dressed one-body Hamiltonian over
// window spin orbitals, creator first.
struct OneBody {
  Eigen::MatrixXd cluster, hamiltonian;
};

OneBody one_body_operators(const Channels& channels,
                           const std::array<Eigen::MatrixXd, 2>& fock,
                           const std::array<Eigen::MatrixXd, 2>& gamma,
                           const Roles& roles,
                           const std::array<Roles, 2>& spin_roles,
                           bool spin_free, CouplingDiagnostics& diagnostics) {
  const int norb = channels.norb, m = static_cast<int>(roles[1].size());
  const auto& eps = channels.energies;
  OneBody result{Eigen::MatrixXd::Zero(2 * norb, 2 * norb),
                 Eigen::MatrixXd::Zero(2 * norb, 2 * norb)};
  const auto [particles, holes] = particle_hole_roles(roles);
  std::vector<char> is_active(norb, 0);
  for (const int orbital : roles[1]) is_active[orbital] = 1;
  for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin)
    for (const int a : particles)
      for (const int i : holes) {
        if (is_active[a] && is_active[i]) continue;
        const int particle = a + spin * norb, hole = i + spin * norb;
        double b = 0;
        for (const int other : {0, 1}) {
          const auto& active = spin_roles[other][1];
          for (int x = 0; x < m; ++x)
            for (int u = 0; u < m; ++u) {
              if (x == u || gamma[other](x, u) == 0.0) continue;
              const int x_orb = roles[1][x], u_orb = roles[1][u];
              if (other == spin && (a == x_orb || i == u_orb)) continue;
              const double ch_gap = (eps[hole] + eps[active[u]]) -
                                    (eps[particle] + eps[active[x]]);
              const double ch_coupling =
                  other == spin
                      ? channels.integrals(spin, spin, a, i, x_orb, u_orb) -
                            channels.integrals(spin, spin, a, u_orb, x_orb, i)
                      : channels.integrals(spin, other, a, i, x_orb, u_orb);
              b += (eps[active[x]] - eps[active[u]]) * gamma[other](x, u) *
                   (ch_coupling * flow_factors(ch_gap, channels.flow).inverse);
            }
        }
        const double gap = eps[hole] - eps[particle],
                     coupling = fock[spin](a, i) + b;
        const auto factors = flow_factors(gap, channels.flow);
        result.cluster(particle, hole) = coupling * factors.inverse;
        diagnostics.record(gap, coupling, result.cluster(particle, hole));
        result.hamiltonian(hole, particle) =
            fock[spin](a, i) * (1 + factors.decay) + b * factors.decay;
      }
  if (spin_free) {
    result.cluster.bottomRightCorner(norb, norb) =
        result.cluster.topLeftCorner(norb, norb);
    result.hamiltonian.bottomRightCorner(norb, norb) =
        result.hamiltonian.topLeftCorner(norb, norb);
  }
  return result;
}

// Fills matching excitation T(p,q,r,s) and de-excitation dressed-H(r,s,p,q)
// blocks in one pass; T blocks record their couplings.
void fill_two_body_pair(const Channels& channels,
                        const std::array<const std::vector<int>*, 4>& axes,
                        const std::array<int, 4>& spins, double* t_data,
                        double* h_data, CouplingDiagnostics& diagnostics) {
  const auto& a0 = *axes[0];
  const auto& a1 = *axes[1];
  const auto& a2 = *axes[2];
  const auto& a3 = *axes[3];
  const std::size_t e0 = a0.size(), e1 = a1.size(), e2 = a2.size(),
                    e3 = a3.size();
  const std::size_t e01 = e0 * e1, e23 = e2 * e3;
  const int norb = channels.norb;
  const int s0 = spins[0], s1 = spins[1], s2 = spins[2], s3 = spins[3];
  const bool same_spin = s0 == s1;
  const bool direct_opposite = !same_spin && s0 == s2;
  const double* eps0 = channels.energies.data() + s0 * norb;
  const double* eps1 = channels.energies.data() + s1 * norb;
  const double* eps2 = channels.energies.data() + s2 * norb;
  const double* eps3 = channels.energies.data() + s3 * norb;
  const auto outer = static_cast<std::ptrdiff_t>(e01);
#pragma omp parallel
  {
    CouplingDiagnostics local(diagnostics.floor);
#pragma omp for schedule(static)
    for (std::ptrdiff_t flat01 = 0; flat01 < outer; ++flat01) {
      const auto idx01 = static_cast<std::size_t>(flat01);
      const int p = a0[idx01 / e1], q = a1[idx01 % e1];
      const std::size_t t_base = idx01 * e23;
      if (same_spin && p == q) {
        if (t_data != nullptr) std::fill_n(t_data + t_base, e23, 0.0);
        if (h_data != nullptr)
          for (std::size_t idx23 = 0; idx23 < e23; ++idx23)
            h_data[idx23 * e01 + idx01] = 0.0;
        continue;
      }
      const double epq = eps0[p] + eps1[q];
      for (std::size_t i2 = 0; i2 < e2; ++i2) {
        const int r = a2[i2];
        const std::size_t t_row = t_base + i2 * e3;
        const std::size_t h_row = i2 * e3 * e01 + idx01;
        for (std::size_t i3 = 0; i3 < e3; ++i3) {
          const int s = a3[i3];
          if (same_spin && r == s) {
            if (t_data != nullptr) t_data[t_row + i3] = 0.0;
            if (h_data != nullptr) h_data[h_row + i3 * e01] = 0.0;
            continue;
          }
          const double gap = (eps2[r] + eps3[s]) - epq;
          const double coupling =
              same_spin ? channels.integrals(s0, s0, p, r, q, s) -
                              channels.integrals(s0, s0, p, s, q, r)
              : direct_opposite ? channels.integrals(s0, s1, p, r, q, s)
                                : -channels.integrals(s0, s1, p, s, q, r);
          const auto factors = flow_factors(gap, channels.flow);
          if (t_data != nullptr) {
            const double amplitude = coupling * factors.inverse;
            t_data[t_row + i3] = amplitude;
            local.record(gap, coupling, amplitude);
          }
          if (h_data != nullptr)
            h_data[h_row + i3 * e01] = coupling * (1.0 + factors.decay);
        }
      }
    }
#pragma omp critical(dsrg_pair_diagnostics)
    diagnostics.merge(local);
  }
}

// Combines [Htilde,T] with its adjoint, rotates it back to the reference
// orbitals when the active block was semicanonicalized and adds it in bare
// normal order.
void add_projection(Operator delta,
                    const std::array<Eigen::MatrixXd, 2>& active_rotation,
                    bool active_rotated, bool spin_free,
                    const data::SymmetryBlockedTensor<2>& one_rdm,
                    const data::SymmetryBlockedTensor<4>& two_rdm,
                    Operator& result) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const int m = static_cast<int>(delta.one_body[0].rows());
  const Eigen::Index m4 = n4(m);
  const std::array<const Eigen::MatrixXd*, 2> gamma{&one_rdm.block({a, a}),
                                                    &one_rdm.block({b, b})};
  const auto hermitian_average = [m](Eigen::VectorXd& v) {
    Eigen::Map<RowMatrix> pairs(v.data(), m * m, m * m);
    pairs = 0.5 * (pairs + pairs.transpose()).eval();
  };
  for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin)
    delta.one_body[spin] =
        0.5 * (delta.one_body[spin] + delta.one_body[spin].transpose()).eval();
  for (const int block : {0, 1, 2})
    if (!spin_free || block == 1) hermitian_average(delta.two_body[block]);
  if (active_rotated) {
    const std::array<Eigen::MatrixXd, 2> back{
        active_rotation[0].transpose(), spin_free
                                            ? active_rotation[0].transpose()
                                            : active_rotation[1].transpose()};
    for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin)
      delta.one_body[spin] =
          back[spin].transpose() * delta.one_body[spin] * back[spin];
    for (const int block : {0, 1, 2}) {
      if (spin_free && block != 1) continue;
      const int s0 = block == 2 ? 1 : 0, s1 = block == 0 ? 0 : 1;
      const std::array<const Eigen::MatrixXd*, 4> rots{&back[s0], &back[s1],
                                                       &back[s0], &back[s1]};
      rotate_axes(delta.two_body[block].data(), delta.two_body[block].data(),
                  m4, rots);
    }
  }
  if (spin_free) delta.one_body[1] = delta.one_body[0];

  const auto& ab = delta.two_body[1];
  const auto same = [&](int spin, int p, int q, int r, int s) {
    const auto idx = utils::index4(p, q, r, s, m);
    return spin_free ? ab[idx] - ab[utils::index4(p, q, s, r, m)]
                     : delta.two_body[2 * spin][idx];
  };
  for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin) {
    for (int p = 0; p < m; ++p)
      for (int q = 0; q < m; ++q) {
        double shift = 0.0;
        for (int r = 0; r < m; ++r)
          for (int s = 0; s < m; ++s) {
            const double mixed = spin == 0 ? ab[utils::index4(p, r, q, s, m)]
                                           : ab[utils::index4(r, p, s, q, m)];
            shift += same(spin, p, r, q, s) * (*gamma[spin])(r, s) +
                     mixed * (*gamma[1 - spin])(r, s);
          }
        delta.one_body[spin](p, q) -= shift;
      }
  }
  if (spin_free) delta.one_body[1] = delta.one_body[0];
  const auto& r2_aa = two_rdm.block({a, a, a, a});
  const auto& r2_ab = two_rdm.block({a, a, b, b});
  const auto& r2_bb = two_rdm.block({b, b, b, b});
  double two_expectation = 0.0;
  for (int p = 0; p < m; ++p) {
    double sum = 0.0;
    for (int q = 0; q < m; ++q)
      for (int r = 0; r < m; ++r)
        for (int s = 0; s < m; ++s) {
          const auto phys = utils::index4(p, q, r, s, m);
          const auto chem = utils::index4(p, r, q, s, m);
          sum += 0.25 * same(0, p, q, r, s) * r2_aa[chem] +
                 ab[phys] * r2_ab[chem] +
                 0.25 * same(1, p, q, r, s) * r2_bb[chem];
        }
    two_expectation += sum;
  }
  result.scalar +=
      delta.scalar - (delta.one_body[0].array() * gamma[0]->array()).sum() -
      (delta.one_body[1].array() * gamma[1]->array()).sum() - two_expectation;
  for (const int spin : {0, 1}) result.one_body[spin] += delta.one_body[spin];
  result.two_body[1] += delta.two_body[1];
  if (!spin_free) {
    result.two_body[0] += delta.two_body[0];
    result.two_body[2] += delta.two_body[2];
  }
}

// Position of role i (core), u (active) or a (virtual) in `Roles`.
std::size_t role_position(wchar_t role) {
  return role == L'i' ? 0 : role == L'u' ? 1 : 2;
}

namespace sq = sequant;
using Indices = std::vector<sq::Index>;

const sq::Context& mr_context() {
  static const sq::Context context(
      {.index_basis_registry_shared_ptr = sq::mbpt::make_mr_spaces(),
       .vacuum = sq::Vacuum::MultiProduct});
  return context;
}

// A creator-first block that creates no `low` orbital, annihilates no `high`
// one and leaves the CAS: T excites (low i, high a), H de-excites.
bool excites(const Indices& indices, wchar_t low, wchar_t high) {
  const std::size_t half = indices.size() / 2;
  bool leaves_cas = false;
  for (std::size_t k = 0; k < indices.size(); ++k) {
    const wchar_t r = indices[k].space().base_key()[0];
    if (k < half && r == low) return false;
    if (k >= half && r == high) return false;
    leaves_cas = leaves_cas || r != L'u';
  }
  return leaves_cas;
}

sq::Tensor tensor(const std::wstring& label, const Indices& indices,
                  sq::Symmetry perm = sq::Symmetry::Nonsymm) {
  const auto middle = indices.begin() + indices.size() / 2;
  return sq::Tensor(
      label, sq::bra(Indices(indices.begin(), middle)),
      sq::ket(Indices(middle, indices.end())),
      sq::TensorSymmetries{.perm = perm,
                           .column = perm == sq::Symmetry::Antisymm
                                         ? sq::ColumnSymmetry::Symm
                                         : sq::ColumnSymmetry::Nonsymm});
}

std::span<const sq::ExprPtr> summands(const sq::ExprPtr& expression) {
  if (expression->is<sq::Sum>()) {
    const auto& terms = expression->as<sq::Sum>().summands();
    return {terms.data(), terms.size()};
  }
  return {&expression, 1};
}

// A term of a Wick expansion: its coefficient, the creator then annihilator
// indices of its residual operator, and its densities D (particle), Q (hole)
// and K (cumulant), each with its bra then ket indices.
struct WickTerm {
  double coefficient = 1;
  Indices output;
  std::vector<std::pair<wchar_t, Indices>> densities;
};

WickTerm read_term(const sq::ExprPtr& term) {
  WickTerm result;
  std::vector<sq::ExprPtr> factors{term};
  if (term->is<sq::Product>()) {
    const auto& product = term->as<sq::Product>();
    result.coefficient = sq::Constant(product.scalar()).value<double>();
    factors.assign(product.factors().begin(), product.factors().end());
  }
  for (const auto& factor : factors) {
    if (factor->is<sq::FNOperator>()) {
      const auto& residual = factor->as<sq::FNOperator>();
      for (const auto& item : residual.creators())
        result.output.push_back(item.index());
      for (const auto& item : residual.annihilators())
        result.output.push_back(item.index());
      continue;
    }
    const auto& density = factor->as<sq::Tensor>();
    // A density's creator slots are its ket. Preserve this variance: they
    // contract with the bra of an operator coefficient.
    Indices order(density.bra().begin(), density.bra().end());
    order.insert(order.end(), density.ket().begin(), density.ket().end());
    wchar_t label;
    if (density.label() == sq::density::rdm_label())
      label = L'D';
    else if (density.label() == sq::density::hole_rdm_label())
      label = L'Q';
    else if (density.label() == sq::density::cumulant_label() &&
             density.rank() <= 2)
      label = L'K';
    else
      throw std::logic_error("DSRG-PT2: unexpected Wick contraction.");
    result.densities.emplace_back(label, std::move(order));
  }
  return result;
}

// Adds the products of densities, H and T that one Wick term of [H, T]
// contributes. A one-particle contraction over the filled core (D) or the
// empty virtuals (Q) is a Kronecker delta, so each D or Q is expanded into
// its active part and that delta. Only T excitations are kept.
void expand_core_and_virtual(const WickTerm& term, const Indices& slots, int h,
                             double normalization,
                             std::array<sq::ExprPtr, 3>& sums) {
  const auto& densities = term.densities;
  std::vector<std::size_t> pairs;
  for (std::size_t k = 0; k < densities.size(); ++k)
    if (densities[k].first != L'K') pairs.push_back(k);
  const std::size_t rank = term.output.size() / 2;
  for (std::size_t mask = 0; mask < (std::size_t{1} << pairs.size()); ++mask) {
    std::map<sq::Index, sq::Index> renamed;
    for (std::size_t k = 0; k < term.output.size(); ++k)
      renamed.emplace(term.output[k],
                      sq::Index(L"u_" + std::to_wstring(k + 1)));
    std::vector<bool> dropped(densities.size(), false);
    for (std::size_t bit = 0; bit < pairs.size(); ++bit) {
      if (!(mask >> bit & 1)) continue;
      const auto& [label, axes] = densities[pairs[bit]];
      std::wstring name(axes[0].label());
      name[0] = label == L'D' ? L'i' : L'a';
      const sq::Index merged(name);
      renamed.emplace(axes[0], merged);
      renamed.emplace(axes[1], merged);
      dropped[pairs[bit]] = true;
    }
    const auto rename = [&](Indices indices) {
      for (auto& index : indices)
        if (const auto it = renamed.find(index); it != renamed.end())
          index = it->second;
      return indices;
    };
    const auto hamiltonian =
        rename(Indices(slots.begin(), slots.begin() + 2 * h));
    const auto cluster = rename(Indices(slots.begin() + 2 * h, slots.end()));
    if (!excites(cluster, L'i', L'a')) continue;
    if (!excites(hamiltonian, L'a', L'i'))
      throw std::logic_error("DSRG-PT2: unexpected Hamiltonian block.");
    auto expr = sq::ex<sq::Constant>(term.coefficient * normalization);
    for (std::size_t k = 0; k < densities.size(); ++k)
      if (!dropped[k]) {
        const auto symm = densities[k].first == L'K' ? sq::Symmetry::Antisymm
                                                     : sq::Symmetry::Nonsymm;
        expr *= sq::ex<sq::Tensor>(tensor(std::wstring(1, densities[k].first),
                                          rename(densities[k].second), symm));
      }
    expr *= sq::ex<sq::Tensor>(
        tensor(L"H", hamiltonian,
               h == 2 ? sq::Symmetry::Antisymm : sq::Symmetry::Nonsymm));
    expr *= sq::ex<sq::Tensor>(tensor(
        L"T", cluster,
        cluster.size() == 4 ? sq::Symmetry::Antisymm : sq::Symmetry::Nonsymm));
    sums[rank] += expr;
  }
}

// Reference-normal-ordered [H, T] expressions over the CAS: index 0 omits
// cumulants, index 1 includes two-body cumulants.
const std::array<sq::ExprPtr, 2>& commutator_expressions() {
  static const std::array<sq::ExprPtr, 2> cached = [] {
    auto mr_scope = sq::set_scoped_default_context(mr_context());
    std::array<sq::ExprPtr, 3> sums{sq::ex<sq::Constant>(0),
                                    sq::ex<sq::Constant>(0),
                                    sq::ex<sq::Constant>(0)};
    for (int h : {1, 2})
      for (int t : {1, 2}) {
        Indices slots;
        for (int k = 0; k < 2 * (h + t); ++k)
          slots.emplace_back(L"u_" + std::to_wstring(k + 5));
        auto context = sq::get_default_context();
        sq::container::set<sq::Index> external(slots.begin(), slots.end());
        context.set(
            sq::CanonicalizeOptions::default_options().copy_and_set(external));
        auto restore = sq::set_scoped_default_context(context);
        const auto op = [&](int start, int rank) {
          const auto first = slots.begin() + start;
          return sq::ex<sq::FNOperator>(
              sq::cre(Indices(first, first + rank)),
              sq::ann(Indices(first + rank, first + 2 * rank)));
        };
        const auto lhs = op(0, h), rhs = op(2 * h, t);
        const auto wick = sq::simplify(sq::FWickTheorem(lhs * rhs - rhs * lhs)
                                           .full_contractions(false)
                                           .use_topology(false)
                                           .max_cumulant_rank(2)
                                           .compute());
        for (const auto& expression : summands(wick)) {
          const auto term = read_term(expression);
          if (term.output.size() > 4) continue;
          const double normalization =
              1.0 / ((h == 2 ? 4.0 : 1.0) * (t == 2 ? 4.0 : 1.0));
          expand_core_and_virtual(term, slots, h, normalization, sums);
        }
      }
    std::array<sq::ExprPtr, 2> result{sq::ex<sq::Constant>(0),
                                      sq::ex<sq::Constant>(0)};
    for (std::size_t rank = 0; rank < sums.size(); ++rank) {
      Indices output;
      for (std::size_t k = 0; k < 2 * rank; ++k)
        output.emplace_back(L"u_" + std::to_wstring(k + 1));
      auto context = sq::get_default_context();
      sq::container::set<sq::Index> external(output.begin(), output.end());
      context.set(
          sq::CanonicalizeOptions::default_options().copy_and_set(external));
      auto restore = sq::set_scoped_default_context(context);
      auto combined = sq::simplify(sums[rank]);
      sq::ExprPtr residual_op;
      if (rank > 0)
        residual_op = sq::ex<sq::FNOperator>(
            sq::cre(Indices(output.begin(), output.begin() + rank)),
            sq::ann(Indices(output.begin() + rank, output.end())));
      for (const auto& term : summands(combined)) {
        if (term->is_zero()) continue;
        std::size_t cumulant_rank = 0;
        if (term->is<sq::Product>())
          for (const auto& factor : term->as<sq::Product>().factors())
            if (factor->is<sq::Tensor>() &&
                factor->as<sq::Tensor>().label() == L"K")
              cumulant_rank =
                  std::max(cumulant_rank, factor->as<sq::Tensor>().bra_rank());
        auto full =
            residual_op ? term->clone() * residual_op->clone() : term->clone();
        if (cumulant_rank == 0) result[0] += full->clone();
        result[1] += std::move(full);
      }
    }
    return result;
  }();
  return cached;
}

// Active scalar, one- and two-body projections of [Htilde,T] in reference
// normal order, over active spatial orbitals and before combining with its
// adjoint. `extents` count the core, active and virtual orbitals; `gamma`
// holds the alpha and beta active 1-RDMs.
Operator projected_commutator(
    const std::array<std::size_t, 3>& extents, const Roles& roles,
    const std::array<Roles, 2>& spin_roles, const Channels& channels,
    const OneBody& singles, const std::array<Eigen::MatrixXd, 2>& gamma,
    std::optional<data::SymmetryBlockedTensor<4>> lambda2, bool spin_free,
    CouplingDiagnostics& diagnostics) {
  auto mr_scope = sq::set_scoped_default_context(mr_context());
  const sequant_evaluation::SpaceExtents space_extents{
      {L"i", {extents[0], extents[0]}},
      {L"u", {extents[1], extents[1]}},
      {L"a", {extents[2], extents[2]}}};
  const auto m = static_cast<Eigen::Index>(extents[1]);
  const auto a = data::axes::alpha(), b = data::axes::beta();

  const auto provide_leaves =
      [&](std::span<const sequant_evaluation::LeafBlock> blocks,
          const sequant_evaluation::LeafAllocator& allocate) {
        using ExcitationKey =
            std::pair<std::array<wchar_t, 4>, std::array<int, 4>>;
        struct TwoBodyRequest {
          std::optional<std::size_t> t_index, h_index;
        };
        std::map<ExcitationKey, TwoBodyRequest> two_body_map;

        for (std::size_t idx = 0; idx < blocks.size(); ++idx) {
          const auto& blk = blocks[idx];
          const wchar_t label = blk.label[0];
          if ((label == L'H' || label == L'T') && blk.spaces.size() == 4) {
            std::array<wchar_t, 4> ex_roles;
            std::array<int, 4> ex_spins;
            for (std::size_t k = 0; k < 4; ++k) {
              const std::size_t src = label == L'T' ? k : (k + 2) % 4;
              ex_roles[k] = blk.spaces[src][0];
              ex_spins[k] = blk.spins[src];
            }
            if (spin_free && ex_spins[0] == 1)
              for (int& s : ex_spins) s = 1 - s;
            auto& req = two_body_map[{ex_roles, ex_spins}];
            (label == L'T' ? req.t_index : req.h_index) = idx;
            continue;
          }
          auto data = allocate(idx);
          if (label == L'K') {
            const std::size_t beta = static_cast<std::size_t>(
                std::count(blk.spins.begin(), blk.spins.begin() + 2, 1));
            const Eigen::VectorXd& src =
                beta == 0   ? lambda2->block({a, a, a, a})
                : beta == 1 ? lambda2->block({a, a, b, b})
                            : lambda2->block({b, b, b, b});
            // Transpose from QDK chemist (p, r, q, s) to creator-first
            // (p, q, r, s).
            for (std::size_t p = 0; p < extents[1]; ++p)
              for (std::size_t q = 0; q < extents[1]; ++q)
                for (std::size_t r = 0; r < extents[1]; ++r)
                  for (std::size_t s = 0; s < extents[1]; ++s)
                    data[utils::index4(p, q, r, s, extents[1])] =
                        src(static_cast<Eigen::Index>(
                            utils::index4(p, r, q, s, extents[1])));
          } else if (label == L'H' || label == L'T') {
            const auto& row_axis =
                spin_roles[blk.spins[0]][role_position(blk.spaces[0][0])];
            const auto& col_axis =
                spin_roles[blk.spins[1]][role_position(blk.spaces[1][0])];
            const auto& matrix =
                label == L'T' ? singles.cluster : singles.hamiltonian;
            Eigen::Map<RowMatrix>(data.data(), row_axis.size(),
                                  col_axis.size()) = matrix(row_axis, col_axis);
          } else {
            const auto& g = gamma[blk.spins[0]];
            Eigen::Map<RowMatrix> out(data.data(), m, m);
            if (label == L'D')
              out = g.transpose();
            else
              out = Eigen::MatrixXd::Identity(m, m) - g.transpose();
          }
        }
        lambda2.reset();

        for (const auto& [ex_key, req] : two_body_map) {
          const auto& [ex_roles, ex_spins] = ex_key;
          std::array<const std::vector<int>*, 4> axes;
          for (std::size_t k = 0; k < 4; ++k)
            axes[k] = &roles[role_position(ex_roles[k])];
          double* t_ptr = req.t_index ? allocate(*req.t_index).data() : nullptr;
          double* h_ptr = req.h_index ? allocate(*req.h_index).data() : nullptr;
          fill_two_body_pair(channels, axes, ex_spins, t_ptr, h_ptr,
                             diagnostics);
        }
      };

  return sequant_evaluation::evaluate(commutator_expressions()[lambda2 ? 1 : 0],
                                      space_extents, L"u", spin_free,
                                      provide_leaves);
}

bool has_nonzero_cumulant(const data::SymmetryBlockedTensor<4>& cumulant,
                          bool spin_free) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  if (cumulant.block({a, a, a, a}).cwiseAbs().maxCoeff() > 0.0 ||
      cumulant.block({a, a, b, b}).cwiseAbs().maxCoeff() > 0.0) {
    return true;
  }
  return !spin_free && cumulant.block({b, b, b, b}).cwiseAbs().maxCoeff() > 0.0;
}
}  // namespace

void Diagnostics::merge(const Diagnostics& other) {
  min_gap = std::min(min_gap, other.min_gap);
  max_amplitude = std::max(max_amplitude, other.max_amplitude);
}

DownfoldResult downfold(
    const data::SymmetryBlockedTensor<2>& one_body,
    const data::SymmetryBlockedTensor<4>& two_body, double core_energy,
    const std::optional<std::pair<data::SymmetryBlockedTensor<2>,
                                  data::SymmetryBlockedTensor<4>>>& rdms,
    const Roles& roles, double flow, bool spin_free) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const int norb = static_cast<int>(one_body.block({a, a}).rows());
  const auto spin = spin_orbitals(roles, norb);
  const auto two_body_raw = two_body_views(two_body);
  Eigen::MatrixXd core_density_mat = Eigen::MatrixXd::Zero(norb, norb);
  for (const int core : roles[0]) core_density_mat(core, core) = 1.0;
  const auto core_density = data::make_spin_diagonal_rank2_sbt(
      core_density_mat, core_density_mat, /*restricted=*/true);
  const auto core_fock =
      utils::generalized_fock_matrix(one_body, two_body, core_density);
  auto result = bare_operator(one_body, core_fock, two_body_raw, core_energy,
                              roles, spin_free);
  if (!rdms) return {std::move(result), {}};
  const auto& [one_rdm, two_rdm] = *rdms;

  std::optional<data::SymmetryBlockedTensor<4>> two_cumulant;
  auto computed_cumulant = utils::two_body_cumulant(one_rdm, two_rdm);
  if (has_nonzero_cumulant(computed_cumulant, spin_free)) {
    two_cumulant = std::move(computed_cumulant);
  }
  auto basis =
      semicanonicalize(core_fock, two_body, two_body_raw, one_rdm,
                       std::move(two_cumulant), roles, flow, spin_free);
  Eigen::VectorXd energies(2 * norb);
  energies << basis.fock[0].diagonal(), basis.fock[1].diagonal();
  CouplingDiagnostics diagnostics(
      roundoff * std::max({energies.cwiseAbs().maxCoeff(),
                           one_body.block({a, a}).cwiseAbs().maxCoeff(),
                           one_body.block({b, b}).cwiseAbs().maxCoeff()}));
  const Channels channels{basis.integrals, std::move(energies), norb, flow};
  const auto singles = one_body_operators(channels, basis.fock, basis.gamma,
                                          roles, spin, spin_free, diagnostics);
  auto delta =
      projected_commutator({roles[0].size(), roles[1].size(), roles[2].size()},
                           roles, spin, channels, singles, basis.gamma,
                           std::move(basis.lambda2), spin_free, diagnostics);
  add_projection(std::move(delta), basis.active_rotation, basis.active_rotated,
                 spin_free, one_rdm, two_rdm, result);
  return {std::move(result), diagnostics};
}
}  // namespace qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail
