// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "dsrg_pt2_kernel.hpp"

#include <btas/btas.h>
#include <qdk/chemistry/scf/util/blas_threads.h>

#include <Eigen/Dense>
#include <SeQuant/core/density.hpp>
#include <SeQuant/core/eval/backends/btas/eval_expr.hpp>
#include <SeQuant/core/eval/backends/btas/result.hpp>
#include <SeQuant/core/eval/eval.hpp>
#include <SeQuant/core/optimize/optimize.hpp>
#include <SeQuant/core/wick.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <qdk/chemistry/utils/mo_transforms.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail {
namespace {
using reference_rdms::ReferenceRdms;
using reference_rdms::spin_block_order;
using reference_rdms::SpinBlocks;
using utils::generalized_fock_matrices;
using utils::min_parallel_work;
using utils::rotate_axes;
using utils::rotate_one_body;
using utils::rotate_two_body;
using utils::RowMatrix;
using utils::semicanonical_rotation;
using utils::SemicanonicalRotation;
using utils::TwoBodyBlocks;

constexpr Eigen::Index batch_element_budget = Eigen::Index{1} << 25;
constexpr Eigen::Index three_body_thread_budget = Eigen::Index{1} << 27;
constexpr std::ptrdiff_t max_batch_items = 128;
constexpr double roundoff = 1e-12;

// Chemist (pq|rs) with p, q of spin `left` and r, s of spin `right`.
double chemist(const TwoBodyBlocks& two_body, int left, int right, int p, int q,
               int r, int s, int norb) {
  if (left == right)
    return two_body[2 * left].get()(utils::index4(p, q, r, s, norb));
  return left == 0 ? two_body[1].get()(utils::index4(p, q, r, s, norb))
                   : two_body[1].get()(utils::index4(r, s, p, q, norb));
}

// <pq||rs> over window spin orbitals spin * norb + orbital, from
// integrals(left, right, p, q, r, s) = (pq|rs) with p, q of spin left and r, s
// of spin right.
template <class Integrals>
double antisymmetrized(const Integrals& integrals, int norb, int p, int q,
                       int r, int s) {
  if (p == q || r == s) return 0;
  const int a = p / norb, b = q / norb, c = r / norb, d = s / norb;
  p %= norb, q %= norb, r %= norb, s %= norb;
  double value = 0;
  if (a == c && b == d) value += integrals(a, b, p, r, q, s);
  if (a == d && b == c) value -= integrals(a, b, p, s, q, r);
  return value;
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

// Rotates each axis of the spin blocks in place by the active rotation of its
// spin.
void rotate_blocks(SpinBlocks& blocks, std::size_t rank,
                   const std::array<Eigen::MatrixXd, 2>& rotation) {
  for (std::size_t beta = 0; beta < blocks.size(); ++beta) {
    std::vector<const Eigen::MatrixXd*> rotations(2 * rank);
    for (std::size_t axis = 0; axis < 2 * rank; ++axis)
      rotations[axis] = &rotation[axis % rank >= rank - beta];
    rotate_axes(blocks[beta].data(), blocks[beta].data(),
                static_cast<Eigen::Index>(blocks[beta].size()), rotations);
  }
}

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
Operator bare_operator(const std::array<Eigen::MatrixXd, 2>& one_body,
                       const std::array<Eigen::MatrixXd, 2>& core_fock,
                       const TwoBodyBlocks& two_body, double core_energy,
                       const Roles& roles, bool spin_free) {
  const int norb = static_cast<int>(one_body[0].rows()),
            m = static_cast<int>(roles[1].size());
  const Eigen::Index m4 = n4(m);
  const auto& active = roles[1];
  Operator result{core_energy,
                  {core_fock[0](active, active), core_fock[1](active, active)},
                  {}};
  for (const int spin : {0, 1})
    for (const int core : roles[0])
      result.scalar +=
          (one_body[spin](core, core) + core_fock[spin](core, core)) / 2;
  result.two[1].resize(m4);
  if (!spin_free) {
    result.two[0].resize(m4);
    result.two[2].resize(m4);
  }
#pragma omp parallel for schedule(static) if (m4 >= min_parallel_work)
  for (int p = 0; p < m; ++p)
    for (int q = 0; q < m; ++q)
      for (int r = 0; r < m; ++r)
        for (int s = 0; s < m; ++s) {
          const int P = active[p], Q = active[q], R = active[r], S = active[s];
          const auto idx = utils::index4(p, q, r, s, m);
          result.two[1][idx] = chemist(two_body, 0, 1, P, R, Q, S, norb);
          if (!spin_free) {
            result.two[0][idx] = chemist(two_body, 0, 0, P, R, Q, S, norb) -
                                 chemist(two_body, 0, 0, P, S, Q, R, norb);
            result.two[2][idx] = chemist(two_body, 1, 1, P, R, Q, S, norb) -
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
  std::optional<TwoBodyBlocks> raw;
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
    const TwoBodyBlocks& two_body, const Roles& roles,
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
  for (int block = 0; block < (spin_free ? 1 : 3); ++block) {
    const int first = block == 2, second = block != 0;
    const Eigen::VectorXd& source = two_body[block];
    Eigen::VectorXd current(size);
#pragma omp parallel for schedule(static) if (size >= min_parallel_work)
    for (Eigen::Index a = 0; a < np; ++a) {
      double* out = current.data() + a * nh * np * nh;
      for (const int i : holes)
        for (const int b : particles)
          for (const int j : holes)
            *out++ = source[utils::index4(particles[a], i, b, j, norb)];
    }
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
  SpinBlocks lambda2, lambda3;
  bool active_rotated = false;
};

Semicanonical semicanonicalize(const std::array<Eigen::MatrixXd, 2>& core_fock,
                               const TwoBodyBlocks& two_body,
                               ReferenceRdms& reference, const Roles& roles,
                               double flow, bool spin_free) {
  const int norb = static_cast<int>(core_fock[0].rows()),
            count = static_cast<int>(roles[1].size());
  std::array<Eigen::MatrixXd, 2> gamma;
  for (const int spin : {0, 1})
    gamma[spin] =
        Eigen::Map<const RowMatrix>(reference.one[spin].data(), count, count);
  const auto fock = generalized_fock_matrices(core_fock, two_body, roles[1],
                                              gamma, norb, spin_free);
  const std::vector<std::vector<int>> blocks(roles.begin(), roles.end());
  // Leaving a block unrotated neglects its off-diagonal Fock elements e,
  // which shifts H_eff by about e * V^2 * max|dr/dD| <= 2s * e * V^2 for
  // r(D) = (1 - exp(-2s*D^2))/D. A Hartree-Fock reference on converged
  // canonical orbitals leaves e near its convergence threshold.
  const double semicanonical_tolerance = 1e-6 / std::max(1.0, 2.0 * flow);
  std::array<SemicanonicalRotation, 2> rotation;
  rotation[0] =
      semicanonical_rotation(fock[0], blocks, semicanonical_tolerance);
  rotation[1] = spin_free ? rotation[0]
                          : semicanonical_rotation(fock[1], blocks,
                                                   semicanonical_tolerance);
  Semicanonical result;
  result.active_rotated =
      rotation[0].block_rotated[1] || rotation[1].block_rotated[1];
  if (rotation[0].rotated() || rotation[1].rotated()) {
    result.integrals = excitation_integrals(
        two_body, roles, {rotation[0].matrix, rotation[1].matrix}, spin_free);
    for (const int spin : {0, 1})
      result.fock[spin] =
          rotation[spin].rotated()
              ? rotate_one_body(fock[spin], rotation[spin].matrix)
              : fock[spin];
  } else {
    result.fock = fock;
    result.integrals =
        ExcitationIntegrals{two_body, norb, {}, {}, 0, 0, {}, spin_free};
  }
  result.gamma = gamma;
  result.lambda2 = std::exchange(reference.two_cumulant, {});
  result.lambda3 = std::exchange(reference.three_cumulant, {});
  if (!result.active_rotated) return result;
  for (const int spin : {0, 1}) {
    result.active_rotation[spin] = rotation[spin].matrix(roles[1], roles[1]);
    if (rotation[spin].block_rotated[1])
      result.gamma[spin] =
          rotate_one_body(gamma[spin], result.active_rotation[spin]);
  }
  rotate_blocks(result.lambda2, 2, result.active_rotation);
  rotate_blocks(result.lambda3, 3, result.active_rotation);
  return result;
}

struct FlowFactors {
  double inverse, decay;
};
// (1 - exp(-s D^2)) / D and exp(-s D^2) for gap D and flow s.
FlowFactors flow_factors(double gap, double flow) {
  if (gap == 0) return {0, 1};
  const double exponent = flow * gap * gap;
  return {-std::expm1(-exponent) / gap, std::exp(-exponent)};
}

// Coupling and flow factors of the excitation a+_p a+_q a_s a_r of holes r, s
// into particles p, q, over semicanonical window spin orbitals.
struct Channels {
  const ExcitationIntegrals& integrals;
  Eigen::VectorXd energies;
  int norb;
  double flow;

  struct Channel {
    double gap, coupling;
    FlowFactors factors;
  };
  Channel operator()(int p, int q, int r, int s) const {
    const double gap =
        (energies[r] + energies[s]) - (energies[p] + energies[q]);
    return {gap, antisymmetrized(integrals, norb, p, q, r, s),
            flow_factors(gap, flow)};
  }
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
              const auto channel =
                  channels(particle, active[x], hole, active[u]);
              b += (eps[active[x]] - eps[active[u]]) * gamma[other](x, u) *
                   (channel.coupling * channel.factors.inverse);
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
                        double* h_data, [[maybe_unused]] bool parallel,
                        CouplingDiagnostics& diagnostics) {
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
#pragma omp parallel if (parallel)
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
                    const ReferenceRdms& reference, Operator& result) {
  const int m = static_cast<int>(delta.one[0].rows());
  const Eigen::Index m4 = n4(m);
  std::array<Eigen::MatrixXd, 2> gamma;
  for (const int spin : {0, 1})
    gamma[spin] = Eigen::Map<const RowMatrix>(reference.one[spin].data(), m, m);
  if (spin_free) {
    delta.one[0] = 0.5 * (delta.one[0] + delta.one[0].transpose()).eval();
    delta.one[1] = delta.one[0];
    Eigen::VectorXd v_ab(m4);
    const auto antisym_ab = [&](int p, int q, int r, int s) {
      return delta.two[1][utils::index4(p, q, r, s, m)] +
             delta.two[1][utils::index4(q, p, s, r, m)];
    };
#pragma omp parallel for schedule(static) if (m4 >= min_parallel_work)
    for (int p = 0; p < m; ++p)
      for (int q = 0; q < m; ++q)
        for (int r = 0; r < m; ++r)
          for (int s = 0; s < m; ++s)
            v_ab[utils::index4(p, q, r, s, m)] =
                (antisym_ab(p, q, r, s) + antisym_ab(r, s, p, q)) / 8;
    delta.two[1].resize(0);
    if (active_rotated) {
      const Eigen::MatrixXd back = active_rotation[0].transpose();
      delta.one[0] = rotate_one_body(delta.one[0], back);
      delta.one[1] = delta.one[0];
      delta.two[1] = rotate_two_body(v_ab, back, back, m);
    } else {
      delta.two[1] = std::move(v_ab);
    }
  } else {
    for (const int spin : {0, 1})
      delta.one[spin] =
          0.5 * (delta.one[spin] + delta.one[spin].transpose()).eval();
    std::array<Eigen::VectorXd, 3> sym;
    for (const int block : {0, 2}) {
      sym[block].resize(m4);
      const auto& raw = delta.two[block];
      const auto antisym = [&](int p, int q, int r, int s) {
        return raw[utils::index4(p, q, r, s, m)] -
               raw[utils::index4(q, p, r, s, m)] -
               raw[utils::index4(p, q, s, r, m)] +
               raw[utils::index4(q, p, s, r, m)];
      };
#pragma omp parallel for schedule(static) if (m4 >= min_parallel_work)
      for (int p = 0; p < m; ++p)
        for (int q = 0; q < m; ++q)
          for (int r = 0; r < m; ++r)
            for (int s = 0; s < m; ++s)
              sym[block][utils::index4(p, q, r, s, m)] =
                  (antisym(p, q, r, s) + antisym(r, s, p, q)) / 8;
      delta.two[block].resize(0);
    }
    sym[1].resize(m4);
#pragma omp parallel for schedule(static) if (m4 >= min_parallel_work)
    for (int p = 0; p < m; ++p)
      for (int q = 0; q < m; ++q)
        for (int r = 0; r < m; ++r)
          for (int s = 0; s < m; ++s)
            sym[1][utils::index4(p, q, r, s, m)] =
                (delta.two[1][utils::index4(p, q, r, s, m)] +
                 delta.two[1][utils::index4(r, s, p, q, m)]) /
                8;
    delta.two[1].resize(0);
    if (active_rotated) {
      const std::array<Eigen::MatrixXd, 2> back{active_rotation[0].transpose(),
                                                active_rotation[1].transpose()};
      for (const int spin : {0, 1})
        delta.one[spin] = rotate_one_body(delta.one[spin], back[spin]);
      delta.two[0] = rotate_two_body(sym[0], back[0], back[0], m);
      sym[0].resize(0);
      delta.two[1].resize(m4);
      const std::array<const Eigen::MatrixXd*, 4> mixed_rotations{
          &back[0], &back[1], &back[0], &back[1]};
      rotate_axes(sym[1].data(), delta.two[1].data(), m4, mixed_rotations);
      sym[1].resize(0);
      delta.two[2] = rotate_two_body(sym[2], back[1], back[1], m);
      sym[2].resize(0);
    } else {
      delta.two = std::move(sym);
    }
  }

  const auto& ab = delta.two[1];
  const auto same = [&](int spin, int p, int q, int r, int s) {
    const auto idx = utils::index4(p, q, r, s, m);
    return spin_free ? ab[idx] - ab[utils::index4(p, q, s, r, m)]
                     : delta.two[2 * spin][idx];
  };
  for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin) {
#pragma omp parallel for schedule(static) if (m4 >= min_parallel_work)
    for (int p = 0; p < m; ++p)
      for (int q = 0; q < m; ++q) {
        double shift = 0.0;
        for (int r = 0; r < m; ++r)
          for (int s = 0; s < m; ++s) {
            const double mixed = spin == 0 ? ab[utils::index4(p, r, q, s, m)]
                                           : ab[utils::index4(r, p, s, q, m)];
            shift += same(spin, p, r, q, s) * gamma[spin](r, s) +
                     mixed * gamma[1 - spin](r, s);
          }
        delta.one[spin](p, q) -= shift;
      }
  }
  if (spin_free) delta.one[1] = delta.one[0];
  std::vector<double> partial(m, 0.0);
#pragma omp parallel for schedule(static) if (m4 >= min_parallel_work)
  for (int p = 0; p < m; ++p) {
    double sum = 0.0;
    for (int q = 0; q < m; ++q)
      for (int r = 0; r < m; ++r)
        for (int s = 0; s < m; ++s) {
          const auto idx = utils::index4(p, q, r, s, m);
          sum += 0.25 * same(0, p, q, r, s) * reference.two[0][idx] +
                 ab[idx] * reference.two[1][idx] +
                 0.25 * same(1, p, q, r, s) * reference.two[2][idx];
        }
    partial[p] = sum;
  }
  double two_expectation = 0.0;
  for (const double value : partial) two_expectation += value;
  result.scalar +=
      delta.scalar - (delta.one[0].array() * gamma[0].array()).sum() -
      (delta.one[1].array() * gamma[1].array()).sum() - two_expectation;
  for (const int spin : {0, 1}) result.one[spin] += delta.one[spin];
  result.two[1] += delta.two[1];
  if (!spin_free) {
    result.two[0] += delta.two[0];
    result.two[2] += delta.two[2];
  }
}

// Position of role i (core), u (active) or a (virtual) in `Roles`.
std::size_t role_position(char role) {
  return role == 'i' ? 0 : role == 'u' ? 1 : 2;
}

namespace sq = sequant;
using Tensor = btas::Tensor<double>;
using Indices = std::vector<sq::Index>;

using SpinCase = std::map<sq::Index, int>;

struct Equation {
  sq::ExprPtr expr;
  Indices output;
  std::vector<SpinCase> cases;
  std::size_t cumulant_rank = 0;
  bool optimize = false;
};

struct PlanCase {
  SpinCase spins;
  double sign = 1.0;
};

struct Plan {
  sq::EvalNodeBTAS tree;
  Indices output;
  // Index spins for which every leaf conserves spin.
  std::vector<PlanCase> cases;
};

char role(const sq::Index& index) {
  return static_cast<char>(index.space().base_key()[0]);
}

std::string roles(const Indices& indices) {
  std::string result;
  for (const auto& index : indices) result.push_back(role(index));
  return result;
}

// A creator-first block that creates no `low` orbital, annihilates no `high`
// one and leaves the CAS: T excites (low i, high a), H de-excites.
bool excites(const std::string& block, char low, char high) {
  const auto middle = block.begin() + block.size() / 2;
  return std::find(block.begin(), middle, low) == middle &&
         std::find(middle, block.end(), high) == block.end() &&
         block.find_first_not_of('u') != std::string::npos;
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

using Equations = std::vector<Equation>;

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
             density.rank() <= 3)
      label = L'K';
    else
      throw std::logic_error("DSRG-PT2: unexpected Wick contraction.");
    result.densities.emplace_back(label, std::move(order));
  }
  return result;
}

std::vector<SpinCase> spin_cases(const sq::ExprPtr& expr) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> leaves;
  Indices indices;
  const auto mask_of = [&](const auto& side) {
    std::uint64_t bits = 0;
    for (const auto& index : side) {
      auto it = std::find(indices.begin(), indices.end(), index);
      if (it == indices.end()) {
        indices.push_back(index);
        it = std::prev(indices.end());
      }
      bits |= std::uint64_t{1} << (it - indices.begin());
    }
    return bits;
  };
  for (const auto& factor : expr->as<sq::Product>().factors()) {
    if (!factor->is<sq::Tensor>()) continue;
    const auto& leaf = factor->as<sq::Tensor>();
    leaves.emplace_back(mask_of(leaf.bra()), mask_of(leaf.ket()));
  }
  std::vector<SpinCase> cases;
  for (std::uint64_t mask = 0; mask < (std::uint64_t{1} << indices.size());
       ++mask) {
    if (!std::all_of(leaves.begin(), leaves.end(), [mask](const auto& leaf) {
          return std::popcount(mask & leaf.first) ==
                 std::popcount(mask & leaf.second);
        }))
      continue;
    SpinCase spins;
    for (std::size_t k = 0; k < indices.size(); ++k)
      spins.emplace(indices[k], static_cast<int>(mask >> k & 1));
    cases.push_back(std::move(spins));
  }
  return cases;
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
    if (!excites(roles(cluster), 'i', 'a')) continue;
    if (!excites(roles(hamiltonian), 'a', 'i'))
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

// Terms of [H, T] whose outputs and cumulants lie in the CAS, as products of
// densities, H and T.
Equations derive() {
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
                                         .max_cumulant_rank(4)
                                         .compute());
      for (const auto& expression : summands(wick)) {
        const auto term = read_term(expression);
        if (term.output.size() > 4) continue;
        const double normalization = (term.output.size() == 4 ? 4. : 1.) /
                                     ((h == 2 ? 4. : 1.) * (t == 2 ? 4. : 1.));
        expand_core_and_virtual(term, slots, h, normalization, sums);
      }
    }
  Equations results;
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
    for (const auto& term : summands(combined)) {
      if (term->is_zero()) continue;
      const auto& product = term->as<sq::Product>();
      auto expr = sq::ex<sq::Constant>(product.scalar());
      std::size_t cumulant_rank = 0, tensor_count = 0;
      for (const auto& factor : product.factors()) {
        const auto& leaf = factor->as<sq::Tensor>();
        if (leaf.label() == L"K")
          cumulant_rank = std::max(cumulant_rank, leaf.bra_rank());
        ++tensor_count;
        Indices axes(leaf.bra().begin(), leaf.bra().end());
        axes.insert(axes.end(), leaf.ket().begin(), leaf.ket().end());
        expr *= sq::ex<sq::Tensor>(tensor(std::wstring(leaf.label()), axes));
      }
      auto cases = spin_cases(expr);
      results.push_back({std::move(expr), output, std::move(cases),
                         cumulant_rank, tensor_count > 2});
    }
  }
  return results;
}

bool keep_spin_case(const Indices& output, const SpinCase& spins,
                    bool spin_free) {
  if (!spin_free) return true;
  if (output.empty()) return spins.begin()->second == 0;
  if (output.size() == 2) return spins.at(output[0]) == 0;
  return spins.at(output[0]) == 0 && spins.at(output[1]) == 1;
}

// Plans of the terms whose roles have nonzero extents and whose cumulants are
// at most of rank `cumulant_rank`. Contraction order is optimized once per
// equation before cumulant leaves are reordered to the creator-first
// alpha-before-beta layout of the stored spin blocks, with their permutation
// sign carried on each `PlanCase`.
std::vector<Plan> build_plans(const std::array<std::size_t, 3>& extents,
                              std::size_t cumulant_rank, bool spin_free) {
  static const sq::Context mr_context(
      {.index_basis_registry_shared_ptr = sq::mbpt::make_mr_spaces(),
       .vacuum = sq::Vacuum::MultiProduct});
  auto context = sq::set_scoped_default_context(mr_context);
  const auto extent = [&extents](const sq::Index& index) -> std::size_t {
    return extents[role_position(role(index))];
  };
  static const auto equations = derive();
  std::vector<Plan> plans;
  plans.reserve(equations.size());
  for (const auto& equation : equations) {
    if (equation.cumulant_rank > cumulant_rank) continue;
    const auto& product = equation.expr->as<sq::Product>();
    bool keep = true;
    for (const auto& factor : product.factors()) {
      const auto& leaf = factor->as<sq::Tensor>();
      for (const auto& index : leaf.const_braket_indices())
        if (extent(index) == 0) keep = false;
    }
    if (!keep) continue;
    std::vector<SpinCase> cases;
    cases.reserve(equation.cases.size());
    for (const auto& spins : equation.cases)
      if (keep_spin_case(equation.output, spins, spin_free))
        cases.push_back(spins);
    if (cases.empty()) continue;

    auto base = equation.output.empty()
                    ? sq::ResultExpr(sq::Variable(L"E"), equation.expr->clone())
                    : sq::ResultExpr(tensor(L"F", equation.output),
                                     equation.expr->clone());
    if (equation.optimize)
      sq::optimize(base,
                   {.objective_function = sq::ObjectiveFunction::DenseSpaceTime,
                    .idx_to_extent = extent});

    using Orders = std::vector<std::vector<std::size_t>>;
    std::vector<std::pair<Orders, std::vector<PlanCase>>> groups;
    for (auto& spins : cases) {
      Orders k_orders;
      double sign = 1.0;
      if (equation.cumulant_rank > 0) {
        base.expression()->visit(
            [&](const sq::ExprPtr& node) {
              if (!node->is<sq::Tensor>()) return;
              const auto& leaf = node->as<sq::Tensor>();
              if (leaf.label() != L"K") return;
              const std::size_t rank = leaf.bra_rank();
              std::vector<int> element_spins;
              element_spins.reserve(2 * rank);
              std::size_t beta = 0;
              for (const auto& index : leaf.bra()) {
                const int s = spins.at(index);
                element_spins.push_back(s);
                beta += static_cast<std::size_t>(s);
              }
              for (const auto& index : leaf.ket())
                element_spins.push_back(spins.at(index));
              if (spin_free && 2 * beta > rank)
                for (int& s : element_spins) s = 1 - s;
              const auto order = *spin_block_order(element_spins);
              sign *= order.sign;
              k_orders.push_back(order.axes);
            },
            true);
      }
      auto it = std::ranges::find_if(
          groups, [&](const auto& group) { return group.first == k_orders; });
      if (it == groups.end()) {
        groups.push_back({std::move(k_orders), {{std::move(spins), sign}}});
      } else {
        it->second.push_back({std::move(spins), sign});
      }
    }
    for (std::size_t g = 0; g < groups.size(); ++g) {
      auto& [k_orders, plan_cases] = groups[g];
      auto result = g + 1 == groups.size() ? std::move(base) : base.clone();
      if (!k_orders.empty()) {
        std::size_t k_idx = 0;
        result.expression()->visit(
            [&](sq::ExprPtr& node) {
              if (!node->is<sq::Tensor>()) return;
              const auto& leaf = node->as<sq::Tensor>();
              if (leaf.label() != L"K") return;
              const auto& order = k_orders[k_idx++];
              Indices element(leaf.bra().begin(), leaf.bra().end());
              element.insert(element.end(), leaf.ket().begin(),
                             leaf.ket().end());
              Indices canonical;
              canonical.reserve(order.size());
              for (const std::size_t axis : order)
                canonical.push_back(element[axis]);
              node = sq::ex<sq::Tensor>(tensor(L"K", canonical));
            },
            true);
      }
      auto tree = sq::binarize<sq::EvalExprBTAS>(result);
      plans.push_back(
          {std::move(tree), equation.output, std::move(plan_cases)});
    }
  }
  return plans;
}

// Operand sources. They own the cumulants, which only operands read.
struct Inputs {
  const std::array<std::size_t, 3>& extents;
  const Roles& roles;
  const std::array<Roles, 2>& spin_roles;
  const Channels& channels;
  const OneBody& singles;
  const std::array<Eigen::MatrixXd, 2>& gamma;
  SpinBlocks lambda2, lambda3;
  bool spin_free;
};

// Label, orbital roles and spins of a plan leaf.
using OperandKey = std::tuple<wchar_t, std::string, std::vector<int>>;
using Operands = std::map<OperandKey, sq::ResultPtr>;

void canonicalize_spins(std::vector<int>& spins, bool spin_free) {
  if (spin_free && !spins.empty() && spins[0] == 1)
    for (int& spin : spins) spin = 1 - spin;
}

OperandKey operand_key(const sq::Tensor& tensor, const SpinCase& spins,
                       bool spin_free) {
  OperandKey key{tensor.label()[0], {}, {}};
  for (const auto& index : tensor.const_braket_indices()) {
    std::get<1>(key).push_back(role(index));
    std::get<2>(key).push_back(spins.at(index));
  }
  canonicalize_spins(std::get<2>(key), spin_free);
  return key;
}

sq::ResultPtr build_simple_operand(const OperandKey& key, Inputs& in) {
  const auto& [label, block, spins] = key;
  std::vector<std::size_t> shape;
  for (const char r : block) shape.push_back(in.extents[role_position(r)]);
  const std::size_t m = in.extents[1];
  if (label == L'K') {
    const std::size_t rank = block.size() / 2;
    const std::size_t beta = static_cast<std::size_t>(
        std::count(spins.begin(), spins.begin() + rank, 1));
    auto& cumulant = rank == 2 ? in.lambda2 : in.lambda3;
    // Real CI cumulants are symmetric under swapping creators and annihilators.
    return sq::eval_result<sq::ResultTensorBTAS<Tensor>>(
        Tensor(btas::Range(shape), std::move(cumulant[beta])));
  }
  Tensor values{btas::Range(shape)};
  const std::span<double> data{values.data(), values.size()};
  if (label == L'H' || label == L'T') {
    const auto& row_axis = in.spin_roles[spins[0]][role_position(block[0])];
    const auto& col_axis = in.spin_roles[spins[1]][role_position(block[1])];
    const auto& matrix =
        label == L'T' ? in.singles.cluster : in.singles.hamiltonian;
    Eigen::Map<RowMatrix>(data.data(), row_axis.size(), col_axis.size()) =
        matrix(row_axis, col_axis);
  } else {
    const auto& gamma = in.gamma[spins[0]];
    const auto side = static_cast<Eigen::Index>(m);
    Eigen::Map<RowMatrix> out(data.data(), side, side);
    if (label == L'D')
      out = gamma.transpose();
    else
      out = Eigen::MatrixXd::Identity(side, side) - gamma.transpose();
  }
  return sq::eval_result<sq::ResultTensorBTAS<Tensor>>(std::move(values));
}

Operands build_operands(const std::vector<Plan>& plans, Inputs in,
                        CouplingDiagnostics& diagnostics) {
  std::vector<OperandKey> keys;
  for (const auto& plan : plans)
    for (const auto& item : plan.cases)
      plan.tree.visit([&](const auto& node) {
        if (node.leaf() && node->is_tensor())
          keys.push_back(
              operand_key(node->as_tensor(), item.spins, in.spin_free));
      });
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

  std::vector<OperandKey> simple_keys;
  using ExcitationKey = std::pair<std::string, std::vector<int>>;
  struct TwoBodyRequest {
    std::optional<OperandKey> t_key, h_key;
  };
  std::map<ExcitationKey, TwoBodyRequest> two_body_map;
  for (auto& key : keys) {
    const auto& [label, block, spins] = key;
    if ((label == L'H' || label == L'T') && block.size() == 4) {
      std::string ex_roles =
          label == L'T' ? block
                        : std::string{block[2], block[3], block[0], block[1]};
      std::vector<int> ex_spins =
          label == L'T'
              ? spins
              : std::vector<int>{spins[2], spins[3], spins[0], spins[1]};
      canonicalize_spins(ex_spins, in.spin_free);
      auto& req = two_body_map[{std::move(ex_roles), std::move(ex_spins)}];
      if (label == L'T')
        req.t_key = std::move(key);
      else
        req.h_key = std::move(key);
    } else {
      simple_keys.push_back(std::move(key));
    }
  }

  Operands operands;
  for (auto& key : simple_keys) {
    auto value = build_simple_operand(key, in);
    operands.emplace(std::move(key), std::move(value));
  }
  in.lambda2.clear();
  in.lambda3.clear();

  struct TwoBodyWork {
    std::array<const std::vector<int>*, 4> axes;
    std::array<int, 4> spins;
    std::optional<OperandKey> t_key, h_key;
    Tensor t_tensor, h_tensor;
    Eigen::Index size;
  };
  std::vector<TwoBodyWork> large_pairs, small_pairs;
  [[maybe_unused]] Eigen::Index small_work = 0;
  for (auto& [ex_key, req] : two_body_map) {
    const auto& [ex_roles, ex_spins] = ex_key;
    std::array<const std::vector<int>*, 4> axes;
    std::array<int, 4> spins;
    std::array<std::size_t, 4> shape;
    for (std::size_t k = 0; k < 4; ++k) {
      axes[k] = &in.roles[role_position(ex_roles[k])];
      spins[k] = ex_spins[k];
      shape[k] = axes[k]->size();
    }
    const auto size =
        static_cast<Eigen::Index>(shape[0] * shape[1] * shape[2] * shape[3]);
    TwoBodyWork item{
        axes, spins, std::move(req.t_key), std::move(req.h_key), {}, {}, size};
    if (item.t_key) item.t_tensor = Tensor{btas::Range(shape)};
    if (item.h_key)
      item.h_tensor =
          Tensor{btas::Range{shape[2], shape[3], shape[0], shape[1]}};
    if (size >= min_parallel_work) {
      large_pairs.push_back(std::move(item));
    } else {
      small_work += size;
      small_pairs.push_back(std::move(item));
    }
  }
  for (auto& item : large_pairs) {
    fill_two_body_pair(in.channels, item.axes, item.spins,
                       item.t_key ? item.t_tensor.data() : nullptr,
                       item.h_key ? item.h_tensor.data() : nullptr, true,
                       diagnostics);
  }
  const auto small_count = static_cast<std::ptrdiff_t>(small_pairs.size());
#pragma omp parallel if (small_work >= min_parallel_work)
  {
    CouplingDiagnostics local(diagnostics.floor);
#pragma omp for schedule(dynamic, 1)
    for (std::ptrdiff_t k = 0; k < small_count; ++k) {
      auto& item = small_pairs[k];
      fill_two_body_pair(in.channels, item.axes, item.spins,
                         item.t_key ? item.t_tensor.data() : nullptr,
                         item.h_key ? item.h_tensor.data() : nullptr, false,
                         local);
    }
#pragma omp critical(dsrg_small_pair_diagnostics)
    diagnostics.merge(local);
  }
  for (auto* list : {&large_pairs, &small_pairs})
    for (auto& item : *list) {
      if (item.t_key)
        operands.emplace(std::move(*item.t_key),
                         sq::eval_result<sq::ResultTensorBTAS<Tensor>>(
                             std::move(item.t_tensor)));
      if (item.h_key)
        operands.emplace(std::move(*item.h_key),
                         sq::eval_result<sq::ResultTensorBTAS<Tensor>>(
                             std::move(item.h_tensor)));
    }
  return operands;
}

void merge(const Plan& plan, const PlanCase& item, const sq::ResultPtr& value,
           double scalar_weight, Operator& out) {
  if (plan.output.empty()) {
    out.scalar += scalar_weight * item.sign * value->get<double>();
    return;
  }
  // BTAS stores canonical axes, which need not match the requested output.
  const auto& canon = plan.tree->canon_indices();
  const int m = static_cast<int>(out.one[0].rows());
  std::vector<std::size_t> axes;
  axes.reserve(plan.output.size());
  for (const auto& index : plan.output)
    axes.push_back(std::find(canon.begin(), canon.end(), index) -
                   canon.begin());
  const double* raw = value->get<Tensor>().data();
  if (axes.size() == 2) {
    const int spin = item.spins.at(plan.output[0]);
    std::array<int, 2> idx{};
    for (idx[0] = 0; idx[0] < m; ++idx[0])
      for (idx[1] = 0; idx[1] < m; ++idx[1])
        out.one[spin](idx[axes[0]], idx[axes[1]]) += item.sign * (*raw++);
    return;
  }
  const int s0 = item.spins.at(plan.output[0]),
            s1 = item.spins.at(plan.output[1]),
            s2 = item.spins.at(plan.output[2]);
  int block = 1;
  std::size_t a0 = axes[0], a1 = axes[1], a2 = axes[2], a3 = axes[3];
  double weight = item.sign;
  if (s0 == 0 && s1 == 0) {
    block = 0;
  } else if (s0 == 1 && s1 == 1) {
    block = 2;
  } else {
    if (s0 == 1) {
      std::swap(a0, a1);
      weight = -weight;
    }
    if (s2 == 1) {
      std::swap(a2, a3);
      weight = -weight;
    }
  }
  double* dst = out.two[block].data();
  std::array<int, 4> idx{};
  for (idx[0] = 0; idx[0] < m; ++idx[0])
    for (idx[1] = 0; idx[1] < m; ++idx[1])
      for (idx[2] = 0; idx[2] < m; ++idx[2])
        for (idx[3] = 0; idx[3] < m; ++idx[3])
          dst[utils::index4(idx[a0], idx[a1], idx[a2], idx[a3], m)] +=
              weight * (*raw++);
}

void evaluate_plans(const std::vector<Plan>& plans, const Operands& operands,
                    bool spin_free, [[maybe_unused]] bool has_three_body,
                    [[maybe_unused]] Eigen::Index work, Operator& out) {
  std::vector<std::pair<const Plan*, const PlanCase*>> items;
  for (const auto& plan : plans)
    for (const auto& item : plan.cases) items.emplace_back(&plan, &item);
  const Eigen::Index m = out.one[0].rows();
  const Eigen::Index m4 = std::max<Eigen::Index>(1, n4(m));
  int threads = 1;
#ifdef _OPENMP
  if (work >= min_parallel_work) {
    threads = omp_get_max_threads();
    if (has_three_body && m > 0) {
      const auto u = static_cast<std::size_t>(m);
      const auto m6 =
          static_cast<Eigen::Index>(utils::tensor_size({u, u, u, u, u, u}));
      threads = static_cast<int>(std::clamp<Eigen::Index>(
          three_body_thread_budget / (2 * m6), 1, threads));
    }
  }
#endif
  const std::ptrdiff_t batch_limit =
      threads <= 1 ? 1
                   : std::clamp<std::ptrdiff_t>(batch_element_budget / m4, 1,
                                                max_batch_items);
  const auto item_count = static_cast<std::ptrdiff_t>(items.size());
  std::vector<sq::ResultPtr> values(std::min(batch_limit, item_count));
  const double scalar_weight = spin_free ? 2.0 : 1.0;
  const qdk::chemistry::scf::util::ScopedBlasThreads blas_thread_guard;
  for (std::ptrdiff_t begin = 0; begin < item_count; begin += batch_limit) {
    const auto count = std::min(batch_limit, item_count - begin);
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1)
    for (std::ptrdiff_t offset = 0; offset < count; ++offset) {
      const auto& entry = items[begin + offset];
      const Plan* plan = entry.first;
      const PlanCase* item = entry.second;
      const auto leaf = [&,
                         item](const sq::EvalNodeBTAS& node) -> sq::ResultPtr {
        if (!node->is_tensor())
          return sq::eval_result<sq::ResultScalar<double>>(
              node->as_constant().value<double>());
        return operands.at(
            operand_key(node->as_tensor(), item->spins, spin_free));
      };
      try {
        values[offset] = sq::evaluate(plan->tree, leaf);
      } catch (...) {
#pragma omp critical(dsrg_plan_failure)
        if (!failure) failure = std::current_exception();
      }
    }
    if (failure) std::rethrow_exception(failure);
    for (std::ptrdiff_t offset = 0; offset < count; ++offset) {
      merge(*items[begin + offset].first, *items[begin + offset].second,
            values[offset], scalar_weight, out);
      values[offset].reset();
    }
  }
}

// Active scalar, one- and two-body projections of [Htilde,T] in reference
// normal order, over active spatial orbitals and before combining with its
// adjoint. `extents` count the core, active and virtual orbitals; `gamma`
// holds the alpha and beta active 1-RDMs.
Operator projected_commutator(const std::array<std::size_t, 3>& extents,
                              const Roles& roles,
                              const std::array<Roles, 2>& spin_roles,
                              const Channels& channels, const OneBody& singles,
                              const std::array<Eigen::MatrixXd, 2>& gamma,
                              SpinBlocks lambda2, SpinBlocks lambda3,
                              bool spin_free,
                              CouplingDiagnostics& diagnostics) {
  const bool has_three_body = !lambda3.empty();
  const auto plans = build_plans(extents,
                                 has_three_body     ? 3
                                 : !lambda2.empty() ? 2
                                                    : 0,
                                 spin_free);
  const auto operands =
      build_operands(plans,
                     {extents, roles, spin_roles, channels, singles, gamma,
                      std::move(lambda2), std::move(lambda3), spin_free},
                     diagnostics);
  Eigen::Index operand_work = 0;
  for (const auto& [key, operand] : operands)
    operand_work += static_cast<Eigen::Index>(operand->get<Tensor>().size());
  const auto m = static_cast<Eigen::Index>(extents[1]);
  const Eigen::Index m4 = n4(m);
  Operator out{
      0, {Eigen::MatrixXd::Zero(m, m), Eigen::MatrixXd::Zero(m, m)}, {}};
  out.two[1] = Eigen::VectorXd::Zero(m4);
  if (!spin_free) {
    out.two[0] = Eigen::VectorXd::Zero(m4);
    out.two[2] = Eigen::VectorXd::Zero(m4);
  }
  evaluate_plans(
      plans, operands, spin_free, has_three_body,
      std::max(n4(extents[0] + extents[1] + extents[2]), operand_work), out);
  return out;
}
}  // namespace

void Diagnostics::merge(const Diagnostics& other) {
  min_gap = std::min(min_gap, other.min_gap);
  max_amplitude = std::max(max_amplitude, other.max_amplitude);
}

DownfoldResult downfold(const std::array<Eigen::MatrixXd, 2>& one_body,
                        const utils::TwoBodyBlocks& two_body,
                        double core_energy,
                        std::optional<reference_rdms::ReferenceRdms> reference,
                        const Roles& roles, double flow, bool spin_free) {
  const int norb = static_cast<int>(one_body[0].rows());
  const auto spin = spin_orbitals(roles, norb);
  const Eigen::MatrixXd core_density =
      Eigen::MatrixXd::Identity(roles[0].size(), roles[0].size());
  const auto core_fock =
      generalized_fock_matrices(one_body, two_body, roles[0],
                                {core_density, core_density}, norb, spin_free);
  auto result = bare_operator(one_body, core_fock, two_body, core_energy, roles,
                              spin_free);
  if (!reference) return {std::move(result), {}};

  auto basis =
      semicanonicalize(core_fock, two_body, *reference, roles, flow, spin_free);
  Eigen::VectorXd energies(2 * norb);
  energies << basis.fock[0].diagonal(), basis.fock[1].diagonal();
  const double energy_scale = energies.cwiseAbs().maxCoeff();
  CouplingDiagnostics diagnostics(roundoff *
                                  (energy_scale > 0.0 ? energy_scale : 1.0));
  const Channels channels{basis.integrals, std::move(energies), norb, flow};
  const auto singles = one_body_operators(channels, basis.fock, basis.gamma,
                                          roles, spin, spin_free, diagnostics);
  auto delta = projected_commutator(
      {roles[0].size(), roles[1].size(), roles[2].size()}, roles, spin,
      channels, singles, basis.gamma, std::move(basis.lambda2),
      std::move(basis.lambda3), spin_free, diagnostics);
  add_projection(std::move(delta), basis.active_rotation, basis.active_rotated,
                 spin_free, *reference, result);
  return {std::move(result), diagnostics};
}
}  // namespace qdk::chemistry::algorithms::microsoft::dsrg_pt2::detail
