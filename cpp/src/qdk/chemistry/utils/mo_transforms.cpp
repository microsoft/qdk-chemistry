// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "mo_transforms.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <blas.hh>
#include <cstddef>
#include <macis/util/transform.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <stdexcept>
#include <vector>

namespace qdk::chemistry::utils {
namespace {

using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

Eigen::MatrixXd transform_matrix_block(const Eigen::MatrixXd& matrix,
                                       const Eigen::MatrixXd& rotation) {
  const auto n_old = static_cast<std::size_t>(rotation.rows());
  const auto n_new = static_cast<std::size_t>(rotation.cols());
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(rotation.cols(), rotation.cols());
  if (n_old > 0 && n_new > 0) {
    macis::two_index_transform(n_old, n_new, matrix.data(), n_old,
                               rotation.data(), n_old, out.data(), n_new);
  }
  return out;
}

Eigen::VectorXd transform_same_spin_block(const Eigen::VectorXd& block,
                                          const Eigen::MatrixXd& rotation) {
  const auto n_old = static_cast<std::size_t>(rotation.rows());
  const auto n_new = static_cast<std::size_t>(rotation.cols());
  Eigen::VectorXd out(
      static_cast<Eigen::Index>(tensor_size({n_new, n_new, n_new, n_new})));
  macis::four_index_transform(n_old, n_new, block.data(), n_old,
                              rotation.data(), n_old, out.data(), n_new);
  return out;
}

// 4-quarter transform for a row-major chemist block (pq|rs) with distinct
// pair transformations U (on p, q) and V (on r, s). In column-major storage
// order (s, r, q, p), the first two quarters contract with V and the last two
// with U.
Eigen::VectorXd transform_mixed_spin_block(const Eigen::VectorXd& block,
                                           const Eigen::MatrixXd& first_pair,
                                           const Eigen::MatrixXd& second_pair) {
  const auto n_old = static_cast<std::size_t>(first_pair.rows());
  const auto n_new = static_cast<std::size_t>(first_pair.cols());
  const std::size_t old2 = n_old * n_old, old3 = old2 * n_old;
  const std::size_t new2 = n_new * n_new, new3 = new2 * n_new;
  std::vector<double> tmp1(std::max(tensor_size({n_new, n_old, n_old, n_old}),
                                    tensor_size({n_old, n_new, n_new, n_new})));
  std::vector<double> tmp2(tensor_size({n_new, n_new, n_old, n_old}));
  Eigen::VectorXd out(
      static_cast<Eigen::Index>(tensor_size({n_new, n_new, n_new, n_new})));

  blas::gemm(blas::Layout::ColMajor, blas::Op::Trans, blas::Op::NoTrans, n_new,
             old3, n_old, 1.0, second_pair.data(), n_old, block.data(), n_old,
             0.0, tmp1.data(), n_new);

  for (std::size_t ba = 0; ba < old2; ++ba) {
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
               n_new, n_new, n_old, 1.0, tmp1.data() + ba * n_old * n_new,
               n_new, second_pair.data(), n_old, 0.0, tmp2.data() + ba * new2,
               n_new);
  }

  for (std::size_t a = 0; a < n_old; ++a) {
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
               new2, n_new, n_old, 1.0, tmp2.data() + a * new2 * n_old, new2,
               first_pair.data(), n_old, 0.0, tmp1.data() + a * new3, new2);
  }

  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, new3,
             n_new, n_old, 1.0, tmp1.data(), new3, first_pair.data(), n_old,
             0.0, out.data(), new3);
  return out;
}

Eigen::MatrixXd diagonalize_fock_blocks(
    const Eigen::MatrixXd& fock,
    const std::vector<std::vector<std::size_t>>& blocks, double tolerance) {
  Eigen::MatrixXd rotation =
      Eigen::MatrixXd::Identity(fock.rows(), fock.cols());
  for (const auto& block : blocks) {
    if (block.size() < 2) continue;
    const Eigen::MatrixXd sub = fock(block, block);
    Eigen::MatrixXd off_diagonal = sub;
    off_diagonal.diagonal().setZero();
    if (off_diagonal.cwiseAbs().maxCoeff() <= tolerance) continue;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sub);
    if (solver.info() != Eigen::Success) {
      throw std::runtime_error("Fock block diagonalization failed.");
    }
    rotation(block, block) = solver.eigenvectors();
  }
  return rotation;
}

}  // namespace

data::SymmetryBlockedTensor<2> generalized_fock_matrix(
    const data::SymmetryBlockedTensor<2>& one_body,
    const data::SymmetryBlockedTensor<4>& two_body,
    const data::SymmetryBlockedTensor<2>& one_rdm) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const Eigen::MatrixXd& h_a = one_body.block({a, a});
  const Eigen::MatrixXd& h_b = one_body.block({b, b});
  const Eigen::MatrixXd& d_a = one_rdm.block({a, a});
  const Eigen::MatrixXd& d_b = one_rdm.block({b, b});
  const Eigen::VectorXd& g_aaaa = two_body.block({a, a, a, a});
  const Eigen::VectorXd& g_aabb = two_body.block({a, a, b, b});
  const Eigen::VectorXd& g_bbbb = two_body.block({b, b, b, b});

  const Eigen::Index norb = h_a.rows();
  const auto n = static_cast<std::size_t>(norb);

  const bool spin_free =
      one_body.all_aliased({{a, a}, {b, b}}) &&
      two_body.all_aliased({{a, a, a, a}, {a, a, b, b}, {b, b, b, b}}) &&
      one_rdm.all_aliased({{a, a}, {b, b}});

  std::vector<Eigen::Index> active_orbitals;
  active_orbitals.reserve(n);
  for (Eigen::Index u = 0; u < norb; ++u) {
    const bool nonzero_a =
        (d_a.row(u).array() != 0.0).any() || (d_a.col(u).array() != 0.0).any();
    const bool nonzero_b = !spin_free && ((d_b.row(u).array() != 0.0).any() ||
                                          (d_b.col(u).array() != 0.0).any());
    if (nonzero_a || nonzero_b) active_orbitals.push_back(u);
  }

  std::array<Eigen::MatrixXd, 2> fock{h_a, spin_free ? Eigen::MatrixXd{} : h_b};
  if (active_orbitals.empty()) {
    fock[0] = 0.5 * (fock[0] + fock[0].transpose()).eval();
    if (spin_free)
      return data::make_spin_diagonal_rank2_sbt(fock[0], fock[0], true);
    fock[1] = 0.5 * (fock[1] + fock[1].transpose()).eval();
    return data::make_spin_diagonal_rank2_sbt(fock[0], fock[1], false);
  }

  const std::array<const Eigen::MatrixXd*, 2> density{&d_a, &d_b};
  const std::array<const double*, 2> same_blocks{g_aaaa.data(), g_bbbb.data()};
  const double* mixed = g_aabb.data();
  const Eigen::Index pairs = norb * norb;
  const std::size_t support = active_orbitals.size();

  for (int spin = 0; spin < (spin_free ? 1 : 2); ++spin) {
    const double* same = same_blocks[spin];
    RowMatrix delta = RowMatrix::Zero(norb, norb);
#pragma omp parallel for schedule(static)
    for (Eigen::Index p = 0; p < norb; ++p) {
      double* out = delta.data() + p * norb;
      for (Eigen::Index q = 0; q < norb; ++q) {
        const Eigen::Index pq = (p * norb + q) * pairs;
        double coulomb = 0.0;
        for (std::size_t ia = 0; ia < support; ++ia) {
          const Eigen::Index u = active_orbitals[ia];
          const Eigen::Index u_row = u * norb;
          for (std::size_t ib = 0; ib < support; ++ib) {
            const Eigen::Index v = active_orbitals[ib];
            const double w_own = (*density[spin])(u, v);
            const double w_mixed =
                (!spin_free && spin == 0) ? (*density[1])(u, v) : 0.0;
            if (w_own == 0.0 && w_mixed == 0.0) continue;
            const Eigen::Index uv = u_row + v;
            coulomb += (spin_free ? 2.0 : 1.0) * w_own * same[pq + uv] +
                       w_mixed * mixed[pq + uv];
          }
        }
        out[q] += coulomb;
      }
      for (std::size_t ia = 0; ia < support; ++ia) {
        const Eigen::Index u = active_orbitals[ia];
        const Eigen::Index pu = (p * norb + u) * pairs;
        for (std::size_t ib = 0; ib < support; ++ib) {
          const Eigen::Index v = active_orbitals[ib];
          const double weight = (*density[spin])(u, v);
          if (weight != 0.0) {
            const double* exch = same + pu + v * norb;
            for (Eigen::Index q = 0; q < norb; ++q) out[q] -= weight * exch[q];
          }
          if (!spin_free && spin == 1) {
            const double ba_weight = (*density[0])(u, v);
            if (ba_weight != 0.0) {
              const double* ba = mixed + (u * norb + v) * pairs + p * norb;
              for (Eigen::Index q = 0; q < norb; ++q)
                out[q] += ba_weight * ba[q];
            }
          }
        }
      }
    }
    fock[spin] += delta;
    fock[spin] = 0.5 * (fock[spin] + fock[spin].transpose()).eval();
  }

  return spin_free
             ? data::make_spin_diagonal_rank2_sbt(fock[0], fock[0], true)
             : data::make_spin_diagonal_rank2_sbt(fock[0], fock[1], false);
}

data::SymmetryBlockedTensor<2> semicanonical_rotation(
    const data::SymmetryBlockedTensor<2>& fock,
    const std::vector<std::vector<std::size_t>>& blocks, double tolerance) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const Eigen::MatrixXd& f_a = fock.block({a, a});
  const Eigen::MatrixXd& f_b = fock.block({b, b});

  const Eigen::MatrixXd u_a = diagonalize_fock_blocks(f_a, blocks, tolerance);
  if (fock.all_aliased({{a, a}, {b, b}})) {
    return data::make_spin_diagonal_rank2_sbt(u_a, u_a, true);
  }
  const Eigen::MatrixXd u_b = diagonalize_fock_blocks(f_b, blocks, tolerance);
  return data::make_spin_diagonal_rank2_sbt(u_a, u_b, false);
}

data::SymmetryBlockedTensor<2> transform_one_body(
    const data::SymmetryBlockedTensor<2>& one_body,
    const data::SymmetryBlockedTensor<2>& rotation) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const Eigen::MatrixXd& h_a = one_body.block({a, a});
  const Eigen::MatrixXd& h_b = one_body.block({b, b});
  const Eigen::MatrixXd& u_a = rotation.block({a, a});
  const Eigen::MatrixXd& u_b = rotation.block({b, b});

  const Eigen::MatrixXd out_a = transform_matrix_block(h_a, u_a);
  if (one_body.all_aliased({{a, a}, {b, b}}) &&
      rotation.all_aliased({{a, a}, {b, b}})) {
    return data::make_spin_diagonal_rank2_sbt(out_a, out_a, true);
  }
  const Eigen::MatrixXd out_b = transform_matrix_block(h_b, u_b);
  return data::make_spin_diagonal_rank2_sbt(out_a, out_b, false);
}

data::SymmetryBlockedTensor<4> transform_two_body(
    const data::SymmetryBlockedTensor<4>& two_body,
    const data::SymmetryBlockedTensor<2>& rotation) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const Eigen::MatrixXd& u_a = rotation.block({a, a});
  const Eigen::MatrixXd& u_b = rotation.block({b, b});
  const Eigen::VectorXd& g_aaaa = two_body.block({a, a, a, a});
  const Eigen::VectorXd& g_aabb = two_body.block({a, a, b, b});
  const Eigen::VectorXd& g_bbbb = two_body.block({b, b, b, b});

  const bool rot_restricted = rotation.all_aliased({{a, a}, {b, b}});
  if (rot_restricted &&
      two_body.all_aliased({{a, a, a, a}, {a, a, b, b}, {b, b, b, b}})) {
    return data::make_spin_diagonal_rank4_sbt(
        transform_same_spin_block(g_aaaa, u_a));
  }
  if (rot_restricted && two_body.all_aliased({{a, a, a, a}, {b, b, b, b}})) {
    const Eigen::VectorXd out_aaaa = transform_same_spin_block(g_aaaa, u_a);
    const Eigen::VectorXd out_aabb = transform_same_spin_block(g_aabb, u_a);
    return data::make_spin_diagonal_rank4_sbt(out_aaaa, out_aabb, out_aaaa,
                                              /*restricted=*/true);
  }
  const Eigen::VectorXd out_aaaa = transform_same_spin_block(g_aaaa, u_a);
  const Eigen::VectorXd out_aabb =
      rot_restricted ? transform_same_spin_block(g_aabb, u_a)
                     : transform_mixed_spin_block(g_aabb, u_a, u_b);
  const Eigen::VectorXd out_bbbb = transform_same_spin_block(g_bbbb, u_b);
  return data::make_spin_diagonal_rank4_sbt(out_aaaa, out_aabb, out_bbbb,
                                            /*restricted=*/false);
}

}  // namespace qdk::chemistry::utils
