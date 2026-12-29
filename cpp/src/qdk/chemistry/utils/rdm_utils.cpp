// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include "rdm_utils.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <qdk/chemistry/utils/tensor_index.hpp>

namespace qdk::chemistry::utils {
namespace {

using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <std::size_t Rank>
bool has_spin_axis(const data::SymmetryBlockedTensor<Rank>& tensor) {
  return tensor.symmetries()[0]->has_axis(data::AxisName::Spin);
}

// left_pq right_rs, less left_ps left_rq for a same-spin block.
Eigen::VectorXd factorized_block(const Eigen::MatrixXd& left,
                                 const Eigen::MatrixXd& right, bool same_spin) {
  const Eigen::Index n = left.rows();
  const auto nu = static_cast<std::size_t>(n);
  Eigen::VectorXd out(static_cast<Eigen::Index>(tensor_size({nu, nu, nu, nu})));
#pragma omp parallel for schedule(static)
  for (Eigen::Index p = 0; p < n; ++p)
    for (Eigen::Index q = 0; q < n; ++q)
      for (Eigen::Index r = 0; r < n; ++r)
        for (Eigen::Index s = 0; s < n; ++s)
          out(static_cast<Eigen::Index>(index4(p, q, r, s, nu))) =
              left(p, q) * right(r, s) -
              (same_spin ? left(p, s) * left(r, q) : 0.0);
  return out;
}

data::SymmetryBlockedTensor<4> spin_average_from_total_two_rdm(
    const Eigen::VectorXd& total, std::size_t n) {
  const Eigen::Index size = total.size();
  Eigen::VectorXd aa(size), ab(size);
  const auto ni = static_cast<Eigen::Index>(n);
#pragma omp parallel for schedule(static)
  for (Eigen::Index p = 0; p < ni; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    for (std::size_t q = 0; q < n; ++q) {
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t s = 0; s < n; ++s) {
          const auto idx = static_cast<Eigen::Index>(index4(pu, q, r, s, n));
          const auto exch = static_cast<Eigen::Index>(index4(pu, s, r, q, n));
          const double direct = total(idx);
          const double swapped = total(exch);
          aa(idx) = (direct - swapped) / 6.0;
          ab(idx) = (2.0 * direct + swapped) / 6.0;
        }
      }
    }
  }
  return data::make_spin_diagonal_rank4_sbt(aa, ab, aa, /*restricted=*/true);
}

}  // namespace

data::SymmetryBlockedTensor<4> factorized_two_rdm(
    const data::SymmetryBlockedTensor<2>& one_rdm) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const Eigen::MatrixXd& ga = one_rdm.block({a, a});
  const Eigen::MatrixXd& gb = one_rdm.block({b, b});
  const Eigen::VectorXd aaaa = factorized_block(ga, ga, true);
  const Eigen::VectorXd aabb = factorized_block(ga, gb, false);
  if (one_rdm.all_aliased({{a, a}, {b, b}}))
    return data::make_spin_diagonal_rank4_sbt(aaaa, aabb, aaaa,
                                              /*restricted=*/true);
  const Eigen::VectorXd bbbb = factorized_block(gb, gb, true);
  return data::make_spin_diagonal_rank4_sbt(aaaa, aabb, bbbb,
                                            /*restricted=*/false);
}

data::SymmetryBlockedTensor<4> two_body_cumulant(
    const data::SymmetryBlockedTensor<2>& one_rdm,
    const data::SymmetryBlockedTensor<4>& two_rdm) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const auto factorized = factorized_two_rdm(one_rdm);
  const Eigen::VectorXd aaaa =
      two_rdm.block({a, a, a, a}) - factorized.block({a, a, a, a});
  const Eigen::VectorXd aabb =
      two_rdm.block({a, a, b, b}) - factorized.block({a, a, b, b});
  if (one_rdm.all_aliased({{a, a}, {b, b}}) &&
      two_rdm.all_aliased({{a, a, a, a}, {b, b, b, b}}))
    return data::make_spin_diagonal_rank4_sbt(aaaa, aabb, aaaa,
                                              /*restricted=*/true);
  const Eigen::VectorXd bbbb =
      two_rdm.block({b, b, b, b}) - factorized.block({b, b, b, b});
  return data::make_spin_diagonal_rank4_sbt(aaaa, aabb, bbbb,
                                            /*restricted=*/false);
}

data::SymmetryBlockedTensor<2> spin_average_one_rdm(
    const data::SymmetryBlockedTensor<2>& one_rdm) {
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const data::SymmetryLabel label;
  const Eigen::MatrixXd average =
      has_spin_axis(one_rdm)
          ? Eigen::MatrixXd(0.5 *
                            (one_rdm.block({a, a}) + one_rdm.block({b, b})))
          : Eigen::MatrixXd(0.5 * one_rdm.block({label, label}));
  return data::make_spin_diagonal_rank2_sbt(average, average,
                                            /*restricted=*/true);
}

data::SymmetryBlockedTensor<4> spin_average_two_rdm(
    const data::SymmetryBlockedTensor<4>& two_rdm) {
  if (!has_spin_axis(two_rdm)) {
    const data::SymmetryLabel label;
    return spin_average_from_total_two_rdm(
        two_rdm.block({label, label, label, label}),
        two_rdm.extents()[0].at(label));
  }
  const auto a = data::axes::alpha(), b = data::axes::beta();
  const std::size_t n = two_rdm.extents()[0].at(a);
  const auto pairs = static_cast<Eigen::Index>(n * n);
  const Eigen::VectorXd& aabb = two_rdm.block({a, a, b, b});
  Eigen::VectorXd total =
      two_rdm.block({a, a, a, a}) + two_rdm.block({b, b, b, b}) + aabb;
  // Gamma^{ba}_{pqrs} = Gamma^{ab}_{rspq} transposes aabb over its pairs.
  Eigen::Map<RowMatrix>(total.data(), pairs, pairs) +=
      Eigen::Map<const RowMatrix>(aabb.data(), pairs, pairs).transpose();
  return spin_average_from_total_two_rdm(total, n);
}

}  // namespace qdk::chemistry::utils
