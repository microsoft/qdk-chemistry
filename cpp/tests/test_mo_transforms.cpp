// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <qdk/chemistry/data/symmetry/symmetry_blocked_tensor.hpp>
#include <qdk/chemistry/utils/mo_transforms.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace qcd = qdk::chemistry::data;
namespace qcu = qdk::chemistry::utils;

template <typename Derived>
double max_abs(const Eigen::MatrixBase<Derived>& value) {
  return value.cwiseAbs().maxCoeff();
}

Eigen::Index n4(int n) {
  const auto u = static_cast<std::size_t>(n);
  return static_cast<Eigen::Index>(qcu::tensor_size({u, u, u, u}));
}

qcd::SymmetryBlockedTensor<2> make_rectangular_rotation(
    const Eigen::MatrixXd& alpha, const Eigen::MatrixXd& beta,
    bool restricted) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  auto sym = std::make_shared<const qcd::SymmetryProduct>(
      qcd::SymmetryProduct({qcd::axes::spin(1, restricted)}));
  std::unordered_map<qcd::SymmetryLabel, std::size_t> old_ext, new_ext;
  old_ext[a] = static_cast<std::size_t>(alpha.rows());
  old_ext[b] = static_cast<std::size_t>(beta.rows());
  new_ext[a] = static_cast<std::size_t>(alpha.cols());
  new_ext[b] = static_cast<std::size_t>(beta.cols());
  qcd::SymmetryBlockedTensor<2>::BlockMap blocks;
  blocks[{a, a}] = std::make_shared<const Eigen::MatrixXd>(alpha);
  if (!restricted) {
    blocks[{b, b}] = std::make_shared<const Eigen::MatrixXd>(beta);
  }
  return qcd::SymmetryBlockedTensor<2>(
      qcd::SymmetryBlockedTensor<2>::SymmetriesArray{sym, sym},
      qcd::SymmetryBlockedTensor<2>::ExtentsArray{old_ext, new_ext},
      std::move(blocks));
}

TEST(MoTransformsTest, GeneralizedFockFromDefinition) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  constexpr int count = 3;
  Eigen::MatrixXd one_body(count, count), density(count, count);
  one_body << -0.50, 0.10, 0.20, 0.10, -1.20, -0.15, 0.20, -0.15, 3.00;
  density << 1.0, 0.2, -0.1, 0.2, 2.0, 0.15, -0.1, 0.15, 0.4;
  Eigen::VectorXd integrals(n4(count));
  for (int index = 0; index < integrals.size(); ++index)
    integrals(index) = 0.2 * std::sin(0.37 * index);
  Eigen::MatrixXd expected = one_body;
  for (int row = 0; row < count; ++row)
    for (int col = 0; col < count; ++col)
      for (int first = 0; first < count; ++first)
        for (int second = 0; second < count; ++second)
          expected(row, col) +=
              density(first, second) *
              (integrals(qcu::index4(row, col, first, second, count)) -
               0.5 * integrals(qcu::index4(row, first, second, col, count)));

  const Eigen::MatrixXd half = 0.5 * density;
  const auto restricted_fock = qcu::generalized_fock_matrix(
      qcd::make_spin_diagonal_rank2_sbt(one_body, one_body, true),
      qcd::make_spin_diagonal_rank4_sbt(integrals),
      qcd::make_spin_diagonal_rank2_sbt(half, half, true));
  EXPECT_TRUE(restricted_fock.all_aliased({{a, a}, {b, b}}));
  EXPECT_LT(max_abs(restricted_fock.block({a, a}) -
                    0.5 * (expected + expected.transpose())),
            1e-12);

  // Unrestricted: Coulomb with both densities, exchange with its own.
  // Also verifies sparse density support (some zero rows/cols).
  for (const int size : {count, 17}) {
    SCOPED_TRACE("size=" + std::to_string(size));
    Eigen::MatrixXd base_one_body(size, size), base_density(size, size);
    for (int row = 0; row < size; ++row)
      for (int col = 0; col < size; ++col) {
        base_one_body(row, col) =
            0.1 * (std::cos(row + 2.0 * col) + std::cos(col + 2.0 * row));
        base_density(row, col) =
            0.05 * (std::sin(row + 3.0 * col) + std::sin(col + 3.0 * row));
      }
    base_density.diagonal().array() += 1.0;
    if (size > count) {
      base_density.bottomRows(2).setZero();
      base_density.rightCols(2).setZero();
    }
    std::array<Eigen::VectorXd, 3> blocks;
    for (int block = 0; block < 3; ++block) {
      blocks[block].resize(n4(size));
      for (int index = 0; index < blocks[block].size(); ++index)
        blocks[block](index) = 0.2 * std::sin(0.37 * index + 0.4 * block);
    }
    const std::array<Eigen::MatrixXd, 2> spin_one_body{base_one_body,
                                                       1.3 * base_one_body};
    const std::array<Eigen::MatrixXd, 2> spin_density{0.6 * base_density,
                                                      0.4 * base_density};
    const auto result = qcu::generalized_fock_matrix(
        qcd::make_spin_diagonal_rank2_sbt(spin_one_body[0], spin_one_body[1],
                                          false),
        qcd::make_spin_diagonal_rank4_sbt(blocks[0], blocks[1], blocks[2],
                                          false),
        qcd::make_spin_diagonal_rank2_sbt(spin_density[0], spin_density[1],
                                          false));
    EXPECT_FALSE(result.all_aliased({{a, a}, {b, b}}));
    const auto chemist = [&](int left, int right, int p, int q, int r, int s) {
      if (left == right) return blocks[2 * left](qcu::index4(p, q, r, s, size));
      return left == 0 ? blocks[1](qcu::index4(p, q, r, s, size))
                       : blocks[1](qcu::index4(r, s, p, q, size));
    };
    const std::array<Eigen::MatrixXd, 2> res_blocks{result.block({a, a}),
                                                    result.block({b, b})};
    for (int spin = 0; spin < 2; ++spin) {
      Eigen::MatrixXd spin_expected = spin_one_body[spin];
      for (int row = 0; row < size; ++row)
        for (int col = 0; col < size; ++col)
          for (int first = 0; first < size; ++first)
            for (int second = 0; second < size; ++second) {
              for (int other = 0; other < 2; ++other)
                spin_expected(row, col) +=
                    spin_density[other](first, second) *
                    chemist(spin, other, row, col, first, second);
              spin_expected(row, col) -=
                  spin_density[spin](first, second) *
                  chemist(spin, spin, row, first, second, col);
            }
      EXPECT_LT(max_abs(res_blocks[spin] -
                        0.5 * (spin_expected + spin_expected.transpose())),
                1e-12);
    }
    EXPECT_GT(max_abs(res_blocks[0] - res_blocks[1]), 1e-3);
  }
}

TEST(MoTransformsTest, SemicanonicalAndIntegralTransformsAreCovariant) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  constexpr int count = 4;
  Eigen::MatrixXd one_body(count, count);
  one_body << -1.2, 0.08, -0.03, 0.02, 0.08, -0.4, 0.11, -0.01, -0.03, 0.11,
      0.5, 0.07, 0.02, -0.01, 0.07, 1.4;
  Eigen::VectorXd integrals(n4(count));
  for (int index = 0; index < integrals.size(); ++index)
    integrals(index) = 0.02 * std::sin(0.37 * index + 0.2);
  Eigen::MatrixXd density = Eigen::MatrixXd::Zero(count, count);
  density.diagonal() << 1.0, 0.7, 0.3, 0.0;
  density(1, 2) = density(2, 1) = 0.075;

  Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(count, count);
  basis(1, 1) = basis(2, 2) = std::cos(0.37);
  basis(1, 2) = -std::sin(0.37);
  basis(2, 1) = std::sin(0.37);

  const auto h1_sbt =
      qcd::make_spin_diagonal_rank2_sbt(one_body, one_body, true);
  const auto g2_sbt = qcd::make_spin_diagonal_rank4_sbt(integrals);
  const auto d1_sbt = qcd::make_spin_diagonal_rank2_sbt(density, density, true);
  const auto basis_sbt = qcd::make_spin_diagonal_rank2_sbt(basis, basis, true);

  const auto fock = qcu::generalized_fock_matrix(h1_sbt, g2_sbt, d1_sbt);
  const auto rotated_h1 = qcu::transform_one_body(h1_sbt, basis_sbt);
  const auto rotated_g2 = qcu::transform_two_body(g2_sbt, basis_sbt);
  const auto rotated_d1 = qcu::transform_one_body(d1_sbt, basis_sbt);
  EXPECT_TRUE(rotated_h1.all_aliased({{a, a}, {b, b}}));
  EXPECT_TRUE(
      rotated_g2.all_aliased({{a, a, a, a}, {a, a, b, b}, {b, b, b, b}}));
  const auto rotated_fock =
      qcu::generalized_fock_matrix(rotated_h1, rotated_g2, rotated_d1);
  EXPECT_LT(max_abs(rotated_fock.block({a, a}) -
                    basis.transpose() * fock.block({a, a}) * basis),
            1e-11);

  const auto semicanonical =
      qcu::semicanonical_rotation(rotated_fock, {{0}, {1, 2}, {3}}, 0.0);
  EXPECT_TRUE(semicanonical.all_aliased({{a, a}, {b, b}}));
  EXPECT_FALSE(semicanonical.block({a, a}).isIdentity(0.0));
  const auto diagonal = qcu::transform_one_body(rotated_fock, semicanonical);
  EXPECT_NEAR(diagonal.block({a, a})(1, 2), 0.0, 1e-12);
  EXPECT_LT(max_abs(semicanonical.block({a, a}).transpose() *
                        semicanonical.block({a, a}) -
                    Eigen::MatrixXd::Identity(count, count)),
            1e-12);

  const auto skipped =
      qcu::semicanonical_rotation(diagonal, {{0}, {1, 2}, {3}}, 1e-6);
  EXPECT_EQ(skipped.block({a, a}), Eigen::MatrixXd::Identity(count, count));

  const Eigen::MatrixXd inverse = basis.transpose();
  const auto inverse_sbt =
      qcd::make_spin_diagonal_rank2_sbt(inverse, inverse, true);
  EXPECT_LT(
      max_abs(qcu::transform_one_body(rotated_h1, inverse_sbt).block({a, a}) -
              one_body),
      1e-12);
  EXPECT_LT(
      max_abs(
          qcu::transform_two_body(rotated_g2, inverse_sbt).block({a, a, a, a}) -
          integrals),
      1e-12);

  // Unrestricted rotation transforms aaaa, aabb, bbbb with separate spin U's.
  const Eigen::MatrixXd second = semicanonical.block({a, a}) * basis;
  const auto u_unres = qcd::make_spin_diagonal_rank2_sbt(basis, second, false);
  const auto mixed = qcu::transform_two_body(g2_sbt, u_unres);
  EXPECT_FALSE(mixed.all_aliased({{a, a, a, a}, {b, b, b, b}}));
  const auto& mixed_ab = mixed.block({a, a, b, b});
  double mixed_error = 0.0;
  for (int p = 0; p < count; ++p)
    for (int q = 0; q < count; ++q)
      for (int r = 0; r < count; ++r)
        for (int s = 0; s < count; ++s) {
          double expected = 0.0;
          for (int ia = 0; ia < count; ++ia)
            for (int ib = 0; ib < count; ++ib)
              for (int ic = 0; ic < count; ++ic)
                for (int id = 0; id < count; ++id)
                  expected += basis(ia, p) * basis(ib, q) * second(ic, r) *
                              second(id, s) *
                              integrals(qcu::index4(ia, ib, ic, id, count));
          mixed_error = std::max(
              mixed_error,
              std::abs(mixed_ab(qcu::index4(p, q, r, s, count)) - expected));
        }
  EXPECT_LT(mixed_error, 1e-14);

  // Two-channel restricted rank-4 tensor (e.g. 2-RDM: aaaa == bbbb != aabb)
  // preserves two-channel aliasing under a restricted rotation.
  const Eigen::VectorXd integrals_ab = 1.5 * integrals;
  const auto two_channel = qcd::make_spin_diagonal_rank4_sbt(
      integrals, integrals_ab, integrals, /*restricted=*/true);
  const auto two_channel_rot = qcu::transform_two_body(two_channel, basis_sbt);
  EXPECT_TRUE(two_channel_rot.all_aliased({{a, a, a, a}, {b, b, b, b}}));
  EXPECT_FALSE(two_channel_rot.all_aliased({{a, a, a, a}, {a, a, b, b}}));
  EXPECT_LT(max_abs(two_channel_rot.block({a, a, b, b}) -
                    1.5 * two_channel_rot.block({a, a, a, a})),
            1e-12);
}

TEST(MoTransformsTest, SupportsRectangularTransformations) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  constexpr int n_old = 4, n_new = 2;
  Eigen::MatrixXd h(n_old, n_old);
  for (int i = 0; i < n_old; ++i)
    for (int j = 0; j < n_old; ++j) h(i, j) = std::cos(0.4 * i + 0.7 * j);
  Eigen::VectorXd g(n4(n_old));
  for (int idx = 0; idx < g.size(); ++idx) g(idx) = 0.1 * std::sin(0.23 * idx);

  Eigen::MatrixXd u_a(n_old, n_new), u_b(n_old, n_new);
  for (int i = 0; i < n_old; ++i)
    for (int j = 0; j < n_new; ++j) {
      u_a(i, j) = std::sin(0.5 * i + 0.3 * j + 0.2);
      u_b(i, j) = std::cos(0.3 * i - 0.6 * j + 0.1);
    }

  const auto h_sbt = qcd::make_spin_diagonal_rank2_sbt(h, h, true);
  const auto g_sbt = qcd::make_spin_diagonal_rank4_sbt(g);
  const auto u_sbt = make_rectangular_rotation(u_a, u_b, false);

  const auto h_new = qcu::transform_one_body(h_sbt, u_sbt);
  EXPECT_LT(max_abs(h_new.block({a, a}) - u_a.transpose() * h * u_a), 1e-14);
  EXPECT_LT(max_abs(h_new.block({b, b}) - u_b.transpose() * h * u_b), 1e-14);

  const auto g_new = qcu::transform_two_body(g_sbt, u_sbt);
  const auto& g_ab = g_new.block({a, a, b, b});
  EXPECT_EQ(g_ab.size(), n4(n_new));
  for (int p = 0; p < n_new; ++p)
    for (int q = 0; q < n_new; ++q)
      for (int r = 0; r < n_new; ++r)
        for (int s = 0; s < n_new; ++s) {
          double expected = 0.0;
          for (int ia = 0; ia < n_old; ++ia)
            for (int ib = 0; ib < n_old; ++ib)
              for (int ic = 0; ic < n_old; ++ic)
                for (int id = 0; id < n_old; ++id)
                  expected += u_a(ia, p) * u_a(ib, q) * u_b(ic, r) *
                              u_b(id, s) *
                              g(qcu::index4(ia, ib, ic, id, n_old));
          EXPECT_NEAR(g_ab(qcu::index4(p, q, r, s, n_new)), expected, 1e-14);
        }
}

}  // namespace
