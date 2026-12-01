// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <qdk/chemistry/utils/mo_transforms.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <string>
#include <vector>

namespace {

namespace qcu = qdk::chemistry::utils;

template <typename Derived>
double max_abs(const Eigen::MatrixBase<Derived>& value) {
  return value.cwiseAbs().maxCoeff();
}

Eigen::Index n4(int n) {
  const auto u = static_cast<std::size_t>(n);
  return static_cast<Eigen::Index>(qcu::tensor_size({u, u, u, u}));
}

Eigen::MatrixXd spin_free_fock(const Eigen::MatrixXd& one_body,
                               const Eigen::VectorXd& integrals,
                               const Eigen::MatrixXd& density, int norb) {
  std::vector<int> all(norb);
  std::iota(all.begin(), all.end(), 0);
  const Eigen::MatrixXd half = 0.5 * density;
  return qcu::generalized_fock_matrices(
      {one_body, one_body},
      {std::cref(integrals), std::cref(integrals), std::cref(integrals)}, all,
      {half, half}, norb, true)[0];
}

TEST(MoTransformsTest, GeneralizedFockFromDefinition) {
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
  EXPECT_LT(max_abs(spin_free_fock(one_body, integrals, density, count) -
                    0.5 * (expected + expected.transpose())),
            1e-12);

  // Per spin: Coulomb with both densities, exchange with its own. Seventeen
  // orbitals also run the threaded loops.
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
    std::vector<int> all(size);
    std::iota(all.begin(), all.end(), 0);
    const auto result = qcu::generalized_fock_matrices(
        spin_one_body,
        {std::cref(blocks[0]), std::cref(blocks[1]), std::cref(blocks[2])}, all,
        spin_density, size, false);
    const auto chemist = [&](int left, int right, int p, int q, int r, int s) {
      if (left == right) return blocks[2 * left](qcu::index4(p, q, r, s, size));
      return left == 0 ? blocks[1](qcu::index4(p, q, r, s, size))
                       : blocks[1](qcu::index4(r, s, p, q, size));
    };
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
      EXPECT_LT(max_abs(result[spin] -
                        0.5 * (spin_expected + spin_expected.transpose())),
                1e-12);
    }
    EXPECT_GT(max_abs(result[0] - result[1]), 1e-3);
  }
}

TEST(MoTransformsTest, SemicanonicalPrimitivesAreCovariantAndReversible) {
  constexpr int count = 4;
  Eigen::MatrixXd one_body(count, count);
  one_body << -1.2, 0.08, -0.03, 0.02, 0.08, -0.4, 0.11, -0.01, -0.03, 0.11,
      0.5, 0.07, 0.02, -0.01, 0.07, 1.4;
  Eigen::VectorXd integrals(n4(count));
  for (int index = 0; index < integrals.size(); ++index)
    integrals(index) = 0.02 * std::sin(0.37 * index + 0.2);
  Eigen::MatrixXd density = Eigen::MatrixXd::Zero(count, count);
  density.diagonal() << 2.0, 1.4, 0.6, 0.0;
  density(1, 2) = density(2, 1) = 0.15;
  Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(count, count);
  basis(1, 1) = basis(2, 2) = std::cos(0.37);
  basis(1, 2) = -std::sin(0.37);
  basis(2, 1) = std::sin(0.37);
  const auto fock = spin_free_fock(one_body, integrals, density, count);
  const auto rotated =
      spin_free_fock(qcu::rotate_one_body(one_body, basis),
                     qcu::rotate_two_body(integrals, basis, basis, count),
                     qcu::rotate_one_body(density, basis), count);
  EXPECT_LT(max_abs(rotated - basis.transpose() * fock * basis), 1e-11);
  const auto semicanonical =
      qcu::semicanonical_rotation(rotated, {{0}, {1, 2}, {3}}, 0.0);
  EXPECT_TRUE(semicanonical.rotated());
  const auto diagonal = qcu::rotate_one_body(rotated, semicanonical.matrix);
  EXPECT_NEAR(diagonal(1, 2), 0.0, 1e-12);
  EXPECT_LT(max_abs(semicanonical.matrix.transpose() * semicanonical.matrix -
                    Eigen::MatrixXd::Identity(count, count)),
            1e-12);
  const auto skipped =
      qcu::semicanonical_rotation(diagonal, {{0}, {1, 2}, {3}}, 1e-6);
  EXPECT_FALSE(skipped.rotated());
  EXPECT_EQ(skipped.matrix, Eigen::MatrixXd::Identity(count, count));
  EXPECT_LT(max_abs(qcu::rotate_one_body(qcu::rotate_one_body(one_body, basis),
                                         basis.transpose()) -
                    one_body),
            1e-12);
  const Eigen::MatrixXd inverse = basis.transpose();
  EXPECT_LT(max_abs(qcu::rotate_two_body(
                        qcu::rotate_two_body(integrals, basis, basis, count),
                        inverse, inverse, count) -
                    integrals),
            1e-12);

  // aabb integrals rotate their (pq) and (rs) pairs separately.
  const Eigen::MatrixXd second = semicanonical.matrix * basis;
  const auto mixed = qcu::rotate_two_body(integrals, basis, second, count);
  double mixed_error = 0.0;
  for (int p = 0; p < count; ++p)
    for (int q = 0; q < count; ++q)
      for (int r = 0; r < count; ++r)
        for (int s = 0; s < count; ++s) {
          double expected = 0.0;
          for (int a = 0; a < count; ++a)
            for (int b = 0; b < count; ++b)
              for (int c = 0; c < count; ++c)
                for (int d = 0; d < count; ++d)
                  expected += basis(a, p) * basis(b, q) * second(c, r) *
                              second(d, s) *
                              integrals(qcu::index4(a, b, c, d, count));
          mixed_error = std::max(
              mixed_error,
              std::abs(mixed(qcu::index4(p, q, r, s, count)) - expected));
        }
  EXPECT_LT(mixed_error, 1e-14);

  // Asymmetric off-diagonal block is symmetrized before tolerance and solve.
  Eigen::MatrixXd asymmetric = Eigen::MatrixXd::Zero(2, 2);
  asymmetric << -1.0, 1e-5, 0.0, 1.0;
  const auto sym_rot = qcu::semicanonical_rotation(asymmetric, {{0, 1}}, 1e-6);
  EXPECT_TRUE(sym_rot.rotated());
  const Eigen::MatrixXd sym_part = 0.5 * (asymmetric + asymmetric.transpose());
  EXPECT_NEAR(qcu::rotate_one_body(sym_part, sym_rot.matrix)(0, 1), 0.0, 1e-14);
}

TEST(MoTransformsTest, RotateAxesHandlesEmptyAndInPlaceRotations) {
  const std::vector<double> input{1.0, -2.0, 3.5, 4.25, -5.5, 6.0, 7.0, -8.0};
  std::vector<double> out(input.size(), -999.0);
  qcu::rotate_axes(input.data(), out.data(),
                   static_cast<Eigen::Index>(input.size()), {});
  EXPECT_EQ(out, input);

  Eigen::MatrixXd u(2, 2);
  const double theta = 0.61;
  u << std::cos(theta), -std::sin(theta), std::sin(theta), std::cos(theta);
  for (const std::size_t passes : {1, 2, 3}) {
    const std::size_t size = std::size_t{1} << passes;
    std::vector<double> src(size);
    for (std::size_t i = 0; i < size; ++i)
      src[i] = std::sin(0.7 * static_cast<double>(i + 1));
    std::vector<const Eigen::MatrixXd*> rots(passes, &u);
    std::vector<double> reference(size, 0.0);
    qcu::rotate_axes(src.data(), reference.data(),
                     static_cast<Eigen::Index>(size), rots);
    std::vector<double> inplace = src;
    qcu::rotate_axes(inplace.data(), inplace.data(),
                     static_cast<Eigen::Index>(size), rots);
    for (std::size_t i = 0; i < size; ++i)
      EXPECT_NEAR(inplace[i], reference[i], 1e-14);
  }
}

}  // namespace
