// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <memory>
#include <qdk/chemistry/data/symmetry/symmetry_blocked_tensor.hpp>
#include <qdk/chemistry/utils/mo_transforms.hpp>
#include <qdk/chemistry/utils/rdm_utils.hpp>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <unordered_map>

namespace {

namespace qcd = qdk::chemistry::data;
namespace qcu = qdk::chemistry::utils;

template <typename Derived>
double max_abs(const Eigen::MatrixBase<Derived>& value) {
  return value.cwiseAbs().maxCoeff();
}

Eigen::Index n4(std::size_t n) {
  return static_cast<Eigen::Index>(qcu::tensor_size({n, n, n, n}));
}

TEST(RdmUtilsTest, TwoBodyCumulantVanishesForSingleDeterminants) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  constexpr std::size_t n = 3;
  // Open-shell determinant |2 u 0> -> alpha occupies {0, 1}, beta occupies {0}.
  Eigen::MatrixXd ga = Eigen::MatrixXd::Zero(n, n);
  Eigen::MatrixXd gb = Eigen::MatrixXd::Zero(n, n);
  ga(0, 0) = ga(1, 1) = 1.0;
  gb(0, 0) = 1.0;

  Eigen::VectorXd g_aaaa = Eigen::VectorXd::Zero(n4(n));
  Eigen::VectorXd g_aabb = Eigen::VectorXd::Zero(n4(n));
  Eigen::VectorXd g_bbbb = Eigen::VectorXd::Zero(n4(n));
  for (std::size_t p = 0; p < n; ++p)
    for (std::size_t q = 0; q < n; ++q)
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t s = 0; s < n; ++s) {
          const auto idx =
              static_cast<Eigen::Index>(qcu::index4(p, q, r, s, n));
          g_aaaa(idx) = ga(p, q) * ga(r, s) - ga(p, s) * ga(r, q);
          g_aabb(idx) = ga(p, q) * gb(r, s);
          g_bbbb(idx) = gb(p, q) * gb(r, s) - gb(p, s) * gb(r, q);
        }

  const auto one = qcd::make_spin_diagonal_rank2_sbt(ga, gb, false);
  const auto two =
      qcd::make_spin_diagonal_rank4_sbt(g_aaaa, g_aabb, g_bbbb, false);
  const auto cumulant = qcu::two_body_cumulant(one, two);
  EXPECT_FALSE(cumulant.all_aliased({{a, a, a, a}, {b, b, b, b}}));
  EXPECT_EQ(max_abs(cumulant.block({a, a, a, a})), 0.0);
  EXPECT_EQ(max_abs(cumulant.block({a, a, b, b})), 0.0);
  EXPECT_EQ(max_abs(cumulant.block({b, b, b, b})), 0.0);
}

TEST(RdmUtilsTest,
     TwoBodyCumulantMatchesCorrelatedTwoElectronSingletAndRotatesCovariantly) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  constexpr std::size_t n = 2;
  // State c0 |20> + c1 |02> with c0 = 0.8, c1 = -0.6.
  const double c0 = 0.8, c1 = -0.6;
  Eigen::MatrixXd g1 = Eigen::MatrixXd::Zero(n, n);
  g1(0, 0) = c0 * c0;
  g1(1, 1) = c1 * c1;

  Eigen::VectorXd g_aaaa = Eigen::VectorXd::Zero(n4(n));
  Eigen::VectorXd g_aabb = Eigen::VectorXd::Zero(n4(n));
  g_aabb(static_cast<Eigen::Index>(qcu::index4(0, 0, 0, 0, n))) = c0 * c0;
  g_aabb(static_cast<Eigen::Index>(qcu::index4(1, 1, 1, 1, n))) = c1 * c1;
  g_aabb(static_cast<Eigen::Index>(qcu::index4(0, 1, 0, 1, n))) = c0 * c1;
  g_aabb(static_cast<Eigen::Index>(qcu::index4(1, 0, 1, 0, n))) = c0 * c1;

  const auto one = qcd::make_spin_diagonal_rank2_sbt(g1, g1, true);
  const auto two =
      qcd::make_spin_diagonal_rank4_sbt(g_aaaa, g_aabb, g_aaaa, true);
  const auto cumulant = qcu::two_body_cumulant(one, two);
  EXPECT_TRUE(cumulant.all_aliased({{a, a, a, a}, {b, b, b, b}}));

  const auto& laa = cumulant.block({a, a, a, a});
  const auto& lab = cumulant.block({a, a, b, b});
  EXPECT_NEAR(laa(static_cast<Eigen::Index>(qcu::index4(0, 0, 1, 1, n))),
              -(c0 * c0) * (c1 * c1), 1e-15);
  EXPECT_NEAR(laa(static_cast<Eigen::Index>(qcu::index4(0, 1, 1, 0, n))),
              (c0 * c0) * (c1 * c1), 1e-15);
  EXPECT_NEAR(lab(static_cast<Eigen::Index>(qcu::index4(0, 0, 0, 0, n))),
              c0 * c0 * (1.0 - c0 * c0), 1e-15);
  EXPECT_NEAR(lab(static_cast<Eigen::Index>(qcu::index4(0, 1, 0, 1, n))),
              c0 * c1, 1e-15);

  // Covariance under an orbital rotation U.
  const double theta = 0.43;
  Eigen::MatrixXd u(2, 2);
  u << std::cos(theta), -std::sin(theta), std::sin(theta), std::cos(theta);
  const auto u_sbt = qcd::make_spin_diagonal_rank2_sbt(u, u, true);
  const auto rotated_cumulant = qcu::two_body_cumulant(
      qcu::transform_one_body(one, u_sbt), qcu::transform_two_body(two, u_sbt));
  const auto expected_cumulant = qcu::transform_two_body(cumulant, u_sbt);
  EXPECT_LT(max_abs(rotated_cumulant.block({a, a, a, a}) -
                    expected_cumulant.block({a, a, a, a})),
            1e-14);
  EXPECT_LT(max_abs(rotated_cumulant.block({a, a, b, b}) -
                    expected_cumulant.block({a, a, b, b})),
            1e-14);
}

TEST(RdmUtilsTest, SpinAverageMatchesTripletMultipletEnsemble) {
  const auto a = qcd::axes::alpha(), b = qcd::axes::beta();
  constexpr std::size_t n = 2;

  // M_s = +1 component |uu>.
  Eigen::MatrixXd g1_p1_a = Eigen::MatrixXd::Identity(n, n);
  Eigen::MatrixXd g1_p1_b = Eigen::MatrixXd::Zero(n, n);
  Eigen::VectorXd g2_p1_aa = Eigen::VectorXd::Zero(n4(n));
  g2_p1_aa(static_cast<Eigen::Index>(qcu::index4(0, 0, 1, 1, n))) = 1.0;
  g2_p1_aa(static_cast<Eigen::Index>(qcu::index4(1, 1, 0, 0, n))) = 1.0;
  g2_p1_aa(static_cast<Eigen::Index>(qcu::index4(0, 1, 1, 0, n))) = -1.0;
  g2_p1_aa(static_cast<Eigen::Index>(qcu::index4(1, 0, 0, 1, n))) = -1.0;
  const Eigen::VectorXd zero4 = Eigen::VectorXd::Zero(n4(n));

  const auto one_p1 =
      qcd::make_spin_diagonal_rank2_sbt(g1_p1_a, g1_p1_b, false);
  const auto two_p1 =
      qcd::make_spin_diagonal_rank4_sbt(g2_p1_aa, zero4, zero4, false);

  // M_s = 0 component (|ud> + |du>) / sqrt(2):
  // Gamma^{ab}_{0011} = Gamma^{ab}_{1100} = 1/2,
  // Gamma^{ab}_{0110} = Gamma^{ab}_{1001} = -1/2.
  Eigen::MatrixXd g1_0 = 0.5 * Eigen::MatrixXd::Identity(n, n);
  Eigen::VectorXd g2_0_ab = Eigen::VectorXd::Zero(n4(n));
  g2_0_ab(static_cast<Eigen::Index>(qcu::index4(0, 0, 1, 1, n))) = 0.5;
  g2_0_ab(static_cast<Eigen::Index>(qcu::index4(1, 1, 0, 0, n))) = 0.5;
  g2_0_ab(static_cast<Eigen::Index>(qcu::index4(0, 1, 1, 0, n))) = -0.5;
  g2_0_ab(static_cast<Eigen::Index>(qcu::index4(1, 0, 0, 1, n))) = -0.5;
  const auto one_0 = qcd::make_spin_diagonal_rank2_sbt(g1_0, g1_0, true);
  const auto two_0 =
      qcd::make_spin_diagonal_rank4_sbt(zero4, g2_0_ab, zero4, true);

  const auto avg_one_p1 = qcu::spin_average_one_rdm(one_p1);
  const auto avg_one_0 = qcu::spin_average_one_rdm(one_0);
  const auto avg_two_p1 = qcu::spin_average_two_rdm(two_p1);
  const auto avg_two_0 = qcu::spin_average_two_rdm(two_0);

  EXPECT_TRUE(avg_one_p1.all_aliased({{a, a}, {b, b}}));
  EXPECT_TRUE(avg_two_p1.all_aliased({{a, a, a, a}, {b, b, b, b}}));
  EXPECT_LT(max_abs(avg_one_p1.block({a, a}) - avg_one_0.block({a, a})), 1e-15);
  EXPECT_LT(
      max_abs(avg_two_p1.block({a, a, a, a}) - avg_two_0.block({a, a, a, a})),
      1e-15);
  EXPECT_LT(
      max_abs(avg_two_p1.block({a, a, b, b}) - avg_two_0.block({a, a, b, b})),
      1e-15);

  // Trivial-symmetry (spin-traced) tensors produce identical averages.
  auto trivial = std::make_shared<const qcd::SymmetryProduct>(
      qcd::SymmetryProduct::trivial());
  const qcd::SymmetryLabel label;
  const std::unordered_map<qcd::SymmetryLabel, std::size_t> ext{{label, n}};
  const qcd::SymmetryBlockedTensor<2> traced_1_sbt(
      {trivial, trivial}, {ext, ext},
      {{{label, label},
        std::make_shared<const Eigen::MatrixXd>(g1_p1_a + g1_p1_b)}});
  const qcd::SymmetryBlockedTensor<4> traced_2_sbt(
      {trivial, trivial, trivial, trivial}, {ext, ext, ext, ext},
      {{{label, label, label, label},
        std::make_shared<const Eigen::VectorXd>(g2_p1_aa)}});
  EXPECT_LT(max_abs(qcu::spin_average_one_rdm(traced_1_sbt).block({a, a}) -
                    avg_one_p1.block({a, a})),
            1e-15);
  EXPECT_LT(
      max_abs(qcu::spin_average_two_rdm(traced_2_sbt).block({a, a, a, a}) -
              avg_two_p1.block({a, a, a, a})),
      1e-15);
  EXPECT_LT(
      max_abs(qcu::spin_average_two_rdm(traced_2_sbt).block({a, a, b, b}) -
              avg_two_p1.block({a, a, b, b})),
      1e-15);

  // Ensemble cumulant of the triplet determinant is nonzero (+1/12 aa, -1/12
  // ab).
  const auto cumulant = qcu::two_body_cumulant(avg_one_p1, avg_two_p1);
  EXPECT_NEAR(cumulant.block({a, a, a, a})(
                  static_cast<Eigen::Index>(qcu::index4(0, 0, 1, 1, n))),
              1.0 / 12.0, 1e-15);
  EXPECT_NEAR(cumulant.block({a, a, b, b})(
                  static_cast<Eigen::Index>(qcu::index4(0, 0, 1, 1, n))),
              -1.0 / 12.0, 1e-15);
}

}  // namespace
