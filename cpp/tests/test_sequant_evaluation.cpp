// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <SeQuant/core/context.hpp>
#include <SeQuant/core/expr.hpp>
#include <SeQuant/core/expressions/tensor.hpp>
#include <SeQuant/core/expressions/variable.hpp>
#include <SeQuant/core/op.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <qdk/chemistry/utils/tensor_index.hpp>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../src/qdk/chemistry/algorithms/microsoft/sequant_evaluation.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace sequant;
namespace evaluation =
    qdk::chemistry::algorithms::microsoft::sequant_evaluation;
using qdk::chemistry::utils::index4;

auto scoped_context() {
  return set_scoped_default_context(
      {.index_basis_registry_shared_ptr =
           mbpt::make_min_sr_spaces(mbpt::SpinConvention::None),
       .vacuum = Vacuum::SingleProduct});
}

// Alpha 0, 1 | 3, 4 and beta 2 | 5, 6, 7; the target is a permuted subset.
evaluation::SpinOrbitalSpace test_space() {
  evaluation::SpinOrbitalSpace space;
  space.occupied = {std::vector<std::size_t>{0, 1},
                    std::vector<std::size_t>{2}};
  space.virtuals = {std::vector<std::size_t>{3, 4},
                    std::vector<std::size_t>{5, 6, 7}};
  space.target = {5, 0, 3, 2, 7};
  return space;
}

int spin(std::size_t orbital) { return orbital == 2 || orbital > 4 ? 1 : 0; }

double f_element(std::size_t p, std::size_t q) {
  return spin(p) == spin(q) ? 1.0 + 10.0 * p + q : 0.0;
}

// Antisymmetric within bra and within ket, and zero unless spin is conserved.
template <typename Pair>
double antisymmetric(Pair pair, std::size_t p, std::size_t q, std::size_t r,
                     std::size_t s) {
  const auto direct = [&](std::size_t a, std::size_t b, std::size_t c,
                          std::size_t d) {
    return spin(a) == spin(c) && spin(b) == spin(d) ? pair(a, c) * pair(b, d)
                                                    : 0.0;
  };
  return direct(p, q, r, s) - direct(q, p, r, s);
}

double g_element(std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
  const auto pair = [](std::size_t a, std::size_t b) {
    return 0.3 + 0.07 * a - 0.02 * b;
  };
  return antisymmetric(pair, p, q, r, s);
}

double t_element(std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
  const auto pair = [](std::size_t a, std::size_t b) {
    return -0.1 + 0.05 * a * b;
  };
  return antisymmetric(pair, p, q, r, s);
}

double test_leaf(std::wstring_view label, std::span<const std::size_t> slots) {
  if (label == L"f") return f_element(slots[0], slots[1]);
  if (label == L"g") return g_element(slots[0], slots[1], slots[2], slots[3]);
  return t_element(slots[0], slots[1], slots[2], slots[3]);
}

ExprPtr fock_operator() {
  const Index p1{L"p_1"}, p2{L"p_2"};
  return ex<Tensor>(L"f", bra{p1}, ket{p2}) * ex<FNOperator>(cre{p1}, ann{p2});
}

TEST(SeQuantEvaluationTest, OneBodyTermFollowsTargetOrderAndSpinBlocks) {
  const auto context = scoped_context();
  const auto space = test_space();
  const auto result = evaluation::evaluate(fock_operator(), space, test_leaf);
  const auto n = space.target.size();
  EXPECT_EQ(result.scalar, 0.0);
  for (std::size_t x = 0; x < n; ++x)
    for (std::size_t y = 0; y < n; ++y)
      EXPECT_EQ(result.one_body[x * n + y],
                f_element(space.target[x], space.target[y]));
  EXPECT_TRUE(std::all_of(result.two_body.begin(), result.two_body.end(),
                          [](double value) { return value == 0.0; }));
}

TEST(SeQuantEvaluationTest, TwoBodyTermIsAccumulatedPerSpinPattern) {
  const auto context = scoped_context();
  const Index p1{L"p_1"}, p2{L"p_2"}, p3{L"p_3"}, p4{L"p_4"};
  const auto expression = ex<Tensor>(L"g", bra{p1, p2}, ket{p3, p4}) *
                          ex<FNOperator>(cre{p1, p2}, ann{p3, p4});
  const auto element = [](std::size_t p, std::size_t q, std::size_t r,
                          std::size_t s) {
    return 1.0 + 1000.0 * p + 100.0 * q + 10.0 * r + s;
  };
  const auto space = test_space();
  const auto result = evaluation::evaluate(
      expression, space,
      [&](std::wstring_view, std::span<const std::size_t> slots) {
        return element(slots[0], slots[1], slots[2], slots[3]);
      });
  const auto n = space.target.size();
  const auto& orbitals = space.target;
  for (std::size_t x = 0; x < n; ++x)
    for (std::size_t y = 0; y < n; ++y)
      for (std::size_t z = 0; z < n; ++z)
        for (std::size_t w = 0; w < n; ++w) {
          const auto p = orbitals[x], q = orbitals[y], r = orbitals[z],
                     s = orbitals[w];
          const bool conserved = spin(p) + spin(q) == spin(r) + spin(s);
          EXPECT_EQ(result.two_body[index4(x, y, z, w, n)],
                    conserved ? element(p, q, r, s) : 0.0);
        }
  EXPECT_TRUE(std::all_of(result.one_body.begin(), result.one_body.end(),
                          [](double value) { return value == 0.0; }));
}

TEST(SeQuantEvaluationTest, ContractionsMatchSpinOrbitalSums) {
  const auto context = scoped_context();
  const auto space = test_space();
  const std::vector<std::size_t> occupied{0, 1, 2}, virtuals{3, 4, 5, 6, 7};
  const Index i1{L"i_1"}, i2{L"i_2"}, a1{L"a_1"}, a2{L"a_2"};
  const auto energy =
      ex<Constant>(rational{1, 4}) *
      ex<Tensor>(L"g", bra{i1, i2}, ket{a1, a2}, Symmetry::Antisymm) *
      ex<Tensor>(L"t", bra{a1, a2}, ket{i1, i2}, Symmetry::Antisymm);
  double expected = 0.0;
  for (const auto i : occupied)
    for (const auto j : occupied)
      for (const auto a : virtuals)
        for (const auto b : virtuals)
          expected += 0.25 * g_element(i, j, a, b) * t_element(a, b, i, j);
  ASSERT_NE(expected, 0.0);
  EXPECT_NEAR(evaluation::evaluate(energy, space, test_leaf).scalar, expected,
              1e-12 * std::abs(expected));

  const Index p1{L"p_1"}, p2{L"p_2"};
  const auto product = ex<Tensor>(L"f", bra{p1}, ket{i1}) *
                       ex<Tensor>(L"f", bra{i1}, ket{p2}) *
                       ex<FNOperator>(cre{p1}, ann{p2});
  const auto result = evaluation::evaluate(product, space, test_leaf);
  const auto n = space.target.size();
  for (std::size_t x = 0; x < n; ++x)
    for (std::size_t y = 0; y < n; ++y) {
      double sum = 0.0;
      for (const auto i : occupied)
        sum += f_element(space.target[x], i) * f_element(i, space.target[y]);
      EXPECT_NEAR(result.one_body[x * n + y], sum, 1e-9);
    }
}

TEST(SeQuantEvaluationTest, RejectsInconsistentSpaces) {
  const auto context = scoped_context();
  std::vector<evaluation::SpinOrbitalSpace> spaces(5, test_space());
  spaces[0].occupied[1].push_back(1);
  spaces[1].virtuals[0].push_back(0);
  spaces[2].occupied[0].push_back(0);
  spaces[3].target.push_back(8);
  spaces[4].target.push_back(0);
  for (const auto& space : spaces)
    EXPECT_THROW(evaluation::evaluate(fock_operator(), space, test_leaf),
                 std::invalid_argument);
}

TEST(SeQuantEvaluationTest, RejectsUnsupportedExpressions) {
  const auto context = scoped_context();
  const Index p1{L"p_1"}, p2{L"p_2"}, i1{L"i_1"}, i2{L"i_2"}, a1{L"a_1"};
  const auto f = [](const Index& bra_index, const Index& ket_index) {
    return ex<Tensor>(L"f", bra{bra_index}, ket{ket_index});
  };
  const auto excitation = [&] { return ex<FNOperator>(cre{p1}, ann{p2}); };
  const std::vector<ExprPtr> expressions{
      f(i1, i1),
      ex<Tensor>(L"g", bra{p1, i1}, ket{p2, i1}) * excitation(),
      f(i1, a1) * ex<Tensor>(L"g", bra{a1, i2}, ket{i1, i2}),
      f(i1, i1) * f(i2, i2),
      ex<Variable>(L"x") * fock_operator(),
      ex<Constant>(2) * excitation(),
      f(p1, p2) * ex<FNOperator>(cre{p1}, ann{p2, i1})};
  for (const auto& expression : expressions)
    EXPECT_THROW(evaluation::evaluate(expression, test_space(), test_leaf),
                 std::invalid_argument);
}

TEST(SeQuantEvaluationTest, ConstantTermAddsToTheScalar) {
  const auto context = scoped_context();
  const auto result = evaluation::evaluate(
      fock_operator() + ex<Constant>(rational{3, 2}), test_space(), test_leaf);
  EXPECT_EQ(result.scalar, 1.5);
}

TEST(SeQuantEvaluationTest, LeafErrorsPropagateFromEveryWorker) {
  const auto context = scoped_context();
  const Index p1{L"p_1"}, p2{L"p_2"}, p3{L"p_3"}, p4{L"p_4"}, i1{L"i_1"};
  const auto contraction = ex<Tensor>(L"f", bra{p1}, ket{i1}) *
                           ex<Tensor>(L"f", bra{i1}, ket{p2}) *
                           ex<FNOperator>(cre{p1}, ann{p2});
  const auto two_body = ex<Tensor>(L"g", bra{p1, p2}, ket{p3, p4}) *
                        ex<FNOperator>(cre{p1, p2}, ann{p3, p4});
  const auto expression = fock_operator() + contraction + two_body;
  const auto failing = [](std::wstring_view label,
                          std::span<const std::size_t> slots) {
    if (std::find(slots.begin(), slots.end(), 7) != slots.end())
      throw std::runtime_error("leaf failure");
    return test_leaf(label, slots);
  };
#ifdef _OPENMP
  struct RestoreThreads {
    int threads = omp_get_max_threads();
    ~RestoreThreads() { omp_set_num_threads(threads); }
  } restore;
  for (int workers : {1, 4}) {
    SCOPED_TRACE(workers);
    omp_set_num_threads(workers);
    EXPECT_THROW(evaluation::evaluate(expression, test_space(), failing),
                 std::runtime_error);
  }
#else
  EXPECT_THROW(evaluation::evaluate(expression, test_space(), failing),
               std::runtime_error);
#endif
}

TEST(SeQuantEvaluationTest, SpinBlockedMatchesSpinFreeAndAntisymmetrizes) {
  const auto mr_scope = set_scoped_default_context(
      {.index_basis_registry_shared_ptr = mbpt::make_mr_spaces(),
       .vacuum = Vacuum::MultiProduct});
  const Index i1{L"i_1"}, i2{L"i_2"}, u1{L"u_1"}, u2{L"u_2"}, u3{L"u_3"},
      u4{L"u_4"}, a1{L"a_1"}, a2{L"a_2"};
  const auto antisymm = TensorSymmetries{.perm = Symmetry::Antisymm,
                                         .column = ColumnSymmetry::Symm};
  const auto expr = ex<Constant>(rational{3, 2}) +
                    ex<Constant>(rational{1, 4}) *
                        ex<Tensor>(L"H", bra{i1, i2}, ket{a1, a2}, antisymm) *
                        ex<Tensor>(L"T", bra{a1, a2}, ket{i1, i2}, antisymm) +
                    ex<Tensor>(L"H", bra{u1}, ket{i1}) *
                        ex<Tensor>(L"T", bra{i1}, ket{u2}) *
                        ex<FNOperator>(cre{u1}, ann{u2}) +
                    ex<Tensor>(L"H", bra{u1, u2}, ket{u3, a1}, antisymm) *
                        ex<Tensor>(L"T", bra{a1}, ket{u4}) *
                        ex<FNOperator>(cre{u1, u2}, ann{u3, u4});

  const evaluation::SpaceExtents extents{
      {L"i", {2, 2}}, {L"u", {3, 3}}, {L"a", {2, 2}}};
  const auto space_offset = [](std::wstring_view sp) -> std::size_t {
    return sp == L"i" ? 0 : sp == L"u" ? 2 : 5;
  };
  const auto pair_val = [](std::size_t p, std::size_t q) {
    return 0.25 + 0.13 * static_cast<double>(p) - 0.07 * static_cast<double>(q);
  };
  const auto fill_leaves = [&](std::span<const evaluation::LeafBlock> blocks,
                               const evaluation::LeafAllocator& allocate) {
    for (std::size_t idx = 0; idx < blocks.size(); ++idx) {
      const auto& blk = blocks[idx];
      auto out = allocate(idx);
      const auto rank = blk.extents.size();
      if (rank == 2) {
        const auto o0 = space_offset(blk.spaces[0]);
        const auto o1 = space_offset(blk.spaces[1]);
        const double scale = blk.label == L"H" ? 1.0 : -0.4;
        for (std::size_t p = 0; p < blk.extents[0]; ++p)
          for (std::size_t q = 0; q < blk.extents[1]; ++q)
            out[p * blk.extents[1] + q] = scale * pair_val(o0 + p, o1 + q);
      } else {
        const auto o0 = space_offset(blk.spaces[0]);
        const auto o1 = space_offset(blk.spaces[1]);
        const auto o2 = space_offset(blk.spaces[2]);
        const auto o3 = space_offset(blk.spaces[3]);
        const double scale = blk.label == L"H" ? 0.8 : -0.3;
        const auto e0 = blk.extents[0], e1 = blk.extents[1],
                   e2 = blk.extents[2], e3 = blk.extents[3];
        for (std::size_t p = 0; p < e0; ++p)
          for (std::size_t q = 0; q < e1; ++q)
            for (std::size_t r = 0; r < e2; ++r)
              for (std::size_t s = 0; s < e3; ++s) {
                double val = 0.0;
                if (blk.spins[0] == blk.spins[2] &&
                    blk.spins[1] == blk.spins[3])
                  val += pair_val(o0 + p, o2 + r) * pair_val(o1 + q, o3 + s);
                if (blk.spins[0] == blk.spins[3] &&
                    blk.spins[1] == blk.spins[2])
                  val -= pair_val(o0 + p, o3 + s) * pair_val(o1 + q, o2 + r);
                out[((p * e1 + q) * e2 + r) * e3 + s] = scale * val;
              }
      }
    }
  };

  const auto full = evaluation::evaluate(expr, extents, L"u",
                                         /*spin_free=*/false, fill_leaves);
  const auto sf = evaluation::evaluate(expr, extents, L"u", /*spin_free=*/true,
                                       fill_leaves);

  EXPECT_NEAR(sf.scalar, full.scalar, 1e-12);
  EXPECT_NE(sf.scalar, 1.5);
  ASSERT_EQ(sf.one_body[0].size(), full.one_body[0].size());
  EXPECT_LT((sf.one_body[0] - full.one_body[0]).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((sf.one_body[1] - full.one_body[1]).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_EQ(sf.two_body[0].size(), 0);
  EXPECT_EQ(sf.two_body[2].size(), 0);
  const std::size_t m = 3;
  ASSERT_EQ(static_cast<std::size_t>(sf.two_body[1].size()), m * m * m * m);
  for (std::size_t p = 0; p < m; ++p)
    for (std::size_t q = 0; q < m; ++q)
      for (std::size_t r = 0; r < m; ++r)
        for (std::size_t s = 0; s < m; ++s) {
          const auto ij = index4(p, q, r, s, m);
          EXPECT_NEAR(sf.two_body[1][ij], full.two_body[1][ij], 1e-12);
          EXPECT_NEAR(
              full.two_body[0][ij],
              sf.two_body[1][ij] - sf.two_body[1][index4(p, q, s, r, m)],
              1e-12);
          EXPECT_NEAR(full.two_body[2][ij], full.two_body[0][ij], 1e-12);
        }
}

TEST(SeQuantEvaluationTest, CanonicalizesAntisymmetricRankThreeLeaves) {
  const auto mr_scope = set_scoped_default_context(
      {.index_basis_registry_shared_ptr = mbpt::make_mr_spaces(),
       .vacuum = Vacuum::MultiProduct});
  const Index u1{L"u_1"}, u2{L"u_2"}, u3{L"u_3"}, u4{L"u_4"}, u5{L"u_5"},
      u6{L"u_6"};
  const auto antisymm = TensorSymmetries{.perm = Symmetry::Antisymm,
                                         .column = ColumnSymmetry::Symm};
  const auto expr =
      ex<Tensor>(L"K", bra{u1, u2, u3}, ket{u4, u5, u6}, antisymm) *
      ex<Tensor>(L"H", bra{u4, u5}, ket{u1, u2}, antisymm) *
      ex<FNOperator>(cre{u3}, ann{u6});

  constexpr std::size_t m = 3;
  const evaluation::SpaceExtents extents{{L"u", {m, m}}};
  const auto f = [](std::size_t p, std::size_t q) {
    return 0.2 + 0.17 * static_cast<double>(p) - 0.11 * static_cast<double>(q);
  };
  const auto k3_elem = [&](std::array<std::size_t, 3> b,
                           std::array<std::size_t, 3> k, std::array<int, 3> sb,
                           std::array<int, 3> sk) {
    constexpr std::array<std::array<std::size_t, 3>, 6> perms{
        {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
    constexpr std::array<double, 6> signs{1.0, -1.0, -1.0, 1.0, 1.0, -1.0};
    double sum = 0.0;
    for (std::size_t p = 0; p < 6; ++p) {
      const auto& perm = perms[p];
      if (sb[0] == sk[perm[0]] && sb[1] == sk[perm[1]] && sb[2] == sk[perm[2]])
        sum += signs[p] * f(b[0], k[perm[0]]) * f(b[1], k[perm[1]]) *
               f(b[2], k[perm[2]]);
    }
    return sum;
  };
  const auto h2_elem = [&](std::size_t p, std::size_t q, std::size_t r,
                           std::size_t s, int sp, int sq, int sr, int ss) {
    double val = 0.0;
    if (sp == sr && sq == ss) val += f(p, r) * f(q, s);
    if (sp == ss && sq == sr) val -= f(p, s) * f(q, r);
    return val;
  };

  std::vector<std::vector<int>> requested_k_spins;
  const auto fill = [&](std::span<const evaluation::LeafBlock> blocks,
                        const evaluation::LeafAllocator& allocate) {
    for (std::size_t idx = 0; idx < blocks.size(); ++idx) {
      const auto& blk = blocks[idx];
      auto out = allocate(idx);
      if (blk.label == L"K") {
        requested_k_spins.push_back(blk.spins);
        // Every antisymmetric leaf must be canonical alpha-before-beta.
        EXPECT_TRUE(std::is_sorted(blk.spins.begin(), blk.spins.begin() + 3));
        EXPECT_TRUE(std::is_sorted(blk.spins.begin() + 3, blk.spins.end()));
        const std::array<int, 3> sb{blk.spins[0], blk.spins[1], blk.spins[2]};
        const std::array<int, 3> sk{blk.spins[3], blk.spins[4], blk.spins[5]};
        std::size_t flat = 0;
        for (std::size_t p = 0; p < m; ++p)
          for (std::size_t q = 0; q < m; ++q)
            for (std::size_t r = 0; r < m; ++r)
              for (std::size_t s = 0; s < m; ++s)
                for (std::size_t t = 0; t < m; ++t)
                  for (std::size_t u = 0; u < m; ++u)
                    out[flat++] = k3_elem({p, q, r}, {s, t, u}, sb, sk);
      } else {
        std::size_t flat = 0;
        for (std::size_t p = 0; p < m; ++p)
          for (std::size_t q = 0; q < m; ++q)
            for (std::size_t r = 0; r < m; ++r)
              for (std::size_t s = 0; s < m; ++s)
                out[flat++] = h2_elem(p, q, r, s, blk.spins[0], blk.spins[1],
                                      blk.spins[2], blk.spins[3]);
      }
    }
  };

  const auto sf =
      evaluation::evaluate(expr, extents, L"u", /*spin_free=*/true, fill);
  EXPECT_EQ(requested_k_spins.size(), 2u);
  requested_k_spins.clear();
  const auto full =
      evaluation::evaluate(expr, extents, L"u", /*spin_free=*/false, fill);
  EXPECT_EQ(requested_k_spins.size(), 4u);

  for (std::size_t u3_i = 0; u3_i < m; ++u3_i) {
    for (std::size_t u6_i = 0; u6_i < m; ++u6_i) {
      double expected = 0.0;
      for (int s1 : {0, 1})
        for (int s2 : {0, 1})
          for (int s4 : {0, 1})
            for (int s5 : {0, 1})
              for (std::size_t p1 = 0; p1 < m; ++p1)
                for (std::size_t p2 = 0; p2 < m; ++p2)
                  for (std::size_t p4 = 0; p4 < m; ++p4)
                    for (std::size_t p5 = 0; p5 < m; ++p5)
                      expected += k3_elem({p1, p2, u3_i}, {p4, p5, u6_i},
                                          {s1, s2, 0}, {s4, s5, 0}) *
                                  h2_elem(p4, p5, p1, p2, s4, s5, s1, s2);
      EXPECT_NEAR(sf.one_body[0](u3_i, u6_i), expected, 1e-12);
      EXPECT_NEAR(full.one_body[0](u3_i, u6_i), expected, 1e-12);
    }
  }
}

TEST(SeQuantEvaluationTest, SpinBlockedHandlesZeroExtentsAndValidatesInputs) {
  const auto mr_scope = set_scoped_default_context(
      {.index_basis_registry_shared_ptr = mbpt::make_mr_spaces(),
       .vacuum = Vacuum::MultiProduct});
  const Index i1{L"i_1"}, u1{L"u_1"}, u2{L"u_2"}, a1{L"a_1"};
  const auto expr =
      ex<Tensor>(L"H", bra{u1}, ket{i1}) * ex<Tensor>(L"T", bra{i1}, ket{u2}) *
          ex<FNOperator>(cre{u1}, ann{u2}) +
      ex<Tensor>(L"H", bra{u1}, ket{a1}) * ex<Tensor>(L"T", bra{a1}, ket{u2}) *
          ex<FNOperator>(cre{u1}, ann{u2});
  const auto ones = [](std::span<const evaluation::LeafBlock> blocks,
                       const evaluation::LeafAllocator& allocate) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      auto buf = allocate(i);
      std::fill(buf.begin(), buf.end(), 1.0);
    }
  };
  const evaluation::SpaceExtents zero_core{
      {L"i", {0, 0}}, {L"u", {2, 2}}, {L"a", {3, 3}}};
  const auto result =
      evaluation::evaluate(expr, zero_core, L"u", /*spin_free=*/true, ones);
  for (const double v : result.one_body[0].reshaped())
    EXPECT_NEAR(v, 3.0, 1e-12);

  // Mismatched extents under spin_free.
  EXPECT_THROW(evaluation::evaluate(
                   expr, {{L"i", {1, 2}}, {L"u", {2, 2}}, {L"a", {1, 1}}}, L"u",
                   /*spin_free=*/true, ones),
               std::invalid_argument);
  // Missing space in extents.
  EXPECT_THROW(evaluation::evaluate(expr, {{L"u", {2, 2}}, {L"a", {1, 1}}},
                                    L"u", /*spin_free=*/true, ones),
               std::invalid_argument);
  // Residual index outside target_space.
  EXPECT_THROW(
      evaluation::evaluate(expr, zero_core, L"a", /*spin_free=*/true, ones),
      std::invalid_argument);
  // LeafBlockProvider leaves a requested block unallocated.
  EXPECT_THROW(evaluation::evaluate(expr, zero_core, L"u", /*spin_free=*/true,
                                    [](std::span<const evaluation::LeafBlock>,
                                       const evaluation::LeafAllocator&) {}),
               std::invalid_argument);
}

}  // namespace
